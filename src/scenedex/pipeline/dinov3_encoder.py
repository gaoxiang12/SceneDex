"""Stage 2c: Foreground-aware DINOv3 visual appearance encoder for cross-view instance clustering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from scenedex.pipeline.sam3_segmenter import Detection2D


def _build_masked_square_crop(
    rgb_u8: np.ndarray,
    det: Detection2D,
    out_size: int = 224,
    pad_scale: float = 1.15,
    bg_blend: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop a 1.15x square window around the detection and softly attenuate background."""
    h, w = rgb_u8.shape[:2]
    x1, y1, x2, y2 = det.xyxy
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1, 16.0) * pad_scale
    half = 0.5 * side

    cx1, cy1 = int(round(cx - half)), int(round(cy - half))
    cx2, cy2 = int(round(cx + half)), int(round(cy + half))
    crop_w, crop_h = max(1, cx2 - cx1), max(1, cy2 - cy1)

    canvas_rgb = np.full((crop_h, crop_w, 3), 127, dtype=np.uint8)
    canvas_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)

    ix1, iy1 = max(0, cx1), max(0, cy1)
    ix2, iy2 = min(w, cx2), min(h, cy2)
    if ix2 > ix1 and iy2 > iy1:
        dx1, dy1 = ix1 - cx1, iy1 - cy1
        dx2, dy2 = dx1 + (ix2 - ix1), dy1 + (iy2 - iy1)
        canvas_rgb[dy1:dy2, dx1:dx2] = rgb_u8[iy1:iy2, ix1:ix2]

        mh, mw = det.mask.shape[:2]
        sx, sy = mw / float(w), mh / float(h)
        mx1 = max(0, int(np.floor(ix1 * sx)))
        my1 = max(0, int(np.floor(iy1 * sy)))
        mx2 = min(mw, max(mx1 + 1, int(np.ceil(ix2 * sx))))
        my2 = min(mh, max(my1 + 1, int(np.ceil(iy2 * sy))))
        sub_m = (det.mask[my1:my2, mx1:mx2]).astype(np.uint8)
        sub_m_resized = cv2.resize(sub_m, (ix2 - ix1, iy2 - iy1), interpolation=cv2.INTER_NEAREST)
        canvas_mask[dy1:dy2, dx1:dx2] = sub_m_resized

    crop_rgb = cv2.resize(canvas_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)
    crop_mask = cv2.resize(canvas_mask, (out_size, out_size), interpolation=cv2.INTER_NEAREST) > 0

    if bg_blend > 0.0:
        gray = np.full_like(crop_rgb, 127, dtype=np.float32)
        fg = crop_mask[:, :, None].astype(np.float32)
        blended = crop_rgb.astype(np.float32) * (fg + (1.0 - fg) * (1.0 - bg_blend)) + gray * (
            (1.0 - fg) * bg_blend
        )
        crop_rgb = np.clip(blended, 0, 255).astype(np.uint8)

    return crop_rgb, crop_mask


class DINOv3Encoder:
    """Frozen DINOv3 encoder extracting foreground-pooled global appearance embeddings."""

    def __init__(
        self,
        weights_dir: str | Path = "playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m",
        device: str = "cuda",
        image_size: int = 224,
        batch_size: int = 32,
    ) -> None:
        from transformers import AutoImageProcessor, AutoModel

        w_path = Path(weights_dir)
        if not w_path.exists():
            raise FileNotFoundError(
                f"DINOv3 weights directory not found at {w_path}. "
                "Run scripts/prepare_models.py --status to link ../3pt weights."
            )

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.image_size = int(image_size)
        self.batch_size = int(batch_size)

        self.processor = AutoImageProcessor.from_pretrained(str(w_path), local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(str(w_path), dtype=self.dtype, local_files_only=True)
            .to(self.device)
            .eval()
        )
        self.num_register_tokens = int(getattr(self.model.config, "num_register_tokens", 4))
        self.patch_size = int(getattr(self.model.config, "patch_size", 16))

    @torch.inference_mode()
    def encode_detections(
        self,
        rgb_u8: np.ndarray,
        detections: list[Detection2D],
    ) -> np.ndarray:
        """Compute L2-normalized DINOv3 embeddings `(N, 2*C)` for detections on a frame."""
        if not detections:
            hidden = int(self.model.config.hidden_size)
            return np.zeros((0, 2 * hidden), dtype=np.float32)

        crops: list[Image.Image] = []
        masks: list[np.ndarray] = []
        for det in detections:
            c_rgb, c_mask = _build_masked_square_crop(rgb_u8, det, out_size=self.image_size)
            crops.append(Image.fromarray(c_rgb))
            masks.append(c_mask)

        all_feats: list[np.ndarray] = []
        for start in range(0, len(crops), self.batch_size):
            batch_imgs = crops[start : start + self.batch_size]
            batch_masks = np.stack(masks[start : start + self.batch_size], axis=0)
            inputs = self.processor(
                images=batch_imgs,
                size={"height": self.image_size, "width": self.image_size},
                do_center_crop=False,
                return_tensors="pt",
            )
            pixel_values = inputs["pixel_values"].to(self.device)
            _, _, ph, pw = pixel_values.shape
            gh, gw = ph // self.patch_size, pw // self.patch_size

            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                out = self.model(pixel_values=pixel_values)

            tokens = out.last_hidden_state.float()  # (B, 1 + reg + gh*gw, C)
            cls_tok = tokens[:, 0, :]
            patch_start = 1 + self.num_register_tokens
            patch_toks = tokens[:, patch_start : patch_start + gh * gw, :]

            fg_t = torch.from_numpy(batch_masks[:, None, :, :].astype(np.float32)).to(self.device)
            fg_patch = (F.adaptive_avg_pool2d(fg_t, (gh, gw)) > 0.15).flatten(2).transpose(1, 2)
            fg_count = fg_patch.sum(dim=1).clamp_min(1.0)
            fg_mean = (patch_toks * fg_patch).sum(dim=1) / fg_count
            has_fg = fg_patch.sum(dim=1) > 0.5
            mean_patch = torch.where(has_fg, fg_mean, patch_toks.mean(dim=1))

            feat = F.normalize(torch.cat([cls_tok, mean_patch], dim=-1), dim=-1)
            all_feats.append(feat.cpu().numpy().astype(np.float32))

        return np.concatenate(all_feats, axis=0)
