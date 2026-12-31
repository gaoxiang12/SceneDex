"""Stage 2a: Open-vocabulary 2D instance segmentation using local SAM 3 weights."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

# Comprehensive everyday indoor prompt bank (furniture, appliances, tabletop & household objects).
# In Stage 2b/3, Qwen4 dynamically extends this list with scene-specific discovered items.
DEFAULT_INDOOR_PROMPTS: tuple[str, ...] = (
    # Large furniture & appliances
    "bed",
    "sofa",
    "armchair",
    "chair",
    "office chair",
    "stool",
    "bench",
    "ottoman",
    "desk",
    "dining table",
    "coffee table",
    "table",
    "nightstand",
    "dresser",
    "wardrobe",
    "cabinet",
    "shelf",
    "bookshelf",
    "tv",
    "monitor",
    "computer",
    "keyboard",
    "refrigerator",
    "oven",
    "stove",
    "microwave",
    "washer",
    "dishwasher",
    "sink",
    "range hood",
    "bathtub",
    "toilet",
    "rug",
    "robot",
    "robot dog",
    # Everyday & tabletop items
    "bottle",
    "cup",
    "mug",
    "drinking glass",
    "bowl",
    "plate",
    "pot",
    "pan",
    "kettle",
    "coffee maker",
    "toaster",
    "cutting board",
    "trash can",
    "lamp",
    "potted plant",
    "vase",
    "pillow",
    "blanket",
    "towel",
    "book",
    "box",
    "basket",
    "bag",
    "picture frame",
    "painting",
    "poster",
    "clock",
    "mirror",
    "radiator",
    "curtain",
    "jacket",
    "dish rack",
    "power strip",
    "laptop",
    "printer",
    "speaker",
    "paper towel",
    "tissue box",
    "food container",
    "packaged food",
    "snack",
    "tray",
    "globe",
    "teddy bear",
    "stuffed animal",
    "plush toy",
)

# Compact open-vocabulary prompt bank tuned for dense retail/pantry snack shelves.
SHELF_SNACK_PROMPTS: tuple[str, ...] = (
    "packaged food",
    "snack",
    "bottle",
)

# Large structural/support categories that legitimately contain smaller objects inside their 2D projection.
_CONTAINER_STRUCT_LABELS: frozenset[str] = frozenset(
    {
        "bed",
        "desk",
        "nightstand",
        "dresser",
        "wardrobe",
        "shelf",
        "bookshelf",
        "cabinet",
        "table",
        "dining table",
        "coffee table",
        "sofa",
        "armchair",
        "chair",
        "office chair",
        "bench",
        "ottoman",
        "refrigerator",
        "rug",
        "tray",
        "basket",
        "box",
    }
)


@dataclass
class Detection2D:
    """A single-frame 2D instance mask predicted by SAM 3."""

    frame_idx: int
    frame_id: str
    label: str
    score: float
    xyxy: tuple[float, float, float, float]  # in original RGB pixel coordinates
    mask: np.ndarray  # (mh, mw) bool mask
    alt_labels: list[tuple[str, float]] = field(default_factory=list)


def _mask_iou_and_contain(m1: np.ndarray, m2: np.ndarray) -> tuple[float, float]:
    inter = float(np.logical_and(m1, m2).sum())
    if inter <= 0.0:
        return 0.0, 0.0
    a1 = float(m1.sum())
    a2 = float(m2.sum())
    union = a1 + a2 - inter
    iou = inter / max(union, 1.0)
    contain = inter / max(min(a1, a2), 1.0)
    return iou, contain


def analyze_clump_children(
    dets: list[Detection2D],
    contain_thresh: float = 0.72,
    max_child_area_ratio: float = 0.72,
) -> dict[int, tuple[int, float, list[int]]]:
    """For each detection `i`, return `(num_distinct_children, child_coverage_of_i, child_indices)`."""
    areas = [float(d.mask.sum()) for d in dets]
    out: dict[int, tuple[int, float, list[int]]] = {}
    for i, parent in enumerate(dets):
        pa = areas[i]
        if pa <= 0.0:
            out[i] = (0, 0.0, [])
            continue
        children: list[int] = []
        for j, child in enumerate(dets):
            if i == j or areas[j] <= 0.0 or areas[j] >= max_child_area_ratio * pa:
                continue
            if (
                child.xyxy[2] <= parent.xyxy[0]
                or child.xyxy[0] >= parent.xyxy[2]
                or child.xyxy[3] <= parent.xyxy[1]
                or child.xyxy[1] >= parent.xyxy[3]
            ):
                continue
            inter = float(np.logical_and(parent.mask, child.mask).sum())
            if inter / areas[j] >= contain_thresh:
                children.append(j)
        if not children:
            out[i] = (0, 0.0, [])
            continue
        children.sort(key=lambda idx: dets[idx].score, reverse=True)
        union = np.zeros_like(parent.mask, dtype=bool)
        distinct_cnt = 0
        for cj in children:
            cm = dets[cj].mask
            new_px = float(np.logical_and(cm, ~union).sum())
            if new_px / max(areas[cj], 1.0) >= 0.45:
                union |= cm
                distinct_cnt += 1
        cov = float(np.logical_and(union, parent.mask).sum()) / pa
        out[i] = (distinct_cnt, cov, children)
    return out


def drop_multi_child_clumps(
    dets: list[Detection2D],
    contain_thresh: float = 0.72,
    min_children: int = 2,
    min_child_coverage: float = 0.30,
    preserve_structural_containers: bool = True,
) -> list[Detection2D]:
    """Drop any group/clump mask that contains >= `min_children` distinct smaller instances."""
    if len(dets) <= min_children:
        return dets
    info = analyze_clump_children(dets, contain_thresh=contain_thresh)
    kept: list[Detection2D] = []
    for i, det in enumerate(dets):
        if preserve_structural_containers and det.label.strip().lower() in _CONTAINER_STRUCT_LABELS:
            kept.append(det)
            continue
        cnt, cov, _ = info.get(i, (0, 0.0, []))
        if cnt >= min_children and cov >= min_child_coverage:
            continue
        kept.append(det)
    return kept


def _deduplicate_frame_detections(
    dets: list[Detection2D],
    iou_thresh: float = 0.50,
    contain_thresh: float = 0.82,
    nested_contain_thresh: float = 0.86,
    suppress_nested_graphics: bool = True,
    suppress_clumps: bool = True,
) -> list[Detection2D]:
    """Suppress duplicate multi-prompt detections covering the same physical 2D mask.

    - First merges near-identical duplicate masks (`iou >= iou_thresh` or matching-size containment).
    - Next, when `suppress_clumps=True`, removes group/clump masks that enclose >= 2 distinct
      smaller item masks (e.g., an entire shelf bin of snacks) so individual items survive.
    - Finally, when `suppress_nested_graphics=True`, suppresses a lone small low-score different-label
      sub-mask nested inside a non-furniture singleton (e.g., a printed bowl illustration on a cup
      noodle wrapper) while preserving real small objects sitting on/in furniture (`shelf`, `table`, etc.).
    """
    if len(dets) <= 1:
        return dets

    # Pass 1: Same-scale duplicate suppression (highest score first)
    ordered = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: list[Detection2D] = []
    for cand in ordered:
        merged_into: Detection2D | None = None
        a_cand = float(cand.mask.sum())
        for prev in kept:
            ix1 = max(cand.xyxy[0], prev.xyxy[0])
            iy1 = max(cand.xyxy[1], prev.xyxy[1])
            ix2 = min(cand.xyxy[2], prev.xyxy[2])
            iy2 = min(cand.xyxy[3], prev.xyxy[3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            iou, contain = _mask_iou_and_contain(cand.mask, prev.mask)
            if iou >= iou_thresh:
                merged_into = prev
                break
            a_prev = float(prev.mask.sum())
            size_ratio = min(a_cand, a_prev) / max(a_cand, a_prev, 1.0)
            if contain >= contain_thresh and size_ratio >= 0.55:
                merged_into = prev
                break
        if merged_into is not None:
            merged_into.alt_labels.append((cand.label, cand.score))
        else:
            kept.append(cand)

    # Pass 2: Drop multi-item clump masks before any nested-submask filtering
    if suppress_clumps and len(kept) > 2:
        kept = drop_multi_child_clumps(kept)

    # Pass 3: Suppress lone low-confidence nested graphic sub-masks inside a singleton non-furniture item
    if suppress_nested_graphics and len(kept) > 1:
        info = analyze_clump_children(kept, contain_thresh=nested_contain_thresh, max_child_area_ratio=0.45)
        drop_nested: set[int] = set()
        for p_idx, parent in enumerate(kept):
            if parent.label.strip().lower() in _CONTAINER_STRUCT_LABELS:
                continue
            cnt, cov, children = info.get(p_idx, (0, 0.0, []))
            if cnt == 1 and cov < 0.45 and len(children) == 1:
                c_idx = children[0]
                child = kept[c_idx]
                if (
                    child.label.strip().lower() != parent.label.strip().lower()
                    and child.score <= parent.score - 0.15
                ):
                    parent.alt_labels.append((child.label, child.score))
                    drop_nested.add(c_idx)
        if drop_nested:
            kept = [d for i, d in enumerate(kept) if i not in drop_nested]

    return kept


def resolve_non_overlapping_masks(
    dets: list[Detection2D],
    min_surviving_ratio: float = 0.40,
    min_mask_area_px: int = 50,
) -> list[Detection2D]:
    """Enforce pixelwise disjoint masks per frame, giving smaller high-confidence items clean priority."""
    if len(dets) <= 1:
        return dets

    mh, mw = dets[0].mask.shape[:2]
    # Assign pixels in order: higher score wins, slight preference for tighter non-clump masks
    ordered = sorted(dets, key=lambda d: d.score, reverse=True)
    claimed = np.zeros((mh, mw), dtype=bool)
    cleaned: list[Detection2D] = []

    for det in ordered:
        orig_area = int(det.mask.sum())
        if orig_area <= 0:
            continue
        rem = det.mask & ~claimed
        rem_area = int(rem.sum())
        if rem_area < min_mask_area_px or (rem_area / float(orig_area)) < min_surviving_ratio:
            continue
        claimed |= rem
        if rem_area != orig_area:
            ys, xs = np.nonzero(rem)
            ox1, oy1, ox2, oy2 = det.xyxy
            orig_ys, orig_xs = np.nonzero(det.mask)
            if len(orig_xs) > 0:
                w_scale = (ox2 - ox1) / max(float(orig_xs.max() - orig_xs.min()), 1.0)
                h_scale = (oy2 - oy1) / max(float(orig_ys.max() - orig_ys.min()), 1.0)
                nx1 = ox1 + (float(xs.min()) - float(orig_xs.min())) * w_scale
                ny1 = oy1 + (float(ys.min()) - float(orig_ys.min())) * h_scale
                nx2 = ox1 + (float(xs.max()) - float(orig_xs.min())) * w_scale
                ny2 = oy1 + (float(ys.max()) - float(orig_ys.min())) * h_scale
                new_xyxy = (float(nx1), float(ny1), float(nx2), float(ny2))
            else:
                new_xyxy = det.xyxy
            cleaned.append(
                Detection2D(
                    frame_idx=det.frame_idx,
                    frame_id=det.frame_id,
                    label=det.label,
                    score=det.score,
                    xyxy=new_xyxy,
                    mask=rem,
                    alt_labels=list(det.alt_labels),
                )
            )
        else:
            cleaned.append(det)
    return cleaned


class SAM3Segmenter:
    """Open-vocabulary multi-prompt instance segmenter using cached SAM 3 vision embeddings."""

    def __init__(
        self,
        weights_dir: str | Path = "playground/Pretrained/sam3",
        device: str = "cuda",
        score_threshold: float = 0.30,
        mask_threshold: float = 0.50,
        mask_size: tuple[int, int] | None = None,  # (H, W); None auto-preserves input aspect ratio
        max_mask_dim: int = 640,
        max_mask_area_frac: float = 0.55,
        min_mask_area_px: int = 100,
        suppress_nested_graphics: bool = True,
    ) -> None:
        from transformers import Sam3Model, Sam3Processor

        w_path = Path(weights_dir)
        if not w_path.exists():
            raise FileNotFoundError(
                f"SAM 3 weights directory not found at {w_path}. "
                "Run scripts/prepare_models.py --status to link ../3pt weights."
            )

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.score_threshold = float(score_threshold)
        self.mask_threshold = float(mask_threshold)
        self.mask_size = (int(mask_size[0]), int(mask_size[1])) if mask_size is not None else None
        self.max_mask_dim = int(max_mask_dim)
        self.max_mask_area_frac = float(max_mask_area_frac)
        self.min_mask_area_px = int(min_mask_area_px)
        self.suppress_nested_graphics = bool(suppress_nested_graphics)

        self.processor = Sam3Processor.from_pretrained(str(w_path), local_files_only=True)
        self.model = (
            Sam3Model.from_pretrained(str(w_path), dtype=self.dtype, local_files_only=True)
            .to(self.device)
            .eval()
        )
        self._text_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _resolve_mask_size(self, img_h: int, img_w: int) -> tuple[int, int]:
        if self.mask_size is not None:
            return self.mask_size
        long_side = max(img_h, img_w)
        if long_side <= self.max_mask_dim:
            return img_h, img_w
        scale = self.max_mask_dim / float(long_side)
        mh = max(16, int(round(img_h * scale)))
        mw = max(16, int(round(img_w * scale)))
        return mh, mw

    def _get_text_inputs(self, prompt: str) -> dict[str, torch.Tensor]:
        cached = self._text_cache.get(prompt)
        if cached is not None:
            return cached
        ti = self.processor(text=[prompt], return_tensors="pt")
        out = {
            "input_ids": ti["input_ids"].to(self.device),
            "attention_mask": ti["attention_mask"].to(self.device),
        }
        self._text_cache[prompt] = out
        return out

    @torch.inference_mode()
    def segment_image(
        self,
        rgb_u8: np.ndarray,
        prompts: tuple[str, ...] | list[str] = DEFAULT_INDOOR_PROMPTS,
        frame_idx: int = 0,
        frame_id: str = "",
        score_threshold: float | None = None,
        non_overlapping: bool = False,
    ) -> list[Detection2D]:
        """Run open-vocabulary text-prompted segmentation on one RGB image."""
        h, w = rgb_u8.shape[:2]
        mh, mw = self._resolve_mask_size(h, w)
        sx, sy = w / float(mw), h / float(mh)
        thresh = self.score_threshold if score_threshold is None else float(score_threshold)

        pil = Image.fromarray(rgb_u8)
        pixel_values = self.processor(images=pil, return_tensors="pt")["pixel_values"].to(
            self.device
        )

        raw_dets: list[Detection2D] = []
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            vis = self.model.get_vision_features(pixel_values)

            for prompt in prompts:
                ti = self._get_text_inputs(prompt)
                out = self.model(
                    vision_embeds=vis,
                    input_ids=ti["input_ids"],
                    attention_mask=ti["attention_mask"],
                )
                res = self.processor.post_process_instance_segmentation(
                    out,
                    threshold=thresh,
                    mask_threshold=self.mask_threshold,
                    target_sizes=[(mh, mw)],
                )[0]

                boxes_np = res["boxes"].float().cpu().numpy()
                scores_np = res["scores"].float().cpu().numpy()
                masks_np = (res["masks"] > self.mask_threshold).cpu().numpy()

                for box, score, mask in zip(boxes_np, scores_np, masks_np):
                    area_px = int(mask.sum())
                    if area_px < self.min_mask_area_px:
                        continue
                    area_frac = area_px / float(mh * mw)
                    if area_frac > self.max_mask_area_frac:
                        continue

                    x1 = float(np.clip(box[0] * sx, 0.0, w - 1.0))
                    y1 = float(np.clip(box[1] * sy, 0.0, h - 1.0))
                    x2 = float(np.clip(box[2] * sx, 0.0, w - 1.0))
                    y2 = float(np.clip(box[3] * sy, 0.0, h - 1.0))
                    if (x2 - x1) < 10.0 or (y2 - y1) < 10.0:
                        continue

                    raw_dets.append(
                        Detection2D(
                            frame_idx=frame_idx,
                            frame_id=frame_id,
                            label=prompt,
                            score=float(score),
                            xyxy=(x1, y1, x2, y2),
                            mask=mask.astype(bool),
                        )
                    )

        deduped = _deduplicate_frame_detections(
            raw_dets,
            suppress_nested_graphics=self.suppress_nested_graphics,
            suppress_clumps=True,
        )
        if non_overlapping:
            deduped = resolve_non_overlapping_masks(
                deduped,
                min_mask_area_px=max(35, self.min_mask_area_px // 2),
            )
        return deduped

    @torch.inference_mode()
    def segment_image_fine(
        self,
        rgb_u8: np.ndarray,
        prompts: tuple[str, ...] | list[str] = SHELF_SNACK_PROMPTS,
        split_prompts: tuple[str, ...] | list[str] = ("packaged food", "snack", "packet"),
        frame_idx: int = 0,
        frame_id: str = "",
        score_threshold: float | None = None,
        min_clump_area_frac: float = 0.012,
        split_score_thresh: float = 0.24,
        max_split_crops: int = 12,
        non_overlapping: bool = True,
    ) -> list[Detection2D]:
        """Coarse-to-fine instance segmentation that splits dense multi-item clumps into individual items.

        1. Runs full-frame open-vocabulary SAM 3 keeping candidate group masks so incomplete clumps
           can be identified.
        2. Drops any group mask already well-tiled (`>= 68%`) by >= 2 full-frame child instances.
        3. For any remaining large mask (`area_frac >= min_clump_area_frac`), zooms into its padded
           ROI and re-runs SAM 3 at full resolution. Replaces the parent ONLY when the zoomed crop
           splits into >= 2 disjoint items inside the parent (preserving true singletons such as
           close-up cup noodles intact without over-splitting).
        """
        h, w = rgb_u8.shape[:2]
        mh, mw = self._resolve_mask_size(h, w)
        sx, sy = w / float(mw), h / float(mh)
        thresh = self.score_threshold if score_threshold is None else float(score_threshold)

        # Full-frame raw pass (dedup exact duplicates, keep potential clumps for zoom inspection)
        pil = Image.fromarray(rgb_u8)
        pixel_values = self.processor(images=pil, return_tensors="pt")["pixel_values"].to(
            self.device
        )
        raw_dets: list[Detection2D] = []
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            vis = self.model.get_vision_features(pixel_values)
            for prompt in prompts:
                ti = self._get_text_inputs(prompt)
                out = self.model(
                    vision_embeds=vis,
                    input_ids=ti["input_ids"],
                    attention_mask=ti["attention_mask"],
                )
                res = self.processor.post_process_instance_segmentation(
                    out,
                    threshold=thresh,
                    mask_threshold=self.mask_threshold,
                    target_sizes=[(mh, mw)],
                )[0]
                boxes_np = res["boxes"].float().cpu().numpy()
                scores_np = res["scores"].float().cpu().numpy()
                masks_np = (res["masks"] > self.mask_threshold).cpu().numpy()
                for box, score, mask in zip(boxes_np, scores_np, masks_np):
                    area_px = int(mask.sum())
                    if area_px < self.min_mask_area_px:
                        continue
                    if (area_px / float(mh * mw)) > self.max_mask_area_frac:
                        continue
                    x1 = float(np.clip(box[0] * sx, 0.0, w - 1.0))
                    y1 = float(np.clip(box[1] * sy, 0.0, h - 1.0))
                    x2 = float(np.clip(box[2] * sx, 0.0, w - 1.0))
                    y2 = float(np.clip(box[3] * sy, 0.0, h - 1.0))
                    if (x2 - x1) < 10.0 or (y2 - y1) < 10.0:
                        continue
                    raw_dets.append(
                        Detection2D(
                            frame_idx=frame_idx,
                            frame_id=frame_id,
                            label=prompt,
                            score=float(score),
                            xyxy=(x1, y1, x2, y2),
                            mask=mask.astype(bool),
                        )
                    )

        raw = _deduplicate_frame_detections(
            raw_dets,
            suppress_nested_graphics=False,
            suppress_clumps=False,
        )
        if not raw:
            return []

        total_px = float(mh * mw)
        sx_to_mask, sy_to_mask = mw / float(w), mh / float(h)
        info = analyze_clump_children(raw)
        drop_indices: set[int] = set()
        zoom_candidates: list[int] = []

        for i, det in enumerate(raw):
            cnt, cov, _ = info.get(i, (0, 0.0, []))
            area_frac = float(det.mask.sum()) / total_px
            if cnt >= 2 and cov >= 0.68:
                drop_indices.add(i)
            elif area_frac >= min_clump_area_frac and det.label.strip().lower() != "bottle":
                zoom_candidates.append(i)

        zoom_candidates.sort(key=lambda i: float(raw[i].mask.sum()), reverse=True)
        zoom_candidates = zoom_candidates[:max_split_crops]

        orig_mask_size = self.mask_size
        orig_min_area = self.min_mask_area_px
        orig_max_frac = self.max_mask_area_frac
        orig_nested = self.suppress_nested_graphics

        zoomed_children_all: list[Detection2D] = []
        min_child_px = max(32, self.min_mask_area_px // 2)

        for idx in zoom_candidates:
            if idx in drop_indices:
                continue
            parent = raw[idx]
            x1, y1, x2, y2 = [int(round(v)) for v in parent.xyxy]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            pad_x, pad_y = int(round(0.14 * bw)), int(round(0.14 * bh))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            crop = rgb_u8[cy1:cy2, cx1:cx2]
            if crop.shape[0] < 32 or crop.shape[1] < 32:
                continue

            self.mask_size = None
            self.min_mask_area_px = 40
            self.max_mask_area_frac = 0.85
            self.suppress_nested_graphics = False
            sub_dets = self.segment_image(
                crop,
                prompts=split_prompts,
                frame_idx=frame_idx,
                frame_id=frame_id,
                score_threshold=split_score_thresh,
                non_overlapping=False,
            )

            parent_dil = (
                cv2.dilate(parent.mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
            )
            parent_area = float(parent.mask.sum())
            gx1_m = int(round(cx1 * sx_to_mask))
            gy1_m = int(round(cy1 * sy_to_mask))
            gx2_m = min(mw, max(gx1_m + 1, int(round(cx2 * sx_to_mask))))
            gy2_m = min(mh, max(gy1_m + 1, int(round(cy2 * sy_to_mask))))
            cw_m, ch_m = gx2_m - gx1_m, gy2_m - gy1_m

            mapped: list[Detection2D] = []
            for sd in sub_dets:
                sub_m = (
                    cv2.resize(
                        sd.mask.astype(np.uint8), (cw_m, ch_m), interpolation=cv2.INTER_NEAREST
                    )
                    > 0
                )
                full_m = np.zeros((mh, mw), dtype=bool)
                full_m[gy1_m:gy2_m, gx1_m:gx2_m] = sub_m
                c_area = float(full_m.sum())
                if c_area < min_child_px:
                    continue
                if float(np.logical_and(full_m, parent_dil).sum()) / c_area < 0.62:
                    continue
                if c_area >= 0.78 * parent_area:
                    continue
                clipped = full_m & parent_dil
                if int(clipped.sum()) < min_child_px:
                    continue
                ys, xs = np.nonzero(clipped)
                norm_lbl = sd.label if sd.label not in {"packet", "snack bag"} else "packaged food"
                mapped.append(
                    Detection2D(
                        frame_idx=frame_idx,
                        frame_id=frame_id,
                        label=norm_lbl,
                        score=sd.score,
                        xyxy=(
                            float(xs.min() * sx),
                            float(ys.min() * sy),
                            float(xs.max() * sx),
                            float(ys.max() * sy),
                        ),
                        mask=clipped,
                    )
                )

            clean_children = resolve_non_overlapping_masks(
                mapped, min_surviving_ratio=0.45, min_mask_area_px=min_child_px
            )
            union = np.zeros((mh, mw), dtype=bool)
            for ch in clean_children:
                union |= ch.mask
            cov = float(np.logical_and(union, parent.mask).sum()) / max(parent_area, 1.0)

            prev_cnt, prev_cov, prev_children = info.get(idx, (0, 0.0, []))
            if (
                len(clean_children) >= 2
                and cov >= 0.32
                and (len(clean_children) > prev_cnt or cov > prev_cov + 0.10)
            ):
                drop_indices.add(idx)
                for c_idx in prev_children:
                    drop_indices.add(c_idx)
                zoomed_children_all.extend(clean_children)
            elif prev_cnt >= 2 and prev_cov >= 0.32:
                drop_indices.add(idx)

        self.mask_size = orig_mask_size
        self.min_mask_area_px = orig_min_area
        self.max_mask_area_frac = orig_max_frac
        self.suppress_nested_graphics = orig_nested

        kept = [d for i, d in enumerate(raw) if i not in drop_indices]
        kept.extend(zoomed_children_all)
        kept = drop_multi_child_clumps(kept)
        if non_overlapping:
            kept = resolve_non_overlapping_masks(
                kept, min_surviving_ratio=0.42, min_mask_area_px=min_child_px
            )
        return kept
