"""Stage 1 Phone Video Ingestion Adapter (Pure-RGB Video -> Posed Metric `PhoneRGBDDataset`).

Provides the scalable Stage 1 pure-RGB input adapter for the single unified SceneDex pipeline,
supporting everything from 15-second desktop clips up to whole-floor multi-room walkthroughs:
  1. Video normalization via `ffmpeg` (auto-applies phone rotation metadata, H.264 +faststart
     `source_video.mp4` for browser playback) and O(1)-RAM streaming sharp keyframe extraction
     with adaptive temporal sampling and stationary-frame deduplication (no fixed 72/240 cap).
  2. Multi-view dense depth, confidence, intrinsics & camera pose reconstruction using local
     `Depth Anything 3 (DA3-LARGE-1.1)`:
       - Short scans (`N <= submap_size`): single-pass global DA3 inference.
       - Whole-floor long scans (`N > submap_size`): overlapping sliding-window submap DA3 ->
         pixel-correspondent 3D-to-3D RANSAC Sim(3) stitching -> DINOv3 visual place recognition +
         mini-DA3 bridge loop-closure verification -> global Sim(3) pose graph optimization ->
         raised-cosine overlap pose/depth blending.
  3. Stratified whole-floor gravity (+Z) alignment and metric scale calibration into a standard
     `PhoneRGBDDataset(BaseRGBDDataset)` + streaming voxel-averaged colored point cloud fusion.

Downstream Stages 2 -> 4 -> 3 -> 5 run exclusively through `scenedex.pipeline.unified_pipeline`.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from scenedex.datasets.base import BaseRGBDDataset, CameraIntrinsics, RGBDFrame
from scenedex.geometry.transforms import compute_sharpness, orthonormalize_rotation
from scenedex.pipeline.sam3_segmenter import DEFAULT_INDOOR_PROMPTS, SHELF_SNACK_PROMPTS
from scenedex.pipeline.spatiallm_runner import fuse_dataset_pointcloud

# Curated open-vocabulary prompt presets by scene type
TABLETOP_PROMPTS: tuple[str, ...] = (
    "bottle",
    "cup",
    "mug",
    "drinking glass",
    "can",
    "laptop",
    "monitor",
    "keyboard",
    "mouse",
    "phone",
    "tablet",
    "book",
    "notebook",
    "pen",
    "lamp",
    "desk lamp",
    "box",
    "tissue box",
    "bowl",
    "plate",
    "snack",
    "packaged food",
    "speaker",
    "headphones",
    "bag",
    "backpack",
    "potted plant",
    "glasses",
    "clock",
    "camera",
    "remote control",
    "charger",
    "power strip",
    "toy",
    "teddy bear",
    "stuffed animal",
    "plush toy",
    "figurine",
    "globe",
    "vase",
    "kettle",
    "coffee maker",
    "chair",
    "table",
    "desk",
)

RETAIL_EXTENDED_PROMPTS: tuple[str, ...] = (
    *SHELF_SNACK_PROMPTS,
    "beverage",
    "can",
    "cup",
    "box",
    "bag",
    "jar",
    "carton",
)


def prompts_for_scene_type(scene_type: str, extra_prompts: list[str] | None = None) -> list[str]:
    """Return deduplicated open-vocabulary prompt list for the requested scene type."""
    st = (scene_type or "indoor").strip().lower()
    if st == "tabletop":
        base = list(TABLETOP_PROMPTS)
    elif st == "retail":
        base = list(RETAIL_EXTENDED_PROMPTS)
    else:
        base = list(DEFAULT_INDOOR_PROMPTS)
    if extra_prompts:
        for p in extra_prompts:
            cleaned = p.strip()
            if cleaned and cleaned.lower() not in {b.lower() for b in base}:
                base.append(cleaned)
    return base


class PhoneRGBDDataset(BaseRGBDDataset):
    """Lightweight `BaseRGBDDataset` backed by DA3-reconstructed RGB-D keyframes & poses."""

    def __init__(
        self,
        scene_id: str,
        work_dir: Path,
        frames: list[RGBDFrame],
        video_meta: dict[str, Any] | None = None,
    ) -> None:
        self.dataset_name = "phone_video"
        self.scene_id = scene_id
        self.scene_dir = Path(work_dir)
        self.frames = frames
        self.gt_objects = []
        self.gt_mesh_path = None  # Never attach a holey TSDF mesh
        self.rgb_stream_name = "phone_da3"
        self._video_meta = dict(video_meta or {})

    def summary(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "scene_id": self.scene_id,
            "num_frames": len(self.frames),
            **self._video_meta,
        }


# ---------------------------------------------------------------------------
# Video normalization & sharp keyframe sampling (ffmpeg / ffprobe)
# ---------------------------------------------------------------------------

def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Inspect duration, resolution, fps, and stream info with ffprobe (cv2 fallback)."""
    meta: dict[str, Any] = {"duration_s": 0.0, "width": 0, "height": 0, "fps": 30.0}
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height,r_frame_rate,duration:format=duration",
                "-of", "json",
                str(video_path),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        info = json.loads(out)
        streams = info.get("streams") or []
        if streams:
            s0 = streams[0]
            meta["width"] = int(s0.get("width") or 0)
            meta["height"] = int(s0.get("height") or 0)
            rate_str = str(s0.get("r_frame_rate") or "30/1")
            if "/" in rate_str:
                num, den = rate_str.split("/", 1)
                if float(den) > 0:
                    meta["fps"] = round(float(num) / float(den), 2)
            elif rate_str:
                meta["fps"] = round(float(rate_str), 2)
            if s0.get("duration"):
                meta["duration_s"] = round(float(s0["duration"]), 2)
        fmt_dur = (info.get("format") or {}).get("duration")
        if fmt_dur and meta["duration_s"] <= 0:
            meta["duration_s"] = round(float(fmt_dur), 2)
    except Exception:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            meta["fps"] = round(fps, 2)
            meta["duration_s"] = round(cnt / max(fps, 1.0), 2)
            cap.release()
    return meta


def normalize_video_and_extract_keyframes(
    raw_video: Path,
    work_dir: Path,
    *,
    num_keyframes: int | None = None,
    target_kf_fps: float = 1.2,
    min_keyframes: int = 48,
    max_long_side: int = 1280,
    static_mad_thresh: float = 3.2,
    max_static_skip_s: float = 2.5,
) -> tuple[Path, list[tuple[Path, float]], dict[str, Any]]:
    """Transcode uploaded video to browser-safe oriented H.264 MP4 and stream-extract sharp keyframes.

    Uses O(1) RAM regardless of video length (no buffering all frames in memory and no 72/240 cap):
      - When `num_keyframes` is `None` (default), adaptively extracts sharp keyframes across the
        entire video at `target_kf_fps` (while keeping at least `min_keyframes` for short clips and
        deduplicating stationary pauses via tiny grayscale thumbnail MAD).
      - When `num_keyframes` is an explicit positive integer, divides the video into `num_keyframes`
        equal temporal windows and picks the sharpest frame in each window.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    source_mp4 = work_dir / "source_video.mp4"
    frames_dir = work_dir / "rgb_keyframes"
    if frames_dir.is_dir():
        for old_kf in frames_dir.glob("kf_*.jpg"):
            old_kf.unlink(missing_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    scale_expr = (
        f"scale='if(gte(iw,ih),min({max_long_side},iw),-2)':'if(gte(iw,ih),-2,min({max_long_side},ih))'"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(raw_video),
        "-vf", scale_expr,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(source_mp4),
    ]
    res = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0 or not source_mp4.is_file():
        raise RuntimeError(f"ffmpeg video normalization failed: {res.stderr[-400:]}")

    meta = probe_video_metadata(source_mp4)
    cap = cv2.VideoCapture(str(source_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open normalized video: {source_mp4}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or meta.get("fps") or 30.0)
    if fps <= 0.1 or fps > 240.0:
        fps = 30.0

    est_duration_s = (
        float(total_frames / fps)
        if total_frames > 0
        else float(meta.get("duration_s") or 0.0)
    )

    if num_keyframes is not None and num_keyframes > 0:
        target_windows = int(num_keyframes)
        use_static_dedup = False
    else:
        adaptive_n = int(round(max(est_duration_s, 1.0) * max(0.25, float(target_kf_fps))))
        target_windows = max(int(min_keyframes), adaptive_n)
        # Only skip near-identical stationary pauses on longer videos (> 60s)
        use_static_dedup = est_duration_s > 60.0

    if total_frames > 0:
        target_windows = min(target_windows, total_frames)
        window_size = max(1.0, total_frames / float(max(target_windows, 1)))
    else:
        window_size = max(1.0, fps / max(0.25, float(target_kf_fps)))

    # Evaluate at most ~6 sharpness probes per window so scanning a 15-minute 30fps video stays fast
    eval_stride = max(1, int(round(window_size / 6.0)))

    keyframe_records: list[tuple[Path, float]] = []
    last_emitted_thumb: np.ndarray | None = None
    last_emitted_ts = -1e9
    skipped_static = 0

    best_bgr: np.ndarray | None = None
    best_thumb: np.ndarray | None = None
    best_sharp = -1.0
    best_ts = 0.0
    win_idx = 0
    cur_f = 0

    def _flush_window(*, force: bool = False) -> None:
        nonlocal best_bgr, best_thumb, best_sharp, best_ts, last_emitted_thumb, last_emitted_ts, skipped_static
        if best_bgr is None:
            return
        should_emit = True
        if (
            use_static_dedup
            and not force
            and last_emitted_thumb is not None
            and best_thumb is not None
            and (best_ts - last_emitted_ts) < max_static_skip_s
        ):
            mad = float(np.mean(np.abs(best_thumb.astype(np.float32) - last_emitted_thumb.astype(np.float32))))
            if mad < static_mad_thresh:
                should_emit = False
                skipped_static += 1
        if should_emit:
            k = len(keyframe_records)
            fp = frames_dir / f"kf_{k:04d}_{best_ts:07.3f}.jpg"
            cv2.imwrite(str(fp), best_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            keyframe_records.append((fp, round(float(best_ts), 3)))
            last_emitted_thumb = best_thumb
            last_emitted_ts = best_ts
        best_bgr = None
        best_thumb = None
        best_sharp = -1.0

    next_boundary = window_size
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if cur_f % eval_stride == 0 or best_bgr is None:
            h, w = bgr.shape[:2]
            small = cv2.resize(bgr, (320, max(160, int(320 * h / max(w, 1)))), interpolation=cv2.INTER_AREA)
            sharp = compute_sharpness(small)
            if sharp > best_sharp:
                best_sharp = sharp
                best_bgr = bgr
                best_ts = cur_f / fps
                best_thumb = cv2.cvtColor(cv2.resize(small, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        cur_f += 1
        if cur_f >= next_boundary:
            _flush_window(force=(len(keyframe_records) == 0))
            win_idx += 1
            next_boundary = (win_idx + 1) * window_size

    _flush_window(force=True)
    cap.release()

    if len(keyframe_records) < 3:
        raise RuntimeError(f"Video too short or unreadable ({len(keyframe_records)} frames extracted).")

    # Build 6-panel contact sheet directly from saved JPEGs (O(1) RAM)
    picks = np.linspace(0, len(keyframe_records) - 1, min(6, len(keyframe_records)), dtype=int)
    preview_bgrs = [cv2.imread(str(keyframe_records[int(i)][0]), cv2.IMREAD_COLOR) for i in picks]
    preview_bgrs = [im for im in preview_bgrs if im is not None]
    _save_preview_contact_sheet(preview_bgrs, work_dir / "preview_grid.jpg")

    actual_total = max(total_frames, cur_f)
    meta["num_total_frames"] = actual_total
    meta["num_keyframes"] = len(keyframe_records)
    meta["skipped_static_windows"] = skipped_static
    meta["duration_s"] = round(float(actual_total / fps) if actual_total > 0 else meta.get("duration_s", 0.0), 2)
    return source_mp4, keyframe_records, meta


def prepare_image_dir_keyframes(
    image_root: Path,
    work_dir: Path,
    *,
    num_keyframes: int | None = None,
) -> tuple[list[tuple[Path, float]], dict[str, Any]]:
    """Ingest a pure-RGB multi-view image directory (e.g. Mip-NeRF 360 / DL3DV-10K) into DA3 keyframes.

    Prefers `images_2/` (~1550px crisp DSLR scale) when present to preserve high OCR/texture detail
    without 4K decoding overhead, falling back to `images/`, `rgb/`, or `image_root` directly.
    """
    import re

    root = Path(image_root).resolve()
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    chosen_dir = root
    for sub in ("images_2", "images", "rgb", "color"):
        cand = root / sub
        if cand.is_dir() and any(p.suffix.lower() in exts for p in cand.iterdir() if p.is_file()):
            chosen_dir = cand
            break

    def _nat_key(p: Path) -> tuple[tuple[int, int | str], ...]:
        parts = re.split(r"(\d+)", p.stem)
        return tuple((0, int(tok)) if tok.isdigit() else (1, tok.lower()) for tok in parts)

    all_imgs = sorted(
        [p for p in chosen_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=_nat_key,
    )
    if len(all_imgs) < 3:
        raise RuntimeError(f"Need at least 3 RGB images in {chosen_dir}, found {len(all_imgs)}")

    if num_keyframes is not None and num_keyframes > 0 and len(all_imgs) > num_keyframes:
        idx = np.linspace(0, len(all_imgs) - 1, num_keyframes, dtype=int)
        selected = [all_imgs[int(i)] for i in idx]
    else:
        selected = all_imgs

    sample = cv2.imread(str(selected[0]), cv2.IMREAD_COLOR)
    h, w = (sample.shape[:2] if sample is not None else (0, 0))
    keyframe_records: list[tuple[Path, float]] = [
        (p, round(float(i) * 0.5, 3)) for i, p in enumerate(selected)
    ]

    picks = np.linspace(0, len(selected) - 1, min(6, len(selected)), dtype=int)
    preview_bgrs = [cv2.imread(str(selected[int(i)]), cv2.IMREAD_COLOR) for i in picks]
    preview_bgrs = [im for im in preview_bgrs if im is not None]
    _save_preview_contact_sheet(preview_bgrs, work_dir / "preview_grid.jpg")

    meta: dict[str, Any] = {
        "image_dir": str(chosen_dir),
        "width": int(w),
        "height": int(h),
        "num_total_frames": len(all_imgs),
        "num_keyframes": len(selected),
        "duration_s": round(float(len(selected)) * 0.5, 2),
    }
    return keyframe_records, meta


def _save_preview_contact_sheet(bgr_frames: list[np.ndarray], out_path: Path) -> None:
    if not bgr_frames:
        return
    picks = np.linspace(0, len(bgr_frames) - 1, min(6, len(bgr_frames)), dtype=int)
    tw, th = 320, 200
    cols, rows = 3, 2
    canvas = np.full((rows * th, cols * tw, 3), 24, dtype=np.uint8)
    for k, idx in enumerate(picks):
        r, c = divmod(k, cols)
        im = bgr_frames[int(idx)]
        h, w = im.shape[:2]
        scale = min(tw / max(w, 1), th / max(h, 1))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = c * tw + (tw - nw) // 2
        y0 = r * th + (th - nh) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


# ---------------------------------------------------------------------------
# DA3-LARGE-1.1 Multi-View Geometry, Gravity & Metric Calibration (NO TSDF)
# ---------------------------------------------------------------------------

def _load_da3_model(da3_weights: Path, da3_repo: Path, device: str):
    src_dir = da3_repo.resolve() / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"depth-anything-3 source repo not found at {src_dir}")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    for mod_name, attr_name in (
        ("depth_anything_3.utils.export", "export"),
        ("depth_anything_3.utils.pose_align", "align_poses_umeyama"),
    ):
        if mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            setattr(stub, attr_name, lambda *a, **kw: None)
            sys.modules[mod_name] = stub

    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(str(da3_weights)).to(device).eval()
    return model


def _rotation_aligning_vec_to_z(vec: np.ndarray) -> np.ndarray:
    """Return a 3x3 proper rotation matrix R such that R @ unit(vec) = [0, 0, 1]."""
    v = np.asarray(vec, dtype=np.float64)
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-8:
        return np.eye(3, dtype=np.float64)
    v = v / nrm
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(v, target), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(v, target)
    s = float(np.linalg.norm(axis))
    axis /= s
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    R = np.eye(3) + s * K + (1.0 - dot) * (K @ K)
    return orthonormalize_rotation(R)


def _ransac_horizontal_floor_plane(
    pts: np.ndarray,
    z_init: np.ndarray,
    *,
    max_tilt_deg: float = 28.0,
    n_iters: int = 360,
    seed: int = 42,
) -> tuple[np.ndarray, float, float] | None:
    """Fit the dominant horizontal support plane near the lower half of `pts`."""
    if len(pts) < 300:
        return None
    z_init = z_init / max(float(np.linalg.norm(z_init)), 1e-8)
    z_proj = pts @ z_init
    z_lo, z_hi = float(np.percentile(z_proj, 2)), float(np.percentile(z_proj, 98))
    span = max(z_hi - z_lo, 1e-3)
    low_mask = z_proj <= (z_lo + 0.42 * span)
    cand = pts[low_mask]
    if len(cand) < 180:
        return None
    if len(cand) > 36000:
        rng = np.random.default_rng(seed)
        cand = cand[rng.choice(len(cand), 36000, replace=False)]

    cos_lim = math.cos(math.radians(max_tilt_deg))
    tol = max(0.015, 0.028 * span)
    rng = np.random.default_rng(seed)
    n_cand = len(cand)

    best_inliers = 0
    best_n: np.ndarray | None = None
    best_d = 0.0
    for _ in range(n_iters):
        idx = rng.choice(n_cand, 3, replace=False)
        p0, p1, p2 = cand[idx[0]], cand[idx[1]], cand[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nrm = float(np.linalg.norm(n))
        if nrm < 1e-7:
            continue
        n = n / nrm
        if float(np.dot(n, z_init)) < 0:
            n = -n
        if float(np.dot(n, z_init)) < cos_lim:
            continue
        d = -float(np.dot(n, p0))
        dist = np.abs(cand @ n + d)
        inliers = int(np.sum(dist < tol))
        if inliers > best_inliers:
            best_inliers = inliers
            best_n = n
            best_d = d

    if best_n is None:
        return None
    ratio = best_inliers / float(n_cand)
    if ratio < 0.12:
        return None

    inlier_pts = cand[np.abs(cand @ best_n + best_d) < tol]
    ctr = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - ctr, full_matrices=False)
    n_ref = vt[-1]
    if float(np.dot(n_ref, z_init)) < 0:
        n_ref = -n_ref
    if float(np.dot(n_ref, z_init)) < cos_lim:
        n_ref = best_n
    d_ref = -float(np.dot(n_ref, ctr))
    return n_ref / max(float(np.linalg.norm(n_ref)), 1e-8), d_ref, ratio


def _estimate_manhattan_yaw_from_points(pts_w: np.ndarray) -> float:
    if len(pts_w) < 100:
        return 0.0
    xy = pts_w[:, :2] - np.median(pts_w[:, :2], axis=0)
    if len(xy) > 25000:
        rng = np.random.default_rng(7)
        xy = xy[rng.choice(len(xy), 25000, replace=False)]
    cov = np.cov(xy.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    return float(math.atan2(principal[1], principal[0]))


# ---------------------------------------------------------------------------
# Sim(3) Algebra, Overlapping Submap Stitching, Loop Closure & Pose Graph
# ---------------------------------------------------------------------------

@dataclass
class Sim3:
    """3D Similarity transform acting on points as `p' = scale * (R @ p) + t`."""

    scale: float
    R: np.ndarray  # (3, 3) proper rotation
    t: np.ndarray  # (3,) translation

    @staticmethod
    def identity() -> "Sim3":
        return Sim3(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    def compose(self, other: "Sim3") -> "Sim3":
        s = float(self.scale * other.scale)
        R = orthonormalize_rotation(self.R @ other.R)
        t = self.scale * (self.R @ other.t) + self.t
        return Sim3(s, R, t)

    def inverse(self) -> "Sim3":
        inv_s = 1.0 / max(float(self.scale), 1e-12)
        R_t = self.R.T
        return Sim3(inv_s, R_t, -inv_s * (R_t @ self.t))

    def apply_points(self, pts: np.ndarray) -> np.ndarray:
        return (pts @ self.R.T) * float(self.scale) + self.t[None, :]

    def apply_pose_c2w(self, c2w: np.ndarray) -> np.ndarray:
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = orthonormalize_rotation(self.R @ c2w[:3, :3])
        out[:3, 3] = float(self.scale) * (self.R @ c2w[:3, 3]) + self.t
        return out


@dataclass
class Sim3Edge:
    """Relative Sim(3) constraint mapping `src` submap coordinates into `dst` submap coordinates."""

    src: int
    dst: int
    T_dst_src: Sim3
    weight: float = 1.0
    is_loop: bool = False
    anchor_src: np.ndarray | None = None  # characteristic 3D point in src submap frame


@dataclass
class SubmapResult:
    """Lightweight metadata + on-disk depth/conf cache for one DA3 submap."""

    submap_idx: int
    frame_indices: list[int]  # global keyframe indices
    c2w: np.ndarray  # (M, 4, 4) float64 in submap local coordinates
    intrinsics: np.ndarray  # (M, 3, 3) float64 at (hd, wd)
    depth_hw: tuple[int, int]
    cache_path: Path  # .npz storing float16 depth (M, hd, wd) and conf (M, hd, wd)
    median_depth: float
    anchor_pt: np.ndarray  # (3,) mean camera center in local submap coords


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Sim3:
    """Closed-form Umeyama Sim(3) minimizing `|| s * R @ src + t - dst ||^2`."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 3 or src.shape != dst.shape:
        raise ValueError(f"Invalid shapes for Umeyama Sim(3): {src.shape} vs {dst.shape}")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    var_s = float(np.mean(np.sum(sc * sc, axis=1)))
    if var_s < 1e-12:
        raise ValueError("Degenerate zero-variance source points for Sim(3)")
    cov = (dc.T @ sc) / float(len(src))
    u, d, vt = np.linalg.svd(cov)
    s_diag = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_diag[2, 2] = -1.0
    R = orthonormalize_rotation(u @ s_diag @ vt)
    scale = float(np.sum(d * np.diag(s_diag)) / var_s)
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError(f"Degenerate Sim(3) scale={scale}")
    t = mu_d - scale * (R @ mu_s)
    return Sim3(scale, R, t)


def ransac_umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    iters: int = 400,
    rel_inlier_thresh: float = 0.08,
    seed: int = 42,
) -> tuple[Sim3, float, float]:
    """RANSAC-robust Sim(3) alignment returning `(T_dst_src, inlier_ratio, normalized_rmse)`."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 4:
        T = umeyama_sim3(src, dst)
        pred = T.apply_points(src)
        err = np.linalg.norm(pred - dst, axis=1)
        scale_ref = max(float(np.linalg.norm(dst - dst.mean(axis=0), axis=1).mean()), 1e-3)
        return T, 1.0, float(np.sqrt(np.mean(err ** 2)) / scale_ref)

    dst_spread = max(float(np.median(np.linalg.norm(dst - np.median(dst, axis=0), axis=1))), 1e-3)
    abs_thresh = max(0.015, rel_inlier_thresh * dst_spread)
    rng = np.random.default_rng(seed)

    # Subsample RANSAC scoring set if very dense for blazing speed
    if n > 2500:
        eval_idx = rng.choice(n, 2500, replace=False)
        src_eval, dst_eval = src[eval_idx], dst[eval_idx]
    else:
        src_eval, dst_eval = src, dst

    best_cnt = -1
    best_err = float("inf")
    best_inliers = np.ones(len(src_eval), dtype=bool)
    n_eval = len(src_eval)

    for _ in range(iters):
        pick = rng.choice(n_eval, 4, replace=False)
        try:
            cand = umeyama_sim3(src_eval[pick], dst_eval[pick])
        except ValueError:
            continue
        if cand.scale < 0.05 or cand.scale > 20.0:
            continue
        pred = cand.apply_points(src_eval)
        errs = np.linalg.norm(pred - dst_eval, axis=1)
        inl = errs < abs_thresh
        cnt = int(inl.sum())
        mean_e = float(errs[inl].mean()) if cnt > 0 else float("inf")
        if cnt > best_cnt or (cnt == best_cnt and mean_e < best_err):
            best_cnt = cnt
            best_err = mean_e
            best_inliers = inl

    if best_cnt < 4:
        T = umeyama_sim3(src_eval, dst_eval)
    else:
        T = umeyama_sim3(src_eval[best_inliers], dst_eval[best_inliers])

    # Final polish on ALL full-set inliers
    errs_all = np.linalg.norm(T.apply_points(src) - dst, axis=1)
    inl_all = errs_all < abs_thresh
    if int(inl_all.sum()) >= 6:
        try:
            T = umeyama_sim3(src[inl_all], dst[inl_all])
            errs_all = np.linalg.norm(T.apply_points(src) - dst, axis=1)
            inl_all = errs_all < abs_thresh
        except ValueError:
            pass

    inlier_ratio = float(np.mean(inl_all))
    rmse_in = float(np.sqrt(np.mean(errs_all[inl_all] ** 2))) if np.any(inl_all) else float(np.sqrt(np.mean(errs_all ** 2)))
    norm_rmse = rmse_in / dst_spread
    return T, inlier_ratio, norm_rmse


def plan_overlapping_submaps(
    n_frames: int,
    submap_size: int = 56,
    overlap: int = 14,
) -> list[list[int]]:
    """Partition `[0, n_frames)` into overlapping index windows with no tiny degenerate tail."""
    if n_frames <= 0:
        return []
    win = max(8, int(submap_size))
    ov = max(4, min(int(overlap), win // 2))
    if n_frames <= win:
        return [list(range(n_frames))]

    stride = max(1, win - ov)
    windows: list[list[int]] = []
    start = 0
    while start < n_frames:
        end = min(n_frames, start + win)
        if end == n_frames and (end - start) < win:
            start = max(0, n_frames - win)
            win_list = list(range(start, n_frames))
            if not windows or windows[-1] != win_list:
                windows.append(win_list)
            break
        windows.append(list(range(start, end)))
        if end >= n_frames:
            break
        start += stride
    return windows


def _backproject_shared_points(
    sub_src: SubmapResult,
    sub_dst: SubmapResult,
    *,
    grid_pts_per_frame: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """Build pixel-exact 3D-to-3D correspondences (plus camera centers) across shared frames."""
    src_map = {gf: li for li, gf in enumerate(sub_src.frame_indices)}
    dst_map = {gf: li for li, gf in enumerate(sub_dst.frame_indices)}
    shared = sorted(set(src_map.keys()) & set(dst_map.keys()))
    if not shared:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    with np.load(sub_src.cache_path) as d_src_npz:
        depths_s = d_src_npz["depth"].astype(np.float32)
        confs_s = d_src_npz["conf"].astype(np.float32)
    with np.load(sub_dst.cache_path) as d_dst_npz:
        depths_d = d_dst_npz["depth"].astype(np.float32)
        confs_d = d_dst_npz["conf"].astype(np.float32)

    hd, wd = depths_s.shape[1], depths_s.shape[2]
    stride = max(4, int(round(math.sqrt((hd * wd) / float(max(grid_pts_per_frame, 32))))))

    pts_s_list: list[np.ndarray] = []
    pts_d_list: list[np.ndarray] = []

    for gf in shared:
        ls = src_map[gf]
        ld = dst_map[gf]

        # Include camera centers (weighted 3x via repetition to stabilize camera trajectory directly)
        cs = sub_src.c2w[ls, :3, 3]
        cd = sub_dst.c2w[ld, :3, 3]
        pts_s_list.append(np.repeat(cs[None, :], 3, axis=0))
        pts_d_list.append(np.repeat(cd[None, :], 3, axis=0))

        ds_map = depths_s[ls]
        dd_map = depths_d[ld]
        cs_map = confs_s[ls]
        cd_map = confs_d[ld]
        if dd_map.shape != ds_map.shape:
            dd_map = cv2.resize(dd_map, (wd, hd), interpolation=cv2.INTER_LINEAR)
            cd_map = cv2.resize(cd_map, (wd, hd), interpolation=cv2.INTER_LINEAR)

        ds_sub = ds_map[::stride, ::stride]
        dd_sub = dd_map[::stride, ::stride]
        cs_sub = cs_map[::stride, ::stride]
        cd_sub = cd_map[::stride, ::stride]

        c_cut_s = float(np.percentile(cs_sub, 35))
        c_cut_d = float(np.percentile(cd_sub, 35))
        ok = (ds_sub > 0.05) & (dd_sub > 0.05) & (cs_sub >= c_cut_s) & (cd_sub >= c_cut_d)
        if not np.any(ok):
            continue

        vv, uu = np.nonzero(ok)
        u = uu.astype(np.float64) * stride
        v = vv.astype(np.float64) * stride

        Ks = sub_src.intrinsics[ls]
        Kd = sub_dst.intrinsics[ld]
        zs = ds_sub[ok].astype(np.float64)
        zd = dd_sub[ok].astype(np.float64)

        xs_c = np.stack([(u - Ks[0, 2]) * zs / Ks[0, 0], (v - Ks[1, 2]) * zs / Ks[1, 1], zs], axis=-1)
        xd_c = np.stack([(u - Kd[0, 2]) * zd / Kd[0, 0], (v - Kd[1, 2]) * zd / Kd[1, 1], zd], axis=-1)

        ps_w = xs_c @ sub_src.c2w[ls, :3, :3].T + sub_src.c2w[ls, :3, 3][None, :]
        pd_w = xd_c @ sub_dst.c2w[ld, :3, :3].T + sub_dst.c2w[ld, :3, 3][None, :]
        pts_s_list.append(ps_w)
        pts_d_list.append(pd_w)

    if not pts_s_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(pts_s_list, axis=0), np.concatenate(pts_d_list, axis=0)


def optimize_sim3_pose_graph(
    n_submaps: int,
    edges: list[Sim3Edge],
    init_globals: list[Sim3],
    *,
    max_nfev: int = 200,
) -> list[Sim3]:
    """Optimize global submap Sim(3) transforms `{G_0=I, G_1, ..., G_{M-1}}` with Huber/soft-L1 loss.

    Eliminates accumulated scale/yaw/translation drift across whole-floor corridors & multi-room loops.
    """
    if n_submaps <= 1 or not edges:
        return list(init_globals)
    has_loops = any(e.is_loop for e in edges)
    if not has_loops:
        return list(init_globals)

    base = list(init_globals)
    x0 = np.zeros((n_submaps - 1) * 7, dtype=np.float64)

    def _unpack(x: np.ndarray) -> list[Sim3]:
        out = [base[0]]
        for k in range(1, n_submaps):
            seg = x[(k - 1) * 7 : k * 7]
            dR = Rotation.from_rotvec(seg[0:3]).as_matrix()
            dt = seg[3:6]
            ds = float(np.exp(np.clip(seg[6], -2.5, 2.5)))
            bk = base[k]
            out.append(Sim3(bk.scale * ds, orthonormalize_rotation(dR @ bk.R), bk.t + dt))
        return out

    def _residuals(x: np.ndarray) -> np.ndarray:
        G = _unpack(x)
        res_parts: list[np.ndarray] = []
        for e in edges:
            pred = G[e.dst].compose(e.T_dst_src)
            cur = G[e.src]
            # Rotation residual in radians
            r_err = Rotation.from_matrix(orthonormalize_rotation(pred.R.T @ cur.R)).as_rotvec()
            # Scale log-ratio residual
            s_err = math.log(max(cur.scale, 1e-9) / max(pred.scale, 1e-9))
            # Scale-invariant 3D position residual at submap src's anchor center
            anchor = e.anchor_src if e.anchor_src is not None else np.zeros(3, dtype=np.float64)
            p_cur = cur.apply_points(anchor[None, :])[0]
            p_pred = pred.apply_points(anchor[None, :])[0]
            t_err = (pred.R.T @ (p_cur - p_pred)) / max(pred.scale, 1e-6)
            w = math.sqrt(max(e.weight, 1e-4))
            res_parts.append(
                w * np.array([r_err[0], r_err[1], r_err[2], t_err[0], t_err[1], t_err[2], 1.5 * s_err], dtype=np.float64)
            )
        return np.concatenate(res_parts, axis=0)

    sol = least_squares(
        _residuals,
        x0,
        method="trf",
        loss="soft_l1",
        f_scale=0.12,
        max_nfev=max_nfev,
    )
    return _unpack(sol.x)


def _blend_rotations_chordal(rotations: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted chordal L2 mean on SO(3) via SVD."""
    M = np.zeros((3, 3), dtype=np.float64)
    for R, w in zip(rotations, weights):
        M += float(w) * R
    u, _, vt = np.linalg.svd(M)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1.0
        R = u @ vt
    return orthonormalize_rotation(R)


def _detect_visual_loop_candidates(
    rgb_paths: list[Path],
    windows: list[list[int]],
    dinov3_weights: Path,
    device: str,
    *,
    min_submap_gap: int = 2,
    min_cos_sim: float = 0.68,
    max_candidates: int = 12,
) -> list[tuple[int, int, int, int, float]]:
    """Find non-adjacent `(sub_a, sub_b, frame_a, frame_b, sim)` visual loop-closure candidates via DINOv3."""
    if len(windows) < min_submap_gap + 1 or not dinov3_weights.is_dir():
        return []
    try:
        from PIL import Image as _PILImage
        from transformers import AutoImageProcessor, AutoModel
        import torch.nn.functional as _F

        torch_dev = torch.device(device if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if torch_dev.type == "cuda" else torch.float32
        proc = AutoImageProcessor.from_pretrained(str(dinov3_weights), local_files_only=True)
        model = AutoModel.from_pretrained(str(dinov3_weights), dtype=dtype, local_files_only=True).to(torch_dev).eval()

        feats_list: list[np.ndarray] = []
        batch_size = 48
        with torch.inference_mode():
            for s in range(0, len(rgb_paths), batch_size):
                imgs = [_PILImage.open(p).convert("RGB") for p in rgb_paths[s : s + batch_size]]
                inp = proc(images=imgs, size={"height": 224, "width": 224}, do_center_crop=False, return_tensors="pt")
                pv = inp["pixel_values"].to(torch_dev)
                with torch.autocast(torch_dev.type, dtype=dtype, enabled=torch_dev.type == "cuda"):
                    out = model(pixel_values=pv)
                cls_f = _F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1)
                feats_list.append(cls_f.cpu().numpy())
        del model, proc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    except Exception as exc:
        print(f"[stage1/loop] DINOv3 loop detection skipped: {exc}", flush=True)
        return []

    feats = np.concatenate(feats_list, axis=0)  # (N, D)
    sim_mat = feats @ feats.T  # (N, N)

    # Map each frame to its primary submap (the submap where it is most interior)
    frame_owner: dict[int, int] = {}
    frame_margin: dict[int, int] = {}
    for si, win in enumerate(windows):
        n_w = len(win)
        for pos, gf in enumerate(win):
            margin = min(pos, n_w - 1 - pos)
            if gf not in frame_owner or margin > frame_margin[gf]:
                frame_owner[gf] = si
                frame_margin[gf] = margin

    best_per_pair: dict[tuple[int, int], tuple[float, int, int]] = {}
    n_f = len(rgb_paths)
    for i in range(n_f):
        sa = frame_owner.get(i)
        if sa is None:
            continue
        row = sim_mat[i]
        for j in range(i + 1, n_f):
            sb = frame_owner.get(j)
            if sb is None or (sb - sa) < min_submap_gap:
                continue
            sc = float(row[j])
            if sc < min_cos_sim:
                continue
            key = (sa, sb)
            prev = best_per_pair.get(key)
            if prev is None or sc > prev[0]:
                best_per_pair[key] = (sc, i, j)

    ranked = sorted(
        [(sa, sb, fa, fb, sc) for (sa, sb), (sc, fa, fb) in best_per_pair.items()],
        key=lambda x: -x[4],
    )
    return ranked[:max_candidates]


def _run_da3_on_indices(
    model,
    rgb_paths: list[Path],
    frame_indices: list[int],
    cache_path: Path,
    submap_idx: int,
    da3_process_res: int,
) -> SubmapResult:
    """Run DA3 inference on a subset of frames and cache depth/conf to `cache_path` (.npz)."""
    imgs_rgb = [
        cv2.cvtColor(cv2.imread(str(rgb_paths[gi]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for gi in frame_indices
    ]
    with torch.no_grad():
        pred = model.inference(imgs_rgb, process_res=da3_process_res)
    depths = np.asarray(pred.depth, dtype=np.float32)
    confs = np.asarray(pred.conf, dtype=np.float32)
    ext_w2c = np.asarray(pred.extrinsics, dtype=np.float64)
    K_da3 = np.asarray(pred.intrinsics, dtype=np.float64)
    del pred, imgs_rgb

    m_f, hd, wd = depths.shape
    c2w = np.empty((m_f, 4, 4), dtype=np.float64)
    for li in range(m_f):
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = ext_w2c[li]
        c2w[li] = np.linalg.inv(T)

    valid_d = depths[depths > 0.05]
    med_d = float(np.median(valid_d)) if valid_d.size > 0 else 0.55
    anchor = c2w[:, :3, 3].mean(axis=0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        depth=depths.astype(np.float16),
        conf=confs.astype(np.float16),
    )
    return SubmapResult(
        submap_idx=submap_idx,
        frame_indices=list(frame_indices),
        c2w=c2w,
        intrinsics=K_da3,
        depth_hw=(hd, wd),
        cache_path=cache_path,
        median_depth=med_d,
        anchor_pt=anchor,
    )


def _overlap_frame_weight(local_pos: int, win_len: int, is_first_submap: bool, is_last_submap: bool, overlap: int) -> float:
    """Raised-cosine interior weighting so overlapping submaps blend smoothly with zero seam jump."""
    w = 1.0
    if not is_first_submap and local_pos < overlap:
        w = min(w, 0.5 * (1.0 - math.cos(math.pi * (local_pos + 0.5) / float(max(overlap, 1)))))
    dist_end = (win_len - 1) - local_pos
    if not is_last_submap and dist_end < overlap:
        w = min(w, 0.5 * (1.0 - math.cos(math.pi * (dist_end + 0.5) / float(max(overlap, 1)))))
    return max(w, 1e-3)


def reconstruct_da3_rgbd_dataset(
    keyframe_records: list[tuple[Path, float]],
    work_dir: Path,
    *,
    scene_id: str,
    scene_type: str = "indoor",
    device: str = "cuda",
    da3_process_res: int = 504,
    da3_weights: Path = Path("playground/Pretrained/DA3-LARGE-1.1"),
    da3_repo: Path = Path("playground/repos/depth-anything-3"),
    submap_size: int = 56,
    submap_overlap: int = 14,
    enable_loop_closure: bool = True,
    dinov3_weights: Path = Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m"),
) -> tuple[PhoneRGBDDataset, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run DA3-LARGE-1.1 (single-pass or overlapping submaps + Sim(3) loop closure) -> metric Z-up dataset."""
    t0 = time.perf_counter()
    rgb_paths = [p for p, _ in keyframe_records]
    timestamps = [ts for _, ts in keyframe_records]
    n_frames = len(rgb_paths)

    submap_dir = work_dir / "da3_submaps"
    submap_dir.mkdir(parents=True, exist_ok=True)

    windows = plan_overlapping_submaps(n_frames, submap_size=submap_size, overlap=submap_overlap)
    n_submaps = len(windows)
    loop_edges_accepted = 0

    model = _load_da3_model(da3_weights, da3_repo, device)
    submaps: list[SubmapResult] = []
    loop_edges: list[Sim3Edge] = []
    try:
        for si, win in enumerate(windows):
            t_s = time.perf_counter()
            sm = _run_da3_on_indices(
                model,
                rgb_paths,
                win,
                submap_dir / f"submap_{si:03d}.npz",
                submap_idx=si,
                da3_process_res=da3_process_res,
            )
            submaps.append(sm)
            if n_submaps > 1:
                print(
                    f"[stage1/da3] Submap {si + 1}/{n_submaps} (frames {win[0]}..{win[-1]}, {len(win)}f) "
                    f"done in {time.perf_counter() - t_s:.1f}s",
                    flush=True,
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Sequential Sim(3) stitching edges
        seq_edges: list[Sim3Edge] = []
        init_globals: list[Sim3] = [Sim3.identity()]
        for si in range(n_submaps - 1):
            ps, pd = _backproject_shared_points(submaps[si + 1], submaps[si])
            if len(ps) >= 6:
                T_dst_src, inl_r, norm_e = ransac_umeyama_sim3(ps, pd)
            else:
                T_dst_src, inl_r, norm_e = Sim3.identity(), 0.0, 1.0
            print(
                f"[stage1/da3] Stitch submap {si + 1}->{si}: scale={T_dst_src.scale:.3f}, "
                f"inliers={inl_r:.2f}, norm_rmse={norm_e:.3f} ({len(ps)} pts)",
                flush=True,
            )
            seq_edges.append(
                Sim3Edge(
                    src=si + 1,
                    dst=si,
                    T_dst_src=T_dst_src,
                    weight=1.0,
                    is_loop=False,
                    anchor_src=submaps[si + 1].anchor_pt,
                )
            )
            init_globals.append(init_globals[-1].compose(T_dst_src))

        # Loop closure detection & mini-DA3 bridge geometric verification for whole-floor scans
        if n_submaps >= 3 and enable_loop_closure:
            loop_cands = _detect_visual_loop_candidates(
                rgb_paths,
                windows,
                dinov3_weights=dinov3_weights,
                device=device,
            )
            for lc_i, (sa, sb, fa, fb, cos_sim) in enumerate(loop_cands):
                wa = submaps[sa].frame_indices
                wb = submaps[sb].frame_indices
                pa = wa.index(fa) if fa in wa else len(wa) // 2
                pb = wb.index(fb) if fb in wb else len(wb) // 2
                half_b = 4
                br_a = wa[max(0, pa - half_b) : min(len(wa), pa + half_b)]
                br_b = wb[max(0, pb - half_b) : min(len(wb), pb + half_b)]
                br_frames = list(dict.fromkeys(br_a + br_b))
                if len(br_frames) < 8:
                    continue
                bridge_sm = _run_da3_on_indices(
                    model,
                    rgb_paths,
                    br_frames,
                    submap_dir / f"loop_bridge_{lc_i:02d}.npz",
                    submap_idx=-(lc_i + 1),
                    da3_process_res=da3_process_res,
                )
                pa_s, pa_d = _backproject_shared_points(bridge_sm, submaps[sa])
                pb_s, pb_d = _backproject_shared_points(bridge_sm, submaps[sb])
                if len(pa_s) < 20 or len(pb_s) < 20:
                    continue
                T_a_B, inl_a, err_a = ransac_umeyama_sim3(pa_s, pa_d)
                T_b_B, inl_b, err_b = ransac_umeyama_sim3(pb_s, pb_d)
                s_ratio = T_a_B.scale / max(T_b_B.scale, 1e-6)
                if (
                    inl_a >= 0.45
                    and inl_b >= 0.45
                    and err_a <= 0.14
                    and err_b <= 0.14
                    and 0.35 <= s_ratio <= 2.85
                ):
                    T_a_b = T_a_B.compose(T_b_B.inverse())
                    loop_edges.append(
                        Sim3Edge(
                            src=sb,
                            dst=sa,
                            T_dst_src=T_a_b,
                            weight=1.5 * min(inl_a, inl_b),
                            is_loop=True,
                            anchor_src=submaps[sb].anchor_pt,
                        )
                    )
                    loop_edges_accepted += 1
                    print(
                        f"[stage1/loop] Verified loop {sb}->{sa} (frames {fb}->{fa}, sim={cos_sim:.2f}): "
                        f"inl=({inl_a:.2f},{inl_b:.2f}), rmse=({err_a:.3f},{err_b:.3f}), scale={T_a_b.scale:.3f}",
                        flush=True,
                    )
                bridge_sm.cache_path.unlink(missing_ok=True)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    global_sim3 = optimize_sim3_pose_graph(n_submaps, seq_edges + loop_edges, init_globals)

    # Blend global poses & intrinsics for every frame and accumulate stratified 3D points for floor alignment
    frame_memberships: list[list[tuple[int, int, float]]] = [[] for _ in range(n_frames)]
    for si, sm in enumerate(submaps):
        wlen = len(sm.frame_indices)
        for li, gf in enumerate(sm.frame_indices):
            wt = _overlap_frame_weight(li, wlen, si == 0, si == n_submaps - 1, submap_overlap)
            frame_memberships[gf].append((si, li, wt))

    c2w_raw: list[np.ndarray] = []
    K_global: list[np.ndarray] = []
    depth_hw_global: list[tuple[int, int]] = []
    cam_ups: list[np.ndarray] = []

    for gf in range(n_frames):
        mems = frame_memberships[gf]
        rots = []
        trans = []
        Ks = []
        ws = []
        for si, li, wt in mems:
            pose_g = global_sim3[si].apply_pose_c2w(submaps[si].c2w[li])
            rots.append(pose_g[:3, :3])
            trans.append(pose_g[:3, 3])
            Ks.append(submaps[si].intrinsics[li])
            ws.append(wt)
        w_sum = sum(ws)
        ws_n = [w / w_sum for w in ws]
        c2w_f = np.eye(4, dtype=np.float64)
        c2w_f[:3, :3] = _blend_rotations_chordal(rots, ws_n)
        c2w_f[:3, 3] = sum(w * t for w, t in zip(ws_n, trans))
        K_f = sum(w * K for w, K in zip(ws_n, Ks))
        c2w_raw.append(c2w_f)
        K_global.append(K_f)
        depth_hw_global.append(submaps[mems[0][0]].depth_hw)
        cam_ups.append(-c2w_f[:3, 1])

    z_init = np.mean(np.asarray(cam_ups, dtype=np.float64), axis=0)
    z_init = z_init / max(float(np.linalg.norm(z_init)), 1e-8)

    # Stratified sampling across ALL submaps (capped per frame so 1000 frames stays lightweight)
    sample_pts: list[np.ndarray] = []
    sample_depths: list[float] = []
    target_pts_per_frame = max(60, min(600, 48000 // max(n_frames, 1)))

    # Process submap-by-submap so only 1 submap's depth cache is loaded into RAM at a time!
    for si, sm in enumerate(submaps):
        with np.load(sm.cache_path) as npz:
            d_arr = npz["depth"].astype(np.float32)
            c_arr = npz["conf"].astype(np.float32)
        scale_si = float(global_sim3[si].scale)
        hd, wd = d_arr.shape[1], d_arr.shape[2]
        stride = max(4, int(round(math.sqrt((hd * wd) / float(target_pts_per_frame)))))
        for li, gf in enumerate(sm.frame_indices):
            # Sample each frame once from its highest-weight owner submap
            owner_si = max(frame_memberships[gf], key=lambda x: x[2])[0]
            if owner_si != si:
                continue
            d = d_arr[li, ::stride, ::stride] * scale_si
            c = c_arr[li, ::stride, ::stride]
            ok = (d > 0.05) & (c >= max(1.1, float(np.percentile(c, 25))))
            if not np.any(ok):
                continue
            K = K_global[gf]
            vv, uu = np.nonzero(ok)
            u = uu.astype(np.float64) * stride
            v = vv.astype(np.float64) * stride
            z = d[ok].astype(np.float64)
            sample_depths.append(float(np.median(z)))
            x = (u - K[0, 2]) * z / K[0, 0]
            y = (v - K[1, 2]) * z / K[1, 1]
            pts_w = (np.stack([x, y, z], axis=-1) @ c2w_raw[gf][:3, :3].T) + c2w_raw[gf][:3, 3][None, :]
            sample_pts.append(pts_w)

    pts_raw_all = np.concatenate(sample_pts, axis=0) if sample_pts else np.zeros((0, 3), dtype=np.float64)
    med_raw_depth = float(np.median(sample_depths)) if sample_depths else 0.55

    floor_fit = (
        _ransac_horizontal_floor_plane(pts_raw_all, z_init, max_tilt_deg=18.0)
        if scene_type == "indoor"
        else None
    )
    if floor_fit is not None:
        z_up, floor_d, floor_inlier_ratio = floor_fit
    else:
        z_up = z_init
        floor_d = None
        floor_inlier_ratio = 0.0

    R_align = _rotation_aligning_vec_to_z(z_up)
    pts_rot = pts_raw_all @ R_align.T if len(pts_raw_all) > 0 else np.zeros((0, 3))
    cams_rot = np.array([R_align @ T[:3, 3] for T in c2w_raw], dtype=np.float64)

    if floor_fit is not None and floor_d is not None:
        z_floor_raw = float(-floor_d)
    elif len(pts_rot) > 0:
        z_floor_raw = float(np.percentile(pts_rot[:, 2], 2))
    else:
        z_floor_raw = 0.0

    raw_cam_h = float(np.median(cams_rot[:, 2]) - z_floor_raw)
    if scene_type == "indoor" and floor_fit is not None and raw_cam_h > 0.05:
        metric_scale = float(np.clip(1.35 / raw_cam_h, 0.25, 25.0))
        scale_method = "floor_camera_height_1.35m"
    else:
        target_depth = 1.85 if scene_type == "indoor" else 1.15
        metric_scale = float(np.clip(target_depth / max(med_raw_depth, 0.08), 0.25, 20.0))
        scale_method = f"median_depth_{target_depth:.2f}m"

    cam_fwds_z = np.array([(R_align @ T[:3, 2]) for T in c2w_raw], dtype=np.float64)
    mean_fwd_xy = np.mean(cam_fwds_z[:, :2], axis=0)
    if n_submaps == 1 and float(np.linalg.norm(mean_fwd_xy)) > 0.15:
        yaw_to_plus_y = math.atan2(mean_fwd_xy[1], mean_fwd_xy[0]) - math.pi / 2.0
    else:
        yaw_to_plus_y = _estimate_manhattan_yaw_from_points(pts_rot)
    c_y, s_y = math.cos(-yaw_to_plus_y), math.sin(-yaw_to_plus_y)
    R_yaw = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_total = orthonormalize_rotation(R_yaw @ R_align)

    pts_metric = (pts_raw_all @ R_total.T) * metric_scale if len(pts_raw_all) > 0 else np.zeros((0, 3))
    z_floor_m = z_floor_raw * metric_scale
    xy_center = np.median(pts_metric[:, :2], axis=0) if len(pts_metric) > 0 else np.zeros(2, dtype=np.float64)
    shift = np.array([xy_center[0], xy_center[1], z_floor_m], dtype=np.float64)

    # Blend depth maps per frame (caching at most 2 open submap .npz arrays in RAM at once) and write PNGs
    depth_dir = work_dir / "da3_depth_mm"
    depth_dir.mkdir(parents=True, exist_ok=True)
    loaded_submaps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    frames: list[RGBDFrame] = []

    for i in range(n_frames):
        mems = frame_memberships[i]
        needed_sids = {si for si, _, _ in mems}
        for stale_sid in list(loaded_submaps.keys()):
            if stale_sid not in needed_sids:
                del loaded_submaps[stale_sid]
        for si in needed_sids:
            if si not in loaded_submaps:
                with np.load(submaps[si].cache_path) as npz:
                    loaded_submaps[si] = (npz["depth"].astype(np.float32), npz["conf"].astype(np.float32))

        hd, wd = depth_hw_global[i]
        if len(mems) == 1:
            si, li, _ = mems[0]
            d_raw_s, c_arr = loaded_submaps[si]
            d_m = d_raw_s[li] * float(global_sim3[si].scale * metric_scale)
            c_m = c_arr[li]
        else:
            d_num = np.zeros((hd, wd), dtype=np.float32)
            d_den = np.zeros((hd, wd), dtype=np.float32)
            c_num = np.zeros((hd, wd), dtype=np.float32)
            w_tot = 0.0
            for si, li, wt in mems:
                d_s, c_s = loaded_submaps[si]
                di = d_s[li] * float(global_sim3[si].scale * metric_scale)
                ci = c_s[li]
                if di.shape != (hd, wd):
                    di = cv2.resize(di, (wd, hd), interpolation=cv2.INTER_LINEAR)
                    ci = cv2.resize(ci, (wd, hd), interpolation=cv2.INTER_LINEAR)
                w_px = np.where(di > 0.05, float(wt) * np.maximum(ci, 0.1), 0.0).astype(np.float32)
                d_num += w_px * di
                d_den += w_px
                c_num += float(wt) * ci
                w_tot += float(wt)
            d_m = np.where(d_den > 1e-6, d_num / np.maximum(d_den, 1e-6), 0.0).astype(np.float32)
            c_m = (c_num / max(w_tot, 1e-6)).astype(np.float32)

        im_hdr = cv2.imread(str(rgb_paths[i]), cv2.IMREAD_COLOR)
        rgb_h, rgb_w = im_hdr.shape[:2] if im_hdr is not None else (hd, wd)
        valid_pos = d_m[d_m > 0.1]
        if valid_pos.size > 50:
            d_cap = min(12.0, float(np.percentile(valid_pos, 98.5)) * 1.15)
            c_cut = max(1.08, float(np.percentile(c_m, 15)))
            d_clean = np.where((d_m > 0.12) & (d_m <= d_cap) & (c_m >= c_cut), d_m, 0.0).astype(np.float32)
        else:
            d_clean = np.clip(d_m, 0.0, 12.0).astype(np.float32)

        depth_mm = np.clip(np.round(d_clean * 1000.0), 0, 65535).astype(np.uint16)
        dp = depth_dir / f"depth_{i:04d}.png"
        cv2.imwrite(str(dp), depth_mm)

        K_i = K_global[i]
        intr = CameraIntrinsics(
            width=wd,
            height=hd,
            fx=float(K_i[0, 0]),
            fy=float(K_i[1, 1]),
            cx=float(K_i[0, 2]),
            cy=float(K_i[1, 2]),
        ).scale_to(rgb_w, rgb_h)

        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = orthonormalize_rotation(R_total @ c2w_raw[i][:3, :3])
        pose[:3, 3] = (R_total @ c2w_raw[i][:3, 3]) * metric_scale - shift

        frames.append(
            RGBDFrame(
                frame_id=f"{timestamps[i]:.3f}",
                timestamp=float(timestamps[i]),
                rgb_path=rgb_paths[i],
                depth_path=dp,
                intrinsics=intr,
                pose_c2w=pose,
                depth_scale=1000.0,
                is_highres_depth=True,
            )
        )
    loaded_submaps.clear()

    # Adaptive voxel resolution: 2cm for single rooms, 2.5cm for huge whole-floor walks (>250 keyframes)
    fuse_voxel = 0.02 if n_frames <= 250 else 0.025
    pcd_path = work_dir / "room_rgbd_fused.ply"
    ds_tmp = PhoneRGBDDataset(scene_id=scene_id, work_dir=work_dir, frames=frames)
    pts_fused, cols_fused = fuse_dataset_pointcloud(
        ds_tmp,
        num_keyframes=len(frames),
        voxel_size_m=fuse_voxel,
        depth_min_m=0.15,
        depth_max_m=8.0,
        min_confidence=0,
        pixel_stride=2,
        out_ply=pcd_path,
    )

    geom_info = {
        "da3_runtime_s": round(time.perf_counter() - t0, 2),
        "num_submaps": n_submaps,
        "loop_closures_verified": loop_edges_accepted,
        "metric_scale": round(metric_scale, 4),
        "scale_method": scale_method,
        "floor_inlier_ratio": round(floor_inlier_ratio, 3),
        "fused_voxel_size_m": fuse_voxel,
        "fused_pcd_points": int(len(pts_fused)),
        "room_pcd_path": str(pcd_path),
    }
    ds = PhoneRGBDDataset(scene_id=scene_id, work_dir=work_dir, frames=frames, video_meta=geom_info)
    return ds, pts_fused, cols_fused, geom_info
