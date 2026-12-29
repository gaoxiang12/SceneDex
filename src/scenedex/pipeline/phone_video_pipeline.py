"""Stage 1 Phone Video Ingestion Adapter (Pure-RGB Video -> Posed Metric `PhoneRGBDDataset`).

Provides the Stage 1 pure-RGB input adapter for the single unified SceneDex pipeline:
  1. Video normalization via `ffmpeg` (auto-applies phone rotation metadata, H.264 +faststart
     `source_video.mp4` for browser playback) and sharpest temporal-bucket keyframe extraction.
  2. Multi-view dense depth, confidence, intrinsics & camera pose reconstruction using local
     `Depth Anything 3 (DA3-LARGE-1.1)`, followed by gravity (+Z) alignment and metric scale
     calibration into a standard `PhoneRGBDDataset(BaseRGBDDataset)`.
  3. Voxel-averaged colored point cloud fusion (`room_rgbd_fused.ply`) via the same unified
     `fuse_dataset_pointcloud` used by ARKitScenes / TUM RGB-D — NO TSDF surface mesh.

Downstream Stages 2 -> 4 -> 3 -> 5 run exclusively through `scenedex.pipeline.unified_pipeline`.
"""

from __future__ import annotations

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
    "figurine",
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
    num_keyframes: int = 48,
    max_long_side: int = 1280,
) -> tuple[Path, list[tuple[Path, float]], dict[str, Any]]:
    """Transcode uploaded video to browser-safe oriented H.264 MP4 and pick sharp keyframes."""
    work_dir.mkdir(parents=True, exist_ok=True)
    source_mp4 = work_dir / "source_video.mp4"
    frames_dir = work_dir / "rgb_keyframes"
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
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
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

    max_candidates = min(max(num_keyframes * 4, 96), max(total_frames, 1), 240)
    cand_indices = (
        sorted(set(np.linspace(0, total_frames - 1, max_candidates, dtype=int).tolist()))
        if total_frames > 0
        else []
    )

    candidates: list[tuple[int, float, float, np.ndarray]] = []
    if cand_indices:
        cand_set = set(cand_indices)
        max_idx = cand_indices[-1]
        cur = 0
        while cur <= max_idx:
            ok, bgr = cap.read()
            if not ok:
                break
            if cur in cand_set:
                ts_s = cur / fps
                small = cv2.resize(bgr, (320, max(160, int(320 * bgr.shape[0] / max(bgr.shape[1], 1)))))
                sharp = compute_sharpness(small)
                candidates.append((cur, ts_s, sharp, bgr))
            cur += 1
    else:
        cur = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if cur % 3 == 0:
                ts_s = cur / fps
                sharp = compute_sharpness(bgr)
                candidates.append((cur, ts_s, sharp, bgr))
            cur += 1
    cap.release()

    if len(candidates) < 3:
        raise RuntimeError(f"Video too short or unreadable ({len(candidates)} frames extracted).")

    target_k = min(num_keyframes, len(candidates))
    buckets = np.array_split(np.arange(len(candidates)), target_k)
    chosen: list[tuple[int, float, float, np.ndarray]] = []
    for bucket in buckets:
        if len(bucket) == 0:
            continue
        best_i = max(bucket.tolist(), key=lambda bi: candidates[bi][2])
        chosen.append(candidates[best_i])

    keyframe_records: list[tuple[Path, float]] = []
    for k, (_fidx, ts_s, _sharp, bgr) in enumerate(chosen):
        fp = frames_dir / f"kf_{k:04d}_{ts_s:07.3f}.jpg"
        cv2.imwrite(str(fp), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        keyframe_records.append((fp, round(float(ts_s), 3)))

    _save_preview_contact_sheet([bgr for _, _, _, bgr in chosen], work_dir / "preview_grid.jpg")

    meta["num_total_frames"] = total_frames
    meta["num_keyframes"] = len(keyframe_records)
    meta["duration_s"] = round(float(total_frames / fps) if total_frames > 0 else meta.get("duration_s", 0.0), 2)
    return source_mp4, keyframe_records, meta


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
    n_iters: int = 320,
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
    if len(cand) > 12000:
        rng = np.random.default_rng(seed)
        cand = cand[rng.choice(len(cand), 12000, replace=False)]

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
) -> tuple[PhoneRGBDDataset, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run DA3-LARGE-1.1 on keyframes, align to Z-up metric world, and fuse a clean RGB-D point cloud (NO TSDF)."""
    t0 = time.perf_counter()
    rgb_paths = [p for p, _ in keyframe_records]
    timestamps = [ts for _, ts in keyframe_records]
    imgs_rgb = [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in rgb_paths]

    model = _load_da3_model(da3_weights, da3_repo, device)
    try:
        with torch.no_grad():
            pred = model.inference(imgs_rgb, process_res=da3_process_res)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    depths_raw = np.asarray(pred.depth, dtype=np.float32)
    confs_raw = np.asarray(pred.conf, dtype=np.float32)
    ext_w2c = np.asarray(pred.extrinsics, dtype=np.float64)
    K_da3 = np.asarray(pred.intrinsics, dtype=np.float64)

    n_frames, hd, wd = depths_raw.shape
    c2w_raw: list[np.ndarray] = []
    cam_ups: list[np.ndarray] = []
    for i in range(n_frames):
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = ext_w2c[i]
        c2w = np.linalg.inv(T)
        c2w_raw.append(c2w)
        cam_ups.append(-c2w[:3, 1])

    z_init = np.mean(np.asarray(cam_ups, dtype=np.float64), axis=0)
    z_init = z_init / max(float(np.linalg.norm(z_init)), 1e-8)

    sample_pts: list[np.ndarray] = []
    sample_depths: list[float] = []
    stride = max(4, int(round(max(hd, wd) / 72.0)))
    for i in range(n_frames):
        d = depths_raw[i, ::stride, ::stride]
        c = confs_raw[i, ::stride, ::stride]
        ok = (d > 0.05) & (c >= max(1.1, float(np.percentile(c, 25))))
        if not np.any(ok):
            continue
        K = K_da3[i]
        vv, uu = np.nonzero(ok)
        u = uu.astype(np.float64) * stride
        v = vv.astype(np.float64) * stride
        z = d[ok].astype(np.float64)
        sample_depths.append(float(np.median(z)))
        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        pts_w = (np.stack([x, y, z], axis=-1) @ c2w_raw[i][:3, :3].T) + c2w_raw[i][:3, 3][None, :]
        sample_pts.append(pts_w)

    pts_raw_all = np.concatenate(sample_pts, axis=0) if sample_pts else np.zeros((0, 3), dtype=np.float64)
    med_raw_depth = float(np.median(sample_depths)) if sample_depths else 0.55

    floor_fit = (
        _ransac_horizontal_floor_plane(pts_raw_all, z_init, max_tilt_deg=16.0)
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
    if scene_type == "indoor" and floor_fit is not None and raw_cam_h > 0.14:
        metric_scale = float(np.clip(1.35 / raw_cam_h, 1.4, 5.5))
        scale_method = "floor_camera_height_1.35m"
    else:
        target_depth = 1.85 if scene_type == "indoor" else 1.15
        metric_scale = float(np.clip(target_depth / max(med_raw_depth, 0.15), 0.9, 5.0))
        scale_method = f"median_depth_{target_depth:.2f}m"

    cam_fwds_z = np.array([(R_align @ T[:3, 2]) for T in c2w_raw], dtype=np.float64)
    mean_fwd_xy = np.mean(cam_fwds_z[:, :2], axis=0)
    if float(np.linalg.norm(mean_fwd_xy)) > 0.15:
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

    depth_dir = work_dir / "da3_depth_mm"
    depth_dir.mkdir(parents=True, exist_ok=True)
    frames: list[RGBDFrame] = []

    for i in range(n_frames):
        rgb_h, rgb_w = imgs_rgb[i].shape[:2]
        d_m = (depths_raw[i] * metric_scale).astype(np.float32)
        c_arr = confs_raw[i]
        valid_pos = d_m[d_m > 0.1]
        if valid_pos.size > 50:
            d_cap = min(10.0, float(np.percentile(valid_pos, 98.5)) * 1.15)
            c_cut = max(1.08, float(np.percentile(c_arr, 15)))
            d_clean = np.where((d_m > 0.12) & (d_m <= d_cap) & (c_arr >= c_cut), d_m, 0.0).astype(np.float32)
        else:
            d_clean = np.clip(d_m, 0.0, 10.0).astype(np.float32)

        depth_mm = np.clip(np.round(d_clean * 1000.0), 0, 65535).astype(np.uint16)
        dp = depth_dir / f"depth_{i:04d}.png"
        cv2.imwrite(str(dp), depth_mm)

        K_i = K_da3[i]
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

    # Fuse clean voxel-averaged colored room point cloud via the unified Stage 1/5 fuser (ZERO TSDF!)
    pcd_path = work_dir / "room_rgbd_fused.ply"
    ds_tmp = PhoneRGBDDataset(scene_id=scene_id, work_dir=work_dir, frames=frames)
    pts_fused, cols_fused = fuse_dataset_pointcloud(
        ds_tmp,
        num_keyframes=len(frames),
        voxel_size_m=0.02,
        depth_min_m=0.15,
        depth_max_m=8.0,
        min_confidence=0,
        pixel_stride=2,
        out_ply=pcd_path,
    )

    geom_info = {
        "da3_runtime_s": round(time.perf_counter() - t0, 2),
        "metric_scale": round(metric_scale, 4),
        "scale_method": scale_method,
        "floor_inlier_ratio": round(floor_inlier_ratio, 3),
        "fused_pcd_points": int(len(pts_fused)),
        "room_pcd_path": str(pcd_path),
    }
    ds = PhoneRGBDDataset(scene_id=scene_id, work_dir=work_dir, frames=frames, video_meta=geom_info)
    return ds, pts_fused, cols_fused, geom_info
