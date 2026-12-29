"""Full-video open-vocabulary instance tracking with dense optical flow and COLMAP 3D loop closure.

Designed for pure-RGB handheld videos (e.g., dense snack shelves with back-and-forth panning):
  1. Per-frame SAM 3 open-vocabulary instance segmentation (pixelwise non-overlapping masks).
  2. Frame-to-frame DIS dense optical-flow mask warping + Hungarian bipartite association
     with brief-blur coasting so adjacent identical items stay stably locked without flicker.
  3. Global pycolmap SfM + SE(3) pose interpolation + 3D surface-point / multi-view ray
     triangulation + DINOv3 visual verification with hard cannot-link constraints to merge
     re-visited (loop-closed) physical instances across outgoing & return passes.
  4. Full-FPS H.264 annotated video export, structured `instances.json` catalog, best-view
     instance crops, timeline / loop-closure proof sheets, and 3D shelf `.ply` cloud.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pycolmap
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation, RotationSpline, Slerp
import trimesh

from scenedex.geometry.transforms import compute_sharpness
from scenedex.pipeline.dinov3_encoder import DINOv3Encoder
from scenedex.pipeline.sam3_segmenter import (
    Detection2D,
    SAM3Segmenter,
    SHELF_SNACK_PROMPTS,
)


@dataclass
class VideoTrackerConfig:
    """Configuration for full-video open-vocabulary instance tracking & 3D loop closure."""

    prompts: tuple[str, ...] = SHELF_SNACK_PROMPTS
    sam3_weights: Path = Path("playground/Pretrained/sam3")
    dinov3_weights: Path = Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m")
    device: str = "cuda"
    gpu_ids: tuple[int, ...] | None = None
    score_threshold: float = 0.32
    max_mask_dim: int = 640
    min_mask_area_px: int = 40
    max_mask_area_frac: float = 0.40
    # Coarse-to-fine clump splitting (breaks dense shelf piles into individual items)
    split_clumps: bool = True
    split_prompts: tuple[str, ...] = ("packaged food", "snack", "packet")
    min_clump_area_frac: float = 0.012
    split_score_thresh: float = 0.24
    max_split_crops: int = 12
    # Short-term optical-flow tracker parameters
    assoc_iou_thresh: float = 0.24
    assoc_contain_thresh: float = 0.62
    assoc_min_size_ratio: float = 0.45
    max_coast_frames: int = 6
    min_track_det_frames: int = 5
    # COLMAP SfM & 3D loop-closure parameters
    enable_loop_closure: bool = True
    sfm_keyframe_stride: int = 4
    sfm_num_threads: int = 32
    sfm_max_features: int = 2048
    reproj_tol_px: int = 3
    min_dino_sim_strong_geo: float = 0.32
    min_dino_sim_reproj: float = 0.42
    min_dino_sim_small: float = 0.48
    # Rendering & export
    render_fps: float | None = None
    save_crops: bool = True
    max_gallery_items: int = 64


@dataclass
class TrackObs:
    """Single-frame observation belonging to a 2D tracklet."""

    frame_idx: int
    label: str
    score: float
    xyxy: tuple[float, float, float, float]
    mask: np.ndarray  # (mh, mw) bool
    area_px: int
    centroid_mask: tuple[float, float]  # (x, y) in mask coords
    is_coasted: bool = False


@dataclass
class Tracklet:
    """Temporally continuous 2D instance tracklet prior to global loop-closure merging."""

    track_id: int
    obs: list[TrackObs] = field(default_factory=list)
    coast_streak: int = 0
    last_det_area: int = 0
    active: bool = True
    # Populated during Stage 3 (3D geometry & appearance)
    points_3d: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    colmap_pids: set[int] = field(default_factory=set)
    centroid_3d: np.ndarray | None = None
    radius_3d: float | None = None
    dino_feat: np.ndarray | None = None

    @property
    def det_obs(self) -> list[TrackObs]:
        return [o for o in self.obs if not o.is_coasted]

    def primary_label(self) -> str:
        scores: dict[str, float] = defaultdict(float)
        for o in self.obs:
            if not o.is_coasted:
                scores[o.label] += o.score
        if not scores:
            return self.obs[0].label if self.obs else "object"
        return max(scores.items(), key=lambda kv: kv[1])[0]


def instance_color_rgb(instance_num: int) -> tuple[int, int, int]:
    """Deterministic, high-contrast, visually distinct RGB color per instance ID."""
    # Golden-angle hue stepping gives maximal separation between neighboring IDs
    hue = int((instance_num * 111 + 17) % 180)
    sat = 215 if (instance_num % 3 != 0) else 245
    val = 240 if (instance_num % 2 == 0) else 210
    hsv = np.uint8([[[hue, sat, val]]])
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _mask_centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0, 0.0
    return float(np.median(xs)), float(np.median(ys))


def _mask_interior_center(mask_u8: np.ndarray) -> tuple[float, float]:
    """Compute a smooth, strictly interior visual center using the top-30% distance-transform core."""
    if mask_u8.sum() == 0:
        return 0.0, 0.0
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 3)
    max_val = float(dist.max())
    if max_val >= 1.5:
        core_ys, core_xs = np.nonzero(dist >= 0.70 * max_val)
        if len(core_xs) > 0:
            return float(np.mean(core_xs)), float(np.mean(core_ys))
    ys, xs = np.nonzero(mask_u8)
    return float(np.median(xs)), float(np.median(ys))


def _mask_label_anchor(mask_u8: np.ndarray) -> tuple[int, int]:
    """Compute an interior anchor point via smooth distance-transform core centroid."""
    cx, cy = _mask_interior_center(mask_u8)
    return int(round(cx)), int(round(cy))


def _build_label_map(tracklets: dict[int, Tracklet], frame_idx: int, mh: int, mw: int) -> np.ndarray:
    """Pack active tracklet masks at `frame_idx` into one int32 `(mh, mw)` label image."""
    lmap = np.zeros((mh, mw), dtype=np.int32)
    for tid, trk in tracklets.items():
        if trk.active and trk.obs and trk.obs[-1].frame_idx == frame_idx:
            lmap[trk.obs[-1].mask] = tid
    return lmap


def track_detections_optical_flow(
    frames_rgb: list[np.ndarray],
    per_frame_dets: list[list[Detection2D]],
    *,
    mask_hw: tuple[int, int],
    assoc_iou_thresh: float = 0.24,
    assoc_contain_thresh: float = 0.62,
    assoc_min_size_ratio: float = 0.45,
    max_coast_frames: int = 6,
    min_mask_area_px: int = 60,
    min_track_det_frames: int = 4,
) -> list[Tracklet]:
    """Associate per-frame 2D instance masks across the full video using backward DIS optical flow."""
    n_frames = len(frames_rgb)
    if n_frames == 0:
        return []
    mh, mw = mask_hw
    h_orig, w_orig = frames_rgb[0].shape[:2]
    sx_to_orig, sy_to_orig = w_orig / float(mw), h_orig / float(mh)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid_x, grid_y = np.meshgrid(
        np.arange(mw, dtype=np.float32),
        np.arange(mh, dtype=np.float32),
    )

    tracklets: dict[int, Tracklet] = {}
    next_tid = 1
    prev_gray: np.ndarray | None = None
    prev_lmap: np.ndarray | None = None

    for fi in range(n_frames):
        rgb = frames_rgb[fi]
        gray = cv2.cvtColor(
            cv2.resize(rgb, (mw, mh), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )
        dets = per_frame_dets[fi]

        if fi == 0 or prev_gray is None or prev_lmap is None:
            for det in dets:
                area = int(det.mask.sum())
                if area < min_mask_area_px:
                    continue
                tid = next_tid
                next_tid += 1
                trk = Tracklet(track_id=tid, last_det_area=area)
                trk.obs.append(
                    TrackObs(
                        frame_idx=fi,
                        label=det.label,
                        score=det.score,
                        xyxy=det.xyxy,
                        mask=det.mask,
                        area_px=area,
                        centroid_mask=_mask_centroid(det.mask),
                        is_coasted=False,
                    )
                )
                tracklets[tid] = trk
            prev_gray = gray
            prev_lmap = _build_label_map(tracklets, fi, mh, mw)
            continue

        # Backward dense optical flow: maps pixel (x, y) in frame `fi` -> location in frame `fi - 1`
        flow_bwd = dis.calc(gray, prev_gray, None)
        map_x = grid_x + flow_bwd[..., 0]
        map_y = grid_y + flow_bwd[..., 1]
        warped_lmap = cv2.remap(
            prev_lmap,
            map_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # Count warped pixel area for each active tracklet
        active_tids = [tid for tid, t in tracklets.items() if t.active]
        warped_areas: dict[int, int] = {}
        if active_tids:
            u_ids, u_cnts = np.unique(warped_lmap, return_counts=True)
            for uid, cnt in zip(u_ids.tolist(), u_cnts.tolist()):
                if uid > 0:
                    warped_areas[uid] = cnt

        active_tid_to_row = {tid: r for r, tid in enumerate(active_tids)}
        n_trk = len(active_tids)
        n_det = len(dets)

        matched_trks: set[int] = set()
        matched_dets: set[int] = set()
        matched_claimed = np.zeros((mh, mw), dtype=bool)

        if n_trk > 0 and n_det > 0:
            big_cost = 10.0
            cost = np.full((n_trk, n_det), big_cost, dtype=np.float64)
            for d_idx, det in enumerate(dets):
                d_area = int(det.mask.sum())
                if d_area < min_mask_area_px:
                    continue
                hits = warped_lmap[det.mask]
                hits = hits[hits > 0]
                if hits.size == 0:
                    continue
                u_tids, inters = np.unique(hits, return_counts=True)
                for tid, inter in zip(u_tids.tolist(), inters.tolist()):
                    r = active_tid_to_row.get(tid)
                    if r is None:
                        continue
                    w_area = warped_areas.get(tid, 0)
                    if w_area <= 0:
                        continue
                    iou = float(inter) / float(max(d_area + w_area - inter, 1))
                    contain = float(inter) / float(max(min(d_area, w_area), 1))
                    size_ratio = float(min(d_area, w_area)) / float(max(d_area, w_area, 1))
                    if iou >= assoc_iou_thresh or (
                        contain >= assoc_contain_thresh and size_ratio >= assoc_min_size_ratio
                    ):
                        # Prefer higher IoU; small bonus for size stability
                        aff = 0.85 * iou + 0.15 * contain * size_ratio
                        cost[r, d_idx] = -aff

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind.tolist(), col_ind.tolist()):
                if cost[r, c] >= 0.0:
                    continue
                tid = active_tids[r]
                det = dets[c]
                d_area = int(det.mask.sum())
                trk = tracklets[tid]
                trk.coast_streak = 0
                trk.last_det_area = d_area
                trk.obs.append(
                    TrackObs(
                        frame_idx=fi,
                        label=det.label,
                        score=det.score,
                        xyxy=det.xyxy,
                        mask=det.mask,
                        area_px=d_area,
                        centroid_mask=_mask_centroid(det.mask),
                        is_coasted=False,
                    )
                )
                matched_trks.add(tid)
                matched_dets.add(c)
                matched_claimed |= det.mask

        # Coast briefly unmatched tracklets via warped optical-flow mask to prevent flicker
        for tid in active_tids:
            if tid in matched_trks:
                continue
            trk = tracklets[tid]
            w_area = warped_areas.get(tid, 0)
            if trk.coast_streak >= max_coast_frames or w_area < min_mask_area_px:
                trk.active = False
                continue
            w_mask = (warped_lmap == tid) & ~matched_claimed
            rem_area = int(w_mask.sum())
            if rem_area < max(min_mask_area_px, int(0.40 * max(trk.last_det_area, 1))):
                trk.active = False
                continue
            ys, xs = np.nonzero(w_mask)
            xyxy = (
                float(xs.min() * sx_to_orig),
                float(ys.min() * sy_to_orig),
                float(xs.max() * sx_to_orig),
                float(ys.max() * sy_to_orig),
            )
            last_o = trk.obs[-1]
            trk.coast_streak += 1
            trk.obs.append(
                TrackObs(
                    frame_idx=fi,
                    label=last_o.label,
                    score=max(0.20, last_o.score * 0.92),
                    xyxy=xyxy,
                    mask=w_mask,
                    area_px=rem_area,
                    centroid_mask=_mask_centroid(w_mask),
                    is_coasted=True,
                )
            )
            matched_claimed |= w_mask

        # Spawn fresh tracklets for unmatched detections
        for d_idx, det in enumerate(dets):
            if d_idx in matched_dets:
                continue
            d_area = int(det.mask.sum())
            if d_area < min_mask_area_px:
                continue
            # Avoid spawning directly on top of a coasted tracklet
            rem = det.mask & ~matched_claimed
            if int(rem.sum()) < max(min_mask_area_px, int(0.55 * d_area)):
                continue
            tid = next_tid
            next_tid += 1
            trk = Tracklet(track_id=tid, last_det_area=d_area)
            trk.obs.append(
                TrackObs(
                    frame_idx=fi,
                    label=det.label,
                    score=det.score,
                    xyxy=det.xyxy,
                    mask=det.mask,
                    area_px=d_area,
                    centroid_mask=_mask_centroid(det.mask),
                    is_coasted=False,
                )
            )
            tracklets[tid] = trk
            matched_claimed |= det.mask

        prev_gray = gray
        prev_lmap = _build_label_map(tracklets, fi, mh, mw)

    # Trim trailing coasted frames from each tracklet and drop fleeting noise tracklets
    kept: list[Tracklet] = []
    for trk in tracklets.values():
        while trk.obs and trk.obs[-1].is_coasted:
            trk.obs.pop()
        det_count = sum(1 for o in trk.obs if not o.is_coasted)
        # Allow slightly shorter tracks right at the very end of the video
        near_end = bool(trk.obs and trk.obs[-1].frame_idx >= n_frames - min_track_det_frames)
        min_req = 2 if near_end else min_track_det_frames
        if det_count >= min_req:
            kept.append(trk)

    kept.sort(key=lambda t: (t.obs[0].frame_idx, t.track_id))
    return kept


@dataclass
class ColmapVideoResult:
    """Keyframe SfM reconstruction & interpolated full-video camera poses."""

    poses_c2w: dict[int, np.ndarray]  # frame_idx -> (4, 4) float64
    keyframe_indices: set[int]
    focal_px: float
    cx: float
    cy: float
    k1: float
    width: int
    height: int
    points3d_xyz: dict[int, np.ndarray]  # pid -> (3,)
    points3d_rgb: dict[int, np.ndarray]  # pid -> (3,) uint8
    keyframe_obs: dict[int, list[tuple[float, float, int]]]  # kf_idx -> [(u, v, pid), ...]
    num_input_kf: int
    num_registered_kf: int
    mean_reproj_err_px: float


def _project_simple_radial(
    pts_w: np.ndarray,
    pose_w2c: np.ndarray,
    focal: float,
    cx: float,
    cy: float,
    k1: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) world points using COLMAP SIMPLE_RADIAL model -> `(u, v, z_cam)`."""
    pts_c = pts_w @ pose_w2c[:3, :3].T + pose_w2c[:3, 3][None, :]
    z = pts_c[:, 2]
    z_safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
    xn = pts_c[:, 0] / z_safe
    yn = pts_c[:, 1] / z_safe
    r2 = xn * xn + yn * yn
    dist = 1.0 + k1 * r2
    u = focal * xn * dist + cx
    v = focal * yn * dist + cy
    return u, v, z


def _pixel_to_world_ray(
    u: float,
    v: float,
    pose_c2w: np.ndarray,
    focal: float,
    cx: float,
    cy: float,
    k1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Backproject pixel `(u, v)` to `(origin_w, unit_dir_w)` under SIMPLE_RADIAL."""
    xd = (u - cx) / focal
    yd = (v - cy) / focal
    # 3 Newton/fixed-point iterations to invert mild radial distortion k1
    xn, yn = xd, yd
    for _ in range(3):
        r2 = xn * xn + yn * yn
        denom = max(1.0 + k1 * r2, 0.2)
        xn = xd / denom
        yn = yd / denom
    d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
    d_cam /= max(float(np.linalg.norm(d_cam)), 1e-12)
    origin = pose_c2w[:3, 3].copy()
    direction = pose_c2w[:3, :3] @ d_cam
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    return origin, direction


def triangulate_rays(origins: np.ndarray, dirs: np.ndarray) -> np.ndarray | None:
    """Linear least-squares 3D intersection of N viewing rays `(origins, unit_dirs)`."""
    if len(origins) < 2:
        return None
    eye = np.eye(3, dtype=np.float64)
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    for o, d in zip(origins, dirs):
        proj = eye - np.outer(d, d)
        a_mat += proj
        b_vec += proj @ o
    # Guard against near-parallel rays (insufficient parallax)
    eigvals = np.linalg.eigvalsh(a_mat)
    if eigvals[0] < 1e-5 or (eigvals[2] / max(eigvals[0], 1e-12)) > 1e5:
        return None
    try:
        pt = np.linalg.solve(a_mat, b_vec)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(pt)):
        return None
    return pt


def run_colmap_video_sfm(
    frames_rgb: list[np.ndarray],
    work_dir: Path,
    *,
    stride: int = 4,
    num_threads: int = 32,
    max_features: int = 2048,
) -> ColmapVideoResult | None:
    """Run exhaustive pycolmap SfM on evenly strided video keyframes and interpolate all frame poses."""
    work_dir.mkdir(parents=True, exist_ok=True)
    img_dir = work_dir / "images"
    sparse_dir = work_dir / "sparse"
    db_path = work_dir / "database.db"

    n_frames = len(frames_rgb)
    kf_indices = list(range(0, n_frames, max(1, stride)))
    if kf_indices[-1] != n_frames - 1:
        kf_indices.append(n_frames - 1)

    # Reuse existing reconstruction if already present in `sparse/0`
    best_recon: pycolmap.Reconstruction | None = None
    if (sparse_dir / "0" / "images.bin").exists() or (sparse_dir / "0" / "images.txt").exists():
        try:
            cand = pycolmap.Reconstruction(str(sparse_dir / "0"))
            if cand.num_reg_images() >= max(6, int(0.6 * len(kf_indices))):
                best_recon = cand
        except Exception:
            best_recon = None

    if best_recon is None:
        if img_dir.exists():
            shutil.rmtree(img_dir)
        if sparse_dir.exists():
            shutil.rmtree(sparse_dir)
        if db_path.exists():
            db_path.unlink()
        img_dir.mkdir(parents=True, exist_ok=True)
        sparse_dir.mkdir(parents=True, exist_ok=True)

        for fi in kf_indices:
            bgr = cv2.cvtColor(frames_rgb[fi], cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(img_dir / f"f_{fi:06d}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        reader_opts = pycolmap.ImageReaderOptions()
        reader_opts.camera_model = "SIMPLE_RADIAL"
        ext_opts = pycolmap.FeatureExtractionOptions()
        ext_opts.num_threads = num_threads
        ext_opts.use_gpu = False
        ext_opts.sift.max_num_features = max_features

        pycolmap.extract_features(
            database_path=db_path,
            image_path=img_dir,
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader_opts,
            extraction_options=ext_opts,
        )

        match_opts = pycolmap.FeatureMatchingOptions()
        match_opts.num_threads = num_threads
        match_opts.use_gpu = False
        pycolmap.match_exhaustive(database_path=db_path, matching_options=match_opts)

        map_opts = pycolmap.IncrementalPipelineOptions()
        map_opts.num_threads = num_threads
        recons = pycolmap.incremental_mapping(
            database_path=db_path,
            image_path=img_dir,
            output_path=sparse_dir,
            options=map_opts,
        )
        if not recons:
            return None
        best_recon = max(recons.values(), key=lambda r: r.num_reg_images())

    if best_recon.num_reg_images() < 4:
        return None

    # Parse camera intrinsics (SIMPLE_RADIAL: f, cx, cy, k1)
    cam = next(iter(best_recon.cameras.values()))
    params = list(cam.params)
    focal = float(params[0])
    cx = float(params[1]) if len(params) >= 3 else 0.5 * cam.width
    cy = float(params[2]) if len(params) >= 3 else 0.5 * cam.height
    k1 = float(params[3]) if len(params) >= 4 else 0.0

    # Parse registered keyframe poses and 2D->3D observations
    kf_poses: dict[int, np.ndarray] = {}
    kf_obs: dict[int, list[tuple[float, float, int]]] = {}
    for img in best_recon.images.values():
        if not img.has_pose:
            continue
        stem = Path(img.name).stem  # f_000000
        fi = int(stem.split("_")[-1])
        t_c2w = np.eye(4, dtype=np.float64)
        t_c2w[:3, :4] = img.cam_from_world().inverse().matrix()
        kf_poses[fi] = t_c2w

        obs_list: list[tuple[float, float, int]] = []
        for p2d in img.points2D:
            if p2d.has_point3D():
                xy = p2d.xy
                obs_list.append((float(xy[0]), float(xy[1]), int(p2d.point3D_id)))
        kf_obs[fi] = obs_list

    points3d_xyz: dict[int, np.ndarray] = {}
    points3d_rgb: dict[int, np.ndarray] = {}
    for pid, pt in best_recon.points3D.items():
        if pt.error > 2.5 or len(pt.track.elements) < 2:
            continue
        points3d_xyz[int(pid)] = np.asarray(pt.xyz, dtype=np.float64)
        points3d_rgb[int(pid)] = np.asarray(pt.color, dtype=np.uint8)

    # Interpolate C2-smooth SE(3) poses for all intermediate frames via RotationSpline + CubicSpline
    reg_sorted = sorted(kf_poses.keys())
    rots = Rotation.from_matrix([kf_poses[k][:3, :3] for k in reg_sorted])
    trans = np.asarray([kf_poses[k][:3, 3] for k in reg_sorted], dtype=np.float64)
    use_cubic = len(reg_sorted) >= 4
    if use_cubic:
        rot_interp = RotationSpline(reg_sorted, rots)
        trans_interp = CubicSpline(reg_sorted, trans, axis=0)
    else:
        rot_interp = Slerp(reg_sorted, rots)
        trans_interp = None

    all_poses: dict[int, np.ndarray] = {}
    lo_f, hi_f = reg_sorted[0], reg_sorted[-1]
    for fi in range(lo_f, hi_f + 1):
        if fi in kf_poses:
            all_poses[fi] = kf_poses[fi]
            continue
        r_mat = rot_interp([fi]).as_matrix()[0]
        if trans_interp is not None:
            t_vec = np.asarray(trans_interp(fi), dtype=np.float64)
        else:
            t_vec = np.array(
                [np.interp(fi, reg_sorted, trans[:, axis]) for axis in range(3)],
                dtype=np.float64,
            )
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = r_mat
        pose[:3, 3] = t_vec
        all_poses[fi] = pose

    return ColmapVideoResult(
        poses_c2w=all_poses,
        keyframe_indices=set(kf_poses.keys()),
        focal_px=focal,
        cx=cx,
        cy=cy,
        k1=k1,
        width=int(cam.width),
        height=int(cam.height),
        points3d_xyz=points3d_xyz,
        points3d_rgb=points3d_rgb,
        keyframe_obs=kf_obs,
        num_input_kf=len(kf_indices),
        num_registered_kf=len(kf_poses),
        mean_reproj_err_px=float(best_recon.compute_mean_reprojection_error()),
    )


def _populate_tracklet_geometry_and_appearance(
    tracklets: list[Tracklet],
    frames_rgb: list[np.ndarray],
    sfm: ColmapVideoResult,
    encoder: DINOv3Encoder,
    mask_hw: tuple[int, int],
) -> None:
    """Attach COLMAP 3D surface points / triangulated 3D centroids and DINOv3 features to each tracklet."""
    mh, mw = mask_hw
    h_orig, w_orig = frames_rgb[0].shape[:2]
    sx_to_mask = mw / float(w_orig)
    sy_to_mask = mh / float(h_orig)
    sx_to_orig = w_orig / float(mw)
    sy_to_orig = h_orig / float(mh)

    # 1. Extract COLMAP 3D points & ray-triangulated centroids
    for trk in tracklets:
        det_obs = trk.det_obs
        if not det_obs:
            continue

        pid_counts: Counter[int] = Counter()
        obs_by_f = {o.frame_idx: o for o in det_obs}
        kf_hits = [f for f in obs_by_f.keys() if f in sfm.keyframe_obs]

        for f in kf_hits:
            o = obs_by_f[f]
            # Slightly erode large masks to avoid grabbing neighboring shelf divider SIFT points
            if o.area_px >= 250:
                eroded = cv2.erode(o.mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
                use_mask = eroded if int(eroded.sum()) >= 30 else o.mask
            else:
                use_mask = o.mask

            for u, v, pid in sfm.keyframe_obs[f]:
                if pid not in sfm.points3d_xyz:
                    continue
                mx = int(round(u * sx_to_mask))
                my = int(round(v * sy_to_mask))
                if 0 <= mx < mw and 0 <= my < mh and use_mask[my, mx]:
                    pid_counts[pid] += 1

        # Trim 3D spatial outliers from collected SIFT points
        if pid_counts:
            pids_list = list(pid_counts.keys())
            pts_raw = np.asarray([sfm.points3d_xyz[p] for p in pids_list], dtype=np.float64)
            if len(pts_raw) >= 4:
                med = np.median(pts_raw, axis=0)
                dists = np.linalg.norm(pts_raw - med[None, :], axis=1)
                mad = float(np.median(dists))
                thresh = max(3.0 * mad, 0.08 * max(float(np.percentile(dists, 75)), 1e-3))
                keep = dists <= max(thresh, float(np.percentile(dists, 65)))
                if int(keep.sum()) >= 2:
                    pts_raw = pts_raw[keep]
                    pids_list = [p for p, ok in zip(pids_list, keep) if ok]
            trk.points_3d = pts_raw
            trk.colmap_pids = set(pids_list)
            trk.centroid_3d = np.median(pts_raw, axis=0)

        # Fallback: multi-view ray triangulation from mask centroids if few SIFT points fell on this snack
        if trk.centroid_3d is None or len(trk.points_3d) < 3:
            posed_obs = [o for o in det_obs if o.frame_idx in sfm.poses_c2w]
            if len(posed_obs) >= 2:
                pick = posed_obs if len(posed_obs) <= 12 else [
                    posed_obs[i] for i in np.linspace(0, len(posed_obs) - 1, 12, dtype=int)
                ]
                origins, dirs = [], []
                for o in pick:
                    u = o.centroid_mask[0] * sx_to_orig
                    v = o.centroid_mask[1] * sy_to_orig
                    ori, d = _pixel_to_world_ray(
                        u, v, sfm.poses_c2w[o.frame_idx], sfm.focal_px, sfm.cx, sfm.cy, sfm.k1
                    )
                    origins.append(ori)
                    dirs.append(d)
                tri = triangulate_rays(np.asarray(origins), np.asarray(dirs))
                if tri is not None:
                    # Verify positive camera depth and reasonable reprojection error
                    errs = []
                    pos_z = 0
                    for o in pick:
                        w2c = np.linalg.inv(sfm.poses_c2w[o.frame_idx])
                        u_p, v_p, z_p = _project_simple_radial(
                            tri[None, :], w2c, sfm.focal_px, sfm.cx, sfm.cy, sfm.k1
                        )
                        if z_p[0] > 0.05:
                            pos_z += 1
                            du = u_p[0] - o.centroid_mask[0] * sx_to_orig
                            dv = v_p[0] - o.centroid_mask[1] * sy_to_orig
                            errs.append(float(np.hypot(du, dv)))
                    if pos_z >= max(2, int(0.75 * len(pick))) and errs and float(np.median(errs)) <= 35.0:
                        if trk.centroid_3d is None:
                            trk.centroid_3d = tri
                        if len(trk.points_3d) == 0:
                            trk.points_3d = tri[None, :]

        # Estimate scale-consistent physical radius in COLMAP world units
        if trk.centroid_3d is not None:
            radii = []
            for o in det_obs[:: max(1, len(det_obs) // 6)]:
                pose = sfm.poses_c2w.get(o.frame_idx)
                if pose is None:
                    continue
                w2c = np.linalg.inv(pose)
                p_cam = w2c[:3, :3] @ trk.centroid_3d + w2c[:3, 3]
                if p_cam[2] <= 0.05:
                    continue
                area_orig = o.area_px * sx_to_orig * sy_to_orig
                r_px = float(np.sqrt(max(area_orig, 1.0) / np.pi))
                radii.append(r_px * float(p_cam[2]) / sfm.focal_px)
            if radii:
                trk.radius_3d = float(np.median(radii))

    # 2. Extract DINOv3 visual appearance embeddings using up to 3 sharpest, largest observations per tracklet
    frame_to_requests: dict[int, list[tuple[int, Detection2D]]] = defaultdict(list)
    for t_idx, trk in enumerate(tracklets):
        det_obs = trk.det_obs
        if not det_obs:
            continue
        ranked = sorted(det_obs, key=lambda o: o.score * np.sqrt(max(o.area_px, 1)), reverse=True)
        chosen: list[TrackObs] = []
        for o in ranked:
            if len(chosen) >= 3:
                break
            if all(abs(o.frame_idx - prev.frame_idx) >= 5 for prev in chosen):
                chosen.append(o)
        if not chosen:
            chosen = ranked[:1]
        for o in chosen:
            frame_to_requests[o.frame_idx].append(
                (
                    t_idx,
                    Detection2D(
                        frame_idx=o.frame_idx,
                        frame_id=f"{o.frame_idx:06d}",
                        label=o.label,
                        score=o.score,
                        xyxy=o.xyxy,
                        mask=o.mask,
                    ),
                )
            )

    feat_accum: dict[int, list[np.ndarray]] = defaultdict(list)
    for fi in sorted(frame_to_requests.keys()):
        reqs = frame_to_requests[fi]
        dets = [d for _, d in reqs]
        feats = encoder.encode_detections(frames_rgb[fi], dets)
        for (t_idx, _), feat in zip(reqs, feats):
            feat_accum[t_idx].append(feat)

    for t_idx, flist in feat_accum.items():
        mean_f = np.mean(np.stack(flist, axis=0), axis=0)
        norm = float(np.linalg.norm(mean_f))
        if norm > 1e-8:
            tracklets[t_idx].dino_feat = (mean_f / norm).astype(np.float32)


def _evaluate_reprojection_hit(
    src_pts_w: np.ndarray,
    src_centroid_w: np.ndarray,
    dst_trk: Tracklet,
    sfm: ColmapVideoResult,
    mask_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    dilate_px: int = 3,
) -> tuple[float, float]:
    """Return `(pts_hit_rate, centroid_hit_rate)` when projecting `src` 3D geometry into `dst`'s 2D masks."""
    mh, mw = mask_hw
    h_orig, w_orig = orig_hw
    sx_to_mask = mw / float(w_orig)
    sy_to_mask = mh / float(h_orig)

    posed = [o for o in dst_trk.det_obs if o.frame_idx in sfm.poses_c2w]
    if not posed:
        return 0.0, 0.0
    sample = posed if len(posed) <= 6 else [
        posed[i] for i in np.linspace(0, len(posed) - 1, 6, dtype=int)
    ]

    kernel = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8) if dilate_px > 0 else None
    pts_hits_total = 0
    pts_valid_total = 0
    cent_hits = 0
    cent_valid = 0

    for o in sample:
        w2c = np.linalg.inv(sfm.poses_c2w[o.frame_idx])
        mask_d = (
            cv2.dilate(o.mask.astype(np.uint8), kernel, iterations=1) > 0
            if kernel is not None
            else o.mask
        )

        # Centroid projection
        uc, vc, zc = _project_simple_radial(
            src_centroid_w[None, :], w2c, sfm.focal_px, sfm.cx, sfm.cy, sfm.k1
        )
        if zc[0] > 0.05:
            mx = int(round(uc[0] * sx_to_mask))
            my = int(round(vc[0] * sy_to_mask))
            if 0 <= mx < mw and 0 <= my < mh:
                cent_valid += 1
                if mask_d[my, mx]:
                    cent_hits += 1

        # Surface points projection
        if len(src_pts_w) > 0:
            up, vp, zp = _project_simple_radial(
                src_pts_w, w2c, sfm.focal_px, sfm.cx, sfm.cy, sfm.k1
            )
            in_front = zp > 0.05
            if np.any(in_front):
                mxs = np.rint(up[in_front] * sx_to_mask).astype(int)
                mys = np.rint(vp[in_front] * sy_to_mask).astype(int)
                in_img = (mxs >= 0) & (mxs < mw) & (mys >= 0) & (mys < mh)
                if np.any(in_img):
                    pts_valid_total += int(in_img.sum())
                    pts_hits_total += int(mask_d[mys[in_img], mxs[in_img]].sum())

    cent_rate = (cent_hits / float(cent_valid)) if cent_valid > 0 else 0.0
    pts_rate = (pts_hits_total / float(pts_valid_total)) if pts_valid_total > 0 else cent_rate
    return pts_rate, cent_rate


def merge_loop_closed_tracklets(
    tracklets: list[Tracklet],
    sfm: ColmapVideoResult,
    mask_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    *,
    reproj_tol_px: int = 3,
    min_dino_sim_strong_geo: float = 0.32,
    min_dino_sim_reproj: float = 0.42,
    min_dino_sim_small: float = 0.48,
) -> tuple[list[list[Tracklet]], list[dict[str, Any]]]:
    """Merge temporally separated tracklets of the same physical snack using 3D SfM + DINOv3.

    Enforces hard cannot-link constraints: any two tracklets observed simultaneously in >= 2
    common frames represent distinct side-by-side physical objects and can never be merged.
    """
    n = len(tracklets)
    if n <= 1:
        return ([[t] for t in tracklets], [])

    # Build per-tracklet frame sets and hard cannot-link matrix
    det_frame_sets = [{o.frame_idx for o in t.det_obs} for t in tracklets]
    cannot_link: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if len(det_frame_sets[i] & det_frame_sets[j]) >= 2:
                cannot_link[i].add(j)
                cannot_link[j].add(i)

    # Evaluate geometrically nearby candidate pairs
    cand_edges: list[tuple[float, int, int, dict[str, Any]]] = []
    for i in range(n):
        ti = tracklets[i]
        if ti.centroid_3d is None or ti.radius_3d is None:
            continue
        for j in range(i + 1, n):
            if j in cannot_link[i]:
                continue
            tj = tracklets[j]
            if tj.centroid_3d is None or tj.radius_3d is None:
                continue

            dist = float(np.linalg.norm(ti.centroid_3d - tj.centroid_3d))
            r_scale = max(ti.radius_3d, tj.radius_3d, 1e-4)
            if dist > 1.35 * r_scale:
                continue

            dino_sim = (
                float(np.dot(ti.dino_feat, tj.dino_feat))
                if (ti.dino_feat is not None and tj.dino_feat is not None)
                else 0.5
            )
            if dino_sim < min_dino_sim_strong_geo:
                continue

            shared_pids = len(ti.colmap_pids & tj.colmap_pids)
            pts_i_in_j, cent_i_in_j = _evaluate_reprojection_hit(
                ti.points_3d, ti.centroid_3d, tj, sfm, mask_hw, orig_hw, dilate_px=reproj_tol_px
            )
            pts_j_in_i, cent_j_in_i = _evaluate_reprojection_hit(
                tj.points_3d, tj.centroid_3d, ti, sfm, mask_hw, orig_hw, dilate_px=reproj_tol_px
            )

            pts_sym = 0.5 * (pts_i_in_j + pts_j_in_i)
            pts_min = min(pts_i_in_j, pts_j_in_i)
            cent_min = min(cent_i_in_j, cent_j_in_i)
            dist_ratio = dist / r_scale

            reason: str | None = None
            if shared_pids >= 3 and pts_min >= 0.35 and dino_sim >= min_dino_sim_strong_geo:
                reason = "shared_colmap_3d"
            elif (
                cent_min >= 0.60
                and pts_sym >= 0.45
                and dist_ratio <= 0.90
                and dino_sim >= min_dino_sim_reproj
            ):
                reason = "bidirectional_3d_reproj"
            elif (
                cent_min >= 0.75
                and pts_min >= 0.40
                and dist_ratio <= 0.65
                and dino_sim >= min_dino_sim_small
            ):
                reason = "tight_centroid_reproj"

            if reason is not None:
                affinity = 0.55 * pts_sym + 0.25 * dino_sim + 0.20 * max(0.0, 1.0 - dist_ratio)
                if shared_pids >= 3:
                    affinity += 0.15
                cand_edges.append(
                    (
                        affinity,
                        i,
                        j,
                        {
                            "track_a": ti.track_id,
                            "track_b": tj.track_id,
                            "span_a": [ti.obs[0].frame_idx, ti.obs[-1].frame_idx],
                            "span_b": [tj.obs[0].frame_idx, tj.obs[-1].frame_idx],
                            "reason": reason,
                            "shared_colmap_pids": shared_pids,
                            "pts_reproj_sym": round(pts_sym, 3),
                            "cent_reproj_min": round(cent_min, 3),
                            "dist_over_radius": round(dist_ratio, 3),
                            "dino_sim": round(dino_sim, 3),
                            "affinity": round(affinity, 3),
                        },
                    )
                )

    # Greedy highest-affinity clustering respecting cluster-level cannot-link constraints
    cand_edges.sort(key=lambda e: e[0], reverse=True)
    clusters: list[set[int]] = [{i} for i in range(n)]
    owner = list(range(n))
    accepted_merges: list[dict[str, Any]] = []

    for _, i, j, meta in cand_edges:
        ci, cj = owner[i], owner[j]
        if ci == cj:
            continue
        # Ensure zero cannot-link violation between any member of ci and any member of cj
        conflict = any((b in cannot_link[a]) for a in clusters[ci] for b in clusters[cj])
        if conflict:
            continue
        # Merge smaller cluster into larger (or lower index)
        if ci > cj:
            ci, cj = cj, ci
        for m in clusters[cj]:
            owner[m] = ci
        clusters[ci].update(clusters[cj])
        clusters[cj].clear()
        accepted_merges.append(meta)

    grouped: list[list[Tracklet]] = []
    for cl in clusters:
        if not cl:
            continue
        members = sorted((tracklets[idx] for idx in cl), key=lambda t: t.obs[0].frame_idx)
        grouped.append(members)

    # Deterministic ordering: first appearance frame, then top-to-bottom, left-to-right
    grouped.sort(
        key=lambda g: (
            g[0].obs[0].frame_idx,
            round(g[0].obs[0].centroid_mask[1] / 32.0),
            g[0].obs[0].centroid_mask[0],
        )
    )
    return grouped, accepted_merges


def _compute_frame_spans(frame_indices: list[int], gap_tol: int = 8) -> list[list[int]]:
    if not frame_indices:
        return []
    ordered = sorted(set(frame_indices))
    spans: list[list[int]] = [[ordered[0], ordered[0]]]
    for fi in ordered[1:]:
        if fi <= spans[-1][1] + gap_tol:
            spans[-1][1] = fi
        else:
            spans.append([fi, fi])
    return spans


def compute_world_3d_anchor(
    grp: list[Tracklet],
    all_obs: list[TrackObs],
    sfm: ColmapVideoResult,
    mask_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    all_sfm_pts_w: np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute a static world-space 3D anchor pinned to the visual center of the instance's front surface.

    Unlike raw SIFT centroids (which bias toward textured corners), this backprojects the
    smooth interior visual centers of unclipped reference views onto the exact COLMAP surface
    depth and takes their 3D consensus, yielding rock-solid, parallax-accurate AR label placement.
    """
    mh, mw = mask_hw
    h_orig, w_orig = orig_hw
    sx_to_orig, sy_to_orig = w_orig / float(mw), h_orig / float(mh)

    det_posed = [o for o in all_obs if (not o.is_coasted) and (o.frame_idx in sfm.poses_c2w)]
    if not det_posed:
        det_posed = [o for o in all_obs if o.frame_idx in sfm.poses_c2w]
    if not det_posed:
        return None

    # Prefer unclipped views (not touching screen edges) so the visual center isn't biased by cropping
    border_margin = 6.0
    unclipped = [
        o
        for o in det_posed
        if o.xyxy[0] > border_margin
        and o.xyxy[1] > border_margin
        and o.xyxy[2] < (w_orig - border_margin)
        and o.xyxy[3] < (h_orig - border_margin)
    ]
    pool = unclipped if len(unclipped) >= 2 else det_posed
    # Rank by confidence * sqrt(area) and pick up to 8 temporally well-spaced views
    ranked = sorted(pool, key=lambda o: o.score * np.sqrt(max(o.area_px, 1)), reverse=True)
    refs: list[TrackObs] = []
    for o in ranked:
        if len(refs) >= 8:
            break
        if all(abs(o.frame_idx - prev.frame_idx) >= 3 for prev in refs):
            refs.append(o)
    if not refs:
        refs = ranked[:1]

    # Collect COLMAP 3D surface points owned by this instance (if any)
    surf_pts_list = [t.points_3d for t in grp if len(t.points_3d) > 0]
    inst_pts_w = np.concatenate(surf_pts_list, axis=0) if surf_pts_list else np.zeros((0, 3), dtype=np.float64)

    # Compute smooth interior visual centers in original pixel coordinates for each ref view
    ref_uvs: list[tuple[float, float]] = []
    for o in refs:
        cx_m, cy_m = _mask_interior_center(o.mask.astype(np.uint8))
        ref_uvs.append((cx_m * sx_to_orig, cy_m * sy_to_orig))

    # Optional ray-triangulated 3D fallback if instance has few SIFT points
    tri_pt: np.ndarray | None = None
    if len(inst_pts_w) < 2 and len(refs) >= 2:
        origins, dirs = [], []
        for o, (u, v) in zip(refs, ref_uvs):
            ori, d = _pixel_to_world_ray(
                u, v, sfm.poses_c2w[o.frame_idx], sfm.focal_px, sfm.cx, sfm.cy, sfm.k1
            )
            origins.append(ori)
            dirs.append(d)
        cand_tri = triangulate_rays(np.asarray(origins), np.asarray(dirs))
        if cand_tri is not None:
            errs = []
            pos = 0
            for o, (u, v) in zip(refs, ref_uvs):
                w2c = np.linalg.inv(sfm.poses_c2w[o.frame_idx])
                up, vp, zp = _project_simple_radial(
                    cand_tri[None, :], w2c, sfm.focal_px, sfm.cx, sfm.cy, sfm.k1
                )
                if zp[0] > 0.05:
                    pos += 1
                    errs.append(float(np.hypot(up[0] - u, vp[0] - v)))
            if pos >= max(2, int(0.75 * len(refs))) and errs and float(np.median(errs)) <= 20.0:
                tri_pt = cand_tri

    def _undistort_norm(u: float, v: float) -> tuple[float, float]:
        xd = (u - sfm.cx) / sfm.focal_px
        yd = (v - sfm.cy) / sfm.focal_px
        xn, yn = xd, yd
        for _ in range(3):
            denom = max(1.0 + sfm.k1 * (xn * xn + yn * yn), 0.2)
            xn, yn = xd / denom, yd / denom
        return xn, yn

    def _estimate_depth_in_frame(o: TrackObs, u: float, v: float) -> float | None:
        w2c = np.linalg.inv(sfm.poses_c2w[o.frame_idx])
        if len(inst_pts_w) >= 2:
            pc = inst_pts_w @ w2c[:3, :3].T + w2c[:3, 3][None, :]
            zs = pc[:, 2]
            zs = zs[zs > 0.05]
            if len(zs) >= 2:
                return float(np.median(zs))
        if tri_pt is not None:
            pc = w2c[:3, :3] @ tri_pt + w2c[:3, 3]
            if pc[2] > 0.05:
                return float(pc[2])
        if len(inst_pts_w) == 1:
            pc = w2c[:3, :3] @ inst_pts_w[0] + w2c[:3, 3]
            if pc[2] > 0.05:
                return float(pc[2])
        # Nearest global COLMAP shelf surface points around (u, v) in this frame
        if all_sfm_pts_w is not None and len(all_sfm_pts_w) > 0:
            up, vp, zp = _project_simple_radial(
                all_sfm_pts_w, w2c, sfm.focal_px, sfm.cx, sfm.cy, sfm.k1
            )
            valid = (zp > 0.05) & (up >= 0.0) & (up < w_orig) & (vp >= 0.0) & (vp < h_orig)
            if np.any(valid):
                d2 = (up[valid] - u) ** 2 + (vp[valid] - v) ** 2
                k = min(15, int(valid.sum()))
                nn_idx = np.argpartition(d2, k - 1)[:k]
                return float(np.median(zp[valid][nn_idx]))
        return None

    backproj_pts: list[np.ndarray] = []
    for o, (u, v) in zip(refs, ref_uvs):
        z_surf = _estimate_depth_in_frame(o, u, v)
        if z_surf is None or z_surf <= 0.05:
            continue
        xn, yn = _undistort_norm(u, v)
        p_cam = np.array([xn * z_surf, yn * z_surf, z_surf], dtype=np.float64)
        pose = sfm.poses_c2w[o.frame_idx]
        p_w = pose[:3, :3] @ p_cam + pose[:3, 3]
        if np.all(np.isfinite(p_w)):
            backproj_pts.append(p_w)

    if not backproj_pts:
        if tri_pt is not None:
            return tri_pt
        if len(inst_pts_w) > 0:
            return np.median(inst_pts_w, axis=0)
        return None

    return np.median(np.stack(backproj_pts, axis=0), axis=0)


def _render_frame_overlay(
    rgb: np.ndarray,
    frame_entries: list[tuple[int, str, float, np.ndarray]],  # (inst_num, label, score, mask_mh_mw)
    frame_idx: int,
    total_frames: int,
    fps: float,
    total_unique: int,
    loop_closed_count: int,
    font_hud: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    hud_height: int = 44,
    world_anchors: dict[int, np.ndarray] | None = None,
    sfm: ColmapVideoResult | None = None,
    rendered_label_positions: dict[int, list[tuple[int, float, float]]] | None = None,
) -> np.ndarray:
    """Render one crisp annotated RGB frame with persistent colors, contours, world-locked 3D IDs, and HUD."""
    h, w = rgb.shape[:2]
    vis = rgb.astype(np.float32).copy()

    # Draw larger masks first so smaller foreground snacks always stay sharp on top
    ordered = sorted(frame_entries, key=lambda e: int(e[3].sum()), reverse=True)
    resized_masks: list[tuple[int, tuple[int, int, int], np.ndarray]] = []
    for inst_num, _, _, m_small in ordered:
        col = instance_color_rgb(inst_num)
        m_u8 = cv2.resize(m_small.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        m_bool = m_u8 > 0
        vis[m_bool] = vis[m_bool] * 0.56 + np.array(col, dtype=np.float32) * 0.44
        resized_masks.append((inst_num, col, m_u8))

    canvas = np.clip(vis, 0, 255).astype(np.uint8)

    pose_w2c: np.ndarray | None = None
    if sfm is not None and frame_idx in sfm.poses_c2w:
        pose_w2c = np.linalg.inv(sfm.poses_c2w[frame_idx])

    # Crisp per-instance contours & world-locked #ID tags (constant scale — no frame-to-frame size jump)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.37
    for inst_num, col, m_u8 in resized_masks:
        contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, col, thickness=2, lineType=cv2.LINE_AA)

        anchor_uv: tuple[float, float] | None = None
        used_world_3d = False
        if (
            pose_w2c is not None
            and sfm is not None
            and world_anchors is not None
            and inst_num in world_anchors
        ):
            pt_w = world_anchors[inst_num]
            up, vp, zp = _project_simple_radial(
                pt_w[None, :], pose_w2c, sfm.focal_px, sfm.cx, sfm.cy, sfm.k1
            )
            if zp[0] > 0.05:
                anchor_uv = (float(up[0]), float(vp[0]))
                used_world_3d = True

        if anchor_uv is None:
            cx_f, cy_f = _mask_interior_center(m_u8)
            anchor_uv = (cx_f, cy_f)

        u_f, v_f = anchor_uv
        tag = f"#{inst_num}"
        (tw, th), _ = cv2.getTextSize(tag, font, font_scale, 1)

        if used_world_3d:
            # Rigid world-locked placement: let tags glide smoothly off-screen without sticky border clamping
            tx = int(round(u_f - 0.5 * tw))
            ty = int(round(v_f + 0.5 * th))
            if tx + tw < 2 or tx > w - 2 or (ty - th) < hud_height + 2 or ty > h - 2:
                continue
        else:
            tx = int(np.clip(round(u_f - 0.5 * tw), 2, max(2, w - tw - 4)))
            ty = int(
                np.clip(
                    round(v_f + 0.5 * th),
                    hud_height + th + 4,
                    max(hud_height + th + 4, h - 4),
                )
            )

        if rendered_label_positions is not None:
            rendered_label_positions.setdefault(inst_num, []).append((frame_idx, u_f, v_f))

        rx1, ry1 = max(0, tx - 2), max(hud_height, ty - th - 2)
        rx2, ry2 = min(w - 1, tx + tw + 2), min(h - 1, ty + 2)
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (16, 18, 24), thickness=-1)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), col, thickness=1)
        cv2.putText(canvas, tag, (tx, ty), font, font_scale, (250, 252, 255), 1, cv2.LINE_AA)

    # Top translucent HUD banner
    pil = Image.fromarray(canvas).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([(0, 0), (w, hud_height)], fill=(12, 16, 24, 210))
    ts = frame_idx / max(fps, 1.0)
    line1 = f"SceneDex Video Instances | {frame_idx + 1:03d}/{total_frames:03d} ({ts:04.1f}s)"
    line2 = f"Visible: {len(frame_entries):3d} | Total Unique: {total_unique} (Loop-Closed: {loop_closed_count})"
    draw.text((10, 4), line1, font=font_hud, fill=(245, 248, 255, 255))
    draw.text((10, 22), line2, font=font_hud, fill=(115, 232, 175, 255))
    composed = np.asarray(Image.alpha_composite(pil, overlay).convert("RGB"))
    return composed


def _make_grid(images: list[np.ndarray], cols: int = 4, pad: int = 8) -> np.ndarray:
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    ih, iw = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    grid = np.full(
        (rows * ih + (rows + 1) * pad, cols * iw + (cols + 1) * pad, 3),
        18,
        dtype=np.uint8,
    )
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        y = pad + r * (ih + pad)
        x = pad + c * (iw + pad)
        if img.shape[:2] != (ih, iw):
            img = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_AREA)
        grid[y : y + ih, x : x + iw] = img
    return grid


def _save_rgb(path: Path, rgb: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(path),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )


def _export_shelf_ply(
    sfm: ColmapVideoResult,
    instance_records: list[dict[str, Any]],
    out_ply: Path,
) -> None:
    """Export COLMAP 3D shelf sparse cloud + highlighted 3D instance centroid spheres as one PLY."""
    pts_list = []
    cols_list = []
    if sfm.points3d_xyz:
        bg_pts = np.asarray(list(sfm.points3d_xyz.values()), dtype=np.float64)
        bg_cols = np.asarray(list(sfm.points3d_rgb.values()), dtype=np.uint8)
        pts_list.append(bg_pts)
        cols_list.append(bg_cols)

    # Add a small colored cluster of points at each instance's 3D centroid for easy 3D inspection
    rng = np.random.default_rng(0)
    unit_offsets = rng.normal(size=(24, 3))
    unit_offsets /= np.maximum(np.linalg.norm(unit_offsets, axis=1, keepdims=True), 1e-6)
    for rec in instance_records:
        pos = rec.get("position_3d")
        rad = rec.get("radius_3d")
        if pos is None:
            continue
        r = max(float(rad or 0.05) * 0.25, 0.01)
        c_pts = np.asarray(pos, dtype=np.float64)[None, :] + unit_offsets * r
        col = np.array(instance_color_rgb(rec["numeric_id"]), dtype=np.uint8)
        c_cols = np.tile(col[None, :], (len(c_pts), 1))
        pts_list.append(c_pts)
        cols_list.append(c_cols)

    if pts_list:
        all_pts = np.concatenate(pts_list, axis=0)
        all_cols = np.concatenate(cols_list, axis=0)
        pc = trimesh.PointCloud(vertices=all_pts, colors=all_cols)
        pc.export(str(out_ply))


def _dets_cache_key(v_path: Path, n_frames: int, cfg: VideoTrackerConfig) -> str:
    payload = {
        "video_name": v_path.name,
        "video_size": v_path.stat().st_size if v_path.exists() else 0,
        "n_frames": n_frames,
        "prompts": list(cfg.prompts),
        "split_prompts": list(cfg.split_prompts),
        "score_threshold": cfg.score_threshold,
        "max_mask_dim": cfg.max_mask_dim,
        "min_mask_area_px": cfg.min_mask_area_px,
        "max_mask_area_frac": cfg.max_mask_area_frac,
        "split_clumps": cfg.split_clumps,
        "min_clump_area_frac": cfg.min_clump_area_frac,
        "split_score_thresh": cfg.split_score_thresh,
        "max_split_crops": cfg.max_split_crops,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _save_dets_cache(
    cache_path: Path,
    cache_key: str,
    mask_hw: tuple[int, int],
    per_frame_dets: list[list[Detection2D]],
) -> None:
    mh, mw = mask_hw
    flat_masks: list[np.ndarray] = []
    meta_rows: list[list[Any]] = []
    for fi, dets in enumerate(per_frame_dets):
        for d in dets:
            flat_masks.append(np.packbits(d.mask.reshape(-1)))
            meta_rows.append(
                [fi, d.label, round(float(d.score), 4), [round(float(v), 2) for v in d.xyxy]]
            )
    packed = np.stack(flat_masks, axis=0) if flat_masks else np.zeros((0, (mh * mw + 7) // 8), dtype=np.uint8)
    np.savez_compressed(
        cache_path,
        cache_key=np.array(cache_key),
        mask_hw=np.array([mh, mw], dtype=np.int32),
        n_frames=np.array(len(per_frame_dets), dtype=np.int32),
        packed_masks=packed,
        meta_json=np.array(json.dumps(meta_rows)),
    )


def _load_dets_cache(
    cache_path: Path, expected_key: str
) -> tuple[tuple[int, int], list[list[Detection2D]]] | None:
    if not cache_path.exists():
        return None
    try:
        data = np.load(cache_path, allow_pickle=False)
        if str(data["cache_key"]) != expected_key:
            return None
        mh, mw = int(data["mask_hw"][0]), int(data["mask_hw"][1])
        n_frames = int(data["n_frames"])
        packed = data["packed_masks"]
        meta_rows = json.loads(str(data["meta_json"]))
        per_frame: list[list[Detection2D]] = [[] for _ in range(n_frames)]
        n_bits = mh * mw
        for row, bits in zip(meta_rows, packed):
            fi, lbl, sc, xyxy = int(row[0]), str(row[1]), float(row[2]), tuple(float(v) for v in row[3])
            mask = np.unpackbits(bits)[:n_bits].reshape(mh, mw).astype(bool)
            per_frame[fi].append(
                Detection2D(
                    frame_idx=fi,
                    frame_id=f"{fi:06d}",
                    label=lbl,
                    score=sc,
                    xyxy=xyxy,
                    mask=mask,
                )
            )
        return (mh, mw), per_frame
    except Exception:
        return None


def _compute_trajectory_jitter(
    positions_by_inst: dict[int, list[tuple[int, float, float]]],
) -> dict[str, float]:
    """Measure frame-to-frame 2nd-derivative acceleration `||p(t+1) - 2p(t) + p(t-1)||` in pixels."""
    accels: list[float] = []
    for pts in positions_by_inst.values():
        if len(pts) < 3:
            continue
        pts_s = sorted(pts, key=lambda x: x[0])
        for k in range(1, len(pts_s) - 1):
            f0, x0, y0 = pts_s[k - 1]
            f1, x1, y1 = pts_s[k]
            f2, x2, y2 = pts_s[k + 1]
            if f1 == f0 + 1 and f2 == f1 + 1:
                ax = x2 - 2.0 * x1 + x0
                ay = y2 - 2.0 * y1 + y0
                accels.append(float(np.hypot(ax, ay)))
    if not accels:
        return {"median_px": 0.0, "p90_px": 0.0, "mean_px": 0.0}
    arr = np.asarray(accels, dtype=np.float64)
    return {
        "median_px": round(float(np.median(arr)), 3),
        "p90_px": round(float(np.percentile(arr, 90)), 3),
        "mean_px": round(float(np.mean(arr)), 3),
    }


def _sam3_worker_shard(
    worker_args: tuple[int, str, list[int], dict[str, Any]],
) -> tuple[tuple[int, int], dict[int, list[Detection2D]]]:
    """Process a contiguous shard of video frames on one dedicated GPU."""
    gpu_id, video_path_str, frame_indices, cfg_dict = worker_args
    device_str = f"cuda:{gpu_id}"

    cap = cv2.VideoCapture(video_path_str)
    wanted = set(frame_indices)
    max_wanted = max(frame_indices) if frame_indices else -1
    frames_local: dict[int, np.ndarray] = {}
    fi = 0
    while fi <= max_wanted:
        ok, bgr = cap.read()
        if not ok:
            break
        if fi in wanted:
            frames_local[fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fi += 1
    cap.release()

    segmenter = SAM3Segmenter(
        weights_dir=cfg_dict["sam3_weights"],
        device=device_str,
        score_threshold=cfg_dict["score_threshold"],
        mask_size=None,
        max_mask_dim=cfg_dict["max_mask_dim"],
        max_mask_area_frac=cfg_dict["max_mask_area_frac"],
        min_mask_area_px=cfg_dict["min_mask_area_px"],
        suppress_nested_graphics=True,
    )
    sample_rgb = frames_local[frame_indices[0]]
    mask_hw = segmenter._resolve_mask_size(*sample_rgb.shape[:2])

    results: dict[int, list[Detection2D]] = {}
    t0 = time.time()
    for step, idx in enumerate(frame_indices):
        rgb = frames_local[idx]
        if cfg_dict["split_clumps"]:
            dets = segmenter.segment_image_fine(
                rgb,
                prompts=cfg_dict["prompts"],
                split_prompts=cfg_dict["split_prompts"],
                frame_idx=idx,
                frame_id=f"{idx:06d}",
                score_threshold=cfg_dict["score_threshold"],
                min_clump_area_frac=cfg_dict["min_clump_area_frac"],
                split_score_thresh=cfg_dict["split_score_thresh"],
                max_split_crops=cfg_dict["max_split_crops"],
                non_overlapping=True,
            )
        else:
            dets = segmenter.segment_image(
                rgb,
                prompts=cfg_dict["prompts"],
                frame_idx=idx,
                frame_id=f"{idx:06d}",
                score_threshold=cfg_dict["score_threshold"],
                non_overlapping=True,
            )
        results[idx] = dets
        if (step + 1) % 40 == 0 or (step + 1) == len(frame_indices):
            fps_w = (step + 1) / max(time.time() - t0, 1e-3)
            print(
                f"  [SAM3 GPU{gpu_id}] {step + 1:3d}/{len(frame_indices)} frames "
                f"({fps_w:.2f} fps) | f{idx:03d} dets={len(dets):3d}",
                flush=True,
            )
    return mask_hw, results


def run_video_instance_tracking(
    video_path: str | Path,
    out_dir: str | Path,
    cfg: VideoTrackerConfig | None = None,
) -> dict[str, Any]:
    """Run full-video open-vocabulary instance segmentation, tracking, 3D loop closure, and export."""
    t0 = time.time()
    cfg = cfg or VideoTrackerConfig()
    v_path = Path(video_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Decode all video frames
    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {v_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames_rgb: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb:
        raise RuntimeError(f"Video contains zero frames: {v_path}")

    n_frames = len(frames_rgb)
    h_orig, w_orig = frames_rgb[0].shape[:2]
    out_fps = cfg.render_fps if cfg.render_fps is not None else src_fps
    print(
        f"[VideoTracker] Loaded {v_path.name}: {n_frames} frames, {w_orig}x{h_orig} @ {src_fps:.2f} FPS "
        f"(split_clumps={cfg.split_clumps})"
    )

    # 2. Per-frame SAM 3 open-vocabulary detection (reuse cache if exact config matches)
    t_det = time.time()
    cache_path = out_path / "sam3_dets_cache.npz"
    cache_key = _dets_cache_key(v_path, n_frames, cfg)
    cached = _load_dets_cache(cache_path, cache_key)
    per_frame_dets: list[list[Detection2D]]
    mask_hw: tuple[int, int]

    if cached is not None:
        mask_hw, per_frame_dets = cached
        total_2d = sum(len(d) for d in per_frame_dets)
        print(
            f"[VideoTracker] Reused cached SAM 3 detections ({total_2d} masks across {n_frames} frames) "
            f"in {time.time() - t_det:.2f}s"
        )
    elif cfg.gpu_ids is not None and len(cfg.gpu_ids) > 1:
        per_frame_dets = [[] for _ in range(n_frames)]
        gpus = list(cfg.gpu_ids)
        shards = [list(range(i, n_frames, len(gpus))) for i in range(len(gpus))]
        cfg_dict = {
            "sam3_weights": str(cfg.sam3_weights),
            "prompts": list(cfg.prompts),
            "split_prompts": list(cfg.split_prompts),
            "score_threshold": cfg.score_threshold,
            "max_mask_dim": cfg.max_mask_dim,
            "max_mask_area_frac": cfg.max_mask_area_frac,
            "min_mask_area_px": cfg.min_mask_area_px,
            "split_clumps": cfg.split_clumps,
            "min_clump_area_frac": cfg.min_clump_area_frac,
            "split_score_thresh": cfg.split_score_thresh,
            "max_split_crops": cfg.max_split_crops,
        }
        print(f"[VideoTracker] Launching {len(gpus)} parallel SAM 3 workers on GPUs {gpus}...")
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=len(gpus))
        try:
            worker_outputs = pool.map(
                _sam3_worker_shard,
                [(g, str(v_path.resolve()), sh, cfg_dict) for g, sh in zip(gpus, shards) if sh],
            )
            pool.close()
            pool.join()
        except Exception:
            pool.terminate()
            pool.join()
            raise
        mask_hw = worker_outputs[0][0]
        for _, res_dict in worker_outputs:
            for fi, dets in res_dict.items():
                per_frame_dets[fi] = dets
        total_2d = sum(len(d) for d in per_frame_dets)
        _save_dets_cache(cache_path, cache_key, mask_hw, per_frame_dets)
        print(
            f"[VideoTracker] Multi-GPU SAM 3 finished in {time.time() - t_det:.1f}s: "
            f"{total_2d} total 2D masks across {n_frames} frames (cached to {cache_path.name})"
        )
    else:
        per_frame_dets = [[] for _ in range(n_frames)]
        segmenter = SAM3Segmenter(
            weights_dir=cfg.sam3_weights,
            device=cfg.device,
            score_threshold=cfg.score_threshold,
            mask_size=None,
            max_mask_dim=cfg.max_mask_dim,
            max_mask_area_frac=cfg.max_mask_area_frac,
            min_mask_area_px=cfg.min_mask_area_px,
            suppress_nested_graphics=True,
        )
        mask_hw = segmenter._resolve_mask_size(h_orig, w_orig)

        total_2d = 0
        for fi, rgb in enumerate(frames_rgb):
            if cfg.split_clumps:
                dets = segmenter.segment_image_fine(
                    rgb,
                    prompts=cfg.prompts,
                    split_prompts=cfg.split_prompts,
                    frame_idx=fi,
                    frame_id=f"{fi:06d}",
                    score_threshold=cfg.score_threshold,
                    min_clump_area_frac=cfg.min_clump_area_frac,
                    split_score_thresh=cfg.split_score_thresh,
                    max_split_crops=cfg.max_split_crops,
                    non_overlapping=True,
                )
            else:
                dets = segmenter.segment_image(
                    rgb,
                    prompts=cfg.prompts,
                    frame_idx=fi,
                    frame_id=f"{fi:06d}",
                    score_threshold=cfg.score_threshold,
                    non_overlapping=True,
                )
            per_frame_dets[fi] = dets
            total_2d += len(dets)
            if (fi + 1) % 100 == 0 or (fi + 1) == n_frames:
                elapsed = time.time() - t_det
                print(
                    f"  [SAM3] {fi + 1:4d}/{n_frames} frames ({(fi + 1) / max(elapsed, 1e-3):.1f} fps) | "
                    f"frame dets={len(dets):3d}, total_2d={total_2d}"
                )
        del segmenter
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        _save_dets_cache(cache_path, cache_key, mask_hw, per_frame_dets)
    det_time = time.time() - t_det

    # 3. Frame-to-frame dense optical-flow mask-warped Hungarian tracking
    t_trk = time.time()
    tracklets = track_detections_optical_flow(
        frames_rgb,
        per_frame_dets,
        mask_hw=mask_hw,
        assoc_iou_thresh=cfg.assoc_iou_thresh,
        assoc_contain_thresh=cfg.assoc_contain_thresh,
        assoc_min_size_ratio=cfg.assoc_min_size_ratio,
        max_coast_frames=cfg.max_coast_frames,
        min_mask_area_px=cfg.min_mask_area_px,
        min_track_det_frames=cfg.min_track_det_frames,
    )
    trk_time = time.time() - t_trk
    print(
        f"[VideoTracker] Optical-flow tracking finished in {trk_time:.1f}s: "
        f"{total_2d} 2D detections -> {len(tracklets)} continuous tracklets"
    )

    # 4. Global pycolmap SfM + 3D/DINOv3 loop-closure instance merging
    sfm: ColmapVideoResult | None = None
    accepted_merges: list[dict[str, Any]] = []
    sfm_time = 0.0
    if cfg.enable_loop_closure and len(tracklets) > 1:
        t_sfm = time.time()
        print(
            f"[VideoTracker] Running pycolmap SfM (stride={cfg.sfm_keyframe_stride}) "
            "for global 3D loop closure..."
        )
        sfm = run_colmap_video_sfm(
            frames_rgb,
            work_dir=out_path / "colmap",
            stride=cfg.sfm_keyframe_stride,
            num_threads=cfg.sfm_num_threads,
            max_features=cfg.sfm_max_features,
        )
        if sfm is not None:
            print(
                f"[VideoTracker] COLMAP registered {sfm.num_registered_kf}/{sfm.num_input_kf} keyframes, "
                f"{len(sfm.points3d_xyz)} 3D points, reproj={sfm.mean_reproj_err_px:.3f}px"
            )
            dino_dev = f"cuda:{cfg.gpu_ids[0]}" if cfg.gpu_ids else cfg.device
            encoder = DINOv3Encoder(weights_dir=cfg.dinov3_weights, device=dino_dev)
            _populate_tracklet_geometry_and_appearance(tracklets, frames_rgb, sfm, encoder, mask_hw)
            del encoder
            grouped_tracklets, accepted_merges = merge_loop_closed_tracklets(
                tracklets,
                sfm,
                mask_hw=mask_hw,
                orig_hw=(h_orig, w_orig),
                reproj_tol_px=cfg.reproj_tol_px,
                min_dino_sim_strong_geo=cfg.min_dino_sim_strong_geo,
                min_dino_sim_reproj=cfg.min_dino_sim_reproj,
                min_dino_sim_small=cfg.min_dino_sim_small,
            )
            print(
                f"[VideoTracker] Loop-closure merged {len(tracklets)} tracklets -> "
                f"{len(grouped_tracklets)} unique physical instances ({len(accepted_merges)} merges)"
            )
        else:
            print("[VideoTracker] Warning: COLMAP SfM failed; keeping continuous optical-flow tracklets.")
            grouped_tracklets = [[t] for t in tracklets]
        sfm_time = time.time() - t_sfm
    else:
        grouped_tracklets = [[t] for t in tracklets]

    # 5. Consolidate final globally unique instances, compute world-locked 3D anchors & per-frame lookup
    per_frame_instances: list[list[tuple[int, str, float, np.ndarray]]] = [[] for _ in range(n_frames)]
    instance_records: list[dict[str, Any]] = []
    world_anchors: dict[int, np.ndarray] = {}
    baseline_2d_positions: dict[int, list[tuple[int, float, float]]] = {}
    all_sfm_pts_w = (
        np.asarray(list(sfm.points3d_xyz.values()), dtype=np.float64)
        if (sfm is not None and sfm.points3d_xyz)
        else None
    )
    sx_mask_to_orig, sy_mask_to_orig = w_orig / float(mask_hw[1]), h_orig / float(mask_hw[0])

    crops_dir = out_path / "crops"
    if cfg.save_crops:
        if crops_dir.exists():
            shutil.rmtree(crops_dir)
        crops_dir.mkdir(parents=True, exist_ok=True)

    loop_closed_instances = 0
    for idx, grp in enumerate(grouped_tracklets):
        inst_num = idx + 1
        inst_id = f"obj_{inst_num:03d}"

        # Deduplicate observations if two merged tracklets ever touched the same single frame
        obs_by_frame: dict[int, TrackObs] = {}
        for trk in grp:
            for o in trk.obs:
                prev = obs_by_frame.get(o.frame_idx)
                if prev is None or (prev.is_coasted and not o.is_coasted) or (o.score > prev.score):
                    obs_by_frame[o.frame_idx] = o

        all_obs = [obs_by_frame[f] for f in sorted(obs_by_frame.keys())]
        det_obs = [o for o in all_obs if not o.is_coasted]
        label_votes: dict[str, float] = defaultdict(float)
        for o in det_obs:
            label_votes[o.label] += o.score
        primary_lbl = max(label_votes.items(), key=lambda kv: kv[1])[0] if label_votes else "snack"

        for o in all_obs:
            per_frame_instances[o.frame_idx].append((inst_num, primary_lbl, o.score, o.mask))
            baseline_2d_positions.setdefault(inst_num, []).append(
                (
                    o.frame_idx,
                    o.centroid_mask[0] * sx_mask_to_orig,
                    o.centroid_mask[1] * sy_mask_to_orig,
                )
            )

        # Compute static world-space 3D visual-center anchor so #ID floats stationary in 3D
        anchor_3d: np.ndarray | None = None
        if sfm is not None:
            anchor_3d = compute_world_3d_anchor(
                grp,
                all_obs,
                sfm,
                mask_hw=mask_hw,
                orig_hw=(h_orig, w_orig),
                all_sfm_pts_w=all_sfm_pts_w,
            )
            if anchor_3d is not None:
                world_anchors[inst_num] = anchor_3d

        # Best sharp frame for crop export
        best_o = max(
            det_obs or all_obs,
            key=lambda o: o.score * np.sqrt(max(o.area_px, 1)) * (1.0 + 0.0005 * compute_sharpness(
                frames_rgb[o.frame_idx][
                    max(0, int(o.xyxy[1])) : min(h_orig, max(int(o.xyxy[3]), int(o.xyxy[1]) + 1)),
                    max(0, int(o.xyxy[0])) : min(w_orig, max(int(o.xyxy[2]), int(o.xyxy[0]) + 1)),
                ]
            )),
        )

        crop_rel: str | None = None
        if cfg.save_crops:
            rgb_b = frames_rgb[best_o.frame_idx]
            x1, y1, x2, y2 = [int(round(v)) for v in best_o.xyxy]
            pad_x = int(0.14 * max(x2 - x1, 12))
            pad_y = int(0.14 * max(y2 - y1, 12))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w_orig, x2 + pad_x), min(h_orig, y2 + pad_y)
            crop = rgb_b[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                crop_name = f"{inst_id}.jpg"
                _save_rgb(crops_dir / crop_name, crop, quality=92)
                crop_rel = f"crops/{crop_name}"

        spans = _compute_frame_spans([o.frame_idx for o in all_obs], gap_tol=12)
        is_loop_closed = len(grp) >= 2 and len(spans) >= 2 and (spans[-1][0] - spans[0][1]) >= 25
        if is_loop_closed:
            loop_closed_instances += 1

        # Aggregate 3D centroid & radius across merged tracklets
        valid_c = [t.centroid_3d for t in grp if t.centroid_3d is not None]
        valid_r = [t.radius_3d for t in grp if t.radius_3d is not None]
        pos_3d = (
            anchor_3d.tolist()
            if anchor_3d is not None
            else (np.mean(np.stack(valid_c, axis=0), axis=0).tolist() if valid_c else None)
        )
        rad_3d = float(np.median(valid_r)) if valid_r else None
        n_pts3d = int(sum(len(t.colmap_pids) for t in grp))

        instance_records.append(
            {
                "instance_id": inst_id,
                "numeric_id": inst_num,
                "label": primary_lbl,
                "color_rgb": list(instance_color_rgb(inst_num)),
                "score_mean": round(float(np.mean([o.score for o in det_obs])) if det_obs else 0.0, 3),
                "score_max": round(float(np.max([o.score for o in det_obs])) if det_obs else 0.0, 3),
                "first_frame": int(all_obs[0].frame_idx),
                "last_frame": int(all_obs[-1].frame_idx),
                "num_frames_visible": len(all_obs),
                "num_frames_detected": len(det_obs),
                "num_merged_tracklets": len(grp),
                "is_loop_closed": is_loop_closed,
                "frame_spans": spans,
                "best_frame_idx": int(best_o.frame_idx),
                "best_bbox_xyxy": [round(float(v), 1) for v in best_o.xyxy],
                "best_area_px_mask": int(best_o.area_px),
                "position_3d": [round(float(v), 4) for v in pos_3d] if pos_3d is not None else None,
                "anchor_3d": [round(float(v), 4) for v in anchor_3d.tolist()] if anchor_3d is not None else None,
                "radius_3d": round(rad_3d, 4) if rad_3d is not None else None,
                "num_colmap_points_3d": n_pts3d,
                "crop_path": crop_rel,
            }
        )

    print(
        f"[VideoTracker] Computed world-locked 3D anchors for {len(world_anchors)}/{len(instance_records)} instances"
    )

    # 6. Render FULL-LENGTH 30 FPS H.264 annotated MP4 video & capture keyframe visuals
    t_ren = time.time()
    out_mp4 = out_path / "tracked_instances.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg not found in PATH; required to encode H.264 MP4.")

    out_w = w_orig - (w_orig % 2)
    out_h = h_orig - (h_orig % 2)
    font_hud = _load_font(14)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{out_fps:.3f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    timeline_indices = set(np.linspace(0, n_frames - 1, min(12, n_frames), dtype=int).tolist())
    # Also find the best Pass-1 vs Pass-2 frame pairs that share the most loop-closed instances!
    lc_ids = {rec["numeric_id"] for rec in instance_records if rec["is_loop_closed"]}
    mid_f = n_frames // 2
    p1_frame_lc = [
        {e[0] for e in per_frame_instances[f] if e[0] in lc_ids} for f in range(mid_f)
    ]
    p2_frame_lc = [
        {e[0] for e in per_frame_instances[f] if e[0] in lc_ids} for f in range(mid_f, n_frames)
    ]
    lc_pairs: list[tuple[int, int, int]] = []  # (shared_count, f1, f2)
    if lc_ids:
        used_f1: list[int] = []
        used_f2: list[int] = []
        cands = []
        for f1 in range(0, mid_f, 5):
            s1 = p1_frame_lc[f1]
            if len(s1) < 3:
                continue
            for f2_off in range(0, len(p2_frame_lc), 5):
                s2 = p2_frame_lc[f2_off]
                if len(s2) < 3:
                    continue
                sh = len(s1 & s2)
                if sh >= 3:
                    cands.append((sh, f1, mid_f + f2_off))
        cands.sort(reverse=True)
        for sh, f1, f2 in cands:
            if len(lc_pairs) >= 4:
                break
            if all(abs(f1 - u1) >= 28 for u1 in used_f1) and all(abs(f2 - u2) >= 28 for u2 in used_f2):
                lc_pairs.append((sh, f1, f2))
                used_f1.append(f1)
                used_f2.append(f2)

    needed_frames = set(timeline_indices)
    for _, f1, f2 in lc_pairs:
        needed_frames.add(f1)
        needed_frames.add(f2)
    rendered_cache: dict[int, np.ndarray] = {}
    rendered_label_positions: dict[int, list[tuple[int, float, float]]] = {}

    try:
        for fi in range(n_frames):
            rendered = _render_frame_overlay(
                frames_rgb[fi],
                per_frame_instances[fi],
                frame_idx=fi,
                total_frames=n_frames,
                fps=out_fps,
                total_unique=len(instance_records),
                loop_closed_count=loop_closed_instances,
                font_hud=font_hud,
                world_anchors=world_anchors,
                sfm=sfm,
                rendered_label_positions=rendered_label_positions,
            )
            if rendered.shape[1] != out_w or rendered.shape[0] != out_h:
                rendered = cv2.resize(rendered, (out_w, out_h), interpolation=cv2.INTER_AREA)
            if fi in needed_frames:
                rendered_cache[fi] = rendered
            assert proc.stdin is not None
            proc.stdin.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR).tobytes())
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (exit={ret}):\n{stderr[-1000:]}")
    ren_time = time.time() - t_ren

    # 7. Save timeline contact sheet, loop-closure proof sheet, instance crop gallery, and 3D PLY
    timeline_imgs = [rendered_cache[fi] for fi in sorted(timeline_indices) if fi in rendered_cache]
    if timeline_imgs:
        _save_rgb(out_path / "timeline_grid.jpg", _make_grid(timeline_imgs, cols=4))

    if lc_pairs:
        pair_cards = []
        for sh, f1, f2 in lc_pairs:
            img1 = rendered_cache[f1]
            img2 = rendered_cache[f2]
            pair = np.hstack([img1, np.full((img1.shape[0], 6, 3), (40, 220, 140), dtype=np.uint8), img2])
            hdr = np.full((34, pair.shape[1], 3), (18, 28, 24), dtype=np.uint8)
            cv2.putText(
                hdr,
                f"Loop-Closure Match: Pass-1 f{f1:03d} ({f1/out_fps:.1f}s) <-> Pass-2 f{f2:03d} ({f2/out_fps:.1f}s) | {sh} shared IDs",
                (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (140, 255, 195),
                1,
                cv2.LINE_AA,
            )
            pair_cards.append(np.vstack([hdr, pair]))
        _save_rgb(out_path / "loop_closure_proof.jpg", _make_grid(pair_cards, cols=2, pad=12))

    # Build instance gallery showing top unique tracked snack instances
    if cfg.save_crops:
        gallery_recs = sorted(
            instance_records,
            key=lambda r: (r["is_loop_closed"], r["num_frames_visible"], r["score_max"]),
            reverse=True,
        )[: cfg.max_gallery_items]
        tile_sz = 160
        tiles = []
        for rec in gallery_recs:
            cp = out_path / rec["crop_path"] if rec["crop_path"] else None
            if cp is None or not cp.exists():
                continue
            bgr = cv2.imread(str(cp))
            if bgr is None:
                continue
            rgb_c = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ch, cw = rgb_c.shape[:2]
            scale = min(tile_sz / float(max(cw, 1)), tile_sz / float(max(ch, 1)))
            nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
            resized = cv2.resize(rgb_c, (nw, nh), interpolation=cv2.INTER_AREA)
            card = np.full((tile_sz + 32, tile_sz, 3), (22, 24, 30), dtype=np.uint8)
            ox = (tile_sz - nw) // 2
            oy = (tile_sz - nh) // 2
            card[oy : oy + nh, ox : ox + nw] = resized
            col = instance_color_rgb(rec["numeric_id"])
            cv2.rectangle(card, (0, 0), (tile_sz - 1, tile_sz + 31), col, 2)
            lc_tag = " [2P]" if rec["is_loop_closed"] else ""
            cv2.putText(
                card,
                f"#{rec['numeric_id']} {rec['num_frames_visible']}f{lc_tag}",
                (6, tile_sz + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (250, 252, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                card,
                f"{rec['label'][:13]} {rec['score_max']:.2f}",
                (6, tile_sz + 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (180, 215, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(card)
        if tiles:
            _save_rgb(out_path / "instance_gallery.jpg", _make_grid(tiles, cols=8, pad=6))

    if sfm is not None:
        _export_shelf_ply(sfm, instance_records, out_path / "shelf_instances_3d.ply")

    # 8. Save full structured catalog JSON (including label-stability jitter metrics)
    vis_counts = [len(x) for x in per_frame_instances]
    jitter_world_3d = _compute_trajectory_jitter(rendered_label_positions)
    jitter_2d_baseline = _compute_trajectory_jitter(baseline_2d_positions)
    summary = {
        "video_path": str(v_path),
        "num_frames": n_frames,
        "resolution_wh": [w_orig, h_orig],
        "fps": round(out_fps, 3),
        "prompts": list(cfg.prompts),
        "score_threshold": cfg.score_threshold,
        "total_2d_detections": total_2d,
        "num_continuous_tracklets": len(tracklets),
        "num_loop_closure_merges": len(accepted_merges),
        "num_unique_instances": len(instance_records),
        "num_loop_closed_instances": loop_closed_instances,
        "num_world_3d_anchors": len(world_anchors),
        "label_jitter_world_3d": jitter_world_3d,
        "label_jitter_2d_baseline": jitter_2d_baseline,
        "visible_per_frame_min": int(min(vis_counts)) if vis_counts else 0,
        "visible_per_frame_mean": round(float(np.mean(vis_counts)), 1) if vis_counts else 0.0,
        "visible_per_frame_max": int(max(vis_counts)) if vis_counts else 0,
        "label_distribution": dict(Counter(r["label"] for r in instance_records).most_common()),
        "sfm": (
            {
                "num_input_keyframes": sfm.num_input_kf,
                "num_registered_keyframes": sfm.num_registered_kf,
                "num_points_3d": len(sfm.points3d_xyz),
                "mean_reproj_err_px": round(sfm.mean_reproj_err_px, 3),
            }
            if sfm is not None
            else None
        ),
        "timings_s": {
            "sam3_detection": round(det_time, 1),
            "optical_flow_tracking": round(trk_time, 1),
            "colmap_and_loop_closure": round(sfm_time, 1),
            "video_rendering": round(ren_time, 1),
            "total": round(time.time() - t0, 1),
        },
        "outputs": {
            "video_mp4": str(out_mp4),
            "timeline_grid": str(out_path / "timeline_grid.jpg"),
            "loop_closure_proof": str(out_path / "loop_closure_proof.jpg") if lc_pairs else None,
            "instance_gallery": str(out_path / "instance_gallery.jpg") if cfg.save_crops else None,
            "shelf_3d_ply": str(out_path / "shelf_instances_3d.ply") if sfm is not None else None,
        },
        "loop_closure_merges": accepted_merges,
        "instances": instance_records,
    }
    (out_path / "instances.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[VideoTracker] DONE in {summary['timings_s']['total']}s -> {out_mp4} "
        f"({out_mp4.stat().st_size / 1e6:.2f} MB) | "
        f"{len(instance_records)} unique instances ({loop_closed_instances} verified 2-pass loop-closed) | "
        f"label jitter median: 2D={jitter_2d_baseline['median_px']:.2f}px -> 3D-locked={jitter_world_3d['median_px']:.2f}px "
        f"(p90: {jitter_2d_baseline['p90_px']:.2f}px -> {jitter_world_3d['p90_px']:.2f}px)"
    )
    return summary
