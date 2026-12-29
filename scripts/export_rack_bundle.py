#!/usr/bin/env python3
"""Export 5-tier wire-basket snack rack SKU bundle + clean RGBA hero cutouts for Hunyuan3D-2.1 & Metric6D-Omni.

Designed for open multi-SKU baskets (e.g. data/my_phone/20261228-155426.mp4):
  1. Fits an upright metric Rack coordinate frame (+X left->right, +Y front->back, +Z bottom->top)
     directly from COLMAP's 5 horizontal sweep trajectories and inter-tier vertical vectors.
  2. Segments tracked 3D instances into the 5 physical tiers via Z valleys, filters wire-mesh slivers,
     and clusters each tier by DINOv3 + chroma-weighted Lab color + metric size into visually pure SKUs.
  3. Collects occlusion-guarded multi-view SAM 3 observations per instance (front-most depth guard +
     Lab/size consistency against the tracker's ground-truth `best_frame_idx` mask).
  4. Selects sharp, high-solidity, unclipped hero RGBA cutouts (512x512) per SKU cluster and saves
     `shelf_bundle.json`, `shelf_bundle_arrays.npz`, `hero_rgba/*.png`, `hero_rgba_grid.jpg`, and
     `sku_clusters_grid.jpg` in the exact schema expected by `gen_shelf_bin_meshes.py`,
     `calibrate_shelf_bin_meshes.py`, and `estimate_shelf_6dof.py`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import pycolmap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from scenedex.pipeline.dinov3_encoder import DINOv3Encoder
from scenedex.pipeline.sam3_segmenter import Detection2D
from scenedex.pipeline.video_instance_tracker import _project_simple_radial


# 5-tier vertical boundaries in calibrated metric Rack Z (mm) (valleys between the 5 sharp Z peaks)
TIER_Z_THRESH_MM = (280.0, -30.0, -320.0, -605.0)
# Cluster counts per tier tuned from visual inspection of the 5 baskets
DEFAULT_TIER_K: dict[int, int] = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
# Minimum physical max-dimension and min-dimension (mm) per tier to reject wire-basket grid slivers
MIN_MAX_DIM_MM: dict[int, float] = {1: 48.0, 2: 26.0, 3: 45.0, 4: 60.0, 5: 46.0}
MIN_SHORT_DIM_MM: dict[int, float] = {1: 24.0, 2: 14.0, 3: 20.0, 4: 24.0, 5: 22.0}


def assign_tier(z_mm: float) -> int:
    if z_mm >= TIER_Z_THRESH_MM[0]:
        return 1
    if z_mm >= TIER_Z_THRESH_MM[1]:
        return 2
    if z_mm >= TIER_Z_THRESH_MM[2]:
        return 3
    if z_mm >= TIER_Z_THRESH_MM[3]:
        return 4
    return 5


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def make_clean_rgba_cutout(
    rgb_undist: np.ndarray,
    mask_bool: np.ndarray,
    out_size: int = 512,
    fill_ratio: float = 0.80,
) -> np.ndarray:
    """Create a crisp single-component centered RGBA PNG cutout (uint8 HxWx4) suitable for Hunyuan3D-2.1."""
    m_u8 = mask_bool.astype(np.uint8)
    # Keep only the largest connected component so wire-bar stray fragments never confuse Hunyuan3D
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    if n_cc > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_cc = 1 + int(np.argmax(areas))
        m_u8 = (labels == best_cc).astype(np.uint8)
    # Gently close tiny 1-2px interior holes
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero(m_u8)
    if len(xs) < 20:
        return np.zeros((out_size, out_size, 4), dtype=np.uint8)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop_rgb = rgb_undist[y0:y1, x0:x1]
    crop_m = m_u8[y0:y1, x0:x1] * 255
    crop_a = cv2.GaussianBlur(crop_m, (3, 3), sigmaX=0.6)
    crop_a = np.where(crop_m > 0, np.maximum(crop_a, 200), 0).astype(np.uint8)

    ch, cw = crop_rgb.shape[:2]
    target = int(round(out_size * fill_ratio))
    scale = target / float(max(ch, cw))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    interp = cv2.INTER_LANCZOS4 if scale > 1.0 else cv2.INTER_AREA
    rsz_rgb = cv2.resize(crop_rgb, (nw, nh), interpolation=interp)
    rsz_a = cv2.resize(crop_a, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rsz_a = np.where(rsz_a >= 96, rsz_a, 0).astype(np.uint8)

    rgba = np.zeros((out_size, out_size, 4), dtype=np.uint8)
    ox = (out_size - nw) // 2
    oy = (out_size - nh) // 2
    rgba[oy : oy + nh, ox : ox + nw, :3] = rsz_rgb
    rgba[oy : oy + nh, ox : ox + nw, 3] = rsz_a
    return rgba


def _laplacian_sharpness(rgb: np.ndarray, mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(xs) < 25:
        return 0.0
    patch = rgb[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _describe_color_tag(rgb: np.ndarray) -> str:
    """Generate a clean human-readable dominant color descriptor from median RGB."""
    r, g, b = [int(v) for v in rgb]
    hsv = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if s < 35:
        return "White" if v > 175 else ("Dark" if v < 80 else "Beige-White")
    if h < 12 or h >= 165:
        return "Red-Pink" if s < 140 and v > 150 else "Red"
    if h < 24:
        return "Orange-Gold"
    if h < 36:
        return "Yellow-Gold"
    if h < 82:
        return "Green"
    if h < 125:
        return "Blue-Cyan"
    return "Purple-Pink"


def fit_upright_rack_frame(
    kf_poses: dict[int, np.ndarray],
    anchors_col: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit right-handed upright Rack coordinate frame `(R_rack_from_col, origin_col)`.

    +X_rack: left -> right along the wire baskets
    +Y_rack: front -> back INTO the rack (away from phone camera)
    +Z_rack: bottom -> top (vertical UP parallel to rack posts)
    """
    def pos_near(f: int) -> np.ndarray:
        return kf_poses[min(kf_poses.keys(), key=lambda k: abs(k - f))][:3, 3]

    # Left -> Right horizontal sweep segments across all 5 tiers
    x_sweeps = [
        pos_near(75) - pos_near(0),
        pos_near(126) - pos_near(210),
        pos_near(342) - pos_near(255),
        pos_near(384) - pos_near(465),
        pos_near(585) - pos_near(510),
    ]
    ex = np.mean([v / np.linalg.norm(v) for v in x_sweeps], axis=0)
    ex /= np.linalg.norm(ex)

    # Vertical tier-to-tier camera centers (Tier 1 top -> Tier 5 bottom)
    tier_ranges = [(0, 75), (126, 210), (255, 342), (384, 465), (510, 585)]
    tc = np.array(
        [np.mean([T[:3, 3] for fi, T in kf_poses.items() if a <= fi <= b], axis=0) for a, b in tier_ranges],
        dtype=np.float64,
    )
    z_vecs = []
    for i in range(5):
        for j in range(i + 1, 5):
            dv = tc[i] - tc[j]
            dv = dv - np.dot(dv, ex) * ex
            if np.linalg.norm(dv) > 1e-4:
                z_vecs.append(dv / np.linalg.norm(dv))
    ez = np.mean(z_vecs, axis=0)
    ez = ez - np.dot(ez, ex) * ex
    ez /= np.linalg.norm(ez)

    ey = np.cross(ez, ex)
    ey /= np.linalg.norm(ey)
    mean_fwd = np.mean([T[:3, 2] for T in kf_poses.values()], axis=0)
    if float(np.dot(ey, mean_fwd)) < 0.0:
        ey = -ey
        ex = -ex
    ez = np.cross(ex, ey)
    ez /= np.linalg.norm(ez)

    r_rack = np.stack([ex, ey, ez], axis=0)
    origin_col = np.median(anchors_col, axis=0)
    return r_rack, origin_col


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=Path("result/snack_video_20261228_155426"))
    parser.add_argument("--out-dir", type=Path, default=Path("result/shelf_6dof_20261228_155426"))
    parser.add_argument("--dinov3-weights", type=Path, default=Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m"))
    parser.add_argument("--mm-per-unit", type=float, default=125.0)
    parser.add_argument("--min-obs", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rgba_dir = args.out_dir / "hero_rgba"
    rgba_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load COLMAP reconstruction & interpolate smooth C2 SE(3) poses across all frames
    inst_data = json.loads((args.track_dir / "instances.json").read_text(encoding="utf-8"))
    video_path = str(Path(inst_data["video_path"]).resolve())
    n_frames = int(inst_data["num_frames"])
    fps = float(inst_data["fps"])

    recon = pycolmap.Reconstruction(str(args.track_dir / "colmap" / "sparse" / "0"))
    cam = next(iter(recon.cameras.values()))
    focal, cx, cy, k1 = [float(x) for x in cam.params[:4]]
    w_orig, h_orig = int(cam.width), int(cam.height)
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)
    reproj_err = float(recon.compute_mean_reprojection_error())

    kf_poses: dict[int, np.ndarray] = {}
    for img in recon.images.values():
        if not img.has_pose:
            continue
        fi = int(Path(img.name).stem.split("_")[-1])
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = img.cam_from_world().inverse().matrix()
        kf_poses[fi] = T

    reg_sorted = sorted(kf_poses.keys())
    rot_sp = RotationSpline(reg_sorted, Rotation.from_matrix([kf_poses[k][:3, :3] for k in reg_sorted]))
    tr_sp = CubicSpline(reg_sorted, np.array([kf_poses[k][:3, 3] for k in reg_sorted], dtype=np.float64), axis=0)

    poses_c2w_col = np.zeros((n_frames, 4, 4), dtype=np.float64)
    poses_w2c_col = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for fi in range(n_frames):
        if fi in kf_poses:
            poses_c2w_col[fi] = kf_poses[fi]
        else:
            c = float(np.clip(fi, reg_sorted[0], reg_sorted[-1]))
            p = np.eye(4, dtype=np.float64)
            p[:3, :3] = rot_sp([c]).as_matrix()[0]
            p[:3, 3] = np.asarray(tr_sp(c), dtype=np.float64)
            poses_c2w_col[fi] = p
        poses_w2c_col[fi] = np.linalg.inv(poses_c2w_col[fi])

    anchors_all_col = np.asarray(
        [it["anchor_3d"] for it in inst_data["instances"] if it.get("anchor_3d") is not None],
        dtype=np.float64,
    )
    r_rack_from_col, origin_col = fit_upright_rack_frame(kf_poses, anchors_all_col)
    mm_per_col = float(args.mm_per_unit)

    # Convert all camera poses to metric Rack World Frame (mm)
    T_rack_cam_mm = np.zeros((n_frames, 4, 4), dtype=np.float64)
    T_cam_rack_mm = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for fi in range(n_frames):
        p_col = poses_c2w_col[fi]
        p_sh = np.eye(4, dtype=np.float64)
        p_sh[:3, :3] = r_rack_from_col @ p_col[:3, :3]
        p_sh[:3, 3] = (r_rack_from_col @ (p_col[:3, 3] - origin_col)) * mm_per_col
        T_rack_cam_mm[fi] = p_sh
        T_cam_rack_mm[fi] = np.linalg.inv(p_sh)

    print(
        f"[RackExport] COLMAP {len(kf_poses)} KFs (reproj={reproj_err:.3f}px), "
        f"scale={mm_per_col:.1f} mm/unit, {n_frames} frames @ {fps:.1f} FPS"
    )

    # 2. Load SAM 3 detection cache & decode undistorted RGB video frames
    cache = np.load(args.track_dir / "sam3_dets_cache.npz", allow_pickle=False)
    mh, mw = int(cache["mask_hw"][0]), int(cache["mask_hw"][1])
    n_bits = mh * mw
    packed_masks_all = cache["packed_masks"]
    meta_rows = json.loads(str(cache["meta_json"]))
    sx_to_mask, sy_to_mask = mw / float(w_orig), mh / float(h_orig)
    sx_to_orig, sy_to_orig = w_orig / float(mw), h_orig / float(mh)

    dets_by_frame: dict[int, list[tuple[int, float, tuple[float, float, float, float]]]] = {}
    for row_idx, row in enumerate(meta_rows):
        dets_by_frame.setdefault(int(row[0]), []).append(
            (row_idx, float(row[2]), tuple(float(v) for v in row[3]))
        )

    print(f"[RackExport] Decoding & undistorting all {n_frames} frames...")
    cap = cv2.VideoCapture(video_path)
    frames_raw: list[np.ndarray] = []
    frames_undist: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames_raw.append(rgb)
        frames_undist.append(cv2.undistort(rgb, K, dist_coeffs, None, K))
    cap.release()
    assert len(frames_undist) == n_frames

    unpacked_cache: dict[int, np.ndarray] = {}

    def _get_mask_small(row_idx: int) -> np.ndarray:
        m = unpacked_cache.get(row_idx)
        if m is None:
            m = np.unpackbits(packed_masks_all[row_idx])[:n_bits].reshape(mh, mw)
            unpacked_cache[row_idx] = m
        return m

    def _mask_lab_rgb(fi: int, row_idx: int) -> tuple[np.ndarray, np.ndarray]:
        ms = _get_mask_small(row_idx)
        mf = cv2.resize(ms.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
        pix = frames_raw[fi][mf]
        if len(pix) < 10:
            return np.array([50.0, 128.0, 128.0], dtype=np.float32), np.array([128.0, 128.0, 128.0], dtype=np.float32)
        lab = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        return np.median(lab, axis=0), np.median(pix, axis=0).astype(np.float32)

    # 3. Match every tracked instance to its ground-truth `best_frame_idx` mask first!
    valid_items: list[dict[str, Any]] = []
    dropped_slivers = {t: 0 for t in range(1, 6)}
    for it in inst_data["instances"]:
        a = it.get("anchor_3d")
        if a is None:
            continue
        anchor_col = np.asarray(a, dtype=np.float64)
        p_rack_mm = (r_rack_from_col @ (anchor_col - origin_col)) * mm_per_col
        if not (-380.0 <= p_rack_mm[0] <= 380.0 and -240.0 <= p_rack_mm[1] <= 240.0 and -900.0 <= p_rack_mm[2] <= 700.0):
            continue
        tier = assign_tier(float(p_rack_mm[2]))
        bf = int(it["best_frame_idx"])
        bbox_gt = tuple(float(v) for v in it["best_bbox_xyxy"])
        cands = dets_by_frame.get(bf, [])
        if not cands:
            continue
        ref_row, ref_sc, ref_box = max(cands, key=lambda c: _box_iou(bbox_gt, c[2]))
        if _box_iou(bbox_gt, ref_box) < 0.50:
            continue

        ms = _get_mask_small(ref_row)
        ys, xs = np.nonzero(ms)
        if len(xs) < 15:
            continue
        pc = poses_w2c_col[bf][:3, :3] @ anchor_col + poses_w2c_col[bf][:3, 3]
        z_mm = float(pc[2]) * mm_per_col
        if z_mm < 100.0:
            continue

        x0_o, x1_o = float(xs.min()) * sx_to_orig, float(xs.max() + 1) * sx_to_orig
        y0_o, y1_o = float(ys.min()) * sy_to_orig, float(ys.max() + 1) * sy_to_orig
        ref_w_mm = (x1_o - x0_o) * z_mm / focal
        ref_h_mm = (y1_o - y0_o) * z_mm / focal
        if max(ref_w_mm, ref_h_mm) < MIN_MAX_DIM_MM[tier] or min(ref_w_mm, ref_h_mm) < MIN_SHORT_DIM_MM[tier]:
            dropped_slivers[tier] += 1
            continue

        ref_lab, ref_rgb = _mask_lab_rgb(bf, ref_row)
        ref_area_px = int(round(len(xs) * sx_to_orig * sy_to_orig))
        ref_clipped = (x0_o <= 5.0) or (x1_o >= w_orig - 6.0) or (y0_o <= 5.0) or (y1_o >= h_orig - 6.0)
        ref_solidity = float(ref_area_px) / max((x1_o - x0_o) * (y1_o - y0_o), 1.0)

        valid_items.append(
            {
                "raw": it,
                "nid": int(it["numeric_id"]),
                "tier": tier,
                "anchor_col": anchor_col,
                "p_rack_mm": p_rack_mm,
                "ref_fi": bf,
                "ref_row": ref_row,
                "ref_sc": ref_sc,
                "ref_box": (x0_o, y0_o, x1_o, y1_o),
                "ref_area_px": ref_area_px,
                "ref_clipped": ref_clipped,
                "ref_solidity": ref_solidity,
                "ref_z_mm": z_mm,
                "ref_w_mm": ref_w_mm,
                "ref_h_mm": ref_h_mm,
                "ref_lab": ref_lab,
                "ref_rgb": ref_rgb,
            }
        )

    print(f"[RackExport] Filtered wire-mesh slivers: {dropped_slivers}; kept {len(valid_items)} candidate instances")

    # 4. Occlusion-guarded multi-view SAM 3 observation collector!
    # Precompute for every frame which instances project into each SAM 3 mask and their camera depth z_mm.
    inst_frame_hits: dict[int, list[tuple[int, int, float, float, tuple[float, float, float, float], float]]] = {
        idx: [] for idx in range(len(valid_items))
    }
    mask_min_z_per_frame: dict[tuple[int, int], float] = {}  # (fi, row_idx) -> min z_mm of any instance hitting it

    for idx, item in enumerate(valid_items):
        anchor_col = item["anchor_col"]
        frame_set: set[int] = {item["ref_fi"]}
        for s, e in item["raw"]["frame_spans"]:
            for fi in range(max(0, s - 1), min(n_frames - 1, e + 1) + 1):
                frame_set.add(fi)

        for fi in sorted(frame_set):
            cands = dets_by_frame.get(fi, [])
            if not cands:
                continue
            u_p, v_p, z_p = _project_simple_radial(anchor_col[None, :], poses_w2c_col[fi], focal, cx, cy, k1)
            if z_p[0] <= 0.05:
                continue
            z_mm = float(z_p[0]) * mm_per_col
            u0, v0 = float(u_p[0]), float(v_p[0])
            if not (0 <= u0 < w_orig and 0 <= v0 < h_orig):
                continue
            mx = int(np.clip(round(u0 * sx_to_mask), 0, mw - 1))
            my = int(np.clip(round(v0 * sy_to_mask), 0, mh - 1))

            if fi == item["ref_fi"]:
                row_idx, sc, box = item["ref_row"], item["ref_sc"], item["ref_box"]
                inst_frame_hits[idx].append((fi, row_idx, sc, z_mm, box, 1.0))
                key = (fi, row_idx)
                mask_min_z_per_frame[key] = min(mask_min_z_per_frame.get(key, 1e9), z_mm)
                continue

            best_cand = None
            best_rank = -1.0
            for row_idx, sc, box in cands:
                bx0, by0, bx1, by1 = box
                if not (bx0 - 6 <= u0 <= bx1 + 6 and by0 - 6 <= v0 <= by1 + 6):
                    continue
                ms = _get_mask_small(row_idx)
                if not ms[max(0, my - 2) : min(mh, my + 3), max(0, mx - 2) : min(mw, mx + 3)].any():
                    continue
                area_b = max((bx1 - bx0) * (by1 - by0), 1.0)
                rk = sc / math.sqrt(area_b)
                if rk > best_rank:
                    best_rank = rk
                    best_cand = (row_idx, sc, box)
            if best_cand is None:
                continue
            row_idx, sc, box = best_cand
            inst_frame_hits[idx].append((fi, row_idx, sc, z_mm, box, best_rank))
            key = (fi, row_idx)
            mask_min_z_per_frame[key] = min(mask_min_z_per_frame.get(key, 1e9), z_mm)

    used_packed_masks: list[np.ndarray] = []
    mask_row_to_local: dict[int, int] = {}

    def _intern_mask(row_idx: int) -> int:
        if row_idx not in mask_row_to_local:
            mask_row_to_local[row_idx] = len(used_packed_masks)
            used_packed_masks.append(packed_masks_all[row_idx])
        return mask_row_to_local[row_idx]

    # Filter hits with front-most depth guard + Lab color & physical size consistency against ref mask
    kept_items: list[dict[str, Any]] = []
    occ_rejected = 0
    for idx, item in enumerate(valid_items):
        ref_dim = max(item["ref_w_mm"], item["ref_h_mm"])
        ref_lab = item["ref_lab"]
        obs_list: list[dict[str, Any]] = []
        est_w_list: list[float] = []
        est_h_list: list[float] = []

        for fi, row_idx, sc, z_mm, _, _ in inst_frame_hits[idx]:
            is_ref = (fi == item["ref_fi"] and row_idx == item["ref_row"])
            ms = _get_mask_small(row_idx)
            ys, xs = np.nonzero(ms)
            if len(xs) < 12:
                continue
            x0_o, x1_o = float(xs.min()) * sx_to_orig, float(xs.max() + 1) * sx_to_orig
            y0_o, y1_o = float(ys.min()) * sy_to_orig, float(ys.max() + 1) * sy_to_orig
            w_mm = (x1_o - x0_o) * z_mm / focal
            h_mm = (y1_o - y0_o) * z_mm / focal
            clipped = (x0_o <= 5.0) or (x1_o >= w_orig - 6.0) or (y0_o <= 5.0) or (y1_o >= h_orig - 6.0)

            if not is_ref:
                # 1. Front-most occlusion guard: reject if a much closer instance owns this exact mask!
                min_z = mask_min_z_per_frame.get((fi, row_idx), z_mm)
                if z_mm > min_z + 65.0:
                    occ_rejected += 1
                    continue
                # 2. Physical size consistency guard (prevents momentary merge or foreground theft)
                dim_ratio = max(w_mm, h_mm) / max(ref_dim, 1.0)
                if not (0.45 <= dim_ratio <= 2.10):
                    occ_rejected += 1
                    continue
                # 3. Color consistency guard (prevents cross-SKU occlusion bleed)
                cand_lab, _ = _mask_lab_rgb(fi, row_idx)
                lab_dist = float(np.linalg.norm((cand_lab - ref_lab) * np.array([0.6, 1.2, 1.2], dtype=np.float32)))
                if lab_dist > 45.0:
                    occ_rejected += 1
                    continue

            area_px = int(round(len(xs) * sx_to_orig * sy_to_orig))
            if not clipped and z_mm > 110.0:
                est_w_list.append(w_mm)
                est_h_list.append(h_mm)
            obs_list.append(
                {
                    "frame_idx": int(fi),
                    "mask_idx": _intern_mask(row_idx),
                    "score": round(float(sc), 4),
                    "xyxy": [round(x0_o, 1), round(y0_o, 1), round(x1_o, 1), round(y1_o, 1)],
                    "area_px": area_px,
                    "clipped": bool(clipped),
                    "depth_mm": round(z_mm, 1),
                }
            )

        if len(obs_list) < args.min_obs:
            continue

        item["obs"] = obs_list
        item["est_w_mm"] = float(np.median(est_w_list)) if est_w_list else item["ref_w_mm"]
        item["est_h_mm"] = float(np.median(est_h_list)) if est_h_list else item["ref_h_mm"]
        item["est_max_dim_mm"] = max(item["est_w_mm"], item["est_h_mm"])
        kept_items.append(item)

    print(
        f"[RackExport] Occlusion guard rejected {occ_rejected} occluded/mismatched obs; "
        f"kept {len(kept_items)} clean multi-view instances."
    )

    # 5. Extract DINOv3 + chroma-weighted Lab embeddings on each instance's ground-truth reference mask
    print(f"[RackExport] Extracting DINOv3 visual embeddings for {len(kept_items)} instances...")
    enc = DINOv3Encoder(args.dinov3_weights, device=args.device)
    by_f: dict[int, list[int]] = {}
    for idx, x in enumerate(kept_items):
        by_f.setdefault(x["ref_fi"], []).append(idx)

    feats_dino: np.ndarray | None = None
    feats_lab = np.zeros((len(kept_items), 6), dtype=np.float32)
    for fi, idxs in by_f.items():
        rgb = frames_raw[fi]
        dets = []
        for idx in idxs:
            x = kept_items[idx]
            ms = _get_mask_small(x["ref_row"]).astype(bool)
            dets.append(
                Detection2D(
                    frame_idx=fi,
                    frame_id=f"f{fi:06d}",
                    label="snack",
                    score=x["ref_sc"],
                    xyxy=x["ref_box"],
                    mask=ms,
                )
            )
            mf = cv2.resize(ms.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            pix = rgb[mf]
            if len(pix) >= 10:
                lab = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
                # Strong chroma (a*, b*) weighting keeps Green/Orange/Purple/Pink/Yellow SKUs 100% pure!
                feats_lab[idx, :3] = np.median(lab, axis=0) / np.array([130.0, 22.0, 22.0], dtype=np.float32)
                feats_lab[idx, 3:] = np.percentile(lab, 85, axis=0) / np.array([130.0, 22.0, 22.0], dtype=np.float32)
        embs = enc.encode_detections(rgb, dets)
        if feats_dino is None:
            feats_dino = np.zeros((len(kept_items), embs.shape[-1]), dtype=np.float32)
        for idx, emb in zip(idxs, embs):
            feats_dino[idx] = emb / max(float(np.linalg.norm(emb)), 1e-6)
    assert feats_dino is not None

    # 6. Hierarchical Ward clustering per tier -> clean SKU bins (`T1_C1`, `T1_C2`, ..., `T5_C6`)
    bin_instances_raw: dict[str, list[dict[str, Any]]] = {}
    for tier in range(1, 6):
        t_idxs = [i for i, x in enumerate(kept_items) if x["tier"] == tier]
        k_t = min(DEFAULT_TIER_K[tier], max(1, len(t_idxs)))
        F_d = feats_dino[t_idxs]
        F_c = feats_lab[t_idxs] * 0.72
        F_sz = np.array(
            [[math.log(max(kept_items[i]["est_w_mm"], 20.0)), math.log(max(kept_items[i]["est_h_mm"], 20.0))] for i in t_idxs],
            dtype=np.float32,
        ) * 0.55
        F = np.hstack([F_d, F_c, F_sz])
        if k_t == 1:
            labels = np.ones(len(t_idxs), dtype=int)
        else:
            Z = linkage(F, method="ward")
            labels = fcluster(Z, t=k_t, criterion="maxclust")

        # Sort cluster IDs left->right by median X for intuitive naming (T4_C1 left ... T4_C5 right)
        cid_order = sorted(
            range(1, k_t + 1),
            key=lambda c: float(np.median([kept_items[t_idxs[k]]["p_rack_mm"][0] for k in range(len(t_idxs)) if labels[k] == c])),
        )
        for new_idx, old_cid in enumerate(cid_order, start=1):
            bname = f"T{tier}_C{new_idx}"
            members = [kept_items[t_idxs[k]] for k in range(len(t_idxs)) if labels[k] == old_cid]
            bin_instances_raw[bname] = members

    # 7. Select cleanest, sharpest, high-solidity hero RGBA cutout per SKU cluster & export bundle
    bins_meta: dict[str, Any] = {}
    all_kept_instances: list[dict[str, Any]] = []
    hero_grid_cards: list[tuple[str, np.ndarray]] = []
    cluster_rows_img: list[np.ndarray] = []

    for bname in sorted(bin_instances_raw.keys()):
        items = bin_instances_raw[bname]
        if not items:
            continue
        tier_num = int(bname[1])
        dims_arr = np.array([x["est_max_dim_mm"] for x in items], dtype=np.float64)
        med_dim = float(np.median(dims_arr))
        w_med = float(np.median([x["est_w_mm"] for x in items]))
        h_med = float(np.median([x["est_h_mm"] for x in items]))
        bin_med_rgb = np.median(np.stack([x["ref_rgb"] for x in items], axis=0), axis=0)
        color_tag = _describe_color_tag(bin_med_rgb)
        desc = f"Tier {tier_num} {color_tag} snack ({w_med:.0f}x{h_med:.0f}mm)"

        # Rank hero (instance, observation) pairs: strong preference for unclipped, solid, non-sliver, sharp views
        best_hero = None
        best_hero_val = -1.0
        for x in items:
            # Reject extreme thin-sliver aspect ratios (>3.2:1) when selecting the canonical 3D mesh hero
            aspect = max(x["est_w_mm"], x["est_h_mm"]) / max(min(x["est_w_mm"], x["est_h_mm"]), 1.0)
            if aspect > 3.2 and len(items) >= 3:
                continue
            size_ratio = x["est_max_dim_mm"] / max(med_dim, 1.0)
            if not (0.58 <= size_ratio <= 1.85) and len(items) >= 4:
                continue
            col_dist = float(np.linalg.norm(x["ref_rgb"] - bin_med_rgb))
            col_bonus = math.exp(-col_dist / 75.0)
            unclipped = [o for o in x["obs"] if not o["clipped"]]
            cand_obs = unclipped if unclipped else x["obs"]
            cand_obs = sorted(cand_obs, key=lambda o: o["score"] * math.sqrt(o["area_px"]), reverse=True)[:3]
            for o in cand_obs:
                if o["area_px"] < 250:
                    continue
                bx0, by0, bx1, by1 = o["xyxy"]
                solidity = float(o["area_px"]) / max((bx1 - bx0) * (by1 - by0), 1.0)
                if solidity < 0.45 and len(items) >= 3:
                    continue
                m_s = np.unpackbits(used_packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
                m_f = cv2.resize(m_s, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
                # Wire-bar slit detector: penalize masks split into >=2 substantial components or notched
                n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(m_f.astype(np.uint8), connectivity=8)
                big_ccs = int(np.sum(cc_stats[1:, cv2.CC_STAT_AREA] >= max(80, int(0.05 * o["area_px"])))) if n_cc > 1 else 0
                cc_pen = 1.0 if big_ccs <= 1 else 0.12
                cnts, _ = cv2.findContours(m_f.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    all_pts = np.vstack(cnts)
                    hull_area = float(cv2.contourArea(cv2.convexHull(all_pts)))
                    hull_sol = float(np.clip(m_f.sum() / max(hull_area, 1.0), 0.1, 1.0))
                else:
                    hull_sol = solidity
                sharp = _laplacian_sharpness(frames_undist[o["frame_idx"]], m_f)
                clip_pen = 1.0 if not o["clipped"] else 0.25
                val = (
                    clip_pen
                    * cc_pen
                    * (hull_sol ** 3.0)
                    * (o["score"] ** 2)
                    * (solidity ** 1.0)
                    * math.sqrt(min(o["area_px"], 16000))
                    * math.sqrt(min(sharp + 10.0, 1200.0))
                    * (0.50 + 0.50 * col_bonus)
                )
                if val > best_hero_val:
                    best_hero_val = val
                    best_hero = (x, o, m_f)

        if best_hero is None:
            x0 = max(items, key=lambda x: x["ref_sc"] * math.sqrt(x["ref_area_px"]))
            o0 = max(x0["obs"], key=lambda o: (not o["clipped"], o["score"] * math.sqrt(o["area_px"])))
            m_s = np.unpackbits(used_packed_masks[o0["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_f = cv2.resize(m_s, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            best_hero = (x0, o0, m_f)

        hx, ho, hm_full = best_hero
        rgba = make_clean_rgba_cutout(frames_undist[ho["frame_idx"]], hm_full, out_size=512, fill_ratio=0.80)
        rgba_path = rgba_dir / f"{bname}.png"
        Image.fromarray(rgba, mode="RGBA").save(str(rgba_path))

        for x in items:
            all_kept_instances.append(
                {
                    "instance_id": x["nid"],
                    "bin_id": bname,
                    "tier": x["tier"],
                    "score_max": round(float(x["raw"]["score_max"]), 4),
                    "init_center_shelf_mm": [round(float(v), 2) for v in x["p_rack_mm"].tolist()],
                    "est_w_mm": round(float(x["est_w_mm"]), 1),
                    "est_h_mm": round(float(x["est_h_mm"]), 1),
                    "est_max_dim_mm": round(float(x["est_max_dim_mm"]), 1),
                    "obs": x["obs"],
                }
            )

        bins_meta[bname] = {
            "bin_id": bname,
            "tier": tier_num,
            "description": desc,
            "num_instances": len(items),
            "hero_instance_id": int(hx["nid"]),
            "hero_frame_idx": int(ho["frame_idx"]),
            "hero_mask_idx": int(ho["mask_idx"]),
            "hero_area_px": int(ho["area_px"]),
            "hero_rgba_path": str(rgba_path),
            "median_w_mm": round(w_med, 1),
            "median_h_mm": round(h_med, 1),
            "median_max_dim_mm": round(med_dim, 1),
            "dominant_rgb": [int(round(v)) for v in bin_med_rgb.tolist()],
        }

        # Hero RGBA card
        tile = np.full((170, 170, 3), (30, 36, 48), dtype=np.uint8)
        rsz = cv2.resize(rgba, (132, 132), interpolation=cv2.INTER_AREA)
        a_f = rsz[..., 3:4].astype(np.float32) / 255.0
        tile[22:154, 19:151] = np.clip(
            rsz[..., :3].astype(np.float32) * a_f + tile[22:154, 19:151].astype(np.float32) * (1.0 - a_f),
            0, 255,
        ).astype(np.uint8)
        cv2.rectangle(tile, (0, 0), (169, 169), (75, 86, 108), 1)
        cv2.putText(tile, f"{bname} (n={len(items)})", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (115, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, f"#{hx['nid']} {color_tag[:10]} ~{med_dim:.0f}mm", (6, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (235, 245, 255), 1, cv2.LINE_AA)
        hero_grid_cards.append((bname, tile))

        # Cluster purity strip (Hero + top 5 members)
        strip = [cv2.resize(tile, (110, 110), interpolation=cv2.INTER_AREA)]
        top_m = sorted(items, key=lambda x: (not x["ref_clipped"], x["ref_sc"] * math.sqrt(x["ref_area_px"])), reverse=True)[:5]
        for mx_it in top_m:
            bx0, by0, bx1, by1 = [int(round(v)) for v in mx_it["ref_box"]]
            crop = frames_raw[mx_it["ref_fi"]][max(0, by0) : min(h_orig, by1), max(0, bx0) : min(w_orig, bx1)]
            ct = np.full((110, 110, 3), (26, 30, 40), dtype=np.uint8)
            if crop.size > 0:
                ch, cw = crop.shape[:2]
                sc_r = 94.0 / max(ch, cw, 1)
                nw, nh = max(1, int(round(cw * sc_r))), max(1, int(round(ch * sc_r)))
                ox, oy = (110 - nw) // 2, (110 - nh) // 2
                ct[oy : oy + nh, ox : ox + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            cv2.putText(ct, f"#{mx_it['nid']} {mx_it['est_w_mm']:.0f}x{mx_it['est_h_mm']:.0f}", (3, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (240, 245, 255), 1, cv2.LINE_AA)
            strip.append(ct)
        while len(strip) < 6:
            strip.append(np.full((110, 110, 3), (18, 22, 30), dtype=np.uint8))
        cluster_rows_img.append(np.hstack(strip))

    # Save hero RGBA grid (4x5 for 20 clusters)
    cols_g = 5
    blank_h = np.full((170, 170, 3), (18, 22, 30), dtype=np.uint8)
    cards = [c for _, c in hero_grid_cards]
    while len(cards) % cols_g != 0:
        cards.append(blank_h)
    hero_grid = np.vstack([np.hstack(cards[i : i + cols_g]) for i in range(0, len(cards), cols_g)])
    cv2.imwrite(str(args.out_dir / "hero_rgba_grid.jpg"), cv2.cvtColor(hero_grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    # Save cluster purity verification grid (2 columns of 10 rows)
    half = (len(cluster_rows_img) + 1) // 2
    left_c = np.vstack(cluster_rows_img[:half])
    right_l = cluster_rows_img[half:]
    while len(right_l) < half:
        right_l.append(np.full_like(cluster_rows_img[0], (14, 18, 26)))
    right_c = np.vstack(right_l)
    cl_grid = np.hstack([left_c, np.full((left_c.shape[0], 6, 3), (75, 95, 125), dtype=np.uint8), right_c])
    cv2.imwrite(str(args.out_dir / "sku_clusters_grid.jpg"), cv2.cvtColor(cl_grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Save standard shelf_bundle.json & shelf_bundle_arrays.npz (100% compatible with Hunyuan3D & Metric6D scripts!)
    bundle = {
        "video_path": video_path,
        "width": w_orig,
        "height": h_orig,
        "mask_hw": [mh, mw],
        "n_frames": n_frames,
        "fps": fps,
        "focal": focal,
        "cx": cx,
        "cy": cy,
        "k1": k1,
        "reproj_err_px": round(reproj_err, 4),
        "mm_per_colmap_unit": mm_per_col,
        "r_shelf_from_col": r_rack_from_col.tolist(),
        "origin_col": origin_col.tolist(),
        "num_bins": len(bins_meta),
        "num_instances": len(all_kept_instances),
        "bins": bins_meta,
        "instances": all_kept_instances,
    }
    (args.out_dir / "shelf_bundle.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "shelf_bundle_arrays.npz",
        T_cam_shelf_mm=T_cam_rack_mm,
        T_shelf_cam_mm=T_rack_cam_mm,
        packed_masks=np.stack(used_packed_masks, axis=0) if used_packed_masks else np.zeros((0, 0), dtype=np.uint8),
    )

    small_n = sum(1 for x in all_kept_instances if bins_meta[x["bin_id"]]["median_max_dim_mm"] < 85.0)
    med_n = sum(1 for x in all_kept_instances if 85.0 <= bins_meta[x["bin_id"]]["median_max_dim_mm"] < 130.0)
    large_n = sum(1 for x in all_kept_instances if bins_meta[x["bin_id"]]["median_max_dim_mm"] >= 130.0)
    print(
        f"[RackExport] DONE: {len(bins_meta)} visual SKU clusters, {len(all_kept_instances)} tracked snack instances "
        f"(Small <85mm: {small_n}, Medium 85-130mm: {med_n}, Large >=130mm: {large_n}), "
        f"{len(used_packed_masks)} unique SAM 3 masks -> {args.out_dir}"
    )
    for bname, bm in bins_meta.items():
        print(
            f"  {bname:6s}: n={bm['num_instances']:3d} | hero=#{bm['hero_instance_id']:3d} (f{bm['hero_frame_idx']:03d}) | "
            f"{bm['description']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
