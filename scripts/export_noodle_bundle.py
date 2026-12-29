#!/usr/bin/env python3
"""Export calibrated C2 camera poses, shelf coordinate frame, and cup-noodle masks/3D points for Metric6D 6DoF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pycolmap
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from scenedex.pipeline.video_instance_tracker import _project_simple_radial

# The 20 distinct front-row cup-noodle instances verified visually on 20261228-155447.mp4
# Grouped by shelf row & SKU (note: #478 and #601 are the same leftmost pink cup on Row 4).
DEFAULT_CUP_NOODLE_SPECS: list[dict[str, Any]] = [
    # Row 1: 1倍半 大面块 香辣牛肉面 (Orange bucket, ~142mm top Ø, ~108mm bot Ø, ~112mm H)
    {"id": 483, "sku": "1beiban", "row": 1, "col": 1, "merge_ids": [483]},
    {"id": 547, "sku": "1beiban", "row": 1, "col": 2, "merge_ids": [547]},
    {"id": 581, "sku": "1beiban", "row": 1, "col": 3, "merge_ids": [581]},
    {"id": 619, "sku": "1beiban", "row": 1, "col": 4, "merge_ids": [619]},
    {"id": 629, "sku": "1beiban", "row": 1, "col": 5, "merge_ids": [629]},
    # Row 2: 嗨吃家 酸辣粉 (Kraft tall cup, ~112mm top Ø, ~84mm bot Ø, ~125mm H)
    {"id": 482, "sku": "haichijia", "row": 2, "col": 1, "merge_ids": [482]},
    {"id": 521, "sku": "haichijia", "row": 2, "col": 2, "merge_ids": [521]},
    {"id": 582, "sku": "haichijia", "row": 2, "col": 3, "merge_ids": [582]},
    {"id": 604, "sku": "haichijia", "row": 2, "col": 4, "merge_ids": [604]},
    {"id": 620, "sku": "haichijia", "row": 2, "col": 5, "merge_ids": [620]},
    {"id": 630, "sku": "haichijia", "row": 2, "col": 6, "merge_ids": [630]},
    # Row 3: 酸汤面叶 (Yellow wide bowl/bucket, ~140mm top Ø, ~105mm bot Ø, ~105mm H)
    {"id": 480, "sku": "suantang", "row": 3, "col": 1, "merge_ids": [480]},
    {"id": 508, "sku": "suantang", "row": 3, "col": 2, "merge_ids": [508]},
    {"id": 568, "sku": "suantang", "row": 3, "col": 3, "merge_ids": [568]},
    {"id": 597, "sku": "suantang", "row": 3, "col": 4, "merge_ids": [597]},
    {"id": 614, "sku": "suantang", "row": 3, "col": 5, "merge_ids": [614]},
    {"id": 622, "sku": "suantang", "row": 3, "col": 6, "merge_ids": [622]},
    # Row 4: 热辣面皮 / 热汤宽面皮 (Pink cup, ~116mm top Ø, ~86mm bot Ø, ~112mm H)
    {"id": 601, "sku": "relamianpi", "row": 4, "col": 1, "merge_ids": [601, 478]},
    {"id": 602, "sku": "relamianpi", "row": 4, "col": 2, "merge_ids": [602]},
    {"id": 621, "sku": "relamianpi", "row": 4, "col": 5, "merge_ids": [621]},
]

# Nominal real-world physical dimensions (mm) for cross-SKU metric scale calibration
NOMINAL_SKU_DIAMS_MM: dict[str, tuple[float, float]] = {
    "1beiban": (138.0, 106.0),     # 1倍半 大面块桶面
    "haichijia": (114.0, 86.0),    # 嗨吃家 酸辣粉高杯
    "suantang": (140.0, 96.0),     # 酸汤面叶宽桶
    "relamianpi": (134.0, 92.0),   # 热汤面皮儿宽杯
}


def load_smooth_colmap_poses(colmap_sparse_dir: Path, n_frames: int) -> dict[str, Any]:
    recon = pycolmap.Reconstruction(str(colmap_sparse_dir))
    cam = next(iter(recon.cameras.values()))
    focal, cx, cy, k1 = [float(x) for x in cam.params[:4]]
    width, height = int(cam.width), int(cam.height)

    kf_poses: dict[int, np.ndarray] = {}
    kf_obs: dict[int, list[tuple[float, float, int]]] = {}
    for img in recon.images.values():
        if not img.has_pose:
            continue
        fi = int(Path(img.name).stem.split("_")[-1])
        t_c2w = np.eye(4, dtype=np.float64)
        t_c2w[:3, :4] = img.cam_from_world().inverse().matrix()
        kf_poses[fi] = t_c2w
        kf_obs[fi] = [
            (float(p.xy[0]), float(p.xy[1]), int(p.point3D_id))
            for p in img.points2D
            if p.has_point3D() and p.point3D_id in recon.points3D
        ]

    pts3d_xyz = {int(pid): np.asarray(pt.xyz, dtype=np.float64) for pid, pt in recon.points3D.items() if pt.error <= 2.5}
    pts3d_rgb = {int(pid): np.asarray(pt.color, dtype=np.uint8) for pid, pt in recon.points3D.items() if pt.error <= 2.5}

    reg_sorted = sorted(kf_poses.keys())
    rots = Rotation.from_matrix([kf_poses[k][:3, :3] for k in reg_sorted])
    trans = np.asarray([kf_poses[k][:3, 3] for k in reg_sorted], dtype=np.float64)
    rot_spline = RotationSpline(reg_sorted, rots)
    trans_spline = CubicSpline(reg_sorted, trans, axis=0)

    poses_c2w = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for fi in range(n_frames):
        if fi in kf_poses:
            poses_c2w[fi] = kf_poses[fi]
        else:
            clamped = float(np.clip(fi, reg_sorted[0], reg_sorted[-1]))
            p = np.eye(4, dtype=np.float64)
            p[:3, :3] = rot_spline([clamped]).as_matrix()[0]
            p[:3, 3] = np.asarray(trans_spline(clamped), dtype=np.float64)
            poses_c2w[fi] = p

    return {
        "focal": focal,
        "cx": cx,
        "cy": cy,
        "k1": k1,
        "width": width,
        "height": height,
        "poses_c2w": poses_c2w,
        "kf_obs": kf_obs,
        "pts3d_xyz": pts3d_xyz,
        "pts3d_rgb": pts3d_rgb,
        "reproj_err_px": float(recon.compute_mean_reprojection_error()),
    }


def fit_shelf_frame(cup_centroids_col: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Fit right-handed Shelf coordinate frame `(R_shelf_from_col, origin_col)`.

    +X_shelf: left -> right along the shelf
    +Y_shelf: front -> back INTO the shelf (so viewer looks along +Y_shelf, cups face -Y_shelf)
    +Z_shelf: bottom -> top (UP, anti-gravity)
    """
    by_row: dict[int, list[np.ndarray]] = {}
    for row, pt in cup_centroids_col:
        by_row.setdefault(row, []).append(pt)

    # +X_shelf: average normalized left->right vector across rows
    x_vecs = []
    for row, pts in by_row.items():
        if len(pts) >= 2:
            # Sort by first coordinate (COLMAP X increases left->right)
            pts_s = sorted(pts, key=lambda p: p[0])
            dv = pts_s[-1] - pts_s[0]
            if np.linalg.norm(dv) > 1e-4:
                x_vecs.append(dv / np.linalg.norm(dv))
    ex = np.mean(x_vecs, axis=0)
    ex /= np.linalg.norm(ex)

    # +Z_shelf (UP): vector from lower rows (row 4,3) -> upper rows (row 1,2), orthogonalized to ex
    row_means = {r: np.mean(pts, axis=0) for r, pts in by_row.items()}
    z_vecs = []
    for r_hi, r_lo in ((1, 4), (1, 3), (2, 4), (1, 2), (2, 3), (3, 4)):
        if r_hi in row_means and r_lo in row_means:
            dv = row_means[r_hi] - row_means[r_lo]
            dv = dv - np.dot(dv, ex) * ex
            if np.linalg.norm(dv) > 1e-4:
                z_vecs.append(dv / np.linalg.norm(dv))
    ez = np.mean(z_vecs, axis=0)
    ez = ez - np.dot(ez, ex) * ex
    ez /= np.linalg.norm(ez)

    # Right-handed +Y_shelf = ez x ex (points INTO the shelf, away from camera)
    ey = np.cross(ez, ex)
    ey /= np.linalg.norm(ey)
    # Re-orthogonalize ez
    ez = np.cross(ex, ey)
    ez /= np.linalg.norm(ez)

    # Sanity check: camera sits in front of shelf (so camera center should have negative Y_shelf)
    r_shelf_from_col = np.stack([ex, ey, ez], axis=0)  # rows are basis vectors
    origin_col = np.mean([p for _, p in cup_centroids_col], axis=0)
    return r_shelf_from_col, origin_col


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--track-dir",
        type=Path,
        default=Path("result/snack_video_20261228_155447"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("result/noodle_6dof_20261228_155447"),
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inst_data = json.loads((args.track_dir / "instances.json").read_text(encoding="utf-8"))
    n_frames = int(inst_data["num_frames"])
    by_id = {int(r["numeric_id"]): r for r in inst_data["instances"]}

    print("[Export] Loading COLMAP reconstruction and building C2 spline camera poses...")
    sfm = load_smooth_colmap_poses(args.track_dir / "colmap" / "sparse" / "0", n_frames)
    focal, cx, cy, k1 = sfm["focal"], sfm["cx"], sfm["cy"], sfm["k1"]
    w_orig, h_orig = sfm["width"], sfm["height"]

    # Load cached SAM 3 detections (4.4 MB)
    cache = np.load(args.track_dir / "sam3_dets_cache.npz", allow_pickle=False)
    mh, mw = int(cache["mask_hw"][0]), int(cache["mask_hw"][1])
    packed_masks = cache["packed_masks"]
    meta_rows = json.loads(str(cache["meta_json"]))
    sx_to_mask, sy_to_mask = mw / float(w_orig), mh / float(h_orig)
    sx_to_orig, sy_to_orig = w_orig / float(mw), h_orig / float(mh)

    # Index cached detections by frame
    dets_by_frame: dict[int, list[tuple[int, float, tuple[float, float, float, float]]]] = {}
    for row_idx, row in enumerate(meta_rows):
        fi = int(row[0])
        if 95 <= fi <= 355:
            dets_by_frame.setdefault(fi, []).append(
                (row_idx, float(row[2]), tuple(float(v) for v in row[3]))
            )

    # Gather initial COLMAP anchors for all 20 cups and fit the shelf coordinate frame
    cup_anchors_col: list[tuple[int, np.ndarray]] = []
    for spec in DEFAULT_CUP_NOODLE_SPECS:
        pts = [np.asarray(by_id[mid]["anchor_3d"], dtype=np.float64) for mid in spec["merge_ids"] if mid in by_id]
        anchor_col = np.mean(pts, axis=0)
        spec["anchor_col"] = anchor_col
        cup_anchors_col.append((spec["row"], anchor_col))

    r_shelf_from_col, origin_col = fit_shelf_frame(cup_anchors_col)

    # Verify camera at f247 has negative Y_shelf (in front of shelf looking toward +Y_shelf)
    cam247_shelf = r_shelf_from_col @ (sfm["poses_c2w"][247][:3, 3] - origin_col)
    if cam247_shelf[1] > 0:
        # Flip ey and ex to keep ez (+UP) while ensuring camera is at -Y_shelf
        r_shelf_from_col[0] *= -1.0
        r_shelf_from_col[1] *= -1.0
        cam247_shelf = r_shelf_from_col @ (sfm["poses_c2w"][247][:3, 3] - origin_col)
    print(f"[Export] Shelf frame fitted. Cam@f247 in shelf units: {cam247_shelf.round(3)}")

    # Match each cup to its exact per-frame SAM 3 mask and collect its COLMAP 3D surface points
    n_bits = mh * mw
    cup_records: list[dict[str, Any]] = []
    packed_cup_masks: list[np.ndarray] = []
    sku_h_cols: dict[str, list[float]] = {}
    sku_dtop_cols: dict[str, list[float]] = {}
    sku_dbot_cols: dict[str, list[float]] = {}

    for cup_idx, spec in enumerate(DEFAULT_CUP_NOODLE_SPECS):
        anchor_col = spec["anchor_col"]
        frame_set: set[int] = set()
        for mid in spec["merge_ids"]:
            if mid not in by_id:
                continue
            for s, e in by_id[mid]["frame_spans"]:
                for fi in range(max(95, s - 3), min(355, e + 4)):
                    frame_set.add(fi)

        obs_list: list[dict[str, Any]] = []
        colmap_pids: set[int] = set()

        for fi in sorted(frame_set):
            cands = dets_by_frame.get(fi, [])
            if not cands:
                continue
            w2c = np.linalg.inv(sfm["poses_c2w"][fi])
            u_p, v_p, z_p = _project_simple_radial(anchor_col[None, :], w2c, focal, cx, cy, k1)
            if z_p[0] <= 0.05:
                continue
            u0, v0 = float(u_p[0]), float(v_p[0])
            if not (0 <= u0 < w_orig and 0 <= v0 < h_orig):
                continue
            mx, my = int(round(u0 * sx_to_mask)), int(round(v0 * sy_to_mask))
            mx = int(np.clip(mx, 0, mw - 1))
            my = int(np.clip(my, 0, mh - 1))

            # Pick the SAM 3 mask in this frame containing (mx, my)
            best_row = None
            best_sc = -1.0
            best_mask = None
            best_xyxy = None
            for row_idx, sc, xyxy in cands:
                if not (xyxy[0] - 8 <= u0 <= xyxy[2] + 8 and xyxy[1] - 8 <= v0 <= xyxy[3] + 8):
                    continue
                m = np.unpackbits(packed_masks[row_idx])[:n_bits].reshape(mh, mw).astype(bool)
                # Check direct hit or 3x3 neighborhood
                y_lo, y_hi = max(0, my - 2), min(mh, my + 3)
                x_lo, x_hi = max(0, mx - 2), min(mw, mx + 3)
                if m[y_lo:y_hi, x_lo:x_hi].any() and sc > best_sc:
                    best_sc = sc
                    best_row = row_idx
                    best_mask = m
                    best_xyxy = xyxy
            if best_row is None or best_mask is None or best_xyxy is None:
                continue

            area_px = int(best_mask.sum())
            x1, y1, x2, y2 = best_xyxy
            clipped = x1 <= 4.0 or y1 <= 4.0 or x2 >= w_orig - 5.0 or y2 >= h_orig - 5.0
            mask_idx = len(packed_cup_masks)
            packed_cup_masks.append(packed_masks[best_row].copy())
            obs_list.append(
                {
                    "frame_idx": fi,
                    "score": round(best_sc, 4),
                    "xyxy": [round(v, 1) for v in best_xyxy],
                    "area_px": area_px,
                    "clipped": clipped,
                    "depth_col": round(float(z_p[0]), 4),
                    "mask_idx": mask_idx,
                }
            )

            # Collect COLMAP 3D surface points on keyframes
            if fi in sfm["kf_obs"]:
                eroded = cv2.erode(best_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
                use_m = eroded if int(eroded.sum()) >= 40 else best_mask
                for ou, ov, pid in sfm["kf_obs"][fi]:
                    if pid not in sfm["pts3d_xyz"]:
                        continue
                    omx, omy = int(round(ou * sx_to_mask)), int(round(ov * sy_to_mask))
                    if 0 <= omx < mw and 0 <= omy < mh and use_m[omy, omx]:
                        colmap_pids.add(pid)

        # Convert collected COLMAP 3D points to Shelf Frame and filter outliers
        pts_shelf = np.zeros((0, 3), dtype=np.float64)
        if colmap_pids:
            raw_col = np.asarray([sfm["pts3d_xyz"][p] for p in colmap_pids], dtype=np.float64)
            raw_sh = (raw_col - origin_col[None, :]) @ r_shelf_from_col.T
            if len(raw_sh) >= 8:
                med = np.median(raw_sh, axis=0)
                dists = np.linalg.norm(raw_sh - med[None, :], axis=1)
                keep = dists <= max(float(np.percentile(dists, 85)) * 1.15, 0.25)
                raw_sh = raw_sh[keep]
            pts_shelf = raw_sh

        # Measure frustum geometry in COLMAP shelf units from unclipped 2D masks + 3D surface depth
        unclipped_obs = [o for o in obs_list if not o["clipped"]]
        h_est_list, dtop_est_list, dbot_est_list = [], [], []
        for o in unclipped_obs:
            m = np.unpackbits(packed_cup_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(bool)
            ys, xs = np.nonzero(m)
            if len(ys) < 100:
                continue
            y_top, y_bot = int(ys.min()), int(ys.max())
            h_px = (y_bot - y_top) * sy_to_orig
            # Estimate top width (near 18% down from top to skip lid ellipse lip) and bottom width (near 88% down)
            y_t1 = y_top + int(0.18 * (y_bot - y_top))
            y_t2 = y_top + int(0.28 * (y_bot - y_top))
            y_b1 = y_top + int(0.82 * (y_bot - y_top))
            y_b2 = y_top + int(0.92 * (y_bot - y_top))
            top_xs = xs[(ys >= y_t1) & (ys <= y_t2)]
            bot_xs = xs[(ys >= y_b1) & (ys <= y_b2)]
            if len(top_xs) < 10 or len(bot_xs) < 10:
                continue
            w_top_px = (int(top_xs.max()) - int(top_xs.min())) * sx_to_orig
            w_bot_px = (int(bot_xs.max()) - int(bot_xs.min())) * sx_to_orig

            # Account for camera pitch relative to shelf vertical (+Z_shelf):
            # Projected vertical extent of an upright frustum viewed at downward pitch theta is:
            #   h_app = H * cos(theta) + 0.5 * (D_top + D_bot) * sin(theta)
            # Notice each half-ellipse adds r_top*sin(theta) at the top + r_bot*sin(theta) at the bottom.
            pose_sh = np.eye(4, dtype=np.float64)
            pose_sh[:3, :3] = r_shelf_from_col @ sfm["poses_c2w"][o["frame_idx"]][:3, :3]
            cam_z_axis_sh = pose_sh[:3, 2]
            sin_pitch = float(np.clip(abs(cam_z_axis_sh[2]), 0.0, 0.7))
            cos_pitch = float(np.sqrt(max(1.0 - sin_pitch * sin_pitch, 0.5)))

            z_d = o["depth_col"]
            d_top_c = w_top_px * z_d / focal
            d_bot_c = w_bot_px * z_d / focal
            h_app_c = h_px * z_d / focal
            h_true_c = max(0.18, (h_app_c - 0.50 * (d_top_c + d_bot_c) * sin_pitch) / cos_pitch)
            # Cross-check with actual 3D COLMAP wall point Z-span if available (lower bound on H)
            if len(pts_shelf) >= 30:
                h_pts = float(np.percentile(pts_shelf[:, 2], 98) - np.percentile(pts_shelf[:, 2], 2))
                h_true_c = max(h_true_c, h_pts * 1.04)
            h_est_list.append(h_true_c)
            dtop_est_list.append(d_top_c)
            dbot_est_list.append(d_bot_c)

        if h_est_list:
            sku_h_cols.setdefault(spec["sku"], []).append(float(np.median(h_est_list)))
            sku_dtop_cols.setdefault(spec["sku"], []).append(float(np.median(dtop_est_list)))
            sku_dbot_cols.setdefault(spec["sku"], []).append(float(np.median(dbot_est_list)))

        anchor_shelf = r_shelf_from_col @ (anchor_col - origin_col)
        cup_records.append(
            {
                "cup_idx": cup_idx,
                "instance_id": spec["id"],
                "sku": spec["sku"],
                "row": spec["row"],
                "col": spec["col"],
                "anchor_shelf_col": anchor_shelf.tolist(),
                "pts_shelf_col": pts_shelf,
                "obs": obs_list,
                "h_col_med": float(np.median(h_est_list)) if h_est_list else None,
                "dtop_col_med": float(np.median(dtop_est_list)) if dtop_est_list else None,
                "dbot_col_med": float(np.median(dbot_est_list)) if dbot_est_list else None,
            }
        )

    # Calibrate single consistent global metric scale (mm per COLMAP unit) from unforeshortened D_top
    scale_estimates = []
    print("\n[Export] Cross-SKU COLMAP Geometry & Metric Scale Verification:")
    for sku in ("1beiban", "haichijia", "suantang", "relamianpi"):
        h_c = float(np.median(sku_h_cols[sku]))
        dt_c = float(np.median(sku_dtop_cols[sku]))
        db_c = float(np.median(sku_dbot_cols[sku]))
        s_dt = NOMINAL_SKU_DIAMS_MM[sku][0] / dt_c
        scale_estimates.append(s_dt)
        print(
            f"  SKU {sku:11s}: h_col={h_c:.4f}, dtop_col={dt_c:.4f}, dbot_col={db_c:.4f} | "
            f"scale_from_Dtop={s_dt:.1f} mm/u"
        )

    mm_per_unit = float(np.median(scale_estimates))
    print(f"[Export] Global calibrated metric scale: {mm_per_unit:.2f} mm / COLMAP unit")

    # Compute exact measured millimeter dimensions for each SKU directly from COLMAP * mm_per_unit
    sku_dims_mm: dict[str, dict[str, float]] = {}
    for sku in ("1beiban", "haichijia", "suantang", "relamianpi"):
        h_mm = round(float(np.median(sku_h_cols[sku])) * mm_per_unit, 1)
        dtop_mm = round(float(np.median(sku_dtop_cols[sku])) * mm_per_unit, 1)
        dbot_mm = round(float(np.median(sku_dbot_cols[sku])) * mm_per_unit, 1)
        sku_dims_mm[sku] = {
            "height_mm": h_mm,
            "d_top_mm": dtop_mm,
            "d_bot_mm": dbot_mm,
        }
        print(f"  Measured {sku:11s} frustum (mm): H={h_mm:.1f}, D_top={dtop_mm:.1f}, D_bot={dbot_mm:.1f}")

    # Convert all camera poses into Metric Shelf World Frame (mm): T_shelf_cam & T_cam_shelf
    t_shelf_cam_mm = np.zeros((n_frames, 4, 4), dtype=np.float64)
    t_cam_shelf_mm = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for fi in range(n_frames):
        p_col = sfm["poses_c2w"][fi]
        p_sh = np.eye(4, dtype=np.float64)
        p_sh[:3, :3] = r_shelf_from_col @ p_col[:3, :3]
        p_sh[:3, 3] = (r_shelf_from_col @ (p_col[:3, 3] - origin_col)) * mm_per_unit
        t_shelf_cam_mm[fi] = p_sh
        t_cam_shelf_mm[fi] = np.linalg.inv(p_sh)

    # Convert cup surface points & center estimates to metric shelf coordinates (mm)
    # Important: SIFT points lie on the FRONT cylinder wall (facing -Y_shelf), so shift Y by +r_mid!
    cups_meta_json: list[dict[str, Any]] = []
    pts_offsets = [0]
    pts_all_mm_list = []
    for rec in cup_records:
        dims = sku_dims_mm[rec["sku"]]
        r_mid = 0.25 * (dims["d_top_mm"] + dims["d_bot_mm"])
        pts_mm = rec["pts_shelf_col"] * mm_per_unit
        if len(pts_mm) >= 15:
            # Front-wall SIFT median gives accurate X and Z; Y frontmost is p15(Y), true center is front_Y + r_mid
            cx_mm = float(np.median(pts_mm[:, 0]))
            cz_mm = float(0.5 * (np.percentile(pts_mm[:, 2], 5) + np.percentile(pts_mm[:, 2], 95)))
            cy_front_mm = float(np.percentile(pts_mm[:, 1], 15))
            center_mm = [cx_mm, cy_front_mm + r_mid, cz_mm]
        else:
            anc_mm = np.asarray(rec["anchor_shelf_col"], dtype=np.float64) * mm_per_unit
            center_mm = [float(anc_mm[0]), float(anc_mm[1] + 0.7 * r_mid), float(anc_mm[2])]

        pts_all_mm_list.append(pts_mm.astype(np.float32))
        pts_offsets.append(pts_offsets[-1] + len(pts_mm))
        cups_meta_json.append(
            {
                "cup_idx": rec["cup_idx"],
                "instance_id": rec["instance_id"],
                "sku": rec["sku"],
                "row": rec["row"],
                "col": rec["col"],
                "init_center_shelf_mm": [round(v, 2) for v in center_mm],
                "num_obs": len(rec["obs"]),
                "num_pts_3d": len(pts_mm),
                "obs": rec["obs"],
            }
        )

    pts_all_mm = (
        np.concatenate(pts_all_mm_list, axis=0)
        if pts_all_mm_list
        else np.zeros((0, 3), dtype=np.float32)
    )

    bundle = {
        "video_path": str(Path("data/my_phone/20261228-155447.mp4").resolve()),
        "width": w_orig,
        "height": h_orig,
        "mask_hw": [mh, mw],
        "n_frames": n_frames,
        "fps": float(inst_data["fps"]),
        "focal": focal,
        "cx": cx,
        "cy": cy,
        "k1": k1,
        "mm_per_colmap_unit": mm_per_unit,
        "reproj_err_px": sfm["reproj_err_px"],
        "r_shelf_from_col": r_shelf_from_col.tolist(),
        "origin_col": origin_col.tolist(),
        "sku_dims_mm": sku_dims_mm,
        "cups": cups_meta_json,
    }
    (args.out_dir / "noodle_bundle.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "noodle_bundle_arrays.npz",
        T_shelf_cam_mm=t_shelf_cam_mm,
        T_cam_shelf_mm=t_cam_shelf_mm,
        packed_cup_masks=np.stack(packed_cup_masks, axis=0),
        pts_all_mm=pts_all_mm,
        pts_offsets=np.asarray(pts_offsets, dtype=np.int64),
    )
    print(
        f"[Export] Saved bundle for {len(cups_meta_json)} cup instances "
        f"({len(packed_cup_masks)} masks) -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
