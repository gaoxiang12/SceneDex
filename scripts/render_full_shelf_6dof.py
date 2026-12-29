#!/usr/bin/env python3
"""Merge full-shelf 6DoF shards + 20 cup noodles -> full 18s AR video, 3D Studio flythrough, GLB & small-object diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh


def _distinct_color(idx: int) -> tuple[int, int, int]:
    """Generate bright, distinct RGB per shelf compartment."""
    hue = (idx * 137.508) % 360.0
    hsv = np.uint8([[[int(hue / 2.0), 215, 250]]])
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=Path("result/shelf_6dof_20261228_155447"))
    parser.add_argument("--noodle-dir", type=Path, default=Path("result/noodle_6dof_20261228_155447"))
    parser.add_argument("--threept-dir", type=Path, default=Path("../3pt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-render-iou", type=float, default=0.40)
    args = parser.parse_args()

    t0 = time.time()
    threept_src = (args.threept_dir / "src").resolve()
    if str(threept_src) not in sys.path:
        sys.path.insert(0, str(threept_src))

    from threept.demo.renderer import (
        SceneObject,
        _draw_3d_axes,
        compose_pose_overlay,
        compose_studio_3d,
        render_scene_composite,
        smoothstep,
    )
    from threept.renderer import BatchMeshRenderer, load_mesh_asset

    bundle = json.loads((args.bundle_dir / "shelf_bundle.json").read_text(encoding="utf-8"))
    cal_meta = json.loads((args.bundle_dir / "bin_calibration.json").read_text(encoding="utf-8"))
    noodle_poses = json.loads((args.noodle_dir / "poses_6dof.json").read_text(encoding="utf-8"))
    arrays = np.load(args.bundle_dir / "shelf_bundle_arrays.npz")
    T_cam_shelf_mm = arrays["T_cam_shelf_mm"]
    w_img, h_img = int(bundle["width"]), int(bundle["height"])
    n_frames = int(bundle["n_frames"])
    fps = float(bundle["fps"])
    focal, cx, cy, k1 = float(bundle["focal"]), float(bundle["cx"]), float(bundle["cy"]), float(bundle["k1"])
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)

    # 1. Merge all pose shard JSONs + the 20 cup noodles!
    all_snack_recs: list[dict[str, Any]] = []
    for sp in sorted((args.bundle_dir / "pose_shards").glob("poses_shard_*.json")):
        all_snack_recs.extend(json.loads(sp.read_text(encoding="utf-8")))
    all_snack_recs.sort(key=lambda r: (r["bin_id"], r["instance_id"]))

    # Load all 37 Hunyuan3D calibrated meshes + 4 noodle cup meshes into unified asset table
    renderer = BatchMeshRenderer(device=args.device)
    oid_map: dict[str, int] = {}
    color_map: dict[str, tuple[int, int, int]] = {}
    assets_by_oid: dict[int, Any] = {}
    trimesh_by_key: dict[str, trimesh.Trimesh] = {}

    next_oid = 1
    for bid in sorted(cal_meta.keys()):
        m = trimesh.load(cal_meta[bid]["glb_path"], force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = m.dump(concatenate=True)
        oid_map[bid] = next_oid
        color_map[bid] = _distinct_color(next_oid)
        assets_by_oid[next_oid] = load_mesh_asset(m, device=args.device)
        trimesh_by_key[bid] = m
        next_oid += 1

    noodle_sku_colors = {
        "1beiban": (255, 145, 56),
        "haichijia": (82, 196, 255),
        "suantang": (255, 222, 64),
        "relamianpi": (255, 92, 168),
    }
    for sku in ("1beiban", "haichijia", "suantang", "relamianpi"):
        key = f"NOODLE_{sku}"
        m = trimesh.load(str(args.noodle_dir / "meshes" / f"sku_{sku}.glb"), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = m.dump(concatenate=True)
        oid_map[key] = next_oid
        color_map[key] = noodle_sku_colors[sku]
        assets_by_oid[next_oid] = load_mesh_asset(m, device=args.device, max_texture_size=512)
        trimesh_by_key[key] = m
        next_oid += 1

    # Combine unified instance list (37 snack bins + 4 noodle SKUs = 41 SKUs!)
    unified_records: list[dict[str, Any]] = []
    for r in all_snack_recs:
        rec = dict(r)
        rec["mesh_key"] = r["bin_id"]
        rec["source"] = "Hunyuan3D-2.1"
        rec["max_dim_mm"] = float(r["bin_max_extent_mm"])
        unified_records.append(rec)
    for nr in noodle_poses["instances"]:
        dims = nr["dims_mm"]
        unified_records.append(
            {
                "instance_id": int(nr["instance_id"]),
                "bin_id": f"NOODLE_{nr['sku']}",
                "mesh_key": f"NOODLE_{nr['sku']}",
                "description": f"Cup noodle ({nr['sku_display']})",
                "source": "FrustumUV",
                "max_dim_mm": round(max(dims["height_mm"], dims["d_top_mm"]), 1),
                "bin_diameter_mm": round(math.hypot(dims["height_mm"], dims["d_top_mm"]), 1),
                "R_shelf_obj": nr["R_shelf_obj"],
                "t_shelf_mm": nr["t_shelf_mm"],
                "roll_deg": nr["roll_deg"],
                "pitch_deg": nr["pitch_deg"],
                "yaw_deg": nr["yaw_deg"],
                "score_logit": nr["score_logit"],
                "score_prob": nr["score_prob"],
                "mv_pnp_inliers": nr["mv_pnp_inliers"],
                "mean_mask_iou": nr["mean_mask_iou"],
                "depth_locked": False,
                "shift_from_init_mm": nr["shift_from_init_mm"],
            }
        )

    # Deduplicate overlapping 3D detections AND filter physical shelf-cavity / micro-baseline / ray-drift outliers
    bundle_inst_by_id = {int(x["instance_id"]): x for x in bundle["instances"]}
    kept_for_render: list[dict[str, Any]] = []
    by_bin_tmp: dict[str, list[dict[str, Any]]] = {}
    for r in unified_records:
        by_bin_tmp.setdefault(r["bin_id"], []).append(r)

    filter_counts = {
        "duplicate_3d": 0,
        "low_iou": 0,
        "short_baseline": 0,
        "ray_depth_drift": 0,
        "off_shelf_cavity": 0,
        "floating_z": 0,
    }

    for bid, recs in by_bin_tmp.items():
        # Compute robust bin shelf-cavity reference (Y median, Z IQR) from well-observed non-drifted instances
        is_noodle = recs[0]["source"] == "FrustumUV"
        is_dt = bid.startswith("DT")
        ref_pts = []
        if not is_noodle:
            for r in recs:
                binst = bundle_inst_by_id.get(int(r["instance_id"]))
                obs = binst["obs"] if binst else []
                span = (max(o["frame_idx"] for o in obs) - min(o["frame_idx"] for o in obs)) if obs else 0
                if span >= 6 and r["shift_from_init_mm"] <= 70.0:
                    ref_pts.append(r["t_shelf_mm"])
            if not ref_pts:
                ref_pts = [r["t_shelf_mm"] for r in recs]
            ref_arr = np.asarray(ref_pts, dtype=np.float64)
            y_med = float(np.median(ref_arr[:, 1]))
            z_q25, z_q75 = float(np.percentile(ref_arr[:, 2], 25)), float(np.percentile(ref_arr[:, 2], 75))
        else:
            y_med, z_q25, z_q75 = 0.0, -400.0, 400.0

        recs_s = sorted(recs, key=lambda x: (x["mean_mask_iou"], x["mv_pnp_inliers"]), reverse=True)
        accepted_centers: list[np.ndarray] = []
        min_sep = max(16.0, 0.28 * float(recs_s[0]["max_dim_mm"]))

        for r in recs_s:
            c = np.asarray(r["t_shelf_mm"], dtype=np.float64)
            is_dup = any(float(np.linalg.norm(c - prev)) < min_sep for prev in accepted_centers)
            r["is_3d_duplicate"] = bool(is_dup)
            r["filter_reason"] = "kept"

            if is_noodle:
                if not is_dup:
                    accepted_centers.append(c)
                    kept_for_render.append(r)
                else:
                    r["filter_reason"] = "duplicate_3d"
                    filter_counts["duplicate_3d"] += 1
                continue

            if is_dup:
                r["filter_reason"] = "duplicate_3d"
                filter_counts["duplicate_3d"] += 1
                continue
            if r["mean_mask_iou"] < args.min_render_iou:
                r["filter_reason"] = "low_iou"
                filter_counts["low_iou"] += 1
                continue

            binst = bundle_inst_by_id.get(int(r["instance_id"]))
            obs = binst["obs"] if binst else []
            span = (max(o["frame_idx"] for o in obs) - min(o["frame_idx"] for o in obs)) if obs else 0
            vs = r.get("views_used", [])
            vspan = (max(vs) - min(vs)) if len(vs) >= 2 else 0
            # Keep strict 3D anti-floating check (span >= 5 rejects 2-3 frame edge ghosts like R2C7 #706),
            # while allowing single-pass Row 1 fast-sweep tracks (vspan >= 4) that stay tightly inside shelf cavity.
            high_conf_local = (r["mean_mask_iou"] >= 0.52 and r["shift_from_init_mm"] <= 35.0)
            if span < 5 or (vspan < 4 and not high_conf_local):
                r["filter_reason"] = "short_baseline"
                filter_counts["short_baseline"] += 1
                continue
            if r["shift_from_init_mm"] > 78.0:
                r["filter_reason"] = "ray_depth_drift"
                filter_counts["ray_depth_drift"] += 1
                continue

            tx, ty, tz = float(c[0]), float(c[1]), float(c[2])
            y_hi = 350.0 if is_dt else 245.0
            y_lo = -140.0 if is_dt else -155.0
            if not (y_lo <= ty <= y_hi) or abs(ty - y_med) > 140.0:
                r["filter_reason"] = "off_shelf_cavity"
                filter_counts["off_shelf_cavity"] += 1
                continue
            if (not is_dt) and (tz > z_q75 + 52.0 or tz < z_q25 - 58.0):
                r["filter_reason"] = "floating_z"
                filter_counts["floating_z"] += 1
                continue

            accepted_centers.append(c)
            kept_for_render.append(r)

    print(f"[FullShelf] Physical outlier filter breakdown: {filter_counts}")

    # 2. Compute detailed quantitative breakdown (All, Non-Noodle, Small <80mm, Medium 80-130mm, Large >=130mm, per-bin)
    def _stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"count": 0}
        ious = [r["mean_mask_iou"] for r in subset]
        inls = [r["mv_pnp_inliers"] for r in subset]
        return {
            "count": len(subset),
            "mean_iou": round(float(np.mean(ious)), 4),
            "median_iou": round(float(np.median(ious)), 4),
            "iou_ge_050_pct": round(100.0 * float(np.mean([v >= 0.50 for v in ious])), 1),
            "iou_ge_065_pct": round(100.0 * float(np.mean([v >= 0.65 for v in ious])), 1),
            "mean_inliers": round(float(np.mean(inls)), 1),
            "depth_locked_pct": round(100.0 * float(np.mean([bool(r.get("depth_locked")) for r in subset])), 1),
        }

    non_noodle = [r for r in unified_records if r["source"] == "Hunyuan3D-2.1" and not r["is_3d_duplicate"]]
    small_sub = [r for r in non_noodle if r["max_dim_mm"] < 85.0]
    med_sub = [r for r in non_noodle if 85.0 <= r["max_dim_mm"] < 130.0]
    large_sub = [r for r in non_noodle if r["max_dim_mm"] >= 130.0]
    noodle_sub = [r for r in unified_records if r["source"] == "FrustumUV"]

    per_bin_summary: dict[str, Any] = {}
    for bid in sorted(by_bin_tmp.keys()):
        sub_b = [r for r in by_bin_tmp[bid] if not r["is_3d_duplicate"]]
        per_bin_summary[bid] = {
            "description": by_bin_tmp[bid][0]["description"],
            "max_dim_mm": by_bin_tmp[bid][0]["max_dim_mm"],
            **_stats(sub_b),
        }

    print(f"\n[FullShelf] === QUANTITATIVE SUMMARY (Deduplicated 3D Instances: {len(non_noodle) + len(noodle_sub)}) ===")
    print(f"  All Hunyuan3D snacks (37 bins) : {_stats(non_noodle)}")
    print(f"    Small snacks  (<85mm)        : {_stats(small_sub)}")
    print(f"    Medium snacks (85-130mm)     : {_stats(med_sub)}")
    print(f"    Large snacks  (>=130mm)      : {_stats(large_sub)}")
    print(f"  Cup noodles     (4 SKUs)       : {_stats(noodle_sub)}")
    print(f"  Rendered clean 3D instances    : {len(kept_for_render)} (mIoU >= {args.min_render_iou})")

    # 3. Export combined metric 3D scene (.glb in meters!) — ALL 41 SKUs across the 3.8-meter shelf!
    print(f"[FullShelf] Exporting combined metric 3D scene ({len(kept_for_render)} posed snacks)...")
    scene = trimesh.Scene()
    for r in kept_for_render:
        m = trimesh_by_key[r["mesh_key"]].copy()
        T_m = np.eye(4, dtype=np.float64)
        T_m[:3, :3] = np.asarray(r["R_shelf_obj"], dtype=np.float64)
        T_m[:3, 3] = np.asarray(r["t_shelf_mm"], dtype=np.float64)
        m.apply_transform(T_m)
        m.apply_scale(0.001)  # mm -> meters
        scene.add_geometry(m, node_name=f"{r['bin_id']}_{r['instance_id']}")
    scene_glb = args.bundle_dir / "full_shelf_scene_6dof.glb"
    scene.export(str(scene_glb))

    # 4. Render full 18-second (539 frames, 30 FPS) 6DoF AR overlay video across the ENTIRE phone video!
    print(f"[FullShelf] Rendering full {n_frames}-frame 30 FPS 6DoF AR overlay video...")
    ar_mp4 = args.bundle_dir / "full_shelf_6dof_ar_video.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    cmd = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w_img}x{h_img}", "-r", f"{fps:.3f}", "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(ar_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Pre-cache numpy R, t arrays for fast per-frame frustum culling
    rec_R = [np.asarray(r["R_shelf_obj"], dtype=np.float64) for r in kept_for_render]
    rec_t = [np.asarray(r["t_shelf_mm"], dtype=np.float64) for r in kept_for_render]
    rec_oid = [oid_map[r["mesh_key"]] for r in kept_for_render]
    rec_col = [color_map[r["mesh_key"]] for r in kept_for_render]

    verify_kfs = [15, 55, 98, 135, 175, 247, 295, 335, 385, 445, 490, 515]
    kf_imgs: dict[int, np.ndarray] = {}
    # Dedicated close-up verification frames for small objects!
    closeup_specs = [
        (505, (0, 290, 390, 620), "R3C1 Egg Rolls + R3C2 Wafer Bars (Small ~55-62mm)"),
        (505, (0, 610, 440, 910), "R4C1 Jerky + R4C2 Purple Biscuits (Small ~72-115mm)"),
        (98, (0, 140, 540, 900), "f098 Cleanup Check: R1C7 / R2C7 / R3C7-8 / R4C8"),
        (335, (0, 290, 430, 880), "Close-up: Red Sausages (R3C8) + Small Green Bottles (R4C8)"),
        (385, (0, 610, 540, 955), "Close-up: R4C6 Konjac + R4C7 Bamboo Sticks"),
        (175, (0, 170, 540, 620), "Bay D Upper: Stacked Pillow Bags (DT3/DT4/DT5)"),
    ]
    closeup_frames_needed = {f for f, _, _ in closeup_specs}
    closeup_raw: dict[int, np.ndarray] = {}
    closeup_ar: dict[int, np.ndarray] = {}

    cap = cv2.VideoCapture(bundle["video_path"])
    try:
        for fi in range(n_frames):
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, dist, None, K)
            T_cw = T_cam_shelf_mm[fi]
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]

            objs: list[SceneObject] = []
            for j in range(len(kept_for_render)):
                t_co = R_cw @ rec_t[j] + t_cw
                if t_co[2] <= 80.0 or t_co[2] > 2600.0:
                    continue
                uv = K @ t_co
                u, v = uv[0] / uv[2], uv[1] / uv[2]
                if -80.0 <= u <= w_img + 80.0 and -80.0 <= v <= h_img + 80.0:
                    objs.append(
                        SceneObject(
                            obj_id=rec_oid[j],
                            R=R_cw @ rec_R[j],
                            t=t_co,
                            score=kept_for_render[j]["score_prob"],
                            color=rec_col[j],
                            label=kept_for_render[j]["bin_id"],
                            track_id=kept_for_render[j]["instance_id"],
                        )
                    )

            if objs:
                comp = render_scene_composite(renderer, assets_by_oid, objs, K, (h_img, w_img), batch_chunk=32)
                frame_vis = compose_pose_overlay(
                    rgb,
                    objs,
                    comp,
                    fill_alpha=0.22,
                    edge_alpha=0.92,
                    edge_glow=False,
                    edge_thickness=1,
                    shade_mode="cad_color",
                    draw_axes=False,
                )
                # Draw compact, scaled 3D RGB axes (proportional to each snack's diameter so small items aren't cluttered!)
                for obj in objs:
                    diam = assets_by_oid[obj.obj_id].diameter
                    L = float(np.clip(diam * 0.26, 12.0, 42.0))
                    pts_o = np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]], dtype=np.float64)
                    pts_c = pts_o @ obj.R.T + obj.t[None, :]
                    if (pts_c[:, 2] <= 20.0).any():
                        continue
                    uv = pts_c @ K.T
                    uv = uv[:, :2] / uv[:, 2:3]
                    p0 = (int(round(uv[0, 0])), int(round(uv[0, 1])))
                    if not (0 <= p0[0] < w_img and 44 <= p0[1] < h_img):
                        continue
                    cols_ax = ((255, 76, 98), (64, 245, 148), (48, 210, 255))
                    for a in range(3):
                        p1 = (int(round(uv[a + 1, 0])), int(round(uv[a + 1, 1])))
                        cv2.line(frame_vis, p0, p1, (10, 14, 22), 3, cv2.LINE_AA)
                        cv2.line(frame_vis, p0, p1, cols_ax[a], 1, cv2.LINE_AA)
            else:
                frame_vis = rgb.copy()

            if fi in closeup_frames_needed:
                closeup_raw[fi] = rgb.copy()
                closeup_ar[fi] = frame_vis.copy()

            # Top HUD banner
            cv2.rectangle(frame_vis, (0, 0), (w_img, 42), (12, 16, 24), -1)
            cv2.putText(
                frame_vis,
                f"SceneDex x Hunyuan3D-2.1 x Metric6D-Omni | f{fi:03d}/{n_frames} ({fi/fps:.1f}s)",
                (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (240, 248, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                frame_vis,
                f"Visible 6DoF: {len(objs):3d} / {len(kept_for_render)} | 41 Bins (1 Model/Bin)",
                (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (110, 238, 175), 1, cv2.LINE_AA,
            )

            if fi in verify_kfs:
                kf_imgs[fi] = frame_vis.copy()

            assert proc.stdin is not None
            proc.stdin.write(cv2.cvtColor(frame_vis, cv2.COLOR_RGB2BGR).tobytes())
    finally:
        cap.release()
        if proc.stdin is not None:
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg full AR video failed: {err[-600:]}")

    # Save 3x4 full-shelf keyframe verification grid
    kf_tiles = []
    for k in verify_kfs:
        if k in kf_imgs:
            kf_tiles.append(cv2.resize(kf_imgs[k], (360, 640), interpolation=cv2.INTER_AREA))
    if len(kf_tiles) == 12:
        grid_kf = np.vstack([np.hstack(kf_tiles[i : i + 4]) for i in range(0, 12, 4)])
        cv2.imwrite(
            str(args.bundle_dir / "verify_shelf_keyframes.jpg"),
            cv2.cvtColor(grid_kf, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )

    # Save dedicated Side-by-Side Small-Object Close-up Verification Sheet (Raw vs 6DoF AR!)
    cu_cards = []
    for fi, (x0, y0, x1, y1), title in closeup_specs:
        if fi not in closeup_raw:
            continue
        raw_c = closeup_raw[fi][y0:y1, x0:x1]
        ar_c = closeup_ar[fi][y0:y1, x0:x1]
        tw, th = 360, 320
        r1 = cv2.resize(raw_c, (tw, th), interpolation=cv2.INTER_AREA)
        r2 = cv2.resize(ar_c, (tw, th), interpolation=cv2.INTER_AREA)
        pair = np.hstack([r1, r2])
        bar = np.full((28, tw * 2, 3), (18, 22, 32), dtype=np.uint8)
        cv2.putText(bar, f"f{fi:03d} | {title}  (Left: Raw | Right: 6DoF AR)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 245, 255), 1, cv2.LINE_AA)
        cu_cards.append(np.vstack([bar, pair]))
    if len(cu_cards) >= 6:
        cu_grid = np.vstack([np.hstack([cu_cards[0], cu_cards[1]]), np.hstack([cu_cards[2], cu_cards[3]]), np.hstack([cu_cards[4], cu_cards[5]])])
        cv2.imwrite(
            str(args.bundle_dir / "verify_small_objects_closeup.jpg"),
            cv2.cvtColor(cu_grid, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 93],
        )

    # 5. Render 3D Studio Pan & Orbit Video across the ENTIRE 3.8-meter reconstructed 3D shelf!
    print("[FullShelf] Rendering 3D Studio Pan & Orbit Flythrough across all 41 bins...")
    studio_mp4 = args.bundle_dir / "full_shelf_6dof_orbit_3d.mp4"
    sw, sh = 1280, 720
    K_st = np.array([[980.0, 0.0, sw * 0.5], [0.0, 980.0, sh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    cmd_s = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{sw}x{sh}", "-r", "30.0", "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(studio_mp4),
    ]
    proc_s = subprocess.Popen(cmd_s, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    studio_snaps = []

    def _look_at_shelf(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
        fwd = target - cam_pos
        fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
        up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, up_w)
        right /= max(float(np.linalg.norm(right)), 1e-6)
        down = np.cross(fwd, right)
        R_cw = np.stack([right, down, fwd], axis=0)
        t_cw = -R_cw @ cam_pos
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_cw
        T[:3, 3] = t_cw
        return T

    try:
        n_studio = 210  # 7.0 seconds at 30 FPS: wide overview -> close sweep left->right -> angled 3/4 pullback
        for i in range(n_studio):
            u = i / float(n_studio - 1)
            if u < 0.20:
                p = smoothstep(u / 0.20)
                # Pull in from wide full-shelf front view to left Bay A
                cam = np.array([-1300.0 * (1 - p) + (-2750.0) * p, -3400.0 * (1 - p) + (-1450.0) * p, 350.0 + 150.0 * (1 - p)])
                tgt = np.array([-1300.0 * (1 - p) + (-2650.0) * p, 30.0, 320.0])
            elif u < 0.78:
                p = smoothstep((u - 0.20) / 0.58)
                # Smooth tracking shot left->right along the entire 3.8m shelf with gentle 3D angle!
                x_cam = -2750.0 + p * 3150.0
                yaw_wave = math.sin(p * 2.0 * math.pi)
                cam = np.array([x_cam + 260.0 * yaw_wave, -1450.0 - 150.0 * abs(yaw_wave), 380.0 + 140.0 * math.sin(p * math.pi)])
                tgt = np.array([x_cam, 30.0, 260.0 - 120.0 * p])
            else:
                p = smoothstep((u - 0.78) / 0.22)
                # Pull back to dramatic 3/4 wide view showing entire 3.8m shelf!
                cam = np.array([400.0 * (1 - p) + (-450.0) * p, -1450.0 * (1 - p) + (-3500.0) * p, 380.0 * (1 - p) + 820.0 * p])
                tgt = np.array([400.0 * (1 - p) + (-1300.0) * p, 30.0, 140.0 * (1 - p) + 280.0 * p])

            T_cw = _look_at_shelf(cam, tgt)
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
            objs_s = []
            for j in range(len(kept_for_render)):
                t_co = R_cw @ rec_t[j] + t_cw
                if t_co[2] <= 100.0:
                    continue
                objs_s.append(
                    SceneObject(
                        obj_id=rec_oid[j],
                        R=R_cw @ rec_R[j],
                        t=t_co,
                        score=1.0,
                        color=rec_col[j],
                    )
                )
            comp_s = render_scene_composite(renderer, assets_by_oid, objs_s, K_st, (sh, sw), batch_chunk=48)
            fr_s = compose_studio_3d(
                objs_s, comp_s, K_st, shade_mode="cad_color", edge_alpha=0.28, draw_grid=False
            )
            cv2.putText(
                fr_s,
                f"Full-Shelf 3D Metric 6DoF Reconstruction | {len(kept_for_render)} Snack Instances across 41 Bins (Hunyuan3D-2.1 + Metric6D-Omni)",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 240, 255), 2, cv2.LINE_AA,
            )
            if i in (0, 65, 130, 205):
                studio_snaps.append(cv2.resize(fr_s, (640, 360), interpolation=cv2.INTER_AREA))
            assert proc_s.stdin is not None
            proc_s.stdin.write(cv2.cvtColor(fr_s, cv2.COLOR_RGB2BGR).tobytes())
    finally:
        if proc_s.stdin is not None:
            proc_s.stdin.close()
        err_s = proc_s.stderr.read().decode("utf-8", errors="replace") if proc_s.stderr else ""
        if proc_s.wait() != 0:
            raise RuntimeError(f"ffmpeg studio video failed: {err_s[-600:]}")

    if len(studio_snaps) == 4:
        st_grid = np.vstack([np.hstack(studio_snaps[:2]), np.hstack(studio_snaps[2:4])])
        cv2.imwrite(
            str(args.bundle_dir / "verify_shelf_studio_3d.jpg"),
            cv2.cvtColor(st_grid, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 93],
        )

    # 6. Save full structured report JSON
    report = {
        "pipeline": "SceneDex (SAM3 + COLMAP) + Hunyuan3D-2.1 (1 mesh/bin) + Metric6D-Omni (../3pt ViT-H/16+)",
        "summary": {
            "num_bins_total": 41,
            "num_hunyuan_bins": len(cal_meta),
            "num_noodle_skus": 4,
            "total_instances_estimated": len(unified_records),
            "dedup_hunyuan_snacks": _stats(non_noodle),
            "size_buckets": {
                "small_lt_85mm": _stats(small_sub),
                "medium_85_130mm": _stats(med_sub),
                "large_ge_130mm": _stats(large_sub),
            },
            "cup_noodles": _stats(noodle_sub),
            "rendered_clean_instances": len(kept_for_render),
            "kept_hunyuan_clean": _stats([r for r in kept_for_render if r["source"] == "Hunyuan3D-2.1"]),
            "filter_counts": filter_counts,
            "render_time_s": round(time.time() - t0, 1),
        },
        "per_bin_summary": per_bin_summary,
        "outputs": {
            "ar_video_mp4": str(ar_mp4),
            "studio_3d_video_mp4": str(studio_mp4),
            "scene_glb": str(scene_glb),
            "hero_rgba_grid": str(args.bundle_dir / "hero_rgba_grid.jpg"),
            "bin_meshes_preview": str(args.bundle_dir / "bin_meshes_preview.jpg"),
            "verify_keyframes": str(args.bundle_dir / "verify_shelf_keyframes.jpg"),
            "verify_small_objects_closeup": str(args.bundle_dir / "verify_small_objects_closeup.jpg"),
            "verify_studio_3d": str(args.bundle_dir / "verify_shelf_studio_3d.jpg"),
        },
        "instances": unified_records,
    }
    (args.bundle_dir / "shelf_poses_6dof.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[FullShelf] ALL DONE in {time.time() - t0:.1f}s -> {args.bundle_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

