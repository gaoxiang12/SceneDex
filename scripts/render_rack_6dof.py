#!/usr/bin/env python3
"""Merge 5-tier rack 6DoF pose shards -> full 19.9s AR video, 3D Studio flythrough, Side-by-Side video, GLB & QA."""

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
import torch
import trimesh


def _distinct_color(idx: int) -> tuple[int, int, int]:
    """Generate bright, distinct RGB per SKU cluster."""
    hue = (idx * 137.508) % 360.0
    hsv = np.uint8([[[int(hue / 2.0), 215, 250]]])
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - cam_pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    if float(np.linalg.norm(right)) < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= float(np.linalg.norm(right))
    down = np.cross(fwd, right)
    R_cw = np.stack([right, down, fwd], axis=0)
    t_cw = -R_cw @ cam_pos
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_cw
    T[:3, 3] = t_cw
    return T


def _draw_phone_frustum_and_trail(
    canvas: np.ndarray,
    T_virt_rack: np.ndarray,
    K_virt: np.ndarray,
    T_rack_cam_all: np.ndarray,
    fi: int,
) -> None:
    """Draw the phone's 3D trajectory trail and live glowing cyan camera frustum in the 3D studio view."""
    R_vs, t_vs = T_virt_rack[:3, :3], T_virt_rack[:3, 3]

    def proj(pts_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pc = pts_s @ R_vs.T + t_vs[None, :]
        ok = pc[:, 2] > 60.0
        uv = pc @ K_virt.T
        uv_xy = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-4)
        return uv_xy, ok

    trail_pts = T_rack_cam_all[: fi + 1 : 2, :3, 3]
    if len(trail_pts) >= 2:
        uv_t, ok_t = proj(trail_pts)
        for k in range(len(trail_pts) - 1):
            if ok_t[k] and ok_t[k + 1]:
                p0 = (int(round(uv_t[k, 0])), int(round(uv_t[k, 1])))
                p1 = (int(round(uv_t[k + 1, 0])), int(round(uv_t[k + 1, 1])))
                alpha = 0.25 + 0.75 * (k / max(len(trail_pts) - 1, 1))
                col = (int(40 * alpha), int(215 * alpha), int(255 * alpha))
                cv2.line(canvas, p0, p1, col, 2, cv2.LINE_AA)

    T_sc = T_rack_cam_all[fi]
    R_sc, cam_c = T_sc[:3, :3], T_sc[:3, 3]
    d, hx, hy = 150.0, 40.0, 70.0
    frust_c = np.array(
        [
            [0.0, 0.0, 0.0],
            [-hx, -hy, d],
            [hx, -hy, d],
            [hx, hy, d],
            [-hx, hy, d],
            [0.0, -hy * 1.35, d],
        ],
        dtype=np.float64,
    )
    frust_s = frust_c @ R_sc.T + cam_c[None, :]
    uv_f, ok_f = proj(frust_s)
    if not ok_f[:5].all():
        return
    pts = [(int(round(uv_f[i, 0])), int(round(uv_f[i, 1]))) for i in range(6)]
    overlay = canvas.copy()
    cv2.fillConvexPoly(overlay, np.array([pts[1], pts[2], pts[3], pts[4]], dtype=np.int32), (0, 180, 230))
    cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0.0, dst=canvas)
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    for a, b in edges:
        cv2.line(canvas, pts[a], pts[b], (10, 18, 28), 4, cv2.LINE_AA)
        cv2.line(canvas, pts[a], pts[b], (65, 238, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, pts[0], 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, pts[0], 7, (65, 238, 255), 2, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=Path("result/shelf_6dof_20261228_155426"))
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
        compose_pose_overlay,
        compose_studio_3d,
        render_scene_composite,
        smoothstep,
    )
    from threept.renderer import BatchMeshRenderer, load_mesh_asset

    bundle = json.loads((args.bundle_dir / "shelf_bundle.json").read_text(encoding="utf-8"))
    cal_meta = json.loads((args.bundle_dir / "bin_calibration.json").read_text(encoding="utf-8"))
    arrays = np.load(args.bundle_dir / "shelf_bundle_arrays.npz")
    T_cam_rack_mm = arrays["T_cam_shelf_mm"]
    T_rack_cam_mm = arrays["T_shelf_cam_mm"]
    w_img, h_img = int(bundle["width"]), int(bundle["height"])
    n_frames = int(bundle["n_frames"])
    fps = float(bundle["fps"])
    focal, cx, cy, k1 = float(bundle["focal"]), float(bundle["cx"]), float(bundle["cy"]), float(bundle["k1"])
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)

    # 1. Merge pose shards
    all_snack_recs: list[dict[str, Any]] = []
    for sp in sorted((args.bundle_dir / "pose_shards").glob("poses_shard_*.json")):
        all_snack_recs.extend(json.loads(sp.read_text(encoding="utf-8")))
    all_snack_recs.sort(key=lambda r: (r["bin_id"], r["instance_id"]))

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

    unified_records: list[dict[str, Any]] = []
    for r in all_snack_recs:
        rec = dict(r)
        rec["mesh_key"] = r["bin_id"]
        rec["tier"] = int(r["bin_id"][1]) if r["bin_id"].startswith("T") else 0
        rec["source"] = "Hunyuan3D-2.1"
        rec["max_dim_mm"] = float(r["bin_max_extent_mm"])
        unified_records.append(rec)

    # 2. Deduplicate overlapping 3D detections & filter physical rack-cavity / ray-drift outliers
    bundle_inst_by_id = {int(x["instance_id"]): x for x in bundle["instances"]}
    by_bin_tmp: dict[str, list[dict[str, Any]]] = {}
    for r in unified_records:
        by_bin_tmp.setdefault(r["bin_id"], []).append(r)

    filter_counts = {
        "duplicate_3d": 0,
        "low_iou": 0,
        "short_baseline": 0,
        "ray_depth_drift": 0,
        "off_rack_cavity": 0,
        "floating_z": 0,
    }
    kept_for_render: list[dict[str, Any]] = []
    global_accepted_centers: list[tuple[int, np.ndarray, float]] = []  # (tier, center, min_sep)

    # Precompute robust per-tier Z quartiles across ALL non-drifted instances in each physical basket
    tier_z_iqr: dict[int, tuple[float, float]] = {}
    for t_num in range(1, 6):
        t_zs = [
            float(r["t_shelf_mm"][2])
            for r in unified_records
            if r["tier"] == t_num and r["bin_id"] != "T1_C2" and r["shift_from_init_mm"] <= 65.0
        ]
        if t_zs:
            tier_z_iqr[t_num] = (float(np.percentile(t_zs, 25)), float(np.percentile(t_zs, 75)))
        else:
            tier_z_iqr[t_num] = (-900.0, 700.0)

    # Process highest-IoU records first within each bin, and also check cross-bin near-duplicates inside the same tier
    for bid in sorted(by_bin_tmp.keys()):
        recs = by_bin_tmp[bid]
        tier_num = int(bid[1])
        ref_pts = []
        for r in recs:
            binst = bundle_inst_by_id.get(int(r["instance_id"]))
            obs = binst["obs"] if binst else []
            span = (max(o["frame_idx"] for o in obs) - min(o["frame_idx"] for o in obs)) if obs else 0
            if span >= 5 and r["shift_from_init_mm"] <= 70.0:
                ref_pts.append(r["t_shelf_mm"])
        if not ref_pts:
            ref_pts = [r["t_shelf_mm"] for r in recs]
        ref_arr = np.asarray(ref_pts, dtype=np.float64)
        y_med = float(np.median(ref_arr[:, 1]))
        z_q25, z_q75 = tier_z_iqr[tier_num]

        recs_s = sorted(recs, key=lambda x: (x["mean_mask_iou"], x["mv_pnp_inliers"]), reverse=True)
        accepted_centers: list[np.ndarray] = []
        min_sep = max(14.0, 0.28 * float(recs_s[0]["max_dim_mm"]))

        for r in recs_s:
            c = np.asarray(r["t_shelf_mm"], dtype=np.float64)
            is_dup_bin = any(float(np.linalg.norm(c - prev)) < min_sep for prev in accepted_centers)
            is_dup_cross = any(
                (t_p == tier_num) and (float(np.linalg.norm(c - c_p)) < min(min_sep, s_p) * 0.72)
                for t_p, c_p, s_p in global_accepted_centers
            )
            is_dup = is_dup_bin or is_dup_cross
            r["is_3d_duplicate"] = bool(is_dup)
            r["filter_reason"] = "kept"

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
            if not (-390.0 <= tx <= 390.0 and -245.0 <= ty <= 245.0) or abs(ty - y_med) > 165.0:
                r["filter_reason"] = "off_rack_cavity"
                filter_counts["off_rack_cavity"] += 1
                continue
            z_hi_pad = 240.0 if bid == "T1_C2" else 70.0
            z_lo_pad = 65.0
            if tz > z_q75 + z_hi_pad or tz < z_q25 - z_lo_pad:
                r["filter_reason"] = "floating_z"
                filter_counts["floating_z"] += 1
                continue

            accepted_centers.append(c)
            global_accepted_centers.append((tier_num, c, min_sep))
            kept_for_render.append(r)

    print(f"[Rack6DoF] Physical outlier filter breakdown: {filter_counts}")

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

    dedup_all = [r for r in unified_records if not r["is_3d_duplicate"]]
    small_sub = [r for r in dedup_all if r["max_dim_mm"] < 85.0]
    med_sub = [r for r in dedup_all if 85.0 <= r["max_dim_mm"] < 130.0]
    large_sub = [r for r in dedup_all if r["max_dim_mm"] >= 130.0]

    per_bin_summary: dict[str, Any] = {}
    for bid in sorted(by_bin_tmp.keys()):
        sub_b = [r for r in by_bin_tmp[bid] if not r["is_3d_duplicate"]]
        per_bin_summary[bid] = {
            "description": by_bin_tmp[bid][0]["description"],
            "max_dim_mm": by_bin_tmp[bid][0]["max_dim_mm"],
            **_stats(sub_b),
            "kept_clean": sum(1 for r in by_bin_tmp[bid] if r["filter_reason"] == "kept"),
        }
    per_tier_summary = {
        f"Tier_{t}": _stats([r for r in kept_for_render if r["tier"] == t])
        for t in range(1, 6)
    }

    print(f"\n[Rack6DoF] === QUANTITATIVE SUMMARY (Deduplicated 3D Instances: {len(dedup_all)}) ===")
    print(f"  All Hunyuan3D snacks (20 SKUs) : {_stats(dedup_all)}")
    print(f"    Small snacks  (<85mm)        : {_stats(small_sub)}")
    print(f"    Medium snacks (85-130mm)     : {_stats(med_sub)}")
    print(f"    Large snacks  (>=130mm)      : {_stats(large_sub)}")
    print(f"  Rendered clean 3D instances    : {len(kept_for_render)} (mIoU >= {args.min_render_iou})")
    for tk, tv in per_tier_summary.items():
        print(f"    {tk:8s}: {tv}")

    # 3. Export combined metric 3D scene (.glb in meters!)
    print(f"[Rack6DoF] Exporting combined metric 3D scene ({len(kept_for_render)} posed snacks)...")
    scene = trimesh.Scene()
    for r in kept_for_render:
        m = trimesh_by_key[r["mesh_key"]].copy()
        T_m = np.eye(4, dtype=np.float64)
        T_m[:3, :3] = np.asarray(r["R_shelf_obj"], dtype=np.float64)
        T_m[:3, 3] = np.asarray(r["t_shelf_mm"], dtype=np.float64)
        m.apply_transform(T_m)
        m.apply_scale(0.001)
        scene.add_geometry(m, node_name=f"{r['bin_id']}_{r['instance_id']}")
    scene_glb = args.bundle_dir / "full_shelf_scene_6dof.glb"
    scene.export(str(scene_glb))

    # 4. Render full 19.9s (595 frames, 30 FPS) 6DoF AR overlay video
    print(f"[Rack6DoF] Rendering full {n_frames}-frame 30 FPS 6DoF AR overlay video...")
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

    rec_R = [np.asarray(r["R_shelf_obj"], dtype=np.float64) for r in kept_for_render]
    rec_t = [np.asarray(r["t_shelf_mm"], dtype=np.float64) for r in kept_for_render]
    rec_oid = [oid_map[r["mesh_key"]] for r in kept_for_render]
    rec_col = [color_map[r["mesh_key"]] for r in kept_for_render]

    verify_kfs = [12, 55, 110, 155, 200, 260, 315, 355, 395, 445, 515, 575]
    kf_imgs: dict[int, np.ndarray] = {}
    closeup_specs = [
        (55, (0, 220, 540, 820), "Tier 1: White Rice Crackers + Tall Shrimp Pouch"),
        (165, (0, 240, 540, 800), "Tier 2: Dense Mini Clear-Wrapped Snacks"),
        (295, (0, 220, 540, 820), "Tier 3: Swiss Roll Pillow Packs (Left/Center)"),
        (335, (60, 220, 540, 780), "Tier 3: Blue-Edged Rice Bars + Swiss Rolls (Right)"),
        (415, (0, 200, 540, 760), "Tier 4: 7-Step Colorful Pillow Packs (Green/Orange/Purple)"),
        (535, (0, 240, 540, 840), "Tier 5: Mixed Foil Snack Bags (Green/Purple/Gold/Pink)"),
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
            T_cw = T_cam_rack_mm[fi]
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]

            objs: list[SceneObject] = []
            for j in range(len(kept_for_render)):
                t_co = R_cw @ rec_t[j] + t_cw
                if t_co[2] <= 80.0 or t_co[2] > 2400.0:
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
                for obj in objs:
                    diam = assets_by_oid[obj.obj_id].diameter
                    L = float(np.clip(diam * 0.26, 10.0, 38.0))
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

            cv2.rectangle(frame_vis, (0, 0), (w_img, 42), (12, 16, 24), -1)
            cv2.putText(
                frame_vis,
                f"SceneDex x Hunyuan3D-2.1 x Metric6D-Omni | f{fi:03d}/{n_frames} ({fi/fps:.1f}s)",
                (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (240, 248, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                frame_vis,
                f"Visible 6DoF: {len(objs):3d} / {len(kept_for_render)} | 5 Tiers, {len(cal_meta)} Visual SKUs",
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

    kf_tiles = [cv2.resize(kf_imgs[k], (360, 640), interpolation=cv2.INTER_AREA) for k in verify_kfs if k in kf_imgs]
    if len(kf_tiles) == 12:
        grid_kf = np.vstack([np.hstack(kf_tiles[i : i + 4]) for i in range(0, 12, 4)])
        cv2.imwrite(str(args.bundle_dir / "verify_shelf_keyframes.jpg"), cv2.cvtColor(grid_kf, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    cu_cards = []
    for fi, (x0, y0, x1, y1), title in closeup_specs:
        if fi not in closeup_raw:
            continue
        tw, th = 360, 340
        r1 = cv2.resize(closeup_raw[fi][y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)
        r2 = cv2.resize(closeup_ar[fi][y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)
        pair = np.hstack([r1, r2])
        bar = np.full((28, tw * 2, 3), (18, 22, 32), dtype=np.uint8)
        cv2.putText(bar, f"f{fi:03d} | {title}  (Left: Raw | Right: 6DoF AR)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 245, 255), 1, cv2.LINE_AA)
        cu_cards.append(np.vstack([bar, pair]))
    if len(cu_cards) >= 6:
        cu_grid = np.vstack([np.hstack([cu_cards[0], cu_cards[1]]), np.hstack([cu_cards[2], cu_cards[3]]), np.hstack([cu_cards[4], cu_cards[5]])])
        cv2.imwrite(str(args.bundle_dir / "verify_small_objects_closeup.jpg"), cv2.cvtColor(cu_grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    # Compute 3D bounding center of the 5-tier rack for studio framing
    pts_kept = np.array(rec_t, dtype=np.float64) if rec_t else np.zeros((1, 3))
    cx_r = float(np.median(pts_kept[:, 0]))
    cy_r = float(np.median(pts_kept[:, 1]))
    z_lo, z_hi = float(np.percentile(pts_kept[:, 2], 2)), float(np.percentile(pts_kept[:, 2], 98))
    cz_r = 0.5 * (z_lo + z_hi)

    # 5. Render 3D Studio Orbit & Vertical Elevator Flythrough across all 5 tiers!
    print("[Rack6DoF] Rendering 3D Studio Orbit & Elevator Flythrough across all 5 tiers...")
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
    try:
        n_studio = 210
        for i in range(n_studio):
            u = i / float(n_studio - 1)
            if u < 0.20:
                p = smoothstep(u / 0.20)
                # Wide 5-tier full-rack establishing shot with clean margins -> glide up toward Tier 1
                cam = np.array([cx_r - 360.0 * (1 - p), -2700.0 * (1 - p) + (-1150.0) * p, (cz_r + 180.0) * (1 - p) + (z_hi + 240.0) * p])
                tgt = np.array([cx_r, cy_r, (cz_r + 35.0) * (1 - p) + (z_hi - 70.0) * p])
            elif u < 0.72:
                p = smoothstep((u - 0.20) / 0.52)
                # Close vertical elevator sweep Tier 1 -> Tier 5 with gentle 3D horizontal weave!
                z_cur = (z_hi - 60.0) * (1 - p) + (z_lo + 40.0) * p
                ang = math.sin(p * 2.5 * math.pi)
                cam = np.array([cx_r + 450.0 * ang, -1120.0 - 120.0 * abs(ang), z_cur + 280.0])
                tgt = np.array([cx_r, cy_r, z_cur])
            else:
                p = smoothstep((u - 0.72) / 0.28)
                # Dramatic 3/4 orbit around the entire 5-tier rack with generous headroom!
                az = -0.65 + 1.35 * p
                rad = 2780.0
                cam = np.array([cx_r + rad * math.sin(az), cy_r - rad * math.cos(az), cz_r + 460.0])
                tgt = np.array([cx_r, cy_r, cz_r + 35.0])

            T_cw = _look_at(cam, tgt)
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
            objs_s = [
                SceneObject(obj_id=rec_oid[j], R=R_cw @ rec_R[j], t=R_cw @ rec_t[j] + t_cw, score=1.0, color=rec_col[j])
                for j in range(len(kept_for_render))
                if (R_cw @ rec_t[j] + t_cw)[2] > 100.0
            ]
            comp_s = render_scene_composite(renderer, assets_by_oid, objs_s, K_st, (sh, sw), batch_chunk=48)
            fr_s = compose_studio_3d(objs_s, comp_s, K_st, shade_mode="cad_color", edge_alpha=0.25, draw_grid=False)
            cv2.putText(
                fr_s,
                f"5-Tier Rack 3D Metric 6DoF Reconstruction | {len(kept_for_render)} Snack Instances across {len(cal_meta)} SKUs",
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
        cv2.imwrite(str(args.bundle_dir / "verify_shelf_studio_3d.jpg"), cv2.cvtColor(st_grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    # 6. Render synchronized 30 FPS Side-by-Side video (Left: AR video, Right: Live 3D Rack + Phone Frustum!)
    print("[Rack6DoF] Rendering synchronized Side-by-Side 6DoF video (AR + Live 3D Rack + Camera Frustum)...")
    sbs_mp4 = args.bundle_dir / "full_shelf_6dof_side_by_side.mp4"
    lw, lh, div_w, rw, rh = 406, 720, 4, 1278, 720
    out_w, out_h = lw + div_w + rw, lh
    K_sbs = np.array([[960.0, 0.0, rw * 0.5], [0.0, 960.0, rh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    cmd_sbs = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", f"{fps:.3f}", "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(sbs_mp4),
    ]
    proc_sbs = subprocess.Popen(cmd_sbs, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    cap_ar = cv2.VideoCapture(str(ar_mp4))
    phone_zs = T_rack_cam_mm[:n_frames, 2, 3]
    kern = np.ones(25, dtype=np.float64) / 25.0
    phone_zs_sm = np.convolve(np.pad(phone_zs, 12, mode="edge"), kern, mode="valid")[:n_frames]
    sbs_snaps = []
    try:
        for fi in range(n_frames):
            ok, bgr_ar = cap_ar.read()
            if not ok:
                break
            rgb_ar = cv2.cvtColor(cv2.resize(bgr_ar, (lw, lh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            u = fi / max(float(n_frames - 1), 1.0)
            z_follow = float(np.clip(phone_zs_sm[fi] - 200.0, z_lo + 40.0, z_hi))

            cam_wide = np.array([cx_r - 860.0, -2780.0, cz_r + 340.0], dtype=np.float64)
            tgt_wide = np.array([cx_r, cy_r - 80.0, cz_r + 60.0], dtype=np.float64)
            cam_track = np.array(
                [
                    cx_r + 980.0 * math.sin(u * 2.0 * math.pi - 0.65),
                    -2250.0 - 220.0 * math.cos(u * 2.0 * math.pi),
                    z_follow + 440.0,
                ],
                dtype=np.float64,
            )
            tgt_track = np.array([cx_r, cy_r - 60.0, z_follow * 0.45 + (cz_r + 60.0) * 0.55], dtype=np.float64)
            cam_end = np.array([cx_r + 1080.0, -2720.0, cz_r + 460.0], dtype=np.float64)
            tgt_end = np.array([cx_r, cy_r - 60.0, cz_r + 50.0], dtype=np.float64)

            if u < 0.12:
                p = smoothstep(u / 0.12)
                cam = cam_wide * (1 - p) + cam_track * p
                tgt = tgt_wide * (1 - p) + tgt_track * p
            elif u > 0.86:
                p = smoothstep((u - 0.86) / 0.14)
                cam = cam_track * (1 - p) + cam_end * p
                tgt = tgt_track * (1 - p) + tgt_end * p
            else:
                cam, tgt = cam_track, tgt_track

            T_cw = _look_at(cam, tgt)
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
            objs_s = [
                SceneObject(obj_id=rec_oid[j], R=R_cw @ rec_R[j], t=R_cw @ rec_t[j] + t_cw, score=1.0)
                for j in range(len(kept_for_render))
                if (R_cw @ rec_t[j] + t_cw)[2] > 100.0
            ]
            comp_s = render_scene_composite(renderer, assets_by_oid, objs_s, K_sbs, (rh, rw), batch_chunk=48)
            fr_r = compose_studio_3d(objs_s, comp_s, K_sbs, shade_mode="cad_color", edge_alpha=0.25, draw_grid=False)
            _draw_phone_frustum_and_trail(fr_r, T_cw, K_sbs, T_rack_cam_mm, fi)
            cv2.putText(
                fr_r,
                f"Live 3D Metric 5-Tier Rack ({len(kept_for_render)} Snacks / {len(cal_meta)} SKUs) + Phone Camera Pose | {fi / fps:4.1f}s",
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 242, 255), 2, cv2.LINE_AA,
            )
            canvas = np.full((out_h, out_w, 3), (42, 54, 72), dtype=np.uint8)
            canvas[:, :lw] = rgb_ar
            canvas[:, lw + div_w :] = fr_r
            if fi in (40, 175, 395, 545):
                sbs_snaps.append(cv2.resize(canvas, (844, 360), interpolation=cv2.INTER_AREA))
            assert proc_sbs.stdin is not None
            proc_sbs.stdin.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR).tobytes())
    finally:
        cap_ar.release()
        if proc_sbs.stdin is not None:
            proc_sbs.stdin.close()
        err_sbs = proc_sbs.stderr.read().decode("utf-8", errors="replace") if proc_sbs.stderr else ""
        if proc_sbs.wait() != 0:
            raise RuntimeError(f"ffmpeg side-by-side failed: {err_sbs[-600:]}")

    if len(sbs_snaps) == 4:
        sbs_grid = np.vstack([np.hstack(sbs_snaps[:2]), np.hstack(sbs_snaps[2:4])])
        cv2.imwrite(str(args.bundle_dir / "verify_side_by_side.jpg"), cv2.cvtColor(sbs_grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    # 7. Save structured report JSON
    report = {
        "pipeline": "SceneDex (SAM3 + DINOv3 + COLMAP) + Hunyuan3D-2.1 (1 mesh/SKU) + Metric6D-Omni (../3pt ViT-H/16+)",
        "video_path": bundle["video_path"],
        "summary": {
            "num_tiers": 5,
            "num_visual_skus": len(cal_meta),
            "total_instances_estimated": len(unified_records),
            "dedup_hunyuan_snacks": _stats(dedup_all),
            "size_buckets": {
                "small_lt_85mm": _stats(small_sub),
                "medium_85_130mm": _stats(med_sub),
                "large_ge_130mm": _stats(large_sub),
            },
            "rendered_clean_instances": len(kept_for_render),
            "kept_hunyuan_clean": _stats(kept_for_render),
            "per_tier_clean": per_tier_summary,
            "filter_counts": filter_counts,
            "render_time_s": round(time.time() - t0, 1),
        },
        "per_bin_summary": per_bin_summary,
        "outputs": {
            "ar_video_mp4": str(ar_mp4),
            "studio_3d_video_mp4": str(studio_mp4),
            "side_by_side_video_mp4": str(sbs_mp4),
            "scene_glb": str(scene_glb),
            "hero_rgba_grid": str(args.bundle_dir / "hero_rgba_grid.jpg"),
            "sku_clusters_grid": str(args.bundle_dir / "sku_clusters_grid.jpg"),
            "bin_meshes_preview": str(args.bundle_dir / "bin_meshes_preview.jpg"),
            "verify_keyframes": str(args.bundle_dir / "verify_shelf_keyframes.jpg"),
            "verify_small_objects_closeup": str(args.bundle_dir / "verify_small_objects_closeup.jpg"),
            "verify_studio_3d": str(args.bundle_dir / "verify_shelf_studio_3d.jpg"),
            "verify_side_by_side": str(args.bundle_dir / "verify_side_by_side.jpg"),
        },
        "instances": unified_records,
    }
    (args.bundle_dir / "shelf_poses_6dof.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[Rack6DoF] ALL DONE in {time.time() - t0:.1f}s -> {args.bundle_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
