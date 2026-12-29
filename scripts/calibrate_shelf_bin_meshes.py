#!/usr/bin/env python3
"""Calibrate metric scale & bake real multi-view RGB vertex colors onto the 37 Hunyuan3D-2.1 bin meshes.

Run in the ../3pt Python environment (provides nvdiffrast, threept, poselib):
  CUDA_VISIBLE_DEVICES=3 /path/to/3pt/env/python scripts/calibrate_shelf_bin_meshes.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
import trimesh


def _cube_group_and_spins() -> list[np.ndarray]:
    """Generate 48 well-distributed SO(3) orientations (24 cube rotations + 24 45-deg twists)."""
    rots: list[np.ndarray] = []
    # 24 proper cube rotations
    axes = [
        np.array([1, 0, 0], float), np.array([-1, 0, 0], float),
        np.array([0, 1, 0], float), np.array([0, -1, 0], float),
        np.array([0, 0, 1], float), np.array([0, 0, -1], float),
    ]
    seen: list[np.ndarray] = []
    for a1 in axes:
        for a2 in axes:
            if abs(float(np.dot(a1, a2))) > 0.5:
                continue
            a3 = np.cross(a1, a2)
            R = np.stack([a1, a2, a3], axis=1)
            if not any(np.allclose(R, s, atol=1e-4) for s in seen):
                seen.append(R)
    rots.extend(seen)
    # Add 45-deg twists around shelf +Y (viewing axis) and +Z (vertical) for tilted/lying snacks
    t_y = Rotation.from_euler("y", 45.0, degrees=True).as_matrix()
    t_z = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    for R in seen[:12]:
        rots.append(t_y @ R)
        rots.append(t_z @ R)
    return rots


def _select_hero_views(
    hero_inst: dict[str, Any],
    hero_frame_idx: int,
    max_views: int = 4,
) -> list[dict[str, Any]]:
    obs = hero_inst["obs"]
    hero_o = next((o for o in obs if o["frame_idx"] == hero_frame_idx), None)
    unclipped = [o for o in obs if not o["clipped"]]
    pool = unclipped if len(unclipped) >= 2 else obs
    # Filter to consistent single-item area around hero observation
    ref_area = hero_o["area_px"] if hero_o is not None else float(np.median([o["area_px"] for o in pool]))
    clean = [o for o in pool if 0.45 * ref_area <= o["area_px"] <= 2.0 * ref_area]
    if len(clean) >= 2:
        pool = clean
    pool = sorted(pool, key=lambda o: o["score"] * math.sqrt(max(o["area_px"], 1)), reverse=True)
    chosen: list[dict[str, Any]] = []
    if hero_o is not None:
        chosen.append(hero_o)
    for min_gap in (14, 7, 3, 1):
        for o in pool:
            if len(chosen) >= max_views:
                break
            if all(o["frame_idx"] != c["frame_idx"] and abs(o["frame_idx"] - c["frame_idx"]) >= min_gap for c in chosen):
                chosen.append(o)
        if len(chosen) >= max_views:
            break
    chosen.sort(key=lambda o: o["frame_idx"])
    return chosen


def _bake_vertex_colors_sym(
    mesh_mm: trimesh.Trimesh,
    R_wo: np.ndarray,
    t_wo_mm: np.ndarray,
    views: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],  # (rgb, mask_bool, K, T_cw_mm)
) -> trimesh.Trimesh:
    """Bake real multi-view RGB onto mesh vertices; smoothly mirror/inpaint unseen back vertices."""
    verts = np.asarray(mesh_mm.vertices, dtype=np.float64)
    norms = np.asarray(mesh_mm.vertex_normals, dtype=np.float64)
    verts_w = verts @ R_wo.T + t_wo_mm[None, :]
    norms_w = norms @ R_wo.T

    n_v = len(verts)
    col_acc = np.zeros((n_v, 3), dtype=np.float64)
    w_acc = np.zeros(n_v, dtype=np.float64)

    for rgb, mask_bool, K, T_cw in views:
        h, w = rgb.shape[:2]
        # Erode mask by 1px to avoid white shelf bleeding onto edges
        m_er = cv2.erode(mask_bool.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        if m_er.sum() < 20:
            m_er = mask_bool

        vc = verts_w @ T_cw[:3, :3].T + T_cw[:3, 3][None, :]
        nc = norms_w @ T_cw[:3, :3].T
        z = vc[:, 2]
        valid = z > 50.0
        if not np.any(valid):
            continue
        vdir = -vc / np.maximum(np.linalg.norm(vc, axis=1, keepdims=True), 1e-6)
        cos_a = np.sum(nc * vdir, axis=1)
        valid &= cos_a > 0.12

        u = K[0, 0] * (vc[:, 0] / np.maximum(z, 1e-6)) + K[0, 2]
        vv = K[1, 1] * (vc[:, 1] / np.maximum(z, 1e-6)) + K[1, 2]
        valid &= (u >= 1.0) & (u < w - 2.0) & (vv >= 1.0) & (vv < h - 2.0)
        idx = np.nonzero(valid)[0]
        if len(idx) == 0:
            continue
        ui = np.rint(u[idx]).astype(np.int32)
        vi = np.rint(vv[idx]).astype(np.int32)

        # Depth visibility buffer (keeps front-facing visible surface only)
        zbuf = np.full((h, w), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (vi, ui), z[idx])
        zmin = cv2.erode(zbuf.astype(np.float32), np.ones((3, 3), np.uint8))
        front = (z[idx] <= zmin[vi, ui] + 25.0) & m_er[vi, ui]
        idx_f = idx[front]
        if len(idx_f) == 0:
            continue

        uf, vf = u[idx_f], vv[idx_f]
        u0, v0 = np.floor(uf).astype(np.int32), np.floor(vf).astype(np.int32)
        du, dv = (uf - u0)[:, None], (vf - v0)[:, None]
        rgb_f = rgb.astype(np.float64)
        sampled = (
            (1 - du) * (1 - dv) * rgb_f[v0, u0]
            + du * (1 - dv) * rgb_f[v0, u0 + 1]
            + (1 - du) * dv * rgb_f[v0 + 1, u0]
            + du * dv * rgb_f[v0 + 1, u0 + 1]
        )
        wv = (cos_a[idx_f] ** 2.2) * (1e6 / np.maximum(z[idx_f] ** 2, 1.0))
        col_acc[idx_f] += sampled * wv[:, None]
        w_acc[idx_f] += wv

    colors = np.zeros((n_v, 3), dtype=np.float64)
    obs_mask = w_acc > 1e-6
    if np.any(obs_mask):
        colors[obs_mask] = col_acc[obs_mask] / w_acc[obs_mask, None]
        if not np.all(obs_mask):
            # Inpaint unseen back vertices cleanly from mirrored / nearest observed front vertices in shelf X-Z!
            # Project vertices to shelf plane (X, Z) so back of snack pack gets matching packaging color band!
            obs_idx = np.nonzero(obs_mask)[0]
            miss_idx = np.nonzero(~obs_mask)[0]
            vw_obs = verts_w[obs_idx]
            vw_miss = verts_w[miss_idx]
            # Weight X and Z strongly, Y lightly (reflects front packaging onto back cleanly)
            feat_obs = np.column_stack([vw_obs[:, 0], vw_obs[:, 2], 0.15 * vw_obs[:, 1]])
            feat_miss = np.column_stack([vw_miss[:, 0], vw_miss[:, 2], 0.15 * vw_miss[:, 1]])
            k_nn = min(5, len(obs_idx))
            dists, nns = cKDTree(feat_obs).query(feat_miss, k=k_nn)
            if k_nn == 1:
                colors[miss_idx] = colors[obs_idx[nns]]
            else:
                inv_d = 1.0 / np.maximum(dists, 1.0)
                inv_d /= inv_d.sum(axis=1, keepdims=True)
                colors[miss_idx] = np.sum(colors[obs_idx[nns]] * inv_d[..., None], axis=1)
    else:
        colors[:] = 180.0

    rgba_v = np.concatenate(
        [np.clip(np.rint(colors), 0, 255).astype(np.uint8), np.full((n_v, 1), 255, dtype=np.uint8)],
        axis=1,
    )
    out = mesh_mm.copy()
    out.visual = trimesh.visual.ColorVisuals(out, vertex_colors=rgba_v)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=Path("result/shelf_6dof_20261228_155447"))
    parser.add_argument("--threept-dir", type=Path, default=Path("../3pt"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("../3pt/result/metric6d_omni_hplus_export/Metric6D-Omni-HPlus-Soup.pt"),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.time()
    threept_src = (args.threept_dir / "src").resolve()
    if str(threept_src) not in sys.path:
        sys.path.insert(0, str(threept_src))

    from threept.demo.tracker import load_refiner_checkpoint
    from threept.refiner.matching import refine_object_multiview
    from threept.renderer import BatchMeshRenderer, compute_crop_intrinsics, load_mesh_asset

    bundle = json.loads((args.bundle_dir / "shelf_bundle.json").read_text(encoding="utf-8"))
    arrays = np.load(args.bundle_dir / "shelf_bundle_arrays.npz")
    T_cam_shelf_mm = arrays["T_cam_shelf_mm"]
    packed_masks = arrays["packed_masks"]
    mh, mw = tuple(int(v) for v in bundle["mask_hw"])
    n_bits = mh * mw
    w_img, h_img = int(bundle["width"]), int(bundle["height"])
    focal, cx, cy, k1 = float(bundle["focal"]), float(bundle["cx"]), float(bundle["cy"]), float(bundle["k1"])
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)

    inst_by_id = {int(x["instance_id"]): x for x in bundle["instances"]}
    raw_dir = args.bundle_dir / "raw_meshes"
    cal_dir = args.bundle_dir / "calibrated_meshes"
    cal_dir.mkdir(parents=True, exist_ok=True)

    # Pre-select hero views across all 37 bins & decode ONLY those needed frames
    bin_ids = sorted(bundle["bins"].keys())
    bin_hero_views: dict[str, list[dict[str, Any]]] = {}
    need_frames: set[int] = set()
    for bid in bin_ids:
        binfo = bundle["bins"][bid]
        hx = inst_by_id[int(binfo["hero_instance_id"])]
        hviews = _select_hero_views(hx, int(binfo["hero_frame_idx"]), max_views=4)
        bin_hero_views[bid] = hviews
        for o in hviews:
            need_frames.add(int(o["frame_idx"]))

    print(f"[Calibrate] Decoding {len(need_frames)} undistorted hero frames...")
    cap = cv2.VideoCapture(bundle["video_path"])
    frames_rgb: dict[int, np.ndarray] = {}
    fi = 0
    max_f = max(need_frames)
    while fi <= max_f:
        ok, bgr = cap.read()
        if not ok:
            break
        if fi in need_frames:
            frames_rgb[fi] = cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, dist, None, K)
        fi += 1
    cap.release()

    renderer = BatchMeshRenderer(device=args.device)
    refiner, ref_cfg = load_refiner_checkpoint(args.checkpoint, device=args.device, dtype=torch.bfloat16)
    crop_size = int(ref_cfg.get("crop_size", 320))
    cand_rots = _cube_group_and_spins()
    R_cand_t = torch.as_tensor(np.stack(cand_rots, axis=0), dtype=torch.float32, device=args.device)
    n_cand = len(cand_rots)

    cal_meta: dict[str, Any] = {}
    preview_cards: dict[str, np.ndarray] = {}
    K_t = torch.as_tensor(K, dtype=torch.float32, device=args.device)

    print(f"[Calibrate] Calibrating metric scale & real RGB baking for {len(bin_ids)} Hunyuan3D-2.1 bin meshes...")
    for idx_b, bid in enumerate(bin_ids):
        t_b = time.time()
        binfo = bundle["bins"][bid]
        raw_glb = raw_dir / f"{bid}.glb"
        if not raw_glb.is_file():
            print(f"  [WARN] Missing {raw_glb}, skipping {bid}")
            continue
        raw_mesh = trimesh.load(str(raw_glb), force="mesh", process=False)
        if isinstance(raw_mesh, trimesh.Scene):
            raw_mesh = raw_mesh.dump(concatenate=True)
        # Ensure centered unit max extent
        bounds = raw_mesh.bounds
        raw_mesh.apply_translation(-0.5 * (bounds[0] + bounds[1]))
        max_e = float(np.max(raw_mesh.extents))
        if max_e > 1e-6:
            raw_mesh.apply_scale(1.0 / max_e)

        hx = inst_by_id[int(binfo["hero_instance_id"])]
        hviews = bin_hero_views[bid]
        init_c = np.asarray(hx["init_center_shelf_mm"], dtype=np.float64)

        # Build cropped GT mask tensors at 128x128 for ultra-fast batched 48-pose silhouette screening
        pre_views = []
        full_views = []
        scr_sz = 128
        for o in hviews:
            m_s = np.unpackbits(packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_f = cv2.resize(m_s, (w_img, h_img), interpolation=cv2.INTER_NEAREST) > 0
            T_cw = T_cam_shelf_mm[o["frame_idx"]]
            full_views.append((frames_rgb[o["frame_idx"]], m_f, K, T_cw))

            box_t = torch.as_tensor(o["xyxy"], dtype=torch.float32, device=args.device)
            K_crop, crop_box = compute_crop_intrinsics(K_t, box_t, scr_sz, pad_scale=1.55)
            cx0, cy0, cx1, cy1 = [float(v) for v in crop_box.cpu().tolist()]
            xs = cx0 + (np.arange(scr_sz) + 0.5) * ((cx1 - cx0) / scr_sz)
            ys = cy0 + (np.arange(scr_sz) + 0.5) * ((cy1 - cy0) / scr_sz)
            gx, gy = np.meshgrid(xs, ys)
            gt_c = cv2.remap(
                m_f.astype(np.float32), gx.astype(np.float32), gy.astype(np.float32),
                interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
            ) > 0.5
            pre_views.append({
                "T_cw": torch.as_tensor(T_cw, dtype=torch.float32, device=args.device),
                "K_crop": K_crop,
                "gt": torch.from_numpy(gt_c).to(device=args.device),
                "is_hero": (o["frame_idx"] == int(binfo["hero_frame_idx"])),
            })

        # Initial metric scale estimate from hero's physical projected max dimension (mm)
        hero_dim_mm = float(np.clip(hx["est_max_dim_mm"], 30.0, 260.0))
        # Also blend with bin median dimension so single-view foreshortening never biases extreme scale
        bin_dim_mm = float(np.clip(binfo["median_max_dim_mm"], 30.0, 260.0))
        init_scale = float(0.65 * hero_dim_mm + 0.35 * bin_dim_mm)

        # Stage A: Batched 48-orientation x 3-scale silhouette screen (144 poses in 1 GPU burst!)
        scales_try = [init_scale * 0.85, init_scale * 1.00, init_scale * 1.18]
        best_triples: list[tuple[float, float, np.ndarray]] = []  # (iou, scale, R)
        unit_asset = load_mesh_asset(raw_mesh, device=args.device)
        t_b_t = torch.as_tensor(np.broadcast_to(init_c, (n_cand, 3)).copy(), dtype=torch.float32, device=args.device)

        for sc_try in scales_try:
            # Scale vertices on GPU without reloading asset
            scaled_asset = type(unit_asset)(
                unit_asset.vertices * float(sc_try),
                unit_asset.faces,
                unit_asset.vertex_normals,
                unit_asset.vertex_colors,
                unit_asset.diameter * float(sc_try),
            )
            ious = np.zeros(n_cand, dtype=np.float64)
            w_tot = 0.0
            for pv in pre_views:
                R_c = pv["T_cw"][:3, :3][None] @ R_cand_t
                t_c = t_b_t @ pv["T_cw"][:3, :3].T + pv["T_cw"][:3, 3][None]
                buf = renderer.render_batch(scaled_asset, R_c, t_c, pv["K_crop"][None].expand(n_cand, 3, 3), scr_sz)
                pm = buf["mask"][:, 0] > 0.5
                inter = (pm & pv["gt"][None]).flatten(1).sum(1).float()
                union = (pm | pv["gt"][None]).flatten(1).sum(1).float().clamp_min(1.0)
                wv = 1.6 if pv["is_hero"] else 1.0
                ious += wv * (inter / union).cpu().numpy()
                w_tot += wv
            ious /= max(w_tot, 1e-6)
            for k in range(n_cand):
                best_triples.append((float(ious[k]), float(sc_try), cand_rots[k]))

        best_triples.sort(key=lambda x: x[0], reverse=True)
        # Keep top-4 distinct orientations (>30 deg apart)
        top_seeds: list[tuple[float, float, np.ndarray]] = []
        for iou_v, sc_v, R_v in best_triples:
            if all(float(np.sum(R_v * prev_R)) < 2.732 for _, _, prev_R in top_seeds):
                top_seeds.append((iou_v, sc_v, R_v))
            if len(top_seeds) >= 4:
                break

        # Stage B: Continuous 7-DoF (scale + 3D translation + small 3D rotation) silhouette polish on top-2 seeds
        best_cal = None
        for _, sc_s, R_s in top_seeds[:2]:
            def _eval_7dof(params: np.ndarray) -> float:
                log_s, dx, dy, dz, rx, ry, rz = params
                sc_now = float(np.clip(sc_s * math.exp(float(np.clip(log_s, -0.45, 0.45))), 25.0, 300.0))
                t_now = init_c + np.clip(np.array([dx, dy, dz], float), -45.0, 45.0)
                R_now = Rotation.from_rotvec(np.clip(np.array([rx, ry, rz], float), -0.7, 0.7)).as_matrix() @ R_s
                s_asset = type(unit_asset)(
                    unit_asset.vertices * sc_now,
                    unit_asset.faces,
                    unit_asset.vertex_normals,
                    unit_asset.vertex_colors,
                    unit_asset.diameter * sc_now,
                )
                R_wt = torch.as_tensor(R_now, dtype=torch.float32, device=args.device)[None]
                t_wt = torch.as_tensor(t_now, dtype=torch.float32, device=args.device)[None]
                tot = 0.0
                wt = 0.0
                for pv in pre_views:
                    R_c = pv["T_cw"][:3, :3][None] @ R_wt
                    t_c = t_wt @ pv["T_cw"][:3, :3].T + pv["T_cw"][:3, 3][None]
                    buf = renderer.render_batch(s_asset, R_c, t_c, pv["K_crop"][None], scr_sz)
                    pm = buf["mask"][0, 0] > 0.5
                    inter = float((pm & pv["gt"]).sum().item())
                    union = max(float((pm | pv["gt"]).sum().item()), 1.0)
                    wv = 1.6 if pv["is_hero"] else 1.0
                    tot += wv * (inter / union)
                    wt += wv
                return -(tot / max(wt, 1e-6))

            simplex = np.zeros((8, 7), dtype=np.float64)
            steps = [0.12, 12.0, 18.0, 12.0, 0.18, 0.18, 0.18]
            for j, st in enumerate(steps):
                simplex[j + 1, j] = st
            opt = minimize(
                _eval_7dof,
                np.zeros(7, dtype=np.float64),
                method="Nelder-Mead",
                options={"maxiter": 65, "initial_simplex": simplex},
            )
            iou_fin = -float(opt.fun)
            log_s, dx, dy, dz, rx, ry, rz = opt.x
            sc_fin = float(np.clip(sc_s * math.exp(float(np.clip(log_s, -0.45, 0.45))), 25.0, 300.0))
            t_fin = init_c + np.clip(np.array([dx, dy, dz], float), -45.0, 45.0)
            R_fin = Rotation.from_rotvec(np.clip(np.array([rx, ry, rz], float), -0.7, 0.7)).as_matrix() @ R_s
            if best_cal is None or iou_fin > best_cal[0]:
                best_cal = (iou_fin, sc_fin, R_fin, t_fin)

        assert best_cal is not None
        iou_sil, scale_mm, R_hero, t_hero = best_cal

        # Stage C: Quick clay-geometry Metric6D-Omni refinement on hero (verifies 3D pose & front-vs-back!)
        mesh_mm = raw_mesh.copy()
        mesh_mm.apply_scale(scale_mm)
        asset_mm = load_mesh_asset(mesh_mm, device=args.device)
        views_rgb = [frames_rgb[o["frame_idx"]] for o in hviews]
        views_K = [K for _ in hviews]
        views_T = [T_cam_shelf_mm[o["frame_idx"]] for o in hviews]
        views_b = [np.asarray(o["xyxy"], dtype=np.float32) for o in hviews]
        # Test both R_hero and 180-deg flip around Y_shelf / Z_shelf so front face locks cleanly
        hyps_hero = [
            (R_hero, t_hero),
            (Rotation.from_euler("z", 180.0, degrees=True).as_matrix() @ R_hero, t_hero),
            (Rotation.from_euler("y", 180.0, degrees=True).as_matrix() @ R_hero, t_hero),
            (Rotation.from_euler("x", 180.0, degrees=True).as_matrix() @ R_hero, t_hero),
        ]
        res_h = refine_object_multiview(
            refiner, renderer, asset_mm, views_rgb, views_K, views_T, hyps_hero,
            views_bboxes=views_b, num_iters=2, prune_ratio=0.5, crop_size=crop_size, pad_scale=1.45,
            sim_thresh=0.45, ransac_thresh_px=4.0, ransac_thresh_crop_px=6.0,
            screen_to_k=None, post_pnp_rescore=True, batch_views=True, dedup_pnp=True,
            ref_mode=1, use_hybrid_match=True, edge_fraction=0.5, conf_thresh=0.20,
        )
        # Accept Metric6D hero pose if it keeps good silhouette alignment (prevents rare clay-stage drift)
        R_m6d = np.asarray(res_h.best_R, dtype=np.float64).reshape(3, 3)
        t_m6d = np.asarray(res_h.best_t, dtype=np.float64).reshape(3)
        tot_m6d, wt_m6d = 0.0, 0.0
        for pv in pre_views:
            R_c = pv["T_cw"][:3, :3] @ torch.as_tensor(R_m6d, dtype=torch.float32, device=args.device)
            t_c = pv["T_cw"][:3, :3] @ torch.as_tensor(t_m6d, dtype=torch.float32, device=args.device) + pv["T_cw"][:3, 3]
            buf = renderer.render_batch(asset_mm, R_c[None], t_c[None], pv["K_crop"][None], scr_sz)
            pm = buf["mask"][0, 0] > 0.5
            wv = 1.6 if pv["is_hero"] else 1.0
            tot_m6d += wv * float((pm & pv["gt"]).sum().item()) / max(float((pm | pv["gt"]).sum().item()), 1.0)
            wt_m6d += wv
        iou_m6d = tot_m6d / max(wt_m6d, 1e-6)
        if iou_m6d >= iou_sil - 0.08 and np.linalg.norm(t_m6d - t_hero) < 40.0:
            R_hero, t_hero, iou_fin = R_m6d, t_m6d, iou_m6d
        else:
            iou_fin = iou_sil

        # Stage D: Bake real multi-view RGB vertex colors onto the calibrated metric Hunyuan3D mesh!
        # Re-orient mesh vertices into canonical Shelf-aligned frame (so R=I matches hero orientation!)
        mesh_canon = mesh_mm.copy()
        mesh_canon.apply_transform(
            np.block([[R_hero, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
        )
        mesh_textured = _bake_vertex_colors_sym(mesh_canon, np.eye(3, dtype=np.float64), t_hero, full_views)
        out_glb = cal_dir / f"{bid}.glb"
        mesh_textured.export(str(out_glb))

        # Render crisp 2-angle turntable preview card (front + 35-deg 3/4 view)
        tex_asset = load_mesh_asset(mesh_textured, device=args.device)
        diam = float(tex_asset.diameter)
        K_p = np.array([[280.0, 0.0, 75.0], [0.0, 280.0, 75.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Camera looking along +Y_shelf (front of shelf): +X_c=+X_s, +Y_c=-Z_s, +Z_c=+Y_s
        R_front_cam = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        dist_p = max(diam * 2.1, 140.0)
        card = np.full((150, 220, 3), (24, 28, 38), dtype=np.uint8)
        for ci_v, yaw_v in enumerate((0.0, 38.0)):
            R_v = Rotation.from_euler("x", 18.0, degrees=True).as_matrix() @ R_front_cam @ Rotation.from_euler("z", yaw_v, degrees=True).as_matrix()
            t_v = np.array([0.0, 0.0, dist_p], dtype=np.float64)
            buf = renderer.render_batch(
                tex_asset,
                torch.as_tensor(R_v, dtype=torch.float32, device=args.device)[None],
                torch.as_tensor(t_v, dtype=torch.float32, device=args.device)[None],
                torch.as_tensor(K_p, dtype=torch.float32, device=args.device)[None],
                (150, 150),
            )
            im_r = np.clip(buf["rgb"][0].permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            m_r = buf["mask"][0, 0].cpu().numpy() > 0.5
            sub = cv2.resize(im_r, (104, 104), interpolation=cv2.INTER_AREA)
            sub_m = cv2.resize(m_r.astype(np.uint8), (104, 104), interpolation=cv2.INTER_NEAREST) > 0
            ox = 4 + ci_v * 108
            oy = 22
            card[oy : oy + 104, ox : ox + 104][sub_m] = sub[sub_m]
        cv2.rectangle(card, (0, 0), (219, 149), (75, 86, 108), 1)
        ext_mm = np.asarray(mesh_textured.extents, dtype=np.float64)
        cv2.putText(card, f"{bid} ({binfo['num_instances']})", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (115, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(
            card, f"{ext_mm[0]:.0f}x{ext_mm[1]:.0f}x{ext_mm[2]:.0f}mm IoU={iou_fin:.2f}",
            (5, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (230, 245, 225), 1, cv2.LINE_AA,
        )
        preview_cards[bid] = card

        cal_meta[bid] = {
            "bin_id": bid,
            "description": binfo["description"],
            "glb_path": str(out_glb),
            "scale_mm": round(scale_mm, 2),
            "diameter_mm": round(diam, 2),
            "extents_mm": [round(float(v), 1) for v in ext_mm.tolist()],
            "max_extent_mm": round(float(np.max(ext_mm)), 1),
            "hero_instance_id": int(binfo["hero_instance_id"]),
            "hero_center_shelf_mm": [round(float(v), 2) for v in t_hero.tolist()],
            "hero_mask_iou": round(float(iou_fin), 4),
        }
        print(
            f"  [{idx_b + 1:2d}/{len(bin_ids)}] {bid:4s} ({binfo['description']:25s}) | "
            f"ext={ext_mm[0]:4.0f}x{ext_mm[1]:4.0f}x{ext_mm[2]:4.0f}mm (diam={diam:5.1f}mm) | "
            f"hero IoU={iou_fin:.3f} ({time.time() - t_b:.1f}s)",
            flush=True,
        )

    # Save preview grid (5x8 layout for R1C1..DT5 shelf bays, or generic 5-col grid for arbitrary SKU bins)
    blank = np.full((150, 220, 3), (18, 22, 30), dtype=np.uint8)
    rows_g = []
    if any(k.startswith("R1C") for k in preview_cards):
        for ri in range(4):
            rows_g.append(np.hstack([preview_cards.get(f"R{ri + 1}C{ci + 1}", blank) for ci in range(8)]))
        rows_g.append(np.hstack([preview_cards.get(f"DT{di + 1}", blank) for di in range(5)] + [blank] * 3))
    else:
        ordered = [preview_cards[k] for k in sorted(preview_cards.keys())]
        cols_p = 5
        while len(ordered) % cols_p != 0:
            ordered.append(blank)
        for i in range(0, len(ordered), cols_p):
            rows_g.append(np.hstack(ordered[i : i + cols_p]))
    cv2.imwrite(
        str(args.bundle_dir / "bin_meshes_preview.jpg"),
        cv2.cvtColor(np.vstack(rows_g), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 93],
    )
    (args.bundle_dir / "bin_calibration.json").write_text(
        json.dumps(cal_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    mean_h_iou = float(np.mean([v["hero_mask_iou"] for v in cal_meta.values()]))
    print(f"\n[Calibrate] DONE {len(cal_meta)} bin meshes in {time.time() - t0:.1f}s | mean hero IoU={mean_h_iou:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

