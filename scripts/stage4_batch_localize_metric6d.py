#!/usr/bin/env python3
"""Sharded multi-GPU Metric6D localization for all Stage 4 generated canonical 3D meshes.

Loads `Metric6D-Omni-HPlus-Soup.pt` ONCE per GPU shard for high throughput across all objects.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
THREEPT_ROOT = REPO_ROOT.parent / "3pt"
if str(THREEPT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(THREEPT_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from stage4_localize_metric6d import (
    _bake_multiview_vertex_colors,
    _compute_initial_metric_mesh_mm,
    _compute_occlusion_aware_iou_batch,
    _load_depth_mm_resized,
    _polish_pose_and_scale_multiview,
    _precompute_crop_masks,
    _render_verification_sheet,
    _score_batch_silhouette_and_chamfer,
    _upright_basis_y_to_z,
)
from threept.demo.tracker import load_refiner_checkpoint
from threept.objgen.object_generation import geodesic_angle_deg
from threept.refiner.matching import _image, _project_box, refine_object_multiview
from threept.refiner.sim3 import solve_sim3_rgbd_ransac
from threept.renderer import BatchMeshRenderer, compute_crop_intrinsics, load_mesh_asset


UPRIGHT_LOCKED_CATEGORIES: frozenset[str] = frozenset(
    {
        "desk",
        "table",
        "dining table",
        "coffee table",
        "bed",
        "sofa",
        "armchair",
        "chair",
        "office chair",
        "stool",
        "bench",
        "ottoman",
        "cabinet",
        "bathroom vanity",
        "vanity",
        "shelf",
        "bookshelf",
        "wardrobe",
        "dresser",
        "nightstand",
        "refrigerator",
        "microwave",
        "oven",
        "washer",
        "washing machine",
        "dishwasher",
        "range hood",
        "tv",
        "television",
        "monitor",
        "speaker",
        "subwoofer",
        "jacket",
        "coat",
        "coffee maker",
        "toaster",
        "printer",
        "robot",
        "robot dog",
        "quadruped robot",
        "bathtub",
        "toilet",
        "sink",
        "countertop",
        "trash can",
        "wastebasket",
        "garbage can",
        "bin",
        "recycle bin",
        "basket",
        "laundry basket",
        "hamper",
        "toilet brush",
        "radiator",
        "bucket",
        "lamp",
        "floor lamp",
        "table lamp",
        "vase",
        "potted plant",
        "plant",
        "bottle",
        "cup",
        "mug",
        "jar",
        "pitcher",
        "kettle",
        "flowerpot",
        "globe",
        "world globe",
        "teddy bear",
        "stuffed animal",
        "plush toy",
        "figurine",
        "doll",
        "statue",
    }
)


def _rotation_from_open_normal(open_face_world_normal: list[float] | np.ndarray) -> np.ndarray | None:
    """Build right-handed upright rotation mapping canonical (+Y -> +Z_w, +Z -> open_face_world_normal)."""
    n = np.asarray(open_face_world_normal, dtype=np.float64).reshape(-1)
    if len(n) < 2:
        return None
    n_xy = np.array([n[0], n[1], 0.0], dtype=np.float64)
    norm = float(np.linalg.norm(n_xy))
    if norm < 1e-6:
        return None
    col2 = n_xy / norm  # canonical +Z (front open face) -> room interior
    col1 = np.array([0.0, 0.0, 1.0], dtype=np.float64)  # canonical +Y -> world +Z up
    col0 = np.cross(col1, col2)  # right-handed det = +1
    col0 /= max(float(np.linalg.norm(col0)), 1e-8)
    return np.stack([col0, col1, col2], axis=1)


def _eval_raw_and_occ_mv_iou(
    renderer: BatchMeshRenderer,
    mesh_asset,
    R_wo: np.ndarray,
    t_wo_mm: np.ndarray,
    pre_views: list[dict],
    device: torch.device,
    crop_size: int = 160,
) -> tuple[float, float, dict[int, float]]:
    R_t = torch.as_tensor(R_wo, dtype=torch.float32, device=device)[None]
    t_t = torch.as_tensor(t_wo_mm, dtype=torch.float32, device=device)[None]
    occ_sum, raw_sum = 0.0, 0.0
    per_view: dict[int, float] = {}
    for pv in pre_views:
        R_c = pv["T_cw"][:3, :3][None] @ R_t
        t_c = t_t @ pv["T_cw"][:3, :3].T + pv["T_cw"][:3, 3][None]
        buf = renderer.render_batch(mesh_asset, R_c, t_c, pv["K_crop"][None], crop_size)
        pred_m = buf["mask"][:, 0] > 0.5
        pred_d = buf["depth"][:, 0] if "depth" in buf else None
        occ_i, raw_i = _compute_occlusion_aware_iou_batch(
            pred_m, pred_d, pv["gt_t"], pv.get("in_img_t"), pv.get("depth_crop_t")
        )
        v_occ = float(occ_i[0].item())
        v_raw = float(raw_i[0].item())
        occ_sum += pv["weight"] * v_occ
        raw_sum += pv["weight"] * v_raw
        per_view[pv["frame_idx"]] = v_occ
    return float(occ_sum), float(raw_sum), per_view


def _octahedral_rotations() -> list[np.ndarray]:
    rots: list[np.ndarray] = []
    axes = np.eye(3, dtype=np.float64)
    for i in range(3):
        for s1 in (-1.0, 1.0):
            c0 = s1 * axes[i]
            for j in range(3):
                if j == i:
                    continue
                for s2 in (-1.0, 1.0):
                    c1 = s2 * axes[j]
                    c2 = np.cross(c0, c1)
                    R = np.stack([c0, c1, c2], axis=1)
                    if np.linalg.det(R) > 0.5:
                        rots.append(R)
    return rots


def _localize_one_object(
    item: dict,
    mesh_path: Path,
    out_dir: Path,
    refiner,
    renderer: BatchMeshRenderer,
    crop_size: int,
    device: torch.device,
    *,
    max_views: int = 7,
    gen_record: dict | None = None,
) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(Path(item["bundle_path"]).read_text())
    inst_id = bundle["instance_id"]
    obb = bundle["obb"]
    amodal_prior = bundle.get("amodal_prior")
    amodal_active = bool(isinstance(amodal_prior, dict) and amodal_prior.get("active") and isinstance(amodal_prior.get("obb"), dict))
    is_amodal_parametric = bool(
        amodal_active and "amodalparametric" in str((gen_record or {}).get("generator") or "").lower()
    )

    if amodal_active:
        init_obb = amodal_prior["obb"]
    else:
        init_obb = obb
    obb_center_mm = np.asarray(init_obb["center"], dtype=np.float64) * 1000.0
    obb_extent_m = np.asarray(init_obb["extent"], dtype=np.float64)
    obb_R = np.asarray(init_obb["rotation"], dtype=np.float64)

    raw_views = bundle["views"]
    unclipped = [v for v in raw_views if not v["clipped"]]
    clipped = [v for v in raw_views if v["clipped"]]
    # Spread azimuth diversity if many views exist
    pool = unclipped if len(unclipped) >= max_views else (unclipped + clipped)
    if len(pool) > max_views:
        # Always keep rank 0 + farthest-azimuth picks
        chosen = [pool[0]]
        rem = pool[1:]
        while len(chosen) < max_views and rem:
            c_az = np.array([c["azim_deg"] for c in chosen])
            best_i = max(range(len(rem)), key=lambda i: float(np.min(np.abs(c_az - rem[i]["azim_deg"]))))
            chosen.append(rem.pop(best_i))
        selected_meta = chosen
    else:
        selected_meta = pool[:max_views]

    views: list[dict] = []
    for vm in selected_meta:
        rgb_path = Path(vm["rgb_path"])
        if not rgb_path.is_absolute():
            rgb_path = REPO_ROOT / rgb_path
        mask_path = Path(vm["mask_path"])
        if not mask_path.is_absolute():
            mask_path = REPO_ROOT / mask_path
        depth_path = vm.get("depth_path")
        if depth_path and not Path(depth_path).is_absolute():
            depth_path = str(REPO_ROOT / depth_path)
        rgb = cv2.cvtColor(cv2.imread(str(rgb_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        depth_mm = _load_depth_mm_resized(depth_path, vm.get("depth_scale", 1000.0), rgb.shape[:2])
        T_cw_mm = np.asarray(vm["T_cw"], dtype=np.float64).copy()
        T_cw_mm[:3, 3] *= 1000.0
        views.append(
            {
                **vm,
                "rgb": rgb,
                "mask": mask,
                "depth_mm": depth_mm,
                "K": np.asarray(vm["K"], dtype=np.float64),
                "T_cw_mm": T_cw_mm,
            }
        )

    stage2_pts_mm = None
    s2_ply = item.get("stage2_ply")
    if s2_ply and Path(s2_ply).is_file():
        pc = trimesh.load(str(s2_ply), process=False)
        stage2_pts_mm = np.asarray(pc.vertices, dtype=np.float64) * 1000.0

    raw_mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    mesh_mm, init_scale = _compute_initial_metric_mesh_mm(raw_mesh, obb_extent_m)
    mesh_asset_raw = load_mesh_asset(mesh_mm, device)
    pre_views = _precompute_crop_masks(views, device, crop_size=160, include_clipped_views=amodal_active)

    # Step 1-5: Special fast wall-anchored path for AmodalParametric built-in architectural fixtures
    # (already synthesized to the exact Stage 5a+Qwen4 wall-alcove dimensions & open-face orientation!)
    if is_amodal_parametric:
        is_upright_mode = True
        picked_flip = "amodal_wall_locked"
        R_open = _rotation_from_open_normal(amodal_prior.get("open_face_world_normal")) if amodal_prior.get("open_face_world_normal") else None
        if R_open is None:
            theta_m = float(amodal_prior.get("manhattan_yaw_rad", 0.0))
            R_up = _upright_basis_y_to_z()
            cand_R_list = [Rotation.from_euler("z", float(theta_m + k * np.pi / 2.0), degrees=False).as_matrix() @ R_up for k in range(4)]
            comb, _, _ = _score_batch_silhouette_and_chamfer(
                renderer, mesh_asset_raw, np.asarray(mesh_mm.vertices, dtype=np.float64),
                stage2_pts_mm, pre_views, cand_R_list, obb_center_mm, device, crop_size=160,
            )
            R_open = cand_R_list[int(np.argmax(comb))]

        # Tight sub-pixel polish around wall-anchored amodal pose (0-deg roll/pitch so built-in fixtures sit level on floor!)
        R_fin, t_fin_mm, total_scales, final_iou, per_view_iou = _polish_pose_and_scale_multiview(
            renderer, mesh_mm, R_open, obb_center_mm, pre_views, stage2_pts_mm, device,
            crop_size=160, max_rot_rad=0.04, max_trans_mm=35.0, max_log_scale=0.05,
            aniso_reg=0.25, scale_prior_reg=0.40, lock_horizontal_tilt=True,
            maxfev=160, tag=f"{inst_id}:amodal_fin",
        )
        m6d_p1_score, m6d_p2_score = 0.0, 0.0
        mv_views = views[:5]
    else:
        # Step 1: Gravity-upright 360-deg yaw sweep (36 poses + Manhattan-aligned candidates if amodal)
        R_up = _upright_basis_y_to_z()
        yaws_deg = list(np.arange(0.0, 360.0, 10.0))
        if amodal_active:
            th_deg = float(np.degrees(float(amodal_prior.get("manhattan_yaw_rad", 0.0))))
            yaws_deg.extend([(th_deg + k * 90.0) % 360.0 for k in range(4)])
        cand_R_list = [Rotation.from_euler("z", float(y), degrees=True).as_matrix() @ R_up for y in yaws_deg]
        comb, m_iou, m_chamf = _score_batch_silhouette_and_chamfer(
            renderer, mesh_asset_raw, np.asarray(mesh_mm.vertices, dtype=np.float64),
            stage2_pts_mm, pre_views, cand_R_list, obb_center_mm, device, crop_size=160,
        )
        best_idx = int(np.argmax(comb))
        R_coarse = cand_R_list[best_idx]
        best_init_iou = float(m_iou[best_idx])
        is_upright_mode = True

        # Fallback for flat/wall-mounted/rotated-canonical objects (e.g. bottle, bowl, stove, painting).
        # Never tip gravity-upright floor furniture (desks, tables, chairs, beds, cabinets, bathtubs) 90 deg sideways!
        cat_l = str(bundle.get("category", "")).strip().lower()
        is_upright_cat = (cat_l in UPRIGHT_LOCKED_CATEGORIES) or any(
            k in cat_l for k in ("cabinet", "vanity", "wardrobe", "washer", "refrigerator", "bathtub")
        )
        if best_init_iou < 0.72 and (not amodal_active) and (not is_upright_cat):
            oct_cands = [obb_R @ R_oct for R_oct in _octahedral_rotations()]
            c_oct, iou_oct, _ = _score_batch_silhouette_and_chamfer(
                renderer, mesh_asset_raw, np.asarray(mesh_mm.vertices, dtype=np.float64),
                stage2_pts_mm, pre_views, oct_cands, obb_center_mm, device, crop_size=160,
            )
            best_o = int(np.argmax(c_oct))
            if float(iou_oct[best_o]) > best_init_iou + 0.03:
                R_coarse = oct_cands[best_o]
                best_init_iou = float(iou_oct[best_o])
                is_upright_mode = False

        # Step 2: Pre-Metric6D multi-view scale + pose calibration (tighter anchor when amodal_prior is active!)
        lock_tilt = is_upright_cat and is_upright_mode
        max_t_pre = 150.0 if amodal_active else float(np.clip(0.35 * float(np.max(obb_extent_m)) * 1000.0, 160.0, 650.0))
        max_ls_pre = 0.14 if amodal_active else 0.35
        sp_reg_pre = 0.25 if amodal_active else 0.015
        R_cal, t_cal_mm, scales_cal, iou_cal, _ = _polish_pose_and_scale_multiview(
            renderer, mesh_mm, R_coarse, obb_center_mm, pre_views, stage2_pts_mm, device,
            crop_size=160, max_rot_rad=0.22 if amodal_active else 0.35, max_trans_mm=max_t_pre,
            max_log_scale=max_ls_pre, aniso_reg=0.16 if amodal_active else 0.07,
            scale_prior_reg=sp_reg_pre, lock_horizontal_tilt=lock_tilt, maxfev=280, tag=f"{inst_id}:pre",
        )
        mesh_cal_mm = mesh_mm.copy()
        mesh_cal_mm.vertices = np.asarray(mesh_cal_mm.vertices, dtype=np.float64) * scales_cal[None, :]
        mesh_asset_cal = load_mesh_asset(mesh_cal_mm, device)

        # Step 3: Metric6D Pass 1 (untextured CAD with 6-ch RenderGeom + RGB-D QueryGeom, 0 vs 180 flip)
        mv_views = [v for v in views if not v["clipped"]][:5]
        if len(mv_views) < 2:
            mv_views = views[:5]
        views_rgb = [v["rgb"] for v in mv_views]
        views_K = [v["K"] for v in mv_views]
        views_T_cw = [v["T_cw_mm"] for v in mv_views]
        views_depth = [v["depth_mm"] for v in mv_views] if all(v["depth_mm"] is not None for v in mv_views) else None
        views_bboxes = [np.asarray(v["xyxy"], dtype=np.float64) for v in mv_views]

        Rz180 = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
        R_flip = (Rz180 @ R_cal) if is_upright_mode else (R_cal @ np.diag([-1.0, 1.0, -1.0]))

        res1_0 = refine_object_multiview(
            refiner, renderer, mesh_asset_cal, views_rgb, views_K, views_T_cw,
            [(R_cal, t_cal_mm.copy())],
            views_bboxes=views_bboxes, num_iters=2, crop_size=crop_size, pad_scale=1.35,
            post_pnp_rescore=True, batch_views=True, views_depth=views_depth, ref_mode=1,
        )
        res1_180 = refine_object_multiview(
            refiner, renderer, mesh_asset_cal, views_rgb, views_K, views_T_cw,
            [(R_flip, t_cal_mm.copy())],
            views_bboxes=views_bboxes, num_iters=2, crop_size=crop_size, pad_scale=1.35,
            post_pnp_rescore=True, batch_views=True, views_depth=views_depth, ref_mode=1,
        )
        if res1_180.best_score > res1_0.best_score:
            R_win, res1, picked_flip = R_flip, res1_180, "180-deg"
        else:
            R_win, res1, picked_flip = R_cal, res1_0, "0-deg"

        R_p1 = np.asarray(res1.best_R, dtype=np.float64)
        t_p1 = np.asarray(res1.best_t, dtype=np.float64)
        up_thresh = 0.96 if lock_tilt else 0.90
        up_ok = (not is_upright_mode) or (float((R_p1 @ np.array([0.0, 1.0, 0.0]))[2]) > up_thresh)
        amodal_jump_ok = (not amodal_active) or (float(np.linalg.norm(t_p1 - obb_center_mm)) <= 220.0)
        _, iou_p1, _ = _score_batch_silhouette_and_chamfer(
            renderer, mesh_asset_cal, np.asarray(mesh_cal_mm.vertices, dtype=np.float64),
            stage2_pts_mm, pre_views, [R_p1], t_p1, device, crop_size=160,
        )
        if up_ok and amodal_jump_ok and float(iou_p1[0]) >= iou_cal - 0.05:
            R_mid, t_mid = R_p1, t_p1
        else:
            R_mid, t_mid = R_win, t_cal_mm.copy()

        # Step 4: Multi-view real RGB baking + Metric6D Pass 2 (textured mesh)
        mesh_tex_mm = _bake_multiview_vertex_colors(mesh_cal_mm, R_mid, t_mid, views)
        mesh_asset_tex = load_mesh_asset(mesh_tex_mm, device)
        seeds_p2 = [
            (Rotation.from_euler("z", float(dy), degrees=True).as_matrix() @ R_mid, t_mid.copy())
            for dy in (0.0, -5.0, 5.0)
        ]
        res2 = refine_object_multiview(
            refiner, renderer, mesh_asset_tex, views_rgb, views_K, views_T_cw,
            seeds_p2, views_bboxes=views_bboxes, num_iters=2, prune_ratio=0.5,
            crop_size=crop_size, pad_scale=1.35, post_pnp_rescore=True,
            batch_views=True, dedup_pnp=True, views_depth=views_depth, ref_mode=0,
        )
        R_p2 = np.asarray(res2.best_R, dtype=np.float64)
        t_p2 = np.asarray(res2.best_t, dtype=np.float64)
        up_ok2 = (not is_upright_mode) or (float((R_p2 @ np.array([0.0, 1.0, 0.0]))[2]) > (0.96 if lock_tilt else 0.92))
        amodal_jump_ok2 = (not amodal_active) or (float(np.linalg.norm(t_p2 - obb_center_mm)) <= 220.0)
        _, iou_p2, _ = _score_batch_silhouette_and_chamfer(
            renderer, mesh_asset_tex, np.asarray(mesh_tex_mm.vertices, dtype=np.float64),
            stage2_pts_mm, pre_views, [R_p2], t_p2, device, crop_size=160,
        )
        if up_ok2 and amodal_jump_ok2 and float(iou_p2[0]) >= iou_cal - 0.03:
            R_cur, t_cur = R_p2, t_p2
        else:
            R_cur, t_cur = R_mid, t_mid

        # Step 5: Final sub-pixel multi-view silhouette + RGB-D polish
        R_fin, t_fin_mm, scales_fine, final_iou, per_view_iou = _polish_pose_and_scale_multiview(
            renderer, mesh_tex_mm, R_cur, t_cur, pre_views, stage2_pts_mm, device,
            crop_size=160, max_rot_rad=0.14, max_trans_mm=50.0,
            max_log_scale=0.08 if amodal_active else 0.12,
            aniso_reg=0.18 if amodal_active else 0.10,
            scale_prior_reg=0.25 if amodal_active else 0.015,
            lock_horizontal_tilt=lock_tilt,
            maxfev=200, tag=f"{inst_id}:fin",
        )
        total_scales = scales_cal * scales_fine
        m6d_p1_score = float(res1.best_score)
        m6d_p2_score = float(res2.best_score)

    canonical_mm = mesh_mm.copy()
    canonical_mm.vertices = np.asarray(canonical_mm.vertices, dtype=np.float64) * total_scales[None, :]
    canonical_mm = _bake_multiview_vertex_colors(canonical_mm, R_fin, t_fin_mm, views)

    canonical_m = canonical_mm.copy()
    canonical_m.apply_scale(0.001)
    canonical_glb = out_dir / f"{inst_id}_canonical.glb"
    canonical_m.export(str(canonical_glb))

    T_world_obj_m = np.eye(4, dtype=np.float64)
    T_world_obj_m[:3, :3] = R_fin
    T_world_obj_m[:3, 3] = t_fin_mm / 1000.0

    world_m = canonical_m.copy()
    world_m.apply_transform(T_world_obj_m)
    world_glb = out_dir / f"{inst_id}_world.glb"
    world_m.export(str(world_glb))

    final_asset_mm = load_mesh_asset(canonical_mm, device)
    occ_iou_fin, raw_iou_fin, per_view_occ = _eval_raw_and_occ_mv_iou(
        renderer, final_asset_mm, R_fin, t_fin_mm, pre_views, device, crop_size=160
    )
    final_iou = float(occ_iou_fin)
    per_view_iou = per_view_occ

    # Measure one-way Stage 2 RGB-D surface contact ratio (proves complete amodal mesh explains observed corner!)
    s2_inlier_10cm = None
    if stage2_pts_mm is not None and len(stage2_pts_mm) >= 10:
        w_verts_mm = np.asarray(world_m.vertices, dtype=np.float64) * 1000.0
        if len(w_verts_mm) >= 8:
            d_s2, _ = cKDTree(w_verts_mm).query(stage2_pts_mm, k=1)
            s2_inlier_10cm = round(float(np.mean(d_s2 <= 100.0)), 4)

    amodal_drift_m = round(float(np.linalg.norm(t_fin_mm - obb_center_mm)) / 1000.0, 4) if amodal_active else None

    verify_jpg = out_dir / f"{inst_id}_reproj_verify.jpg"
    _render_verification_sheet(
        renderer, final_asset_mm, R_fin, t_fin_mm, mv_views[:3], verify_jpg, None, device=device
    )

    meta = {
        "instance_id": inst_id,
        "category": bundle.get("category", ""),
        "input_mesh": str(mesh_path),
        "canonical_mesh_glb": str(canonical_glb),
        "world_mesh_glb": str(world_glb),
        "verify_sheet_jpg": str(verify_jpg),
        "T_world_obj_m": T_world_obj_m.tolist(),
        "extents_m": [float(x) for x in canonical_m.extents],
        "scales_applied": [float(x) for x in total_scales],
        "init_scale_mm_per_unit": float(init_scale),
        "upright_mode": bool(is_upright_mode),
        "picked_upright_flip": picked_flip,
        "metric6d_pass1_score": m6d_p1_score,
        "metric6d_pass2_score": m6d_p2_score,
        "final_multiview_mask_iou": float(final_iou),
        "raw_multiview_mask_iou": float(raw_iou_fin),
        "stage2_inlier_ratio_10cm": s2_inlier_10cm,
        "amodal_prior_used": bool(amodal_active),
        "amodal_center_drift_m": amodal_drift_m,
        "per_view_iou": {str(k): round(float(v), 4) for k, v in per_view_iou.items()},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "pose_result.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch Metric6D localization across GPU shards.")
    parser.add_argument("--manifest", type=Path, default=Path("result/stage4_42446540/manifest.json"))
    parser.add_argument("--meshes-dir", type=Path, default=Path("result/stage4_42446540/generated_meshes"))
    parser.add_argument("--out-root", type=Path, default=Path("result/stage4_42446540/localized"))
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=THREEPT_ROOT / "result" / "metric6d_omni_hplus_export" / "Metric6D-Omni-HPlus-Soup.pt",
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-views", type=int, default=7)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())["objects"]
    todo = [
        m for i, m in enumerate(manifest)
        if (i % args.num_shards == args.shard_idx)
        and (args.meshes_dir / f"{m['instance_id']}.glb").is_file()
        and not (args.out_root / m["instance_id"] / "pose_result.json").is_file()
    ]
    print(f"[loc shard {args.shard_idx}/{args.num_shards}] {len(todo)} objects to localize.", flush=True)
    if not todo:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    refiner, cfg = load_refiner_checkpoint(args.ckpt, device=device, dtype=torch.bfloat16)
    crop_size = int(cfg.get("crop_size", 320))
    renderer = BatchMeshRenderer(device=device)
    print(f"[loc shard {args.shard_idx}] Loaded Metric6D-Omni-HPlus-Soup in {time.perf_counter() - t0:.1f}s.", flush=True)

    gen_meta_all: dict = {}
    gen_meta_p = args.meshes_dir / "gen_metadata.json"
    if gen_meta_p.is_file():
        try:
            gen_meta_all = json.loads(gen_meta_p.read_text(encoding="utf-8"))
        except Exception:
            pass

    for k, item in enumerate(todo):
        inst_id = item["instance_id"]
        mesh_path = args.meshes_dir / f"{inst_id}.glb"
        out_dir = args.out_root / inst_id
        try:
            meta = _localize_one_object(
                item,
                mesh_path,
                out_dir,
                refiner,
                renderer,
                crop_size,
                device,
                max_views=args.max_views,
                gen_record=gen_meta_all.get(inst_id),
            )
            am_tag = " [AMODAL]" if meta.get("amodal_prior_used") else ""
            print(
                f"[loc shard {args.shard_idx}] ({k+1}/{len(todo)}) {inst_id}{am_tag}: "
                f"IoU={meta['final_multiview_mask_iou']:.3f} (raw={meta.get('raw_multiview_mask_iou', 0.0):.3f}) "
                f"ext={np.round(meta['extents_m'], 2).tolist()}m "
                f"m6d=({meta['metric6d_pass1_score']:.2f},{meta['metric6d_pass2_score']:.2f}) ({meta['elapsed_s']}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[loc shard {args.shard_idx}] ERROR on {inst_id}: {exc}", flush=True)
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
