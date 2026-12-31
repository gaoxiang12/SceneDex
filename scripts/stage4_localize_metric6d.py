#!/usr/bin/env python3
"""Stage 4: Multi-view 6DoF + metric scale localization of generated canonical 3D meshes via Metric6D.

Pipeline per object:
  1. Gravity-upright canonical initialization (+Y_mesh -> +Z_world) matching Stage 2 OBB scale & center.
  2. Dense upright-yaw + geometry/silhouette screening (24 yaws x 360 deg, evaluating multi-view SAM 3
     mask IoU via nvdiffrast + Stage 2 RGB-D surface chamfer).
  3. Pre-Metric6D metric scale & aspect calibration across all unclipped multi-view SAM 3 masks + RGB-D
     (eliminates PnP depth-scale coupling when a single-view generator slightly underestimates hidden depth).
  4. Pass 1 Metric6D-Omni-HPlus-Soup (`refine_object_multiview`, RGB-D QueryGeom + RenderGeom) over the
     upright + 180-deg-flipped modes to lock exact front-face geometry (handle/dial/slots) & 6DoF pose.
  5. Multi-view real RGB vertex-color baking onto the complete watertight 3D mesh, followed by Pass 2
     textured Metric6D + 7-DoF Sim(3) RGB-D check + final tight multi-view silhouette/depth polish.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
THREEPT_ROOT = REPO_ROOT.parent / "3pt"
if str(THREEPT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(THREEPT_ROOT / "src"))

from threept.demo.tracker import load_refiner_checkpoint
from threept.objgen.object_generation import geodesic_angle_deg
from threept.refiner.matching import _image, _project_box, refine_object_multiview
from threept.refiner.sim3 import solve_sim3_rgbd_ransac
from threept.renderer import BatchMeshRenderer, MeshAsset, compute_crop_intrinsics, load_mesh_asset


def _upright_basis_y_to_z() -> np.ndarray:
    """Rotation mapping Hunyuan3D canonical +Y (up) -> World +Z (up), keeping det=+1."""
    # col0 (X_obj -> X_w): [1, 0, 0]
    # col1 (Y_obj -> Z_w): [0, 0, 1]
    # col2 (Z_obj -> -Y_w): [0, -1, 0]  (det = +1)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )


def _load_depth_mm_resized(depth_path: str | None, depth_scale: float, target_hw: tuple[int, int]) -> np.ndarray | None:
    if not depth_path or not Path(depth_path).is_file():
        return None
    raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    d_mm = raw.astype(np.float32) * (1000.0 / float(depth_scale))
    h, w = target_hw
    if d_mm.shape[:2] != (h, w):
        d_mm = cv2.resize(d_mm, (w, h), interpolation=cv2.INTER_NEAREST)
    return d_mm


def _compute_initial_metric_mesh_mm(
    raw_mesh: trimesh.Trimesh,
    obb_extent_m: np.ndarray,
) -> tuple[trimesh.Trimesh, float]:
    """Center canonical mesh and scale isotropically to mm using max-extent + 3D diagonal (never divides by skinny axes)."""
    mesh = raw_mesh.copy()
    bounds = mesh.bounds
    mesh.apply_translation(-0.5 * (bounds[0] + bounds[1]))
    ext_m = np.asarray(mesh.extents, dtype=np.float64)
    obb_mm = np.asarray(obb_extent_m, dtype=np.float64) * 1000.0
    r_max = float(np.max(obb_mm)) / max(float(np.max(ext_m)), 1e-6)
    r_diag = float(np.linalg.norm(obb_mm)) / max(float(np.linalg.norm(ext_m)), 1e-6)
    init_scale = float(0.55 * r_max + 0.45 * r_diag)
    mesh.apply_scale(init_scale)
    return mesh, init_scale


def _precompute_crop_masks(
    views: list[dict],
    device: torch.device,
    crop_size: int = 192,
    *,
    include_clipped_views: bool = False,
) -> list[dict]:
    """Precompute cropped SAM 3 masks + RGB-D occlusion depth maps + in-frame masks & azimuth-balanced weights."""
    pre = []
    unclipped = [v for v in views if not v["clipped"]]
    use_views = views if (include_clipped_views or len(unclipped) < 2) else unclipped
    # Azimuth-balanced weighting so side-3/4 views (e.g. az=85) have strong voice alongside front views (az=128)!
    azims = np.array([v["azim_deg"] for v in use_views], dtype=np.float64)
    for i, v in enumerate(use_views):
        T_cw = torch.as_tensor(v["T_cw_mm"], dtype=torch.float32, device=device)
        K_full = torch.as_tensor(v["K"], dtype=torch.float32, device=device)
        box = torch.tensor(v["xyxy"], dtype=torch.float32, device=device)
        K_crop, crop_xyxy = compute_crop_intrinsics(K_full, box, crop_size, pad_scale=1.55)
        cx0, cy0, cx1, cy1 = [float(x) for x in crop_xyxy.cpu().tolist()]
        xs = cx0 + (np.arange(crop_size) + 0.5) * ((cx1 - cx0) / crop_size)
        ys = cy0 + (np.arange(crop_size) + 0.5) * ((cy1 - cy0) / crop_size)
        gx, gy = np.meshgrid(xs, ys)
        H_img, W_img = v["mask"].shape[:2]
        in_img_crop = (gx >= 0.0) & (gx <= float(W_img - 1)) & (gy >= 0.0) & (gy <= float(H_img - 1))
        gt_crop = (
            cv2.remap(
                v["mask"].astype(np.float32),
                gx.astype(np.float32),
                gy.astype(np.float32),
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            > 0.5
        )
        depth_crop_t = None
        if v.get("depth_mm") is not None:
            d_crop = cv2.remap(
                np.asarray(v["depth_mm"], dtype=np.float32),
                gx.astype(np.float32),
                gy.astype(np.float32),
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            depth_crop_t = torch.from_numpy(d_crop).to(device=device, dtype=torch.float32)

        # Inverse density in azimuth (views within 12 deg share weight) * sharpness factor
        n_near = float(np.sum(np.abs(azims - azims[i]) < 12.0))
        w_v = (1.0 / max(n_near, 1.0)) * float(np.clip(np.sqrt(v["area"]) / 100.0, 0.5, 2.0))
        if v["clipped"] and not include_clipped_views:
            w_v *= 0.35
        pre.append(
            {
                "frame_idx": v["frame_idx"],
                "azim_deg": v["azim_deg"],
                "T_cw": T_cw,
                "K_crop": K_crop,
                "gt_t": torch.from_numpy(gt_crop).to(device=device),
                "in_img_t": torch.from_numpy(in_img_crop).to(device=device),
                "depth_crop_t": depth_crop_t,
                "weight": w_v,
            }
        )
    w_sum = sum(p["weight"] for p in pre)
    for p in pre:
        p["weight"] /= max(w_sum, 1e-8)
    return pre


def _compute_occlusion_aware_iou_batch(
    pred_m: torch.Tensor,
    pred_depth_mm: torch.Tensor | None,
    gt_t: torch.Tensor,
    in_img_t: torch.Tensor | None,
    depth_crop_t: torch.Tensor | None,
    *,
    occ_margin_mm: float = 80.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(occ_aware_iou, raw_iou)` for a batch `(B, H, W)` of rendered silhouettes.

    Pixels extending outside the camera image frame OR occluded behind a closer real foreground
    surface (`pred_depth_mm > depth_crop_t + occ_margin_mm` outside `gt_t`) are treated as
    don't-care so complete 3D objects are never penalized for real-world foreground occluders
    (e.g., a half-open bathroom door or vanity blocking a full bathtub).
    """
    gt_b = gt_t[None]
    inter_raw = (pred_m & gt_b).flatten(1).sum(1).float()
    union_raw = (pred_m | gt_b).flatten(1).sum(1).float().clamp_min(1.0)
    raw_iou = inter_raw / union_raw

    dont_care = (~in_img_t)[None] if in_img_t is not None else torch.zeros_like(pred_m)
    if depth_crop_t is not None and pred_depth_mm is not None:
        d_obs = depth_crop_t[None]
        fg_occ = (d_obs > 80.0) & (pred_depth_mm > d_obs + float(occ_margin_mm)) & (~gt_b)
        dont_care = dont_care | fg_occ

    vis_pred = pred_m & (~dont_care)
    inter_occ = (vis_pred & gt_b).flatten(1).sum(1).float()
    union_occ = (vis_pred | gt_b).flatten(1).sum(1).float().clamp_min(1.0)
    occ_iou = inter_occ / union_occ
    return occ_iou, raw_iou


def _score_batch_silhouette_and_chamfer(
    renderer: BatchMeshRenderer,
    mesh_asset: MeshAsset,
    mesh_verts_mm: np.ndarray,
    stage2_pts_mm: np.ndarray | None,
    pre_views: list[dict],
    R_world_list: list[np.ndarray],
    t_world_mm: np.ndarray,
    device: torch.device,
    crop_size: int = 192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(R_world_list)
    R_w = torch.as_tensor(np.stack(R_world_list, axis=0), dtype=torch.float32, device=device)
    t_w = torch.as_tensor(np.broadcast_to(t_world_mm, (n, 3)).copy(), dtype=torch.float32, device=device)

    ious = np.zeros(n, dtype=np.float64)
    for pv in pre_views:
        R_c = pv["T_cw"][:3, :3][None] @ R_w
        t_c = t_w @ pv["T_cw"][:3, :3].T + pv["T_cw"][:3, 3][None]
        K_b = pv["K_crop"][None].expand(n, 3, 3)
        buf = renderer.render_batch(mesh_asset, R_c, t_c, K_b, crop_size)
        pred_m = buf["mask"][:, 0] > 0.5
        pred_d = buf["depth"][:, 0] if "depth" in buf else None
        occ_iou, _ = _compute_occlusion_aware_iou_batch(
            pred_m, pred_d, pv["gt_t"], pv.get("in_img_t"), pv.get("depth_crop_t")
        )
        ious += pv["weight"] * occ_iou.cpu().numpy()

    chamfer_mm = np.zeros(n, dtype=np.float64)
    if stage2_pts_mm is not None and len(stage2_pts_mm) >= 20:
        sub_s2 = stage2_pts_mm
        if len(sub_s2) > 700:
            sub_s2 = sub_s2[np.linspace(0, len(sub_s2) - 1, 700, dtype=int)]
        sub_m = mesh_verts_mm
        if len(sub_m) > 2500:
            sub_m = sub_m[np.linspace(0, len(sub_m) - 1, 2500, dtype=int)]
        for k, R in enumerate(R_world_list):
            mw = sub_m @ R.T + t_world_mm[None, :]
            d, _ = cKDTree(mw).query(sub_s2, k=1)
            chamfer_mm[k] = float(np.median(d))

    comb = ious - 0.003 * chamfer_mm
    return comb, ious, chamfer_mm


def _bake_multiview_vertex_colors(
    mesh_mm: trimesh.Trimesh,
    R_wo: np.ndarray,
    t_wo_mm: np.ndarray,
    views: list[dict],
) -> trimesh.Trimesh:
    """Project real multi-view RGB images onto the 3D mesh vertices using SAM 3 masks & view-normal weights."""
    verts_obj = np.asarray(mesh_mm.vertices, dtype=np.float64)
    norms_obj = np.asarray(mesh_mm.vertex_normals, dtype=np.float64)
    verts_w = verts_obj @ R_wo.T + t_wo_mm[None, :]
    norms_w = norms_obj @ R_wo.T

    n_v = len(verts_obj)
    color_acc = np.zeros((n_v, 3), dtype=np.float64)
    weight_acc = np.zeros(n_v, dtype=np.float64)

    for v in views:
        T_cw = v["T_cw_mm"]
        K = v["K"]
        rgb = v["rgb"].astype(np.float64)
        mask = v["mask"] > 0
        H, W = rgb.shape[:2]

        vc = verts_w @ T_cw[:3, :3].T + T_cw[:3, 3][None, :]
        nc = norms_w @ T_cw[:3, :3].T
        z = vc[:, 2]
        valid = z > 100.0
        if not np.any(valid):
            continue
        vdir = -vc / np.maximum(np.linalg.norm(vc, axis=1, keepdims=True), 1e-6)
        cos_ang = np.sum(nc * vdir, axis=1)
        valid &= cos_ang > 0.16

        u = K[0, 0] * (vc[:, 0] / np.maximum(z, 1e-6)) + K[0, 2]
        vv = K[1, 1] * (vc[:, 1] / np.maximum(z, 1e-6)) + K[1, 2]
        valid &= (u >= 1.0) & (u < W - 2.0) & (vv >= 1.0) & (vv < H - 2.0)

        idx = np.nonzero(valid)[0]
        if len(idx) == 0:
            continue
        ui = np.rint(u[idx]).astype(np.int32)
        vi = np.rint(vv[idx]).astype(np.int32)

        zbuf = np.full((H, W), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (vi, ui), z[idx])
        zbuf_min = cv2.erode(zbuf.astype(np.float32), np.ones((5, 5), np.uint8))
        front_vis = (z[idx] <= zbuf_min[vi, ui] + 35.0) & mask[vi, ui]
        idx_f = idx[front_vis]
        if len(idx_f) == 0:
            continue

        u_f = u[idx_f]
        v_f = vv[idx_f]
        u0 = np.floor(u_f).astype(np.int32)
        v0 = np.floor(v_f).astype(np.int32)
        du = (u_f - u0)[:, None]
        dv = (v_f - v0)[:, None]
        sampled = (
            (1 - du) * (1 - dv) * rgb[v0, u0]
            + du * (1 - dv) * rgb[v0, u0 + 1]
            + (1 - du) * dv * rgb[v0 + 1, u0]
            + du * dv * rgb[v0 + 1, u0 + 1]
        )
        w_view = (cos_ang[idx_f] ** 2) * (1.0 if not v["clipped"] else 0.5) * (1e6 / (z[idx_f] ** 2))
        color_acc[idx_f] += sampled * w_view[:, None]
        weight_acc[idx_f] += w_view

    observed = weight_acc > 1e-6
    colors = np.zeros((n_v, 4), dtype=np.uint8)
    colors[:, 3] = 255
    has_rich_base = (
        getattr(mesh_mm.visual, "vertex_colors", None) is not None
        and len(mesh_mm.visual.vertex_colors) == n_v
        and float(np.std(np.asarray(mesh_mm.visual.vertex_colors)[:, :3].astype(np.float32))) > 10.0
    )
    if np.any(observed):
        obs_rgb = np.clip(color_acc[observed] / weight_acc[observed, None], 0, 255)
        colors[observed, :3] = obs_rgb.astype(np.uint8)
        if has_rich_base:
            base_c = np.asarray(mesh_mm.visual.vertex_colors, dtype=np.uint8)[:, :3]
            colors[~observed, :3] = base_c[~observed]
        else:
            fill_rgb = np.percentile(obs_rgb, 35, axis=0).astype(np.uint8)
            colors[~observed, :3] = fill_rgb
    elif has_rich_base:
        colors[:, :3] = np.asarray(mesh_mm.visual.vertex_colors, dtype=np.uint8)[:, :3]
    else:
        colors[:, :3] = 160

    return trimesh.Trimesh(
        vertices=mesh_mm.vertices.copy(),
        faces=mesh_mm.faces.copy(),
        vertex_colors=colors,
        process=False,
    )


def _polish_pose_and_scale_multiview(
    renderer: BatchMeshRenderer,
    base_mesh_mm: trimesh.Trimesh,
    R_init: np.ndarray,
    t_init_mm: np.ndarray,
    pre_views: list[dict],
    stage2_pts_mm: np.ndarray | None,
    device: torch.device,
    *,
    crop_size: int = 192,
    max_rot_rad: float = 0.25,
    max_trans_mm: float = 120.0,
    max_log_scale: float = 0.35,
    aniso_reg: float = 0.08,
    scale_prior_reg: float = 0.015,
    lock_horizontal_tilt: bool = False,
    maxfev: int = 340,
    tag: str = "polish",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict[int, float]]:
    """Optimize 6DoF (R, t) + gently regularized (sx, sy, sz) against azimuth-balanced MV SAM 3 masks + RGB-D."""
    base_verts = np.asarray(base_mesh_mm.vertices, dtype=np.float32)
    base_faces = np.asarray(base_mesh_mm.faces, dtype=np.int32)
    base_norms = np.asarray(base_mesh_mm.vertex_normals, dtype=np.float32)
    base_vcol = (
        np.asarray(base_mesh_mm.visual.vertex_colors, dtype=np.uint8)[:, :3]
        if getattr(base_mesh_mm.visual, "vertex_colors", None) is not None
        else np.full((len(base_verts), 3), 180, dtype=np.uint8)
    )
    verts_t = torch.from_numpy(base_verts).to(device=device)
    faces_t = torch.from_numpy(base_faces).to(device=device)
    norms_t = torch.from_numpy(base_norms).to(device=device)
    vcol_t = torch.from_numpy(base_vcol.astype(np.float32) / 255.0).to(device=device)

    sub_s2 = None
    if stage2_pts_mm is not None and len(stage2_pts_mm) >= 20:
        sub_s2 = stage2_pts_mm
        if len(sub_s2) > 600:
            sub_s2 = sub_s2[np.linspace(0, len(sub_s2) - 1, 600, dtype=int)]
    sub_m_idx = np.linspace(0, len(base_verts) - 1, min(2000, len(base_verts)), dtype=int)
    base_verts_sub = base_verts[sub_m_idx].astype(np.float64)

    def _eval(params: np.ndarray) -> tuple[float, float, dict[int, float]]:
        # Small tilt around horizontal X/Y + free yaw around world Z
        dR = Rotation.from_euler("xyz", [params[0], params[1], params[2]], degrees=False).as_matrix()
        R = dR @ R_init
        t = t_init_mm + params[3:6]
        scales = np.exp(np.clip(params[6:9], -max_log_scale, max_log_scale))

        sc_t = torch.as_tensor(scales, dtype=torch.float32, device=device)
        v_scaled = verts_t * sc_t[None, :]
        n_scaled = norms_t / sc_t[None, :]
        n_scaled = n_scaled / torch.linalg.norm(n_scaled, dim=-1, keepdim=True).clamp_min(1e-6)
        diam = float(torch.linalg.norm(v_scaled.amax(0) - v_scaled.amin(0)).item())
        asset = MeshAsset(
            vertices=v_scaled,
            faces=faces_t,
            vertex_normals=n_scaled,
            vertex_colors=vcol_t,
            diameter=diam,
        )
        R_t = torch.as_tensor(R, dtype=torch.float32, device=device)[None]
        t_t = torch.as_tensor(t, dtype=torch.float32, device=device)[None]

        iou_w = 0.0
        per_view: dict[int, float] = {}
        for pv in pre_views:
            R_c = pv["T_cw"][:3, :3][None] @ R_t
            t_c = t_t @ pv["T_cw"][:3, :3].T + pv["T_cw"][:3, 3][None]
            buf = renderer.render_batch(asset, R_c, t_c, pv["K_crop"][None], crop_size)
            pred_m = buf["mask"][:, 0] > 0.5
            pred_d = buf["depth"][:, 0] if "depth" in buf else None
            occ_iou, _ = _compute_occlusion_aware_iou_batch(
                pred_m, pred_d, pv["gt_t"], pv.get("in_img_t"), pv.get("depth_crop_t")
            )
            viou = float(occ_iou[0].item())
            iou_w += pv["weight"] * viou
            per_view[pv["frame_idx"]] = viou

        depth_pen = 0.0
        if sub_s2 is not None:
            mw = (base_verts_sub * scales[None, :]) @ R.T + t[None, :]
            dists, _ = cKDTree(mw).query(sub_s2, k=1)
            med_d = float(np.median(dists))
            depth_pen = 0.0010 * max(0.0, med_d - 10.0)

        # Keep tabletop/floor object upright (gentle penalty on world roll/pitch tilt) + scale reg
        tilt_reg = 0.15 * float(params[0] ** 2 + params[1] ** 2)
        log_s = params[6:9]
        scale_reg = aniso_reg * float(np.var(log_s)) + float(scale_prior_reg) * float(np.mean(log_s ** 2))

        loss = (1.0 - iou_w) + depth_pen + tilt_reg + scale_reg
        return loss, iou_w, per_view

    x0 = np.zeros(9, dtype=np.float64)
    loss0, iou0, pv0 = _eval(x0)

    tilt_lim = 0.0 if lock_horizontal_tilt else min(0.14, max_rot_rad)  # ~8 deg max pitch/roll around gravity-upright
    bounds = [
        (-tilt_lim, tilt_lim),
        (-tilt_lim, tilt_lim),
        (-max_rot_rad, max_rot_rad),
        (-max_trans_mm, max_trans_mm),
        (-max_trans_mm, max_trans_mm),
        (-max_trans_mm, max_trans_mm),
        (-max_log_scale, max_log_scale),
        (-max_log_scale, max_log_scale),
        (-max_log_scale, max_log_scale),
    ]
    res = minimize(
        lambda p: _eval(p)[0],
        x0,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 4, "maxfev": maxfev, "xtol": 1e-3, "ftol": 1e-4},
    )
    loss1, iou1, pv1 = _eval(res.x)
    if loss1 < loss0:
        p, final_iou, final_pv = res.x, iou1, pv1
    else:
        p, final_iou, final_pv = x0, iou0, pv0

    dR = Rotation.from_euler("xyz", [p[0], p[1], p[2]], degrees=False).as_matrix()
    R_opt = dR @ R_init
    t_opt = t_init_mm + p[3:6]
    scales_opt = np.exp(np.clip(p[6:9], -max_log_scale, max_log_scale))
    print(
        f"  [{tag}] balanced MV mask IoU: {iou0:.4f} -> {final_iou:.4f} | "
        f"per-view={ {k: round(v, 3) for k, v in final_pv.items()} } | "
        f"d_yaw={np.rad2deg(p[2]):+.1f} deg | d_t={np.linalg.norm(p[3:6]):.1f} mm | "
        f"scales={np.round(scales_opt, 3).tolist()}",
        flush=True,
    )
    return R_opt, t_opt, scales_opt, float(final_iou), final_pv


def _render_verification_sheet(
    renderer: BatchMeshRenderer,
    mesh_asset: MeshAsset,
    R_wo: np.ndarray,
    t_wo_mm: np.ndarray,
    views: list[dict],
    out_jpg: Path,
    extra_frame_rgb_K_T: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None,
    device: torch.device = torch.device("cuda"),
) -> None:
    """Render side-by-side verification tiles: crisp triangle-mesh contour + textured mesh blend."""
    render_items = []
    for v in views[:5]:
        render_items.append((f"f{v['frame_idx']} az={v['azim_deg']:.0f}", v["rgb"], v["K"], v["T_cw_mm"], v["mask"]))
    if extra_frame_rgb_K_T is not None:
        fi, rgb, K, T_cw_mm = extra_frame_rgb_K_T
        render_items.insert(0, (f"HELD-OUT f{fi}", rgb, K, T_cw_mm, None))

    tiles = []
    R_t = torch.as_tensor(R_wo, dtype=torch.float32, device=device)[None]
    t_t = torch.as_tensor(t_wo_mm, dtype=torch.float32, device=device)[None]

    for tag, rgb, K, T_cw_mm, gt_mask in render_items[:6]:
        H, W = rgb.shape[:2]
        T_cw = torch.as_tensor(T_cw_mm, dtype=torch.float32, device=device)
        K_t = torch.as_tensor(K, dtype=torch.float32, device=device)
        R_c = T_cw[:3, :3][None] @ R_t
        t_c = t_t @ T_cw[:3, :3].T + T_cw[:3, 3][None]
        side = max(H, W)
        buf = renderer.render_batch(mesh_asset, R_c, t_c, K_t[None], side)
        m = (buf["mask"][0, 0, :H, :W] > 0.5).cpu().numpy().astype(np.uint8)
        ren_rgb = (buf["rgb"][0, :, :H, :W].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        fg = m > 0
        if np.any(fg):
            vis[fg] = (0.76 * vis[fg] + 0.24 * cv2.cvtColor(ren_rgb, cv2.COLOR_RGB2BGR)[fg]).astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, (10, 12, 16), thickness=4, lineType=cv2.LINE_AA)
            cv2.drawContours(vis, cnts, -1, (60, 245, 130), thickness=2, lineType=cv2.LINE_AA)

        iou_txt = ""
        if gt_mask is not None:
            gm = gt_mask > 0
            inter = float(np.logical_and(fg, gm).sum())
            union = float(np.logical_or(fg, gm).sum())
            iou_txt = f" IoU={inter / max(union, 1.0):.3f}"
        ys, xs = np.nonzero(fg)
        if len(xs) > 10:
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            bw, bh = max(80, x1 - x0), max(80, y1 - y0)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            pad = int(max(bw, bh) * 0.85)
            rx0, ry0 = max(0, int(cx - pad)), max(0, int(cy - pad))
            rx1, ry1 = min(W, int(cx + pad)), min(H, int(cy + pad))
            crop = cv2.resize(vis[ry0:ry1, rx0:rx1], (384, 384), interpolation=cv2.INTER_CUBIC)
        else:
            crop = cv2.resize(vis, (384, 384), interpolation=cv2.INTER_AREA)

        cv2.rectangle(crop, (0, 0), (384, 30), (16, 20, 28), -1)
        cv2.putText(crop, f"{tag}{iou_txt}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 250, 245), 1, cv2.LINE_AA)
        tiles.append(crop)

    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * 384, cols * 384, 3), 24, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        sheet[r * 384 : (r + 1) * 384, c * 384 : (c + 1) * 384] = tile
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 94])


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Metric6D multi-view 6DoF + scale localization.")
    parser.add_argument("--mesh", type=Path, required=True, help="Generated canonical .glb mesh.")
    parser.add_argument("--bundle", type=Path, required=True, help="views_bundle.json from Stage 2.")
    parser.add_argument("--stage2-ply", type=Path, default=None, help="Purified Stage 2 RGB-D .ply point cloud.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=THREEPT_ROOT / "result" / "metric6d_omni_hplus_export" / "Metric6D-Omni-HPlus-Soup.pt",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-views", type=int, default=7)
    parser.add_argument("--heldout-frame-idx", type=int, default=2438)
    parser.add_argument("--scene-dir", type=Path, default=REPO_ROOT / "data" / "arkitscenes" / "Validation" / "42446540")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bundle = json.loads(args.bundle.read_text())
    inst_id = bundle["instance_id"]
    obb = bundle["obb"]
    obb_center_mm = np.asarray(obb["center"], dtype=np.float64) * 1000.0
    obb_extent_m = np.asarray(obb["extent"], dtype=np.float64)

    raw_views = bundle["views"]
    unclipped = [v for v in raw_views if not v["clipped"]]
    clipped = [v for v in raw_views if v["clipped"]]
    selected_meta = (unclipped + clipped)[: args.max_views]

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
        T_cw_m = np.asarray(vm["T_cw"], dtype=np.float64)
        T_cw_mm = T_cw_m.copy()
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
    print(
        f"[stage4_metric6d] {inst_id}: loaded {len(views)} views "
        f"(azim={[round(v['azim_deg'], 1) for v in views]})",
        flush=True,
    )

    stage2_pts_mm = None
    if args.stage2_ply is not None and args.stage2_ply.is_file():
        pc = trimesh.load(str(args.stage2_ply), process=False)
        stage2_pts_mm = np.asarray(pc.vertices, dtype=np.float64) * 1000.0

    # Step 1: Load generated mesh & initialize metric scale in mm
    raw_mesh = trimesh.load(str(args.mesh), force="mesh", process=False)
    mesh_mm, init_scale = _compute_initial_metric_mesh_mm(raw_mesh, obb_extent_m)
    print(
        f"[stage4_metric6d] Init metric mesh (scale={init_scale:.1f} mm/unit): "
        f"extents={np.round(mesh_mm.extents, 1).tolist()} mm vs Stage2 OBB={np.round(obb_extent_m*1000, 1).tolist()} mm",
        flush=True,
    )

    renderer = BatchMeshRenderer(device=device)
    mesh_asset_raw = load_mesh_asset(mesh_mm, device)
    pre_views = _precompute_crop_masks(views, device, crop_size=192)

    # Step 2: Gravity-upright 360-deg yaw sweep (every 10 deg -> 36 upright poses!)
    R_up = _upright_basis_y_to_z()
    yaws_deg = np.arange(0.0, 360.0, 10.0)
    cand_R_list = [Rotation.from_euler("z", float(y), degrees=True).as_matrix() @ R_up for y in yaws_deg]
    comb, m_iou, m_chamf = _score_batch_silhouette_and_chamfer(
        renderer,
        mesh_asset_raw,
        np.asarray(mesh_mm.vertices, dtype=np.float64),
        stage2_pts_mm,
        pre_views,
        cand_R_list,
        obb_center_mm,
        device,
    )
    best_yaw_idx = int(np.argmax(comb))
    R_coarse = cand_R_list[best_yaw_idx]
    print(
        f"[stage4_metric6d] Gravity-upright yaw sweep best: yaw={yaws_deg[best_yaw_idx]:.0f} deg | "
        f"balanced MV IoU={m_iou[best_yaw_idx]:.3f} | chamfer={m_chamf[best_yaw_idx]:.1f} mm",
        flush=True,
    )

    # Step 3: Pre-Metric6D metric scale + aspect + pose calibration across ALL views!
    # This recovers true physical depth (e.g. microwave back half hidden from LiDAR) BEFORE MV-PnP!
    R_cal, t_cal_mm, scales_cal, iou_cal, _ = _polish_pose_and_scale_multiview(
        renderer,
        mesh_mm,
        R_coarse,
        obb_center_mm,
        pre_views,
        stage2_pts_mm,
        device,
        max_rot_rad=0.35,
        max_trans_mm=140.0,
        max_log_scale=0.35,
        aniso_reg=0.06,
        maxfev=360,
        tag="pre-scale",
    )
    mesh_cal_mm = mesh_mm.copy()
    mesh_cal_mm.vertices = np.asarray(mesh_cal_mm.vertices, dtype=np.float64) * scales_cal[None, :]
    mesh_asset_cal = load_mesh_asset(mesh_cal_mm, device)
    print(
        f"[stage4_metric6d] Scale-calibrated mesh extents={np.round(mesh_cal_mm.extents, 1).tolist()} mm",
        flush=True,
    )

    # Step 4: Load Metric6D-Omni-HPlus-Soup & resolve front vs back (0 deg vs 180 deg upright!)
    # Notice: for an upright box, yaw and yaw+180 have almost identical silhouette, while Metric6D's
    # 6-ch RenderGeom + DINOv3 directly distinguishes the front handle/dial/slots from the flat back!
    print(f"[stage4_metric6d] Loading Metric6D checkpoint: {args.ckpt.name} ...", flush=True)
    refiner, cfg = load_refiner_checkpoint(args.ckpt, device=device, dtype=torch.bfloat16)
    crop_size = int(cfg.get("crop_size", 320))

    mv_views = [v for v in views if not v["clipped"]][:6]
    if len(mv_views) < 3:
        mv_views = views[:6]
    views_rgb = [v["rgb"] for v in mv_views]
    views_K = [v["K"] for v in mv_views]
    views_T_cw = [v["T_cw_mm"] for v in mv_views]
    views_depth = [v["depth_mm"] for v in mv_views] if all(v["depth_mm"] is not None for v in mv_views) else None
    views_bboxes = [np.asarray(v["xyxy"], dtype=np.float64) for v in mv_views]

    # Test upright yaw and its 180-deg world-Z yaw flip (plus small +/-8 deg yaw jitter)
    Rz180 = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
    seeds_p1 = []
    for base_R in (R_cal, Rz180 @ R_cal):
        for dyaw in (0.0, -8.0, 8.0):
            seeds_p1.append((Rotation.from_euler("z", dyaw, degrees=True).as_matrix() @ base_R, t_cal_mm.copy()))

    # First score yaw=0 vs yaw=180 directly with Metric6D scorer (keeping calibrated t_cal_mm fixed!)
    res1_0 = refine_object_multiview(
        refiner, renderer, mesh_asset_cal, views_rgb, views_K, views_T_cw,
        [(R_cal, t_cal_mm.copy())],
        views_bboxes=views_bboxes, num_iters=2, crop_size=crop_size, pad_scale=1.35,
        post_pnp_rescore=True, batch_views=True, views_depth=views_depth, ref_mode=1,
    )
    res1_180 = refine_object_multiview(
        refiner, renderer, mesh_asset_cal, views_rgb, views_K, views_T_cw,
        [(Rz180 @ R_cal, t_cal_mm.copy())],
        views_bboxes=views_bboxes, num_iters=2, crop_size=crop_size, pad_scale=1.35,
        post_pnp_rescore=True, batch_views=True, views_depth=views_depth, ref_mode=1,
    )
    print(
        f"[stage4_metric6d] Pass 1 upright front-vs-back Metric6D scores: "
        f"0-deg={res1_0.best_score:.3f} (shift={np.linalg.norm(res1_0.best_t - t_cal_mm):.1f}mm) | "
        f"180-deg={res1_180.best_score:.3f} (shift={np.linalg.norm(res1_180.best_t - t_cal_mm):.1f}mm)",
        flush=True,
    )
    # Pick whichever upright hemisphere Metric6D prefers!
    if res1_180.best_score > res1_0.best_score:
        R_upright_win = Rz180 @ R_cal
        res1 = res1_180
        picked_flip = "180-deg"
    else:
        R_upright_win = R_cal
        res1 = res1_0
        picked_flip = "0-deg"

    # Check if Metric6D's refined pose stays upright and improves/preserves MV silhouette IoU
    R_p1 = np.asarray(res1.best_R, dtype=np.float64)
    t_p1 = np.asarray(res1.best_t, dtype=np.float64)
    up_dot = float((R_p1 @ np.array([0.0, 1.0, 0.0]))[2])  # +Y_obj projected onto world +Z
    _, iou_p1, ch_p1 = _score_batch_silhouette_and_chamfer(
        renderer, mesh_asset_cal, np.asarray(mesh_cal_mm.vertices, dtype=np.float64),
        stage2_pts_mm, pre_views, [R_p1], t_p1, device,
    )
    print(
        f"[stage4_metric6d] Pass 1 winner ({picked_flip}): score={res1.best_score:.3f} | "
        f"MV IoU={iou_p1[0]:.3f} (cal={iou_cal:.3f}) | upright_dot={up_dot:.3f} | chamfer={ch_p1[0]:.1f}mm",
        flush=True,
    )
    # Use Metric6D pose if it stays upright & physically tight; otherwise keep upright orientation + calibrated t
    if up_dot > 0.92 and iou_p1[0] >= iou_cal - 0.05:
        R_mid, t_mid = R_p1, t_p1
    else:
        R_mid, t_mid = R_upright_win, t_cal_mm.copy()

    # Step 5: Bake real multi-view RGB vertex colors onto the verified front-facing mesh & run Pass 2 Metric6D!
    mesh_tex_mm = _bake_multiview_vertex_colors(mesh_cal_mm, R_mid, t_mid, views)
    mesh_asset_tex = load_mesh_asset(mesh_tex_mm, device)
    seeds_p2 = [
        (Rotation.from_euler("z", float(dy), degrees=True).as_matrix() @ R_mid, t_mid.copy())
        for dy in (0.0, -5.0, 5.0)
    ]
    res2 = refine_object_multiview(
        refiner, renderer, mesh_asset_tex, views_rgb, views_K, views_T_cw,
        seeds_p2, views_bboxes=views_bboxes, num_iters=3, prune_ratio=0.5,
        crop_size=crop_size, pad_scale=1.35, post_pnp_rescore=True,
        batch_views=True, dedup_pnp=True, views_depth=views_depth, ref_mode=0,
    )
    R_p2, t_p2 = np.asarray(res2.best_R, dtype=np.float64), np.asarray(res2.best_t, dtype=np.float64)
    up_dot2 = float((R_p2 @ np.array([0.0, 1.0, 0.0]))[2])
    _, iou_p2, ch_p2 = _score_batch_silhouette_and_chamfer(
        renderer, mesh_asset_tex, np.asarray(mesh_tex_mm.vertices, dtype=np.float64),
        stage2_pts_mm, pre_views, [R_p2], t_p2, device,
    )
    print(
        f"[stage4_metric6d] Pass 2 (textured Metric6D) score={res2.best_score:.3f} | "
        f"MV IoU={iou_p2[0]:.3f} | upright_dot={up_dot2:.3f} | chamfer={ch_p2[0]:.1f}mm | "
        f"delta_rot={float(geodesic_angle_deg(R_mid, R_p2)):.2f} deg | delta_t={np.linalg.norm(t_p2 - t_mid):.1f} mm",
        flush=True,
    )
    if up_dot2 > 0.94 and iou_p2[0] >= iou_cal - 0.03:
        R_cur, t_cur = R_p2, t_p2
    else:
        R_cur, t_cur = R_mid, t_mid

    # Optional 7-DoF Sim(3) RGB-D probe for logging
    v0 = mv_views[0]
    if v0["depth_mm"] is not None:
        T0 = v0["T_cw_mm"]
        R0_c = torch.as_tensor(T0[:3, :3] @ R_cur, dtype=torch.float32, device=device)[None]
        t0_c = torch.as_tensor(T0[:3, :3] @ t_cur + T0[:3, 3], dtype=torch.float32, device=device)[None]
        K0_g = torch.as_tensor(v0["K"], dtype=torch.float32, device=device)
        img0_g = _image(v0["rgb"], device)
        box0 = _project_box(mesh_asset_tex.vertices, R0_c, t0_c, K0_g, img0_g)
        K0_c, crop0 = compute_crop_intrinsics(K0_g, box0, 256, pad_scale=1.35)
        buf0 = renderer.render_batch(mesh_asset_tex, R0_c, t0_c, K0_c[None], 256)
        sil0 = (buf0["mask"][0, 0] > 0.5).cpu().numpy()
        xyz0 = buf0["xyz_obj"][0].permute(1, 2, 0).cpu().numpy()
        ys, xs = np.nonzero(sil0)
        if len(xs) >= 32:
            if len(xs) > 512:
                pick = np.linspace(0, len(xs) - 1, 512).round().astype(int)
                xs, ys = xs[pick], ys[pick]
            c_np = crop0.cpu().numpy()
            u_img = c_np[0] + (xs.astype(np.float64) + 0.5) * ((c_np[2] - c_np[0]) / 256.0)
            v_img = c_np[1] + (ys.astype(np.float64) + 0.5) * ((c_np[3] - c_np[1]) / 256.0)
            sim3 = solve_sim3_rgbd_ransac(
                np.stack([u_img, v_img], axis=1), xyz0[ys, xs].astype(np.float64),
                v0["depth_mm"], v0["K"], inlier_thresh_mm=22.0, min_inliers=16, scale_bounds=(0.75, 1.35),
            )
            if sim3.success:
                print(
                    f"[stage4_metric6d] 7-DoF Sim(3) RGB-D check: residual_scale={sim3.scale:.3f}, inliers={sim3.num_inliers}",
                    flush=True,
                )

    # Step 6: Final fine sub-pixel multi-view silhouette + RGB-D polish
    R_fin, t_fin_mm, scales_fine, final_iou, per_view_iou = _polish_pose_and_scale_multiview(
        renderer,
        mesh_tex_mm,
        R_cur,
        t_cur,
        pre_views,
        stage2_pts_mm,
        device,
        max_rot_rad=0.14,
        max_trans_mm=45.0,
        max_log_scale=0.12,
        aniso_reg=0.10,
        maxfev=260,
        tag="final-polish",
    )

    total_scales = scales_cal * scales_fine
    canonical_mm = mesh_mm.copy()
    canonical_mm.vertices = np.asarray(canonical_mm.vertices, dtype=np.float64) * total_scales[None, :]
    canonical_mm = _bake_multiview_vertex_colors(canonical_mm, R_fin, t_fin_mm, views)

    canonical_m = canonical_mm.copy()
    canonical_m.apply_scale(0.001)
    canonical_glb = args.out_dir / f"{inst_id}_canonical.glb"
    canonical_m.export(str(canonical_glb))

    T_world_obj_m = np.eye(4, dtype=np.float64)
    T_world_obj_m[:3, :3] = R_fin
    T_world_obj_m[:3, 3] = t_fin_mm / 1000.0

    world_m = canonical_m.copy()
    world_m.apply_transform(T_world_obj_m)
    world_glb = args.out_dir / f"{inst_id}_world.glb"
    world_m.export(str(world_glb))

    extra_heldout = None
    try:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from scenedex.datasets.arkitscenes import ARKitScenesDataset

        ds = ARKitScenesDataset(str(args.scene_dir), rgb_stream="vga_wide")
        if 0 <= args.heldout_frame_idx < len(ds.frames):
            hf = ds.frames[args.heldout_frame_idx]
            h_rgb = cv2.cvtColor(cv2.imread(str(hf.rgb_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            h_K = hf.intrinsics.matrix()
            h_T_cw_mm = np.linalg.inv(hf.pose_c2w)
            h_T_cw_mm[:3, 3] *= 1000.0
            extra_heldout = (args.heldout_frame_idx, h_rgb, h_K, h_T_cw_mm)
    except Exception as exc:
        print(f"[stage4_metric6d] Could not load heldout frame {args.heldout_frame_idx}: {exc}", flush=True)

    final_asset_mm = load_mesh_asset(canonical_mm, device)
    verify_jpg = args.out_dir / f"{inst_id}_reproj_verify.jpg"
    _render_verification_sheet(
        renderer, final_asset_mm, R_fin, t_fin_mm, mv_views, verify_jpg, extra_heldout, device=device
    )

    result_meta = {
        "instance_id": inst_id,
        "input_mesh": str(args.mesh),
        "canonical_mesh_glb": str(canonical_glb),
        "world_mesh_glb": str(world_glb),
        "verify_sheet_jpg": str(verify_jpg),
        "T_world_obj_m": T_world_obj_m.tolist(),
        "extents_m": [float(x) for x in canonical_m.extents],
        "scales_applied": [float(x) for x in total_scales],
        "init_scale_mm_per_unit": float(init_scale),
        "picked_upright_flip": picked_flip,
        "metric6d_pass1_score": float(res1.best_score),
        "metric6d_pass2_score": float(res2.best_score),
        "final_multiview_mask_iou": float(final_iou),
        "per_view_iou": {str(k): round(float(v), 4) for k, v in per_view_iou.items()},
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (args.out_dir / "pose_result.json").write_text(json.dumps(result_meta, indent=2))
    print(
        f"[stage4_metric6d] DONE {inst_id}: final extents={np.round(canonical_m.extents, 3).tolist()} m | "
        f"balanced MV IoU={final_iou:.4f} | saved {world_glb.name} & {verify_jpg.name} ({result_meta['elapsed_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
