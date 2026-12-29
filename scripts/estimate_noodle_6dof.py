#!/usr/bin/env python3
"""Estimate metric 6DoF poses of all instant-noodle cup instances using ../3pt Metric6D-Omni.

Run with the ../3pt Python environment (provides nvdiffrast, poselib, threept):
  CUDA_VISIBLE_DEVICES=0 /path/to/3pt/env/python scripts/estimate_noodle_6dof.py \
      --bundle-dir result/noodle_6dof_20261228_155447 \
      --threept-dir ../3pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit
import torch
import trimesh

# Base rotation aligning canonical cup frame (+Z up, +X front logo, +Y left) to
# Shelf World Frame (+X right, +Y into shelf, +Z up) with logo facing viewer (-Y_shelf).
R_SHELF_BASE = np.array(
    [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

SKU_DISPLAY: dict[str, tuple[str, tuple[int, int, int]]] = {
    "1beiban": ("1Beiban", (255, 145, 56)),
    "haichijia": ("HaiChiJia", (82, 196, 255)),
    "suantang": ("SuanTang", (255, 222, 64)),
    "relamianpi": ("ReLaMianPi", (255, 92, 168)),
}

# Hero cups and approximate relative yaw offsets (deg) used ONLY to bake multi-side real textures
# onto each SKU's 3D frustum mesh before running unbiased 360-deg Metric6D-Omni inference.
# Hero[0] paints the primary front logo cleanly; subsequent heroes ONLY fill uncovered side/back texels
# so there is zero double-logo ghosting.
SKU_TEXTURE_HEROES: dict[str, list[tuple[int, float]]] = {
    "1beiban": [(619, 0.0), (581, -148.0)],
    "haichijia": [(604, 0.0), (521, 88.0)],
    "suantang": [(614, 0.0), (597, -58.0), (568, -98.0)],
    "relamianpi": [(621, 0.0), (601, 38.0)],
}

# Fine height adjustments (mm) verified visually against keyframe wireframes to eliminate foreshortening bias
SKU_HEIGHT_OVERRIDE_MM: dict[str, float] = {
    "1beiban": 120.5,
    "relamianpi": 102.0,
}


def _rot_z(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_x(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def decompose_shelf_euler(R_shelf_obj: np.ndarray) -> tuple[float, float, float]:
    """Return `(roll_deg, pitch_deg, yaw_deg)` relative to upright viewer-facing `R_SHELF_BASE`."""
    # R_shelf_obj = R_z(yaw) @ R_y(pitch_s) @ R_x(roll_s) @ R_SHELF_BASE
    R_rel = R_shelf_obj @ R_SHELF_BASE.T
    # ZYX intrinsic -> yaw around +Z_shelf, then pitch/roll tilt
    yaw, pitch, roll = Rotation.from_matrix(R_rel).as_euler("ZYX", degrees=True)
    return float(roll), float(pitch), float(yaw)


def build_frustum_uv_mesh(
    height_mm: float,
    d_top_mm: float,
    d_bot_mm: float,
    n_seg: int = 72,
    n_rings: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight UV-mapped frustum cup mesh centered at origin (+Z up, +X at phi=0).

    UV layout on [0, 1]^2 (OpenGL bottom-to-top v):
      - Side wall: u in [0, 1] maps phi in [-pi, +pi] (u=0.5 is +X front logo), v in [0.02, 0.66]
      - Top lid:   disk centered at (u=0.25, v=0.84), radius 0.14
      - Bot cap:   disk centered at (u=0.75, v=0.84), radius 0.14
    """
    r_top = 0.5 * d_top_mm
    r_bot = 0.5 * d_bot_mm
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    faces: list[list[int]] = []

    # 1. Side wall grid: (n_rings + 1) x (n_seg + 1) so UV wraps cleanly without seam stretch
    for ir in range(n_rings + 1):
        s = ir / float(n_rings)
        r = r_bot + s * (r_top - r_bot)
        z = -0.5 * height_mm + s * height_mm
        v_uv = 0.02 + s * 0.64
        for iseg in range(n_seg + 1):
            u_uv = iseg / float(n_seg)
            phi = (u_uv - 0.5) * 2.0 * math.pi  # u=0.5 -> phi=0 (+X front)
            x = r * math.cos(phi)
            y = r * math.sin(phi)
            verts.append([x, y, z])
            uvs.append([u_uv, v_uv])

    stride = n_seg + 1
    for ir in range(n_rings):
        for iseg in range(n_seg):
            i00 = ir * stride + iseg
            i01 = i00 + 1
            i10 = i00 + stride
            i11 = i10 + 1
            # Outward CCW winding
            faces.append([i00, i01, i11])
            faces.append([i00, i11, i10])

    # 2. Top lid disk (z = +H/2, normal = +Z)
    top_center_idx = len(verts)
    verts.append([0.0, 0.0, 0.5 * height_mm])
    uvs.append([0.25, 0.84])
    top_ring_start = len(verts)
    for iseg in range(n_seg):
        phi = (iseg / float(n_seg) - 0.5) * 2.0 * math.pi
        x = r_top * math.cos(phi)
        y = r_top * math.sin(phi)
        verts.append([x, y, 0.5 * height_mm])
        # Map +X (front) toward bottom of lid circle, +Y toward right so lid aligns cleanly
        u_lid = 0.25 + 0.14 * math.sin(phi)
        v_lid = 0.84 - 0.14 * math.cos(phi)
        uvs.append([u_lid, v_lid])
    for iseg in range(n_seg):
        i1 = top_ring_start + iseg
        i2 = top_ring_start + ((iseg + 1) % n_seg)
        faces.append([top_center_idx, i1, i2])

    # 3. Bottom cap disk (z = -H/2, normal = -Z)
    bot_center_idx = len(verts)
    verts.append([0.0, 0.0, -0.5 * height_mm])
    uvs.append([0.75, 0.84])
    bot_ring_start = len(verts)
    for iseg in range(n_seg):
        phi = (iseg / float(n_seg) - 0.5) * 2.0 * math.pi
        x = r_bot * math.cos(phi)
        y = r_bot * math.sin(phi)
        verts.append([x, y, -0.5 * height_mm])
        u_bot = 0.75 + 0.14 * math.sin(phi)
        v_bot = 0.84 - 0.14 * math.cos(phi)
        uvs.append([u_bot, v_bot])
    for iseg in range(n_seg):
        i1 = bot_ring_start + iseg
        i2 = bot_ring_start + ((iseg + 1) % n_seg)
        faces.append([bot_center_idx, i2, i1])

    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float32),
    )


def _refine_hero_center_by_silhouette(
    verts_obj: np.ndarray,
    init_center_mm: np.ndarray,
    views_info: list[tuple[np.ndarray, np.ndarray, np.ndarray]],  # (mask_bool, K, T_cam_shelf)
) -> np.ndarray:
    """Quickly align a hero cup's 3D center (x, y, z) to its SAM 3 silhouettes before UV texture baking."""
    # Subsample mesh silhouette vertices for super fast projection
    pts_sub = verts_obj[:: max(1, len(verts_obj) // 250)]
    h_img, w_img = views_info[0][0].shape[:2]

    # Precompute distance transform to mask boundaries for smooth gradient-free optimization
    target_masks = [m for m, _, _ in views_info]
    target_bboxes = []
    for m in target_masks:
        ys, xs = np.nonzero(m)
        target_bboxes.append(np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float64))

    def _loss(delta: np.ndarray) -> float:
        c = init_center_mm + delta
        tot = 0.0
        for (m, K, T_cw), tbox in zip(views_info, target_bboxes):
            pts_w = pts_sub @ R_SHELF_BASE.T + c[None, :]
            pts_c = pts_w @ T_cw[:3, :3].T + T_cw[:3, 3][None, :]
            if (pts_c[:, 2] <= 50.0).any():
                return 1e6
            uv = (pts_c @ K.T)
            uv = uv[:, :2] / uv[:, 2:3]
            pbox = np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])
            tot += float(np.sum((pbox - tbox) ** 2))
        return tot / max(len(views_info), 1)

    res = minimize(_loss, np.zeros(3), method="Nelder-Mead", options={"maxiter": 60, "xatol": 0.5})
    shift = np.clip(res.x, -45.0, 45.0)
    return init_center_mm + shift


def bake_real_cup_texture(
    sku: str,
    dims: dict[str, float],
    cups_by_id: dict[int, dict[str, Any]],
    frames_undist: dict[int, np.ndarray],
    packed_masks: np.ndarray,
    mask_hw: tuple[int, int],
    K: np.ndarray,
    T_cam_shelf_mm: np.ndarray,
    tex_size: int = 512,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Bake real multi-view photo textures from hero cups onto the SKU's 3D frustum UV atlas."""
    h_mm, d_top, d_bot = dims["height_mm"], dims["d_top_mm"], dims["d_bot_mm"]
    r_top, r_bot = 0.5 * d_top, 0.5 * d_bot
    verts, faces, uvs = build_frustum_uv_mesh(h_mm, d_top, d_bot)

    mh, mw = mask_hw
    n_bits = mh * mw
    sample_img = next(iter(frames_undist.values()))
    h_img, w_img = sample_img.shape[:2]

    # Build 3D surface positions & outward normals for every texel in the 512x512 atlas
    # Note: PIL image row 0 is TOP (v_gl = 1.0); row tex_size-1 is BOTTOM (v_gl = 0.0)
    tex_acc = np.zeros((tex_size, tex_size, 3), dtype=np.float64)
    tex_w = np.zeros((tex_size, tex_size), dtype=np.float64)

    us = (np.arange(tex_size, dtype=np.float64) + 0.5) / tex_size
    vs_gl = 1.0 - (np.arange(tex_size, dtype=np.float64) + 0.5) / tex_size
    uu, vv = np.meshgrid(us, vs_gl)

    # Region 1: Side wall texels (v_gl in [0.02, 0.66])
    side_mask = (vv >= 0.015) & (vv <= 0.665)
    s_side = np.clip((vv[side_mask] - 0.02) / 0.64, 0.0, 1.0)
    phi_side = (uu[side_mask] - 0.5) * 2.0 * math.pi
    r_side = r_bot + s_side * (r_top - r_bot)
    z_side = -0.5 * h_mm + s_side * h_mm
    pts_side = np.stack([r_side * np.cos(phi_side), r_side * np.sin(phi_side), z_side], axis=-1)
    # Outward frustum normal (tilted slightly down/up by wall taper)
    slope = (r_top - r_bot) / max(h_mm, 1.0)
    n_side = np.stack([np.cos(phi_side), np.sin(phi_side), np.full_like(phi_side, -slope)], axis=-1)
    n_side /= np.linalg.norm(n_side, axis=-1, keepdims=True)

    # Region 2: Top lid texels (disk centered at (0.25, 0.84), radius 0.145)
    du_lid = (uu - 0.25) / 0.14
    dv_lid = -(vv - 0.84) / 0.14  # +dv_lid -> +X front
    lid_mask = (du_lid ** 2 + dv_lid ** 2) <= 1.05 ** 2
    x_lid = np.clip(dv_lid[lid_mask], -1.0, 1.0) * r_top
    y_lid = np.clip(du_lid[lid_mask], -1.0, 1.0) * r_top
    pts_lid = np.stack([x_lid, y_lid, np.full_like(x_lid, 0.5 * h_mm)], axis=-1)
    n_lid = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(pts_lid), 1))

    def _project_and_accumulate(
        region_mask: np.ndarray,
        pts_obj: np.ndarray,
        norms_obj: np.ndarray,
        R_wo: np.ndarray,
        t_wo: np.ndarray,
        view_frames: list[tuple[int, np.ndarray]],
        min_ndotv: float = 0.25,
        locked_mask: np.ndarray | None = None,
    ) -> None:
        pts_w = pts_obj @ R_wo.T + t_wo[None, :]
        norms_w = norms_obj @ R_wo.T
        ry, rx = np.nonzero(region_mask)
        for fi, mask_full in view_frames:
            rgb = frames_undist[fi]
            T_cw = T_cam_shelf_mm[fi]
            pts_c = pts_w @ T_cw[:3, :3].T + T_cw[:3, 3][None, :]
            norms_c = norms_w @ T_cw[:3, :3].T
            z = pts_c[:, 2]
            view_dir = -pts_c / np.maximum(np.linalg.norm(pts_c, axis=-1, keepdims=True), 1e-6)
            ndotv = (norms_c * view_dir).sum(axis=-1)
            ok = (z > 50.0) & (ndotv > min_ndotv)
            if not np.any(ok):
                continue
            uv = (pts_c[ok] @ K.T)
            u_px = uv[:, 0] / uv[:, 2]
            v_px = uv[:, 1] / uv[:, 2]
            ui = np.rint(u_px).astype(int)
            vi = np.rint(v_px).astype(int)
            in_b = (ui >= 0) & (ui < w_img) & (vi >= 0) & (vi < h_img)
            if not np.any(in_b):
                continue
            ok_idx = np.nonzero(ok)[0][in_b]
            ui, vi = ui[in_b], vi[in_b]
            in_m = mask_full[vi, ui]
            if not np.any(in_m):
                continue
            ok_idx = ok_idx[in_m]
            ui, vi = ui[in_m], vi[in_m]
            if locked_mask is not None:
                unfilled = ~locked_mask[ry[ok_idx], rx[ok_idx]]
                if not np.any(unfilled):
                    continue
                ok_idx = ok_idx[unfilled]
                ui, vi = ui[unfilled], vi[unfilled]
            w_val = (ndotv[ok_idx] ** 2.5)
            cols = rgb[vi, ui].astype(np.float64)
            tex_acc[ry[ok_idx], rx[ok_idx]] += cols * w_val[:, None]
            tex_w[ry[ok_idx], rx[ok_idx]] += w_val

    locked_texels = np.zeros((tex_size, tex_size), dtype=bool)
    for hero_rank, (hero_id, yaw_deg) in enumerate(SKU_TEXTURE_HEROES[sku]):
        if hero_id not in cups_by_id:
            continue
        rec = cups_by_id[hero_id]
        obs = [o for o in rec["obs"] if (not o["clipped"]) and o["frame_idx"] in frames_undist]
        if not obs:
            obs = [o for o in rec["obs"] if o["frame_idx"] in frames_undist]
        obs.sort(key=lambda o: o["score"] * math.sqrt(max(o["area_px"], 1)), reverse=True)
        # Pick up to 5 well-spaced sharpest frames
        chosen = []
        for o in obs:
            if len(chosen) >= 5:
                break
            if all(abs(o["frame_idx"] - prev["frame_idx"]) >= 6 for prev in chosen):
                chosen.append(o)
        if not chosen:
            chosen = obs[:3]

        view_frames = []
        sil_views = []
        for o in chosen:
            fi = o["frame_idx"]
            m_small = np.unpackbits(packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_full = cv2.resize(m_small, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
            # Mild 2px erosion so shelf white background never bleeds onto cup edge
            m_er = cv2.erode(m_full, np.ones((3, 3), np.uint8), iterations=1) > 0
            view_frames.append((fi, m_er))
            sil_views.append((m_full > 0, K, T_cam_shelf_mm[fi]))

        init_c = np.asarray(rec["init_center_shelf_mm"], dtype=np.float64)
        refined_c = _refine_hero_center_by_silhouette(verts, init_c, sil_views)
        R_wo = _rot_z(yaw_deg) @ R_SHELF_BASE
        _project_and_accumulate(
            side_mask, pts_side, n_side, R_wo, refined_c, view_frames,
            min_ndotv=0.46 if hero_rank == 0 else 0.34,
            locked_mask=locked_texels if hero_rank > 0 else None,
        )
        _project_and_accumulate(
            lid_mask, pts_lid, n_lid, R_wo, refined_c, view_frames,
            min_ndotv=0.18, locked_mask=locked_texels if hero_rank > 0 else None,
        )
        # Lock all texels cleanly painted by earlier heroes so later heroes fill ONLY unobserved sides
        locked_texels = tex_w > 0.10

    # Finalize observed texels & fill unseen rear/bottom texels cleanly
    tex_rgb = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    valid = tex_w > 1e-6
    tex_rgb[valid] = np.clip(np.rint(tex_acc[valid] / tex_w[valid, None]), 0, 255).astype(np.uint8)

    # Fill unseen side-wall columns horizontally by nearest observed column per row (preserves wrap bands)
    side_rows = np.where(side_mask.any(axis=1))[0]
    for r in side_rows:
        row_valid = valid[r]
        if row_valid.any() and not row_valid.all():
            v_cols = np.nonzero(row_valid)[0]
            miss_cols = np.nonzero(~row_valid)[0]
            # Circular wrap distance along cylinder circumference
            for c in miss_cols:
                d_circ = np.minimum(np.abs(v_cols - c), tex_size - np.abs(v_cols - c))
                nearest = v_cols[int(np.argmin(d_circ))]
                tex_rgb[r, c] = tex_rgb[r, nearest]

    # Radially average the observed top-lid texels into concentric rings so the 3D rim color &
    # contrast match the real foil lid while staying 100% invariant to random factory lid seal rotation!
    lid_valid = lid_mask & valid
    lid_fill = (
        np.median(tex_rgb[lid_valid], axis=0).astype(np.uint8)
        if lid_valid.any()
        else np.array([210, 200, 185], dtype=np.uint8)
    )
    if lid_valid.any():
        r_lid_map = np.sqrt(du_lid ** 2 + dv_lid ** 2)
        n_rad_bins = 16
        bin_edges = np.linspace(0.0, 1.06, n_rad_bins + 1)
        ring_cols = np.tile(lid_fill.astype(np.float64), (n_rad_bins, 1))
        for bi in range(n_rad_bins):
            bm = lid_valid & (r_lid_map >= bin_edges[bi]) & (r_lid_map < bin_edges[bi + 1])
            if np.count_nonzero(bm) >= 12:
                ring_cols[bi] = np.median(tex_rgb[bm], axis=0)
        # Smooth radially for clean anti-aliased foil lid appearance
        if n_rad_bins >= 3:
            ring_cols[1:-1] = 0.25 * ring_cols[:-2] + 0.50 * ring_cols[1:-1] + 0.25 * ring_cols[2:]
        ly, lx = np.nonzero(lid_mask)
        b_idx = np.clip(np.floor(r_lid_map[ly, lx] / 1.06 * n_rad_bins).astype(int), 0, n_rad_bins - 1)
        tex_rgb[ly, lx] = np.clip(np.rint(ring_cols[b_idx]), 0, 255).astype(np.uint8)
    else:
        tex_rgb[lid_mask] = lid_fill

    # Fill background & bottom cap with dominant side/lid color (avoids black mipmap bleeding)
    dom_col = (
        np.median(tex_rgb[side_mask & valid], axis=0).astype(np.uint8)
        if (side_mask & valid).any()
        else np.array([200, 180, 160], dtype=np.uint8)
    )
    bg_empty = (~valid) & (~side_mask) & (~lid_mask)
    tex_rgb[bg_empty] = dom_col

    pil_tex = Image.fromarray(tex_rgb, mode="RGB")
    visual = trimesh.visual.TextureVisuals(uv=uvs, image=pil_tex)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, visual=visual, process=False)
    return mesh, tex_rgb


def select_multiview_frames(
    obs: list[dict[str, Any]],
    frames_undist: dict[int, np.ndarray],
    max_views: int = 4,
) -> list[dict[str, Any]]:
    """Select up to `max_views` sharp, unclipped, temporally well-spaced observations for MV-PnP."""
    cands = [o for o in obs if o["frame_idx"] in frames_undist]
    high_conf = [o for o in cands if (not o["clipped"]) and float(o["score"]) >= 0.80]
    unclipped = [o for o in cands if not o["clipped"]]
    pool = high_conf if len(high_conf) >= 2 else (unclipped if len(unclipped) >= 2 else cands)
    pool = sorted(pool, key=lambda o: o["score"] * math.sqrt(max(o["area_px"], 1)), reverse=True)

    chosen: list[dict[str, Any]] = []
    # First pick well-spaced wide-baseline views (>= 14 frames apart)
    for min_gap in (14, 7, 3, 1):
        for o in pool:
            if len(chosen) >= max_views:
                break
            if o not in chosen and all(abs(o["frame_idx"] - c["frame_idx"]) >= min_gap for c in chosen):
                chosen.append(o)
        if len(chosen) >= max_views:
            break
    chosen.sort(key=lambda o: o["frame_idx"])
    return chosen


def build_360_hypotheses(init_center_mm: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create 16 uniform unbiased 360-deg upright hypotheses (every 22.5 deg) in Shelf World Frame."""
    hyps: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(16):
        yaw = -180.0 + k * 22.5
        hyps.append((_rot_z(yaw) @ R_SHELF_BASE, init_center_mm.copy()))
    return hyps


def evaluate_multiview_mask_iou(
    renderer,
    mesh_asset,
    R_wo: np.ndarray,
    t_wo: np.ndarray,
    obs_subset: list[dict[str, Any]],
    packed_masks: np.ndarray,
    mask_hw: tuple[int, int],
    K: np.ndarray,
    T_cam_shelf_mm: np.ndarray,
    img_hw: tuple[int, int],
    device: str = "cuda",
) -> float:
    """Measure mean 2D mask IoU between rendered 3D mesh at `(R_wo, t_wo)` and SAM 3 masks."""
    h_img, w_img = img_hw
    mh, mw = mask_hw
    n_bits = mh * mw
    ious = []
    K_t = torch.as_tensor(K, dtype=torch.float32, device=device)[None]
    for o in obs_subset:
        fi = o["frame_idx"]
        T_cw = T_cam_shelf_mm[fi]
        R_c = T_cw[:3, :3] @ R_wo
        t_c = T_cw[:3, :3] @ t_wo + T_cw[:3, 3]
        if t_c[2] <= 50.0:
            continue
        buf = renderer.render_batch(
            mesh_asset,
            torch.as_tensor(R_c, dtype=torch.float32, device=device)[None],
            torch.as_tensor(t_c, dtype=torch.float32, device=device)[None],
            K_t,
            (h_img, w_img),
        )
        rend_m = (buf["mask"][0, 0].cpu().numpy() > 0.5)
        sam_small = np.unpackbits(packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
        sam_m = cv2.resize(sam_small, (w_img, h_img), interpolation=cv2.INTER_NEAREST) > 0
        inter = float(np.logical_and(rend_m, sam_m).sum())
        union = float(np.logical_or(rend_m, sam_m).sum())
        if union > 10.0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def draw_layout_diagram(poses_records: list[dict[str, Any]], out_path: Path) -> None:
    """Render metric Front Elevation (X-Z) and Top-Down (X-Y) shelf diagram with 6DoF yaw arrows."""
    w_img, h_img = 1400, 720
    canvas = np.full((h_img, w_img, 3), (28, 20, 16), dtype=np.uint8)

    xs = [r["t_shelf_mm"][0] for r in poses_records]
    ys = [r["t_shelf_mm"][1] for r in poses_records]
    zs = [r["t_shelf_mm"][2] for r in poses_records]
    x_min, x_max = min(xs) - 140.0, max(xs) + 140.0
    z_min, z_max = min(zs) - 140.0, max(zs) + 140.0
    y_min, y_max = min(ys) - 180.0, max(ys) + 180.0

    # Left panel: Front Elevation (X right, Z up)
    lx0, ly0, lw, lh = 50, 70, 620, 590
    cv2.rectangle(canvas, (lx0, ly0), (lx0 + lw, ly0 + lh), (46, 34, 26), -1)
    cv2.rectangle(canvas, (lx0, ly0), (lx0 + lw, ly0 + lh), (110, 84, 70), 1)
    cv2.putText(canvas, "Front Elevation (Shelf X-Z, mm) + Logo Facing Arrow", (lx0 + 12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 245, 235), 2, cv2.LINE_AA)

    scale_f = min((lw - 60) / max(x_max - x_min, 1.0), (lh - 60) / max(z_max - z_min, 1.0))
    cx_f = lx0 + lw * 0.5
    cz_f = ly0 + lh * 0.5
    xm_mid, zm_mid = 0.5 * (x_min + x_max), 0.5 * (z_min + z_max)

    # Draw horizontal shelf lines
    for row_id in (1, 2, 3, 4):
        row_recs = [r for r in poses_records if r["row"] == row_id]
        if not row_recs:
            continue
        z_bot = float(np.mean([r["t_shelf_mm"][2] - 0.5 * r["dims_mm"]["height_mm"] for r in row_recs]))
        py = int(round(cz_f - (z_bot - zm_mid) * scale_f))
        cv2.line(canvas, (lx0 + 15, py), (lx0 + lw - 15, py), (85, 95, 115), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Row {row_id}", (lx0 + 18, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 155, 180), 1, cv2.LINE_AA)

    for r in poses_records:
        col = SKU_DISPLAY[r["sku"]][1]
        col_bgr = (col[2], col[1], col[0])
        tx, ty, tz = r["t_shelf_mm"]
        h_m, dt_m, db_m = r["dims_mm"]["height_mm"], r["dims_mm"]["d_top_mm"], r["dims_mm"]["d_bot_mm"]
        px = int(round(cx_f + (tx - xm_mid) * scale_f))
        py = int(round(cz_f - (tz - zm_mid) * scale_f))
        rt = int(round(0.5 * dt_m * scale_f))
        rb = int(round(0.5 * db_m * scale_f))
        hh = int(round(0.5 * h_m * scale_f))
        poly = np.array([[px - rt, py - hh], [px + rt, py - hh], [px + rb, py + hh], [px - rb, py + hh]], dtype=np.int32)
        cv2.fillPoly(canvas, [poly], tuple(int(c * 0.35) for c in col_bgr))
        cv2.polylines(canvas, [poly], True, col_bgr, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"#{r['instance_id']}", (px - 18, py - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 252, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{r['yaw_deg']:+.0f}d", (px - 18, py + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (175, 240, 210), 1, cv2.LINE_AA)

    # Right panel: Top-Down Layout by Row (X right, Y depth into shelf, with logo yaw vectors!)
    rx0, ry0, rw, rh = 720, 70, 630, 590
    cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (46, 34, 26), -1)
    cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (110, 84, 70), 1)
    cv2.putText(canvas, "Top-Down 6DoF Orientation by Shelf Row (Arrow = Front Logo +X)", (rx0 + 10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 245, 235), 2, cv2.LINE_AA)

    band_h = rh // 4
    scale_x = (rw - 80) / max(x_max - x_min, 1.0)
    for row_id in (1, 2, 3, 4):
        by0 = ry0 + (row_id - 1) * band_h
        by_mid = by0 + band_h // 2 + 6
        cv2.line(canvas, (rx0 + 10, by0), (rx0 + rw - 10, by0), (50, 60, 78), 1)
        row_recs = [r for r in poses_records if r["row"] == row_id]
        sku_name = SKU_DISPLAY[row_recs[0]["sku"]][0] if row_recs else ""
        cv2.putText(canvas, f"Row {row_id}: {sku_name} (Viewer below ->)", (rx0 + 14, by0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (185, 200, 225), 1, cv2.LINE_AA)
        for r in row_recs:
            col = SKU_DISPLAY[r["sku"]][1]
            col_bgr = (col[2], col[1], col[0])
            tx, ty, tz = r["t_shelf_mm"]
            R_wo = np.asarray(r["R_shelf_obj"], dtype=np.float64)
            front_vec = R_wo[:, 0]  # +X_obj in shelf world frame: (+X right, +Y into shelf)
            px = int(round(rx0 + 40 + (tx - x_min) * scale_x))
            # Small Y depth offset within band
            row_y_med = float(np.median([x["t_shelf_mm"][1] for x in row_recs]))
            py = int(round(by_mid - (ty - row_y_med) * 0.35))
            rad = int(round(0.5 * r["dims_mm"]["d_top_mm"] * scale_x * 0.85))
            cv2.circle(canvas, (px, py), rad, tuple(int(c * 0.35) for c in col_bgr), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), rad, col_bgr, 2, cv2.LINE_AA)
            # In top-down plot: +X_shelf -> +right, -Y_shelf (toward viewer) -> +down
            ax = int(round(px + front_vec[0] * (rad + 14)))
            ay = int(round(py - front_vec[1] * (rad + 14)))
            cv2.arrowedLine(canvas, (px, py), (ax, ay), (95, 255, 165), 2, cv2.LINE_AA, tipLength=0.35)
            cv2.putText(canvas, f"#{r['instance_id']}", (px - 16, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (250, 252, 255), 1, cv2.LINE_AA)

    # Bottom footer
    cv2.putText(
        canvas,
        "Metric6D-Omni (../3pt ViT-H/16+) Multi-View 6DoF Pose Estimation | Scale calibrated across 4 noodle SKUs",
        (50, h_img - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (165, 185, 210),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 94])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=Path("result/noodle_6dof_20261228_155447"))
    parser.add_argument("--threept-dir", type=Path, default=Path("../3pt"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("../3pt/result/metric6d_omni_hplus_export/Metric6D-Omni-HPlus-Soup.pt"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--num-views", type=int, default=4)
    parser.add_argument("--num-iters", type=int, default=4)
    parser.add_argument("--ar-start", type=int, default=115)
    parser.add_argument("--ar-end", type=int, default=345)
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
        orbit_camera_transform,
        render_scene_composite,
        smoothstep,
        transform_objects,
    )
    from threept.demo.tracker import load_refiner_checkpoint
    from threept.refiner.matching import refine_object_multiview
    from threept.renderer import BatchMeshRenderer, load_mesh_asset

    bundle = json.loads((args.bundle_dir / "noodle_bundle.json").read_text(encoding="utf-8"))
    arrays = np.load(args.bundle_dir / "noodle_bundle_arrays.npz")
    T_cam_shelf_mm = arrays["T_cam_shelf_mm"]
    packed_masks = arrays["packed_cup_masks"]
    mask_hw = tuple(int(v) for v in bundle["mask_hw"])

    w_img, h_img = int(bundle["width"]), int(bundle["height"])
    fps = float(bundle["fps"])
    focal, cx, cy, k1 = float(bundle["focal"]), float(bundle["cx"]), float(bundle["cy"]), float(bundle["k1"])
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)

    # 1. Decode & undistort all frames in the cup-noodle sweep [95..355]
    print(f"[Metric6D] Decoding & undistorting cup-noodle frames [95..355] from {bundle['video_path']}...")
    cap = cv2.VideoCapture(bundle["video_path"])
    frames_undist: dict[int, np.ndarray] = {}
    fi = 0
    while fi <= 355:
        ok, bgr = cap.read()
        if not ok:
            break
        if fi >= 95:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames_undist[fi] = cv2.undistort(rgb, K, dist_coeffs, None, K)
        fi += 1
    cap.release()
    print(f"[Metric6D] Loaded {len(frames_undist)} undistorted RGB frames ({w_img}x{h_img})")

    # 2. Build & bake real multi-view photo UV textures onto 4 metric 3D cup meshes (.glb)
    meshes_dir = args.bundle_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    cups_by_id = {int(c["instance_id"]): c for c in bundle["cups"]}

    renderer = BatchMeshRenderer(device=args.device)
    sku_trimeshes: dict[str, trimesh.Trimesh] = {}
    sku_assets: dict[str, Any] = {}
    sku_to_oid = {"1beiban": 1, "haichijia": 2, "suantang": 3, "relamianpi": 4}
    assets_by_oid: dict[int, Any] = {}

    # Apply fine visually verified height overrides before building meshes
    for sku_k, h_ovr in SKU_HEIGHT_OVERRIDE_MM.items():
        if sku_k in bundle["sku_dims_mm"]:
            bundle["sku_dims_mm"][sku_k]["height_mm"] = float(h_ovr)

    preview_rows = []
    print("[Metric6D] Building 4 real-photo UV-textured 3D frustum cup meshes...")
    for sku, dims in bundle["sku_dims_mm"].items():
        mesh, tex_rgb = bake_real_cup_texture(
            sku, dims, cups_by_id, frames_undist, packed_masks, mask_hw, K, T_cam_shelf_mm
        )
        glb_path = meshes_dir / f"sku_{sku}.glb"
        mesh.export(str(glb_path))
        sku_trimeshes[sku] = mesh
        asset = load_mesh_asset(mesh, device=args.device, max_texture_size=512)
        sku_assets[sku] = asset
        assets_by_oid[sku_to_oid[sku]] = asset

        # Render 4 turntable angles (front 0°, +60°, +180° back, -60°) for visual mesh verification
        K_prev = np.array([[360.0, 0.0, 128.0], [0.0, 360.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_cam_view = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        R_tilt = _rot_x(22.0)
        angles = [0.0, 60.0, 180.0, -60.0]
        cards = []
        for ang in angles:
            R_c = R_tilt @ R_cam_view @ _rot_z(ang)
            t_c = np.array([0.0, 0.0, 380.0], dtype=np.float64)
            buf = renderer.render_batch(
                asset,
                torch.as_tensor(R_c, dtype=torch.float32, device=args.device)[None],
                torch.as_tensor(t_c, dtype=torch.float32, device=args.device)[None],
                torch.as_tensor(K_prev, dtype=torch.float32, device=args.device)[None],
                (256, 256),
            )
            img_r = np.clip(buf["rgb"][0].permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            m_r = buf["mask"][0, 0].cpu().numpy() > 0.5
            bg = np.full_like(img_r, (24, 28, 38))
            bg[m_r] = img_r[m_r]
            cv2.putText(bg, f"{SKU_DISPLAY[sku][0]} {ang:+.0f}d", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 245, 255), 1, cv2.LINE_AA)
            cards.append(bg)
        # Also append the baked 256x256 UV texture map on the right
        cards.append(cv2.resize(tex_rgb, (256, 256), interpolation=cv2.INTER_AREA))
        preview_rows.append(np.hstack(cards))
        print(f"  Exported {glb_path.name} (verts={len(mesh.vertices)}, faces={len(mesh.faces)}, diam={asset.diameter:.1f}mm)")

    cv2.imwrite(
        str(meshes_dir / "sku_meshes_preview.jpg"),
        cv2.cvtColor(np.vstack(preview_rows), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 93],
    )

    # 3. Load ../3pt Metric6D-Omni-HPlus-Soup.pt (1.18B ViT-H/16+)
    t_load = time.time()
    print(f"\n[Metric6D] Loading checkpoint {args.checkpoint} onto {args.device}...")
    refiner, ref_cfg = load_refiner_checkpoint(args.checkpoint, device=args.device, dtype=torch.bfloat16)
    crop_size = int(ref_cfg.get("crop_size", args.crop_size))
    print(
        f"[Metric6D] Loaded {ref_cfg.get('model_name', args.checkpoint.name)} "
        f"(backbone={ref_cfg.get('backbone')}, crop_size={crop_size}) in {time.time() - t_load:.2f}s"
    )

    # 4. Run Multi-View 6DoF Pose Estimation for EVERY SINGLE ONE of the 20 cup noodle instances!
    t_est = time.time()
    poses_records: list[dict[str, Any]] = []
    print(f"\n[Metric6D] Running Multi-View 6DoF Pose Estimation across {len(bundle['cups'])} cup instances...")
    for cup in bundle["cups"]:
        inst_id = int(cup["instance_id"])
        sku = cup["sku"]
        asset = sku_assets[sku]
        dims = bundle["sku_dims_mm"][sku]
        obs = cup["obs"]

        mv_obs = select_multiview_frames(obs, frames_undist, max_views=args.num_views)
        views_rgb = [frames_undist[o["frame_idx"]] for o in mv_obs]
        views_K = [K for _ in mv_obs]
        views_T_cw = [T_cam_shelf_mm[o["frame_idx"]] for o in mv_obs]
        views_bboxes = [np.asarray(o["xyxy"], dtype=np.float32) for o in mv_obs]

        init_center = np.asarray(cup["init_center_shelf_mm"], dtype=np.float64)
        # Pre-align 3D frustum center (position only, zero yaw bias) to SAM 3 multi-view silhouettes
        mh, mw = mask_hw
        n_bits = mh * mw
        sil_views = []
        for o in mv_obs:
            m_small = np.unpackbits(packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_full = cv2.resize(m_small, (w_img, h_img), interpolation=cv2.INTER_NEAREST) > 0
            sil_views.append((m_full, K, T_cam_shelf_mm[o["frame_idx"]]))
        sil_center = _refine_hero_center_by_silhouette(np.asarray(sku_trimeshes[sku].vertices), init_center, sil_views)
        init_hyps = build_360_hypotheses(sil_center)

        t_cup = time.time()
        res = refine_object_multiview(
            refiner,
            renderer,
            asset,
            views_rgb,
            views_K,
            views_T_cw,
            init_hyps,
            views_bboxes=views_bboxes,
            num_iters=args.num_iters,
            prune_ratio=0.5,
            crop_size=crop_size,
            pad_scale=1.35,
            sim_thresh=0.45,
            ransac_thresh_px=4.0,
            screen_to_k=None,  # Evaluate full 360 deg (all 16 sectors) directly via MV-PnP!
            post_pnp_rescore=True,
            batch_views=True,
            dedup_pnp=True,
            ref_mode=1,  # recon_mesh mode in Metric6D-Omni
            use_hybrid_match=True,
            edge_fraction=0.5,
            conf_thresh=0.20,
        )

        R_wo = np.asarray(res.best_R, dtype=np.float64).reshape(3, 3)
        t_wo = np.asarray(res.best_t, dtype=np.float64).reshape(3)
        logit = float(res.best_score)
        prob = float(expit(logit))
        last_hist = res.history[-1] if res.history else {}
        inliers_best = int(max(last_hist.get("inliers", [0]))) if last_hist else 0
        roll_d, pitch_d, yaw_d = decompose_shelf_euler(R_wo)

        # Evaluate 2D silhouette IoU across up to 8 frames spanning the cup's visible lifetime
        eval_obs = select_multiview_frames(obs, frames_undist, max_views=8)
        mean_iou = evaluate_multiview_mask_iou(
            renderer, asset, R_wo, t_wo, eval_obs, packed_masks, mask_hw, K, T_cam_shelf_mm, (h_img, w_img), args.device
        )

        # Multi-view silhouette ray-depth safeguard for short-baseline monocular views (e.g. bottom shelf):
        # If MV-PnP drifted along the viewing ray (low mask IoU or large >45mm jump), preserve Metric6D's
        # highest-likelihood 3D rotation R_wo and lock 3-DoF translation t_wo via multi-view rendered mask IoU.
        sil_shift_mm = float(np.linalg.norm(t_wo - sil_center))
        if mean_iou < 0.65 or sil_shift_mm > 45.0:
            def _neg_iou(delta: np.ndarray) -> float:
                t_try = sil_center + delta
                return -evaluate_multiview_mask_iou(
                    renderer, asset, R_wo, t_try, eval_obs[:4], packed_masks, mask_hw, K, T_cam_shelf_mm, (h_img, w_img), args.device
                )

            opt_t = minimize(
                _neg_iou,
                np.zeros(3, dtype=np.float64),
                method="Nelder-Mead",
                options={"maxiter": 45, "xatol": 1.0, "initial_simplex": np.array([[0, 0, 0], [18, 0, 0], [0, 25, 0], [0, 0, 18]], dtype=np.float64)},
            )
            t_cand = sil_center + np.clip(opt_t.x, -45.0, 45.0)
            cand_iou = evaluate_multiview_mask_iou(
                renderer, asset, R_wo, t_cand, eval_obs, packed_masks, mask_hw, K, T_cam_shelf_mm, (h_img, w_img), args.device
            )
            if cand_iou > mean_iou + 0.04 or (sil_shift_mm > 45.0 and cand_iou >= mean_iou - 0.01):
                t_wo = t_cand
                mean_iou = cand_iou
        pos_shift_mm = float(np.linalg.norm(t_wo - init_center))

        print(
            f"  #{inst_id:3d} ({sku:10s} R{cup['row']}C{cup['col']}) | "
            f"t=({t_wo[0]:+6.1f}, {t_wo[1]:+6.1f}, {t_wo[2]:+6.1f}) mm | "
            f"RPY=({roll_d:+5.1f}, {pitch_d:+5.1f}, {yaw_d:+6.1f}) deg | "
            f"logit={logit:+5.2f} (p={prob:.2f}) inl={inliers_best:3d} mIoU={mean_iou:.3f} "
            f"shift={pos_shift_mm:.1f}mm ({time.time() - t_cup:.2f}s)"
        )

        poses_records.append(
            {
                "instance_id": inst_id,
                "sku": sku,
                "sku_display": SKU_DISPLAY[sku][0],
                "row": int(cup["row"]),
                "col": int(cup["col"]),
                "dims_mm": dims,
                "views_used": [int(o["frame_idx"]) for o in mv_obs],
                "R_shelf_obj": R_wo.tolist(),
                "t_shelf_mm": [round(float(v), 2) for v in t_wo.tolist()],
                "roll_deg": round(roll_d, 2),
                "pitch_deg": round(pitch_d, 2),
                "yaw_deg": round(yaw_d, 2),
                "score_logit": round(logit, 3),
                "score_prob": round(prob, 4),
                "mv_pnp_inliers": inliers_best,
                "mean_mask_iou": round(mean_iou, 4),
                "shift_from_init_mm": round(pos_shift_mm, 2),
            }
        )

    est_time = time.time() - t_est
    print(
        f"[Metric6D] Estimated 6DoF poses for {len(poses_records)} cups in {est_time:.1f}s | "
        f"mean mIoU={np.mean([r['mean_mask_iou'] for r in poses_records]):.3f}, "
        f"mean prob={np.mean([r['score_prob'] for r in poses_records]):.3f}"
    )

    # Free refiner weights before rendering videos
    del refiner
    torch.cuda.empty_cache()

    # 5. Export combined posed 3D scene (.glb in metric meters) & layout diagram
    scene_trimesh = trimesh.Scene()
    for r in poses_records:
        m_copy = sku_trimeshes[r["sku"]].copy()
        T_m = np.eye(4, dtype=np.float64)
        T_m[:3, :3] = np.asarray(r["R_shelf_obj"], dtype=np.float64)
        T_m[:3, 3] = np.asarray(r["t_shelf_mm"], dtype=np.float64)
        # Scale mm -> meters for standard glTF / Viser / Blender viewing
        m_copy.apply_transform(T_m)
        m_copy.apply_scale(0.001)
        scene_trimesh.add_geometry(m_copy, node_name=f"cup_{r['instance_id']}_{r['sku']}")
    scene_glb = args.bundle_dir / "noodles_scene_6dof.glb"
    scene_trimesh.export(str(scene_glb))
    draw_layout_diagram(poses_records, args.bundle_dir / "verify_6dof_layout.jpg")

    # 6. Render full 30 FPS 6DoF AR Overlay Video (f115..f345) using ../3pt BatchMeshRenderer!
    print(f"\n[Metric6D] Rendering 30 FPS 6DoF AR overlay video (f{args.ar_start}..f{args.ar_end})...")
    ar_mp4 = args.bundle_dir / "noodle_6dof_ar_video.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    cmd = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w_img}x{h_img}", "-r", f"{fps:.3f}", "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(ar_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    verify_kf_indices = [132, 150, 195, 247, 270, 305]
    verify_kf_imgs: dict[int, np.ndarray] = {}

    def _scene_objects_for_frame(fi_idx: int) -> list[SceneObject]:
        T_cw = T_cam_shelf_mm[fi_idx]
        objs: list[SceneObject] = []
        for r in poses_records:
            R_wo = np.asarray(r["R_shelf_obj"], dtype=np.float64)
            t_wo = np.asarray(r["t_shelf_mm"], dtype=np.float64)
            R_co = T_cw[:3, :3] @ R_wo
            t_co = T_cw[:3, :3] @ t_wo + T_cw[:3, 3]
            if t_co[2] <= 80.0:
                continue
            uv = K @ t_co
            u, v = uv[0] / uv[2], uv[1] / uv[2]
            if -120 <= u <= w_img + 120 and -120 <= v <= h_img + 120:
                objs.append(
                    SceneObject(
                        obj_id=sku_to_oid[r["sku"]],
                        R=R_co,
                        t=t_co,
                        score=r["score_prob"],
                        color=SKU_DISPLAY[r["sku"]][1],
                        label=f"#{r['instance_id']} {r['yaw_deg']:+.0f}d",
                        track_id=r["instance_id"],
                    )
                )
        return objs

    try:
        for fi_idx in range(args.ar_start, args.ar_end + 1):
            rgb = frames_undist[fi_idx]
            objs = _scene_objects_for_frame(fi_idx)
            if objs:
                comp = render_scene_composite(renderer, assets_by_oid, objs, K, (h_img, w_img))
                frame_vis = compose_pose_overlay(
                    rgb,
                    objs,
                    comp,
                    fill_alpha=0.22,
                    edge_alpha=0.95,
                    edge_glow=True,
                    edge_thickness=2,
                    shade_mode="cad_color",
                    draw_axes=True,
                    meshes=assets_by_oid,
                    K=K,
                )
                # Draw compact world-locked 3D #ID + yaw tags slightly above cup center
                for obj in objs:
                    uv = K @ obj.t
                    u, v = int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))
                    if 10 <= u <= w_img - 10 and 54 <= v <= h_img - 10:
                        tag = obj.label
                        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
                        tx = u - tw // 2
                        ty = v - 16
                        if 2 <= tx and tx + tw < w_img - 2 and 48 <= ty - th:
                            col = obj.color or (0, 229, 255)
                            cv2.rectangle(frame_vis, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), (12, 16, 24), -1)
                            cv2.rectangle(frame_vis, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), col, 1)
                            cv2.putText(frame_vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (248, 252, 255), 1, cv2.LINE_AA)
            else:
                frame_vis = rgb.copy()

            # Clean HUD header
            cv2.rectangle(frame_vis, (0, 0), (w_img, 42), (12, 16, 24), -1)
            cv2.putText(
                frame_vis,
                f"SceneDex x Metric6D-Omni (../3pt) | f{fi_idx:03d} ({fi_idx/fps:.1f}s)",
                (10, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (240, 248, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_vis,
                f"6DoF Cups: {len(objs):2d} / {len(poses_records)} | Axes: R=+X(Logo) G=+Y B=+Z(Up)",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (110, 238, 175),
                1,
                cv2.LINE_AA,
            )

            if fi_idx in verify_kf_indices:
                verify_kf_imgs[fi_idx] = frame_vis.copy()

            assert proc.stdin is not None
            proc.stdin.write(cv2.cvtColor(frame_vis, cv2.COLOR_RGB2BGR).tobytes())
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg AR video failed: {err[-600:]}")

    # Save 6-keyframe verification grid
    kf_list = [verify_kf_imgs[k] for k in verify_kf_indices if k in verify_kf_imgs]
    if len(kf_list) >= 6:
        kf_grid = np.vstack([np.hstack(kf_list[:3]), np.hstack(kf_list[3:6])])
        cv2.imwrite(
            str(args.bundle_dir / "verify_6dof_keyframes.jpg"),
            cv2.cvtColor(kf_grid, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 93],
        )

    # 7. Render 3D Studio Orbit Reveal video (starting from wide shelf frame f148!)
    print("[Metric6D] Rendering 3D Studio Orbit Reveal video...")
    orbit_mp4 = args.bundle_dir / "noodle_6dof_orbit_3d.mp4"
    hero_fi = 148
    hero_rgb = frames_undist[hero_fi]
    # Include ALL 20 cups in the 3D orbit (even those just off the right edge of f148!)
    T_cw_hero = T_cam_shelf_mm[hero_fi]
    hero_objs = []
    for r in poses_records:
        R_co = T_cw_hero[:3, :3] @ np.asarray(r["R_shelf_obj"], dtype=np.float64)
        t_co = T_cw_hero[:3, :3] @ np.asarray(r["t_shelf_mm"], dtype=np.float64) + T_cw_hero[:3, 3]
        hero_objs.append(
            SceneObject(
                obj_id=sku_to_oid[r["sku"]],
                R=R_co,
                t=t_co,
                score=r["score_prob"],
                color=SKU_DISPLAY[r["sku"]][1],
                label=f"#{r['instance_id']}",
                track_id=r["instance_id"],
            )
        )
    centroid_cam = np.mean([o.t for o in hero_objs], axis=0)
    comp_hero = render_scene_composite(renderer, assets_by_oid, hero_objs, K, (h_img, w_img))
    overlay_hero = compose_pose_overlay(
        hero_rgb, hero_objs, comp_hero, fill_alpha=0.25, edge_alpha=0.95, edge_glow=True,
        edge_thickness=2, shade_mode="cad_color", draw_axes=True, meshes=assets_by_oid, K=K,
    )
    studio_hero = compose_studio_3d(
        hero_objs,
        comp_hero,
        K,
        centroid_orig=centroid_cam,
        T_virt_orig=np.eye(4, dtype=np.float64),
        shade_mode="cad_color",
        edge_alpha=0.35,
        draw_grid=True,
        grid_extent_mm=560.0,
        grid_y_offset_mm=290.0,
    )
    _draw_3d_axes(studio_hero, hero_objs, assets_by_oid, K, axis_scale=0.22, thickness=2)

    cmd_o = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w_img}x{h_img}", "-r", "30.0", "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(orbit_mp4),
    ]
    proc_o = subprocess.Popen(cmd_o, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    orbit_snaps = []
    try:
        # Phase 1 (24f): Real -> 6DoF AR overlay fade
        for i in range(24):
            a = smoothstep(i / 23.0)
            fr = np.clip(hero_rgb * (1.0 - a) + overlay_hero * a, 0, 255).astype(np.uint8)
            proc_o.stdin.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR).tobytes())
        # Phase 2 (24f): AR overlay -> Dark 3D Studio fade
        for i in range(24):
            a = smoothstep(i / 23.0)
            fr = np.clip(overlay_hero * (1.0 - a) + studio_hero * a, 0, 255).astype(np.uint8)
            proc_o.stdin.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR).tobytes())
        # Phase 3 (150f): Smooth 3D orbit revealing all 20 cups centered cleanly in studio frame
        v_dir0 = centroid_cam / max(float(np.linalg.norm(centroid_cam)), 1e-6)
        v_target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pan_axis = np.cross(v_dir0, v_target)
        pan_norm = float(np.linalg.norm(pan_axis))
        pan_angle = float(math.acos(np.clip(float(np.dot(v_dir0, v_target)), -1.0, 1.0)))
        pan_unit = pan_axis / pan_norm if pan_norm > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

        for i in range(150):
            u = i / 149.0
            env = math.sin(math.pi * u)  # 0 at start & end -> seamlessly returns to original camera!
            yaw = 48.0 * math.sin(2.0 * math.pi * u)
            pitch = 20.0 * env
            zoom = 1.0 - 0.42 * env  # zoom out smoothly to show all 20 cups across full shelf width
            T_vo = orbit_camera_transform(centroid_cam, yaw_deg=yaw, pitch_deg=pitch, zoom=zoom)
            # Smoothly pan optical axis toward centroid_cam so all 4 shelf rows float in frame center
            R_pan = Rotation.from_rotvec(pan_unit * (pan_angle * env)).as_matrix()
            T_pan = np.eye(4, dtype=np.float64)
            T_pan[:3, :3] = R_pan
            T_virt = T_pan @ T_vo
            o_virt = transform_objects(hero_objs, T_virt)
            c_virt = render_scene_composite(renderer, assets_by_oid, o_virt, K, (h_img, w_img))
            fr = compose_studio_3d(
                o_virt,
                c_virt,
                K,
                centroid_orig=centroid_cam,
                T_virt_orig=T_virt,
                shade_mode="cad_color",
                edge_alpha=0.32,
                draw_grid=True,
                grid_extent_mm=580.0,
                grid_y_offset_mm=310.0,
            )
            _draw_3d_axes(fr, o_virt, assets_by_oid, K, axis_scale=0.22, thickness=2)
            if i in (25, 55, 95, 125):
                orbit_snaps.append(fr.copy())
            proc_o.stdin.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR).tobytes())
        # Phase 4 (24f): Back to AR overlay
        for i in range(24):
            a = smoothstep(i / 23.0)
            fr = np.clip(studio_hero * (1.0 - a) + overlay_hero * a, 0, 255).astype(np.uint8)
            proc_o.stdin.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR).tobytes())
    finally:
        proc_o.stdin.close()
        err_o = proc_o.stderr.read().decode("utf-8", errors="replace") if proc_o.stderr else ""
        if proc_o.wait() != 0:
            raise RuntimeError(f"ffmpeg orbit video failed: {err_o[-600:]}")

    if orbit_snaps:
        cv2.imwrite(
            str(args.bundle_dir / "verify_6dof_orbit_views.jpg"),
            cv2.cvtColor(np.hstack(orbit_snaps), cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 93],
        )

    # 8. Save full structured 6DoF JSON report
    out_json = {
        "model": {
            "checkpoint": str(args.checkpoint),
            "model_name": ref_cfg.get("model_name", args.checkpoint.name),
            "backbone": ref_cfg.get("backbone"),
            "crop_size": crop_size,
            "ref_mode": "recon_mesh (1)",
            "hybrid_match": True,
        },
        "coordinate_frame": {
            "name": "shelf_metric_mm",
            "units": "mm",
            "axes": "+X right along shelf, +Y into shelf (viewer at -Y), +Z up (anti-gravity)",
            "object_canonical_axes": "+X front trademark logo, +Y left, +Z up toward lid (yaw=0 faces viewer -Y_shelf)",
            "mm_per_colmap_unit": round(float(bundle["mm_per_colmap_unit"]), 3),
        },
        "sku_dims_mm": bundle["sku_dims_mm"],
        "summary": {
            "num_cup_instances": len(poses_records),
            "mean_mask_iou": round(float(np.mean([r["mean_mask_iou"] for r in poses_records])), 4),
            "median_mask_iou": round(float(np.median([r["mean_mask_iou"] for r in poses_records])), 4),
            "mean_score_prob": round(float(np.mean([r["score_prob"] for r in poses_records])), 4),
            "mean_mv_pnp_inliers": round(float(np.mean([r["mv_pnp_inliers"] for r in poses_records])), 1),
            "pose_estimation_s": round(est_time, 1),
            "total_runtime_s": round(time.time() - t0, 1),
        },
        "outputs": {
            "ar_video_mp4": str(ar_mp4),
            "orbit_video_mp4": str(orbit_mp4),
            "scene_glb": str(scene_glb),
            "meshes_preview": str(meshes_dir / "sku_meshes_preview.jpg"),
            "verify_keyframes": str(args.bundle_dir / "verify_6dof_keyframes.jpg"),
            "verify_layout": str(args.bundle_dir / "verify_6dof_layout.jpg"),
            "verify_orbit_views": str(args.bundle_dir / "verify_6dof_orbit_views.jpg"),
        },
        "instances": poses_records,
    }
    (args.bundle_dir / "poses_6dof.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[Metric6D] ALL DONE in {time.time() - t0:.1f}s -> {args.bundle_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
