#!/usr/bin/env python3
"""Sharded multi-GPU Stage 4 3D mesh generator supporting Hybrid A (Hunyuan3D-Omni bbox + TripoSG).

Default backend (`--backend hybrid_a`):
  1. Extracts camera-0 aligned Stage 2 RGB-D 3D bounding-box proportions `[W_x, H_y, D_z]`
     in OpenGL Y-up (`+Z` toward view 0 camera) coordinates.
  2. Automatically pre-routes objects to `VAST-AI/TripoSG` when Stage 2 geometry is missing,
     degenerate along an axis (`min(bbox_norm) < 0.20` on non-flat categories such as glass
     coffee tables with unscanned legs), or belongs to organic foliage (`plant`, `flower`, ...).
  3. Generates all remaining objects with `tencent/Hunyuan3D-Omni` (`bbox`-conditioned, 1-shot,
     30 steps, octree 256) in one warm GPU pass; any Omni failure or severe flat-plane artifact
     on a non-flat category is automatically deferred to the `TripoSG` pass.
  4. Generates all pre-routed and deferred objects with `VAST-AI/TripoSG` (50 steps, MIT)
     in a single warm GPU pass.

Also supports `--backend omni_bbox`, `--backend triposg` (used by Stage 4d QA fallback), and
legacy `--backend hunyuan21` (100% CLI backward-compatible).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
HY3D_SHAPE_ROOT = REPO_ROOT / "playground" / "repos" / "Hunyuan3D-2.1" / "hy3dshape"
HY3D_OMNI_ROOT = REPO_ROOT / "playground" / "repos" / "Hunyuan3D-Omni"
TRIPOSG_ROOT = REPO_ROOT / "playground" / "repos" / "TripoSG"

from scenedex.pipeline.furniture_completion import build_furniture_scaffold_points

FLAT_ALLOWED_GEN_CATS: set[str] = {
    "tv",
    "painting",
    "poster",
    "picture",
    "picture frame",
    "sign",
    "clock",
    "mirror",
    "whiteboard",
    "board",
    "rug",
    "mat",
    "keyboard",
    "book",
    "stove",
    "radiator",
    "laptop",
    "shelf",
    "tray",
    "tablet",
    "cutting board",
    "monitor",
    "screen",
}

ORGANIC_FOLIAGE_KEYWORDS: tuple[str, ...] = (
    "plant",
    "foliage",
    "flower",
    "bouquet",
    "fern",
    "shrub",
    "tree",
    "bush",
    "bonsai",
    "succulent",
    "cactus",
)

ORGANIC_PLUSH_FIGURINE_KEYWORDS: tuple[str, ...] = (
    "teddy",
    "plush",
    "stuffed animal",
    "figurine",
    "doll",
    "statue",
)


def _resolve_path(p: str | Path | None) -> Path | None:
    if not p:
        return None
    pp = Path(p)
    return pp if pp.is_absolute() else (REPO_ROOT / pp)


def _top2_plane_area_fraction(mesh: trimesh.Trimesh) -> float:
    """Return fraction of total mesh surface area concentrated in its top-2 dominant normal planes.

    Single flat sheets score ~0.98; Objaverse crossed-card billboards (X-planes) score ~0.72-0.98;
    true organic 3D shapes (potted plants, foliage, curved furniture) score ~0.10-0.35.
    """
    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    fa = np.asarray(mesh.area_faces, dtype=np.float64)
    tot = float(fa.sum())
    if len(fn) == 0 or tot <= 1e-9:
        return 1.0
    rem = np.ones(len(fn), dtype=bool)
    frac_sum = 0.0
    for _ in range(2):
        idx = np.nonzero(rem)[0]
        if len(idx) == 0:
            break
        sub_n = fn[idx]
        sub_a = fa[idx]
        flip = (sub_n[:, 0] < 0) | ((sub_n[:, 0] == 0) & (sub_n[:, 1] < 0))
        sub_n = np.where(flip[:, None], -sub_n, sub_n)
        q = np.round(sub_n * 12.0).astype(int)
        uniq, inv = np.unique(q, axis=0, return_inverse=True)
        sums = np.bincount(inv, weights=sub_a)
        best_u = uniq[int(np.argmax(sums))].astype(np.float64)
        best_u /= max(float(np.linalg.norm(best_u)), 1e-8)
        hit = np.abs(fn @ best_u) > 0.96
        frac_sum += float(fa[hit & rem].sum()) / tot
        rem &= ~hit
    return float(frac_sum)


def _mesh_pca_flatness(mesh: trimesh.Trimesh) -> float:
    vc = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vc) < 30:
        return 0.0
    vc = vc - vc.mean(axis=0, keepdims=True)
    if len(vc) > 6000:
        vc = vc[np.linspace(0, len(vc) - 1, 6000, dtype=int)]
    sv = np.linalg.svd(vc, compute_uv=False)
    return float(sv[2] / max(sv[0], 1e-8))


def _has_flat_or_slab_artifact(mesh: trimesh.Trimesh, category: str = "") -> tuple[bool, str]:
    """Detect Hunyuan3D flat-plane (tilted sheets), crossed-card billboards, or ground-slab hallucinations."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) < 100:
        return True, "too_few_verts"
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ext = hi - lo
    if ext[1] < 1e-4:
        return True, "zero_height"

    # 1. Ground-slab check (>45% vertices concentrated in bottom 8% of Y)
    y_cut = lo[1] + 0.08 * ext[1]
    bottom_frac = float(np.mean(verts[:, 1] <= y_cut))
    aspect_flat = max(ext[0], ext[2]) / max(ext[1], 1e-6)
    if (bottom_frac > 0.45 and aspect_flat > 3.2) or (bottom_frac > 0.65):
        return True, f"ground_slab(bot={bottom_frac:.2f})"

    cat_l = (category or "").strip().lower()
    if cat_l not in FLAT_ALLOWED_GEN_CATS:
        # 2. Rotation-invariant PCA flat-sheet check (catches 45°-tilted flat cardboard planes!)
        flat_ratio = _mesh_pca_flatness(mesh)
        if flat_ratio < 0.085:
            return True, f"flat_plane(pca_s2/s0={flat_ratio:.3f})"

        # 3. Crossed-billboard (X-card) hallucination check (common on Objaverse plants/foliage!):
        #    >64% of total surface area lies in just 2 flat planes AND mesh is hollow/low-fill.
        p2_frac = _top2_plane_area_fraction(mesh)
        vol = abs(float(mesh.volume)) if mesh.is_watertight else 0.0
        try:
            hull_vol = max(1e-6, abs(float(mesh.convex_hull.volume)))
        except Exception:
            hull_vol = 1.0
        fill = vol / hull_vol
        if p2_frac > 0.64 and fill < 0.18:
            return True, f"crossed_billboard(top2_plane={p2_frac:.2f},fill={fill:.2f})"

    return False, ""


TALL_UPRIGHT_SYMMETRIC_CATS: frozenset[str] = frozenset(
    {
        "trash can",
        "wastebasket",
        "garbage can",
        "bin",
        "recycle bin",
        "toilet brush",
        "bucket",
        "vase",
        "floor lamp",
        "bottle",
        "jar",
        "pitcher",
        "kettle",
        "flowerpot",
    }
)


def _straighten_tall_upright_canonical(mesh: trimesh.Trimesh, category: str) -> trimesh.Trimesh:
    """Level accidental camera-pitch lean (4°..40°) on tall upright cylindrical/symmetric canonical meshes."""
    cat_l = (category or "").strip().lower()
    if cat_l not in TALL_UPRIGHT_SYMMETRIC_CATS or len(mesh.vertices) < 50:
        return mesh
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    vc = verts - verts.mean(axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(vc, full_matrices=False)
    if svals[1] < 1e-6 or float(svals[0] / svals[1]) < 1.22:
        return mesh
    axis = vt[0]
    y_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if float(np.dot(axis, y_up)) < 0.0:
        axis = -axis
    cos_a = float(np.clip(np.dot(axis, y_up), -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_a)))
    if not (4.0 <= angle_deg <= 40.0):
        return mesh
    rot_axis = np.cross(axis, y_up)
    rn = float(np.linalg.norm(rot_axis))
    if rn < 1e-6:
        return mesh
    rot_axis /= rn
    from scipy.spatial.transform import Rotation

    R = Rotation.from_rotvec(rot_axis * float(np.arccos(cos_a))).as_matrix()
    out = mesh.copy()
    v_new = (verts - verts.mean(axis=0, keepdims=True)) @ R.T
    bounds = np.vstack([v_new.min(axis=0), v_new.max(axis=0)])
    center = 0.5 * (bounds[0] + bounds[1])
    max_ext = float(np.max(bounds[1] - bounds[0]))
    if max_ext > 1e-6:
        v_new = (v_new - center[None, :]) / max_ext
    out.vertices = v_new
    _ = out.vertex_normals
    return out


def _prune_disconnected_shards(
    mesh: trimesh.Trimesh,
    *,
    min_faces: int = 30,
    min_ratio: float = 0.02,
) -> trimesh.Trimesh:
    """Remove tiny disconnected debris components while preserving intact multi-part structures."""
    if len(mesh.faces) == 0 or len(mesh.faces) > 120000:
        return mesh
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh
    parts.sort(key=lambda m: len(m.faces), reverse=True)
    max_f = len(parts[0].faces)
    thresh = max(int(min_faces), int(min_ratio * max_f))
    kept = [p for p in parts if len(p.faces) >= thresh]
    if not kept:
        kept = [parts[0]]
    out = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    out.remove_unreferenced_vertices()
    return out


def _check_mesh_fragmentation(mesh: trimesh.Trimesh) -> tuple[bool, int, float]:
    """Detect shattered non-watertight triangle soups (dozens of loose shards or fractured main body)."""
    n_f = int(len(mesh.faces))
    if n_f == 0:
        return True, 0, 0.0
    if mesh.is_watertight or n_f > 60000:
        return False, 1, 1.0
    try:
        parts = mesh.split(only_watertight=False)
    except Exception:
        return False, 1, 1.0
    n_c = len(parts)
    if n_c <= 1:
        return False, 1, 1.0
    max_f = max(len(p.faces) for p in parts)
    main_ratio = float(max_f) / max(float(n_f), 1.0)
    is_frag = bool((n_c > 35) or (n_c >= 6 and main_ratio < 0.55))
    return is_frag, n_c, main_ratio


def _clean_and_simplify(
    mesh: trimesh.Trimesh,
    target_faces: int = 25000,
    category: str = "",
) -> trimesh.Trimesh:
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)

    mesh = _prune_disconnected_shards(mesh, min_faces=40, min_ratio=0.03)
    if len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        except Exception:
            pass
    # Quadric decimation on thin open shells can fracture triangles into dozens of loose micro-shards;
    # run a second post-decimation cleanup pass so exported meshes stay structurally clean.
    mesh = _prune_disconnected_shards(mesh, min_faces=30, min_ratio=0.02)
    mesh.remove_unreferenced_vertices()

    bounds = mesh.bounds
    center = 0.5 * (bounds[0] + bounds[1])
    max_ext = float(np.max(bounds[1] - bounds[0]))
    if max_ext > 1e-6:
        mesh.apply_translation(-center)
        mesh.apply_scale(1.0 / max_ext)
    if category:
        mesh = _straighten_tall_upright_canonical(mesh, category)
    _ = mesh.vertex_normals
    return mesh


def _load_amodal_prior(item: dict[str, Any]) -> dict[str, Any] | None:
    """Load active Stage 3a+5a amodal completion prior from manifest entry or views_bundle.json."""
    ap = item.get("amodal_prior")
    if isinstance(ap, dict) and ap.get("active"):
        return ap
    bundle_p = _resolve_path(item.get("bundle_path"))
    if bundle_p is not None and bundle_p.is_file():
        try:
            bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
            ap2 = bundle.get("amodal_prior")
            if isinstance(ap2, dict) and ap2.get("active"):
                return ap2
        except Exception:
            pass
    return None


def _sample_observed_apron_and_basin_colors(item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Sample real exterior apron color (lower outer vertical zone) & bright basin color from Stage 2 PCD."""
    apron_rgb = np.array([175.0, 162.0, 146.0], dtype=np.float64)
    basin_rgb = np.array([244.0, 244.0, 246.0], dtype=np.float64)
    ply_p = _resolve_path(item.get("stage2_ply"))
    if ply_p is None or not ply_p.is_file():
        return apron_rgb, basin_rgb
    try:
        pc = trimesh.load(str(ply_p), process=False)
        pts = np.asarray(pc.vertices, dtype=np.float64)
        if not hasattr(pc, "colors") or pc.colors is None or len(pc.colors) != len(pts) or len(pts) < 20:
            return apron_rgb, basin_rgb
        cols = np.asarray(pc.colors)[:, :3].astype(np.float64)
        z_lo, z_hi = np.percentile(pts[:, 2], [5.0, 95.0])
        z_span = max(0.10, float(z_hi - z_lo))
        # Lower 60% vertical points capture the tiled/panelled exterior apron skirt
        low_mask = pts[:, 2] <= (z_lo + 0.60 * z_span)
        lum = 0.299 * cols[:, 0] + 0.587 * cols[:, 1] + 0.114 * cols[:, 2]
        # Exclude pure-white towel pixels (very high luminance) when estimating tiled apron color
        apron_cand = cols[low_mask & (lum < 215.0) & (lum > 40.0)]
        if len(apron_cand) >= 30:
            apron_rgb = np.median(apron_cand, axis=0)
        # Brightest quartile near upper rim/basin estimates the acrylic/porcelain color
        bright_cand = cols[lum >= np.percentile(lum, 78)]
        if len(bright_cand) >= 30 and float(np.median(lum[lum >= np.percentile(lum, 78)])) >= 195.0:
            basin_rgb = np.clip(np.median(bright_cand, axis=0) * 1.03, 225.0, 250.0)
    except Exception:
        pass
    return apron_rgb, basin_rgb


def synthesize_amodal_builtin_bathtub_mesh(
    length_m: float,
    width_m: float,
    height_m: float,
    *,
    apron_rgb: tuple[int, int, int] | np.ndarray = (176, 162, 146),
    basin_rgb: tuple[int, int, int] | np.ndarray = (244, 244, 246),
    target_faces: int = 25000,
    grid_res: int = 128,
) -> trimesh.Trimesh:
    """Synthesize a smooth, watertight built-in alcove bathtub mesh in OpenGL Y-up (+Z = open front apron).

    Normalized to unit max extent (same canonical convention as Hunyuan3D-Omni / TripoSG) with exact
    [length_m, height_m, width_m] aspect ratios and semantic vertex colors (glossy white concave inner
    basin + ergonomic reclining backrest + rounded rim + real-color tiled front apron skirt).
    """
    from skimage.measure import marching_cubes

    L = float(np.clip(length_m, 0.90, 2.60))
    W = float(np.clip(width_m, 0.52, 1.35))
    H = float(np.clip(height_m, 0.38, 0.85))
    hx, hy, hz = 0.5 * L, 0.5 * H, 0.5 * W

    pad = 0.045
    nx = int(grid_res)
    ny = max(48, int(round(grid_res * (H + 2 * pad) / (L + 2 * pad))))
    nz = max(56, int(round(grid_res * (W + 2 * pad) / (L + 2 * pad))))

    xs = np.linspace(-hx - pad, hx + pad, nx, dtype=np.float32)
    ys = np.linspace(-hy - pad, hy + pad, ny, dtype=np.float32)
    zs = np.linspace(-hz - pad, hz + pad, nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # 1. Outer built-in surround with softly rounded edges + subtle 6mm acrylic rim overhang over front apron
    r_out = 0.012
    # Slightly inset the lower front apron below the 4.5cm acrylic top rim lip for crisp architectural detail
    apron_inset = np.where((Z > 0.0) & (Y < hy - 0.042), 0.007, 0.0).astype(np.float32)
    hz_eff = np.maximum(0.10, hz - apron_inset)
    qx = np.abs(X) - (hx - r_out)
    qy = np.abs(Y) - (hy - r_out)
    qz = np.abs(Z) - (hz_eff - r_out)
    d_outer = (
        np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
        + np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
        - r_out
    )

    # 2. Sculpted concave inner acrylic basin cavity (sloped ergonomic backrest on -X, steeper drain end on +X)
    y_bot = -hy + max(0.09, 0.17 * H)
    u_y = np.clip((Y - y_bot) / max(hy - y_bot, 0.10), 0.0, 1.0)
    rim_side = min(0.068, 0.11 * W)
    rim_end = min(0.078, 0.06 * L)
    taper_backrest = min(0.18, 0.11 * L) * (1.0 - u_y)
    taper_drain_end = 0.035 * (1.0 - u_y)
    taper_side = min(0.055, 0.08 * W) * (1.0 - u_y)

    x_lo = -hx + rim_end + taper_backrest
    x_hi = hx - rim_end - taper_drain_end
    z_lo = -hz + rim_side + taper_side
    z_hi = hz - rim_side - taper_side

    r_corner = min(0.095, 0.28 * max(0.12, W - 2 * rim_side))
    cx = 0.5 * (x_lo + x_hi)
    cz = 0.5 * (z_lo + z_hi)
    rx = np.maximum(0.04, 0.5 * (x_hi - x_lo) - r_corner)
    rz = np.maximum(0.04, 0.5 * (z_hi - z_lo) - r_corner)
    dx_c = np.abs(X - cx) - rx
    dz_c = np.abs(Z - cz) - rz
    d_xy = (
        np.sqrt(np.maximum(dx_c, 0.0) ** 2 + np.maximum(dz_c, 0.0) ** 2)
        + np.minimum(np.maximum(dx_c, dz_c), 0.0)
        - r_corner
    )

    r_bot = min(0.075, 0.20 * (hy - y_bot))
    dy_bot = (y_bot + r_bot) - Y
    d_cav = (
        np.sqrt(np.maximum(d_xy + r_bot, 0.0) ** 2 + np.maximum(dy_bot, 0.0) ** 2)
        + np.minimum(np.maximum(d_xy + r_bot, dy_bot), 0.0)
        - r_bot
    )

    # Smooth boolean subtraction (outer \ cavity) with rounded 1.4cm acrylic rim lip
    k_rim = 0.014
    sdf = 0.5 * (d_outer - d_cav + np.sqrt((d_outer + d_cav) ** 2 + k_rim * k_rim))

    spacing = (float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0]))
    verts_raw, faces_raw, _, _ = marching_cubes(sdf, level=0.0, spacing=spacing)
    verts_m = verts_raw.astype(np.float64) + np.array([float(xs[0]), float(ys[0]), float(zs[0])], dtype=np.float64)
    mesh = trimesh.Trimesh(vertices=verts_m, faces=faces_raw.astype(np.int64), process=True)
    if mesh.volume < 0:
        mesh.invert()
    cleaned = _clean_and_simplify(mesh, target_faces=target_faces)

    # Assign crisp semantic vertex colors in canonical space (front apron = real tile color; rim & basin = glossy white; drain = chrome)
    v = np.asarray(cleaned.vertices, dtype=np.float64)
    max_dim = max(L, W, H)
    v_m = v * max_dim
    apron_u8 = np.clip(np.round(np.asarray(apron_rgb, dtype=np.float64)), 0, 255).astype(np.uint8)
    basin_u8 = np.clip(np.round(np.asarray(basin_rgb, dtype=np.float64)), 0, 255).astype(np.uint8)
    chrome_u8 = np.array([172, 178, 184], dtype=np.uint8)

    vcols = np.empty((len(v), 4), dtype=np.uint8)
    vcols[:, :3] = basin_u8
    vcols[:, 3] = 255

    # Outer front apron skirt (+Z face below top acrylic rim) & outer side walls below rim
    is_front_apron = (v_m[:, 2] > hz - 0.032) & (v_m[:, 1] < hy - 0.044)
    is_outer_side = (
        ((v_m[:, 2] < -hz + 0.020) | (np.abs(v_m[:, 0]) > hx - 0.020))
        & (v_m[:, 1] < hy - 0.044)
    )
    vcols[is_front_apron | is_outer_side, :3] = apron_u8

    # Subtle brushed-chrome drain ring on basin floor near +X end & overflow disc on +X inner wall
    drain_x = hx - rim_end - 0.20
    is_drain = (np.hypot(v_m[:, 0] - drain_x, v_m[:, 2]) < 0.038) & (v_m[:, 1] < y_bot + 0.035)
    is_overflow = (
        (v_m[:, 0] > hx - rim_end - 0.07)
        & (v_m[:, 0] < hx - rim_end + 0.02)
        & (np.hypot(v_m[:, 2], v_m[:, 1] - (hy - 0.13)) < 0.036)
    )
    vcols[is_drain | is_overflow, :3] = chrome_u8
    cleaned.visual = trimesh.visual.ColorVisuals(mesh=cleaned, vertex_colors=vcols)
    _ = cleaned.vertex_normals
    return cleaned


def synthesize_amodal_builtin_cabinet_mesh(
    length_m: float,
    width_m: float,
    height_m: float,
    *,
    body_rgb: tuple[int, int, int] | np.ndarray = (180, 174, 165),
    is_upper: bool = False,
    is_vanity: bool = False,
    target_faces: int = 25000,
    grid_res: int = 96,
) -> trimesh.Trimesh:
    """Synthesize a crisp, watertight full-depth 3D built-in cabinet / vanity in OpenGL Y-up (+Z = front).

    Supports:
      - Wall-mounted bathroom vanity (`is_vanity=True`): chamfered solid box + horizontal two-drawer reveal.
      - Upper kitchen wall cabinet (`is_upper=True`): solid full-depth box + recessed front door perimeter
        grooves (1..3 doors by width) + sleek vertical front bar handle(s).
      - Floor-standing kitchen base cabinet (default): solid full-depth box + 8cm recessed front toe-kick
        plinth + upper drawer reveal + vertical door seams + sleek front bar handles.
    """
    from skimage.measure import marching_cubes

    L = float(np.clip(length_m, 0.28, 2.60))
    W = float(np.clip(width_m, 0.24, 0.90))
    H = float(np.clip(height_m, 0.25, 2.40))
    hx, hy, hz = 0.5 * L, 0.5 * H, 0.5 * W

    pad = 0.032
    nx = int(grid_res)
    ny = max(44, int(round(grid_res * (H + 2 * pad) / max(L, H, W) * 1.0)))
    nz = max(40, int(round(grid_res * (W + 2 * pad) / max(L, H, W) * 1.0)))
    nx = max(44, int(round(grid_res * (L + 2 * pad) / max(L, H, W) * 1.0)))
    xs = np.linspace(-hx - pad, hx + pad, nx, dtype=np.float32)
    ys = np.linspace(-hy - pad, hy + pad, ny, dtype=np.float32)
    zs = np.linspace(-hz - pad, hz + pad, nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    r_bevel = 0.008
    qx = np.abs(X) - (hx - r_bevel)
    qy = np.abs(Y) - (hy - r_bevel)
    qz = np.abs(Z) - (hz - r_bevel)
    sdf = (
        np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
        + np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
        - r_bevel
    )

    if is_vanity:
        # Clean horizontal middle reveal groove for double-drawer floating vanity
        g_y = np.abs(Y) - 0.008
        g_z = (hz - 0.012) - Z
        g_x = np.abs(X) - (hx - 0.014)
        sdf = np.maximum(sdf, -np.maximum(np.maximum(g_y, g_z), g_x))
    else:
        # Optional recessed bottom-front toe-kick plinth on floor-standing kitchen base cabinets
        kick_h = 0.08 if (not is_upper and H >= 0.55) else 0.0
        if kick_h > 0.0:
            tk_y = Y - (-hy + kick_h)
            tk_z = (hz - 0.045) - Z
            tk_x = np.abs(X) - (hx + 0.02)
            sdf = np.maximum(sdf, -np.maximum(np.maximum(tk_y, tk_z), tk_x))

        # Front door/drawer face reveal grooves on +Z
        y_door_bot = -hy + kick_h + 0.014
        y_door_top = hy - 0.014
        if not is_upper and H >= 0.58:
            # Horizontal top-drawer split groove at 78% height
            y_split = y_door_bot + 0.76 * (y_door_top - y_door_bot)
            d_hsplit = np.maximum(np.maximum(np.abs(Y - y_split) - 0.006, (hz - 0.011) - Z), np.abs(X) - (hx - 0.012))
            sdf = np.maximum(sdf, -d_hsplit)
        else:
            y_split = y_door_top

        # Vertical door seam splits (1 door <0.72m, 2 doors <1.35m, 3 doors >=1.35m)
        n_doors = 1 if L < 0.72 else (2 if L < 1.35 else 3)
        door_w = L / float(n_doors)
        for d_i in range(1, n_doors):
            sx = -hx + d_i * door_w
            d_vsplit = np.maximum(
                np.maximum(np.abs(X - sx) - 0.006, (hz - 0.011) - Z),
                np.maximum(y_door_bot - Y, Y - y_split),
            )
            sdf = np.maximum(sdf, -d_vsplit)

        # Sleek protruding bar handle(s) on +Z front door(s) for unmistakable cabinet silhouette
        h_len = min(0.18, 0.28 * max(0.25, y_split - y_door_bot))
        h_cy = (y_door_bot + 0.22 * (y_split - y_door_bot)) if is_upper else (y_split - 0.22 * (y_split - y_door_bot))
        for d_i in range(n_doors):
            x_left = -hx + d_i * door_w
            x_right = x_left + door_w
            hx_bar = (x_right - 0.055) if (d_i % 2 == 0) else (x_left + 0.055)
            bx = np.abs(X - hx_bar) - 0.009
            by = np.abs(Y - h_cy) - (0.5 * h_len)
            bz = np.abs(Z - (hz + 0.014)) - 0.016
            d_bar = np.maximum(np.maximum(bx, by), bz)
            sdf = np.minimum(sdf, d_bar)

    spacing = ((xs[-1] - xs[0]) / (nx - 1), (ys[-1] - ys[0]) / (ny - 1), (zs[-1] - zs[0]) / (nz - 1))
    verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=spacing)
    verts = verts + np.array([xs[0], ys[0], zs[0]], dtype=np.float64)[None, :]
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    cleaned = _clean_and_simplify(mesh, target_faces=target_faces)
    col_u8 = np.clip(np.round(np.asarray(body_rgb, dtype=np.float64)), 0, 255).astype(np.uint8)
    rgba = np.array([col_u8[0], col_u8[1], col_u8[2], 255], dtype=np.uint8)
    cleaned.visual = trimesh.visual.ColorVisuals(
        mesh=cleaned, vertex_colors=np.tile(rgba, (len(cleaned.vertices), 1))
    )
    _ = cleaned.vertex_normals
    return cleaned


def synthesize_amodal_builtin_vanity_mesh(
    length_m: float,
    width_m: float,
    height_m: float,
    *,
    body_rgb: tuple[int, int, int] | np.ndarray = (118, 96, 68),
    target_faces: int = 25000,
    grid_res: int = 96,
) -> trimesh.Trimesh:
    """Backwards-compatible alias for double-drawer floating bathroom vanity cabinet."""
    return synthesize_amodal_builtin_cabinet_mesh(
        length_m, width_m, height_m, body_rgb=body_rgb, is_upper=False, is_vanity=True,
        target_faces=target_faces, grid_res=grid_res,
    )


def synthesize_amodal_builtin_washer_mesh(
    length_m: float,
    width_m: float,
    height_m: float,
    *,
    body_rgb: tuple[int, int, int] | np.ndarray = (232, 230, 226),
    target_faces: int = 25000,
    grid_res: int = 104,
) -> trimesh.Trimesh:
    """Synthesize a crisp, watertight full-depth 3D front-load washing machine in OpenGL Y-up (+Z = front).

    Features full rectangular 6-sided housing, protruding circular drum door bezel with recessed glass
    porthole cavity on +Z, upper horizontal control fascia groove, detergent drawer seam, and program dial.
    """
    from skimage.measure import marching_cubes

    L = float(np.clip(length_m, 0.45, 0.90))
    W = float(np.clip(width_m, 0.42, 0.85))
    H = float(np.clip(height_m, 0.65, 1.05))
    hx, hy, hz = 0.5 * L, 0.5 * H, 0.5 * W

    pad = 0.045
    max_s = max(L, W, H) + 2 * pad
    nx = max(48, int(round(grid_res * (L + 2 * pad) / max_s)))
    ny = max(56, int(round(grid_res * (H + 2 * pad) / max_s)))
    nz = max(48, int(round(grid_res * (W + 2 * pad) / max_s)))
    xs = np.linspace(-hx - pad, hx + pad, nx, dtype=np.float32)
    ys = np.linspace(-hy - pad, hy + pad, ny, dtype=np.float32)
    zs = np.linspace(-hz - pad, hz + pad, nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # 1. Full chamfered rectangular washer housing
    r_b = 0.012
    qx = np.abs(X) - (hx - r_b)
    qy = np.abs(Y) - (hy - r_b)
    qz = np.abs(Z) - (hz - r_b)
    sdf = (
        np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
        + np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
        - r_b
    )

    # 2. Upper control fascia horizontal groove (~80% height) + detergent drawer vertical split on left
    y_ctrl = hy - max(0.11, 0.17 * H)
    d_hctrl = np.maximum(np.maximum(np.abs(Y - y_ctrl) - 0.005, (hz - 0.010) - Z), np.abs(X) - (hx - 0.010))
    sdf = np.maximum(sdf, -d_hctrl)
    x_det = -hx + 0.34 * L
    d_vdet = np.maximum(
        np.maximum(np.abs(X - x_det) - 0.005, (hz - 0.010) - Z),
        np.maximum(y_ctrl - Y, Y - (hy - 0.010)),
    )
    sdf = np.maximum(sdf, -d_vdet)

    # 3. Circular program dial knob centered on upper control strip
    y_dial = 0.5 * (y_ctrl + hy)
    r_dial = np.hypot(X, Y - y_dial)
    d_dial = np.maximum(r_dial - 0.026, np.abs(Z - (hz + 0.012)) - 0.016)
    sdf = np.minimum(sdf, d_dial)

    # 4. Sculpted circular front-load drum porthole door bezel (outer raised ring + recessed inner bowl)
    y_drum = -0.05 * H
    r_outer = min(0.37 * L, 0.31 * H)
    r_inner = 0.68 * r_outer
    r_xy = np.hypot(X, Y - y_drum)
    # Raised outer door bezel protruding 2.8cm past +Z front face
    d_bezel = np.maximum(r_xy - r_outer, np.abs(Z - (hz + 0.014)) - 0.022)
    sdf = np.minimum(sdf, d_bezel)
    # Recessed circular inner glass porthole cavity (4.5cm deep into front face)
    d_cavity = np.maximum(r_xy - r_inner, (hz - 0.042) - Z)
    sdf = np.maximum(sdf, -d_cavity)

    spacing = ((xs[-1] - xs[0]) / (nx - 1), (ys[-1] - ys[0]) / (ny - 1), (zs[-1] - zs[0]) / (nz - 1))
    verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=spacing)
    verts = verts + np.array([xs[0], ys[0], zs[0]], dtype=np.float64)[None, :]
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    cleaned = _clean_and_simplify(mesh, target_faces=target_faces)
    col_u8 = np.clip(np.round(np.asarray(body_rgb, dtype=np.float64)), 0, 255).astype(np.uint8)
    rgba = np.array([col_u8[0], col_u8[1], col_u8[2], 255], dtype=np.uint8)
    cleaned.visual = trimesh.visual.ColorVisuals(
        mesh=cleaned, vertex_colors=np.tile(rgba, (len(cleaned.vertices), 1))
    )
    _ = cleaned.vertex_normals
    return cleaned


def synthesize_amodal_builtin_appliance_mesh(
    length_m: float,
    width_m: float,
    height_m: float,
    *,
    kind: str = "oven",
    body_rgb: tuple[int, int, int] | np.ndarray = (90, 90, 94),
    target_faces: int = 25000,
    grid_res: int = 96,
) -> trimesh.Trimesh:
    """Synthesize a crisp, watertight full-depth 3D built-in oven, dishwasher, or refrigerator (+Z = front)."""
    from skimage.measure import marching_cubes

    L = float(np.clip(length_m, 0.38, 1.25))
    W = float(np.clip(width_m, 0.38, 0.95))
    H = float(np.clip(height_m, 0.42, 2.30))
    hx, hy, hz = 0.5 * L, 0.5 * H, 0.5 * W

    pad = 0.04
    max_s = max(L, W, H) + 2 * pad
    nx = max(44, int(round(grid_res * (L + 2 * pad) / max_s)))
    ny = max(48, int(round(grid_res * (H + 2 * pad) / max_s)))
    nz = max(44, int(round(grid_res * (W + 2 * pad) / max_s)))
    xs = np.linspace(-hx - pad, hx + pad, nx, dtype=np.float32)
    ys = np.linspace(-hy - pad, hy + pad, ny, dtype=np.float32)
    zs = np.linspace(-hz - pad, hz + pad, nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    r_b = 0.010
    qx = np.abs(X) - (hx - r_b)
    qy = np.abs(Y) - (hy - r_b)
    qz = np.abs(Z) - (hz - r_b)
    sdf = (
        np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
        + np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
        - r_b
    )

    k = (kind or "oven").strip().lower()
    if k == "refrigerator":
        # Upper fridge / lower freezer horizontal split seam + side handles
        y_sp = -0.10 * H
        d_sp = np.maximum(np.maximum(np.abs(Y - y_sp) - 0.008, (hz - 0.014) - Z), np.abs(X) - (hx - 0.008))
        sdf = np.maximum(sdf, -d_sp)
        for hy_c in (y_sp + 0.18 * H, y_sp - 0.16 * H):
            d_h = np.maximum(
                np.maximum(np.abs(X - (-hx + 0.05)) - 0.012, np.abs(Y - hy_c) - 0.11),
                np.abs(Z - (hz + 0.016)) - 0.018,
            )
            sdf = np.minimum(sdf, d_h)
    else:
        # Built-in oven / dishwasher: upper control fascia + recessed front window + horizontal bar handle
        y_ctrl = hy - max(0.09, 0.18 * H)
        d_hc = np.maximum(np.maximum(np.abs(Y - y_ctrl) - 0.006, (hz - 0.012) - Z), np.abs(X) - (hx - 0.010))
        sdf = np.maximum(sdf, -d_hc)
        # Protruding horizontal bar handle right below control fascia
        d_bar = np.maximum(
            np.maximum(np.abs(X) - (0.72 * hx), np.abs(Y - (y_ctrl - 0.055)) - 0.012),
            np.abs(Z - (hz + 0.022)) - 0.016,
        )
        sdf = np.minimum(sdf, d_bar)
        if k == "oven":
            # Recessed glass viewing window in center of oven door
            y_win_c = -0.08 * H
            d_win = np.maximum(
                np.maximum(np.abs(X) - (0.66 * hx), np.abs(Y - y_win_c) - (0.24 * H)),
                (hz - 0.016) - Z,
            )
            sdf = np.maximum(sdf, -d_win)

    spacing = ((xs[-1] - xs[0]) / (nx - 1), (ys[-1] - ys[0]) / (ny - 1), (zs[-1] - zs[0]) / (nz - 1))
    verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=spacing)
    verts = verts + np.array([xs[0], ys[0], zs[0]], dtype=np.float64)[None, :]
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    cleaned = _clean_and_simplify(mesh, target_faces=target_faces)
    col_u8 = np.clip(np.round(np.asarray(body_rgb, dtype=np.float64)), 0, 255).astype(np.uint8)
    rgba = np.array([col_u8[0], col_u8[1], col_u8[2], 255], dtype=np.uint8)
    cleaned.visual = trimesh.visual.ColorVisuals(
        mesh=cleaned, vertex_colors=np.tile(rgba, (len(cleaned.vertices), 1))
    )
    _ = cleaned.vertex_normals
    return cleaned


def _amodal_observed_depth_m(amodal_prior: dict[str, Any]) -> float:
    """Measure observed Stage 2 thickness perpendicular to open_face_direction."""
    obs = amodal_prior.get("observed_manhattan_box")
    if not isinstance(obs, (list, tuple)) or len(obs) != 6:
        return 9.9
    odx = abs(float(obs[1]) - float(obs[0]))
    ody = abs(float(obs[3]) - float(obs[2]))
    open_dir = str(amodal_prior.get("open_face_direction") or "").strip().upper()
    if open_dir in {"+X", "-X"}:
        return odx
    if open_dir in {"+Y", "-Y"}:
        return ody
    return min(odx, ody)


def should_use_amodal_parametric_fixture(item: dict[str, Any], amodal_prior: dict[str, Any] | None) -> bool:
    """Return True when an amodal-reasoned built-in fixture/appliance should use clean parametric synthesis."""
    if not isinstance(amodal_prior, dict) or not amodal_prior.get("active"):
        return False
    cat_l = str(amodal_prior.get("true_category") or item.get("category") or "").strip().lower()
    mtype = str(amodal_prior.get("mounting_type") or "").strip().lower()
    exp_vol = float(amodal_prior.get("expansion_volume_ratio", 1.0))
    all_part = bool(amodal_prior.get("all_views_partial", False))
    min_occ = float(amodal_prior.get("min_fg_occ_ratio", 0.0))
    obs_d = _amodal_observed_depth_m(amodal_prior)
    if cat_l == "bathtub":
        return bool(
            mtype in {"built_in_alcove", "built_in_wall"}
            or exp_vol >= 1.45
            or all_part
            or min_occ >= 0.18
        )
    if cat_l in {"washer", "washing machine"}:
        return bool(
            mtype in {"built_in_wall", "built_in_alcove", "floor_standing"}
            and (exp_vol >= 1.35 or obs_d < 0.42)
        )
    is_cab_variant = any(k in cat_l for k in ("cabinet", "vanity", "wardrobe", "cupboard")) and ("tv" not in cat_l)
    if is_cab_variant:
        return bool(
            mtype in {"wall_mounted", "built_in_wall", "built_in_alcove", "floor_standing"}
            and (exp_vol >= 1.30 or obs_d < 0.32)
        )
    if cat_l in {"oven", "dishwasher", "refrigerator"}:
        return bool(
            mtype in {"built_in_wall", "built_in_alcove", "floor_standing"}
            and (exp_vol >= 1.55 or obs_d < 0.34)
        )
    return False


def extract_camera_aligned_stage2_bbox(item: dict[str, Any]) -> tuple[np.ndarray | None, int]:
    """Compute 3D aspect ratio `[W_x, H_y, D_z]` in camera-0 OpenGL Y-up (`+Z` toward cam) frame.

    When an active Stage 3a+5a `amodal_prior` exists, uses the reasoned COMPLETE amodal 3D OBB
    instead of the truncated Stage 2 partial point cloud so Hunyuan3D-Omni generates the full object.
    """
    bundle_p = _resolve_path(item.get("bundle_path"))
    ply_p = _resolve_path(item.get("stage2_ply"))
    if bundle_p is None or not bundle_p.is_file():
        return None, 0

    try:
        bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
        views = bundle.get("views") or []
        if not views or "T_c2w" not in views[0]:
            return None, 0
        T_c2w = np.asarray(views[0]["T_c2w"], dtype=np.float64)
        cam_pos = T_c2w[:3, 3]
    except Exception:
        return None, 0

    # Prefer active Stage 3a+5a amodal completion OBB over partial Stage 2 point cloud!
    amodal_prior = _load_amodal_prior(item)
    if amodal_prior is not None and isinstance(amodal_prior.get("obb"), dict):
        try:
            aobb = amodal_prior["obb"]
            ctr_w = np.asarray(aobb["center"], dtype=np.float64)
            ext_a = np.asarray(aobb["extent"], dtype=np.float64)
            R_a = np.asarray(aobb["rotation"], dtype=np.float64)
            signs = np.array(
                [[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)],
                dtype=np.float64,
            )
            corners_w = (signs * ext_a[None, :]) @ R_a.T + ctr_w[None, :]
            z_w = cam_pos - ctr_w
            z_w[2] = 0.0
            zn = float(np.linalg.norm(z_w))
            z_w = z_w / zn if zn > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
            y_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            x_w = np.cross(y_w, z_w)
            x_w /= max(float(np.linalg.norm(x_w)), 1e-8)
            R_basis = np.stack([x_w, y_w, z_w], axis=1)
            pts_c = (corners_w - ctr_w[None, :]) @ R_basis
            ext = np.maximum(pts_c.max(axis=0) - pts_c.min(axis=0), 0.02)
            bbox_norm = np.clip(ext / max(float(np.max(ext)), 1e-6), 0.05, 1.0).astype(np.float32)
            return bbox_norm, 500
        except Exception:
            pass

    if ply_p is None or not ply_p.is_file():
        return None, 0
    try:
        pc = trimesh.load(str(ply_p), process=False)
        pts_w = np.asarray(pc.vertices, dtype=np.float64)
        if pts_w.ndim != 2 or pts_w.shape[1] != 3 or len(pts_w) < 25:
            return None, int(len(pts_w)) if pts_w.ndim == 2 else 0
    except Exception:
        return None, 0

    if len(pts_w) >= 80:
        lo = np.percentile(pts_w, 1.5, axis=0)
        hi = np.percentile(pts_w, 98.5, axis=0)
        keep = np.all((pts_w >= lo) & (pts_w <= hi), axis=1)
        if int(keep.sum()) >= 40:
            pts_w = pts_w[keep]

    ctr_w = 0.5 * (pts_w.min(axis=0) + pts_w.max(axis=0))
    z_w = cam_pos - ctr_w
    z_w[2] = 0.0
    zn = float(np.linalg.norm(z_w))
    z_w = z_w / zn if zn > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_w = np.cross(y_w, z_w)
    x_w /= max(float(np.linalg.norm(x_w)), 1e-8)

    # Basis columns [x_w, y_w, z_w] -> OpenGL Y-up with +Z facing view 0 camera
    R_basis = np.stack([x_w, y_w, z_w], axis=1)
    pts_c = (pts_w - ctr_w[None, :]) @ R_basis
    p_lo = np.percentile(pts_c, 1.0, axis=0)
    p_hi = np.percentile(pts_c, 99.0, axis=0)
    ext = np.maximum(p_hi - p_lo, 0.02)
    # For rotationally symmetric upright containers (e.g. cylindrical trash cans, vases, buckets),
    # a partial front-only RGB-D scan truncates depth relative to width; symmetrize horizontal axes
    # so Hunyuan3D-Omni generates a full circular cylinder rather than a flattened oval shell.
    cat_l = str(item.get("category") or "").strip().lower()
    if cat_l in TALL_UPRIGHT_SYMMETRIC_CATS:
        h_min, h_max = float(min(ext[0], ext[2])), float(max(ext[0], ext[2]))
        if h_max > 1e-4 and (h_min / h_max) >= 0.45:
            ext[0] = h_max
            ext[2] = h_max
    max_ext = float(np.max(ext))
    bbox_norm = np.clip(ext / max(max_ext, 1e-6), 0.05, 1.0).astype(np.float32)
    return bbox_norm, int(len(pts_w))


def should_preroute_triposg(
    category: str,
    bbox_norm: np.ndarray | None,
    n_pts: int,
    *,
    min_bbox_ratio: float = 0.20,
) -> tuple[bool, str]:
    """Hybrid A deterministic pre-routing rule (zero-oracle).

    Routes an object directly to `VAST-AI/TripoSG` instead of `Hunyuan3D-Omni (bbox)` when:
      1. Stage 2 3D point cloud is missing or too sparse (< 25 pts);
      2. Category is organic foliage/plants (where Omni's bbox prior tends to make crossed cards);
      3. Stage 2 3D bbox is severely collapsed along one axis (`min(bbox_norm) < 0.20`) on a
         non-flat category (e.g., transparent glass coffee table missing unscanned legs).
    """
    cat_l = (category or "").strip().lower()
    if any(kw in cat_l for kw in ORGANIC_FOLIAGE_KEYWORDS):
        return True, "organic_foliage"
    if any(kw in cat_l for kw in ORGANIC_PLUSH_FIGURINE_KEYWORDS):
        return True, "organic_plush_figurine"
    if bbox_norm is None or n_pts < 25:
        return True, f"missing_stage2_pcd(n={n_pts})"
    min_ratio = float(np.min(bbox_norm))
    if min_ratio < min_bbox_ratio and cat_l not in FLAT_ALLOWED_GEN_CATS:
        return True, f"thin_stage2_bbox(min={min_ratio:.2f}<{min_bbox_ratio:.2f})"
    return False, "omni_bbox"


def _prepare_rgba_on_white(rgba_path: Path, padding_ratio: float = 0.1) -> Image.Image:
    """Composite pre-extracted SAM 3 RGBA onto square padded white canvas for TripoSG."""
    rgba = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
    if rgba is None:
        raise FileNotFoundError(f"Failed to read RGBA image: {rgba_path}")
    if rgba.ndim == 2:
        rgb = cv2.cvtColor(rgba, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
        alpha = np.ones((*rgba.shape, 1), dtype=np.float32)
        y0, x0, y1, x1 = 0, 0, rgba.shape[0], rgba.shape[1]
    elif rgba.shape[2] == 4:
        rgb = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        ys, xs = np.nonzero(rgba[:, :, 3] > 10)
        if len(xs) > 0:
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        else:
            y0, x0, y1, x1 = 0, 0, rgba.shape[0], rgba.shape[1]
    else:
        rgb = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        alpha = np.ones((*rgba.shape[:2], 1), dtype=np.float32)
        y0, x0, y1, x1 = 0, 0, rgba.shape[0], rgba.shape[1]

    comp = rgb * alpha + 1.0 * (1.0 - alpha)
    crop = comp[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    side = max(h, w, 16)
    pad = int(round(side * padding_ratio))
    total = side + 2 * pad
    canvas = np.ones((total, total, 3), dtype=np.float32)
    ox = (total - w) // 2
    oy = (total - h) // 2
    canvas[oy : oy + h, ox : ox + w] = crop
    return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))


def _install_optional_stubs() -> None:
    for mod_name in ("pymeshlab", "rembg"):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ImportError:
                stub = types.ModuleType(mod_name)

                def _stub_getattr(attr_name: str):
                    if attr_name.startswith("__"):
                        raise AttributeError(attr_name)
                    return object

                stub.__getattr__ = _stub_getattr  # type: ignore[method-assign]
                sys.modules[mod_name] = stub


def _load_candidate_rgba_images(item: dict, max_alt: int = 3) -> list[tuple[str, Image.Image]]:
    """Return rank-0 RGBA plus alternative high-area views from `views_bundle.json` (legacy Hunyuan3D-2.1)."""
    from scenedex.pipeline.stage4_pipeline import extract_leveled_rgba

    imgs: list[tuple[str, Image.Image]] = []
    ref_p = _resolve_path(item.get("ref_rgba_path"))
    if ref_p is not None and ref_p.is_file():
        imgs.append(("rank0", Image.open(ref_p).convert("RGBA")))

    bundle_p = _resolve_path(item.get("bundle_path"))
    if bundle_p is not None and bundle_p.is_file() and ref_p is not None:
        try:
            bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
            views = bundle.get("views") or []
            alt_views = sorted(views[1:], key=lambda v: -int(v.get("area", 0)))[:max_alt]
            alt_dir = ref_p.parent / "_alt_rgba"
            for idx, v in enumerate(alt_views):
                rp = _resolve_path(v.get("rgb_path"))
                mp = _resolve_path(v.get("mask_path"))
                if rp is None or mp is None or not rp.is_file() or not mp.is_file():
                    continue
                bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                msk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if bgr is None or msk is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                out_p = alt_dir / f"alt_{idx}_f{v.get('frame_idx', 0)}.png"
                extract_leveled_rgba(rgb, msk > 127, np.asarray(v["T_cw"], dtype=np.float64), out_p)
                imgs.append((f"alt{idx}_area{v.get('area', 0)}", Image.open(out_p).convert("RGBA")))
        except Exception:
            pass
    return imgs


def _run_omni_bbox_batch(
    omni_tasks: list[tuple[Any, ...]],
    out_dir: Path,
    omni_model_dir: Path,
    triposg_model_dir: Path,
    *,
    steps: int,
    octree_res: int,
    guidance: float,
    target_faces: int,
    seed: int,
    shard_idx: int,
    allow_defer_to_triposg: bool,
) -> tuple[dict[str, dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Run Hunyuan3D-Omni (bbox or coarse 3D point-scaffold conditioned) over a batch in one warm GPU load."""
    meta: dict[str, dict[str, Any]] = {}
    deferred: list[tuple[dict[str, Any], str]] = []
    if not omni_tasks:
        return meta, deferred

    _install_optional_stubs()
    os.environ["HF_HUB_OFFLINE"] = "1"
    omni_root_str = str(HY3D_OMNI_ROOT)
    # Ensure Hunyuan3D-Omni's `hy3dshape` precedes any legacy Hunyuan3D-2.1 path
    if omni_root_str in sys.path:
        sys.path.remove(omni_root_str)
    sys.path.insert(0, omni_root_str)

    from hy3dshape.models.conditioners.omni_encoder import DinoImageEncoder, OmniEncoder
    from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline

    # Redirect `facebook/dinov2-large` to local TripoSG dinov2-large weights (100% offline)
    dino_candidates = [
        triposg_model_dir / "image_encoder_dinov2",
        REPO_ROOT / "playground" / "Pretrained" / "TripoSG" / "image_encoder_dinov2",
    ]
    local_dinov2 = next((str(p.resolve()) for p in dino_candidates if p.is_dir()), "")
    if local_dinov2 and not getattr(DinoImageEncoder, "_scenedex_local_dino_patched", False):
        _orig_dino_init = DinoImageEncoder.__init__

        def _local_dino_init(self, version="facebook/dinov2-large", *a, **kw):
            if version == "facebook/dinov2-large":
                version = local_dinov2
            return _orig_dino_init(self, version=version, *a, **kw)

        DinoImageEncoder.__init__ = _local_dino_init  # type: ignore[method-assign]
        DinoImageEncoder._scenedex_local_dino_patched = True  # type: ignore[attr-defined]

    # Compatibility shim for transformers>=5.x Dinov2Attention key names
    if not getattr(OmniEncoder, "_scenedex_tf5_patched", False):
        _orig_load_sd = OmniEncoder.load_state_dict

        def _compat_load_sd(self, state_dict, strict=True, assign=False):
            remapped = {
                k.replace(".attention.attention.query.", ".attention.q_proj.")
                .replace(".attention.attention.key.", ".attention.k_proj.")
                .replace(".attention.attention.value.", ".attention.v_proj.")
                .replace(".attention.output.dense.", ".attention.o_proj."): v
                for k, v in state_dict.items()
            }
            return _orig_load_sd(self, remapped, strict=strict, assign=assign)

        OmniEncoder.load_state_dict = _compat_load_sd  # type: ignore[method-assign]
        OmniEncoder._scenedex_tf5_patched = True  # type: ignore[attr-defined]

    t0 = time.perf_counter()
    pipe = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(
        str(omni_model_dir.resolve()),
        variant="ema",
        device="cuda",
        dtype=torch.float16,
    )
    print(
        f"[gen shard {shard_idx}] Loaded Hunyuan3D-Omni (EMA, bbox) in {time.perf_counter() - t0:.1f}s "
        f"({len(omni_tasks)} objects).",
        flush=True,
    )

    try:
        for k, task in enumerate(omni_tasks):
            if len(task) == 3:
                item, bbox_norm, scaffold_plan = task
            else:
                item, bbox_norm = task
                scaffold_plan = None

            inst_id = str(item["instance_id"])
            category = str(item.get("category") or "")
            cat_l = category.strip().lower()
            is_scaffold = isinstance(scaffold_plan, dict) and bool(scaffold_plan.get("role"))
            ref_p = None
            if is_scaffold and scaffold_plan.get("use_raw_crop_image"):
                ref_p = _resolve_path(item.get("raw_crop_path"))
            if ref_p is None or not ref_p.is_file():
                ref_p = _resolve_path(item.get("ref_rgba_path"))
            if ref_p is None or not ref_p.is_file():
                print(f"[gen shard {shard_idx}] Skipping {inst_id}: missing reference image.", flush=True)
                continue

            out_glb = out_dir / f"{inst_id}.glb"
            t1 = time.perf_counter()
            try:
                gen = torch.Generator(device="cuda").manual_seed(seed)
                if is_scaffold:
                    scaf_pts = build_furniture_scaffold_points(scaffold_plan, n_points=2048)
                    pts_t = torch.from_numpy(scaf_pts).unsqueeze(0).to(pipe.device, dtype=pipe.dtype)
                    res = pipe(
                        image=str(ref_p),
                        point=pts_t,
                        num_inference_steps=steps,
                        octree_resolution=octree_res,
                        mc_level=0.0,
                        guidance_scale=guidance,
                        generator=gen,
                    )
                else:
                    bbox_t = torch.from_numpy(bbox_norm).view(1, 1, 3).to(pipe.device, dtype=pipe.dtype)
                    res = pipe(
                        image=str(ref_p),
                        bbox=bbox_t,
                        num_inference_steps=steps,
                        octree_resolution=octree_res,
                        mc_level=0.0,
                        guidance_scale=guidance,
                        generator=gen,
                    )
                raw = res["shapes"][0][0]
                if raw is None or not hasattr(raw, "faces") or len(raw.faces) < 20:
                    raise RuntimeError("empty_mesh")
                cleaned = _clean_and_simplify(raw, target_faces=target_faces, category=str(item.get("category", "")))
            except Exception as exc:
                mode_lbl = f"Omni-Scaffold({scaffold_plan['role']})" if is_scaffold else "Omni-BBox"
                if allow_defer_to_triposg:
                    print(
                        f"[gen shard {shard_idx}] {inst_id}: {mode_lbl} error ({exc}), deferring to TripoSG.",
                        flush=True,
                    )
                    deferred.append((item, f"omni_error:{exc}"))
                    continue
                print(f"[gen shard {shard_idx}] {inst_id}: {mode_lbl} failed ({exc}), skipping.", flush=True)
                continue

            pca_ratio = _mesh_pca_flatness(cleaned)
            is_frag, n_comps, main_ratio = _check_mesh_fragmentation(cleaned)
            dt = time.perf_counter() - t1

            # Defer severe flat-plane collapses or shattered soups on volumetric categories to TripoSG
            flat_thresh = 0.045 if is_scaffold else 0.075
            if allow_defer_to_triposg and cat_l not in FLAT_ALLOWED_GEN_CATS and pca_ratio < flat_thresh:
                print(
                    f"[gen shard {shard_idx}] {inst_id}: Omni flat_plane (pca={pca_ratio:.3f}), "
                    f"deferring to TripoSG ({dt:.1f}s).",
                    flush=True,
                )
                deferred.append((item, f"omni_flat_plane(pca={pca_ratio:.3f})"))
                continue
            if allow_defer_to_triposg and is_frag and not is_scaffold:
                print(
                    f"[gen shard {shard_idx}] {inst_id}: Omni fragmented_soup "
                    f"(comps={n_comps}, main={main_ratio:.2f}), deferring to TripoSG ({dt:.1f}s).",
                    flush=True,
                )
                deferred.append((item, f"omni_fragmented(comps={n_comps},main={main_ratio:.2f})"))
                continue

            cleaned.export(str(out_glb))
            if is_scaffold:
                role = str(scaffold_plan["role"])
                meta[inst_id] = {
                    "instance_id": inst_id,
                    "category": category,
                    "generator": f"Hunyuan3D-Omni(scaffold:{role})",
                    "route_reason": f"scaffold:{role}",
                    "scaffold_role": role,
                    "target_extents_m": scaffold_plan.get("target_extents_m"),
                    "n_faces": int(len(cleaned.faces)),
                    "num_components": int(n_comps),
                    "main_component_ratio": round(main_ratio, 3),
                    "pca_s2_s0": round(pca_ratio, 4),
                    "elapsed_s": round(dt, 2),
                }
                print(
                    f"[gen shard {shard_idx}] [Omni-Scaffold:{role} {k+1}/{len(omni_tasks)}] {inst_id}: "
                    f"{len(cleaned.faces)} faces, target_ext={scaffold_plan.get('target_extents_m')}, "
                    f"pca={pca_ratio:.3f} ({dt:.1f}s)",
                    flush=True,
                )
            else:
                meta[inst_id] = {
                    "instance_id": inst_id,
                    "category": category,
                    "generator": "Hunyuan3D-Omni(bbox)",
                    "route_reason": "omni_bbox",
                    "bbox_norm": [round(float(x), 3) for x in bbox_norm],
                    "n_faces": int(len(cleaned.faces)),
                    "num_components": int(n_comps),
                    "main_component_ratio": round(main_ratio, 3),
                    "pca_s2_s0": round(pca_ratio, 4),
                    "elapsed_s": round(dt, 2),
                }
                print(
                    f"[gen shard {shard_idx}] [Omni-BBox {k+1}/{len(omni_tasks)}] {inst_id}: "
                    f"{len(cleaned.faces)} faces, bbox={np.round(bbox_norm, 2).tolist()}, "
                    f"pca={pca_ratio:.3f} ({dt:.1f}s)",
                    flush=True,
                )
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return meta, deferred


def _run_triposg_batch(
    triposg_tasks: list[tuple[dict[str, Any], str]],
    out_dir: Path,
    triposg_model_dir: Path,
    *,
    steps: int,
    guidance: float,
    target_faces: int,
    seed: int,
    shard_idx: int,
    generator_label: str = "TripoSG",
) -> dict[str, dict[str, Any]]:
    """Run VAST-AI/TripoSG (MIT, Rectified Flow VecSet) over a batch of items in one warm GPU load."""
    meta: dict[str, dict[str, Any]] = {}
    if not triposg_tasks:
        return meta

    os.environ["HF_HUB_OFFLINE"] = "1"
    for p in (str(TRIPOSG_ROOT), str(TRIPOSG_ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    t0 = time.perf_counter()
    pipe = TripoSGPipeline.from_pretrained(str(triposg_model_dir.resolve())).to("cuda", torch.float16)
    print(
        f"[gen shard {shard_idx}] Loaded TripoSG ({generator_label}) in {time.perf_counter() - t0:.1f}s "
        f"({len(triposg_tasks)} objects).",
        flush=True,
    )

    try:
        for k, (item, route_reason) in enumerate(triposg_tasks):
            inst_id = str(item["instance_id"])
            category = str(item.get("category") or "")
            ref_p = _resolve_path(item.get("ref_rgba_path"))
            if ref_p is None or not ref_p.is_file():
                print(f"[gen shard {shard_idx}] Skipping {inst_id}: missing ref_rgba_path.", flush=True)
                continue

            out_glb = out_dir / f"{inst_id}.glb"
            t1 = time.perf_counter()
            try:
                img_pil = _prepare_rgba_on_white(ref_p)
                with torch.no_grad():
                    outputs = pipe(
                        image=img_pil,
                        generator=torch.Generator(device="cuda").manual_seed(seed),
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                    ).samples[0]
                if outputs[0] is None or outputs[1] is None or len(outputs[1]) < 20:
                    raise RuntimeError("empty_mesh")
                raw = trimesh.Trimesh(
                    outputs[0].astype(np.float64),
                    np.ascontiguousarray(outputs[1]),
                    process=False,
                )
                cleaned = _clean_and_simplify(raw, target_faces=target_faces, category=str(item.get("category", "")))
            except Exception as exc:
                print(f"[gen shard {shard_idx}] {inst_id}: TripoSG failed ({exc}), skipping.", flush=True)
                continue

            pca_ratio = _mesh_pca_flatness(cleaned)
            dt = time.perf_counter() - t1
            cleaned.export(str(out_glb))
            meta[inst_id] = {
                "instance_id": inst_id,
                "category": category,
                "generator": generator_label,
                "route_reason": route_reason,
                "n_faces": int(len(cleaned.faces)),
                "pca_s2_s0": round(pca_ratio, 4),
                "elapsed_s": round(dt, 2),
            }
            print(
                f"[gen shard {shard_idx}] [{generator_label} {k+1}/{len(triposg_tasks)}] {inst_id} "
                f"({route_reason}): {len(cleaned.faces)} faces, pca={pca_ratio:.3f} ({dt:.1f}s)",
                flush=True,
            )
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return meta


def _run_hunyuan21_batch(
    todo: list[dict[str, Any]],
    out_dir: Path,
    model_dir: Path,
    *,
    steps: int,
    octree_res: int,
    guidance: float,
    target_faces: int,
    seed: int,
    shard_idx: int,
) -> dict[str, dict[str, Any]]:
    """Legacy Hunyuan3D-2.1 generator (kept for explicit `--backend hunyuan21` or missing-weights fallback)."""
    meta: dict[str, dict[str, Any]] = {}
    if not todo:
        return meta

    _install_optional_stubs()
    hy21_str = str(HY3D_SHAPE_ROOT)
    if hy21_str in sys.path:
        sys.path.remove(hy21_str)
    sys.path.insert(0, hy21_str)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model_dir_abs = model_dir.resolve()
    os.environ["HY3DGEN_MODELS"] = str(model_dir_abs.parent)

    from hy3dshape.models.conditioner import SingleImageEncoder
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    if not getattr(SingleImageEncoder, "_scenedex_tf5_patched", False):
        _orig_load_sd = SingleImageEncoder.load_state_dict

        def _compat_load_sd(self, state_dict, strict=True, assign=False):
            remapped = {
                k.replace(".attention.attention.query.", ".attention.q_proj.")
                .replace(".attention.attention.key.", ".attention.k_proj.")
                .replace(".attention.attention.value.", ".attention.v_proj.")
                .replace(".attention.output.dense.", ".attention.o_proj."): v
                for k, v in state_dict.items()
            }
            return _orig_load_sd(self, remapped, strict=strict, assign=assign)

        SingleImageEncoder.load_state_dict = _compat_load_sd  # type: ignore[method-assign]
        SingleImageEncoder._scenedex_tf5_patched = True  # type: ignore[attr-defined]

    t0 = time.perf_counter()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_dir_abs.name)
    print(f"[gen shard {shard_idx}] Loaded Hunyuan3D-2.1 (legacy) in {time.perf_counter() - t0:.1f}s.", flush=True)

    try:
        for k, item in enumerate(todo):
            inst_id = str(item["instance_id"])
            category = str(item.get("category") or "")
            cat_l = category.strip().lower()
            out_glb = out_dir / f"{inst_id}.glb"
            t1 = time.perf_counter()

            cand_imgs = _load_candidate_rgba_images(item, max_alt=3)
            if not cand_imgs:
                print(f"[gen shard {shard_idx}] Skipping {inst_id}: no valid RGBA reference image.", flush=True)
                continue

            best_mesh: trimesh.Trimesh | None = None
            best_pca = 0.0
            # Tightened retry: only retry genuine flat-plane (pca < 0.080) so clean rank0 meshes are not discarded
            for attempt in range(4):
                img_tag, img = cand_imgs[attempt % len(cand_imgs)]
                cur_seed = seed + attempt * 97
                try:
                    gen = torch.Generator(device="cuda").manual_seed(cur_seed)
                    raw = pipe(
                        image=img,
                        num_inference_steps=steps,
                        guidance_scale=guidance + 0.3 * attempt,
                        octree_resolution=octree_res,
                        generator=gen,
                    )[0]
                    if raw is None or not hasattr(raw, "faces") or len(raw.faces) < 20:
                        continue
                    cleaned = _clean_and_simplify(raw, target_faces=target_faces, category=str(item.get("category", "")))
                except Exception as exc:
                    print(f"[gen shard {shard_idx}] {inst_id}: attempt={attempt} ({img_tag}) failed ({exc}).", flush=True)
                    continue

                ratio = _mesh_pca_flatness(cleaned)
                if best_mesh is None or ratio > best_pca:
                    best_mesh = cleaned
                    best_pca = ratio
                if cat_l in FLAT_ALLOWED_GEN_CATS or ratio >= 0.080:
                    best_mesh = cleaned
                    best_pca = ratio
                    break
                print(
                    f"[gen shard {shard_idx}] {inst_id}: flat_plane(pca={ratio:.3f}) on attempt={attempt} ({img_tag}), retrying...",
                    flush=True,
                )

            if best_mesh is None:
                continue
            best_mesh.export(str(out_glb))
            dt = time.perf_counter() - t1
            meta[inst_id] = {
                "instance_id": inst_id,
                "category": category,
                "generator": "Hunyuan3D-2.1",
                "route_reason": "legacy_hunyuan21",
                "n_faces": int(len(best_mesh.faces)),
                "pca_s2_s0": round(best_pca, 4),
                "elapsed_s": round(dt, 2),
            }
            print(
                f"[gen shard {shard_idx}] ({k+1}/{len(todo)}) {inst_id}: "
                f"{len(best_mesh.faces)} faces, pca={best_pca:.3f} ({dt:.1f}s)",
                flush=True,
            )
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return meta


def _write_shard_metadata(out_dir: Path, shard_idx: int, num_shards: int, shard_meta: dict[str, dict[str, Any]]) -> None:
    if not shard_meta:
        return
    shard_p = out_dir / f"_gen_metadata_shard_{shard_idx}.json"
    existing: dict[str, dict[str, Any]] = {}
    if shard_p.is_file():
        try:
            existing = json.loads(shard_p.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(shard_meta)
    shard_p.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

    # Single-shard invocations also refresh merged gen_metadata.json directly
    if num_shards <= 1:
        merged_p = out_dir / "gen_metadata.json"
        merged: dict[str, dict[str, Any]] = {}
        if merged_p.is_file():
            try:
                merged = json.loads(merged_p.read_text(encoding="utf-8"))
            except Exception:
                merged = {}
        merged.update(shard_meta)
        merged_p.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch generate complete 3D meshes (default: Hybrid A = Hunyuan3D-Omni bbox + TripoSG)."
    )
    parser.add_argument("--manifest", type=Path, default=Path("result/stage4_42446540/manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("result/stage4_42446540/generated_meshes"))
    parser.add_argument(
        "--backend",
        choices=["hybrid_a", "omni_bbox", "triposg", "hunyuan21"],
        default="hybrid_a",
        help="3D generator backend (default: hybrid_a).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "playground" / "Pretrained" / "Hunyuan3D-2.1",
        help="Legacy Hunyuan3D-2.1 weights dir (used with --backend hunyuan21 or fallback).",
    )
    parser.add_argument(
        "--omni-model-dir",
        type=Path,
        default=REPO_ROOT / "playground" / "Pretrained" / "Hunyuan3D-Omni",
        help="Hunyuan3D-Omni weights dir.",
    )
    parser.add_argument(
        "--triposg-model-dir",
        type=Path,
        default=REPO_ROOT / "playground" / "Pretrained" / "TripoSG",
        help="VAST-AI/TripoSG weights dir.",
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--only-ids", nargs="*", default=None, help="Optional subset of instance_ids to generate.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate even if output .glb already exists.")
    parser.add_argument("--generator-label", type=str, default="", help="Optional provenance label override for TripoSG.")
    parser.add_argument("--steps", type=int, default=30, help="Denoising steps for Omni / Hunyuan3D-2.1.")
    parser.add_argument("--octree-res", type=int, default=256)
    parser.add_argument("--guidance", type=float, default=4.5, help="CFG scale for Omni / Hunyuan3D-2.1.")
    parser.add_argument("--triposg-steps", type=int, default=50)
    parser.add_argument("--triposg-guidance", type=float, default=7.0)
    parser.add_argument("--bbox-min-ratio", type=float, default=0.20, help="Min Stage-2 bbox ratio before TripoSG pre-route.")
    parser.add_argument("--target-faces", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest_objs = json.loads(args.manifest.read_text(encoding="utf-8"))["objects"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    only_set = set(args.only_ids) if args.only_ids else None

    eligible = [
        m
        for m in manifest_objs
        if not m.get("planar_wall_art", False)
        and (only_set is None or m["instance_id"] in only_set)
        and (args.overwrite or not (args.out_dir / f"{m['instance_id']}.glb").is_file())
    ]
    todo = [m for i, m in enumerate(eligible) if (i % args.num_shards == args.shard_idx)]
    print(
        f"[gen shard {args.shard_idx}/{args.num_shards}] backend={args.backend} | "
        f"{len(todo)}/{len(eligible)} volumetric objects to generate.",
        flush=True,
    )
    if not todo:
        return

    backend = args.backend
    omni_ok = args.omni_model_dir.is_dir() and HY3D_OMNI_ROOT.is_dir()
    tripo_ok = args.triposg_model_dir.is_dir() and TRIPOSG_ROOT.is_dir()

    if backend == "hybrid_a":
        if not omni_ok and not tripo_ok:
            print("[gen] Warning: Hunyuan3D-Omni & TripoSG unavailable; falling back to legacy Hunyuan3D-2.1.", flush=True)
            backend = "hunyuan21"
        elif not omni_ok:
            print("[gen] Warning: Hunyuan3D-Omni unavailable; running TripoSG for all objects.", flush=True)
            backend = "triposg"
        elif not tripo_ok:
            print("[gen] Warning: TripoSG unavailable; running Hunyuan3D-Omni(bbox) for all objects.", flush=True)
            backend = "omni_bbox"

    shard_meta: dict[str, dict[str, Any]] = {}

    # Stage 4b-amodal: Synthesize crisp full built-in architectural fixtures (e.g. alcove bathtub
    # reasoned from a door-occluded corner) directly from Stage 3a+5a amodal priors before image-to-3D.
    remaining_todo: list[dict[str, Any]] = []
    for item in todo:
        ap = _load_amodal_prior(item)
        if should_use_amodal_parametric_fixture(item, ap):
            assert ap is not None
            inst_id = str(item["instance_id"])
            t_am = time.perf_counter()
            dx, dy, dz = [float(x) for x in ap.get("amodal_extents_m", [1.7, 0.72, 0.58])]
            open_dir = str(ap.get("open_face_direction") or "").strip().upper()
            # Length runs parallel to open front face; width runs perpendicular into wall
            if open_dir in {"+X", "-X"}:
                length_m, width_m = dy, dx
            else:
                length_m, width_m = dx, dy
            cat_am = str(ap.get("true_category") or item.get("category") or "bathtub").strip().lower()
            mtype_am = str(ap.get("mounting_type") or "").strip().lower()
            apron_rgb, basin_rgb = _sample_observed_apron_and_basin_colors(item)
            if cat_am == "bathtub":
                fix_mesh = synthesize_amodal_builtin_bathtub_mesh(
                    length_m,
                    width_m,
                    dz,
                    apron_rgb=apron_rgb,
                    basin_rgb=basin_rgb,
                    target_faces=args.target_faces,
                )
            elif cat_am in {"washer", "washing machine"}:
                fix_mesh = synthesize_amodal_builtin_washer_mesh(
                    length_m,
                    width_m,
                    dz,
                    body_rgb=basin_rgb,
                    target_faces=args.target_faces,
                )
            elif cat_am in {"oven", "dishwasher", "refrigerator"}:
                fix_mesh = synthesize_amodal_builtin_appliance_mesh(
                    length_m,
                    width_m,
                    dz,
                    kind=cat_am,
                    body_rgb=apron_rgb,
                    target_faces=args.target_faces,
                )
            else:
                am_box = ap.get("amodal_manhattan_box") or [0, 0, 0, 0, 0, 0]
                is_van = cat_am in {"bathroom vanity", "vanity"}
                is_up = (mtype_am == "wall_mounted") and (not is_van)
                fix_mesh = synthesize_amodal_builtin_cabinet_mesh(
                    length_m,
                    width_m,
                    dz,
                    body_rgb=apron_rgb,
                    is_upper=is_up,
                    is_vanity=is_van,
                    target_faces=args.target_faces,
                )
            out_glb = args.out_dir / f"{inst_id}.glb"
            fix_mesh.export(str(out_glb))
            dt_am = time.perf_counter() - t_am
            shard_meta[inst_id] = {
                "instance_id": inst_id,
                "category": cat_am,
                "generator": "AmodalParametric(Qwen4+Stage5)",
                "route_reason": f"amodal_builtin_{ap.get('mounting_type', 'alcove')}",
                "amodal_extents_m": [round(length_m, 3), round(width_m, 3), round(dz, 3)],
                "n_faces": int(len(fix_mesh.faces)),
                "pca_s2_s0": round(_mesh_pca_flatness(fix_mesh), 4),
                "elapsed_s": round(dt_am, 2),
            }
            print(
                f"[gen shard {args.shard_idx}] [AmodalParametric] {inst_id}: "
                f"full built-in {cat_am} {length_m:.2f}x{width_m:.2f}x{dz:.2f}m, "
                f"{len(fix_mesh.faces)} faces ({dt_am:.2f}s)",
                flush=True,
            )
        else:
            remaining_todo.append(item)
    todo = remaining_todo

    if backend == "hybrid_a":
        omni_tasks: list[tuple[dict[str, Any], np.ndarray | None, dict[str, Any] | None]] = []
        tripo_tasks: list[tuple[dict[str, Any], str]] = []
        n_scaffold = 0
        for item in todo:
            cat = str(item.get("category") or "")
            ap = _load_amodal_prior(item)
            sp = item.get("scaffold_plan")
            if isinstance(sp, dict) and sp.get("role"):
                omni_tasks.append((item, None, sp))
                n_scaffold += 1
                continue
            bbox_norm, n_pts = extract_camera_aligned_stage2_bbox(item)
            if ap is not None and bbox_norm is not None:
                # Active amodal prior supplies complete 3D aspect ratio -> force Omni-BBox!
                omni_tasks.append((item, bbox_norm, None))
                continue
            to_tripo, reason = should_preroute_triposg(
                cat, bbox_norm, n_pts, min_bbox_ratio=args.bbox_min_ratio
            )
            if to_tripo or bbox_norm is None:
                tripo_tasks.append((item, reason))
            else:
                omni_tasks.append((item, bbox_norm, None))

        print(
            f"[gen shard {args.shard_idx}] Hybrid A pre-route: "
            f"{len(omni_tasks) - n_scaffold} -> Hunyuan3D-Omni(bbox), "
            f"{n_scaffold} -> Hunyuan3D-Omni(scaffold), {len(tripo_tasks)} -> TripoSG.",
            flush=True,
        )
        omni_meta, deferred = _run_omni_bbox_batch(
            omni_tasks,
            args.out_dir,
            args.omni_model_dir,
            args.triposg_model_dir,
            steps=args.steps,
            octree_res=args.octree_res,
            guidance=args.guidance,
            target_faces=args.target_faces,
            seed=args.seed,
            shard_idx=args.shard_idx,
            allow_defer_to_triposg=True,
        )
        shard_meta.update(omni_meta)

        if deferred:
            tripo_tasks.extend(deferred)
        tripo_meta = _run_triposg_batch(
            tripo_tasks,
            args.out_dir,
            args.triposg_model_dir,
            steps=args.triposg_steps,
            guidance=args.triposg_guidance,
            target_faces=args.target_faces,
            seed=args.seed,
            shard_idx=args.shard_idx,
            generator_label=args.generator_label or "TripoSG",
        )
        shard_meta.update(tripo_meta)

    elif backend == "omni_bbox":
        omni_tasks = []
        for item in todo:
            ap = _load_amodal_prior(item)
            sp = item.get("scaffold_plan")
            if isinstance(sp, dict) and sp.get("role") and ap is None:
                omni_tasks.append((item, None, sp))
                continue
            bbox_norm, _ = extract_camera_aligned_stage2_bbox(item)
            if bbox_norm is None:
                bbox_norm = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            omni_tasks.append((item, bbox_norm, None))
        omni_meta, _ = _run_omni_bbox_batch(
            omni_tasks,
            args.out_dir,
            args.omni_model_dir,
            args.triposg_model_dir,
            steps=args.steps,
            octree_res=args.octree_res,
            guidance=args.guidance,
            target_faces=args.target_faces,
            seed=args.seed,
            shard_idx=args.shard_idx,
            allow_defer_to_triposg=False,
        )
        shard_meta.update(omni_meta)

    elif backend == "triposg":
        tripo_tasks = [(item, args.generator_label or "triposg_direct") for item in todo]
        tripo_meta = _run_triposg_batch(
            tripo_tasks,
            args.out_dir,
            args.triposg_model_dir,
            steps=args.triposg_steps,
            guidance=args.triposg_guidance,
            target_faces=args.target_faces,
            seed=args.seed,
            shard_idx=args.shard_idx,
            generator_label=args.generator_label or "TripoSG",
        )
        shard_meta.update(tripo_meta)

    else:  # hunyuan21
        hy_meta = _run_hunyuan21_batch(
            todo,
            args.out_dir,
            args.model_dir,
            steps=args.steps,
            octree_res=args.octree_res,
            guidance=max(args.guidance, 5.0),
            target_faces=args.target_faces,
            seed=args.seed,
            shard_idx=args.shard_idx,
        )
        shard_meta.update(hy_meta)

    _write_shard_metadata(args.out_dir, args.shard_idx, args.num_shards, shard_meta)


if __name__ == "__main__":
    main()
