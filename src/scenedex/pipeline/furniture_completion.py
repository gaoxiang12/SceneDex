"""Furniture coarse-scaffold completion, Metric6D-free 3D grounded alignment, and occlusion-safe HD UV baking.

Handles heavily occluded indoor furniture where modal single-image 3D generators fail:
  1. Truncated chairs/tables whose legs are unseen/occluded (e.g. tucked under a dining table or scanned
     from a high camera angle): constructs a floor-grounded parametric coarse 3D scaffold (`point` control
     for Hunyuan3D-Omni) so the generator synthesizes full legs matching the observed backrest/tabletop.
  2. Multi-tier shelves/bookcases whose SAM 3 mask is riddled with occlusion holes from items sitting on
     the shelves: detects tier heights directly from Stage 2 3D points, feeds the unmasked tight crop +
     open-rack scaffold to Hunyuan3D-Omni, and grounds feet cleanly to the room floor.
  3. Metric6D-free 3D grounded alignment: aligns the completed canonical mesh directly to Stage 2 3D
     surfaces (tabletop plane, chair backrest plane, wall-facing shelf box) + room floor elevation so
     occluded 2D silhouette IoU never crushes or rejects completed legs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

CHAIR_SCAFFOLD_CATEGORIES: frozenset[str] = frozenset(
    {
        "chair",
        "dining chair",
        "armchair",
        "office chair",
        "swivel chair",
        "desk chair",
        "accent chair",
        "lounge chair",
    }
)

TABLE_SCAFFOLD_CATEGORIES: frozenset[str] = frozenset(
    {
        "table",
        "dining table",
        "desk",
        "coffee table",
        "side table",
        "end table",
        "console table",
        "work table",
    }
)

SHELF_SCAFFOLD_CATEGORIES: frozenset[str] = frozenset(
    {
        "shelf",
        "bookshelf",
        "bookcase",
        "shelving unit",
        "rack",
        "storage rack",
        "display shelf",
    }
)

STOOL_SCAFFOLD_CATEGORIES: frozenset[str] = frozenset(
    {
        "stool",
        "bar stool",
        "barstool",
    }
)


@dataclass
class ScaffoldPlan:
    """Deterministic Stage 4 scaffold completion plan attached to a manifest object."""

    role: str  # "dining_chair" | "office_chair" | "dining_table" | "coffee_table" | "shelf" | "stool"
    reason: str
    target_extents_m: list[float]  # [W_x, H_y, D_z] in OpenGL Y-up canonical frame
    tier_fracs: list[float]  # normalized shelf tier heights in [0, 1] (only for role == "shelf")
    use_raw_crop_image: bool
    floor_z_local: float
    floor_z_clamp: float
    observed_height_m: float
    floor_gap_m: float
    mask_fill_ratio: float | None = None
    manhattan_yaw_rad: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_room_floor_z(pts: np.ndarray | None) -> float | None:
    """Estimate dominant indoor floor elevation Z from a fused 3D room point cloud."""
    if pts is None or len(pts) < 100:
        return None
    z_vals = np.asarray(pts[:, 2], dtype=np.float64)
    z_vals = z_vals[np.isfinite(z_vals)]
    if len(z_vals) < 100:
        return None
    z_hist, z_edges = np.histogram(z_vals, bins=160)
    z_lo_lim = float(np.percentile(z_vals, 25.0))
    lo_bins = np.where(z_edges[:-1] < z_lo_lim)[0]
    f_bin = int(lo_bins[int(np.argmax(z_hist[lo_bins]))]) if lo_bins.size else 0
    in_peak = z_vals[(z_vals >= z_edges[f_bin] - 0.04) & (z_vals <= z_edges[f_bin + 1] + 0.04)]
    if len(in_peak) < 10:
        return float(np.percentile(z_vals, 2.0))
    return float(np.median(in_peak))


def fit_room_floor_plane(pts: np.ndarray | None, z_floor_hint: float | None = None) -> tuple[float, float, float] | None:
    """Fit `z = a*x + b*y + c` to the lowest interior floor points (handles tilted raw trajectories)."""
    if pts is None or len(pts) < 200:
        return None
    arr = np.asarray(pts[:, :3], dtype=np.float64)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if len(arr) < 200:
        return None

    # Bin XY into 0.25m cells and take minimum Z per cell
    bx = np.floor(arr[:, 0] * 4.0).astype(np.int64)
    by = np.floor(arr[:, 1] * 4.0).astype(np.int64)
    order = np.argsort(arr[:, 2])
    seen: dict[tuple[int, int], np.ndarray] = {}
    for idx in order:
        key = (int(bx[idx]), int(by[idx]))
        if key not in seen:
            seen[key] = arr[idx]
    low_pts = np.asarray(list(seen.values()), dtype=np.float64)
    if len(low_pts) < 12:
        return None

    med_z = float(z_floor_hint) if z_floor_hint is not None else float(np.median(low_pts[:, 2]))
    band = low_pts[np.abs(low_pts[:, 2] - med_z) <= 0.45]
    if len(band) < 10:
        return None

    A = np.column_stack([band[:, 0], band[:, 1], np.ones(len(band), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, band[:, 2], rcond=None)
    # Reject implausible tilts (> 18 deg)
    n = np.array([-coef[0], -coef[1], 1.0], dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-8)
    if float(n[2]) < math.cos(math.radians(18.0)):
        return None
    return (float(coef[0]), float(coef[1]), float(coef[2]))


def eval_floor_z_at_xy(
    xy: np.ndarray | tuple[float, float],
    floor_z_m: float,
    floor_plane: tuple[float, float, float] | None = None,
) -> float:
    if floor_plane is None:
        return float(floor_z_m)
    a, b, c = floor_plane
    zf = a * float(xy[0]) + b * float(xy[1]) + c
    # Guard against wild extrapolation far outside the room
    if abs(zf - floor_z_m) > 0.75:
        return float(floor_z_m)
    return float(zf)


def compute_mask_convex_fill_ratio(rgba_path: Path | None) -> float | None:
    """Return `alpha_area / convex_hull_area` in (0, 1]; low values (<0.70) indicate occlusion holes."""
    if rgba_path is None or not rgba_path.is_file():
        return None
    img = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] < 4:
        return None
    mask = (img[:, :, 3] > 20).astype(np.uint8)
    area = float(mask.sum())
    if area < 100.0:
        return None
    ys, xs = np.nonzero(mask > 0)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 1e-6:
        return None
    return float(np.clip(area / hull_area, 0.0, 1.0))


def detect_shelf_tier_fractions(stage2_pts: np.ndarray, *, min_tiers: int = 2, max_tiers: int = 5) -> list[float]:
    """Detect normalized horizontal shelf board heights in [0, 1] from Stage 2 Z-histogram peaks."""
    if len(stage2_pts) < 60:
        return [0.05, 0.37, 0.68, 0.98]
    z = np.asarray(stage2_pts[:, 2], dtype=np.float64)
    z0, z1 = [float(x) for x in np.percentile(z, [1.5, 98.5])]
    span = z1 - z0
    if span < 0.35:
        return [0.08, 0.95]

    n_bins = 36
    hist, edges = np.histogram(z, bins=n_bins, range=(z0, z1))
    # Light 3-bin smoothing so thick wooden boards merge into clean single peaks
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    sm = np.convolve(hist.astype(np.float64), kernel, mode="same")
    thresh = max(float(sm.max()) * 0.28, float(np.median(sm)) * 1.25)

    peaks: list[tuple[float, float]] = []
    for i in range(n_bins):
        left = sm[i - 1] if i > 0 else -1.0
        right = sm[i + 1] if i + 1 < n_bins else -1.0
        if sm[i] >= left and sm[i] >= right and sm[i] >= thresh:
            frac = (0.5 * (edges[i] + edges[i + 1]) - z0) / span
            peaks.append((frac, float(sm[i])))

    # Non-maximum suppression within 0.16 vertical fraction (~18-22cm minimum shelf spacing)
    peaks.sort(key=lambda x: -x[1])
    selected: list[float] = []
    for frac, _val in peaks:
        if all(abs(frac - s) >= 0.16 for s in selected):
            selected.append(round(float(np.clip(frac, 0.03, 0.98)), 3))
        if len(selected) >= max_tiers:
            break
    selected.sort()

    # Always ensure bottom and top shelf bounds are present for a coherent standing rack
    if len(selected) < min_tiers:
        n_est = int(np.clip(round(span / 0.36) + 1, min_tiers, max_tiers))
        return [round(float(x), 3) for x in np.linspace(0.05, 0.98, n_est)]
    if selected[0] > 0.22:
        selected.insert(0, 0.05)
    if selected[-1] < 0.80:
        selected.append(0.98)
    if len(selected) > max_tiers:
        selected = [round(float(x), 3) for x in np.linspace(selected[0], selected[-1], max_tiers)]
    return selected


def detect_furniture_scaffold_plan(
    category: str,
    stage2_pts: np.ndarray | None,
    *,
    floor_z_m: float | None,
    floor_plane: tuple[float, float, float] | None = None,
    ref_rgba_path: Path | None = None,
    scene_type: str = "indoor",
    amodal_prior: dict[str, Any] | None = None,
) -> ScaffoldPlan | None:
    """Return a `ScaffoldPlan` when a floor-standing furniture item is visibly leg-truncated or hole-occluded.

    Returns `None` for non-indoor scenes, non-furniture categories, or already-complete scans so
    well-scanned objects keep their standard Hybrid-A (Omni-BBox / TripoSG) pipeline untouched.
    """
    if (scene_type or "indoor").strip().lower() != "indoor":
        return None
    if floor_z_m is None or stage2_pts is None or len(stage2_pts) < 40:
        return None

    cat_l = (category or "").strip().lower()
    is_chair = cat_l in CHAIR_SCAFFOLD_CATEGORIES or ("chair" in cat_l and "wheel" not in cat_l)
    is_table = cat_l in TABLE_SCAFFOLD_CATEGORIES or any(k in cat_l for k in ("dining table", "coffee table", "desk"))
    is_shelf = cat_l in SHELF_SCAFFOLD_CATEGORIES or any(k in cat_l for k in ("bookshelf", "bookcase", "shelving"))
    is_stool = cat_l in STOOL_SCAFFOLD_CATEGORIES
    if not (is_chair or is_table or is_shelf or is_stool):
        return None

    pts = np.asarray(stage2_pts[:, :3], dtype=np.float64)
    z_lo, z_hi = [float(x) for x in np.percentile(pts[:, 2], [2.0, 98.0])]
    h_obs = max(0.02, z_hi - z_lo)
    xy_ctr = np.median(pts[:, :2], axis=0)
    floor_local = eval_floor_z_at_xy(xy_ctr, float(floor_z_m), floor_plane)
    gap_floor = z_lo - floor_local
    h_full = z_hi - floor_local

    # Horizontal principal extents
    xy_rel = pts[:, :2] - xy_ctr[None, :]
    evals, evecs = np.linalg.eigh(np.cov(xy_rel.T))
    proj = xy_rel @ evecs
    ext_h0 = float(np.percentile(proj[:, 0], 99.0) - np.percentile(proj[:, 0], 1.0))
    ext_h1 = float(np.percentile(proj[:, 1], 99.0) - np.percentile(proj[:, 1], 1.0))
    min_xy, max_xy = min(ext_h0, ext_h1), max(ext_h0, ext_h1)

    if is_chair:
        # Trigger only when clearly missing legs (truncated height or floating above floor)
        if not ((h_obs < 0.70 and h_full >= 0.62) or (gap_floor > 0.14 and h_full >= 0.62)):
            return None
        role = "office_chair" if any(k in cat_l for k in ("office", "swivel", "desk", "ergonomic")) else "dining_chair"
        w_m = float(np.clip(max_xy, 0.43, 0.64)) if max_xy <= 0.78 else 0.48
        h_m = float(np.clip(h_full, 0.78, 1.10))
        d_m = float(np.clip(max(w_m * 1.04, min_xy), 0.45, 0.64))
        reason = f"truncated_chair(h_obs={h_obs:.2f}m,gap={gap_floor:.2f}m,h_full={h_full:.2f}m)"
        return ScaffoldPlan(
            role=role,
            reason=reason,
            target_extents_m=[round(w_m, 3), round(h_m, 3), round(d_m, 3)],
            tier_fracs=[],
            use_raw_crop_image=False,
            floor_z_local=round(floor_local, 4),
            floor_z_clamp=round(float(floor_z_m), 4),
            observed_height_m=round(h_obs, 3),
            floor_gap_m=round(gap_floor, 3),
        )

    if is_stool:
        if max_xy < 0.22:
            return None
        if not ((h_obs < 0.36 and h_full >= 0.38) or (gap_floor > 0.15 and h_full >= 0.38)):
            return None
        w_m = float(np.clip(max_xy, 0.32, 0.50))
        h_m = float(np.clip(h_full, 0.40, 0.78))
        return ScaffoldPlan(
            role="stool",
            reason=f"truncated_stool(h_obs={h_obs:.2f}m,gap={gap_floor:.2f}m)",
            target_extents_m=[round(w_m, 3), round(h_m, 3), round(w_m, 3)],
            tier_fracs=[],
            use_raw_crop_image=False,
            floor_z_local=round(floor_local, 4),
            floor_z_clamp=round(float(floor_z_m), 4),
            observed_height_m=round(h_obs, 3),
            floor_gap_m=round(gap_floor, 3),
        )

    if is_table:
        # Trigger when tabletop is scanned without legs (thin Z span, hovering above floor,
        # OR transparent glass coffee table whose depth reflects/passes into the floor while
        # most points sit in a thin horizontal tabletop slab).
        am_l, am_w = 0.0, 0.0
        if isinstance(amodal_prior, dict) and amodal_prior.get("active"):
            am_ext = amodal_prior.get("amodal_extents_m")
            if isinstance(am_ext, (list, tuple)) and len(am_ext) >= 2:
                am_h = sorted([abs(float(am_ext[0])), abs(float(am_ext[1]))])
                am_w, am_l = am_h[0], am_h[1]
        eff_max_xy = max(max_xy, am_l if max_xy >= 0.35 else 0.0)
        eff_min_xy = max(min_xy, min(am_w, 1.50) if (min_xy < 0.48 and am_w >= 0.48) else min_xy)
        if eff_max_xy < 0.50:
            return None
        z_iqr = float(np.percentile(pts[:, 2], 75.0) - np.percentile(pts[:, 2], 25.0))
        is_coffee = ("coffee" in cat_l) or (h_full < 0.56)
        glass_coffee_collapse = is_coffee and h_full >= 0.30 and (gap_floor < -0.06 or z_iqr < 0.14)
        if not ((h_obs < 0.42 and h_full >= 0.36) or (gap_floor > 0.18 and h_full >= 0.36) or glass_coffee_collapse):
            return None
        role = "coffee_table" if is_coffee else "dining_table"
        l_m = float(np.clip(eff_max_xy, 0.55, 2.80))
        w_m = float(np.clip(eff_min_xy, 0.42, 1.80))
        h_m = float(np.clip(h_full, 0.36, 0.55) if is_coffee else np.clip(h_full, 0.66, 0.84))
        am_yaw: float | None = None
        if isinstance(amodal_prior, dict) and amodal_prior.get("active"):
            if amodal_prior.get("manhattan_yaw_rad") is not None:
                try:
                    am_yaw = float(amodal_prior["manhattan_yaw_rad"])
                except (TypeError, ValueError):
                    am_yaw = None
        return ScaffoldPlan(
            role=role,
            reason=f"truncated_table(h_obs={h_obs:.2f}m,gap={gap_floor:.2f}m,z_iqr={z_iqr:.2f}m,h_full={h_full:.2f}m)",
            target_extents_m=[round(l_m, 3), round(h_m, 3), round(w_m, 3)],
            tier_fracs=[],
            use_raw_crop_image=False,
            floor_z_local=round(floor_local, 4),
            floor_z_clamp=round(float(floor_z_m), 4),
            observed_height_m=round(h_obs, 3),
            floor_gap_m=round(gap_floor, 3),
            manhattan_yaw_rad=am_yaw,
        )

    if is_shelf:
        # Trigger on standing multi-tier shelves whose SAM 3 cutout has heavy occlusion holes from items
        if h_obs < 0.70 or max_xy < 0.55:
            return None
        fill_ratio = compute_mask_convex_fill_ratio(ref_rgba_path)
        if fill_ratio is not None and fill_ratio >= 0.72:
            return None
        tiers = detect_shelf_tier_fractions(pts)
        w_m = float(np.clip(max_xy, 0.55, 2.40))
        h_m = float(np.clip(h_obs, 0.72, 2.30))
        d_m = float(np.clip(min_xy, 0.28, 0.60))
        return ScaffoldPlan(
            role="shelf",
            reason=f"occluded_multitier_shelf(tiers={len(tiers)},fill={fill_ratio if fill_ratio is not None else -1:.2f})",
            target_extents_m=[round(w_m, 3), round(h_m, 3), round(d_m, 3)],
            tier_fracs=tiers,
            use_raw_crop_image=True,
            floor_z_local=round(floor_local, 4),
            floor_z_clamp=round(float(floor_z_m), 4),
            observed_height_m=round(h_obs, 3),
            floor_gap_m=round(gap_floor, 3),
            mask_fill_ratio=round(fill_ratio, 3) if fill_ratio is not None else None,
        )

    return None


def _sample_normalized_scaffold(mesh: trimesh.Trimesh, n_points: int = 2048, seed: int = 42) -> np.ndarray:
    """Normalize scaffold mesh to centered OpenGL Y-up [-0.96, +0.96] and sample deterministic surface points."""
    b0, b1 = mesh.bounds
    ctr = 0.5 * (b0 + b1)
    max_ext = max(float(np.max(b1 - b0)), 1e-6)
    m = mesh.copy()
    m.apply_translation(-ctr)
    m.apply_scale(1.92 / max_ext)
    pts, _ = trimesh.sample.sample_surface(m, n_points, seed=seed)
    return np.asarray(pts, dtype=np.float32)


def build_furniture_scaffold_points(plan: dict[str, Any] | ScaffoldPlan, *, n_points: int = 2048) -> np.ndarray:
    """Build a clean normalized (N, 3) OpenGL Y-up (`+Z` front) coarse 3D scaffold for Hunyuan3D-Omni."""
    d = plan.to_dict() if isinstance(plan, ScaffoldPlan) else dict(plan)
    role = str(d.get("role") or "dining_chair")
    ext = [float(x) for x in (d.get("target_extents_m") or [0.46, 0.96, 0.48])]
    W, H, D = max(0.20, ext[0]), max(0.25, ext[1]), max(0.20, ext[2])
    parts: list[trimesh.Trimesh] = []

    if role == "dining_chair":
        seat_y = 0.48 * H
        seat_h = max(0.06, 0.08 * H)
        seat = trimesh.creation.box(extents=[W, seat_h, D * 0.94])
        seat.apply_translation([0.0, seat_y, 0.02 * D])
        parts.append(seat)

        back_h = H - seat_y
        back = trimesh.creation.box(extents=[W * 0.97, back_h, max(0.048, 0.11 * D)])
        back.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-5.5), [1, 0, 0]))
        back.apply_translation([0.0, seat_y + 0.5 * back_h, -0.42 * D])
        parts.append(back)

        leg_r = max(0.016, 0.040 * min(W, D))
        leg_h = max(0.12, seat_y - 0.01)
        for sx in (-0.41 * W, 0.41 * W):
            for sz in (-0.39 * D, 0.40 * D):
                leg = trimesh.creation.cylinder(radius=leg_r, height=leg_h, sections=12)
                leg.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90.0), [1, 0, 0]))
                leg.apply_translation([sx, 0.5 * leg_h, sz])
                parts.append(leg)

    elif role == "office_chair":
        seat_y = 0.48 * H
        seat = trimesh.creation.box(extents=[W * 0.92, max(0.065, 0.08 * H), D * 0.90])
        seat.apply_translation([0.0, seat_y, 0.02 * D])
        parts.append(seat)

        back_h = H - seat_y
        back = trimesh.creation.box(extents=[W * 0.88, back_h, max(0.05, 0.11 * D)])
        back.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-7.0), [1, 0, 0]))
        back.apply_translation([0.0, seat_y + 0.5 * back_h, -0.40 * D])
        parts.append(back)

        # Central gas-lift cylinder + 5-star caster base
        stem_h = max(0.15, seat_y - 0.08)
        stem = trimesh.creation.cylinder(radius=0.032, height=stem_h, sections=12)
        stem.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90.0), [1, 0, 0]))
        stem.apply_translation([0.0, 0.08 + 0.5 * stem_h, 0.0])
        parts.append(stem)

        arm_len = 0.46 * max(W, D)
        for k in range(5):
            ang = 2.0 * math.pi * k / 5.0
            spoke = trimesh.creation.box(extents=[arm_len, 0.042, 0.042])
            spoke.apply_translation([0.5 * arm_len, 0.055, 0.0])
            spoke.apply_transform(trimesh.transformations.rotation_matrix(ang, [0, 1, 0]))
            parts.append(spoke)

    elif role == "stool":
        seat_h = max(0.05, 0.10 * H)
        seat = trimesh.creation.box(extents=[W, seat_h, D])
        seat.apply_translation([0.0, H - 0.5 * seat_h, 0.0])
        parts.append(seat)
        leg_h = H - seat_h
        for sx in (-0.38 * W, 0.38 * W):
            for sz in (-0.38 * D, 0.38 * D):
                leg = trimesh.creation.cylinder(radius=max(0.015, 0.045 * W), height=leg_h, sections=12)
                leg.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90.0), [1, 0, 0]))
                leg.apply_translation([sx, 0.5 * leg_h, sz])
                parts.append(leg)

    elif role in {"dining_table", "coffee_table"}:
        top_t = max(0.038, 0.072 * H)
        top = trimesh.creation.box(extents=[W, top_t, D])
        top.apply_translation([0.0, H - 0.5 * top_t, 0.0])
        parts.append(top)

        apron_h = max(0.035, 0.065 * H)
        apron_y = H - top_t - 0.5 * apron_h
        for sz in (-0.40 * D, 0.40 * D):
            r = trimesh.creation.box(extents=[0.84 * W, apron_h, 0.032])
            r.apply_translation([0.0, apron_y, sz])
            parts.append(r)
        for sx in (-0.42 * W, 0.42 * W):
            r = trimesh.creation.box(extents=[0.032, apron_h, 0.80 * D])
            r.apply_translation([sx, apron_y, 0.0])
            parts.append(r)

        leg_h = H - top_t
        leg_w = float(np.clip(0.055 * min(W, D), 0.040, 0.070))
        for sx in (-0.42 * W, 0.42 * W):
            for sz in (-0.40 * D, 0.40 * D):
                leg = trimesh.creation.box(extents=[leg_w, leg_h, leg_w])
                leg.apply_translation([sx, 0.5 * leg_h, sz])
                parts.append(leg)

    elif role == "shelf":
        tiers = [float(f) for f in (d.get("tier_fracs") or [0.06, 0.37, 0.68, 0.98])]
        board_t = max(0.028, 0.030 * H)
        post_w = max(0.028, 0.026 * W)
        for tf in tiers:
            y_sh = float(np.clip(tf, 0.03, 0.98)) * H
            board = trimesh.creation.box(extents=[W, board_t, D])
            board.apply_translation([0.0, y_sh, 0.0])
            parts.append(board)
        for sx in (-0.485 * W, 0.485 * W):
            for sz in (-0.46 * D, 0.46 * D):
                post = trimesh.creation.box(extents=[post_w, H, post_w])
                post.apply_translation([sx, 0.5 * H, sz])
                parts.append(post)
            for tf in tiers:
                y_sh = float(np.clip(tf, 0.03, 0.98)) * H
                brace = trimesh.creation.box(extents=[post_w, post_w, D])
                brace.apply_translation([sx, y_sh, 0.0])
                parts.append(brace)

    else:
        parts.append(trimesh.creation.box(extents=[W, H, D]))

    combined = trimesh.util.concatenate(parts)
    return _sample_normalized_scaffold(combined, n_points=n_points)


def prepare_unmasked_shelf_crop(bundle_path: Path, out_path: Path) -> Path | None:
    """Extract a clean unmasked rectangular crop of the best unclipped shelf view (trims top decor margin)."""
    if not bundle_path.is_file():
        return None
    try:
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        views = bundle.get("views") or []
        if not views:
            return None
        # Prefer unclipped front-ish views with large area
        ordered = sorted(
            views,
            key=lambda v: (0 if not v.get("clipped", False) else 1, -float(v.get("ref_quality", v.get("area", 0)))),
        )
        v0 = ordered[0]
        rp = Path(str(v0.get("rgb_path") or ""))
        if not rp.is_file():
            return None
        bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        H, W = bgr.shape[:2]
        x0, y0, x1, y1 = [int(round(float(c))) for c in (v0.get("xyxy") or [0, 0, W - 1, H - 1])]
        bw, bh = max(16, x1 - x0), max(16, y1 - y0)
        # Keep tight outer frame around shelf (avoids top vases & floor strips leaking in)
        cx0 = max(0, x0 - int(round(0.03 * bw)))
        cx1 = min(W, x1 + int(round(0.03 * bw)))
        cy0 = max(0, y0)
        cy1 = min(H, y1 + int(round(0.02 * bh)))
        crop = bgr[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return out_path
    except Exception:
        return None


def _compute_table_axes(
    stage2_pts: np.ndarray,
    *,
    manhattan_yaw_rad: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Fit exact tabletop plane normal `n_up`, minimum-area (or Manhattan-snapped) `u_long`, `u_front`, and extents."""
    ctr = stage2_pts.mean(axis=0)
    _evals, evecs = np.linalg.eigh(np.cov((stage2_pts - ctr[None, :]).T))
    n_up = evecs[:, 0].copy()
    if n_up[2] < 0:
        n_up = -n_up
    n_up /= max(float(np.linalg.norm(n_up)), 1e-8)
    # Guard against non-planar point clouds: keep within 16 deg of world +Z
    if float(n_up[2]) < math.cos(math.radians(16.0)):
        n_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Use minimum-area quantile bounding rectangle over [0, 90) deg instead of PCA so square or
    # diagonally-occluded tables align cleanly to their true straight edges (never the diagonal!).
    xy_rel = stage2_pts[:, :2] - ctr[:2][None, :]
    xy_search = xy_rel if len(xy_rel) <= 2000 else xy_rel[np.linspace(0, len(xy_rel) - 1, 2000, dtype=int)]
    angles = np.radians(np.arange(0, 90, 1, dtype=np.float64))
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    u_all = cos_a[:, None] * xy_search[None, :, 0] + sin_a[:, None] * xy_search[None, :, 1]
    v_all = -sin_a[:, None] * xy_search[None, :, 0] + cos_a[:, None] * xy_search[None, :, 1]
    du_all = np.percentile(u_all, 98.0, axis=1) - np.percentile(u_all, 2.0, axis=1)
    dv_all = np.percentile(v_all, 98.0, axis=1) - np.percentile(v_all, 2.0, axis=1)
    areas = du_all * dv_all
    best_i = int(np.argmin(areas))
    theta = float(angles[best_i])
    min_area = float(areas[best_i])

    # When room Manhattan yaw is provided (e.g. from Stage 3a+5a), snap corner-clipped rectangular/square
    # tables cleanly to the room axes whenever the Manhattan footprint fits without excessive slack.
    if manhattan_yaw_rad is not None and math.isfinite(float(manhattan_yaw_rad)):
        cm_y, sm_y = math.cos(float(manhattan_yaw_rad)), math.sin(float(manhattan_yaw_rad))
        um = cm_y * xy_search[:, 0] + sm_y * xy_search[:, 1]
        vm = -sm_y * xy_search[:, 0] + cm_y * xy_search[:, 1]
        m_area = float((np.percentile(um, 98.0) - np.percentile(um, 2.0)) * (np.percentile(vm, 98.0) - np.percentile(vm, 2.0)))
        if m_area <= 1.35 * max(min_area, 1e-4):
            theta = float(manhattan_yaw_rad)

    u_cand = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
    u_cand = u_cand - np.dot(u_cand, n_up) * n_up
    u_cand /= max(float(np.linalg.norm(u_cand)), 1e-8)
    v_cand = np.cross(u_cand, n_up)
    v_cand /= max(float(np.linalg.norm(v_cand)), 1e-8)

    rel_c = (stage2_pts - ctr[None, :]) @ np.stack([u_cand, n_up, v_cand], axis=1)
    x0, x1 = [float(v) for v in np.percentile(rel_c[:, 0], [1.0, 99.0])]
    z0, z1 = [float(v) for v in np.percentile(rel_c[:, 2], [1.0, 99.0])]
    if (z1 - z0) > (x1 - x0):
        u_long = v_cand
    else:
        u_long = u_cand
    if u_long[0] < 0:
        u_long = -u_long
    u_front = np.cross(u_long, n_up)
    u_front /= max(float(np.linalg.norm(u_front)), 1e-8)
    R_tbl = np.stack([u_long, n_up, u_front], axis=1)

    rel = (stage2_pts - ctr[None, :]) @ R_tbl
    x0, x1 = [float(v) for v in np.percentile(rel[:, 0], [1.0, 99.0])]
    z0, z1 = [float(v) for v in np.percentile(rel[:, 2], [1.0, 99.0])]
    y_top = float(np.percentile(rel[:, 1], 95.0))
    top_mid_w = ctr + R_tbl @ np.array([0.5 * (x0 + x1), y_top, 0.5 * (z0 + z1)], dtype=np.float64)
    return R_tbl, top_mid_w, n_up, u_long, max(0.30, x1 - x0), max(0.25, z1 - z0), y_top


def align_scaffold_furniture_world(
    raw_canon_mesh: trimesh.Trimesh,
    stage2_pts: np.ndarray,
    plan: dict[str, Any] | ScaffoldPlan,
    *,
    table_hints: list[dict[str, Any]] | None = None,
    camera_positions: np.ndarray | None = None,
    room_up: np.ndarray | None = None,
) -> dict[str, Any]:
    """Align a scaffold-generated canonical mesh directly to Stage 2 3D geometry & floor without Metric6D.

    Returns dict with:
      `canonical_mesh`, `world_mesh`, `T_world_obj_m`, `extents_m`, `stage2_chamfer_med_mm`,
      `local_y_frac_face`, `extra_metal_face_mask`.
    """
    d = plan.to_dict() if isinstance(plan, ScaffoldPlan) else dict(plan)
    role = str(d["role"])
    ext_t = [float(x) for x in d["target_extents_m"]]
    floor_clamp = float(d.get("floor_z_clamp", d.get("floor_z_local", -2.0)))

    pts = np.asarray(stage2_pts[:, :3], dtype=np.float64)
    v_c = np.asarray(raw_canon_mesh.vertices, dtype=np.float64)
    f_c = np.asarray(raw_canon_mesh.faces, dtype=np.int64)
    lo, hi = v_c.min(axis=0), v_c.max(axis=0)

    n_up = np.asarray(room_up, dtype=np.float64) if room_up is not None else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if n_up[2] < 0:
        n_up = -n_up
    n_up /= max(float(np.linalg.norm(n_up)), 1e-8)

    extra_metal_face: np.ndarray | None = None

    if role in {"dining_table", "coffee_table"}:
        R_wo, top_mid_w, n_tbl, _u_long, L_tbl, W_tbl, _ = _compute_table_axes(
            pts, manhattan_yaw_rad=d.get("manhattan_yaw_rad")
        )
        H_tbl = float(ext_t[1])
        v_n = np.empty_like(v_c)
        v_n[:, 0] = (v_c[:, 0] - 0.5 * (lo[0] + hi[0])) / max(hi[0] - lo[0], 1e-6) * L_tbl
        v_n[:, 1] = (v_c[:, 1] - hi[1]) / max(hi[1] - lo[1], 1e-6) * H_tbl  # y in [-H_tbl, 0]
        v_n[:, 2] = (v_c[:, 2] - 0.5 * (lo[2] + hi[2])) / max(hi[2] - lo[2], 1e-6) * W_tbl
        y_frac_v = np.clip((v_n[:, 1] + H_tbl) / max(H_tbl, 1e-6), 0.0, 1.0)
        y_frac_face = y_frac_v[f_c].mean(axis=1)

        v_w = v_n @ R_wo.T + top_mid_w[None, :]
        v_w[:, 2] = np.maximum(v_w[:, 2], floor_clamp - 0.004)
        t_ctr = top_mid_w - R_wo @ np.array([0.0, 0.5 * H_tbl, 0.0], dtype=np.float64)
        canon_centered = trimesh.Trimesh(vertices=v_n + np.array([0.0, 0.5 * H_tbl, 0.0]), faces=f_c.copy(), process=False)
        world_m = trimesh.Trimesh(vertices=v_w, faces=f_c.copy(), process=False)

        sub_m, _ = trimesh.sample.sample_surface(world_m, 2500, seed=42)
        sub_p = pts[np.linspace(0, len(pts) - 1, min(800, len(pts)), dtype=int)]
        chamf_mm = float(np.median(cKDTree(sub_m).query(sub_p, k=1)[0])) * 1000.0
        ext_out = [L_tbl, H_tbl, W_tbl]

    elif role in {"dining_chair", "office_chair", "stool"}:
        W_ch, H_ch, D_ch = float(ext_t[0]), float(ext_t[1]), float(ext_t[2])
        ch_ctr = pts.mean(axis=0)
        v_n = np.empty_like(v_c)
        v_n[:, 0] = (v_c[:, 0] - 0.5 * (lo[0] + hi[0])) / max(hi[0] - lo[0], 1e-6) * W_ch
        v_n[:, 1] = (v_c[:, 1] - hi[1]) / max(hi[1] - lo[1], 1e-6) * H_ch  # y in [-H_ch, 0]
        v_n[:, 2] = (v_c[:, 2] - 0.5 * (lo[2] + hi[2])) / max(hi[2] - lo[2], 1e-6) * D_ch
        y_frac_v = np.clip((v_n[:, 1] + H_ch) / max(H_ch, 1e-6), 0.0, 1.0)
        y_frac_face = y_frac_v[f_c].mean(axis=1)

        # Determine inward facing direction hint (closest table centerline if nearby, else full 360° search)
        f_hint: np.ndarray | None = None
        if table_hints:
            best_d = 1.65
            for th in table_hints:
                sa = np.asarray(th["seg_a"], dtype=np.float64)
                sb = np.asarray(th["seg_b"], dtype=np.float64)
                ab = sb - sa
                t_s = float(np.clip(np.dot(ch_ctr - sa, ab) / max(float(np.dot(ab, ab)), 1e-6), 0.0, 1.0))
                cp = sa + t_s * ab
                dist_h = float(np.linalg.norm((cp - ch_ctr)[:2]))
                if dist_h < best_d:
                    best_d = dist_h
                    fv = cp - ch_ctr
                    fv = fv - np.dot(fv, n_up) * n_up
                    if float(np.linalg.norm(fv)) > 1e-4:
                        f_hint = fv / np.linalg.norm(fv)
                        if th.get("n_up") is not None:
                            n_up = np.asarray(th["n_up"], dtype=np.float64)

        if f_hint is not None:
            r_hint = np.cross(n_up, f_hint)
            r_hint /= max(float(np.linalg.norm(r_hint)), 1e-8)
            yaw_grid = list(range(-24, 25, 3))
            reg_w = 0.0004
        else:
            f0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            f0 = f0 - np.dot(f0, n_up) * n_up
            f0 /= max(float(np.linalg.norm(f0)), 1e-8)
            f_hint = f0
            r_hint = np.cross(n_up, f_hint)
            r_hint /= max(float(np.linalg.norm(r_hint)), 1e-8)
            yaw_grid = list(range(0, 360, 10))
            reg_w = 0.0

        mesh_n_tmp = trimesh.Trimesh(vertices=v_n, faces=f_c, process=False)
        sub_m, _ = trimesh.sample.sample_surface(mesh_n_tmp, 2500, seed=42)
        sub_p = pts[np.linspace(0, len(pts) - 1, min(800, len(pts)), dtype=int)]
        top_sub_z = sub_m[sub_m[:, 1] > -0.35 * H_ch, 2]
        top_mesh_z = float(np.median(top_sub_z)) if (role != "stool" and len(top_sub_z) > 0) else 0.0

        ply_up = (pts - ch_ctr[None, :]) @ n_up
        top_up_val = float(np.percentile(ply_up, 98.0))
        top_mask = ply_up >= (top_up_val - 0.34)
        top_pts = pts[top_mask] if int(top_mask.sum()) >= 25 else pts

        best_cost = 1e9
        best_res: tuple[np.ndarray, np.ndarray, float] | None = None
        for dyaw_deg in yaw_grid:
            ang = math.radians(dyaw_deg)
            c, s = math.cos(ang), math.sin(ang)
            f_dir = c * f_hint + s * r_hint
            f_dir /= np.linalg.norm(f_dir)
            r_dir = np.cross(n_up, f_dir)
            r_dir /= np.linalg.norm(r_dir)
            R_cand = np.stack([r_dir, n_up, f_dir], axis=1)

            tp_loc = (top_pts - ch_ctr[None, :]) @ R_cand
            x_anc = float(np.median(tp_loc[:, 0]))
            z_anc = float(np.percentile(tp_loc[:, 2], 35.0)) if role != "stool" else float(np.median(tp_loc[:, 2]))
            origin_w = ch_ctr + R_cand @ np.array([x_anc, top_up_val, z_anc - top_mesh_z], dtype=np.float64)

            mw = sub_m @ R_cand.T + origin_w[None, :]
            dists, _ = cKDTree(mw).query(sub_p, k=1)
            med_d = float(np.median(dists))
            p80_d = float(np.percentile(dists, 80.0))
            cost = med_d + 0.35 * p80_d + reg_w * abs(dyaw_deg)
            if cost < best_cost:
                best_cost = cost
                best_res = (R_cand, origin_w, med_d)

        assert best_res is not None
        R_wo, origin_w, med_d = best_res
        v_w = v_n @ R_wo.T + origin_w[None, :]
        v_w[:, 2] = np.maximum(v_w[:, 2], floor_clamp - 0.004)
        t_ctr = origin_w - R_wo @ np.array([0.0, 0.5 * H_ch, 0.0], dtype=np.float64)
        canon_centered = trimesh.Trimesh(vertices=v_n + np.array([0.0, 0.5 * H_ch, 0.0]), faces=f_c.copy(), process=False)
        world_m = trimesh.Trimesh(vertices=v_w, faces=f_c.copy(), process=False)
        chamf_mm = med_d * 1000.0
        ext_out = [W_ch, H_ch, D_ch]

    else:  # shelf
        sh_ctr = pts.mean(axis=0)
        xy = pts[:, :2] - sh_ctr[:2][None, :]
        _ev2, evec2 = np.linalg.eigh(np.cov(xy.T))
        nf_2d = evec2[:, 0].copy()  # depth axis perpendicular to wall
        # Orient front toward cameras or room interior
        ref_xy = np.median(camera_positions[:, :2], axis=0) if (camera_positions is not None and len(camera_positions) > 0) else np.zeros(2)
        if float(np.dot(nf_2d, ref_xy - sh_ctr[:2])) < 0:
            nf_2d = -nf_2d
        n_front = np.array([nf_2d[0], nf_2d[1], 0.0], dtype=np.float64)
        n_front /= max(float(np.linalg.norm(n_front)), 1e-8)
        n_s_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_right = np.cross(n_s_up, n_front)
        u_right /= np.linalg.norm(u_right)
        R_wo = np.stack([u_right, n_s_up, n_front], axis=1)

        rel = (pts - sh_ctr[None, :]) @ R_wo
        sx0, sx1 = [float(x) for x in np.percentile(rel[:, 0], [1.0, 99.0])]
        sz0, sz1 = [float(x) for x in np.percentile(rel[:, 2], [2.0, 98.0])]
        sy0, sy1 = [float(x) for x in np.percentile(pts[:, 2], [1.5, 98.5])]
        W_sh = max(0.40, sx1 - sx0)
        H_sh = max(0.45, sy1 - sy0)
        D_sh = float(np.clip(sz1 - sz0, 0.30, 0.56))
        sh_ctr_w = sh_ctr + R_wo @ np.array([0.5 * (sx0 + sx1), 0.0, 0.5 * (sz0 + sz1)], dtype=np.float64)
        sh_ctr_w[2] = 0.5 * (sy0 + sy1)

        v_n = np.empty_like(v_c)
        v_n[:, 0] = (v_c[:, 0] - 0.5 * (lo[0] + hi[0])) / max(hi[0] - lo[0], 1e-6) * W_sh
        v_n[:, 1] = (v_c[:, 1] - 0.5 * (lo[1] + hi[1])) / max(hi[1] - lo[1], 1e-6) * H_sh
        v_n[:, 2] = (v_c[:, 2] - 0.5 * (lo[2] + hi[2])) / max(hi[2] - lo[2], 1e-6) * D_sh

        body_m = trimesh.Trimesh(vertices=v_n, faces=f_c.copy(), process=False)
        foot_gap = sy0 - floor_clamp
        if 0.03 < foot_gap <= 0.35:
            feet_parts = []
            for fx_s in (-0.485 * W_sh, 0.485 * W_sh):
                for fz_s in (-0.45 * D_sh, 0.45 * D_sh):
                    ft = trimesh.creation.box(extents=[0.035, foot_gap + 0.02, 0.035])
                    ft.apply_translation([fx_s, -0.5 * H_sh - 0.5 * foot_gap + 0.01, fz_s])
                    feet_parts.append(ft)
            canon_centered = trimesh.util.concatenate([body_m, trimesh.util.concatenate(feet_parts)])
        else:
            canon_centered = body_m

        fc_loc = canon_centered.triangles_center
        extra_metal_face = (np.abs(fc_loc[:, 0]) > 0.455 * W_sh) | (fc_loc[:, 1] < -0.5 * H_sh - 0.005)
        y_frac_face = np.clip((fc_loc[:, 1] + 0.5 * H_sh) / max(H_sh, 1e-6), 0.0, 1.0)

        v_w = np.asarray(canon_centered.vertices, dtype=np.float64) @ R_wo.T + sh_ctr_w[None, :]
        world_m = trimesh.Trimesh(vertices=v_w, faces=canon_centered.faces.copy(), process=False)
        t_ctr = sh_ctr_w

        sub_m, _ = trimesh.sample.sample_surface(world_m, 3000, seed=42)
        sub_p = pts[np.linspace(0, len(pts) - 1, min(900, len(pts)), dtype=int)]
        chamf_mm = float(np.median(cKDTree(sub_m).query(sub_p, k=1)[0])) * 1000.0
        ext_out = [W_sh, float(v_w[:, 2].max() - v_w[:, 2].min()), D_sh]

    T_wo = np.eye(4, dtype=np.float64)
    T_wo[:3, :3] = R_wo
    T_wo[:3, 3] = t_ctr

    return {
        "canonical_mesh": canon_centered,
        "world_mesh": world_m,
        "T_world_obj_m": T_wo,
        "extents_m": [round(float(x), 4) for x in ext_out],
        "stage2_chamfer_med_mm": round(float(chamf_mm), 2),
        "local_y_frac_face": y_frac_face,
        "extra_metal_face_mask": extra_metal_face,
    }


def _load_depth_m_from_view(vm: dict[str, Any], target_hw: tuple[int, int], repo_root: Path) -> np.ndarray | None:
    dp = vm.get("depth_path")
    if not dp:
        return None
    p = Path(str(dp))
    if not p.is_absolute():
        p = (repo_root / p).resolve()
    if not p.is_file():
        return None
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    scale = float(vm.get("depth_scale", 1000.0))
    d_m = raw.astype(np.float32) / max(scale, 1e-6)
    h, w = target_hw
    if d_m.shape[:2] != (h, w):
        d_m = cv2.resize(d_m, (w, h), interpolation=cv2.INTER_NEAREST)
    return d_m


def bake_scaffold_furniture_hd_uv(
    mesh_w: trimesh.Trimesh,
    bundle_path: Path,
    *,
    role: str,
    local_y_frac_face: np.ndarray | None = None,
    extra_metal_face_mask: np.ndarray | None = None,
    max_views: int = 6,
    tile_size: int = 448,
    depth_tol_m: float = 0.055,
    material_name: str = "hd_scaffold_mesh",
    repo_root: Path | None = None,
) -> trimesh.Trimesh:
    """Depth-occlusion-gated HD UV texture baker with clean leg/frame material protection."""
    root = repo_root or Path(__file__).resolve().parents[3]
    if not bundle_path.is_file() or len(mesh_w.faces) == 0:
        return mesh_w

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    raw_views = bundle.get("views") or []
    if not raw_views:
        return mesh_w

    # Select up to `max_views` azimuth-diverse views
    chosen = [raw_views[0]]
    pool = list(raw_views[1:])
    while len(chosen) < max_views and pool:
        c_az = [float(c.get("azim_deg", 0.0)) for c in chosen]
        best_i = max(
            range(len(pool)),
            key=lambda i: min(abs((float(pool[i].get("azim_deg", 0.0)) - a + 180.0) % 360.0 - 180.0) for a in c_az),
        )
        chosen.append(pool.pop(best_i))

    verts = np.asarray(mesh_w.vertices, dtype=np.float64)
    faces = np.asarray(mesh_w.faces, dtype=np.int64)
    n_faces = len(faces)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)

    if local_y_frac_face is None or len(local_y_frac_face) != n_faces:
        z_lo, z_hi = float(verts[:, 2].min()), float(verts[:, 2].max())
        local_y_frac_face = np.clip((centroids[:, 2] - z_lo) / max(z_hi - z_lo, 1e-6), 0.0, 1.0)

    is_chair_like = role in {"dining_chair", "office_chair", "stool"}
    is_table_like = role in {"dining_table", "coffee_table"}
    if is_chair_like:
        is_leg = local_y_frac_face < (0.85 if role == "stool" else 0.44)
        leg_rgb = np.array([46, 36, 30], dtype=np.uint8)
        body_fallback = np.array([202, 194, 188], dtype=np.uint8)
    elif is_table_like:
        is_leg = local_y_frac_face < 0.88
        leg_rgb = np.array([38, 38, 42], dtype=np.uint8)
        body_fallback = np.array([128, 104, 82], dtype=np.uint8)
    else:  # shelf
        is_leg = (
            np.asarray(extra_metal_face_mask, dtype=bool)
            if (extra_metal_face_mask is not None and len(extra_metal_face_mask) == n_faces)
            else np.zeros(n_faces, dtype=bool)
        )
        leg_rgb = np.array([50, 52, 56], dtype=np.uint8)
        body_fallback = np.array([136, 108, 82], dtype=np.uint8)

    n_views = len(chosen)
    n_cols = min(3, max(1, n_views))
    n_rows = int(math.ceil(n_views / float(n_cols)))
    pad_px = 3
    cell_w = tile_size + 2 * pad_px
    cell_h = tile_size + 2 * pad_px
    swatch_h = 36
    atlas_w = n_cols * cell_w
    atlas_h = n_rows * cell_h + swatch_h
    canvas = np.full((atlas_h, atlas_w, 3), 185, dtype=np.uint8)

    scores = np.zeros((n_faces, n_views), dtype=np.float32)
    view_meta: list[dict[str, Any]] = []
    obs_body_samples: list[np.ndarray] = []

    for k, vm in enumerate(chosen):
        rp = Path(str(vm.get("rgb_path") or ""))
        if not rp.is_absolute():
            rp = (root / rp).resolve()
        if not rp.is_file():
            view_meta.append({"valid": False})
            continue
        bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
        if bgr is None:
            view_meta.append({"valid": False})
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        depth_m = _load_depth_m_from_view(vm, (H, W), root)

        T_cw = np.asarray(vm["T_cw"], dtype=np.float64)
        R_wc, t_wc = T_cw[:3, :3], T_cw[:3, 3]
        cam_pos = -R_wc.T @ t_wc
        K = np.asarray(vm["K"], dtype=np.float64)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

        vc_all = verts @ R_wc.T + t_wc[None, :]
        z_all = vc_all[:, 2]
        in_f = z_all > 0.10
        if not np.any(in_f):
            view_meta.append({"valid": False})
            continue
        u_all = vc_all[:, 0] * fx / np.maximum(z_all, 1e-4) + cx
        v_all = vc_all[:, 1] * fy / np.maximum(z_all, 1e-4) + cy
        in_img = in_f & (u_all >= 0) & (u_all < W) & (v_all >= 0) & (v_all < H)
        if not np.any(in_img):
            view_meta.append({"valid": False})
            continue

        ux0, ux1 = float(u_all[in_img].min()), float(u_all[in_img].max())
        vy0, vy1 = float(v_all[in_img].min()), float(v_all[in_img].max())
        bw, bh = max(16.0, ux1 - ux0), max(16.0, vy1 - vy0)
        cx0 = max(0, int(math.floor(ux0 - 0.04 * bw)))
        cy0 = max(0, int(math.floor(vy0 - 0.04 * bh)))
        cx1 = min(W, int(math.ceil(ux1 + 0.04 * bw)))
        cy1 = min(H, int(math.ceil(vy1 + 0.04 * bh)))
        crop_w, crop_h = cx1 - cx0, cy1 - cy0
        if crop_w < 12 or crop_h < 12:
            view_meta.append({"valid": False})
            continue

        rgb_crop = rgb[cy0:cy1, cx0:cx1]
        interp = cv2.INTER_AREA if (crop_w > tile_size or crop_h > tile_size) else cv2.INTER_LANCZOS4
        tile = cv2.resize(rgb_crop, (tile_size, tile_size), interpolation=interp)
        tile_p = cv2.copyMakeBorder(tile, pad_px, pad_px, pad_px, pad_px, borderType=cv2.BORDER_REPLICATE)
        rg, cg = divmod(k, n_cols)
        canvas[rg * cell_h : (rg + 1) * cell_h, cg * cell_w : (cg + 1) * cell_w] = tile_p

        cc = centroids @ R_wc.T + t_wc[None, :]
        zc = cc[:, 2]
        uc = cc[:, 0] * fx / np.maximum(zc, 1e-4) + cx
        vc = cc[:, 1] * fy / np.maximum(zc, 1e-4) + cy
        u_f, v_f, z_f = u_all[faces], v_all[faces], z_all[faces]
        vdir = cam_pos[None, :] - centroids
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-6)
        cos_v = np.sum(fn * vdir, axis=1)

        in_crop = (
            (zc > 0.14)
            & (z_f.min(axis=1) > 0.10)
            & (cos_v > 0.16)
            & (u_f.min(axis=1) >= cx0 + 2) & (u_f.max(axis=1) <= cx1 - 2)
            & (v_f.min(axis=1) >= cy0 + 2) & (v_f.max(axis=1) <= cy1 - 2)
        )
        if is_chair_like or is_table_like:
            in_crop &= ~is_leg

        # Optional SAM 3 mask check when depth map is unavailable
        mask_full: np.ndarray | None = None
        if depth_m is None and vm.get("mask_path"):
            mp = Path(str(vm["mask_path"]))
            if not mp.is_absolute():
                mp = (root / mp).resolve()
            if mp.is_file():
                mi = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if mi is not None:
                    if mi.shape[:2] != (H, W):
                        mi = cv2.resize(mi, (W, H), interpolation=cv2.INTER_NEAREST)
                    mask_full = mi > 127

        idx_in = np.nonzero(in_crop)[0]
        if len(idx_in) > 0:
            if depth_m is not None:
                ui = np.clip(np.round(uc[idx_in]).astype(np.int32), 0, W - 1)
                vi = np.clip(np.round(vc[idx_in]).astype(np.int32), 0, H - 1)
                d_obs = depth_m[vi, ui]
                vis_ok = (d_obs > 0.12) & (np.abs(zc[idx_in] - d_obs) <= depth_tol_m)
                v_ok = np.zeros(len(idx_in), dtype=np.int32)
                for j in range(3):
                    uj = np.clip(np.round(u_f[idx_in, j]).astype(np.int32), 0, W - 1)
                    vj = np.clip(np.round(v_f[idx_in, j]).astype(np.int32), 0, H - 1)
                    dj = depth_m[vj, uj]
                    v_ok += ((dj > 0.12) & (np.abs(z_f[idx_in, j] - dj) <= depth_tol_m * 1.35)).astype(np.int32)
                vis_ok &= v_ok >= 2
                d_conf = np.exp(-0.5 * ((zc[idx_in[vis_ok]] - d_obs[vis_ok]) / max(0.5 * depth_tol_m, 0.015)) ** 2)
            elif mask_full is not None:
                ui = np.clip(np.round(uc[idx_in]).astype(np.int32), 0, W - 1)
                vi = np.clip(np.round(vc[idx_in]).astype(np.int32), 0, H - 1)
                vis_ok = mask_full[vi, ui]
                d_conf = np.ones(int(vis_ok.sum()), dtype=np.float64)
            else:
                vis_ok = np.ones(len(idx_in), dtype=bool)
                d_conf = np.ones(len(idx_in), dtype=np.float64)

            if np.any(vis_ok):
                ok_ids = idx_in[vis_ok]
                sc = (np.power(cos_v[ok_ids], 1.5) * d_conf) / np.power(np.maximum(zc[ok_ids], 0.25), 1.2)
                scores[ok_ids, k] = sc.astype(np.float32)
                samp = rgb[
                    np.clip(np.round(vc[ok_ids]).astype(np.int32), 0, H - 1),
                    np.clip(np.round(uc[ok_ids]).astype(np.int32), 0, W - 1),
                ]
                if len(samp) > 0:
                    obs_body_samples.append(samp[:: max(1, len(samp) // 200)])

        view_meta.append(
            {
                "valid": True,
                "R_wc": R_wc,
                "t_wc": t_wc,
                "K": K,
                "cx0": cx0,
                "cy0": cy0,
                "crop_w": crop_w,
                "crop_h": crop_h,
                "tile": tile,
            }
        )

    best_val = scores.max(axis=1)
    has_vis = best_val > 0.0
    labels = np.where(has_vis, np.argmax(scores, axis=1), -1).astype(np.int32)

    if n_views > 1 and np.any(has_vis):
        try:
            adj = np.asarray(mesh_w.face_adjacency, dtype=np.int64)
            fa, fb = adj[:, 0], adj[:, 1]
            ok_e = has_vis[fa] & has_vis[fb]
            fa, fb = fa[ok_e], fb[ok_e]
            eligible = scores >= (0.35 * best_val)[:, None]
            for _ in range(3):
                votes = np.zeros((n_faces, n_views), dtype=np.float32)
                np.add.at(votes, (fa, labels[fb]), 1.0)
                np.add.at(votes, (fb, labels[fa]), 1.0)
                comb = np.where(eligible, scores * (1.0 + 0.45 * votes), -1.0)
                labels = np.where(has_vis, np.argmax(comb, axis=1).astype(np.int32), -1)
        except Exception:
            pass

    n_swatches = 16
    swatch_w = max(8, atlas_w // n_swatches)
    med_body = np.median(np.concatenate(obs_body_samples, axis=0), axis=0).astype(np.uint8) if obs_body_samples else body_fallback
    palette = np.tile(med_body, (n_swatches, 1))
    palette[0] = leg_rgb
    palette[1] = body_fallback

    unseen_idx = np.nonzero(labels < 0)[0]
    unseen_sw = np.full(len(unseen_idx), 2, dtype=np.int32)
    unseen_sw[is_leg[unseen_idx]] = 0

    obs_body_idx = np.nonzero((labels >= 0) & (~is_leg))[0]
    unseen_body_pos = np.nonzero(~is_leg[unseen_idx])[0]
    if len(obs_body_idx) > 20 and len(unseen_body_pos) > 0:
        obs_rgb = np.zeros((len(obs_body_idx), 3), dtype=np.float64)
        for k in range(n_views):
            vm = view_meta[k]
            if not vm.get("valid"):
                continue
            sub = np.nonzero(labels[obs_body_idx] == k)[0]
            if len(sub) == 0:
                continue
            f_ids = obs_body_idx[sub]
            pc = centroids[f_ids] @ vm["R_wc"].T + vm["t_wc"][None, :]
            z = np.maximum(pc[:, 2], 0.05)
            K = vm["K"]
            upx = pc[:, 0] * K[0, 0] / z + K[0, 2]
            vpx = pc[:, 1] * K[1, 1] / z + K[1, 2]
            tx = np.clip(np.round(((upx - vm["cx0"]) / float(vm["crop_w"])) * (tile_size - 1)).astype(np.int32), 0, tile_size - 1)
            ty = np.clip(np.round(((vpx - vm["cy0"]) / float(vm["crop_h"])) * (tile_size - 1)).astype(np.int32), 0, tile_size - 1)
            obs_rgb[sub] = vm["tile"][ty, tx].astype(np.float64)

        tree = cKDTree(centroids[obs_body_idx])
        _, nn = tree.query(centroids[unseen_idx[unseen_body_pos]], k=min(5, len(obs_body_idx)))
        ub_rgb = obs_rgb[nn].mean(axis=1) if nn.ndim == 2 else obs_rgb[nn]
        lum = 0.299 * ub_rgb[:, 0] + 0.587 * ub_rgb[:, 1] + 0.114 * ub_rgb[:, 2]
        order = np.argsort(lum)
        buckets = np.array_split(order, min(n_swatches - 2, len(order)))
        for bi, bidx in enumerate(buckets):
            if len(bidx) > 0:
                palette[2 + bi] = np.clip(np.round(np.median(ub_rgb[bidx], axis=0)), 0, 255).astype(np.uint8)
        diffs = ub_rgb[:, None, :] - palette[2:, :].astype(np.float64)[None, :, :]
        unseen_sw[unseen_body_pos] = 2 + np.argmin(np.sum(diffs * diffs, axis=2), axis=1).astype(np.int32)

    y_sw0 = n_rows * cell_h
    for si in range(n_swatches):
        x0 = si * swatch_w
        x1 = atlas_w if si == n_swatches - 1 else (si + 1) * swatch_w
        canvas[y_sw0:atlas_h, x0:x1] = palette[si]

    out_v, out_f, out_uv = [], [], []
    v_off = 0
    for k in range(n_views):
        vm = view_meta[k]
        if not vm.get("valid"):
            continue
        f_idx = np.nonzero(labels == k)[0]
        if len(f_idx) == 0:
            continue
        fk = faces[f_idx]
        uv_idx, inv = np.unique(fk.reshape(-1), return_inverse=True)
        vk = verts[uv_idx]
        floc = inv.reshape(-1, 3) + v_off
        pc = vk @ vm["R_wc"].T + vm["t_wc"][None, :]
        z = np.maximum(pc[:, 2], 0.05)
        K = vm["K"]
        upx = pc[:, 0] * K[0, 0] / z + K[0, 2]
        vpx = pc[:, 1] * K[1, 1] / z + K[1, 2]
        un = np.clip((upx - vm["cx0"]) / float(vm["crop_w"]), 0.0, 1.0)
        vn = np.clip((vpx - vm["cy0"]) / float(vm["crop_h"]), 0.0, 1.0)
        rg, cg = divmod(k, n_cols)
        px_a = cg * cell_w + pad_px + un * max(tile_size - 1.0, 1.0)
        py_a = rg * cell_h + pad_px + vn * max(tile_size - 1.0, 1.0)
        uv_k = np.stack([(px_a + 0.5) / atlas_w, 1.0 - (py_a + 0.5) / atlas_h], axis=-1).astype(np.float32)
        out_v.append(vk.astype(np.float32))
        out_f.append(floc)
        out_uv.append(uv_k)
        v_off += len(vk)

    if len(unseen_idx) > 0:
        for si in np.unique(unseen_sw):
            sub_u = unseen_idx[unseen_sw == si]
            fs = faces[sub_u]
            uv_idx, inv = np.unique(fs.reshape(-1), return_inverse=True)
            vs = verts[uv_idx]
            floc = inv.reshape(-1, 3) + v_off
            x0 = int(si) * swatch_w
            x1 = atlas_w if int(si) == n_swatches - 1 else (int(si) + 1) * swatch_w
            uc_s = (0.5 * (x0 + x1)) / float(atlas_w)
            vc_s = 1.0 - (0.5 * (y_sw0 + atlas_h)) / float(atlas_h)
            uv_s = np.tile(np.array([[uc_s, vc_s]], dtype=np.float32), (len(vs), 1))
            out_v.append(vs.astype(np.float32))
            out_f.append(floc)
            out_uv.append(uv_s)
            v_off += len(vs)

    if not out_f:
        return mesh_w

    mat = trimesh.visual.material.PBRMaterial(
        name=material_name,
        baseColorTexture=Image.fromarray(canvas, mode="RGB"),
        metallicFactor=0.05 if not is_chair_like else 0.0,
        roughnessFactor=0.80,
        doubleSided=True,
    )
    textured = trimesh.Trimesh(
        vertices=np.concatenate(out_v, axis=0),
        faces=np.concatenate(out_f, axis=0),
        visual=trimesh.visual.TextureVisuals(uv=np.concatenate(out_uv, axis=0), material=mat),
        process=False,
    )
    _ = textured.vertex_normals
    return textured


def align_all_scaffold_furniture(
    manifest_path: Path,
    stage4_dir: Path,
    *,
    overwrite: bool = False,
) -> int:
    """Align all scaffold-generated furniture items in `manifest.json` directly to Stage 2 3D geometry.

    Runs BEFORE Metric6D localization so Metric6D naturally skips these already-localized objects and
    never crushes their completed legs against occluded 2D SAM 3 masks.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get("objects", [])
    meshes_dir = stage4_dir / "generated_meshes"
    loc_root = stage4_dir / "localized"
    loc_root.mkdir(parents=True, exist_ok=True)

    # First collect table centerline hints (both scaffolded and regular tables in Stage 2)
    table_hints: list[dict[str, Any]] = []
    for item in manifest:
        cat_l = str(item.get("category") or "").strip().lower()
        if not (cat_l in TABLE_SCAFFOLD_CATEGORIES or "table" in cat_l or "desk" in cat_l):
            continue
        ply_p = Path(str(item.get("stage2_ply") or ""))
        if not ply_p.is_file():
            continue
        try:
            pts = np.asarray(trimesh.load(str(ply_p), process=False).vertices, dtype=np.float64)
            if len(pts) < 40:
                continue
            _R, top_mid, n_up, u_long, L_tbl, _W_tbl, _ = _compute_table_axes(pts)
            table_hints.append(
                {
                    "instance_id": str(item["instance_id"]),
                    "seg_a": (top_mid - 0.32 * L_tbl * u_long).tolist(),
                    "seg_b": (top_mid + 0.32 * L_tbl * u_long).tolist(),
                    "n_up": n_up.tolist(),
                }
            )
        except Exception:
            continue

    aligned = 0
    for item in manifest:
        plan = item.get("scaffold_plan")
        if not isinstance(plan, dict) or not plan.get("role"):
            continue
        iid = str(item["instance_id"])
        obj_loc_dir = loc_root / iid
        pose_json = obj_loc_dir / "pose_result.json"
        if pose_json.is_file() and not overwrite:
            try:
                if json.loads(pose_json.read_text(encoding="utf-8")).get("method") == "scaffold_3d_grounded":
                    aligned += 1
                    continue
            except Exception:
                pass

        mesh_p = meshes_dir / f"{iid}.glb"
        ply_p = Path(str(item.get("stage2_ply") or ""))
        bundle_p = Path(str(item.get("bundle_path") or ""))
        if not mesh_p.is_file() or not ply_p.is_file():
            continue

        raw_m = trimesh.load(str(mesh_p), force="mesh", process=False)
        pts = np.asarray(trimesh.load(str(ply_p), process=False).vertices, dtype=np.float64)
        if not isinstance(raw_m, trimesh.Trimesh) or len(raw_m.faces) < 20 or len(pts) < 30:
            continue

        cam_pos = None
        if bundle_p.is_file():
            try:
                b = json.loads(bundle_p.read_text(encoding="utf-8"))
                cam_pos = np.array(
                    [np.asarray(v["T_c2w"], dtype=np.float64)[:3, 3] for v in (b.get("views") or []) if "T_c2w" in v],
                    dtype=np.float64,
                )
            except Exception:
                cam_pos = None

        res = align_scaffold_furniture_world(
            raw_m,
            pts,
            plan,
            table_hints=table_hints,
            camera_positions=cam_pos,
        )
        obj_loc_dir.mkdir(parents=True, exist_ok=True)
        canon_glb = obj_loc_dir / f"{iid}_canonical.glb"
        world_glb = obj_loc_dir / f"{iid}_world.glb"
        res["canonical_mesh"].export(str(canon_glb))
        res["world_mesh"].export(str(world_glb))

        # Save per-face part hints alongside pose_result for occlusion-safe UV baking
        part_npz = obj_loc_dir / "scaffold_parts.npz"
        np.savez_compressed(
            str(part_npz),
            local_y_frac_face=np.asarray(res["local_y_frac_face"], dtype=np.float32),
            extra_metal_face_mask=(
                np.asarray(res["extra_metal_face_mask"], dtype=np.uint8)
                if res["extra_metal_face_mask"] is not None
                else np.zeros(0, dtype=np.uint8)
            ),
        )

        # Convert 3D Chamfer agreement into a calibrated proxy score for logging while storing exact mm
        chamf_mm = float(res["stage2_chamfer_med_mm"])
        chamf_score = round(float(np.clip(1.0 - chamf_mm / 120.0, 0.0, 0.95)), 4)

        pose_json.write_text(
            json.dumps(
                {
                    "instance_id": iid,
                    "category": str(item.get("category") or ""),
                    "method": "scaffold_3d_grounded",
                    "scaffold_role": str(plan["role"]),
                    "scaffold_reason": str(plan.get("reason") or ""),
                    "floor_z_clamp": float(plan.get("floor_z_clamp", -2.0)),
                    "stage2_chamfer_med_mm": chamf_mm,
                    "final_multiview_mask_iou": chamf_score,
                    "per_view_iou": {},
                    "metric6d_pass2_score": 0.0,
                    "extents_m": res["extents_m"],
                    "T_world_obj_m": res["T_world_obj_m"].tolist(),
                    "canonical_mesh_glb": str(canon_glb.resolve()),
                    "world_mesh_glb": str(world_glb.resolve()),
                    "scaffold_parts_npz": str(part_npz.resolve()),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[scaffold_align] {iid:24s} role={plan['role']:13s} "
            f"S2_chamf={chamf_mm:5.1f}mm ext={[round(x, 2) for x in res['extents_m']]}m",
            flush=True,
        )
        aligned += 1

    return aligned
