"""Stage 5: Architectural shell (walls/floor/ceiling/doors/windows), built-in elevations,
large furniture consolidation, ground polylines, and unified 3D/2D exports.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Polygon, box as shapely_box
from shapely.ops import polygonize, unary_union
import trimesh

from scenedex.schema import (
    GroundPolyline,
    OBB3D,
    ObjectInstance,
    ObjectProfile,
    SceneMap,
    StructurePlane,
)


# ---------------------------------------------------------------------------
# Coordinate helpers (World Z-up <-> Manhattan XY-aligned frame)
# ---------------------------------------------------------------------------

def _rot2d(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def world_to_manhattan(pts_xyz: np.ndarray, theta: float) -> np.ndarray:
    R = _rot2d(-theta)
    out = np.empty_like(pts_xyz, dtype=np.float64)
    out[:, :2] = pts_xyz[:, :2] @ R.T
    out[:, 2] = pts_xyz[:, 2]
    return out


def manhattan_to_world(pts_xyz: np.ndarray, theta: float) -> np.ndarray:
    R = _rot2d(theta)
    out = np.empty_like(pts_xyz, dtype=np.float64)
    out[:, :2] = pts_xyz[:, :2] @ R.T
    out[:, 2] = pts_xyz[:, 2]
    return out


def manhattan_box_to_obb(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    theta: float,
) -> OBB3D:
    """Create a world-frame OBB3D from an axis-aligned box in the Manhattan frame."""
    cx_m, cy_m, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    ctr_w = manhattan_to_world(np.array([[cx_m, cy_m, cz]]), theta)[0]
    c, s = math.cos(theta), math.sin(theta)
    R_w = [
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ]
    return OBB3D(
        center=(float(ctr_w[0]), float(ctr_w[1]), float(ctr_w[2])),
        extent=(float(max(0.02, x1 - x0)), float(max(0.02, y1 - y0)), float(max(0.02, z1 - z0))),
        rotation=R_w,
        yaw_rad=float(theta),
    )


def _create_colored_box_mesh_world(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    theta: float,
    rgba: tuple[int, int, int, int],
) -> trimesh.Trimesh:
    ext = np.array([max(0.02, x1 - x0), max(0.02, y1 - y0), max(0.02, z1 - z0)], dtype=np.float64)
    m = trimesh.creation.box(extents=ext)
    ctr_m = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)], dtype=np.float64)
    v = np.asarray(m.vertices, dtype=np.float64) + ctr_m[None, :]
    m.vertices = manhattan_to_world(v, theta)
    colors = np.tile(np.array(rgba, dtype=np.uint8), (len(m.vertices), 1))
    m.visual = trimesh.visual.ColorVisuals(mesh=m, vertex_colors=colors)
    return m


def _create_desk_mesh_world(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_floor: float,
    z_top: float,
    theta: float,
    rgba_top: tuple[int, int, int, int],
    rgba_leg: tuple[int, int, int, int] | None = None,
) -> trimesh.Trimesh:
    """Create a clean 3D architectural desk/table mesh (tabletop slab + 4 grounded legs)."""
    slab_t = 0.045
    z_slab_bot = max(z_floor + 0.10, z_top - slab_t)
    parts = [_create_colored_box_mesh_world(x0, x1, y0, y1, z_slab_bot, z_top, theta, rgba_top)]
    leg_c = rgba_leg or (
        max(40, int(rgba_top[0] * 0.86)),
        max(40, int(rgba_top[1] * 0.86)),
        max(40, int(rgba_top[2] * 0.86)),
        255,
    )
    leg_w = 0.045
    inset = min(0.04, 0.15 * min(x1 - x0, y1 - y0))
    xs = [x0 + inset, max(x0 + inset, x1 - inset - leg_w)]
    ys = [y0 + inset, max(y0 + inset, y1 - inset - leg_w)]
    for lx in xs:
        for ly in ys:
            parts.append(
                _create_colored_box_mesh_world(lx, lx + leg_w, ly, ly + leg_w, z_floor, z_slab_bot, theta, leg_c)
            )
    merged = trimesh.util.concatenate(parts)
    return merged


# ---------------------------------------------------------------------------
# 5.1 Architectural Shell (Walls, Floor, Ceiling, Doors, Windows)
# ---------------------------------------------------------------------------

@dataclass
class VerifiedWall:
    wall_id: str
    a_m: np.ndarray  # (2,) in Manhattan XY
    b_m: np.ndarray  # (2,) in Manhattan XY
    z_floor: float
    z_ceil: float
    thickness: float
    support_pts: int
    coverage: float
    is_interior: bool
    inward_n_m: tuple[float, float] = (0.0, 0.0)
    opening_type: str | None = None  # "door" | "window" | None
    opening_t0: float = 0.0
    opening_t1: float = 0.0
    opening_z0: float = 0.0
    opening_z1: float = 0.0


def _snap_walls_orthogonal_manhattan(
    raw_walls: list[dict[str, Any]],
    pts_m: np.ndarray,
    theta: float,
    cam_xy_m: np.ndarray | None = None,
    raw_doors: list[dict[str, Any]] | None = None,
    raw_windows: list[dict[str, Any]] | None = None,
) -> tuple[list[VerifiedWall], Polygon, float, float]:
    """Verify SpatialLM walls against LiDAR, keep interior room shell, snap to LiDAR & close corners."""
    # 1. Exact floor & ceiling Z from RANSAC/histogram of horizontal points
    z_vals = pts_m[:, 2]
    z_hist, z_edges = np.histogram(z_vals, bins=160)
    # Floor is dominant peak in bottom 25% of Z range
    z_lo_lim = float(np.percentile(z_vals, 25))
    lo_bins = np.where(z_edges[:-1] < z_lo_lim)[0]
    f_bin = lo_bins[int(np.argmax(z_hist[lo_bins]))] if lo_bins.size else 0
    z_floor = float(np.median(z_vals[(z_vals >= z_edges[f_bin] - 0.04) & (z_vals <= z_edges[f_bin + 1] + 0.04)]))

    # Ceiling from SpatialLM median wall height or upper LiDAR 99th percentile
    sp_heights = [float(w["height"]) for w in raw_walls if w.get("height", 0) > 1.8]
    z_ceil_lidar = float(np.percentile(z_vals, 99.2))
    z_ceil = max(z_ceil_lidar, z_floor + (float(np.median(sp_heights)) if sp_heights else 2.38))
    if z_ceil - z_floor > 3.2:
        z_ceil = z_floor + 2.45

    wall_band_pts = pts_m[(z_vals > z_floor + 0.18) & (z_vals < z_ceil - 0.12)]

    # 2. Convert SpatialLM walls to Manhattan XY, snap shared corners cleanly BEFORE polygonize
    seg_records: list[dict[str, Any]] = []
    for w in raw_walls:
        a_w = np.array([[w["ax"], w["ay"], z_floor]], dtype=np.float64)
        b_w = np.array([[w["bx"], w["by"], z_floor]], dtype=np.float64)
        a_m = world_to_manhattan(a_w, theta)[0, :2]
        b_m = world_to_manhattan(b_w, theta)[0, :2]
        dx, dy = abs(b_m[0] - a_m[0]), abs(b_m[1] - a_m[1])
        if dx >= dy:
            ym = 0.5 * (a_m[1] + b_m[1])
            a_m[1] = b_m[1] = ym
            orient = "H"
        else:
            xm = 0.5 * (a_m[0] + b_m[0])
            a_m[0] = b_m[0] = xm
            orient = "V"
        L = float(np.linalg.norm(b_m - a_m))
        if L < 0.25:
            continue
        seg_records.append({"id": int(w["id"]), "a": a_m, "b": b_m, "orient": orient, "len": L})

    def _snap_hv_corners(segs: list[dict[str, Any]], tol: float = 0.14) -> None:
        # Snap H-V corners to exact intersection points so shapely polygonize closes every loop
        for i, r1 in enumerate(segs):
            for j, r2 in enumerate(segs):
                if i >= j or r1["orient"] == r2["orient"]:
                    continue
                for e1 in ("a", "b"):
                    for e2 in ("a", "b"):
                        if float(np.linalg.norm(r1[e1] - r2[e2])) < tol:
                            if r1["orient"] == "H":
                                corner = np.array([r2["a"][0], r1["a"][1]], dtype=np.float64)
                            else:
                                corner = np.array([r1["a"][0], r2["a"][1]], dtype=np.float64)
                            r1[e1] = corner.copy()
                            r2[e2] = corner.copy()

    def _build_observed_floor_polygon(
        floor_xy: np.ndarray,
        cam_xy: np.ndarray | None,
        cell_m: float = 0.25,
    ) -> Polygon:
        """Build a clean orthogonal Manhattan floor polygon from real floor-band points + walked trajectory."""
        from scipy import ndimage as _ndi

        pts_parts = [floor_xy] if len(floor_xy) > 0 else []
        traj_dense_list: list[np.ndarray] = []
        if cam_xy is not None and len(cam_xy) > 0:
            # Densify consecutive camera trajectory segments every 0.15m so no walkway gap exists
            for k in range(len(cam_xy) - 1):
                p0, p1 = cam_xy[k], cam_xy[k + 1]
                d = float(np.linalg.norm(p1 - p0))
                n_s = max(1, int(math.ceil(d / 0.15)))
                ts = np.linspace(0.0, 1.0, n_s + 1)[:, None]
                traj_dense_list.append(p0[None, :] * (1.0 - ts) + p1[None, :] * ts)
            if not traj_dense_list:
                traj_dense_list.append(cam_xy)
            traj_dense = np.vstack(traj_dense_list)
            pts_parts.append(traj_dense)
        else:
            traj_dense = np.empty((0, 2), dtype=np.float64)

        all_xy = np.vstack(pts_parts) if pts_parts else pts_m[:, :2]
        x_min, y_min = all_xy.min(axis=0) - 1.2
        x_max, y_max = all_xy.max(axis=0) + 1.2
        nx = max(4, int(math.ceil((x_max - x_min) / cell_m)) + 1)
        ny = max(4, int(math.ceil((y_max - y_min) / cell_m)) + 1)

        occ = np.zeros((nx, ny), dtype=bool)
        if len(floor_xy) > 0:
            fx = np.clip(np.floor((floor_xy[:, 0] - x_min) / cell_m).astype(int), 0, nx - 1)
            fy = np.clip(np.floor((floor_xy[:, 1] - y_min) / cell_m).astype(int), 0, ny - 1)
            cnt_grid = np.zeros((nx, ny), dtype=np.int32)
            np.add.at(cnt_grid, (fx, fy), 1)
            occ |= cnt_grid >= 3

        # Always guarantee walkable floor directly under the camera trajectory (~0.75m half-width)
        if len(traj_dense) > 0:
            tx = np.clip(np.floor((traj_dense[:, 0] - x_min) / cell_m).astype(int), 0, nx - 1)
            ty = np.clip(np.floor((traj_dense[:, 1] - y_min) / cell_m).astype(int), 0, ny - 1)
            traj_mask = np.zeros((nx, ny), dtype=bool)
            traj_mask[tx, ty] = True
            rad = max(1, int(round(0.75 / cell_m)))
            struct_r = np.ones((2 * rad + 1, 2 * rad + 1), dtype=bool)
            occ |= _ndi.binary_dilation(traj_mask, structure=struct_r)

        # Morphological closing fills furniture shadows (desks/chairs/beds resting on the floor)
        occ = _ndi.binary_closing(occ, structure=np.ones((5, 5), dtype=bool))
        occ = _ndi.binary_fill_holes(occ)

        # Keep largest connected component (or components touched by camera trajectory)
        lbl, n_cc = _ndi.label(occ)
        if n_cc > 1:
            if len(traj_dense) > 0:
                tx = np.clip(np.floor((traj_dense[:, 0] - x_min) / cell_m).astype(int), 0, nx - 1)
                ty = np.clip(np.floor((traj_dense[:, 1] - y_min) / cell_m).astype(int), 0, ny - 1)
                cam_ccs = {int(c) for c in lbl[tx, ty] if c > 0}
                if cam_ccs:
                    occ = np.isin(lbl, list(cam_ccs))
                else:
                    sizes = np.bincount(lbl.ravel())
                    sizes[0] = 0
                    occ = lbl == int(np.argmax(sizes))
            else:
                sizes = np.bincount(lbl.ravel())
                sizes[0] = 0
                occ = lbl == int(np.argmax(sizes))
            occ = _ndi.binary_fill_holes(occ)

        # Build crisp union of occupied grid squares -> single clean exterior Manhattan polygon
        ixs, iys = np.nonzero(occ)
        if len(ixs) == 0:
            x0, y0 = np.percentile(pts_m[:, :2], 1.5, axis=0)
            x1, y1 = np.percentile(pts_m[:, :2], 98.5, axis=0)
            return shapely_box(float(x0), float(y0), float(x1), float(y1))

        # Merge contiguous horizontal runs per row for fast, clean union
        boxes: list[Polygon] = []
        for ix in np.unique(ixs):
            ys = np.sort(iys[ixs == ix])
            run_s = int(ys[0])
            run_e = run_s
            for yv in ys[1:]:
                yv_i = int(yv)
                if yv_i == run_e + 1:
                    run_e = yv_i
                else:
                    boxes.append(
                        shapely_box(
                            x_min + ix * cell_m,
                            y_min + run_s * cell_m,
                            x_min + (ix + 1) * cell_m,
                            y_min + (run_e + 1) * cell_m,
                        )
                    )
                    run_s = run_e = yv_i
            boxes.append(
                shapely_box(
                    x_min + ix * cell_m,
                    y_min + run_s * cell_m,
                    x_min + (ix + 1) * cell_m,
                    y_min + (run_e + 1) * cell_m,
                )
            )

        merged = unary_union(boxes)
        if merged.geom_type == "MultiPolygon":
            merged = max(merged.geoms, key=lambda g: g.area)
        # Drop tiny holes and simplify small stair-step notches cleanly
        ext_poly = Polygon(merged.exterior).simplify(cell_m * 0.85, preserve_topology=True)
        if not ext_poly.is_valid or ext_poly.area < 1.0:
            ext_poly = Polygon(merged.exterior).buffer(0)
            if ext_poly.geom_type == "MultiPolygon":
                ext_poly = max(ext_poly.geoms, key=lambda g: g.area)
        return ext_poly

    from shapely.geometry import Point as ShpPoint

    floor_band_xy = pts_m[np.abs(z_vals - z_floor) <= 0.12, :2]
    floor_sample_xy = floor_band_xy[:: max(1, len(floor_band_xy) // 400)] if len(floor_band_xy) > 0 else pts_m[::20, :2]
    cam_sample_xy = cam_xy_m if (cam_xy_m is not None and len(cam_xy_m) >= 4) else None

    def _coverage_ratio(poly: Polygon | None, pts_2d: np.ndarray | None, buf: float = 0.35) -> float:
        if poly is None or pts_2d is None or len(pts_2d) == 0:
            return 0.0
        pb = poly.buffer(buf)
        return float(sum(1 for p in pts_2d if pb.contains(ShpPoint(float(p[0]), float(p[1]))))) / float(len(pts_2d))

    def _select_visited_polygon(polys_in: list[Polygon]) -> Polygon | None:
        sample_pts = cam_sample_xy if cam_sample_xy is not None else floor_sample_xy
        visited: list[tuple[int, float, Polygon]] = []
        min_hits = max(2, int(round(0.06 * len(sample_pts)))) if len(sample_pts) > 0 else 1
        for poly in polys_in:
            if poly.area < 2.0:
                continue
            inside = sum(1 for p in sample_pts if poly.buffer(0.20).contains(ShpPoint(float(p[0]), float(p[1]))))
            if inside >= min_hits:
                visited.append((inside, float(poly.area), poly))
        if not visited:
            return None
        if len(visited) == 1:
            return visited[0][2]
        # Union all genuinely visited room polygons (handles multi-room / corridor + alcove layouts)
        unioned = unary_union([v[2] for v in visited])
        if unioned.geom_type == "Polygon":
            return Polygon(unioned.exterior)
        if unioned.geom_type == "MultiPolygon":
            # Keep largest visited connected region
            return Polygon(max(unioned.geoms, key=lambda g: g.area).exterior)
        return max(visited, key=lambda v: v[0] * 100.0 + v[1])[2]

    _snap_hv_corners(seg_records, tol=0.025)
    lines = [LineString([tuple(r["a"]), tuple(r["b"])]) for r in seg_records]
    polys = list(polygonize(unary_union(lines)))
    interior_poly: Polygon | None = _select_visited_polygon(polys)

    # Check if strict 2.5cm polygonization already covers the walked room & floor cleanly
    cam_cov = _coverage_ratio(interior_poly, cam_sample_xy, buf=0.40) if cam_sample_xy is not None else 1.0
    flr_cov = _coverage_ratio(interior_poly, floor_sample_xy, buf=0.35)
    if interior_poly is None or cam_cov < 0.78 or flr_cov < 0.65:
        for relax_tol in (0.12, 0.25, 0.40):
            _snap_hv_corners(seg_records, tol=relax_tol)
            lines = [LineString([tuple(r["a"]), tuple(r["b"])]) for r in seg_records]
            polys = list(polygonize(unary_union(lines)))
            cand = _select_visited_polygon(polys)
            c_cam = _coverage_ratio(cand, cam_sample_xy, buf=0.40) if cam_sample_xy is not None else 1.0
            c_flr = _coverage_ratio(cand, floor_sample_xy, buf=0.35)
            if cand is not None and (c_cam * 0.6 + c_flr * 0.4) > (cam_cov * 0.6 + flr_cov * 0.4) + 0.05:
                interior_poly = cand
                cam_cov, flr_cov = c_cam, c_flr
            if interior_poly is not None and cam_cov >= 0.78 and flr_cov >= 0.65:
                break

    # Open-plan / partial-wall / corridor augmentation: if SpatialLM failed to close a wall loop covering
    # the real walked floor (e.g., open office with doorways or partial scan), build the observed floor
    # directly from floor-band RGB-D points + walkable trajectory and union with any touching SpatialLM rooms!
    used_observed_floor = False
    if interior_poly is None or cam_cov < 0.78 or flr_cov < 0.62:
        used_observed_floor = True
        obs_poly = _build_observed_floor_polygon(floor_band_xy, cam_xy_m, cell_m=0.25)
        merge_parts = [obs_poly]
        if interior_poly is not None and interior_poly.buffer(0.35).intersects(obs_poly):
            merge_parts.append(interior_poly)
        # Also include any adjacent SpatialLM room polygon that touches the walked floor (e.g., side booth/alcove)
        for p in polys:
            if p.area >= 2.0 and p.buffer(0.35).intersects(obs_poly):
                flr_in_p = sum(1 for pt in floor_sample_xy if p.buffer(0.15).contains(ShpPoint(float(pt[0]), float(pt[1]))))
                if flr_in_p >= 6:
                    merge_parts.append(p)
        merged_floor = unary_union(merge_parts)
        if merged_floor.geom_type == "MultiPolygon":
            merged_floor = max(merged_floor.geoms, key=lambda g: g.area)
        interior_poly = Polygon(merged_floor.exterior).simplify(0.18, preserve_topology=True)
        if not interior_poly.is_valid:
            interior_poly = Polygon(merged_floor.exterior).buffer(0)
            if interior_poly.geom_type == "MultiPolygon":
                interior_poly = max(interior_poly.geoms, key=lambda g: g.area)

    # Keep walls lying on the interior boundary (closed-room mode) OR all LiDAR-verified walls
    # near/inside the walked floor (open-plan / corridor mode).
    kept_segs: list[dict[str, Any]] = []
    if used_observed_floor:
        # Deduplicate overlapping SpatialLM wall segments and keep those within 0.9m of the unified floor
        floor_env = interior_poly.buffer(0.90)
        for rec in seg_records:
            mid = 0.5 * (rec["a"] + rec["b"])
            if not floor_env.contains(ShpPoint(float(mid[0]), float(mid[1]))):
                continue
            dup = False
            for prev in kept_segs:
                if prev["orient"] != rec["orient"]:
                    continue
                pmid = 0.5 * (prev["a"] + prev["b"])
                if float(np.linalg.norm(mid - pmid)) < 0.25 and abs(prev["len"] - rec["len"]) < 0.35:
                    dup = True
                    break
            if not dup:
                kept_segs.append(rec)
    elif interior_poly is not None:
        boundary = interior_poly.exterior
        for rec in seg_records:
            mid = 0.5 * (rec["a"] + rec["b"])
            if boundary.distance(ShpPoint(float(mid[0]), float(mid[1]))) < 0.05:
                kept_segs.append(rec)
    else:
        kept_segs = seg_records

    # 3. Snap each kept wall perpendicular offset to LiDAR median (clamped to +/- 0.06m)
    #    while maintaining clean corner intersections!
    for rec in kept_segs:
        a, b = rec["a"], rec["b"]
        ab = b - a
        L = float(np.linalg.norm(ab))
        u = ab / max(L, 1e-6)
        n = np.array([-u[1], u[0]])
        rel = wall_band_pts[:, :2] - a[None, :]
        t = rel @ u
        d = rel @ n
        in_band = (t >= 0.05) & (t <= L - 0.05) & (np.abs(d) <= 0.18)
        cnt = int(in_band.sum())
        if cnt >= 120:
            bins = np.clip((t[in_band] / 0.15).astype(int), 0, max(0, int(L / 0.15)))
            cov = len(np.unique(bins)) / max(1, int(L / 0.15) + 1)
            med_d = float(np.clip(np.median(d[in_band]), -0.05, 0.05))
        else:
            cov = 0.0
            med_d = 0.0
        rec["support_pts"] = cnt
        rec["coverage"] = cov
        rec["shift_n"] = n * med_d

    # In open-plan mode, drop phantom SpatialLM walls with negligible real LiDAR/RGB-D support
    if used_observed_floor:
        supported = [r for r in kept_segs if r["support_pts"] >= 80 and r["coverage"] >= 0.20]
        if supported:
            kept_segs = supported

    # Apply subtle plane shifts and re-snap shared H-V corners cleanly on the filtered interior walls
    for rec in kept_segs:
        rec["a"] = rec["a"] + rec["shift_n"]
        rec["b"] = rec["b"] + rec["shift_n"]
    _snap_hv_corners(kept_segs, tol=0.12)

    # Rebuild refined interior polygon from snapped walls ONLY in closed-room mode (preserve observed floor otherwise!)
    if not used_observed_floor:
        snapped_lines = [LineString([tuple(r["a"]), tuple(r["b"])]) for r in kept_segs]
        snapped_polys = list(polygonize(unary_union(snapped_lines)))
        if snapped_polys:
            snapped_best = _select_visited_polygon(snapped_polys) or max(snapped_polys, key=lambda p: p.area)
            if snapped_best.area >= 0.85 * interior_poly.area:
                interior_poly = snapped_best

    # Fallback: if SpatialLM failed to produce a closed wall loop (< 4 walls), build clean Manhattan boundary walls
    if len(kept_segs) < 4:
        ring = np.asarray(interior_poly.exterior.coords, dtype=np.float64)
        kept_segs = []
        for idx_e in range(len(ring) - 1):
            a_e, b_e = ring[idx_e], ring[idx_e + 1]
            L_e = float(np.linalg.norm(b_e - a_e))
            if L_e < 0.25:
                continue
            u_e = (b_e - a_e) / max(L_e, 1e-6)
            n_e = np.array([-u_e[1], u_e[0]])
            rel = wall_band_pts[:, :2] - a_e[None, :]
            t = rel @ u_e
            d = rel @ n_e
            in_band = (t >= 0.05) & (t <= L_e - 0.05) & (np.abs(d) <= 0.22)
            cnt = int(in_band.sum())
            bins = np.clip((t[in_band] / 0.15).astype(int), 0, max(0, int(L_e / 0.15))) if cnt > 0 else np.array([], dtype=int)
            cov = len(np.unique(bins)) / max(1, int(L_e / 0.15) + 1) if cnt > 0 else 0.0
            kept_segs.append({"id": idx_e, "a": a_e, "b": b_e, "orient": "H" if abs(b_e[0] - a_e[0]) >= abs(b_e[1] - a_e[1]) else "V", "len": L_e, "support_pts": cnt, "coverage": cov})

    # 4. Detect Doorway & Window openings on verified interior walls
    #    - Doorway: very low LiDAR coverage (< 30%) on a short hallway end wall (0.7m..1.5m)
    #    - Window/Balcony facade: wall where substantial LiDAR rays pass >0.35m BEYOND the wall outside interior_poly
    from shapely.geometry import Point as ShpPoint

    ext_pts = wall_band_pts[::4, :2]
    outside_mask = np.array(
        [not interior_poly.buffer(0.20).contains(ShpPoint(float(p[0]), float(p[1]))) for p in ext_pts],
        dtype=bool,
    )
    outside_xy = ext_pts[outside_mask]

    verified: list[VerifiedWall] = []
    for rec in kept_segs:
        a, b = rec["a"], rec["b"]
        L = float(np.linalg.norm(b - a))
        if L < 0.08:
            continue
        u = (b - a) / max(L, 1e-6)
        n = np.array([-u[1], u[0]])
        # Ensure normal points INWARD toward interior_poly
        mid = 0.5 * (a + b)
        if not interior_poly.contains(ShpPoint(float(mid[0] + 0.15 * n[0]), float(mid[1] + 0.15 * n[1]))):
            n = -n

        vw = VerifiedWall(
            wall_id=f"wall_{len(verified):02d}",
            a_m=a,
            b_m=b,
            z_floor=z_floor,
            z_ceil=z_ceil,
            thickness=0.10,
            support_pts=int(rec["support_pts"]),
            coverage=float(rec["coverage"]),
            is_interior=True,
            inward_n_m=(float(n[0]), float(n[1])),
        )

        # Check doorway (unobstructed opening at hallway end)
        if rec["coverage"] < 0.30 and 0.65 <= L <= 1.60:
            vw.opening_type = "door"
            vw.opening_t0 = 0.05
            vw.opening_t1 = max(0.10, L - 0.05)
            vw.opening_z0 = z_floor
            vw.opening_z1 = min(z_ceil - 0.18, z_floor + 2.08)
        elif outside_xy.shape[0] > 40 and L >= 2.2:
            # Balcony/exterior glass window: require substantial deep exterior LiDAR points
            # spanning wide along the wall (> 1.4m wide AND >= 200 exterior points at depth 0.35..1.8m)
            rel_out = outside_xy - a[None, :]
            t_out = rel_out @ u
            d_out = rel_out @ n  # negative = outside interior_poly
            through = (t_out >= 0.0) & (t_out <= L) & (d_out < -0.35) & (d_out > -1.8)
            if int(through.sum()) >= 200:
                t_vals = t_out[through]
                span = float(np.percentile(t_vals, 95) - np.percentile(t_vals, 5))
                if span >= 1.4:
                    vw.opening_type = "window"
                    vw.opening_t0 = max(0.25, float(np.percentile(t_vals, 5)) - 0.10)
                    vw.opening_t1 = min(L - 0.25, float(np.percentile(t_vals, 95)) + 0.10)
                    vw.opening_z0 = z_floor + 0.08
                    vw.opening_z1 = z_ceil - 0.18

        verified.append(vw)

    # 5. Fuse SpatialLM-predicted doors & windows onto verified interior walls that don't already
    #    have an opening (handles glass doors/windows where pure-RGB depth doesn't penetrate).
    sp_openings: list[tuple[str, dict[str, Any]]] = []
    for d_item in (raw_doors or []):
        sp_openings.append(("door", d_item))
    for w_item in (raw_windows or []):
        sp_openings.append(("window", w_item))

    for op_type, op in sp_openings:
        pos = op.get("position")
        width = float(op.get("width") or 0.0)
        height = float(op.get("height") or 0.0)
        if not pos or len(pos) < 3 or width < 0.55 or height < 0.45:
            continue
        pos_m = world_to_manhattan(np.array([[float(pos[0]), float(pos[1]), float(pos[2])]]), theta)[0]

        best_vw: VerifiedWall | None = None
        best_dist = 0.45
        best_t = 0.0
        best_L = 0.0
        for vw in verified:
            if vw.opening_type is not None:
                continue
            ab = vw.b_m - vw.a_m
            L = float(np.linalg.norm(ab))
            if L < width + 0.12:
                continue
            u = ab / max(L, 1e-6)
            n = np.array([-u[1], u[0]])
            rel = pos_m[:2] - vw.a_m
            t_proj = float(np.dot(rel, u))
            d_perp = abs(float(np.dot(rel, n)))
            if -0.25 <= t_proj <= L + 0.25 and d_perp < best_dist:
                best_dist = d_perp
                best_vw = vw
                best_t = t_proj
                best_L = L

        if best_vw is None:
            continue

        t0 = max(0.08, best_t - 0.5 * width)
        t1 = min(best_L - 0.08, best_t + 0.5 * width)
        if t1 - t0 < 0.50:
            continue
        best_vw.opening_type = op_type
        best_vw.opening_t0 = float(t0)
        best_vw.opening_t1 = float(t1)
        if op_type == "door":
            best_vw.opening_z0 = float(z_floor)
            best_vw.opening_z1 = float(min(z_ceil - 0.12, z_floor + max(1.85, min(height, 2.25))))
        else:
            z_ctr = float(pos_m[2])
            z0 = max(z_floor + 0.08, z_ctr - 0.5 * height)
            z1 = min(z_ceil - 0.12, z_ctr + 0.5 * height)
            if z1 - z0 < 0.45:
                z0 = z_floor + 0.75
                z1 = min(z_ceil - 0.15, z_floor + 2.05)
            best_vw.opening_z0 = float(z0)
            best_vw.opening_z1 = float(z1)

    return verified, interior_poly, z_floor, z_ceil


def build_structure_planes(
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    z_floor: float,
    z_ceil: float,
    theta: float,
) -> list[StructurePlane]:
    """Convert verified walls, floor, ceiling, doors, and windows into schema `StructurePlane`s."""
    planes: list[StructurePlane] = []

    # Floor & ceiling polygons in world coordinates
    ring_m = np.asarray(interior_poly.exterior.coords[:-1], dtype=np.float64)
    floor_w = manhattan_to_world(np.column_stack([ring_m, np.full(len(ring_m), z_floor)]), theta)
    ceil_w = manhattan_to_world(np.column_stack([ring_m, np.full(len(ring_m), z_ceil)]), theta)
    planes.append(
        StructurePlane(
            plane_id="floor_00",
            label="floor",
            normal=(0.0, 0.0, 1.0),
            offset=-float(z_floor),
            polygon_3d=[(float(p[0]), float(p[1]), float(p[2])) for p in floor_w],
        )
    )
    planes.append(
        StructurePlane(
            plane_id="ceiling_00",
            label="ceiling",
            normal=(0.0, 0.0, -1.0),
            offset=float(z_ceil),
            polygon_3d=[(float(p[0]), float(p[1]), float(p[2])) for p in ceil_w],
        )
    )

    door_idx, win_idx = 0, 0
    for w in walls:
        a_w = manhattan_to_world(np.array([[w.a_m[0], w.a_m[1], w.z_floor]]), theta)[0]
        b_w = manhattan_to_world(np.array([[w.b_m[0], w.b_m[1], w.z_floor]]), theta)[0]
        ab = b_w[:2] - a_w[:2]
        L = float(np.linalg.norm(ab))
        u = ab / max(L, 1e-6)
        n = np.array([-u[1], u[0], 0.0], dtype=np.float64)
        offset = -float(np.dot(n, a_w))
        poly_w = [
            (float(a_w[0]), float(a_w[1]), float(w.z_floor)),
            (float(b_w[0]), float(b_w[1]), float(w.z_floor)),
            (float(b_w[0]), float(b_w[1]), float(w.z_ceil)),
            (float(a_w[0]), float(a_w[1]), float(w.z_ceil)),
        ]
        planes.append(
            StructurePlane(
                plane_id=w.wall_id,
                label="wall",
                normal=(float(n[0]), float(n[1]), 0.0),
                offset=offset,
                polygon_3d=poly_w,
            )
        )

        if w.opening_type in {"door", "window"} and w.opening_t1 > w.opening_t0 + 0.2:
            p0 = a_w[:2] + u * w.opening_t0
            p1 = a_w[:2] + u * w.opening_t1
            op_poly = [
                (float(p0[0]), float(p0[1]), float(w.opening_z0)),
                (float(p1[0]), float(p1[1]), float(w.opening_z0)),
                (float(p1[0]), float(p1[1]), float(w.opening_z1)),
                (float(p0[0]), float(p0[1]), float(w.opening_z1)),
            ]
            if w.opening_type == "door":
                pid = f"door_{door_idx:02d}"
                door_idx += 1
            else:
                pid = f"window_{win_idx:02d}"
                win_idx += 1
            planes.append(
                StructurePlane(
                    plane_id=pid,
                    label=w.opening_type,  # type: ignore[arg-type]
                    normal=(float(n[0]), float(n[1]), 0.0),
                    offset=offset,
                    polygon_3d=op_poly,
                )
            )
    return planes


# ---------------------------------------------------------------------------
# 5.2 Built-in Architectural Elevations & L-Shape Cabinetry Recovery
# ---------------------------------------------------------------------------

def _decompose_l_shape_manhattan(
    pm: np.ndarray,
    *,
    cell_m: float = 0.08,
    min_wing_points: int = 800,
) -> list[tuple[float, float, float, float, float, float]]:
    """Decompose an L-shaped Manhattan point cluster into 1 or 2 orthogonal rectangular boxes."""
    lo = np.percentile(pm, 2, axis=0)
    hi = np.percentile(pm, 98, axis=0)
    ext = hi - lo

    # Compute 2D occupancy ratio
    nx = max(1, int(math.ceil(ext[0] / cell_m)))
    ny = max(1, int(math.ceil(ext[1] / cell_m)))
    gx = np.clip(np.floor((pm[:, 0] - lo[0]) / cell_m).astype(int), 0, nx - 1)
    gy = np.clip(np.floor((pm[:, 1] - lo[1]) / cell_m).astype(int), 0, ny - 1)
    occ = len(set(zip(gx.tolist(), gy.tolist()))) / max(1, nx * ny)

    if occ >= 0.55 or min(ext[0], ext[1]) < 0.48 or max(ext[0], ext[1]) < 1.15:
        return [(float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2]))]

    # Try snapping points to the two dominant outer bands (min/max X and min/max Y)
    band = 0.42
    # Determine which X-edge (lo[0] or hi[0]) and Y-edge (lo[1] or hi[1]) have dense strips
    cnt_x_lo = int((pm[:, 0] < lo[0] + band).sum())
    cnt_x_hi = int((pm[:, 0] > hi[0] - band).sum())
    cnt_y_lo = int((pm[:, 1] < lo[1] + band).sum())
    cnt_y_hi = int((pm[:, 1] > hi[1] - band).sum())

    mask_x = (pm[:, 0] < lo[0] + band) if cnt_x_lo >= cnt_x_hi else (pm[:, 0] > hi[0] - band)
    mask_y = (pm[:, 1] < lo[1] + band) if cnt_y_lo >= cnt_y_hi else (pm[:, 1] > hi[1] - band)

    # Split non-overlapping wings: Wing 1 takes the longer span (Y-band along X), Wing 2 takes remaining X-band
    pts_y = pm[mask_y]
    pts_x_only = pm[mask_x & (~mask_y)]
    if pts_y.shape[0] < min_wing_points or pts_x_only.shape[0] < min_wing_points:
        return [(float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2]))]

    b1_lo, b1_hi = np.percentile(pts_y, 2, axis=0), np.percentile(pts_y, 98, axis=0)
    b2_lo, b2_hi = np.percentile(pts_x_only, 2, axis=0), np.percentile(pts_x_only, 98, axis=0)

    # Connect Wing 2 flush up to Wing 1's inner edge so the L-corner has zero gap
    if cnt_y_lo >= cnt_y_hi:
        b2_lo[1] = min(b2_lo[1], b1_hi[1])
    else:
        b2_hi[1] = max(b2_hi[1], b1_lo[1])

    z0 = float(min(b1_lo[2], b2_lo[2]))
    z1 = float(max(b1_hi[2], b2_hi[2]))
    return [
        (float(b1_lo[0]), float(b1_hi[0]), float(b1_lo[1]), float(b1_hi[1]), z0, z1),
        (float(b2_lo[0]), float(b2_hi[0]), float(b2_lo[1]), float(b2_hi[1]), z0, z1),
    ]


def _snap_box_depth_to_nearest_wall(
    box: tuple[float, float, float, float, float, float],
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    *,
    min_depth_m: float,
    max_depth_m: float = 0.72,
    max_wall_dist_m: float = 0.78,
) -> tuple[float, float, float, float, float, float]:
    """Expand a front-only LiDAR cabinet slab flush to its parent wall, ALWAYS inward into interior_poly."""
    from shapely.geometry import Point as ShpPoint

    x0, x1, y0, y1, z0, z1 = box
    dx, dy = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    best_wall: VerifiedWall | None = None
    best_dist = max_wall_dist_m
    want_h = dx >= dy

    for w in walls:
        w_is_h = abs(w.b_m[0] - w.a_m[0]) >= abs(w.b_m[1] - w.a_m[1])
        if w_is_h != want_h:
            continue
        if w_is_h:
            wx0, wx1 = min(w.a_m[0], w.b_m[0]), max(w.a_m[0], w.b_m[0])
            if x1 < wx0 - 0.15 or x0 > wx1 + 0.15:
                continue
            dist = abs(cy - w.a_m[1])
        else:
            wy0, wy1 = min(w.a_m[1], w.b_m[1]), max(w.a_m[1], w.b_m[1])
            if y1 < wy0 - 0.15 or y0 > wy1 + 0.15:
                continue
            dist = abs(cx - w.a_m[0])
        if dist < best_dist:
            best_dist = dist
            best_wall = w

    if best_wall is None:
        return box

    mid_w = 0.5 * (best_wall.a_m + best_wall.b_m)
    if want_h:
        wy = float(best_wall.a_m[1])
        # Determine inward Y direction using interior_poly!
        inward_pos = interior_poly.contains(ShpPoint(float(mid_w[0]), wy + 0.20))
        if inward_pos:
            y0 = wy + 0.015
            depth = float(np.clip(max(y1 - y0, min_depth_m), min_depth_m, max_depth_m))
            y1 = y0 + depth
        else:
            y1 = wy - 0.015
            depth = float(np.clip(max(y1 - y0, min_depth_m), min_depth_m, max_depth_m))
            y0 = y1 - depth
        # Clamp horizontal span cleanly inside wall ends
        wx0, wx1 = min(best_wall.a_m[0], best_wall.b_m[0]), max(best_wall.a_m[0], best_wall.b_m[0])
        x0 = max(x0, wx0 + 0.02)
        x1 = min(x1, wx1 - 0.02)
    else:
        wx = float(best_wall.a_m[0])
        inward_pos = interior_poly.contains(ShpPoint(wx + 0.20, float(mid_w[1])))
        if inward_pos:
            x0 = wx + 0.015
            depth = float(np.clip(max(x1 - x0, min_depth_m), min_depth_m, max_depth_m))
            x1 = x0 + depth
        else:
            x1 = wx - 0.015
            depth = float(np.clip(max(x1 - x0, min_depth_m), min_depth_m, max_depth_m))
            x0 = x1 - depth
        wy0, wy1 = min(best_wall.a_m[1], best_wall.b_m[1]), max(best_wall.a_m[1], best_wall.b_m[1])
        y0 = max(y0, wy0 + 0.02)
        y1 = min(y1, wy1 - 0.02)

    return (x0, x1, y0, y1, z0, z1)


def _boxes_overlap_3d(a: OBB3D, b: OBB3D) -> float:
    """Compute approximate AABB IoU (and max containment) between two OBB3Ds in world space."""
    ca, cb = a.corners(), b.corners()
    a0, a1 = ca.min(0), ca.max(0)
    b0, b1 = cb.min(0), cb.max(0)
    inter = np.maximum(0.0, np.minimum(a1, b1) - np.maximum(a0, b0))
    v_int = float(inter[0] * inter[1] * inter[2])
    va = float(np.prod(np.maximum(1e-4, a1 - a0)))
    vb = float(np.prod(np.maximum(1e-4, b1 - b0)))
    return v_int / max(1e-6, min(va, vb))


_TABLETOP_SUPPORT_SEEKER_CATS: frozenset[str] = frozenset(
    {
        "monitor",
        "computer monitor",
        "tv",
        "television",
        "laptop",
        "keyboard",
        "book",
        "cup",
        "mug",
        "bottle",
        "bowl",
        "plate",
        "tray",
        "lamp",
        "desk lamp",
        "table lamp",
        "mouse",
        "phone",
        "telephone",
        "printer",
        "speaker",
        "tissue box",
        "power strip",
        "router",
        "network switch",
        "box",
        "food box",
        "storage box",
        "coffee maker",
        "toaster",
        "kettle",
        "microwave",
        "potted plant",
        "vase",
    }
)

_STRONG_DESK_ANCHOR_CATS: frozenset[str] = frozenset(
    {
        "monitor",
        "computer monitor",
        "laptop",
        "keyboard",
        "printer",
        "desk lamp",
    }
)

_EXISTING_SUPPORT_HOST_CATS: frozenset[str] = frozenset(
    {
        "desk",
        "table",
        "dining table",
        "coffee table",
        "side table",
        "countertop",
        "cabinet",
        "shelf",
        "bookshelf",
        "dresser",
        "nightstand",
        "wardrobe",
        "tv stand",
        "console",
        "bed",
        "sofa",
        "washer",
        "washing machine",
        "dishwasher",
        "stove",
        "oven",
        "refrigerator",
    }
)


def _clamp_box_xy_to_interior_poly(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    interior_poly: Polygon | None,
    margin_m: float = 0.02,
) -> tuple[float, float, float, float]:
    if interior_poly is None or interior_poly.is_empty:
        return x0, x1, y0, y1
    px0, py0, px1, py1 = interior_poly.bounds
    nx0 = max(x0, px0 + margin_m)
    nx1 = min(x1, px1 - margin_m)
    ny0 = max(y0, py0 + margin_m)
    ny1 = min(y1, py1 - margin_m)
    if nx1 - nx0 < 0.20:
        nx0, nx1 = x0, x1
    if ny1 - ny0 < 0.20:
        ny0, ny1 = y0, y1
    return nx0, nx1, ny0, ny1


def _decompose_tabletop_grid_rects(
    comp_grid: np.ndarray,
    rx0: float,
    ry0: float,
    cell_m: float,
    z_floor: float,
    z_plane: float,
    *,
    max_rects: int = 5,
    min_fill: float = 0.80,
    min_cells: int = 20,
) -> list[tuple[float, float, float, float, float, float]]:
    """Decompose an arbitrary 2D tabletop occupancy grid (rect, L, T, or U island) into clean rectangles."""
    from scipy import ndimage as _ndi

    rem = comp_grid.astype(bool).copy()
    rects: list[tuple[float, float, float, float, float, float]] = []

    def _find_best_rect(mask: np.ndarray) -> tuple[int, int, int, int] | None:
        xs, ys = np.nonzero(mask)
        if len(xs) < min_cells:
            return None
        bx0, bx1 = int(xs.min()), int(xs.max())
        by0, by1 = int(ys.min()), int(ys.max())
        bb_area = (bx1 - bx0 + 1) * (by1 - by0 + 1)
        if float(len(xs)) / float(max(bb_area, 1)) >= 0.80:
            return (bx0, bx1, by0, by1)

        best_score = -1.0
        best_rect: tuple[int, int, int, int] | None = None
        min_side_c = max(4, int(round(0.40 / cell_m)))

        # Candidate bands along Y (scan contiguous X-runs) and along X (scan contiguous Y-runs)
        for transpose in (False, True):
            m = mask.T if transpose else mask
            h, w = m.shape
            px = np.zeros((h, w + 1), dtype=np.int32)
            px[:, 1:] = np.cumsum(m.astype(np.int32), axis=1)
            c_idx = np.nonzero(m.any(axis=0))[0]
            if len(c_idx) < min_side_c:
                continue
            step = 1 if len(c_idx) <= 28 else 2
            cands = list(c_idx[::step])
            if c_idx[-1] not in cands:
                cands.append(int(c_idx[-1]))
            for i0, c0 in enumerate(cands):
                for c1 in cands[i0:]:
                    cw = c1 - c0 + 1
                    if cw < min_side_c:
                        continue
                    row_sums = px[:, c1 + 1] - px[:, c0]
                    # Every row in the desk strip must be solidly occupied (>= 80% across width)
                    good_row = row_sums >= int(math.ceil(0.80 * cw))
                    r_start = -1
                    for r in range(h + 1):
                        if r < h and good_row[r]:
                            if r_start < 0:
                                r_start = r
                        elif r_start >= 0:
                            rh = r - r_start
                            if rh >= min_side_c:
                                filled = int(row_sums[r_start:r].sum())
                                area = rh * cw
                                fill = filled / float(area)
                                # Require BOTH high overall fill AND solid boundary/interior columns
                                # so T-shaped / L-shaped tabletops never inflate over empty floor!
                                if fill >= min_fill:
                                    col_sums = m[r_start:r, c0 : c1 + 1].sum(axis=0)
                                    col_fracs = col_sums / float(rh)
                                    edge_ok = (col_fracs[0] >= 0.65) and (col_fracs[-1] >= 0.65)
                                    if edge_ok and float(np.mean(col_fracs >= 0.75)) >= 0.92:
                                        score = float(filled) * (fill ** 2)
                                        if score > best_score:
                                            best_score = score
                                            if transpose:
                                                best_rect = (c0, c1, r_start, r - 1)
                                            else:
                                                best_rect = (r_start, r - 1, c0, c1)
                            r_start = -1
        if best_rect is None:
            return (bx0, bx1, by0, by1)
        return best_rect

    for _ in range(max_rects):
        if int(rem.sum()) < min_cells:
            break
        lbl, n_cc = _ndi.label(rem)
        if n_cc == 0:
            break
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        best_cc = int(np.argmax(sizes))
        if int(sizes[best_cc]) < min_cells:
            break
        cc_mask = lbl == best_cc
        rect = _find_best_rect(cc_mask)
        if rect is None:
            break
        ax0, ax1, ay0, ay1 = rect
        rects.append(
            (
                rx0 + ax0 * cell_m,
                rx0 + (ax1 + 1) * cell_m,
                ry0 + ay0 * cell_m,
                ry0 + (ay1 + 1) * cell_m,
                z_floor,
                z_plane,
            )
        )
        rem[ax0 : ax1 + 1, ay0 : ay1 + 1] = False

    return rects


def recover_missing_support_tables_3d(
    existing_objects: list[ObjectInstance],
    pts_m: np.ndarray,
    cols_u8: np.ndarray | None,
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    z_floor: float,
    theta: float,
    assets_dir: Path,
    *,
    spatiallm_bboxes: list[dict[str, Any]] | None = None,
) -> tuple[list[ObjectInstance], list[tuple[str, tuple[float, float, float, float, float, float], tuple[int, int, int, int]]]]:
    """Cross-frame 3D physics-driven support-table recovery for floating tabletop object clusters.

    Solves large/occluded tables that never fit completely inside a single camera frame:
      1. Finds verified tabletop objects (monitors, laptops, keyboards, books, etc.) floating at
         realistic table height (`z_floor + 0.38..1.05 m`) with no existing support surface beneath them.
      2. Groups floating objects by compatible tabletop elevation and extracts the actual horizontal
         supporting surface directly from the cross-frame fused 3D room point cloud `pts_m` (filtering
         out vertical walls via an above-surface air check).
      3. Optionally refines/corroborates boundaries with SpatialLM 3D table boxes (`spatiallm_obj.json`),
         decomposes L/T-shaped workstation islands cleanly into rectangular tables, and synthesizes
         grounded 4-legged architectural desk/table meshes with measured tabletop RGB color.
    """
    from scipy import ndimage as _ndi
    from shapely.geometry import Point as ShpPoint

    if len(pts_m) < 200 or not existing_objects:
        return [], []

    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute Manhattan AABBs of all existing objects and separate existing supports vs floating seekers
    obj_boxes_m: list[tuple[ObjectInstance, tuple[float, float, float, float, float, float], str]] = []
    support_boxes: list[tuple[float, float, float, float, float, float]] = []
    blocking_boxes: list[tuple[float, float, float, float, float, float]] = []
    seating_boxes: list[tuple[float, float, float, float, float, float]] = []

    for obj in existing_objects:
        cm = world_to_manhattan(obj.obb.corners(), theta)
        bx = (
            float(cm[:, 0].min()),
            float(cm[:, 0].max()),
            float(cm[:, 1].min()),
            float(cm[:, 1].max()),
            float(cm[:, 2].min()),
            float(cm[:, 2].max()),
        )
        cat_l = (obj.profile.category or "").strip().lower()
        obj_boxes_m.append((obj, bx, cat_l))
        is_support = (cat_l in _EXISTING_SUPPORT_HOST_CATS) or any(
            k in cat_l for k in ("desk", "table", "cabinet", "countertop", "shelf", "wardrobe", "dresser")
        )
        if is_support:
            support_boxes.append(bx)
            if bx[4] <= z_floor + 0.40:
                blocking_boxes.append(bx)
        elif cat_l in {"chair", "office chair", "stool", "bench"} or "chair" in cat_l:
            seating_boxes.append(bx)

    # Collect floating tabletop items without any existing surface directly beneath them
    floating: list[dict[str, Any]] = []
    for obj, bx, cat_l in obj_boxes_m:
        is_seeker = (cat_l in _TABLETOP_SUPPORT_SEEKER_CATS) or any(
            k in cat_l for k in ("monitor", "laptop", "keyboard", "book", "desk lamp", "table lamp", "printer")
        )
        if not is_seeker or (cat_l in _EXISTING_SUPPORT_HOST_CATS):
            continue
        x0, x1, y0, y1, z0, z1 = bx
        if not (z_floor + 0.38 <= z0 <= z_floor + 1.05):
            continue
        # Guard against wall-mounted flat TVs/speakers mounted high and flush against a wall
        dx_i, dy_i = x1 - x0, y1 - y0
        if cat_l in {"tv", "television", "speaker"} and min(dx_i, dy_i) <= 0.16 and z0 > z_floor + 0.88:
            near_wall = False
            for w in walls:
                w_is_h = abs(w.b_m[0] - w.a_m[0]) >= abs(w.b_m[1] - w.a_m[1])
                if w_is_h and abs(0.5 * (y0 + y1) - w.a_m[1]) <= 0.18:
                    near_wall = True
                    break
                if (not w_is_h) and abs(0.5 * (x0 + x1) - w.a_m[0]) <= 0.18:
                    near_wall = True
                    break
            if near_wall:
                continue

        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        supported = False
        for sx0, sx1, sy0, sy1, _sz0, sz1 in support_boxes:
            if (sx0 - 0.12 <= cx <= sx1 + 0.12) and (sy0 - 0.12 <= cy <= sy1 + 0.12):
                if (z0 - 0.18) <= sz1 <= (z0 + 0.14):
                    supported = True
                    break
        if not supported:
            floating.append(
                {
                    "obj": obj,
                    "iid": obj.instance_id,
                    "cat": cat_l,
                    "box": bx,
                    "cx": cx,
                    "cy": cy,
                    "z_bot": z0,
                    "is_strong_anchor": (cat_l in _STRONG_DESK_ANCHOR_CATS)
                    or any(k in cat_l for k in ("monitor", "laptop", "keyboard", "printer")),
                }
            )

    if not floating:
        return [], []

    # Parse optional SpatialLM 3D table/desk priors into Manhattan XY boxes
    sp_table_boxes: list[tuple[float, float, float, float, float, float]] = []
    for sb in spatiallm_bboxes or []:
        cname = str(sb.get("class_name") or "").strip().lower()
        if not any(k in cname for k in ("desk", "table")):
            continue
        pos = sb.get("position")
        sc = sb.get("scale")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 3 and isinstance(sc, (list, tuple)) and len(sc) == 3):
            continue
        ang = float(sb.get("angle_z", 0.0))
        sx, sy, sz = [max(0.10, float(v)) for v in sc]
        corners_local = np.array(
            [[ix * 0.5 * sx, iy * 0.5 * sy, iz * 0.5 * sz] for ix in (-1, 1) for iy in (-1, 1) for iz in (-1, 1)],
            dtype=np.float64,
        )
        c_a, s_a = math.cos(ang), math.sin(ang)
        R_sb = np.array([[c_a, -s_a, 0.0], [s_a, c_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        corners_w = corners_local @ R_sb.T + np.asarray(pos, dtype=np.float64)[None, :]
        cm_sb = world_to_manhattan(corners_w, theta)
        sbx = (
            float(cm_sb[:, 0].min()),
            float(cm_sb[:, 0].max()),
            float(cm_sb[:, 1].min()),
            float(cm_sb[:, 1].max()),
            float(cm_sb[:, 2].min()),
            float(cm_sb[:, 2].max()),
        )
        if max(sbx[1] - sbx[0], sbx[3] - sbx[2]) >= 0.45 and (z_floor + 0.35 <= sbx[5] <= z_floor + 1.15):
            sp_table_boxes.append(sbx)

    # 2. Cluster floating items into compatible height + XY proximity groups
    n_fl = len(floating)
    visited = [False] * n_fl
    groups: list[list[dict[str, Any]]] = []
    for i in range(n_fl):
        if visited[i]:
            continue
        q = [i]
        visited[i] = True
        grp = []
        while q:
            u = q.pop()
            grp.append(floating[u])
            bu = floating[u]["box"]
            for v in range(n_fl):
                if visited[v]:
                    continue
                bv = floating[v]["box"]
                if abs(floating[u]["z_bot"] - floating[v]["z_bot"]) > 0.14:
                    continue
                gap_x = max(0.0, bu[0] - bv[1], bv[0] - bu[1])
                gap_y = max(0.0, bu[2] - bv[3], bv[2] - bu[3])
                if math.hypot(gap_x, gap_y) <= 1.15:
                    visited[v] = True
                    q.append(v)
        groups.append(grp)

    recovered: list[ObjectInstance] = []
    meta_boxes: list[tuple[str, tuple[float, float, float, float, float, float], tuple[int, int, int, int]]] = []
    desk_counter = 0

    for grp in groups:
        has_strong = any(it["is_strong_anchor"] for it in grp)
        if len(grp) < 2 and not has_strong:
            continue

        z_med = float(np.median([it["z_bot"] for it in grp]))
        gx0 = min(it["box"][0] for it in grp)
        gx1 = max(it["box"][1] for it in grp)
        gy0 = min(it["box"][2] for it in grp)
        gy1 = max(it["box"][3] for it in grp)

        # Refine exact tabletop plane height z_plane from the fused 3D room cloud below the floating objects
        band_m = (
            (pts_m[:, 0] >= gx0 - 0.55)
            & (pts_m[:, 0] <= gx1 + 0.55)
            & (pts_m[:, 1] >= gy0 - 0.55)
            & (pts_m[:, 1] <= gy1 + 0.55)
            & (pts_m[:, 2] >= max(z_floor + 0.35, z_med - 0.14))
            & (pts_m[:, 2] <= min(z_floor + 1.05, z_med + 0.06))
        )
        band_pts = pts_m[band_m]
        if len(band_pts) < 120:
            continue
        z_lo_b, z_hi_b = float(band_pts[:, 2].min()), float(band_pts[:, 2].max())
        n_zbins = max(8, int(round((z_hi_b - z_lo_b) / 0.015)))
        zh, ze = np.histogram(band_pts[:, 2], bins=n_zbins, range=(z_lo_b, z_hi_b))
        z_peak_i = int(np.argmax(zh))
        z_plane = float(0.5 * (ze[z_peak_i] + ze[z_peak_i + 1]))
        z_plane = float(np.clip(z_plane, z_floor + 0.40, z_floor + 1.00))

        # Build fine 2D Manhattan grid over the local ROI around the floating group
        cell_m = 0.08
        rx0, rx1 = gx0 - 1.40, gx1 + 1.40
        ry0, ry1 = gy0 - 1.40, gy1 + 1.40
        if not interior_poly.is_empty:
            px0, py0, px1, py1 = interior_poly.bounds
            rx0, rx1 = max(rx0, px0 - 0.10), min(rx1, px1 + 0.10)
            ry0, ry1 = max(ry0, py0 - 0.10), min(ry1, py1 + 0.10)
        if rx1 - rx0 < 0.30 or ry1 - ry0 < 0.30:
            continue

        nx = max(4, int(math.ceil((rx1 - rx0) / cell_m)))
        ny = max(4, int(math.ceil((ry1 - ry0) / cell_m)))
        roi_xy = (
            (pts_m[:, 0] >= rx0)
            & (pts_m[:, 0] < rx0 + nx * cell_m)
            & (pts_m[:, 1] >= ry0)
            & (pts_m[:, 1] < ry0 + ny * cell_m)
        )
        slab_idx = np.nonzero(roi_xy & (np.abs(pts_m[:, 2] - z_plane) <= 0.045))[0]
        if len(slab_idx) < 120:
            continue
        above_idx = np.nonzero(roi_xy & (pts_m[:, 2] >= z_plane + 0.12) & (pts_m[:, 2] <= z_plane + 0.70))[0]

        slab_pts = pts_m[slab_idx]
        ix_s = np.clip(((slab_pts[:, 0] - rx0) / cell_m).astype(int), 0, nx - 1)
        iy_s = np.clip(((slab_pts[:, 1] - ry0) / cell_m).astype(int), 0, ny - 1)
        cnt_slab = np.zeros((nx, ny), dtype=np.int32)
        np.add.at(cnt_slab, (ix_s, iy_s), 1)

        cnt_above = np.zeros((nx, ny), dtype=np.int32)
        if len(above_idx) > 0:
            ab_pts = pts_m[above_idx]
            ix_a = np.clip(((ab_pts[:, 0] - rx0) / cell_m).astype(int), 0, nx - 1)
            iy_a = np.clip(((ab_pts[:, 1] - ry0) / cell_m).astype(int), 0, ny - 1)
            np.add.at(cnt_above, (ix_a, iy_a), 1)

        # Mark cells directly under floating tabletop items so monitor bases/laptops aren't treated as walls
        seed_mask = np.zeros((nx, ny), dtype=bool)
        for it in grp:
            bx = it["box"]
            sx0_i = max(0, int(math.floor((bx[0] - rx0) / cell_m)))
            sx1_i = min(nx - 1, int(math.floor((bx[1] - rx0) / cell_m)))
            sy0_i = max(0, int(math.floor((bx[2] - ry0) / cell_m)))
            sy1_i = min(ny - 1, int(math.floor((bx[3] - ry0) / cell_m)))
            seed_mask[sx0_i : sx1_i + 1, sy0_i : sy1_i + 1] = True

        # Tabletop cells: horizontal surface points with open air above (excludes vertical walls & tall cabinets)
        occ = (cnt_slab >= 2) & ((cnt_above <= np.maximum(6, (2.2 * cnt_slab).astype(np.int32))) | seed_mask)

        # Exclude cells already occupied by existing desks/tables/cabinets (inset slightly to keep clean separation)
        for bbx in blocking_boxes:
            if bbx[5] < z_plane - 0.15:
                continue
            bx0_i = max(0, int(math.ceil((bbx[0] + 0.04 - rx0) / cell_m)))
            bx1_i = min(nx, int(math.floor((bbx[1] - 0.04 - rx0) / cell_m)))
            by0_i = max(0, int(math.ceil((bbx[2] + 0.04 - ry0) / cell_m)))
            by1_i = min(ny, int(math.floor((bbx[3] - 0.04 - ry0) / cell_m)))
            if bx1_i > bx0_i and by1_i > by0_i:
                occ[bx0_i:bx1_i, by0_i:by1_i] = False

        # Exclude chair backrest cells at tabletop height (unless directly under a floating tabletop seed)
        for sbx in seating_boxes:
            if sbx[5] < z_plane - 0.12:
                continue
            bx0_i = max(0, int(math.ceil((sbx[0] + 0.04 - rx0) / cell_m)))
            bx1_i = min(nx, int(math.floor((sbx[1] - 0.04 - rx0) / cell_m)))
            by0_i = max(0, int(math.ceil((sbx[2] + 0.04 - ry0) / cell_m)))
            by1_i = min(ny, int(math.floor((sbx[3] - 0.04 - ry0) / cell_m)))
            if bx1_i > bx0_i and by1_i > by0_i:
                occ[bx0_i:bx1_i, by0_i:by1_i] &= seed_mask[bx0_i:bx1_i, by0_i:by1_i]

        # Exclude cells outside the room interior polygon
        if not interior_poly.is_empty:
            poly_buf = interior_poly.buffer(0.02)
            ox_idx, oy_idx = np.nonzero(occ)
            for xi, yi in zip(ox_idx.tolist(), oy_idx.tolist()):
                if not poly_buf.contains(ShpPoint(rx0 + (xi + 0.5) * cell_m, ry0 + (yi + 0.5) * cell_m)):
                    occ[xi, yi] = False

        # Bridge monitor/book shadows directly beneath floating seeds when adjacent to real tabletop cells
        near_occ = _ndi.binary_dilation(occ, structure=np.ones((3, 3), dtype=bool))
        occ |= seed_mask & near_occ
        occ = _ndi.binary_closing(occ, structure=np.ones((3, 3), dtype=bool))
        occ = _ndi.binary_fill_holes(occ)

        lbl, n_cc = _ndi.label(occ)
        if n_cc == 0:
            continue
        touched_ccs = {int(c) for c in lbl[seed_mask] if c > 0}
        if not touched_ccs:
            # Check 1-cell dilated neighborhood of seeds
            seed_dil = _ndi.binary_dilation(seed_mask, structure=np.ones((3, 3), dtype=bool))
            touched_ccs = {int(c) for c in lbl[seed_dil] if c > 0}
        if not touched_ccs:
            continue

        comp_grid = np.isin(lbl, list(touched_ccs))
        in_comp = comp_grid[ix_s, iy_s]
        comp_pts = slab_pts[in_comp]
        if len(comp_pts) < 120:
            continue
        comp_cols = cols_u8[slab_idx[in_comp]] if (cols_u8 is not None and len(cols_u8) == len(pts_m)) else None

        # Check horizontal rectangularity: decompose L/T-shaped workstation islands into clean rectangular desks
        cxs, cys = np.nonzero(comp_grid)
        bb_cells = max(1, (int(cxs.max()) - int(cxs.min()) + 1) * (int(cys.max()) - int(cys.min()) + 1))
        fill_2d = float(comp_grid.sum()) / float(bb_cells)
        raw_dx = float((int(cxs.max()) - int(cxs.min()) + 1) * cell_m)
        raw_dy = float((int(cys.max()) - int(cys.min()) + 1) * cell_m)

        if fill_2d < 0.84 and max(raw_dx, raw_dy) >= 1.05:
            cand_boxes_raw = _decompose_tabletop_grid_rects(
                comp_grid, rx0, ry0, cell_m, z_floor, z_plane, max_rects=5, min_fill=0.82, min_cells=20
            )
        else:
            lo_c = np.percentile(comp_pts, 2.0, axis=0)
            hi_c = np.percentile(comp_pts, 98.0, axis=0)
            cand_boxes_raw = [(float(lo_c[0]), float(hi_c[0]), float(lo_c[1]), float(hi_c[1]), z_floor, z_plane)]

        # Optional SpatialLM 3D table prior: if a SpatialLM table box overlaps this floating group AND
        # has strong horizontal point-cloud corroboration, lightly snap clipped margins toward it.
        matching_sp = None
        best_sp_hits = 0
        for sbx in sp_table_boxes:
            if abs(sbx[5] - z_plane) > 0.28:
                continue
            hits_g = sum(1 for it in grp if sbx[0] - 0.12 <= it["cx"] <= sbx[1] + 0.12 and sbx[2] - 0.12 <= it["cy"] <= sbx[3] + 0.12)
            if hits_g > best_sp_hits:
                best_sp_hits = hits_g
                matching_sp = sbx

        for raw_bx in cand_boxes_raw:
            tx0, tx1, ty0, ty1, _, _ = raw_bx
            # Ensure the desk covers the floating items that lie on/near this wing
            wing_items = [
                it
                for it in grp
                if (tx0 - 0.16 <= it["cx"] <= tx1 + 0.16) and (ty0 - 0.16 <= it["cy"] <= ty1 + 0.16)
            ]
            if not wing_items:
                continue
            if len(wing_items) == 1 and not wing_items[0]["is_strong_anchor"] and matching_sp is None:
                continue

            # If SpatialLM also detected this table and agrees on footprint, modestly include corroborated margin
            if matching_sp is not None and best_sp_hits >= len(wing_items):
                sp_ov_x = min(tx1, matching_sp[1]) - max(tx0, matching_sp[0])
                sp_ov_y = min(ty1, matching_sp[3]) - max(ty0, matching_sp[2])
                if sp_ov_x > 0.35 and sp_ov_y > 0.35:
                    # Check that SpatialLM box has real tabletop points (not hallucinating into empty space)
                    sp_pts_m = (
                        (slab_pts[:, 0] >= matching_sp[0])
                        & (slab_pts[:, 0] <= matching_sp[1])
                        & (slab_pts[:, 1] >= matching_sp[2])
                        & (slab_pts[:, 1] <= matching_sp[3])
                    )
                    if int(sp_pts_m.sum()) >= 200:
                        tx0 = min(tx0, max(matching_sp[0], tx0 - 0.18))
                        tx1 = max(tx1, min(matching_sp[1], tx1 + 0.18))
                        ty0 = min(ty0, max(matching_sp[2], ty0 - 0.18))
                        ty1 = max(ty1, min(matching_sp[3], ty1 + 0.18))

            tx0, tx1, ty0, ty1 = _clamp_box_xy_to_interior_poly(tx0, tx1, ty0, ty1, interior_poly, margin_m=0.02)
            dx_t, dy_t = tx1 - tx0, ty1 - ty0
            if max(dx_t, dy_t) < 0.50 or min(dx_t, dy_t) < 0.38:
                continue
            if min(dx_t, dy_t) < 0.52:
                # Expand narrow front-only edge strip slightly to plausible minimum desk depth
                if dx_t >= dy_t:
                    cy_t = 0.5 * (ty0 + ty1)
                    ty0, ty1 = _clamp_box_xy_to_interior_poly(tx0, tx1, cy_t - 0.28, cy_t + 0.28, interior_poly, 0.02)[2:]
                else:
                    cx_t = 0.5 * (tx0 + tx1)
                    tx0, tx1 = _clamp_box_xy_to_interior_poly(cx_t - 0.28, cx_t + 0.28, ty0, ty1, interior_poly, 0.02)[:2]

            # Count corroborating horizontal tabletop points inside this final box
            in_bx = (
                (slab_pts[:, 0] >= tx0 - 0.02)
                & (slab_pts[:, 0] <= tx1 + 0.02)
                & (slab_pts[:, 1] >= ty0 - 0.02)
                & (slab_pts[:, 1] <= ty1 + 0.02)
            )
            n_sup_pts = int(in_bx.sum())
            if n_sup_pts < 120:
                continue

            z_top = float(np.clip(z_plane, z_floor + 0.44, z_floor + 0.92))
            obb = manhattan_box_to_obb(tx0, tx1, ty0, ty1, z_floor, z_top, theta)

            # Avoid duplicating an existing or already-recovered table/desk/cabinet
            # (check fraction of the NEW candidate covered by an existing host, not vice-versa,
            # so a tiny corner stub never blocks a full 1.6m desk around it!)
            cand_c = obb.corners()
            ca0, ca1 = cand_c.min(0), cand_c.max(0)
            v_cand = float(np.prod(np.maximum(1e-4, ca1 - ca0)))
            dup_host = False
            for ex in list(existing_objects) + recovered:
                ex_cat = (ex.profile.category or "").strip().lower()
                if not (
                    ex_cat in {"desk", "table", "dining table", "coffee table", "side table", "cabinet", "countertop"}
                    or any(k in ex_cat for k in ("desk", "table", "cabinet", "countertop"))
                ):
                    continue
                ec = ex.obb.corners()
                ea0, ea1 = ec.min(0), ec.max(0)
                inter = np.maximum(0.0, np.minimum(ca1, ea1) - np.maximum(ca0, ea0))
                v_int = float(inter[0] * inter[1] * inter[2])
                if v_int / max(v_cand, 1e-6) > 0.45:
                    dup_host = True
                    break
            if dup_host:
                continue

            if cols_u8 is not None and len(cols_u8) == len(pts_m):
                # Prefer exposed tabletop pixels (outside dark monitor/laptop footprints) for accurate surface color
                exposed_mask = in_bx & (~seed_mask[ix_s, iy_s])
                col_sel = exposed_mask if int(exposed_mask.sum()) >= 30 else in_bx
                bx_cols = cols_u8[slab_idx[col_sel]]
                med_rgb = np.median(bx_cols[:, :3], axis=0).astype(int)
                rgba_top = (
                    int(np.clip(med_rgb[0] + 18, 85, 246)),
                    int(np.clip(med_rgb[1] + 18, 85, 246)),
                    int(np.clip(med_rgb[2] + 18, 85, 246)),
                    255,
                )
            else:
                rgba_top = (232, 230, 226, 255)

            desk_counter += 1
            iid = f"support_desk_{desk_counter:02d}"
            mesh_desk = _create_desk_mesh_world(tx0, tx1, ty0, ty1, z_floor, z_top, theta, rgba_top)
            glb_rel = f"assets/structures/{iid}_stage5.glb"
            mesh_desk.export(str(assets_dir / f"{iid}_stage5.glb"))

            w_cm = max(tx1 - tx0, ty1 - ty0) * 100.0
            d_cm = min(tx1 - tx0, ty1 - ty0) * 100.0
            h_cm = (z_top - z_floor) * 100.0
            is_desk = (z_top - z_floor >= 0.64) or any(it["is_strong_anchor"] for it in wing_items)
            is_white = min(rgba_top[:3]) >= 185 and (max(rgba_top[:3]) - min(rgba_top[:3])) <= 30
            fg_en = ("White Office Workstation Desk" if is_white else "Office Workstation Desk") if is_desk else "Rectangular Table"
            fg_zh = ("白色办公工位桌" if is_white else "办公工位桌") if is_desk else "长方形桌子"
            sup_ids = [it["iid"] for it in wing_items]

            recovered.append(
                ObjectInstance(
                    instance_id=iid,
                    obb=obb,
                    profile=ObjectProfile(
                        category="desk" if is_desk else "table",
                        fine_grained_name=fg_en,
                        volume_estimate=f"desk/table ({w_cm:.0f}×{d_cm:.0f}×{h_cm:.0f} cm)",
                        color=[f"rgb({rgba_top[0]},{rgba_top[1]},{rgba_top[2]})"],
                        material="laminated desktop & metal/wood legs",
                        state="floor-standing workstation desk (recovered from cross-frame 3D support surface)",
                        spatial_relation=f"standing on room floor supporting {len(sup_ids)} tabletop item(s)",
                        description=(
                            f"Stage 5 cross-frame 3D support-surface recovery ({fg_en}, "
                            f"{w_cm:.0f}×{d_cm:.0f}×{h_cm:.0f} cm, {n_sup_pts} tabletop pts, supporting {', '.join(sup_ids[:6])})."
                        ),
                        confidence=0.90,
                        source="stage5_3d_support_surface_recovery",
                    ),
                    mobility="semi_static",
                    mesh_path=glb_rel,
                    extra={
                        "name_zh": fg_zh,
                        "description_zh": (
                            f"Stage 5 跨帧 3D 支撑面反推恢复的{fg_zh}"
                            f"（实测尺寸 {w_cm:.0f}×{d_cm:.0f}×{h_cm:.0f} cm，支撑 {len(sup_ids)} 件桌面物体，落地贴合地面）。"
                        ),
                        "stage5_fixture": True,
                        "stage5_role": "workstation_desk",
                        "stage3_profiled": True,
                        "is_complete_mesh": True,
                        "supported_object_ids": sup_ids,
                        "spatiallm_corroborated": matching_sp is not None,
                        "manhattan_box": [tx0, tx1, ty0, ty1, z_floor, z_top],
                    },
                )
            )
            meta_boxes.append((iid, (tx0, tx1, ty0, ty1, z_floor, z_top), rgba_top))
            blocking_boxes.append((tx0, tx1, ty0, ty1, z_floor, z_top))
            print(
                f"[stage5_support_3d] Recovered {iid} ({fg_zh}): {w_cm:.0f}x{d_cm:.0f}x{h_cm:.0f}cm, "
                f"slab_pts={n_sup_pts}, supports={sup_ids}, spatiallm={matching_sp is not None}",
                flush=True,
            )

    return recovered, meta_boxes


def extract_builtin_elevations_and_fixtures(
    stage2_map_path: Path,
    stage4_map: SceneMap,
    pts_m: np.ndarray,
    cols_u8: np.ndarray,
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    z_floor: float,
    theta: float,
    assets_dir: Path,
    *,
    min_views: int = 8,
    min_pts: int = 3000,
    stage4_qa_report: Path | None = None,
    spatiallm_bboxes: list[dict[str, Any]] | None = None,
) -> tuple[list[ObjectInstance], list[tuple[str, tuple[float, float, float, float, float, float], tuple[int, int, int, int]]]]:
    """Recover built-in cabinetry, shelving, countertops, and heavily-occluded desks/tables."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    stage2_dir = stage2_map_path.parent
    sg2 = SceneMap.load(stage2_map_path)
    existing_ids = {o.instance_id for o in stage4_map.objects}

    qa_by_id: dict[str, dict[str, Any]] = {}
    if stage4_qa_report is not None and stage4_qa_report.is_file():
        try:
            qdata = json.loads(stage4_qa_report.read_text(encoding="utf-8"))
            for r in (qdata.get("accepted") or []) + (qdata.get("rejected") or []):
                qa_by_id[str(r.get("instance_id", ""))] = r
        except Exception:
            pass

    kitchen_anchors_m = []
    for o in stage4_map.objects:
        if o.profile.category in {"microwave", "toaster", "stove", "sink", "oven", "range hood"}:
            kitchen_anchors_m.append(world_to_manhattan(o.obb.center_array()[None, :], theta)[0])
    is_kitchen_scene = len(kitchen_anchors_m) >= 2

    # Architectural fixture candidates deferred from Stage 4 (multi-view verified built-ins)
    recovered: list[ObjectInstance] = []
    manhattan_boxes_meta: list[tuple[str, tuple[float, float, float, float, float, float], tuple[int, int, int, int]]] = []

    # 1. Recover deferred Stage 2 architectural cabinet/storage clusters
    for obj2 in sg2.objects:
        iid = obj2.instance_id
        cat = obj2.profile.category
        if iid in existing_ids:
            continue
        cat_l = (cat or "").strip().lower()
        is_builtin_storage = (
            cat_l in {"cabinet", "shelf", "wardrobe", "counter", "tv_cabinet", "sideboard", "tv stand", "console", "vanity"}
            or any(k in cat_l for k in ("cabinet", "shelf", "wardrobe", "sideboard", "tv stand", "console"))
        )
        if not is_builtin_storage:
            continue
        mv = int((obj2.extra or {}).get("merged_views", 0))
        npts = int((obj2.extra or {}).get("num_points_3d", 0))
        if mv < min_views or npts < min_pts or not obj2.pointcloud_path:
            continue
        ply_p = stage2_dir / obj2.pointcloud_path
        if not ply_p.is_file():
            continue

        pc_obj = trimesh.load(str(ply_p), process=False)
        p_w = np.asarray(pc_obj.vertices, dtype=np.float64)
        if p_w.shape[0] < 500:
            continue
        pm = world_to_manhattan(p_w, theta)
        if hasattr(pc_obj, "colors") and pc_obj.colors is not None and len(pc_obj.colors) == len(p_w):
            med_rgb = np.median(np.asarray(pc_obj.colors)[:, :3], axis=0).astype(int)
            rgba = (int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]), 255)
        else:
            rgba = (225, 222, 215, 255)

        wings = _decompose_l_shape_manhattan(pm)
        for w_idx, raw_box in enumerate(wings):
            x0, x1, y0, y1, z0, z1 = raw_box
            is_upper = z0 > z_floor + 0.95
            is_tall = (z1 - z0) > 1.40

            # Ground floor-standing fixtures cleanly to z_floor
            if not is_upper and z0 < z_floor + 0.35:
                z0 = z_floor
            if is_kitchen_scene and not is_upper and not is_tall and z1 > z_floor + 0.72 and z1 < z_floor + 0.95:
                z1 = z_floor + 0.85  # crisp standard kitchen base cabinet height below worktop

            min_depth = 0.34 if is_upper else (0.42 if is_tall else 0.54)
            max_depth = 0.38 if is_upper else (0.50 if is_tall else 0.62)
            snapped = _snap_box_depth_to_nearest_wall(
                (x0, x1, y0, y1, z0, z1),
                walls,
                interior_poly,
                min_depth_m=min_depth,
                max_depth_m=max_depth,
            )
            sx0, sx1, sy0, sy1, sz0, sz1 = snapped
            obb = manhattan_box_to_obb(sx0, sx1, sy0, sy1, sz0, sz1, theta)

            # Skip if heavily duplicated with an existing Stage 4 cabinet/shelf
            if any(
                _boxes_overlap_3d(obb, ex.obb) > 0.55
                and any(k in ex.profile.category.lower() for k in ("cabinet", "shelf", "wardrobe", "tv stand", "sideboard"))
                for ex in stage4_map.objects
            ):
                continue

            sub_id = f"{iid}_wing{w_idx + 1}" if len(wings) > 1 else iid
            # Classify clean architectural role from elevation, scene context & measured RGB color
            width_cm = max(sx1 - sx0, sy1 - sy0) * 100.0
            depth_cm = min(sx1 - sx0, sy1 - sy0) * 100.0
            height_cm = (sz1 - sz0) * 100.0
            is_warm_wood = rgba[0] > 125 and (rgba[0] - rgba[2]) > 22

            if is_upper:
                if is_kitchen_scene:
                    fg_en = "Built-In Upper Kitchen Wall Cabinet" + (f" (Wing {w_idx + 1})" if len(wings) > 1 else "")
                    fg_zh = "嵌入式厨房上吊柜" + (f"（L型翼{w_idx + 1}）" if len(wings) > 1 else "")
                    rgba_use = (236, 238, 240, 255)
                else:
                    fg_en = "Wall-Mounted Storage Shelf / Upper Cabinet"
                    fg_zh = "壁挂置物架/吊柜"
                    rgba_use = rgba
                role = "upper_wall_cabinet"
            elif is_tall:
                if is_warm_wood:
                    fg_en = "Tall Wood Glass-Front Display Cabinet"
                    fg_zh = "高型木质玻璃展示柜"
                    rgba_use = (165, 112, 68, 255)
                else:
                    fg_en = "Tall Freestanding Storage Rack / Shelf"
                    fg_zh = "高型落地置物架/货架"
                    rgba_use = rgba
                role = "tall_display_cabinet"
            elif (sx1 - sx0) > 1.2 and sz1 < z_floor + 0.75:
                fg_en = "Long Light-Wood TV Console Sideboard" if is_warm_wood else "Long Low Storage Credenza"
                fg_zh = "长款浅木色电视柜/边柜" if is_warm_wood else "长款低矮储物边柜"
                role = "tv_console"
                rgba_use = (196, 148, 96, 255) if is_warm_wood else rgba
            elif width_cm < 90 and sz1 < z_floor + 0.90 and is_warm_wood:
                fg_en = "Light-Wood Hallway Side Cabinet"
                fg_zh = "浅木色玄关边柜"
                role = "hallway_cabinet"
                rgba_use = (188, 138, 86, 255)
            else:
                fg_en = "Built-In Lower Kitchen Base Cabinet" if is_kitchen_scene else "Floor-Standing Storage Cabinet"
                fg_zh = "嵌入式厨房落地地柜" if is_kitchen_scene else "落地储物柜"
                role = "lower_base_cabinet"
                rgba_use = (232, 232, 228, 255) if is_kitchen_scene else rgba

            mesh = _create_colored_box_mesh_world(sx0, sx1, sy0, sy1, sz0, sz1, theta, rgba_use)
            glb_rel = f"assets/structures/{sub_id}_stage5.glb"
            mesh.export(str(assets_dir / f"{sub_id}_stage5.glb"))

            inst = ObjectInstance(
                instance_id=sub_id,
                obb=obb,
                profile=ObjectProfile(
                    category="shelf" if (cat == "shelf" and not is_kitchen_scene) else "cabinet",
                    fine_grained_name=fg_en,
                    volume_estimate=f"built-in architectural unit ({width_cm:.0f}×{depth_cm:.0f}×{height_cm:.0f} cm)",
                    color=[f"rgb({rgba_use[0]},{rgba_use[1]},{rgba_use[2]})"],
                    material="laminated wood / painted metal & board",
                    state="installed against wall or standing on floor",
                    spatial_relation="built-in architectural elevation fixture",
                    description=f"Stage 5 recovered architectural fixture ({fg_en}, {width_cm:.0f}×{depth_cm:.0f}×{height_cm:.0f} cm).",
                    confidence=0.90,
                    source="stage5_architectural_fixture",
                ),
                mobility="static",
                mesh_path=glb_rel,
                extra={
                    "name_zh": fg_zh,
                    "description_zh": f"Stage 5 恢复的建筑级立面柜体/货架（{fg_zh}，尺寸 {width_cm:.0f}×{depth_cm:.0f}×{height_cm:.0f} cm）。",
                    "stage5_fixture": True,
                    "stage5_role": role,
                    "source_stage2_id": iid,
                    "stage3_profiled": True,
                    "is_complete_mesh": True,
                    "manhattan_box": [sx0, sx1, sy0, sy1, sz0, sz1],
                },
            )
            recovered.append(inst)
            manhattan_boxes_meta.append((sub_id, snapped, rgba_use))

    # 2. Extract Kitchen L-Shaped Countertop Elevation directly from horizontal LiDAR worktop points
    if len(kitchen_anchors_m) >= 3:
        ka = np.asarray(kitchen_anchors_m)
        kx0, ky0 = ka[:, 0].min() - 1.1, ka[:, 1].min() - 1.0
        kx1, ky1 = ka[:, 0].max() + 1.1, ka[:, 1].max() + 1.4
        z_ct_lo, z_ct_hi = z_floor + 0.80, z_floor + 0.94
        ct_mask = (
            (pts_m[:, 0] >= kx0) & (pts_m[:, 0] <= kx1)
            & (pts_m[:, 1] >= ky0) & (pts_m[:, 1] <= ky1)
            & (pts_m[:, 2] >= z_ct_lo) & (pts_m[:, 2] <= z_ct_hi)
        )
        ct_pts = pts_m[ct_mask]
        if ct_pts.shape[0] >= 1200:
            z_ct = float(np.median(ct_pts[:, 2]))
            ct_wings = _decompose_l_shape_manhattan(ct_pts, cell_m=0.08, min_wing_points=400)
            for c_idx, raw_ct in enumerate(ct_wings):
                cx0, cx1, cy0, cy1, _, _ = raw_ct
                snapped_ct = _snap_box_depth_to_nearest_wall(
                    (cx0, cx1, cy0, cy1, z_ct - 0.025, z_ct + 0.020),
                    walls,
                    interior_poly,
                    min_depth_m=0.60,
                    max_depth_m=0.65,
                )
                sx0, sx1, sy0, sy1, sz0, sz1 = snapped_ct
                if max(sx1 - sx0, sy1 - sy0) < 0.70:
                    continue
                ct_id = f"arch_countertop_{c_idx + 1:02d}"
                rgba_ct = (140, 144, 148, 255)
                mesh_ct = _create_colored_box_mesh_world(sx0, sx1, sy0, sy1, sz0, sz1, theta, rgba_ct)
                glb_rel = f"assets/structures/{ct_id}_stage5.glb"
                mesh_ct.export(str(assets_dir / f"{ct_id}_stage5.glb"))
                w_cm = max(sx1 - sx0, sy1 - sy0) * 100.0
                d_cm = min(sx1 - sx0, sy1 - sy0) * 100.0
                recovered.append(
                    ObjectInstance(
                        instance_id=ct_id,
                        obb=manhattan_box_to_obb(sx0, sx1, sy0, sy1, sz0, sz1, theta),
                        profile=ObjectProfile(
                            category="countertop",
                            fine_grained_name=f"Kitchen Laminate Worktop Slab {c_idx + 1}",
                            volume_estimate=f"kitchen worktop surface ({w_cm:.0f}×{d_cm:.0f}×4.5 cm, height {(z_ct - z_floor)*100:.0f} cm)",
                            color=["medium grey"],
                            material="matte grey laminate countertop",
                            state="horizontal kitchen worktop supporting appliances",
                            spatial_relation="mounted atop kitchen base cabinets along kitchen wall",
                            description=f"Stage 5 geometric kitchen worktop elevation ({w_cm:.0f}×{d_cm:.0f} cm at {(z_ct - z_floor)*100:.0f} cm height).",
                            confidence=0.92,
                            source="stage5_architectural_fixture",
                        ),
                        mobility="static",
                        mesh_path=glb_rel,
                        extra={
                            "name_zh": f"厨房灰色操作台面（翼{c_idx + 1}）",
                            "description_zh": f"Stage 5 从 LiDAR 点云提取的厨房操作台面立面（{w_cm:.0f}×{d_cm:.0f} cm，离地高 {(z_ct - z_floor)*100:.0f} cm）。",
                            "stage5_fixture": True,
                            "stage5_role": "countertop",
                            "stage3_profiled": True,
                            "is_complete_mesh": True,
                            "manhattan_box": [sx0, sx1, sy0, sy1, sz0, sz1],
                        },
                    )
                )
                manhattan_boxes_meta.append((ct_id, snapped_ct, rgba_ct))

    # 3. Recover heavily-occluded desks/tables confidently detected in Stage 2 (+ SigLIP / 3D support confirmed)
    #    whose legs/underside were blocked by chairs/monitors/people during single-view Stage 4 gen.
    stage4_tabletop_boxes_m: list[tuple[float, float, float, float, float, float]] = []
    for ex_o in stage4_map.objects:
        ex_cat = (ex_o.profile.category or "").strip().lower()
        if ex_cat in _TABLETOP_SUPPORT_SEEKER_CATS or any(
            k in ex_cat for k in ("monitor", "laptop", "keyboard", "book", "printer")
        ):
            cm_ex = world_to_manhattan(ex_o.obb.corners(), theta)
            stage4_tabletop_boxes_m.append(
                (
                    float(cm_ex[:, 0].min()),
                    float(cm_ex[:, 0].max()),
                    float(cm_ex[:, 1].min()),
                    float(cm_ex[:, 1].max()),
                    float(cm_ex[:, 2].min()),
                    float(cm_ex[:, 2].max()),
                )
            )

    for obj2 in sg2.objects:
        iid = obj2.instance_id
        cat = obj2.profile.category
        if iid in existing_ids or cat not in {"desk", "table", "dining table", "coffee table"}:
            continue
        mv = int((obj2.extra or {}).get("merged_views", 0))
        npts = int((obj2.extra or {}).get("num_points_3d", 0))
        if mv < 2 or npts < 180 or not obj2.pointcloud_path:
            continue
        ply_p = stage2_dir / obj2.pointcloud_path
        if not ply_p.is_file():
            continue

        pc_obj = trimesh.load(str(ply_p), process=False)
        p_w = np.asarray(pc_obj.vertices, dtype=np.float64)
        if p_w.shape[0] < 120:
            continue
        pm = world_to_manhattan(p_w, theta)
        lo = np.percentile(pm, 3, axis=0)
        hi = np.percentile(pm, 97, axis=0)
        dx, dy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        dz_obs = float(hi[2] - lo[2])
        z_top_raw = float(hi[2])
        # Must sit at realistic table/desk height (0.42m .. 1.05m above floor) and reasonable horizontal span
        if max(dx, dy) < 0.42 or not (z_floor + 0.42 <= z_top_raw <= z_floor + 1.15):
            continue

        # Count verified Stage 4 tabletop items physically resting on this Stage 2 desk surface
        n_supported_s4 = sum(
            1
            for sx0, sx1, sy0, sy1, sz0, _sz1 in stage4_tabletop_boxes_m
            if (lo[0] - 0.12 <= 0.5 * (sx0 + sx1) <= hi[0] + 0.12)
            and (lo[1] - 0.12 <= 0.5 * (sy0 + sy1) <= hi[1] + 0.12)
            and (z_top_raw - 0.16 <= sz0 <= z_top_raw + 0.14)
        )
        strong_3d_tabletop = (
            (mv >= 6 and npts >= 1000 and max(dx, dy) >= 0.70 and dz_obs <= 0.35)
            or (n_supported_s4 >= 1 and npts >= 350 and max(dx, dy) >= 0.55)
        )

        qa_rec = qa_by_id.get(iid)
        # Require strong multi-view 3D tabletop evidence OR SigLIP semantic confirmation + clean height
        if qa_rec is not None:
            margin_q = float(qa_rec.get("siglip_margin", 0.0))
            iou_q = float(qa_rec.get("mv_iou", 0.0))
            if strong_3d_tabletop:
                if margin_q < -0.8 and n_supported_s4 == 0:
                    continue
            elif margin_q < 2.0 and not (iou_q >= 0.65 and mv >= 2):
                continue
        elif not strong_3d_tabletop and (mv < max(3, min_views - 2) or npts < 450):
            continue

        z_top = float(np.clip(z_top_raw, z_floor + 0.52, z_floor + 0.85))
        x0, x1, y0, y1 = float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])
        # Expand front-only tabletop strips to realistic minimum desk depth (0.58m) cleanly along its short axis
        min_d = 0.58
        if dx >= dy and dy < min_d:
            cy = 0.5 * (y0 + y1)
            y0, y1 = cy - 0.5 * min_d, cy + 0.5 * min_d
        elif dy > dx and dx < min_d:
            cx = 0.5 * (x0 + x1)
            x0, x1 = cx - 0.5 * min_d, cx + 0.5 * min_d
        x0, x1, y0, y1 = _clamp_box_xy_to_interior_poly(x0, x1, y0, y1, interior_poly, margin_m=0.02)

        obb = manhattan_box_to_obb(x0, x1, y0, y1, z_floor, z_top, theta)
        # Skip if heavily duplicated with an existing Stage 4 or already-recovered table/desk
        if any(
            _boxes_overlap_3d(obb, ex.obb) > 0.48
            and ex.profile.category in {"desk", "table", "dining table", "coffee table"}
            for ex in list(stage4_map.objects) + recovered
        ):
            continue

        if hasattr(pc_obj, "colors") and pc_obj.colors is not None and len(pc_obj.colors) == len(p_w):
            med_rgb = np.median(np.asarray(pc_obj.colors)[:, :3], axis=0).astype(int)
            rgba_top = (
                int(np.clip(med_rgb[0] + 24, 90, 245)),
                int(np.clip(med_rgb[1] + 24, 90, 245)),
                int(np.clip(med_rgb[2] + 24, 90, 245)),
                255,
            )
        else:
            rgba_top = (228, 226, 222, 255)

        mesh_desk = _create_desk_mesh_world(x0, x1, y0, y1, z_floor, z_top, theta, rgba_top)
        glb_rel = f"assets/structures/{iid}_stage5.glb"
        mesh_desk.export(str(assets_dir / f"{iid}_stage5.glb"))
        w_cm = max(x1 - x0, y1 - y0) * 100.0
        d_cm = min(x1 - x0, y1 - y0) * 100.0
        h_cm = (z_top - z_floor) * 100.0
        is_desk = cat == "desk" or (z_top - z_floor >= 0.66)
        fg_en = "Office Workstation Desk" if is_desk else "Rectangular Table"
        fg_zh = "办公工位桌" if is_desk else "长方形桌子"

        recovered.append(
            ObjectInstance(
                instance_id=iid,
                obb=obb,
                profile=ObjectProfile(
                    category="desk" if is_desk else "table",
                    fine_grained_name=fg_en,
                    volume_estimate=f"desk/table ({w_cm:.0f}×{d_cm:.0f}×{h_cm:.0f} cm)",
                    color=[f"rgb({rgba_top[0]},{rgba_top[1]},{rgba_top[2]})"],
                    material="laminated desktop & metal/wood legs",
                    state="floor-standing workstation desk (recovered from occluded multi-view RGB-D)",
                    spatial_relation="standing on office/room floor",
                    description=f"Stage 5 architectural desk/table recovery ({fg_en}, {w_cm:.0f}×{d_cm:.0f}×{h_cm:.0f} cm) from {mv} views.",
                    confidence=0.88,
                    source="stage5_occluded_furniture_recovery",
                ),
                mobility="semi_static",
                mesh_path=glb_rel,
                observed_frame_ids=list(obj2.observed_frame_ids or []),
                extra={
                    "name_zh": fg_zh,
                    "description_zh": f"Stage 5 从多视角遮挡点云补全的{fg_zh}（实测尺寸 {w_cm:.0f}×{d_cm:.0f}×{h_cm:.0f} cm，{mv} 个观测视角），落地贴合地面。",
                    "stage5_fixture": True,
                    "stage5_role": "workstation_desk",
                    "source_stage2_id": iid,
                    "stage3_profiled": True,
                    "is_complete_mesh": True,
                    "manhattan_box": [x0, x1, y0, y1, z_floor, z_top],
                },
            )
        )
        manhattan_boxes_meta.append((iid, (x0, x1, y0, y1, z_floor, z_top), rgba_top))

    # 4. Cross-frame 3D support-surface recovery for any remaining floating tabletop object groups
    #    whose supporting table/desk was missed or fragmented across single-frame 2D views.
    sup_rec, sup_meta = recover_missing_support_tables_3d(
        existing_objects=list(stage4_map.objects) + recovered,
        pts_m=pts_m,
        cols_u8=cols_u8,
        walls=walls,
        interior_poly=interior_poly,
        z_floor=z_floor,
        theta=theta,
        assets_dir=assets_dir,
        spatiallm_bboxes=spatiallm_bboxes,
    )
    recovered.extend(sup_rec)
    manhattan_boxes_meta.extend(sup_meta)

    return recovered, manhattan_boxes_meta


# ---------------------------------------------------------------------------
# 5.3 Ground Polylines & Architectural 3D Scene GLB + Blueprint Exports
# ---------------------------------------------------------------------------

def extract_ground_polylines(
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    all_objects: list[ObjectInstance],
    z_floor: float,
    theta: float,
    cam_xyz: np.ndarray | None = None,
) -> list[GroundPolyline]:
    """Build floor perimeter, wall-base edges, large-furniture floor footprints, and walkable path."""
    lines: list[GroundPolyline] = []
    zf = float(z_floor + 0.006)

    # 1. Closed room floor perimeter
    ring_m = np.asarray(interior_poly.exterior.coords[:-1], dtype=np.float64)
    ring_w = manhattan_to_world(np.column_stack([ring_m, np.full(len(ring_m), zf)]), theta)
    lines.append(
        GroundPolyline(
            line_id="floor_perimeter",
            label="room_floor_boundary",
            points_3d=[(float(p[0]), float(p[1]), float(p[2])) for p in ring_w],
            closed=True,
            color_rgb=(0, 225, 255),
        )
    )

    # 2. Individual wall-base lines
    for w in walls:
        pts_w = manhattan_to_world(
            np.array([[w.a_m[0], w.a_m[1], zf], [w.b_m[0], w.b_m[1], zf]]),
            theta,
        )
        col = (80, 255, 140) if w.opening_type == "door" else ((255, 220, 70) if w.opening_type == "window" else (120, 200, 255))
        lines.append(
            GroundPolyline(
                line_id=f"base_{w.wall_id}",
                label=f"wall_base_{w.opening_type or 'solid'}",
                points_3d=[(float(p[0]), float(p[1]), float(p[2])) for p in pts_w],
                closed=False,
                color_rgb=col,
            )
        )

    # 3. Floor-standing large furniture & built-in footprints
    floor_cats = {
        "sofa", "coffee table", "table", "cabinet", "bathroom vanity", "washer",
        "stool", "chair", "speaker", "countertop", "bathtub", "toilet", "bed", "desk",
    }
    for obj in all_objects:
        if obj.profile.category not in floor_cats:
            continue
        corners = obj.obb.corners()
        z_min_obj = float(corners[:, 2].min())
        if z_min_obj > z_floor + 0.45:
            continue  # skip wall-mounted upper cabinets
        # Project bottom 4 corners in CCW order on XY
        cm = world_to_manhattan(corners, theta)
        x0, x1 = float(cm[:, 0].min()), float(cm[:, 0].max())
        y0, y1 = float(cm[:, 1].min()), float(cm[:, 1].max())
        if max(x1 - x0, y1 - y0) < 0.35:
            continue
        rect_m = np.array([[x0, y0, zf], [x1, y0, zf], [x1, y1, zf], [x0, y1, zf]])
        rect_w = manhattan_to_world(rect_m, theta)
        is_fix = bool((obj.extra or {}).get("stage5_fixture"))
        lines.append(
            GroundPolyline(
                line_id=f"footprint_{obj.instance_id}",
                label=f"footprint_{obj.profile.category}",
                points_3d=[(float(p[0]), float(p[1]), float(p[2])) for p in rect_w],
                closed=True,
                color_rgb=(255, 170, 60) if is_fix else (160, 130, 255),
            )
        )

    # 4. Walkable camera trajectory path projected on floor
    if cam_xyz is not None and len(cam_xyz) >= 4:
        sub = cam_xyz[:: max(1, len(cam_xyz) // 60)]
        lines.append(
            GroundPolyline(
                line_id="walkable_trajectory",
                label="camera_walkable_path",
                points_3d=[(float(p[0]), float(p[1]), zf + 0.01) for p in sub],
                closed=False,
                color_rgb=(100, 240, 180),
            )
        )

    return lines


def _build_wall_mesh_with_opening(w: VerifiedWall, theta: float) -> list[tuple[str, trimesh.Trimesh]]:
    """Build solid wall slab(s) with clean door/window cutouts and translucent window glass."""
    a, b = w.a_m, w.b_m
    ab = b - a
    L = float(np.linalg.norm(ab))
    if L < 0.05:
        return []
    is_h = abs(ab[0]) >= abs(ab[1])
    half_t = 0.5 * w.thickness
    wall_rgba = (218, 222, 228, 255)
    glass_rgba = (115, 205, 245, 95)
    frame_rgba = (65, 76, 92, 255)

    def make_slab(t0: float, t1: float, z0: float, z1: float, rgba: tuple[int, int, int, int], thick_scale: float = 1.0) -> trimesh.Trimesh | None:
        if t1 - t0 < 0.02 or z1 - z0 < 0.02:
            return None
        ht = half_t * thick_scale
        in_nx, in_ny = w.inward_n_m
        if is_h:
            sign = 1.0 if b[0] >= a[0] else -1.0
            p0, p1 = a[0] + sign * t0, a[0] + sign * t1
            x0, x1 = min(p0, p1), max(p0, p1)
            # Extrude wall OUTWARD from measured interior surface (d=0) so wall-mounted posters,
            # paintings, and fixtures at d>=0 are NEVER buried inside the wall slab!
            if abs(in_ny) > 0.5:
                y_mid = a[1] - (half_t if in_ny > 0 else -half_t)
            else:
                y_mid = a[1]
            y0, y1 = y_mid - ht, y_mid + ht
        else:
            sign = 1.0 if b[1] >= a[1] else -1.0
            p0, p1 = a[1] + sign * t0, a[1] + sign * t1
            y0, y1 = min(p0, p1), max(p0, p1)
            if abs(in_nx) > 0.5:
                x_mid = a[0] - (half_t if in_nx > 0 else -half_t)
            else:
                x_mid = a[0]
            x0, x1 = x_mid - ht, x_mid + ht
        return _create_colored_box_mesh_world(x0, x1, y0, y1, z0, z1, theta, rgba)

    parts: list[tuple[str, trimesh.Trimesh]] = []
    if w.opening_type is None or w.opening_t1 <= w.opening_t0 + 0.1:
        m = make_slab(0.0, L, w.z_floor, w.z_ceil, wall_rgba)
        if m is not None:
            parts.append((w.wall_id, m))
        return parts

    # Split wall around opening: left pillar, right pillar, header lintel, sill (for window)
    for name, seg in (
        (f"{w.wall_id}_left", make_slab(0.0, w.opening_t0, w.z_floor, w.z_ceil, wall_rgba)),
        (f"{w.wall_id}_right", make_slab(w.opening_t1, L, w.z_floor, w.z_ceil, wall_rgba)),
        (f"{w.wall_id}_lintel", make_slab(w.opening_t0, w.opening_t1, w.opening_z1, w.z_ceil, wall_rgba)),
        (f"{w.wall_id}_sill", make_slab(w.opening_t0, w.opening_t1, w.z_floor, w.opening_z0, wall_rgba)),
    ):
        if seg is not None:
            parts.append((name, seg))

    if w.opening_type == "window":
        glass = make_slab(w.opening_t0, w.opening_t1, w.opening_z0, w.opening_z1, glass_rgba, thick_scale=0.25)
        if glass is not None:
            parts.append((f"{w.wall_id}_glass", glass))
        # Subtle window mullions
        mid_t = 0.5 * (w.opening_t0 + w.opening_t1)
        for nm, m_seg in (
            (f"{w.wall_id}_mullion_c", make_slab(mid_t - 0.025, mid_t + 0.025, w.opening_z0, w.opening_z1, frame_rgba, thick_scale=0.65)),
            (f"{w.wall_id}_frame_top", make_slab(w.opening_t0, w.opening_t1, w.opening_z1 - 0.04, w.opening_z1, frame_rgba, thick_scale=0.7)),
            (f"{w.wall_id}_frame_bot", make_slab(w.opening_t0, w.opening_t1, w.opening_z0, w.opening_z0 + 0.04, frame_rgba, thick_scale=0.7)),
        ):
            if m_seg is not None:
                parts.append((nm, m_seg))
    elif w.opening_type == "door":
        for nm, m_seg in (
            (f"{w.wall_id}_jamb_l", make_slab(w.opening_t0, w.opening_t0 + 0.04, w.opening_z0, w.opening_z1, frame_rgba, thick_scale=1.15)),
            (f"{w.wall_id}_jamb_r", make_slab(w.opening_t1 - 0.04, w.opening_t1, w.opening_z0, w.opening_z1, frame_rgba, thick_scale=1.15)),
            (f"{w.wall_id}_jamb_t", make_slab(w.opening_t0, w.opening_t1, w.opening_z1 - 0.04, w.opening_z1, frame_rgba, thick_scale=1.15)),
        ):
            if m_seg is not None:
                parts.append((nm, m_seg))
    return parts


def _build_floor_slab_mesh(
    interior_poly: Polygon,
    z_floor: float,
    theta: float,
    thickness: float = 0.04,
    rgba: tuple[int, int, int, int] = (156, 126, 92, 255),
) -> trimesh.Trimesh:
    """Build a watertight floor slab mesh for any orthogonal/concave room polygon (pure SciPy + Shapely)."""
    from scipy.spatial import Delaunay
    from shapely.geometry import Point as ShpPoint

    # Densify exterior ring every 0.35m so Delaunay respects concave edges cleanly
    ext_coords = np.asarray(interior_poly.exterior.coords[:-1], dtype=np.float64)
    dense_ring: list[np.ndarray] = []
    n_v = len(ext_coords)
    for i in range(n_v):
        p0 = ext_coords[i]
        p1 = ext_coords[(i + 1) % n_v]
        L = float(np.linalg.norm(p1 - p0))
        steps = max(1, int(math.ceil(L / 0.35)))
        for s_i in range(steps):
            dense_ring.append(p0 + (p1 - p0) * (s_i / steps))
    ring_pts = np.asarray(dense_ring, dtype=np.float64)

    # Add interior grid points (0.45m spacing) so floor triangles are well-shaped for lighting & painter sorting
    minx, miny, maxx, maxy = interior_poly.bounds
    xs = np.arange(minx + 0.25, maxx - 0.15, 0.45)
    ys = np.arange(miny + 0.25, maxy - 0.15, 0.45)
    inner = [
        np.array([x, y], dtype=np.float64)
        for x in xs
        for y in ys
        if interior_poly.buffer(-0.08).contains(ShpPoint(float(x), float(y)))
    ]
    pts_2d = np.vstack([ring_pts, np.asarray(inner, dtype=np.float64)]) if inner else ring_pts
    tri = Delaunay(pts_2d)
    simplices = []
    for s in tri.simplices:
        cent = pts_2d[s].mean(axis=0)
        if interior_poly.contains(ShpPoint(float(cent[0]), float(cent[1]))):
            simplices.append(s)
    f_top = np.asarray(simplices, dtype=np.int64)
    n_p = len(pts_2d)
    v_top = np.column_stack([pts_2d, np.full(n_p, z_floor)])
    v_bot = np.column_stack([pts_2d, np.full(n_p, z_floor - thickness)])
    verts_m = np.vstack([v_top, v_bot])
    f_bot = f_top[:, ::-1] + n_p

    # Side skirt along dense_ring
    nr = len(ring_pts)
    side_faces = []
    for i in range(nr):
        j = (i + 1) % nr
        side_faces.append([i, j, n_p + j])
        side_faces.append([i, n_p + j, n_p + i])
    faces = np.vstack([f_top, f_bot, np.asarray(side_faces, dtype=np.int64)])
    verts_w = manhattan_to_world(verts_m, theta)
    m = trimesh.Trimesh(vertices=verts_w, faces=faces, process=False)
    m.visual = trimesh.visual.ColorVisuals(
        mesh=m,
        vertex_colors=np.tile(np.array(rgba, dtype=np.uint8), (len(verts_w), 1)),
    )
    return m


def export_complete_scene_glb(
    scene_map: SceneMap,
    map_dir: Path,
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    z_floor: float,
    theta: float,
    out_glb: Path,
    *,
    jpeg_quality: int = 93,
) -> Path:
    """Export unified Stage 5 architectural shell + built-in fixtures + all HD Stage 4 object meshes as one GLB."""
    from scenedex.pipeline.uv_texturing import compress_glb_images_to_jpeg

    scene = trimesh.Scene()

    # 1. Floor slab mesh (pure SciPy+Shapely concave triangulation, zero TSDF holes)
    floor_m = _build_floor_slab_mesh(interior_poly, z_floor, theta)
    scene.add_geometry(floor_m, node_name="arch_floor", geom_name="arch_floor")

    # 2. Walls with window/door cutouts
    for w in walls:
        for name, part in _build_wall_mesh_with_opening(w, theta):
            scene.add_geometry(part, node_name=name, geom_name=name)

    # 3. All objects (Stage 4 complete 360° HD UV-textured meshes + Stage 5 architectural built-in fixtures)
    for obj in scene_map.objects:
        if not obj.mesh_path:
            continue
        mp = map_dir / obj.mesh_path
        if not mp.is_file():
            continue
        loaded = trimesh.load(str(mp), force="mesh")
        if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
            scene.add_geometry(loaded, node_name=obj.instance_id, geom_name=obj.instance_id)

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    tmp_glb = out_glb.parent / f".{out_glb.name}.tmp.glb"
    scene.export(str(tmp_glb))
    try:
        compress_glb_images_to_jpeg(tmp_glb, quality=jpeg_quality)
    except Exception as exc:
        print(f"[stage5] Warning: GLB JPEG compression skipped: {exc}", flush=True)
    os.replace(tmp_glb, out_glb)
    return out_glb


# ---------------------------------------------------------------------------
# 5.4 Publication-Grade 2D Architectural CAD Blueprint + 4-View 3D Overview
# ---------------------------------------------------------------------------

def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[Path] = [
        Path.home() / ".local/share/fonts/NotoSansSC-Regular.ttf",
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    try:
        out = subprocess.check_output(["fc-list", ":lang=zh", "file"], stderr=subprocess.DEVNULL, text=True)
        for line in out.splitlines():
            fp = line.split(":", 1)[0].strip()
            if fp:
                candidates.append(Path(fp))
    except Exception:
        pass
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_floorplan_blueprint(
    scene_map: SceneMap,
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    pts_m: np.ndarray,
    z_floor: float,
    theta: float,
    out_path: Path,
) -> Path:
    """Render a crisp dark-mode 2D architectural CAD blueprint with bilingual labels & dimensions."""
    minx, miny, maxx, maxy = interior_poly.bounds
    pad_m = 0.85
    x0, y0 = minx - pad_m, miny - pad_m
    x1, y1 = maxx + pad_m, maxy + pad_m
    scale = 180.0  # px / meter
    W = int(round((x1 - x0) * scale))
    H = int(round((y1 - y0) * scale)) + 90  # top header banner

    img = Image.new("RGB", (W, H), (10, 14, 24))
    draw = ImageDraw.Draw(img)
    font_title = _load_cjk_font(22)
    font_sub = _load_cjk_font(14)
    font_lbl = _load_cjk_font(12)
    font_sm = _load_cjk_font(11)

    def to_px(xy: np.ndarray | tuple[float, float]) -> tuple[int, int]:
        return int(round((float(xy[0]) - x0) * scale)), 76 + int(round((y1 - float(xy[1])) * scale))

    # 1. Architectural 0.5m grid
    gx = math.floor(x0 * 2.0) / 2.0
    while gx <= x1:
        px = to_px((gx, y0))[0]
        draw.line([(px, 76), (px, H)], fill=(20, 28, 44), width=1)
        gx += 0.5
    gy = math.floor(y0 * 2.0) / 2.0
    while gy <= y1:
        py = to_px((x0, gy))[1]
        draw.line([(0, py), (W, py)], fill=(20, 28, 44), width=1)
        gy += 0.5

    # 2. Filled interior floor polygon + faint RGB-D floor/wall point texture
    poly_px = [to_px(p) for p in interior_poly.exterior.coords[:-1]]
    draw.polygon(poly_px, fill=(18, 25, 38))
    # Overlay faint wall-height LiDAR points for geometric ground truth feel
    wall_band = pts_m[(pts_m[:, 2] > z_floor + 0.15) & (pts_m[:, 2] < z_floor + 2.10)][::4]
    for q in wall_band:
        px, py = to_px(q[:2])
        if 0 <= px < W and 76 <= py < H:
            img.putpixel((px, py), (42, 54, 74))

    # 3. Draw objects in 3 elevation layers: Floor/Base -> Mid Furniture -> Upper Wall Cabinets (dashed)
    layer_items: list[tuple[int, ObjectInstance, tuple[float, float, float, float, float, float]]] = []
    for obj in scene_map.objects:
        cm = world_to_manhattan(obj.obb.corners(), theta)
        bx0, bx1 = float(cm[:, 0].min()), float(cm[:, 0].max())
        by0, by1 = float(cm[:, 1].min()), float(cm[:, 1].max())
        bz0, bz1 = float(cm[:, 2].min()), float(cm[:, 2].max())
        if max(bx1 - bx0, by1 - by0) < 0.18:
            continue
        is_fix = bool((obj.extra or {}).get("stage5_fixture"))
        is_upper = bz0 > z_floor + 1.0
        if obj.profile.category == "countertop":
            prio = 0
        elif is_fix and not is_upper:
            prio = 1
        elif not is_upper:
            prio = 2
        else:
            prio = 3
        layer_items.append((prio, obj, (bx0, bx1, by0, by1, bz0, bz1)))

    layer_items.sort(key=lambda t: t[0])
    label_boxes: list[tuple[int, int, int, int]] = []

    for prio, obj, (bx0, bx1, by0, by1, bz0, bz1) in layer_items:
        p_tl = to_px((bx0, by1))
        p_br = to_px((bx1, by0))
        cat = obj.profile.category
        is_fix = bool((obj.extra or {}).get("stage5_fixture"))
        role = str((obj.extra or {}).get("stage5_role", ""))

        if cat == "countertop":
            draw.rectangle([p_tl, p_br], fill=(42, 52, 66), outline=(120, 145, 175), width=2)
        elif is_fix and prio == 1:
            # Built-in lower cabinet / TV console / tall cabinet
            fill_c = (78, 56, 38) if role in {"tv_console", "tall_display_cabinet", "hallway_cabinet"} else (46, 68, 86)
            out_c = (255, 185, 90) if role in {"tv_console", "tall_display_cabinet", "hallway_cabinet"} else (90, 210, 255)
            draw.rectangle([p_tl, p_br], fill=fill_c, outline=out_c, width=2)
        elif prio == 2:
            # Stage 4 furniture & appliances
            if cat in {"sofa", "coffee table", "table", "stool", "chair"}:
                fill_c, out_c = (44, 52, 84), (155, 145, 255)
            elif cat in {"stove", "sink", "oven", "microwave", "toaster", "washer"}:
                fill_c, out_c = (34, 66, 62), (95, 240, 200)
            else:
                fill_c, out_c = (42, 46, 60), (150, 165, 190)
            draw.rectangle([p_tl, p_br], fill=fill_c, outline=out_c, width=2)
        else:
            # Upper wall-mounted elements (upper L-cabinet, range hood, wall clock, lamp, painting)
            if cat in {"cabinet", "range hood"}:
                draw.rectangle([p_tl, p_br], outline=(255, 210, 80), width=2)
                draw.line([p_tl, p_br], fill=(160, 130, 50), width=1)
                draw.line([(p_br[0], p_tl[1]), (p_tl[0], p_br[1])], fill=(160, 130, 50), width=1)
            else:
                continue

        # Concise Chinese label for large furniture & built-ins
        if max(bx1 - bx0, by1 - by0) >= 0.40 or cat in {"stove", "sink", "microwave", "washer", "tv"} or is_fix:
            zh = str((obj.extra or {}).get("name_zh") or obj.profile.fine_grained_name)
            short_zh = zh[:10]
            cx_px = (p_tl[0] + p_br[0]) // 2
            cy_px = (p_tl[1] + p_br[1]) // 2
            # Small collision shift so overlapping kitchen items stay readable
            tw, th = len(short_zh) * 11 + 8, 18
            lx, ly = cx_px - tw // 2, cy_px - th // 2
            for _ in range(8):
                hit = any(not (lx + tw < bx_0 or lx > bx_1 or ly + th < by_0 or ly > by_1) for bx_0, by_0, bx_1, by_1 in label_boxes)
                if not hit:
                    break
                ly += 19 if (ly % 2 == 0) else -19
            label_boxes.append((lx, ly, lx + tw, ly + th))
            draw.rectangle([(lx - 2, ly - 1), (lx + tw, ly + th)], fill=(12, 18, 30), outline=(55, 75, 105), width=1)
            txt_col = (255, 225, 115) if is_fix else (230, 240, 255)
            draw.text((lx + 2, ly + 1), short_zh, font=font_lbl, fill=txt_col)

    # 4. Draw architectural walls + doors + windows + dimension annotations on top
    for w in walls:
        pa, pb = to_px(w.a_m), to_px(w.b_m)
        L = float(np.linalg.norm(w.b_m - w.a_m))
        if w.opening_type == "door":
            draw.line([pa, pb], fill=(60, 255, 145), width=5)
            mx, my = (pa[0] + pb[0]) // 2, (pa[1] + pb[1]) // 2
            draw.text((mx - 36, my + 8), f"入口门 {L:.2f}m", font=font_lbl, fill=(80, 255, 160))
        elif w.opening_type == "window":
            draw.line([pa, pb], fill=(0, 220, 255), width=6)
            # Highlight glass span in bright yellow-cyan double line
            u = (w.b_m - w.a_m) / max(L, 1e-6)
            wa = to_px(w.a_m + u * w.opening_t0)
            wb = to_px(w.a_m + u * w.opening_t1)
            draw.line([wa, wb], fill=(255, 230, 80), width=6)
            mx, my = (wa[0] + wb[0]) // 2, (wa[1] + wb[1]) // 2
            draw.text((mx + 12, my - 10), f"阳台落地窗\n{w.opening_t1 - w.opening_t0:.2f}m", font=font_lbl, fill=(255, 235, 105))
        else:
            draw.line([pa, pb], fill=(0, 228, 255), width=6)
            mx, my = (pa[0] + pb[0]) // 2, (pa[1] + pb[1]) // 2
            if L >= 1.2:
                draw.text((mx - 24, my - 18), f"{L:.2f}m", font=font_sm, fill=(130, 235, 255))

    # 5. Header banner + legend + 1.0m scale bar
    draw.rectangle([(0, 0), (W, 74)], fill=(14, 21, 35))
    draw.line([(0, 74), (W, 74)], fill=(38, 56, 86), width=2)
    n_walls = sum(1 for s in scene_map.structures if s.label == "wall")
    n_doors = sum(1 for s in scene_map.structures if s.label == "door")
    n_wins = sum(1 for s in scene_map.structures if s.label == "window")
    n_fix = sum(1 for o in scene_map.objects if (o.extra or {}).get("stage5_fixture"))
    n_obj = len(scene_map.objects) - n_fix
    area_m2 = float(interior_poly.area)
    draw.text(
        (20, 12),
        f"SceneDex Stage 5 · 建筑结构 + 嵌入式立面 + 全量家具 2D 平面蓝图（Scene {scene_map.scene_id}）",
        font=font_title,
        fill=(105, 238, 255),
    )
    ceil_h = (walls[0].z_ceil - walls[0].z_floor) if walls else 2.40
    draw.text(
        (20, 44),
        f"套内面积 {area_m2:.1f} m² · 层高 {ceil_h:.2f} m · {n_walls} 面墙体 + {n_wins} 阳台窗 + {n_doors} 入口门 · {n_fix} 组建筑级橱柜/台面立面 · {n_obj} 个细粒度 3D 物体",
        font=font_sub,
        fill=(185, 205, 230),
    )

    # Legend + scale bar in bottom-right
    lx0, ly0 = W - 260, H - 118
    draw.rectangle([(lx0, ly0), (W - 16, H - 14)], fill=(14, 20, 34), outline=(48, 66, 98), width=2)
    for row_i, (col, txt) in enumerate(
        [
            ((0, 228, 255), "实测墙体 / 地面轮廓"),
            ((255, 230, 80), "阳台落地窗 / 上吊柜投影"),
            ((255, 185, 90), "Stage 5 嵌入式橱柜/电视柜"),
            ((155, 145, 255), "Stage 3+4 完整3D家具/家电"),
        ]
    ):
        yy = ly0 + 10 + row_i * 20
        draw.rectangle([(lx0 + 12, yy + 3), (lx0 + 30, yy + 13)], fill=col)
        draw.text((lx0 + 38, yy), txt, font=font_sm, fill=(215, 225, 240))
    # 1 meter scale bar
    sb_y = H - 24
    draw.line([(lx0 + 12, sb_y), (lx0 + 12 + int(scale), sb_y)], fill=(255, 255, 255), width=3)
    draw.text((lx0 + 12 + int(scale) + 8, sb_y - 8), "1.0 m", font=font_sm, fill=(255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _rasterize_scene_view(
    meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    *,
    width: int = 960,
    height: int = 640,
    fov_deg: float = 52.0,
) -> np.ndarray:
    """Fast pure-NumPy/OpenCV painter's-algorithm perspective renderer for architectural 3D overview."""
    import cv2

    fwd = look_at - cam_pos
    fwd = fwd / max(1e-8, float(np.linalg.norm(fwd)))
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.98:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(1e-8, float(np.linalg.norm(right)))
    down = np.cross(fwd, right)
    R_cw = np.stack([right, down, fwd], axis=0)  # world -> OpenCV cam (+X right, +Y down, +Z fwd)
    f = 0.5 * width / math.tan(math.radians(fov_deg * 0.5))
    cx, cy = 0.5 * width, 0.5 * height

    light1 = np.array([0.45, -0.35, 0.82], dtype=np.float64)
    light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.55, 0.45, 0.65], dtype=np.float64)
    light2 /= np.linalg.norm(light2)

    all_polys = []
    all_depths = []
    all_colors = []

    for verts, faces, fcolors in meshes:
        if len(faces) == 0:
            continue
        vc = (verts - cam_pos[None, :]) @ R_cw.T
        fv = vc[faces]  # (F, 3, 3)
        z_tri = fv[:, :, 2]
        valid = (z_tri.min(axis=1) > 0.15)
        if not np.any(valid):
            continue
        fv = fv[valid]
        fw = verts[faces[valid]]
        fc = fcolors[valid]

        # Flat shading from world normals
        e1 = fw[:, 1] - fw[:, 0]
        e2 = fw[:, 2] - fw[:, 0]
        n = np.cross(e1, e2)
        n_norm = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(n_norm, 1e-8)
        # Double-sided diffuse + warm ambient
        diff = 0.42 + 0.45 * np.abs(n @ light1) + 0.18 * np.abs(n @ light2)
        shaded = np.clip(fc[:, :3].astype(np.float64) * diff[:, None], 0, 255).astype(np.uint8)

        u = fv[:, :, 0] * f / fv[:, :, 2] + cx
        v = fv[:, :, 1] * f / fv[:, :, 2] + cy
        in_view = (u.max(axis=1) >= 0) & (u.min(axis=1) < width) & (v.max(axis=1) >= 0) & (v.min(axis=1) < height)
        if not np.any(in_view):
            continue
        u, v = u[in_view], v[in_view]
        depths = fv[in_view, :, 2].mean(axis=1)
        shaded = shaded[in_view]
        pts_2d = np.stack([u, v], axis=2).astype(np.int32)
        all_polys.append(pts_2d)
        all_depths.append(depths)
        all_colors.append(shaded)

    # Vertical studio gradient background
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    for row in range(height):
        t = row / max(1, height - 1)
        bg[row, :] = (int(12 + 12 * t), int(16 + 15 * t), int(26 + 20 * t))

    if not all_polys:
        return bg

    polys = np.concatenate(all_polys, axis=0)
    depths = np.concatenate(all_depths, axis=0)
    colors = np.concatenate(all_colors, axis=0)

    order = np.argsort(-depths)  # back-to-front painter's order
    for idx in order:
        c = colors[idx]
        cv2.fillConvexPoly(bg, polys[idx], (int(c[0]), int(c[1]), int(c[2])), lineType=cv2.LINE_AA)
    return bg


def render_stage5_3d_overview(
    scene_map: SceneMap,
    map_dir: Path,
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    z_floor: float,
    z_ceil: float,
    theta: float,
    out_path: Path,
) -> Path:
    """Render a 4-panel 3D architectural dollhouse & elevation overview (Kitchen, Living, Isometric, Cutaway)."""
    # Collect meshes in Manhattan frame (easy deterministic camera views!)
    # Subdivide large floor/wall slabs into small tiles (~0.4m) so painter's algorithm sorts depth cleanly!
    def to_m_mesh(m: trimesh.Trimesh, max_edge: float = 0.45) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v_w = np.asarray(m.vertices, dtype=np.float64)
        f = np.asarray(m.faces, dtype=np.int32)
        v_m = world_to_manhattan(v_w, theta)
        vc_src: np.ndarray | None = None
        if hasattr(m.visual, "vertex_colors") and m.visual.vertex_colors is not None and len(m.visual.vertex_colors) == len(v_w):
            vc_src = np.asarray(m.visual.vertex_colors)[:, :3]
        elif hasattr(m.visual, "to_color"):
            try:
                cv = m.visual.to_color()
                if getattr(cv, "vertex_colors", None) is not None and len(cv.vertex_colors) == len(v_w):
                    vc_src = np.asarray(cv.vertex_colors)[:, :3]
            except Exception:
                vc_src = None
        if vc_src is not None:
            fc = vc_src[f].mean(axis=1).astype(np.uint8)
        else:
            fc = np.full((len(f), 3), [190, 198, 210], dtype=np.uint8)
        if len(f) < 600:
            try:
                v_sub, f_sub, orig_idx = trimesh.remesh.subdivide_to_size(
                    v_m, f, max_edge=max_edge, max_iter=6, return_index=True
                )
                return v_sub, f_sub.astype(np.int32), fc[orig_idx]
            except ValueError:
                v_sub, f_sub, orig_idx = v_m, f, np.arange(len(f), dtype=np.int64)
                for _ in range(3):
                    if len(f_sub) >= 1200:
                        break
                    v_sub, f_sub, sub_idx = trimesh.remesh.subdivide(v_sub, f_sub, return_index=True)
                    orig_idx = orig_idx[sub_idx]
                return v_sub, f_sub.astype(np.int32), fc[orig_idx]
        # Keep watertight topology (use fast_simplification if very dense; NEVER stride faces!)
        if len(f) > 5000:
            try:
                import fast_simplification
                from scipy.spatial import cKDTree

                vs, fs = fast_simplification.simplify(v_m.astype(np.float32), f.astype(np.int32), target_count=3200)
                tree = cKDTree(v_m)
                _, nn = tree.query(vs, k=1)
                vc_use = vc_src if vc_src is not None else np.full((len(v_m), 3), 195, dtype=np.uint8)
                fc_s = vc_use[nn][fs].mean(axis=1).astype(np.uint8)
                return vs.astype(np.float64), fs.astype(np.int32), fc_s
            except Exception:
                pass
        return v_m, f, fc

    # Build scene geometry
    base_meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    floor_m = _build_floor_slab_mesh(interior_poly, z_floor, theta, rgba=(150, 120, 88, 255))
    base_meshes.append(to_m_mesh(floor_m, max_edge=0.50))

    for obj in scene_map.objects:
        if not obj.mesh_path:
            continue
        mp = map_dir / obj.mesh_path
        if not mp.is_file():
            continue
        loaded = trimesh.load(str(mp), force="mesh")
        if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
            base_meshes.append(to_m_mesh(loaded, max_edge=0.35))

    # Full-height walls + cutaway low-wall variants (for clear Dollhouse visibility!)
    wall_entries_full: list[tuple[VerifiedWall, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = []
    wall_entries_cut: list[tuple[VerifiedWall, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = []
    for w in walls:
        wall_entries_full.append((w, [to_m_mesh(pm, max_edge=0.45) for _, pm in _build_wall_mesh_with_opening(w, theta)]))
        w_low = VerifiedWall(
            wall_id=w.wall_id,
            a_m=w.a_m,
            b_m=w.b_m,
            z_floor=w.z_floor,
            z_ceil=w.z_floor + 0.55,
            thickness=w.thickness,
            support_pts=w.support_pts,
            coverage=w.coverage,
            is_interior=True,
        )
        wall_entries_cut.append((w, [to_m_mesh(pm, max_edge=0.45) for _, pm in _build_wall_mesh_with_opening(w_low, theta)]))

    minx, miny, maxx, maxy = interior_poly.bounds
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    # 4 clean architectural viewpoints in Manhattan frame:
    # (title, cam_pos, look_at, full_wall_pred, cut_wall_pred)
    views = [
        (
            "1. 全景建筑 + 家具 Dollhouse 鸟瞰（前墙剖切）",
            np.array([maxx + 2.6, miny - 1.8, z_ceil + 4.3]),
            np.array([cx - 0.35, cy + 0.65, z_floor + 0.65]),
            # Keep far back/left/right walls full height; cutaway front south/hallway walls!
            lambda w: max(w.a_m[1], w.b_m[1]) > miny + 4.0 or min(w.a_m[0], w.b_m[0]) < minx + 0.25,
            lambda w: not (max(w.a_m[1], w.b_m[1]) > miny + 4.0 or min(w.a_m[0], w.b_m[0]) < minx + 0.25),
        ),
        (
            "2. 厨房 L 型上下橱柜 + 台面立面视角",
            np.array([minx + 3.0, maxy - 0.8, z_floor + 1.55]),
            np.array([minx + 0.55, miny + 2.65, z_floor + 0.85]),
            lambda w: min(w.a_m[0], w.b_m[0]) < minx + 2.2 and (abs(w.a_m[0] - w.b_m[0]) < 0.2 or max(w.a_m[1], w.b_m[1]) < maxy - 0.1),
            lambda w: False,
        ),
        (
            "3. 客厅沙发 + 电视墙立面 + 阳台落地窗视角",
            np.array([minx + 2.8, maxy - 2.2, z_floor + 1.45]),
            np.array([maxx - 0.6, maxy - 1.1, z_floor + 0.80]),
            lambda w: max(w.a_m[0], w.b_m[0]) > minx + 2.6 and max(w.a_m[1], w.b_m[1]) > miny + 3.2,
            lambda w: False,
        ),
        (
            "4. 正交顶视建筑结构 + 家具剖面",
            np.array([cx, cy + 0.3, z_ceil + 9.0]),
            np.array([cx, cy + 0.3, z_floor + 0.4]),
            lambda w: True,
            lambda w: False,
        ),
    ]

    pw, ph = 840, 560
    canvas = Image.new("RGB", (pw * 2 + 18, ph * 2 + 64), (10, 14, 24))
    draw = ImageDraw.Draw(canvas)
    font_t = _load_cjk_font(20)
    font_p = _load_cjk_font(15)
    draw.text(
        (16, 14),
        f"SceneDex Stage 5 · 3D 建筑结构 + 嵌入式立面 + 全量家具多视角总览（Scene {scene_map.scene_id}）",
        font=font_t,
        fill=(105, 238, 255),
    )

    for idx, (title, cam_pos, look_at, full_pred, cut_pred) in enumerate(views):
        r, c_i = divmod(idx, 2)
        ox = 6 + c_i * (pw + 6)
        oy = 54 + r * (ph + 6)
        v_meshes = list(base_meshes)
        for (w, parts_full), (_, parts_cut) in zip(wall_entries_full, wall_entries_cut):
            if full_pred(w):
                v_meshes.extend(parts_full)
            elif cut_pred(w):
                v_meshes.extend(parts_cut)
        rgb = _rasterize_scene_view(v_meshes, cam_pos, look_at, width=pw, height=ph)
        im = Image.fromarray(rgb)
        canvas.paste(im, (ox, oy))
        draw.rectangle([(ox + 10, oy + 10), (ox + 410, oy + 38)], fill=(12, 18, 30), outline=(55, 80, 115), width=1)
        draw.text((ox + 18, oy + 14), title, font=font_p, fill=(235, 245, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=93)
    return out_path


# ---------------------------------------------------------------------------
# 5.5 Portable HD Object Views Export & Unified Stage 5 Runner
# ---------------------------------------------------------------------------

def export_portable_hd_object_views(
    objects: list[ObjectInstance],
    stage4_inputs_dir: Path | None,
    map_out_dir: Path,
    *,
    max_views_per_object: int = 6,
) -> int:
    """Copy self-contained HD multi-view metadata, deduplicated native keyframes, and 720px thumbs into `scene_map/`.

    Ensures the 3D Studio's HD multi-view real-photo viewer & lightbox works identically for
    ARKitScenes, TUM RGB-D, and uploaded phone videos even if temporary work directories are removed.
    """
    if stage4_inputs_dir is None or not stage4_inputs_dir.is_dir():
        existing_views = map_out_dir / "assets" / "views"
        if existing_views.is_dir():
            return sum(1 for p in existing_views.glob("*/views_bundle.json") if p.is_file())
        return 0

    views_out_root = map_out_dir / "assets" / "views"
    kf_out_root = map_out_dir / "assets" / "keyframes"
    thumbs_out_root = map_out_dir / "assets" / "thumbs"
    views_out_root.mkdir(parents=True, exist_ok=True)
    kf_out_root.mkdir(parents=True, exist_ok=True)
    thumbs_out_root.mkdir(parents=True, exist_ok=True)

    copied_kfs: dict[Path, str] = {}
    exported_objs = 0

    for obj in objects:
        iid = obj.instance_id
        bundle_p = stage4_inputs_dir / iid / "views_bundle.json"
        if not bundle_p.is_file():
            continue
        try:
            bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw_views = bundle.get("views") or []
        valid_views: list[dict[str, Any]] = []
        for v in raw_views:
            rp = Path(str(v.get("rgb_path", "")))
            if rp.is_file():
                valid_views.append(v)
        if not valid_views:
            continue

        # Select azimuth-diverse views matching Web Studio logic
        if len(valid_views) <= max_views_per_object:
            chosen = valid_views
        else:
            chosen = [valid_views[0]]
            pool = valid_views[1:]
            while len(chosen) < max_views_per_object and pool:
                c_az = [float(c.get("azim_deg", 0.0)) for c in chosen]
                best_i = max(
                    range(len(pool)),
                    key=lambda i: min(abs(float(pool[i].get("azim_deg", 0.0)) - a) for a in c_az),
                )
                chosen.append(pool.pop(best_i))

        portable_views: list[dict[str, Any]] = []
        for v in chosen:
            src_rgb = Path(str(v["rgb_path"])).resolve()
            if src_rgb not in copied_kfs:
                ext_low = src_rgb.suffix.lower()
                if ext_low in {".jpg", ".jpeg"}:
                    kf_name = f"kf_{len(copied_kfs):04d}.jpg"
                    shutil.copy2(src_rgb, kf_out_root / kf_name)
                else:
                    # Transcode raw PNG keyframes (e.g. 1920x1440 ARKit `wide`) to crisp JPEG q=92 (~15x smaller)
                    kf_name = f"kf_{len(copied_kfs):04d}.jpg"
                    try:
                        with Image.open(src_rgb) as im_kf:
                            im_kf.convert("RGB").save(kf_out_root / kf_name, format="JPEG", quality=92, optimize=True)
                    except Exception:
                        kf_name = f"kf_{len(copied_kfs):04d}{ext_low or '.jpg'}"
                        shutil.copy2(src_rgb, kf_out_root / kf_name)
                copied_kfs[src_rgb] = f"assets/keyframes/{kf_name}"
            pv = {
                "rank": v.get("rank", 0),
                "frame_idx": v.get("frame_idx", 0),
                "frame_id": v.get("frame_id", ""),
                "rgb_path": copied_kfs[src_rgb],
                "xyxy": v.get("xyxy"),
                "area": v.get("area", 0),
                "clipped": v.get("clipped", False),
                "dist_m": v.get("dist_m", 0.0),
                "azim_deg": v.get("azim_deg", 0.0),
                "elev_deg": v.get("elev_deg", 0.0),
                "sharpness": v.get("sharpness", 0.0),
                "score": v.get("score", 0.0),
            }
            portable_views.append(pv)

        obj_vdir = views_out_root / iid
        obj_vdir.mkdir(parents=True, exist_ok=True)
        (obj_vdir / "views_bundle.json").write_text(
            json.dumps(
                {
                    "instance_id": iid,
                    "category": obj.profile.category,
                    "views": portable_views,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Ensure a crisp high-res thumbnail exists in assets/thumbs/<iid>.jpg
        thumb_dst = thumbs_out_root / f"{iid}.jpg"
        if not thumb_dst.is_file() and portable_views:
            try:
                v0 = portable_views[0]
                im = Image.open(map_out_dir / v0["rgb_path"]).convert("RGB")
                W, H = im.size
                xyxy = v0.get("xyxy") or [0, 0, W - 1, H - 1]
                x0, y0, x1, y1 = [int(round(float(c))) for c in xyxy]
                bw, bh = max(8, x1 - x0), max(8, y1 - y0)
                px, py = max(20, int(bw * 0.25)), max(20, int(bh * 0.25))
                crop = im.crop((max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)))
                if max(crop.size) < 640:
                    sc = min(2.2, 640.0 / max(1, max(crop.size)))
                    crop = crop.resize((int(round(crop.width * sc)), int(round(crop.height * sc))), Image.Resampling.LANCZOS)
                crop.save(thumb_dst, format="JPEG", quality=93)
            except Exception:
                pass
        exported_objs += 1

    return exported_objs


def expand_walls_to_contain_objects(
    walls: list[VerifiedWall],
    interior_poly: Polygon,
    objects: list[ObjectInstance],
    map_dir: Path | None,
    pts_m: np.ndarray,
    theta: float,
    *,
    raw_windows: list[dict[str, Any]] | None = None,
    margin_m: float = 0.03,
    max_expand_m: float = 0.75,
    min_support_pts: int = 25,
) -> tuple[list[VerifiedWall], Polygon, list[str]]:
    """Expand misaligned outer perimeter walls outward so verified indoor furniture stays inside the room.

    Guards against false expansion by requiring:
      1. Only outer boundary walls of `interior_poly` (never interior room-dividing partitions) may expand.
      2. A non-wall-art indoor object protrudes past the wall by `0.015..max_expand_m` meters AND real
         fused RGB-D points (`pts_m`) reach within 0.18 m of the object's protruding outer edge.
      3. Adjacent perpendicular wall endpoints extend cleanly to the new corner while preserving exact
         world coordinates of any existing doors/windows (`opening_t0/t1`).
      4. If an expanded wall carries a heuristic `window` opening not backed by `raw_windows`, clear it
         (since a misplaced wall cutting inside the room falsely triggers exterior-depth window heuristics).
    """
    if not walls or not objects or interior_poly.is_empty:
        return walls, interior_poly, []

    wall_art_cats = {
        "poster", "painting", "picture", "picture frame", "sign",
        "whiteboard", "board", "mirror", "clock", "tv",
    }
    minx, miny, maxx, maxy = [float(v) for v in interior_poly.bounds]

    # Collect Manhattan XY footprints of non-wall-art indoor objects
    obj_boxes: list[tuple[str, float, float, float, float]] = []
    for obj in objects:
        if (obj.extra or {}).get("stage5_fixture"):
            continue
        cat_l = obj.profile.category.strip().lower()
        if cat_l in wall_art_cats:
            continue
        pts_o: np.ndarray | None = None
        if map_dir is not None and obj.mesh_path:
            mp = map_dir / obj.mesh_path
            if mp.is_file():
                try:
                    m = trimesh.load(str(mp), force="mesh", process=False)
                    if isinstance(m, trimesh.Trimesh) and len(m.vertices) >= 4:
                        pts_o = world_to_manhattan(np.asarray(m.vertices, dtype=np.float64), theta)
                except Exception:
                    pts_o = None
        if pts_o is None:
            pts_o = world_to_manhattan(obj.obb.corners(), theta)
        ox0, ox1 = float(pts_o[:, 0].min()), float(pts_o[:, 0].max())
        oy0, oy1 = float(pts_o[:, 1].min()), float(pts_o[:, 1].max())
        obj_boxes.append((obj.instance_id, ox0, ox1, oy0, oy1))

    if not obj_boxes:
        return walls, interior_poly, []

    # Prepare wall-height RGB-D points for real-scan support verification
    z_floor = min(w.z_floor for w in walls)
    z_ceil = max(w.z_ceil for w in walls)
    if pts_m is not None and len(pts_m) > 0:
        wall_pts = pts_m[(pts_m[:, 2] > z_floor + 0.12) & (pts_m[:, 2] < z_ceil - 0.08)]
    else:
        wall_pts = np.zeros((0, 3), dtype=np.float64)

    # Pre-transform SpatialLM raw_windows into Manhattan XY for false-window validation
    raw_win_m: list[np.ndarray] = []
    if raw_windows is not None:
        for w_item in raw_windows:
            pos = w_item.get("position")
            if pos and len(pos) >= 3:
                pm = world_to_manhattan(np.array([[float(pos[0]), float(pos[1]), float(pos[2])]]), theta)[0]
                raw_win_m.append(pm[:2])

    # Clone walls so caller's input list is never mutated in-place
    new_walls: list[VerifiedWall] = [
        VerifiedWall(
            wall_id=w.wall_id,
            a_m=np.asarray(w.a_m, dtype=np.float64).copy(),
            b_m=np.asarray(w.b_m, dtype=np.float64).copy(),
            z_floor=w.z_floor,
            z_ceil=w.z_ceil,
            thickness=w.thickness,
            support_pts=w.support_pts,
            coverage=w.coverage,
            is_interior=w.is_interior,
            inward_n_m=tuple(w.inward_n_m),
            opening_type=w.opening_type,
            opening_t0=w.opening_t0,
            opening_t1=w.opening_t1,
            opening_z0=w.opening_z0,
            opening_z1=w.opening_z1,
        )
        for w in walls
    ]

    new_poly = interior_poly
    expanded_ids: list[str] = []

    for idx, w in enumerate(new_walls):
        in_n = np.asarray(w.inward_n_m, dtype=np.float64)
        is_v = abs(w.b_m[0] - w.a_m[0]) < abs(w.b_m[1] - w.a_m[1])
        is_h = not is_v

        side: str | None = None
        if is_v and in_n[0] > 0.5 and abs(0.5 * (w.a_m[0] + w.b_m[0]) - minx) < 0.08:
            side = "left"
        elif is_v and in_n[0] < -0.5 and abs(0.5 * (w.a_m[0] + w.b_m[0]) - maxx) < 0.08:
            side = "right"
        elif is_h and in_n[1] > 0.5 and abs(0.5 * (w.a_m[1] + w.b_m[1]) - miny) < 0.08:
            side = "bottom"
        elif is_h and in_n[1] < -0.5 and abs(0.5 * (w.a_m[1] + w.b_m[1]) - maxy) < 0.08:
            side = "top"
        if side is None:
            continue

        old_a = w.a_m.copy()
        old_b = w.b_m.copy()
        wx0, wx1 = min(old_a[0], old_b[0]), max(old_a[0], old_b[0])
        wy0, wy1 = min(old_a[1], old_b[1]), max(old_a[1], old_b[1])

        target_coord: float | None = None
        if side == "left":
            cur_x = 0.5 * (old_a[0] + old_b[0])
            best_x = cur_x
            for _iid, ox0, ox1, oy0, oy1 in obj_boxes:
                if oy1 < wy0 - 0.15 or oy0 > wy1 + 0.15:
                    continue
                # Object must overlap/border the room wall (not a distant outlier outside the room)
                if ox1 < cur_x - 0.25:
                    continue
                protrude = cur_x - ox0
                if 0.015 < protrude <= max_expand_m:
                    if len(wall_pts) > 0:
                        sup = wall_pts[
                            (wall_pts[:, 1] >= oy0 - 0.25)
                            & (wall_pts[:, 1] <= oy1 + 0.25)
                            & (wall_pts[:, 0] >= ox0 - 0.20)
                            & (wall_pts[:, 0] <= cur_x - 0.01)
                        ]
                        if len(sup) < min_support_pts or float(sup[:, 0].min()) > ox0 + 0.18:
                            continue
                    best_x = min(best_x, ox0 - margin_m)
            if best_x < cur_x - 0.01:
                target_coord = best_x
        elif side == "right":
            cur_x = 0.5 * (old_a[0] + old_b[0])
            best_x = cur_x
            for _iid, ox0, ox1, oy0, oy1 in obj_boxes:
                if oy1 < wy0 - 0.15 or oy0 > wy1 + 0.15:
                    continue
                if ox0 > cur_x + 0.25:
                    continue
                protrude = ox1 - cur_x
                if 0.015 < protrude <= max_expand_m:
                    if len(wall_pts) > 0:
                        sup = wall_pts[
                            (wall_pts[:, 1] >= oy0 - 0.25)
                            & (wall_pts[:, 1] <= oy1 + 0.25)
                            & (wall_pts[:, 0] >= cur_x + 0.01)
                            & (wall_pts[:, 0] <= ox1 + 0.20)
                        ]
                        if len(sup) < min_support_pts or float(sup[:, 0].max()) < ox1 - 0.18:
                            continue
                    best_x = max(best_x, ox1 + margin_m)
            if best_x > cur_x + 0.01:
                target_coord = best_x
        elif side == "bottom":
            cur_y = 0.5 * (old_a[1] + old_b[1])
            best_y = cur_y
            for _iid, ox0, ox1, oy0, oy1 in obj_boxes:
                if ox1 < wx0 - 0.15 or ox0 > wx1 + 0.15:
                    continue
                if oy1 < cur_y - 0.25:
                    continue
                protrude = cur_y - oy0
                if 0.015 < protrude <= max_expand_m:
                    if len(wall_pts) > 0:
                        sup = wall_pts[
                            (wall_pts[:, 0] >= ox0 - 0.25)
                            & (wall_pts[:, 0] <= ox1 + 0.25)
                            & (wall_pts[:, 1] >= oy0 - 0.20)
                            & (wall_pts[:, 1] <= cur_y - 0.01)
                        ]
                        if len(sup) < min_support_pts or float(sup[:, 1].min()) > oy0 + 0.18:
                            continue
                    best_y = min(best_y, oy0 - margin_m)
            if best_y < cur_y - 0.01:
                target_coord = best_y
        elif side == "top":
            cur_y = 0.5 * (old_a[1] + old_b[1])
            best_y = cur_y
            for _iid, ox0, ox1, oy0, oy1 in obj_boxes:
                if ox1 < wx0 - 0.15 or ox0 > wx1 + 0.15:
                    continue
                if oy0 > cur_y + 0.25:
                    continue
                protrude = oy1 - cur_y
                if 0.015 < protrude <= max_expand_m:
                    if len(wall_pts) > 0:
                        sup = wall_pts[
                            (wall_pts[:, 0] >= ox0 - 0.25)
                            & (wall_pts[:, 0] <= ox1 + 0.25)
                            & (wall_pts[:, 1] >= cur_y + 0.01)
                            & (wall_pts[:, 1] <= oy1 + 0.20)
                        ]
                        if len(sup) < min_support_pts or float(sup[:, 1].max()) < oy1 - 0.18:
                            continue
                    best_y = max(best_y, oy1 + margin_m)
            if best_y > cur_y + 0.01:
                target_coord = best_y

        if target_coord is None:
            continue

        # Shift wall outward and sweep interior_poly cleanly
        axis_idx = 0 if side in {"left", "right"} else 1
        old_coord = float(0.5 * (old_a[axis_idx] + old_b[axis_idx]))
        w.a_m[axis_idx] = target_coord
        w.b_m[axis_idx] = target_coord

        if axis_idx == 0:
            sweep = shapely_box(min(old_coord, target_coord), wy0, max(old_coord, target_coord), wy1)
        else:
            sweep = shapely_box(wx0, min(old_coord, target_coord), wx1, max(old_coord, target_coord))
        merged_poly = unary_union([new_poly, sweep])
        if merged_poly.geom_type == "Polygon" and not merged_poly.is_empty:
            new_poly = merged_poly.simplify(0.005, preserve_topology=True)

        # Extend adjacent perpendicular walls & preserve exact world coordinates of their doors/windows
        for j, nw in enumerate(new_walls):
            if j == idx:
                continue
            nw_is_v = abs(nw.b_m[0] - nw.a_m[0]) < abs(nw.b_m[1] - nw.a_m[1])
            if nw_is_v == is_v:
                continue

            old_nw_a = nw.a_m.copy()
            old_nw_b = nw.b_m.copy()
            touched = False
            for corner in (old_a, old_b):
                if float(np.linalg.norm(nw.a_m - corner)) < 0.12:
                    nw.a_m[axis_idx] = target_coord
                    touched = True
                if float(np.linalg.norm(nw.b_m - corner)) < 0.12:
                    nw.b_m[axis_idx] = target_coord
                    touched = True

            if touched and nw.opening_type is not None:
                old_ab = old_nw_b - old_nw_a
                old_L = float(np.linalg.norm(old_ab))
                new_ab = nw.b_m - nw.a_m
                new_L = float(np.linalg.norm(new_ab))
                if old_L > 1e-4 and new_L > 1e-4:
                    u_old = old_ab / old_L
                    u_new = new_ab / new_L
                    p0_m = old_nw_a + u_old * nw.opening_t0
                    p1_m = old_nw_a + u_old * nw.opening_t1
                    nt0 = float(np.dot(p0_m - nw.a_m, u_new))
                    nt1 = float(np.dot(p1_m - nw.a_m, u_new))
                    t_lo, t_hi = min(nt0, nt1), max(nt0, nt1)
                    nw.opening_t0 = float(np.clip(t_lo, 0.06, max(0.08, new_L - 0.12)))
                    nw.opening_t1 = float(np.clip(t_hi, nw.opening_t0 + 0.05, max(nw.opening_t0 + 0.06, new_L - 0.06)))

        # False-window guard: clear unverified heuristic window on the expanded solid wall
        if w.opening_type == "window" and raw_windows is not None:
            has_sp_win = False
            for wp in raw_win_m:
                if axis_idx == 0:
                    d_perp = min(abs(float(wp[0]) - old_coord), abs(float(wp[0]) - target_coord))
                    in_span = (wy0 - 0.30) <= float(wp[1]) <= (wy1 + 0.30)
                else:
                    d_perp = min(abs(float(wp[1]) - old_coord), abs(float(wp[1]) - target_coord))
                    in_span = (wx0 - 0.30) <= float(wp[0]) <= (wx1 + 0.30)
                if d_perp <= 0.55 and in_span:
                    has_sp_win = True
                    break
            if not has_sp_win:
                w.opening_type = None
                w.opening_t0 = 0.0
                w.opening_t1 = 0.0
                w.opening_z0 = 0.0
                w.opening_z1 = 0.0

        expanded_ids.append(w.wall_id)

    return new_walls, new_poly, expanded_ids


def _mount_wall_art_proud_of_walls(
    objects: list[ObjectInstance],
    map_out_dir: Path,
    walls: list[VerifiedWall],
    theta: float,
    *,
    proud_clearance_m: float = 0.012,
    max_wall_dist_m: float = 0.28,
) -> int:
    """Ensure flat wall-mounted posters/signs/paintings sit cleanly proud of inner wall surfaces.

    Eliminates wall burial and z-fighting when a poster's measured 3D depth sits flush or slightly
    behind the snapped parametric wall surface.
    """
    from scenedex.pipeline.uv_texturing import compress_glb_images_to_jpeg

    if not walls:
        return 0
    wall_art_cats = {
        "poster", "painting", "picture", "picture frame", "sign",
        "whiteboard", "board", "mirror", "clock", "tv",
    }
    adjusted = 0
    for obj in objects:
        if (obj.extra or {}).get("stage5_fixture"):
            continue
        cat_l = obj.profile.category.strip().lower()
        if cat_l not in wall_art_cats or not obj.mesh_path:
            continue
        mp = map_out_dir / obj.mesh_path
        if not mp.is_file():
            continue

        ctr_m = world_to_manhattan(obj.obb.center_array()[None, :], theta)[0]
        best_wall: VerifiedWall | None = None
        best_abs_d = max_wall_dist_m
        for w in walls:
            in_n = np.asarray(w.inward_n_m, dtype=np.float64)
            if float(np.linalg.norm(in_n)) < 0.5:
                continue
            ab = w.b_m - w.a_m
            L = float(np.linalg.norm(ab))
            if L < 0.10:
                continue
            u = ab / L
            rel = ctr_m[:2] - w.a_m
            t_proj = float(np.dot(rel, u))
            if t_proj < -0.20 or t_proj > L + 0.20:
                continue
            d_in = float(np.dot(rel, in_n))
            if abs(d_in) < best_abs_d:
                best_abs_d = abs(d_in)
                best_wall = w

        if best_wall is None:
            continue

        in_n_m = np.asarray(best_wall.inward_n_m, dtype=np.float64)
        in_n_m /= max(float(np.linalg.norm(in_n_m)), 1e-8)

        try:
            loaded = trimesh.load(str(mp), force="mesh", process=False)
            if not isinstance(loaded, trimesh.Trimesh) or len(loaded.vertices) == 0:
                continue
            vm = world_to_manhattan(np.asarray(loaded.vertices, dtype=np.float64), theta)
            d_verts = (vm[:, :2] - best_wall.a_m[None, :]) @ in_n_m
            min_d = float(np.min(d_verts))
            if min_d >= proud_clearance_m:
                continue
            delta_in = proud_clearance_m - min_d
            shift_m = np.array([[delta_in * in_n_m[0], delta_in * in_n_m[1], 0.0]], dtype=np.float64)
            shift_w = manhattan_to_world(shift_m, theta)[0]
            loaded.apply_translation(shift_w)
            loaded.export(str(mp))
            try:
                compress_glb_images_to_jpeg(mp, quality=93)
            except Exception:
                pass
            c_old = obj.obb.center_array()
            c_new = c_old + shift_w
            obj.obb.center = (float(c_new[0]), float(c_new[1]), float(c_new[2]))
            adjusted += 1
        except Exception as exc:
            print(f"[stage5] Warning: wall-art mounting failed for {obj.instance_id}: {exc}", flush=True)

    return adjusted


def _ground_and_declip_objects_in_shell(
    objects: list[ObjectInstance],
    map_out_dir: Path,
    walls: list[VerifiedWall],
    z_floor: float,
    theta: float,
    *,
    wall_clearance_m: float = 0.008,
    max_wall_push_m: float = 0.16,
) -> int:
    """Physically ground floor-standing objects to `z_floor` and pull freestanding items out of wall slabs.

    - Floor grounding: shifts objects resting near `z_floor` (`[-0.14m, +0.12m]`) flush onto the floor
      while strictly preserving wall-mounted / countertop / hanging fixtures (e.g. wall-hung vanities,
      sinks, towels, paper towels, posters).
    - Wall de-clipping: gently shifts freestanding floor objects (e.g. trash cans, toilet brushes,
      baskets, toilets, chairs) inward along a wall's inward normal if they penetrate past the inner
      wall face, preventing walls from slicing through objects in 3D view.
    """
    from scenedex.pipeline.uv_texturing import compress_glb_images_to_jpeg

    non_floor_cats = {
        "poster", "painting", "picture", "picture frame", "sign", "whiteboard",
        "board", "mirror", "clock", "tv", "television", "monitor", "screen",
        "paper towel", "towel", "sink", "faucet", "pillow", "cushion", "blanket",
        "curtain", "blinds", "light", "ceiling light", "chandelier", "sconce",
    }
    embedded_wall_cats = {
        "bathtub", "bathroom vanity", "vanity", "cabinet", "kitchen cabinet",
        "wardrobe", "radiator", "countertop", "counter", "shelf", "bookshelf",
        "washer", "washing machine", "dishwasher", "oven", "refrigerator",
    }
    wide_floor_standing_cats = {
        "tv stand", "sofa", "couch", "chair", "dining chair", "armchair", "office chair",
        "stool", "footstool", "ottoman", "table", "coffee table", "dining table", "desk",
        "refrigerator", "washer", "washing machine", "dishwasher", "bathtub", "toilet",
        "wardrobe", "dresser", "nightstand", "sideboard",
    }
    wall_mounted_keywords = ("wall", "upper", "hanging", "suspended", "floating", "vanity", "吊柜", "壁挂", "壁柜")
    adjusted = 0
    for obj in objects:
        ex = obj.extra or {}
        if ex.get("stage5_fixture") or not obj.mesh_path:
            continue
        cat_l = obj.profile.category.strip().lower()
        if cat_l in non_floor_cats:
            continue
        mp = map_out_dir / obj.mesh_path
        if not mp.is_file():
            continue

        try:
            loaded = trimesh.load(str(mp), force="mesh", process=False)
            if not isinstance(loaded, trimesh.Trimesh) or len(loaded.vertices) == 0:
                continue
            verts_w = np.asarray(loaded.vertices, dtype=np.float64)
            z_min = float(verts_w[:, 2].min())
            dz = 0.0
            # Ground to floor when within realistic floor-contact band.
            # Explicitly floor-standing furniture & base cabinets get a wider [-0.24m, +0.28m] band
            # while strictly preserving wall-hung vanities, upper wall cabinets, and mid-height ovens!
            ap_mtype = str(((ex.get("amodal_prior") or {}).get("mounting_type")) or "").strip().lower()
            fg_l = (obj.profile.fine_grained_name or "").strip().lower()
            is_wall_hung_hint = (ap_mtype == "wall_mounted") or any(k in fg_l or k in cat_l for k in wall_mounted_keywords)
            is_floor_base_cab = ("cabinet" in cat_l) and (not is_wall_hung_hint)
            use_wide_band = (cat_l in wide_floor_standing_cats) or is_floor_base_cab
            lo_tol = 0.24 if use_wide_band else 0.14
            hi_tol = 0.28 if use_wide_band else 0.12
            if (z_floor - lo_tol) <= z_min <= (z_floor + hi_tol) and abs(z_floor - z_min) > 0.004:
                dz = float(z_floor - z_min)

            shift_m_xy = np.zeros(2, dtype=np.float64)
            allow_wall_push = (cat_l not in embedded_wall_cats) and (not bool(ex.get("amodal_completed", False)))
            if allow_wall_push and walls:
                vm = world_to_manhattan(verts_w, theta)
                for w in walls:
                    in_n = np.asarray(w.inward_n_m, dtype=np.float64)
                    if float(np.linalg.norm(in_n)) < 0.5:
                        continue
                    in_n = in_n / float(np.linalg.norm(in_n))
                    ab = w.b_m - w.a_m
                    L = float(np.linalg.norm(ab))
                    if L < 0.15:
                        continue
                    u = ab / L
                    rel = (vm[:, :2] + shift_m_xy[None, :]) - w.a_m[None, :]
                    t_vals = rel @ u
                    if float(t_vals.max()) < -0.04 or float(t_vals.min()) > L + 0.04:
                        continue
                    d_vals = rel @ in_n
                    min_d = float(d_vals.min())
                    max_d = float(d_vals.max())
                    # Only de-clip if object is genuinely on the room interior side and pokes into wall slab
                    if max_d > 0.02 and (-max_wall_push_m - 0.04) <= min_d < wall_clearance_m:
                        push = min(max_wall_push_m, wall_clearance_m - min_d)
                        shift_m_xy += push * in_n

            if abs(dz) <= 1e-4 and float(np.linalg.norm(shift_m_xy)) <= 1e-4:
                continue

            shift_w_xy = manhattan_to_world(
                np.array([[shift_m_xy[0], shift_m_xy[1], 0.0]], dtype=np.float64), theta
            )[0]
            shift_w = np.array([shift_w_xy[0], shift_w_xy[1], dz], dtype=np.float64)
            loaded.apply_translation(shift_w)
            loaded.export(str(mp))
            if ex.get("hd_uv_textured"):
                try:
                    compress_glb_images_to_jpeg(mp, quality=93)
                except Exception:
                    pass
            c_old = obj.obb.center_array()
            c_new = c_old + shift_w
            obj.obb.center = (float(c_new[0]), float(c_new[1]), float(c_new[2]))
            T_raw = ex.get("T_world_obj_m")
            if isinstance(T_raw, list) and len(T_raw) == 4:
                T_arr = np.asarray(T_raw, dtype=np.float64)
                if T_arr.shape == (4, 4):
                    T_arr[:3, 3] += shift_w
                    obj.extra = dict(ex)
                    obj.extra["T_world_obj_m"] = T_arr.tolist()
            adjusted += 1
        except Exception as exc:
            print(f"[stage5] Warning: floor/wall grounding failed for {obj.instance_id}: {exc}", flush=True)

    return adjusted


@dataclass
class ArchitecturalShell:
    """Stage 1 architectural shell (SpatialLM 1.1 + Manhattan wall snapping).

    Passed to Stage 3 (Qwen4 spatial layout reasoning) and Stage 4 (amodal reconstruction & wall
    containment), then reused directly by Stage 5 final scene export with zero redundant inference.
    """

    theta: float
    walls: list[VerifiedWall]
    interior_poly: Polygon
    z_floor: float
    z_ceil: float
    structures: list[StructurePlane]
    arch_data: dict[str, Any]
    obj_data: dict[str, Any]
    scene_type: str = "indoor"

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact Manhattan-frame architectural summary for VLM spatial reasoning & Stage 4 priors."""
        minx, miny, maxx, maxy = self.interior_poly.bounds
        wall_rows: list[dict[str, Any]] = []
        for w in self.walls:
            is_h = abs(w.b_m[0] - w.a_m[0]) >= abs(w.b_m[1] - w.a_m[1])
            length = float(np.linalg.norm(w.b_m - w.a_m))
            wall_rows.append(
                {
                    "wall_id": w.wall_id,
                    "orientation": "horizontal_X" if is_h else "vertical_Y",
                    "a_xy_m": [round(float(w.a_m[0]), 3), round(float(w.a_m[1]), 3)],
                    "b_xy_m": [round(float(w.b_m[0]), 3), round(float(w.b_m[1]), 3)],
                    "length_m": round(length, 2),
                    "inward_normal_xy": [round(float(w.inward_n_m[0]), 2), round(float(w.inward_n_m[1]), 2)],
                    "opening_type": w.opening_type,
                    "opening_width_m": round(float(w.opening_t1 - w.opening_t0), 2) if w.opening_type else 0.0,
                }
            )
        return {
            "scene_type": self.scene_type,
            "manhattan_yaw_rad": round(float(self.theta), 5),
            "manhattan_yaw_deg": round(math.degrees(self.theta), 2),
            "room_area_m2": round(float(self.interior_poly.area), 2),
            "room_bounds_xy_m": [round(float(minx), 3), round(float(maxx), 3), round(float(miny), 3), round(float(maxy), 3)],
            "z_floor_m": round(float(self.z_floor), 3),
            "z_ceil_m": round(float(self.z_ceil), 3),
            "ceiling_height_m": round(float(self.z_ceil - self.z_floor), 3),
            "walls": wall_rows,
        }


def extract_architectural_shell(
    *,
    pts: np.ndarray,
    cols: np.ndarray,
    cam_xyz: np.ndarray,
    cache_dir: Path,
    spatiallm_dir: Path = Path("playground/Pretrained/SpatialLM1.1-Llama-1B"),
    scene_type: str = "indoor",
    force_spatiallm: bool = False,
    fallback_objects: list[ObjectInstance] | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
    progress_pct: int = 18,
) -> ArchitecturalShell:
    """Stage 1: Extract verified orthogonal walls, floor, ceiling, doors & windows before Stage 2–4."""
    import gc
    import torch
    from scenedex.pipeline.spatiallm_runner import estimate_manhattan_yaw, run_spatiallm_inference

    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    is_indoor = (scene_type or "indoor").strip().lower() == "indoor"

    arch_cache = cache_dir / "spatiallm_arch.json"
    obj_cache = cache_dir / "spatiallm_obj.json"
    arch_data: dict[str, Any] = {"walls": [], "doors": [], "windows": [], "manhattan_yaw_rad": 0.0}
    obj_data: dict[str, Any] = {"bboxes": []}

    if is_indoor and len(pts) >= 500 and spatiallm_dir.is_dir():
        if progress_cb:
            progress_cb("stage1_shell", progress_pct, "Stage 1：SpatialLM 1.1 正在解析室内墙体、地板与门窗建筑骨架...")
        if not force_spatiallm and arch_cache.is_file():
            arch_data = json.loads(arch_cache.read_text(encoding="utf-8"))
            if obj_cache.is_file():
                obj_data = json.loads(obj_cache.read_text(encoding="utf-8"))
            theta = float(arch_data.get("manhattan_yaw_rad", 0.0))
        else:
            theta = estimate_manhattan_yaw(pts.astype(np.float32))
            res_arch = None
            for attempt_seed, attempt_temp, attempt_type in (
                (42, 0.6, "arch"),
                (7, 0.6, "all"),
                (123, 0.75, "arch"),
            ):
                cand = run_spatiallm_inference(
                    pts.astype(np.float32),
                    cols.astype(np.uint8),
                    model_dir=spatiallm_dir,
                    manhattan_yaw_rad=theta,
                    detect_type=attempt_type,
                    seed=attempt_seed,
                    temperature=attempt_temp,
                )
                valid_w = [
                    w for w in cand.walls
                    if math.hypot(w["bx"] - w["ax"], w["by"] - w["ay"]) >= 0.25
                ]
                print(
                    f"[stage5a] SpatialLM arch attempt (type={attempt_type}, seed={attempt_seed}, T={attempt_temp}): "
                    f"raw_walls={len(cand.walls)}, valid_walls={len(valid_w)}, doors={len(cand.doors)}, wins={len(cand.windows)}",
                    flush=True,
                )
                res_arch = cand
                if 4 <= len(valid_w) <= 36 and len(cand.walls) <= 50:
                    break
            assert res_arch is not None
            cats = [
                "bed", "desk", "nightstand", "dresser",
                "sofa", "coffee_table", "dining_table", "tv_cabinet", "wall_cabinet",
                "cupboard", "sideboard", "wardrobe", "washing_machine", "gas_stove",
                "sink", "range_hood", "curtain", "chair", "stool",
            ]
            res_obj = run_spatiallm_inference(
                pts.astype(np.float32),
                cols.astype(np.uint8),
                model_dir=spatiallm_dir,
                manhattan_yaw_rad=theta,
                detect_type="object",
                categories=cats,
                seed=42,
                temperature=0.5,
            )
            arch_data = {
                "manhattan_yaw_rad": theta,
                "walls": res_arch.walls,
                "doors": res_arch.doors,
                "windows": res_arch.windows,
                "world_language": res_arch.world_language,
            }
            obj_data = {
                "manhattan_yaw_rad": theta,
                "bboxes": res_obj.bboxes,
                "world_language": res_obj.world_language,
            }
            arch_cache.write_text(json.dumps(arch_data, indent=2), encoding="utf-8")
            obj_cache.write_text(json.dumps(obj_data, indent=2), encoding="utf-8")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
    else:
        theta = estimate_manhattan_yaw(pts.astype(np.float32)) if len(pts) >= 500 else 0.0

    pts_m = world_to_manhattan(pts.astype(np.float64), theta) if len(pts) > 0 else np.zeros((0, 3), dtype=np.float64)
    cam_m = world_to_manhattan(cam_xyz.astype(np.float64), theta)[:, :2] if len(cam_xyz) > 0 else None

    if is_indoor and len(pts_m) >= 200:
        walls, interior_poly, z_floor, z_ceil = _snap_walls_orthogonal_manhattan(
            arch_data.get("walls") or [],
            pts_m,
            theta,
            cam_xy_m=cam_m,
            raw_doors=arch_data.get("doors"),
            raw_windows=arch_data.get("windows"),
        )
        structures = build_structure_planes(walls, interior_poly, z_floor, z_ceil, theta)
    else:
        walls = []
        if len(pts_m) >= 20:
            x0, y0 = np.percentile(pts_m[:, :2], 2.0, axis=0)
            x1, y1 = np.percentile(pts_m[:, :2], 98.0, axis=0)
            z_floor = float(np.percentile(pts_m[:, 2], 2.0))
            z_ceil = float(np.percentile(pts_m[:, 2], 98.0))
        elif fallback_objects:
            all_c = np.vstack([o.obb.corners() for o in fallback_objects])
            all_cm = world_to_manhattan(all_c, theta)
            x0, y0, z_floor = [float(v) for v in all_cm.min(axis=0) - np.array([0.25, 0.25, 0.0])]
            x1, y1, z_ceil = [float(v) for v in all_cm.max(axis=0) + np.array([0.25, 0.25, 0.2])]
        else:
            x0, y0, x1, y1, z_floor, z_ceil = -1.5, -1.5, 1.5, 1.5, 0.0, 1.8
        interior_poly = shapely_box(float(x0), float(y0), float(x1), float(y1))
        ring_m = np.asarray(interior_poly.exterior.coords[:-1], dtype=np.float64)
        floor_w = manhattan_to_world(np.column_stack([ring_m, np.full(len(ring_m), z_floor)]), theta)
        structures = [
            StructurePlane(
                plane_id="floor_00",
                label="floor",
                normal=(0.0, 0.0, 1.0),
                offset=-float(z_floor),
                polygon_3d=[(float(p[0]), float(p[1]), float(p[2])) for p in floor_w],
            )
        ]

    return ArchitecturalShell(
        theta=float(theta),
        walls=walls,
        interior_poly=interior_poly,
        z_floor=float(z_floor),
        z_ceil=float(z_ceil),
        structures=structures,
        arch_data=arch_data,
        obj_data=obj_data,
        scene_type=scene_type,
    )


def run_stage5_pipeline(
    *,
    stage2_map_path: Path,
    stage4_map_dir: Path,
    pts: np.ndarray,
    cols: np.ndarray,
    cam_xyz: np.ndarray,
    out_dir: Path,
    spatiallm_dir: Path = Path("playground/Pretrained/SpatialLM1.1-Llama-1B"),
    scene_type: str = "indoor",
    stage4_inputs_dir: Path | None = None,
    source_video: Path | None = None,
    preview_grid: Path | None = None,
    fused_ply_path: Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
    spatiallm_tile_size_m: float = 28.0,
    spatiallm_tile_overlap_m: float = 5.0,
    force_spatiallm: bool = False,
    precomputed_shell: ArchitecturalShell | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Unified Stage 5 architectural shell + built-in fixtures + HD GLB + CAD blueprint runner.

    Shared identically by ARKitScenes, TUM RGB-D, and smartphone video pipelines (ZERO TSDF mesh).
    When `precomputed_shell` from Stage 1 is provided, SpatialLM 1.1 inference is reused directly.
    """
    t0 = time.perf_counter()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    map_out_dir = out_dir / "scene_map"
    map_out_dir.mkdir(parents=True, exist_ok=True)

    # Save / copy fused RGB-D point cloud for reference & Stage 5 reproducibility
    ply_dst = out_dir / "room_rgbd_fused.ply"
    if fused_ply_path is not None and fused_ply_path.is_file():
        if fused_ply_path.resolve() != ply_dst.resolve():
            shutil.copy2(fused_ply_path, ply_dst)
    elif not ply_dst.is_file() and len(pts) > 0:
        rgba = np.full((len(pts), 4), 255, dtype=np.uint8)
        rgba[:, :3] = cols
        trimesh.PointCloud(vertices=pts, colors=rgba).export(str(ply_dst))

    if source_video is not None and source_video.is_file():
        dst_vid = out_dir / "source_video.mp4"
        if source_video.resolve() != dst_vid.resolve():
            shutil.copy2(source_video, dst_vid)
    if preview_grid is not None and preview_grid.is_file():
        dst_prev = out_dir / "preview_grid.jpg"
        if preview_grid.resolve() != dst_prev.resolve():
            shutil.copy2(preview_grid, dst_prev)

    stage4_map = SceneMap.load(stage4_map_dir)
    is_indoor = (scene_type or "indoor").strip().lower() == "indoor"

    # 1. Architectural Shell: reuse Stage 1 shell when provided, else run SpatialLM 1.1 here
    if precomputed_shell is not None:
        shell = precomputed_shell
        # Persist SpatialLM caches into final out_dir for full reproducibility
        if shell.arch_data and not (out_dir / "spatiallm_arch.json").is_file():
            (out_dir / "spatiallm_arch.json").write_text(json.dumps(shell.arch_data, indent=2), encoding="utf-8")
        if shell.obj_data and not (out_dir / "spatiallm_obj.json").is_file():
            (out_dir / "spatiallm_obj.json").write_text(json.dumps(shell.obj_data, indent=2), encoding="utf-8")
    else:
        shell = extract_architectural_shell(
            pts=pts,
            cols=cols,
            cam_xyz=cam_xyz,
            cache_dir=out_dir,
            spatiallm_dir=spatiallm_dir,
            scene_type=scene_type,
            force_spatiallm=force_spatiallm,
            fallback_objects=stage4_map.objects,
            progress_cb=progress_cb,
            progress_pct=88,
        )

    theta = shell.theta
    walls = shell.walls
    interior_poly = shell.interior_poly
    z_floor = shell.z_floor
    z_ceil = shell.z_ceil
    structures = shell.structures
    obj_data = shell.obj_data
    pts_m = world_to_manhattan(pts.astype(np.float64), theta) if len(pts) > 0 else np.zeros((0, 3), dtype=np.float64)

    # 1b. Guard against misaligned outer walls cutting indoor furniture outside the room
    if is_indoor and walls and stage4_map.objects:
        walls, interior_poly, expanded_wall_ids = expand_walls_to_contain_objects(
            walls,
            interior_poly,
            stage4_map.objects,
            stage4_map_dir,
            pts_m,
            theta,
            raw_windows=(shell.arch_data or {}).get("windows", []),
        )
        if expanded_wall_ids:
            structures = build_structure_planes(walls, interior_poly, z_floor, z_ceil, theta)
            print(
                f"[stage5] Expanded outer wall(s) {expanded_wall_ids} to contain indoor furniture "
                f"(room_area={interior_poly.area:.2f} m^2).",
                flush=True,
            )

    # 2. Copy Stage 4+3 verified SceneMap assets cleanly & recover Stage 5 architectural fixtures
    out_assets_dir = map_out_dir / "assets"
    out_assets_dir.mkdir(parents=True, exist_ok=True)
    for sub_name in ("objects", "thumbs", "crops"):
        src_sub = stage4_map_dir / "assets" / sub_name
        dst_sub = out_assets_dir / sub_name
        if src_sub.is_dir():
            if dst_sub.is_symlink():
                dst_sub.unlink()
            dst_sub.mkdir(parents=True, exist_ok=True)
            for fp in src_sub.iterdir():
                if fp.is_file():
                    dst_fp = dst_sub / fp.name
                    if dst_fp.is_symlink():
                        dst_fp.unlink()
                    if dst_fp.exists() and fp.resolve() == dst_fp.resolve():
                        continue
                    shutil.copy2(fp, dst_fp)

    recovered_fixtures: list[ObjectInstance] = []
    if is_indoor and walls and stage2_map_path.is_file():
        struct_assets_dir = out_assets_dir / "structures"
        adapt_min_views = max(3, min(8, len(cam_xyz) // 12)) if len(cam_xyz) > 0 else 4
        adapt_min_pts = 1200 if len(cam_xyz) < 70 else 3000
        recovered_fixtures, _ = extract_builtin_elevations_and_fixtures(
            stage2_map_path,
            stage4_map,
            pts_m,
            cols,
            walls,
            interior_poly,
            z_floor,
            theta,
            struct_assets_dir,
            min_views=adapt_min_views,
            min_pts=adapt_min_pts,
            stage4_qa_report=stage4_map_dir.parent / "qa_report.json",
            spatiallm_bboxes=(obj_data or {}).get("bboxes") if isinstance(obj_data, dict) else None,
        )

    # 3. Assemble unified Stage 5 SceneMap (mount wall-art proud & ground/de-clip floor-standing objects!)
    unified_map = stage4_map.model_copy(deep=True)
    if walls:
        n_mounted = _mount_wall_art_proud_of_walls(unified_map.objects, map_out_dir, walls, theta)
        if n_mounted > 0:
            print(f"[stage5] Mounted {n_mounted} wall-art objects cleanly proud of interior wall surfaces.", flush=True)
        n_grounded = _ground_and_declip_objects_in_shell(unified_map.objects, map_out_dir, walls, z_floor, theta)
        if n_grounded > 0:
            print(f"[stage5] Grounded/de-clipped {n_grounded} floor-standing objects cleanly inside room shell.", flush=True)
    unified_map.objects = list(unified_map.objects) + recovered_fixtures
    unified_map.structures = structures

    # 4. Export self-contained HD multi-view real photos for Web Studio HD inspection (Stage 4 + recovered Stage 5 desks/fixtures)
    resolved_s4_inputs = stage4_inputs_dir or (stage4_map_dir.parent / "inputs")
    hd_views_exported = export_portable_hd_object_views(
        unified_map.objects,
        resolved_s4_inputs,
        map_out_dir,
        max_views_per_object=6,
    )
    unified_map.ground_lines = extract_ground_polylines(
        walls, interior_poly, unified_map.objects, z_floor, theta, cam_xyz=cam_xyz if len(cam_xyz) > 0 else None
    )
    geom_dir = map_out_dir / "geometry"
    geom_dir.mkdir(parents=True, exist_ok=True)
    pcd_link = geom_dir / "room_rgbd_fused.ply"
    if ply_dst.is_file() and not pcd_link.exists():
        shutil.copy2(ply_dst, pcd_link)
    unified_map.room_pointcloud_path = "geometry/room_rgbd_fused.ply"
    unified_map.room_mesh_path = None  # Never expose holey raw TSDF mesh

    n_hd_uv = sum(1 for o in unified_map.objects if (o.extra or {}).get("hd_uv_textured"))
    meta = dict(unified_map.metadata or {})
    meta.update(
        {
            "stage": "stage5_complete_structured_map",
            "scene_type": scene_type,
            "stage5_manhattan_yaw_deg": round(math.degrees(theta), 2),
            "stage5_floor_z_m": round(z_floor, 3),
            "stage5_ceiling_z_m": round(z_ceil, 3),
            "stage5_room_area_m2": round(float(interior_poly.area), 2),
            "stage5_num_walls": sum(1 for s in structures if s.label == "wall"),
            "stage5_num_doors": sum(1 for s in structures if s.label == "door"),
            "stage5_num_windows": sum(1 for s in structures if s.label == "window"),
            "stage5_num_builtin_fixtures": len(recovered_fixtures),
            "stage5_total_objects": len(unified_map.objects),
            "stage5_hd_uv_objects": n_hd_uv,
            "stage5_hd_photo_objects": hd_views_exported,
            "stage5_num_ground_lines": len(unified_map.ground_lines),
        }
    )
    if extra_metadata:
        meta.update(extra_metadata)
    unified_map.metadata = meta

    # 5. Export unified 3D GLB (atomic + JPEG HD textures), 2D CAD Blueprint, and 4-View 3D Overview
    if progress_cb:
        progress_cb("stage5_export", 94, "Stage 5：导出统一建筑壳体 + 高清 3D 物体模型、平面蓝图与场景图鉴...")
    glb_path = export_complete_scene_glb(
        unified_map,
        map_out_dir,
        walls,
        interior_poly,
        z_floor,
        theta,
        out_dir / "scene_stage5_complete.glb",
    )
    bp_path = render_floorplan_blueprint(
        unified_map,
        walls,
        interior_poly,
        pts_m,
        z_floor,
        theta,
        out_dir / "stage5_floorplan_blueprint.png",
    )
    ov_path = render_stage5_3d_overview(
        unified_map,
        map_out_dir,
        walls,
        interior_poly,
        z_floor,
        z_ceil,
        theta,
        out_dir / "stage5_3d_overview.jpg",
    )

    # Atomic scene_graph.json write (triggers Web Viewer SceneCatalog discovery cleanly after GLB is ready)
    tmp_sg = map_out_dir / ".scene_graph.tmp.json"
    final_sg = map_out_dir / "scene_graph.json"
    tmp_sg.write_text(
        json.dumps(unified_map.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp_sg, final_sg)
    SceneMap.load(map_out_dir)

    report = {
        "scene_id": unified_map.scene_id,
        "title": meta.get("title") or unified_map.scene_id,
        "scene_type": scene_type,
        "room_area_m2": round(float(interior_poly.area), 2),
        "floor_z_m": round(z_floor, 3),
        "ceiling_z_m": round(z_ceil, 3),
        "ceiling_height_m": round(z_ceil - z_floor, 3),
        "manhattan_yaw_deg": round(math.degrees(theta), 2),
        "walls": [
            {
                "wall_id": w.wall_id,
                "length_m": round(float(np.linalg.norm(w.b_m - w.a_m)), 2),
                "support_pts": w.support_pts,
                "coverage": round(w.coverage, 3),
                "opening_type": w.opening_type,
                "opening_width_m": round(w.opening_t1 - w.opening_t0, 2) if w.opening_type else 0.0,
            }
            for w in walls
        ],
        "recovered_builtin_fixtures": [
            {
                "instance_id": f.instance_id,
                "fine_grained_name": f.profile.fine_grained_name,
                "name_zh": (f.extra or {}).get("name_zh", ""),
                "role": (f.extra or {}).get("stage5_role", ""),
                "size_m": [round(v, 2) for v in f.obb.extent],
                "mesh_path": f.mesh_path,
            }
            for f in recovered_fixtures
        ],
        "spatiallm_large_furniture_boxes": obj_data.get("bboxes", []),
        "stage4_verified_objects": len(stage4_map.objects),
        "hd_uv_objects": n_hd_uv,
        "hd_photo_objects": hd_views_exported,
        "total_unified_objects": len(unified_map.objects),
        "ground_polylines": len(unified_map.ground_lines),
        "glb_size_mb": round(glb_path.stat().st_size / 1e6, 2),
        "outputs": {
            "scene_graph": str(final_sg),
            "complete_glb": str(glb_path),
            "blueprint_png": str(bp_path),
            "overview_3d_jpg": str(ov_path),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "stage5_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[stage5 DONE in {time.perf_counter()-t0:.1f}s] "
        f"SG={final_sg} | GLB={glb_path} ({report['glb_size_mb']:.1f} MB) | "
        f"walls={len(walls)} | objs={len(unified_map.objects)} (HD UV={n_hd_uv}, HD photos={hd_views_exported})",
        flush=True,
    )
    return report
