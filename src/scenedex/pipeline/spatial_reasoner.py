"""Stage 3a: Pre-Stage-4 Room Structure & Object Relation Spatial Reasoning (Qwen4 + Stage 5a Shell).

Runs AFTER Stage 5a (Architectural Shell) and Stage 2 (Open-Vocab 3D Clustering) and BEFORE Stage 4
(3D Mesh Generation & Metric6D Localization) so that 3D object reconstruction is guided by:
  1. Room architectural boundaries (verified walls, doors, windows, floor/ceiling, camera free-space);
  2. Depth-based foreground occlusion & image-border truncation evidence on every candidate object;
  3. Qwen4-35B-A3B-FP8 joint reasoning over an annotated 2D Manhattan floorplan + context photos to:
     - Merge split parts of the same physical object (e.g., bathtub inner basin + tiled outer apron),
     - Identify partially observed / occluded objects (`is_partial_observation`),
     - Infer complete amodal 3D extents, wall mounting, and inter-object spatial relations;
  4. Deterministic geometric grounding that clamps reasoned amodal boxes strictly inside the Stage 5a
     wall shell, grounded to `z_floor`, stopped cleanly before adjacent objects & camera walkways.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from shapely.geometry import Point as ShpPoint
import trimesh

from scenedex.datasets.base import BaseRGBDDataset
from scenedex.pipeline.instance_clustering import voxel_downsample
from scenedex.pipeline.stage3_profiler import (
    DEFAULT_QWEN4_MODEL_DIR,
    DEFAULT_QWEN4_MODEL_NAME,
    LocalQwen4Server,
    _pil_to_data_url,
    discover_qwen4_vllm_bin,
    normalize_category_label,
    parse_vlm_json,
)
from scenedex.pipeline.stage5_structure import (
    ArchitecturalShell,
    VerifiedWall,
    manhattan_box_to_obb,
    manhattan_to_world,
    world_to_manhattan,
)
from scenedex.schema import OBB3D, ObjectInstance, SceneMap


# Categories where partial/occluded observations strongly benefit from amodal completion
AMODAL_PRIORITY_CATEGORIES: frozenset[str] = frozenset(
    {
        "bathtub",
        "bed",
        "sofa",
        "couch",
        "armchair",
        "cabinet",
        "bathroom vanity",
        "vanity",
        "wardrobe",
        "dresser",
        "countertop",
        "desk",
        "table",
        "dining table",
        "coffee table",
        "bookshelf",
        "shelf",
        "sink",
        "toilet",
        "refrigerator",
        "washer",
        "washing machine",
        "dishwasher",
        "oven",
        "stove",
        "bench",
        "radiator",
        "tv",
    }
)


# ---------------------------------------------------------------------------
# 1. Depth-based Foreground Occlusion & Boundary Truncation Analysis
# ---------------------------------------------------------------------------

def compute_view_occlusion_metrics(
    mask: np.ndarray,
    depth_m: np.ndarray | None,
    *,
    occ_depth_margin_m: float = 0.12,
    border_px: int = 3,
) -> dict[str, Any]:
    """Measure both image-border clipping and depth-verified foreground occlusion on a 2D SAM 3 mask.

    A boundary pixel just outside the mask is classified as *foreground-occluded* when the measured
    RGB-D depth immediately outside the mask is closer to the camera than the adjacent mask interior
    by at least `occ_depth_margin_m` (e.g., a door edge or vanity blocking a bathtub behind it).
    """
    m = np.asarray(mask, dtype=bool)
    H, W = m.shape[:2]
    ys, xs = np.nonzero(m)
    if len(xs) < 16:
        return {
            "clipped": False,
            "clipped_sides": [],
            "occ_boundary_ratio": 0.0,
            "occ_sides": [],
            "is_partial_view": False,
        }

    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    clipped_sides: list[str] = []
    if x0 <= border_px:
        clipped_sides.append("left")
    if x1 >= W - 1 - border_px:
        clipped_sides.append("right")
    if y0 <= border_px:
        clipped_sides.append("top")
    if y1 >= H - 1 - border_px:
        clipped_sides.append("bottom")
    clipped = len(clipped_sides) > 0

    occ_ratio = 0.0
    occ_sides: list[str] = []

    if depth_m is not None and depth_m.size > 0:
        d = np.asarray(depth_m, dtype=np.float32)
        if d.shape[:2] != (H, W):
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)

        m_u8 = m.astype(np.uint8)
        outer = (cv2.dilate(m_u8, np.ones((11, 11), np.uint8), iterations=1) > 0) & (
            ~(cv2.dilate(m_u8, np.ones((3, 3), np.uint8), iterations=1) > 0)
        )
        # Exclude image-border pixels from outer ring so border clipping isn't double-counted
        outer[:border_px, :] = False
        outer[H - border_px :, :] = False
        outer[:, :border_px] = False
        outer[:, W - border_px :] = False

        oys, oxs = np.nonzero(outer)
        if len(oxs) >= 20:
            # Map each outer-ring pixel directly to its nearest valid interior mask pixel
            valid_inner = m & np.isfinite(d) & (d > 0.15) & (d < 8.0)
            if int(valid_inner.sum()) >= 20:
                _, nearest_idx = ndi.distance_transform_edt(~valid_inner, return_indices=True)
                iys = nearest_idx[0, oys, oxs]
                ixs = nearest_idx[1, oys, oxs]
                d_out = d[oys, oxs]
                d_in = d[iys, ixs]
                valid_pair = np.isfinite(d_out) & (d_out > 0.15) & (d_out < 8.0) & np.isfinite(d_in) & (d_in > 0.15)
                if int(valid_pair.sum()) >= 16:
                    vp_oys = oys[valid_pair]
                    vp_oxs = oxs[valid_pair]
                    occ_mask = d_out[valid_pair] < (d_in[valid_pair] - float(occ_depth_margin_m))
                    occ_ratio = float(np.mean(occ_mask))
                    if int(occ_mask.sum()) >= 10:
                        oc_y = vp_oys[occ_mask]
                        oc_x = vp_oxs[occ_mask]
                        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                        bw, bh = max(1.0, float(x1 - x0)), max(1.0, float(y1 - y0))
                        n_tot = max(1, int(valid_pair.sum()))
                        # Side is occluded if >= 5% of total valid boundary is foreground-occluded on that side
                        side_thresh = max(8, int(round(0.05 * n_tot)))
                        if int(np.sum(oc_x < cx - 0.15 * bw)) >= side_thresh:
                            occ_sides.append("left")
                        if int(np.sum(oc_x > cx + 0.15 * bw)) >= side_thresh:
                            occ_sides.append("right")
                        if int(np.sum(oc_y < cy - 0.15 * bh)) >= side_thresh:
                            occ_sides.append("top")
                        if int(np.sum(oc_y > cy + 0.15 * bh)) >= side_thresh:
                            occ_sides.append("bottom")

    is_partial = bool(clipped or occ_ratio >= 0.18)
    return {
        "clipped": clipped,
        "clipped_sides": clipped_sides,
        "occ_boundary_ratio": round(float(occ_ratio), 4),
        "occ_sides": occ_sides,
        "is_partial_view": is_partial,
    }


def analyze_stage2_object_occlusions(
    stage2_map: SceneMap,
    dataset: BaseRGBDDataset,
    observations: list[Any],
    *,
    max_views_per_obj: int = 8,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-object foreground occlusion & clipping stats across observing RGB-D keyframes."""
    frames_by_id = {str(f.frame_id): f for f in dataset.frames}
    obs_by_frame: dict[str, list[Any]] = {}
    for ob in observations:
        obs_by_frame.setdefault(str(ob.frame_id), []).append(ob)

    depth_cache: dict[str, np.ndarray | None] = {}

    def _get_depth(fid: str) -> np.ndarray | None:
        if fid in depth_cache:
            return depth_cache[fid]
        fr = frames_by_id.get(fid)
        if fr is None:
            depth_cache[fid] = None
            return None
        try:
            d = fr.load_depth_m(match_rgb_size=False, min_confidence=1)
        except Exception:
            d = None
        depth_cache[fid] = d
        return d

    stats: dict[str, dict[str, Any]] = {}
    for obj in stage2_map.objects:
        iid = obj.instance_id
        cat = obj.profile.category
        center = obj.obb.center_array()
        ext = obj.obb.extent_array()
        max_dist = max(0.45, float(np.linalg.norm(ext)) * 0.78)
        fids = list(dict.fromkeys(obj.observed_frame_ids or []))

        matched: list[Any] = []
        for fid in fids:
            cands = obs_by_frame.get(str(fid), [])
            best_ob = None
            best_key = None
            for ob in cands:
                dist = float(np.linalg.norm(np.asarray(ob.centroid, dtype=np.float64) - center))
                if dist > max_dist:
                    continue
                lbl_ok = 1 if (ob.label == cat or any(a == cat for a, _ in getattr(ob, "alt_labels", []))) else 0
                key = (lbl_ok, -dist, float(ob.score))
                if best_key is None or key > best_key:
                    best_key = key
                    best_ob = ob
            if best_ob is not None:
                matched.append(best_ob)

        if len(matched) > max_views_per_obj:
            pick = np.linspace(0, len(matched) - 1, max_views_per_obj, dtype=int)
            matched = [matched[i] for i in pick]

        occ_ratios: list[float] = []
        n_clipped = 0
        n_partial = 0
        occ_sides_all: set[str] = set()
        clip_sides_all: set[str] = set()
        best_frame_id = fids[0] if fids else ""
        best_xyxy: list[int] | None = None
        best_key: tuple[int, float] = (-1, -1.0)

        for ob in matched:
            d_m = _get_depth(str(ob.frame_id))
            m_stat = compute_view_occlusion_metrics(ob.mask, d_m)
            occ_ratios.append(float(m_stat["occ_boundary_ratio"]))
            if m_stat["clipped"]:
                n_clipped += 1
                clip_sides_all.update(m_stat["clipped_sides"])
            if m_stat["is_partial_view"]:
                n_partial += 1
            occ_sides_all.update(m_stat["occ_sides"])

            # Track cleanest, most complete view for VLM context image (unclipped views strictly lead)
            mask_arr = np.asarray(ob.mask, dtype=bool)
            mh, mw = mask_arr.shape[:2]
            area = int(mask_arr.sum())
            area_frac = float(area) / max(float(mh * mw), 1.0)
            tier = 1 if (not m_stat["clipped"] and area >= 400) else 0
            sc = area_frac * float(ob.score) * (1.0 - 0.6 * m_stat["occ_boundary_ratio"])
            cand_key = (tier, sc)
            if cand_key > best_key:
                best_key = cand_key
                best_frame_id = str(ob.frame_id)
                best_xyxy = [int(round(v)) for v in ob.xyxy]

        n_eval = len(matched)
        min_occ = float(min(occ_ratios)) if occ_ratios else 0.0
        mean_occ = float(np.mean(occ_ratios)) if occ_ratios else 0.0
        all_views_partial = bool(n_eval > 0 and n_partial == n_eval)
        mostly_partial = bool(n_eval > 0 and (n_partial / float(n_eval)) >= 0.65)
        stats[iid] = {
            "num_eval_views": n_eval,
            "clipped_views": n_clipped,
            "partial_views": n_partial,
            "min_fg_occ_ratio": round(min_occ, 3),
            "mean_fg_occ_ratio": round(mean_occ, 3),
            "occ_sides": sorted(occ_sides_all),
            "clipped_sides": sorted(clip_sides_all),
            "all_views_partial": all_views_partial,
            "mostly_partial": mostly_partial,
            "best_frame_id": best_frame_id,
            "best_xyxy": best_xyxy,
        }
    return stats


# ---------------------------------------------------------------------------
# 2. Manhattan Box Helpers & Annotated Floorplan Renderer for Qwen4
# ---------------------------------------------------------------------------

def _object_manhattan_aabb(
    obj: ObjectInstance,
    stage2_dir: Path,
    theta: float,
) -> tuple[float, float, float, float, float, float]:
    """Compute crisp Manhattan-frame AABB [x0, x1, y0, y1, z0, z1] from Stage 2 point cloud (or OBB)."""
    if obj.pointcloud_path:
        ply_p = stage2_dir / obj.pointcloud_path
        if ply_p.is_file():
            try:
                pc = trimesh.load(str(ply_p), process=False)
                pts = np.asarray(pc.vertices, dtype=np.float64)
                if pts.ndim == 2 and len(pts) >= 20:
                    pm = world_to_manhattan(pts, theta)
                    lo = np.percentile(pm, 1.5, axis=0)
                    hi = np.percentile(pm, 98.5, axis=0)
                    return (
                        float(lo[0]), float(hi[0]),
                        float(lo[1]), float(hi[1]),
                        float(lo[2]), float(hi[2]),
                    )
            except Exception:
                pass
    cm = world_to_manhattan(obj.obb.corners(), theta)
    lo = cm.min(axis=0)
    hi = cm.max(axis=0)
    return (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2]))


def _wall_signed_info(w: VerifiedWall) -> tuple[str, float, float, float, float]:
    """Return (orient 'H'|'V', coord, span_min, span_max, inward_sign +1|-1)."""
    is_h = abs(w.b_m[0] - w.a_m[0]) >= abs(w.b_m[1] - w.a_m[1])
    if is_h:
        coord = 0.5 * float(w.a_m[1] + w.b_m[1])
        s0, s1 = min(float(w.a_m[0]), float(w.b_m[0])), max(float(w.a_m[0]), float(w.b_m[0]))
        in_sign = 1.0 if float(w.inward_n_m[1]) >= 0.0 else -1.0
        return "H", coord, s0, s1, in_sign
    coord = 0.5 * float(w.a_m[0] + w.b_m[0])
    s0, s1 = min(float(w.a_m[1]), float(w.b_m[1])), max(float(w.a_m[1]), float(w.b_m[1]))
    in_sign = 1.0 if float(w.inward_n_m[0]) >= 0.0 else -1.0
    return "V", coord, s0, s1, in_sign


def _nearest_walls_for_box(
    box: tuple[float, float, float, float, float, float],
    walls: list[VerifiedWall],
    max_dist_m: float = 1.25,
) -> list[dict[str, Any]]:
    """Compute distance & relative side from a Manhattan box to nearby verified room walls."""
    x0, x1, y0, y1, _, _ = box
    out: list[dict[str, Any]] = []
    for w in walls:
        orient, coord, s0, s1, in_sign = _wall_signed_info(w)
        if orient == "H":
            overlap = min(x1, s1) - max(x0, s0)
            span_gap = max(0.0, s0 - x1, x0 - s1)
            if span_gap > 0.85:
                continue
            d_perp = abs(y0 - coord) if in_sign > 0 else abs(coord - y1)
            side = "south(-Y)" if in_sign > 0 else "north(+Y)"
        else:
            overlap = min(y1, s1) - max(y0, s0)
            span_gap = max(0.0, s0 - y1, y0 - s1)
            if span_gap > 0.85:
                continue
            d_perp = abs(x0 - coord) if in_sign > 0 else abs(coord - x1)
            side = "west(-X)" if in_sign > 0 else "east(+X)"
        dist = math.hypot(d_perp, span_gap)
        if dist <= max_dist_m:
            out.append(
                {
                    "wall_id": w.wall_id,
                    "side": side,
                    "perp_dist_m": round(float(d_perp), 2),
                    "span_gap_m": round(float(span_gap), 2),
                    "overlap_m": round(float(max(0.0, overlap)), 2),
                }
            )
    out.sort(key=lambda r: (r["perp_dist_m"] + r["span_gap_m"]))
    return out[:4]


def _load_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_reasoning_floorplan(
    shell: ArchitecturalShell,
    obj_boxes_m: dict[str, tuple[float, float, float, float, float, float]],
    stage2_map: SceneMap,
    cam_xyz: np.ndarray | None,
    out_path: Path,
    *,
    img_size: int = 768,
) -> Image.Image:
    """Render an annotated top-down Manhattan floorplan with labeled walls, camera path, and Stage 2 footprints."""
    minx, miny, maxx, maxy = shell.interior_poly.bounds
    for bx0, bx1, by0, by1, _, _ in obj_boxes_m.values():
        minx, maxx = min(minx, bx0), max(maxx, bx1)
        miny, maxy = min(miny, by0), max(maxy, by1)

    pad_m = 0.65
    minx -= pad_m
    maxx += pad_m
    miny -= pad_m
    maxy += pad_m
    span_x = max(1.0, maxx - minx)
    span_y = max(1.0, maxy - miny)

    margin_px = 58
    avail = img_size - 2 * margin_px
    scale = avail / max(span_x, span_y)
    ox = margin_px + 0.5 * (avail - span_x * scale)
    oy = margin_px + 0.5 * (avail - span_y * scale)

    def to_px(x: float, y: float) -> tuple[int, int]:
        # +X right, +Y UP (standard architectural floorplan orientation)
        px = int(round(ox + (x - minx) * scale))
        py = int(round(img_size - (oy + (y - miny) * scale)))
        return px, py

    img = Image.new("RGB", (img_size, img_size), (14, 18, 28))
    draw = ImageDraw.Draw(img)
    f_sm = _load_font(12)
    f_md = _load_font(14)
    f_lg = _load_font(16)

    # 1. Subtle 0.5m coordinate grid
    gx = math.floor(minx * 2.0) / 2.0
    while gx <= maxx + 0.01:
        p0 = to_px(gx, miny)
        p1 = to_px(gx, maxy)
        is_int = abs(gx - round(gx)) < 1e-4
        draw.line([p0, p1], fill=(34, 42, 60) if is_int else (22, 28, 42), width=1)
        if is_int:
            draw.text((p0[0] - 10, img_size - 24), f"{gx:.0f}m", fill=(120, 140, 170), font=f_sm)
        gx += 0.5

    gy = math.floor(miny * 2.0) / 2.0
    while gy <= maxy + 0.01:
        p0 = to_px(minx, gy)
        p1 = to_px(maxx, gy)
        is_int = abs(gy - round(gy)) < 1e-4
        draw.line([p0, p1], fill=(34, 42, 60) if is_int else (22, 28, 42), width=1)
        if is_int:
            draw.text((6, p0[1] - 7), f"{gy:.0f}m", fill=(120, 140, 170), font=f_sm)
        gy += 0.5

    # 2. Room interior polygon
    ext_ring = [to_px(float(p[0]), float(p[1])) for p in shell.interior_poly.exterior.coords]
    if len(ext_ring) >= 3:
        draw.polygon(ext_ring, fill=(28, 36, 52), outline=(60, 88, 120))

    # 3. Walked camera trajectory (shows verified free space!)
    if cam_xyz is not None and len(cam_xyz) >= 2:
        cam_m = world_to_manhattan(cam_xyz.astype(np.float64), shell.theta)[:, :2]
        cam_pts = [to_px(float(c[0]), float(c[1])) for c in cam_m]
        for i in range(len(cam_pts) - 1):
            draw.line([cam_pts[i], cam_pts[i + 1]], fill=(65, 195, 130), width=2)
        for p in cam_pts[:: max(1, len(cam_pts) // 25)]:
            draw.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=(100, 245, 170))

    # 4. Verified architectural walls with IDs & openings
    for w in shell.walls:
        pa = to_px(float(w.a_m[0]), float(w.a_m[1]))
        pb = to_px(float(w.b_m[0]), float(w.b_m[1]))
        col = (70, 245, 145) if w.opening_type == "door" else ((255, 215, 70) if w.opening_type == "window" else (70, 215, 255))
        draw.line([pa, pb], fill=col, width=4)
        mx, my = int(0.5 * (pa[0] + pb[0])), int(0.5 * (pa[1] + pb[1]))
        L = float(np.linalg.norm(w.b_m - w.a_m))
        tag = f"{w.wall_id}({L:.2f}m" + (f",{w.opening_type})" if w.opening_type else ")")
        draw.rectangle([mx - 36, my - 10, mx + 52, my + 8], fill=(10, 14, 24), outline=col)
        draw.text((mx - 33, my - 8), tag, fill=col, font=f_sm)

    # 5. Stage 2 candidate objects
    palette = [
        (255, 120, 90),
        (255, 195, 75),
        (175, 130, 255),
        (95, 200, 255),
        (255, 115, 195),
        (135, 235, 125),
    ]
    for idx, obj in enumerate(stage2_map.objects):
        iid = obj.instance_id
        if iid not in obj_boxes_m:
            continue
        x0, x1, y0, y1, _, _ = obj_boxes_m[iid]
        p_bl = to_px(x0, y0)
        p_tr = to_px(x1, y1)
        rx0, ry0 = min(p_bl[0], p_tr[0]), min(p_bl[1], p_tr[1])
        rx1, ry1 = max(p_bl[0], p_tr[0]), max(p_bl[1], p_tr[1])
        col = palette[idx % len(palette)]
        draw.rectangle([rx0, ry0, rx1, ry1], outline=col, width=2)
        short_num = iid.split("_")[1] if iid.startswith("obj_") and len(iid.split("_")) >= 2 else iid
        lbl = f"#{short_num} {obj.profile.category}"
        cx_p, cy_p = int(0.5 * (rx0 + rx1)), int(0.5 * (ry0 + ry1))
        draw.rectangle([cx_p - 44, cy_p - 8, cx_p + 52, cy_p + 8], fill=(14, 18, 28))
        draw.text((cx_p - 42, cy_p - 7), lbl[:16], fill=col, font=f_sm)

    # Header & legend
    draw.text(
        (14, 10),
        f"Top-Down Manhattan Floorplan (+X East, +Y North) | Area={shell.interior_poly.area:.1f}m^2 | Floor Z={shell.z_floor:.2f}m",
        fill=(225, 240, 255),
        font=f_lg,
    )
    draw.text(
        (14, 30),
        "Cyan=Wall  Green=Door/CameraPath  Colored Boxes=Stage2 Partial Observations",
        fill=(165, 185, 210),
        font=f_md,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return img


def _render_labeled_context_image(
    dataset: BaseRGBDDataset,
    frame_id: str,
    xyxy: list[int] | None,
    label_banner: str,
    *,
    max_side: int = 448,
) -> Image.Image | None:
    """Render a full-context camera frame with cyan target brackets & a top banner showing object ID."""
    frame = next((f for f in dataset.frames if str(f.frame_id) == str(frame_id)), None)
    if frame is None:
        return None
    bgr = cv2.imread(str(frame.rgb_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]

    if xyxy is not None and len(xyxy) == 4:
        x0, y0, x1, y1 = [int(max(0, round(v))) for v in xyxy]
        x1, y1 = min(W - 1, x1), min(H - 1, y1)
        bw, bh = max(20, x1 - x0), max(20, y1 - y0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        # Wide context crop (2.6x) so surrounding walls, doors & neighboring fixtures are clearly visible
        pad_w, pad_h = int(max(bw * 1.45, 220)), int(max(bh * 1.45, 180))
        rx0, ry0 = max(0, int(cx - pad_w)), max(0, int(cy - pad_h))
        rx1, ry1 = min(W, int(cx + pad_w)), min(H, int(cy + pad_h))
        ctx = rgb[ry0:ry1, rx0:rx1].copy()
        bx0, by0, bx1, by1 = x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0
        L = max(12, min(32, int(0.22 * min(bw, bh))))
        col = (0, 235, 255)
        for px, py, dx, dy in ((bx0, by0, L, L), (bx1, by0, -L, L), (bx0, by1, L, -L), (bx1, by1, -L, -L)):
            cv2.line(ctx, (px, py), (px + dx, py), col, 3, cv2.LINE_AA)
            cv2.line(ctx, (px, py), (px, py + dy), col, 3, cv2.LINE_AA)
    else:
        ctx = rgb

    im = Image.fromarray(ctx)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(im)
    font = _load_font(13)
    draw.rectangle([4, 4, min(im.width - 4, 8 + 8 * len(label_banner)), 24], fill=(10, 16, 28), outline=(0, 235, 255))
    draw.text((8, 6), label_banner, fill=(235, 250, 255), font=font)
    return im


# ---------------------------------------------------------------------------
# 3. Qwen4 Spatial Layout & Amodal Object Reasoning
# ---------------------------------------------------------------------------

SPATIAL_REASONING_SYSTEM_PROMPT = """You are a senior 3D indoor spatial reasoning and architectural layout expert for SceneDex (a 3D semantic SLAM system).

You are given:
1. Image 1: An annotated top-down Manhattan floorplan (+X = East/right, +Y = North/up) showing verified architectural walls (`wall_00`, `wall_01`, ...), doors/windows, walked camera trajectory (verified free space), and all Stage 2 partial 3D object footprints.
2. Images 2..K: Real camera context photos of key candidate objects (each target marked by cyan corner brackets and labeled with its `instance_id`).
3. Structured 3D Manhattan coordinates of all walls and Stage 2 candidate objects, plus depth-measured foreground occlusion and frame-clipping metrics.

Your job is to perform **amodal 3D spatial reasoning BEFORE 3D mesh generation**:
A. **Room Structure & Relations**: Identify the room type(s) and how major fixtures/furniture sit relative to the walls and each other.
B. **Split-Object Merging (`merge_groups`)**: Detect when two Stage 2 clusters are actually parts of the SAME physical object (for example, the inner white basin of a bathtub and its tiled front apron/corner seen behind a half-open door, or a sofa's seat and side arm). Only merge clusters that genuinely belong to ONE physical object! Never merge distinct adjacent items (e.g., never merge a sink into a cabinet, never merge a towel into a bathtub, never merge a toilet into a vanity).
C. **Amodal Partial-Observation Completion (`object_priors`)**: When a camera only captured a corner or occluded slice of a large fixture/furniture item (e.g., only one corner of a built-in bathtub behind a door, or half of a sofa/bed/cabinet cut off by a wall/door/image border), reason out its **complete physical 3D extent** using:
   - Common-sense real-world object geometry & standard dimensions (e.g., a built-in alcove bathtub is typically 1.5–1.95m long × 0.70–0.85m wide × 0.55–0.65m tall, spanning wall-to-wall inside a bathroom alcove, NOT a 0.5m tiny corner cube!),
   - The surrounding Stage 5a walls (`extend_to_walls` / `against_walls`),
   - Neighboring objects that bound it (`stop_before_objects`, e.g., a vanity cabinet right next to the tub),
   - Walked camera trajectory (the object CANNOT extend into open floor where the camera walked).

Return ONLY a single valid JSON object (no markdown fences, no extra prose) with EXACTLY this structure:
{
  "room_type": "concise room description (e.g. 'bathroom and hallway')",
  "layout_summary": "2-3 concise sentences explaining the room zones, walls, and major object layout",
  "merge_groups": [
    {
      "keep_id": "primary instance_id with more views/points",
      "merge_ids": ["secondary instance_id(s) belonging to the SAME physical object"],
      "reason": "brief geometric + visual explanation"
    }
  ],
  "object_priors": [
    {
      "instance_id": "target instance_id (use keep_id if merged)",
      "true_category": "canonical lowercase English category (e.g. 'bathtub', 'bathroom vanity', 'sink', 'toilet', 'sofa', 'bed', 'cabinet')",
      "mounting_type": "one of: built_in_alcove | built_in_wall | wall_mounted | floor_standing | countertop | free_standing",
      "is_partial_observation": true,
      "occlusion_reason": "concise explanation if partially observed/occluded, else null",
      "against_walls": ["wall_00", "wall_01", "wall_02"],
      "open_face_direction": "one of: +X | -X | +Y | -Y | null (direction the main accessible front/open side faces in Manhattan XY)",
      "spatial_relations": ["concise relation strings referencing walls and nearby instance_ids"],
      "amodal_completion": {
        "needs_completion": true,
        "expected_length_m": 1.85,
        "expected_width_m": 0.72,
        "expected_height_m": 0.60,
        "extend_to_walls": ["wall_00", "wall_01", "wall_02"],
        "stop_before_objects": ["obj_005_cabinet"],
        "ground_to_floor": true,
        "manhattan_box": [x0, x1, y0, y1, z0, z1],
        "confidence": 0.90
      }
    }
  ]
}

Critical Rules:
- Keep `object_priors` concise (at most 14 entries): ONLY include objects that genuinely need `amodal_completion` (partially occluded/clipped fixtures, built-in wall/base cabinets, built-in appliances, or major furniture). Omit fully observed small items (towel, toilet paper, small bin, poster, book, pillow).
- For built-in kitchen cabinets (both upper wall-mounted cabinets and under-counter base cabinets) and built-in under-counter/wall appliances (washer/washing machine, oven, dishwasher, refrigerator) where RGB-D only scanned the thin front door/panel facing the camera, ALWAYS set `needs_completion = true` and extend their back face flush to the wall behind them (`~0.36m` depth for upper wall cabinets with `mounting_type="wall_mounted"`, `ground_to_floor=false`; `~0.58-0.62m` depth for base cabinets, washer, oven, dishwasher with `mounting_type="built_in_wall"`; `~0.65m` depth for refrigerator).
- Only set `amodal_completion.needs_completion = true` when there is clear visual/occlusion/geometric evidence that the Stage 2 3D observation is incomplete or truncated (e.g., blocked by a door/furniture/FOV edge, missing its recessed/alcove span, or front-surface-only built-in depth). For fully observed small items set `needs_completion = false`.
- Every coordinate in `manhattan_box = [x0, x1, y0, y1, z0, z1]` MUST be in the provided Manhattan frame (`x0 < x1`, `y0 < y1`, `z0 < z1`), stay INSIDE the room walls, and CONTAIN the observed portion of the object.
- If `built_in_alcove` (e.g., an alcove bathtub tucked between 3 walls), list all 3 bounding walls in `extend_to_walls` and set `ground_to_floor = true`.
- Output strict valid JSON only."""


def build_spatial_reasoning_prompt(
    shell: ArchitecturalShell,
    stage2_map: SceneMap,
    stage2_dir: Path,
    obj_boxes_m: dict[str, tuple[float, float, float, float, float, float]],
    occ_stats: dict[str, dict[str, Any]],
    shown_context_ids: list[str],
) -> str:
    """Build compact structured text prompt describing the room shell and all Stage 2 candidate objects."""
    summary = shell.to_summary_dict()
    lines: list[str] = [
        f"=== ROOM ARCHITECTURAL SHELL (Stage 5a, Manhattan XY frame) ===",
        f"Area: {summary['room_area_m2']} m^2 | Floor Z: {summary['z_floor_m']:.3f} m | Ceiling Z: {summary['z_ceil_m']:.3f} m (height {summary['ceiling_height_m']:.2f} m)",
        f"Room XY bounds: x=[{summary['room_bounds_xy_m'][0]:.2f}, {summary['room_bounds_xy_m'][1]:.2f}], y=[{summary['room_bounds_xy_m'][2]:.2f}, {summary['room_bounds_xy_m'][3]:.2f}]",
        "Walls:",
    ]
    for w in summary["walls"]:
        op = f", opening={w['opening_type']}({w['opening_width_m']}m)" if w["opening_type"] else ""
        lines.append(
            f"  - {w['wall_id']}: {w['orientation']} from ({w['a_xy_m'][0]:.2f}, {w['a_xy_m'][1]:.2f}) "
            f"to ({w['b_xy_m'][0]:.2f}, {w['b_xy_m'][1]:.2f}), len={w['length_m']:.2f}m, "
            f"inward_n=({w['inward_normal_xy'][0]:+.0f},{w['inward_normal_xy'][1]:+.0f}){op}"
        )

    lines.append("")
    lines.append("=== STAGE 2 CANDIDATE 3D OBJECT OBSERVATIONS ===")
    zf = shell.z_floor
    shown_set = set(shown_context_ids)
    # In large multi-room scenes (40-150 objects), prioritize architectural fixtures, built-in
    # appliances/cabinets, large furniture, and context-shown items so prompt stays crisp & bounded.
    objs_for_prompt = list(stage2_map.objects)
    if len(objs_for_prompt) > 34:
        def _prompt_prio(o: ObjectInstance) -> tuple[int, float]:
            iid_p = o.instance_id
            cat_p = o.profile.category.strip().lower()
            bx_p = obj_boxes_m[iid_p]
            md = max(bx_p[1] - bx_p[0], bx_p[3] - bx_p[2], bx_p[5] - bx_p[4])
            tier = 3 if (iid_p in shown_set or cat_p in AMODAL_PRIORITY_CATEGORIES) else (2 if md >= 0.48 else 1)
            return (tier, md)
        objs_for_prompt.sort(key=_prompt_prio, reverse=True)
        objs_for_prompt = objs_for_prompt[:34]
        objs_for_prompt.sort(key=lambda o: o.instance_id)

    for obj in objs_for_prompt:
        iid = obj.instance_id
        bx = obj_boxes_m[iid]
        dx, dy, dz = bx[1] - bx[0], bx[3] - bx[2], bx[5] - bx[4]
        n_views = int((obj.extra or {}).get("merged_views", len(obj.observed_frame_ids or [])))
        n_pts = int((obj.extra or {}).get("num_points_3d", 0))
        occ = occ_stats.get(iid) or {}
        near_w = _nearest_walls_for_box(bx, shell.walls)
        w_str = ", ".join(f"{r['wall_id']}({r['side']},d={r['perp_dist_m']}m)" for r in near_w[:3]) or "none"

        # Nearest neighbor objects in Manhattan XY
        cx_i, cy_i = 0.5 * (bx[0] + bx[1]), 0.5 * (bx[2] + bx[3])
        neighs = []
        for other in stage2_map.objects:
            if other.instance_id == iid:
                continue
            obx = obj_boxes_m[other.instance_id]
            ocx, ocy = 0.5 * (obx[0] + obx[1]), 0.5 * (obx[2] + obx[3])
            gap_x = max(0.0, bx[0] - obx[1], obx[0] - bx[1])
            gap_y = max(0.0, bx[2] - obx[3], obx[2] - bx[3])
            gap = math.hypot(gap_x, gap_y)
            if gap <= 1.2:
                neighs.append((gap, other.instance_id, other.profile.category))
        neighs.sort(key=lambda x: x[0])
        n_str = ", ".join(f"{nid}({ncat},gap={g:.2f}m)" for g, nid, ncat in neighs[:3]) or "none"

        occ_str = (
            f"fg_occ_min={occ.get('min_fg_occ_ratio', 0.0):.2f}, fg_occ_mean={occ.get('mean_fg_occ_ratio', 0.0):.2f}, "
            f"clipped={occ.get('clipped_views', 0)}/{occ.get('num_eval_views', 0)}, "
            f"occ_sides={occ.get('occ_sides', [])}, clip_sides={occ.get('clipped_sides', [])}"
        )
        lines.append(
            f"  - {iid} [sam3='{obj.profile.category}', views={n_views}, pts={n_pts}]: "
            f"x=[{bx[0]:.2f},{bx[1]:.2f}]({dx:.2f}m), y=[{bx[2]:.2f},{bx[3]:.2f}]({dy:.2f}m), "
            f"z=[{bx[4]:.2f},{bx[5]:.2f}](h={dz:.2f}m, bot={bx[4]-zf:+.2f}m above floor) | "
            f"walls=[{w_str}] | neighbors=[{n_str}] | occlusion=({occ_str})"
        )

    lines.append("")
    lines.append(
        f"Image 1 is the top-down Manhattan floorplan. "
        f"Images 2..{1 + len(shown_context_ids)} show context camera views for: {', '.join(shown_context_ids)}."
    )
    lines.append(
        "Reason carefully about: (1) whether any clusters are split parts of the SAME physical object, "
        "(2) which large fixtures/furniture are partially occluded or clipped and what their TRUE complete "
        "3D Manhattan bounding boxes should be given the room walls and neighbors. Output ONLY the strict JSON object."
    )
    return "\n".join(lines)


def _select_context_image_ids(
    stage2_map: SceneMap,
    obj_boxes_m: dict[str, tuple[float, float, float, float, float, float]],
    occ_stats: dict[str, dict[str, Any]],
    *,
    max_context_images: int = 5,
) -> list[str]:
    """Select the highest-value Stage 2 objects to show Qwen4 as real camera context photos."""
    cat_counts: dict[str, int] = {}
    for o in stage2_map.objects:
        c = o.profile.category.strip().lower()
        cat_counts[c] = cat_counts.get(c, 0) + 1

    scored: list[tuple[float, str]] = []
    for o in stage2_map.objects:
        iid = o.instance_id
        cat = o.profile.category.strip().lower()
        bx = obj_boxes_m[iid]
        max_dim = max(bx[1] - bx[0], bx[3] - bx[2], bx[5] - bx[4])
        occ = occ_stats.get(iid) or {}
        n_views = int((o.extra or {}).get("merged_views", len(o.observed_frame_ids or [])))
        score = max_dim * 2.0 + 0.08 * min(n_views, 25)
        if cat in AMODAL_PRIORITY_CATEGORIES:
            score += 3.5
        if cat_counts.get(cat, 0) >= 2 and cat in AMODAL_PRIORITY_CATEGORIES:
            score += 2.5  # strong split-merge candidate!
        if occ.get("all_views_partial") or float(occ.get("mean_fg_occ_ratio", 0.0)) >= 0.16:
            score += 2.0
        scored.append((score, iid))

    scored.sort(key=lambda x: -x[0])
    return [iid for _, iid in scored[:max_context_images]]


def _call_qwen4_spatial_reasoning(
    api_base: str,
    model_name: str,
    images: list[Image.Image],
    user_text: str,
    *,
    api_key: str = "EMPTY",
    reasoning_effort: str = "low",
    max_tokens: int = 2400,
    timeout_s: float = 240.0,
) -> tuple[dict[str, Any], str]:
    """Invoke Qwen4-35B-A3B-FP8 OpenAI-compatible chat endpoint for scene-level spatial reasoning."""
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": _pil_to_data_url(im, quality=92)}} for im in images
    ]
    content.append({"type": "text", "text": user_text})
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SPATIAL_REASONING_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {
            "reasoning_effort": reasoning_effort,
            "enable_thinking": reasoning_effort != "off",
        },
    }
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = body["choices"][0]["message"]
    raw_out = str(msg.get("content") or "").strip()
    if not raw_out and msg.get("reasoning_content"):
        raw_out = str(msg["reasoning_content"]).strip()
    return parse_vlm_json(raw_out), raw_out


# ---------------------------------------------------------------------------
# 4. Deterministic Geometric Grounding & Split-Object Merging
# ---------------------------------------------------------------------------

def apply_spatial_merges_to_stage2(
    stage2_map: SceneMap,
    stage2_dir: Path,
    observations: list[Any],
    merge_groups: list[dict[str, Any]],
    theta: float,
) -> list[dict[str, Any]]:
    """Safely merge Qwen4-identified split parts of the SAME physical object before Stage 4."""
    if not merge_groups:
        return []

    by_id = {o.instance_id: o for o in stage2_map.objects}
    boxes_m = {o.instance_id: _object_manhattan_aabb(o, stage2_dir, theta) for o in stage2_map.objects}
    merged_away: set[str] = set()
    applied: list[dict[str, Any]] = []

    for grp in merge_groups:
        if not isinstance(grp, dict):
            continue
        keep_id = str(grp.get("keep_id") or "").strip()
        raw_mids = grp.get("merge_ids") or []
        if not keep_id or keep_id not in by_id or keep_id in merged_away:
            continue
        keep_obj = by_id[keep_id]
        kb = boxes_m[keep_id]

        valid_mids: list[str] = []
        for mid_raw in raw_mids:
            mid = str(mid_raw or "").strip()
            if not mid or mid == keep_id or mid not in by_id or mid in merged_away:
                continue
            mb = boxes_m[mid]
            # Geometric sanity guard: clusters belonging to the same physical object must be close in 3D
            gap_x = max(0.0, kb[0] - mb[1], mb[0] - kb[1])
            gap_y = max(0.0, kb[2] - mb[3], mb[2] - kb[3])
            gap_z = max(0.0, kb[4] - mb[5], mb[4] - kb[5])
            gap_3d = math.sqrt(gap_x * gap_x + gap_y * gap_y + gap_z * gap_z)
            if gap_3d > 0.45:
                print(
                    f"[stage3a_merge] Rejected merge {mid} -> {keep_id}: 3D gap {gap_3d:.2f}m > 0.45m",
                    flush=True,
                )
                continue
            # Do not merge two large distinct adjacent furniture units with drastically different
            # heights (e.g. a 2.0m tall display cabinet next to a 0.6m low TV stand).
            kh = max(0.05, float(kb[5] - kb[4]))
            mh = max(0.05, float(mb[5] - mb[4]))
            k_span = max(float(kb[1] - kb[0]), float(kb[3] - kb[2]))
            m_span = max(float(mb[1] - mb[0]), float(mb[3] - mb[2]))
            if (
                max(kh, mh) >= 1.20
                and min(k_span, m_span) >= 0.85
                and (max(kh, mh) / min(kh, mh)) > 1.85
                and abs(float(kb[5] - mb[5])) > 0.65
            ):
                print(
                    f"[stage3a_merge] Rejected merge {mid} -> {keep_id}: distinct large furniture heights "
                    f"({mh:.2f}m vs {kh:.2f}m, top_diff={abs(float(kb[5]-mb[5])):.2f}m)",
                    flush=True,
                )
                continue
            valid_mids.append(mid)

        if not valid_mids:
            continue

        # Combine point clouds, observed frame IDs, and OBB
        pts_parts: list[np.ndarray] = []
        col_parts: list[np.ndarray] = []
        for cid in [keep_id, *valid_mids]:
            co = by_id[cid]
            if co.pointcloud_path:
                ply_p = stage2_dir / co.pointcloud_path
                if ply_p.is_file():
                    try:
                        pc = trimesh.load(str(ply_p), process=False)
                        pv = np.asarray(pc.vertices, dtype=np.float64)
                        if len(pv) > 0:
                            pts_parts.append(pv)
                            if hasattr(pc, "colors") and pc.colors is not None and len(pc.colors) == len(pv):
                                col_parts.append(np.asarray(pc.colors)[:, :3].astype(np.uint8))
                            else:
                                col_parts.append(np.full((len(pv), 3), 200, dtype=np.uint8))
                    except Exception:
                        pass

        if pts_parts:
            all_pts = np.vstack(pts_parts)
            all_cols = np.vstack(col_parts)
            ds_pts, ds_cols = voxel_downsample(all_pts, all_cols, voxel_size=0.015)
            rgba = np.full((len(ds_pts), 4), 255, dtype=np.uint8)
            rgba[:, :3] = ds_cols
            if keep_obj.pointcloud_path:
                trimesh.PointCloud(vertices=ds_pts, colors=rgba).export(str(stage2_dir / keep_obj.pointcloud_path))
            pm = world_to_manhattan(ds_pts, theta)
            lo = np.percentile(pm, 1.0, axis=0)
            hi = np.percentile(pm, 99.0, axis=0)
            keep_obj.obb = manhattan_box_to_obb(
                float(lo[0]), float(hi[0]),
                float(lo[1]), float(hi[1]),
                float(lo[2]), float(hi[2]),
                theta,
            )
            boxes_m[keep_id] = (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2]))
            keep_obj.extra = dict(keep_obj.extra or {})
            keep_obj.extra["num_points_3d"] = int(len(ds_pts))

        # Merge frame IDs & metadata
        merged_fids = list(dict.fromkeys(list(keep_obj.observed_frame_ids or [])))
        for mid in valid_mids:
            mo = by_id[mid]
            for fid in mo.observed_frame_ids or []:
                if fid not in merged_fids:
                    merged_fids.append(fid)
            merged_away.add(mid)
        keep_obj.observed_frame_ids = merged_fids
        keep_obj.extra = dict(keep_obj.extra or {})
        keep_obj.extra["merged_views"] = len(merged_fids)
        keep_obj.extra["merged_from_ids"] = list(
            dict.fromkeys(list(keep_obj.extra.get("merged_from_ids") or []) + valid_mids)
        )
        keep_obj.extra["spatial_merge_reason"] = str(grp.get("reason") or "")

        # Harmonize observation labels so Stage 4a bundle extractor matches all merged views cleanly
        keep_cat = keep_obj.profile.category
        for ob in observations:
            if str(ob.frame_id) in set(merged_fids):
                # Check if observation centroid lies inside/near merged OBB
                c_ob = np.asarray(ob.centroid, dtype=np.float64)
                c_k = keep_obj.obb.center_array()
                max_r = max(0.55, float(np.linalg.norm(keep_obj.obb.extent_array())) * 0.80)
                if float(np.linalg.norm(c_ob - c_k)) <= max_r and ob.label in {by_id[m].profile.category for m in valid_mids}:
                    if not any(lbl == keep_cat for lbl, _ in getattr(ob, "alt_labels", [])):
                        ob.alt_labels = list(getattr(ob, "alt_labels", [])) + [(keep_cat, float(ob.score))]

        applied.append({"keep_id": keep_id, "merged_ids": valid_mids, "reason": str(grp.get("reason") or "")})
        print(
            f"[stage3a_merge] Merged {valid_mids} -> {keep_id} "
            f"(views={len(merged_fids)}, reason={grp.get('reason', '')})",
            flush=True,
        )

    if merged_away:
        stage2_map.objects = [o for o in stage2_map.objects if o.instance_id not in merged_away]
        stage2_map.save(stage2_dir)
    return applied


def ground_amodal_box_in_shell(
    obs_box_m: tuple[float, float, float, float, float, float],
    prior_spec: dict[str, Any],
    shell: ArchitecturalShell,
    all_boxes_m: dict[str, tuple[float, float, float, float, float, float]],
    cam_xyz: np.ndarray | None = None,
    *,
    wall_clearance_m: float = 0.015,
    neighbor_clearance_m: float = 0.025,
    walkway_clearance_m: float = 0.20,
) -> dict[str, Any] | None:
    """Deterministically ground Qwen4's amodal object completion inside the Stage 5a architectural shell.

    Guarantees:
      1. Never penetrates verified Stage 5a walls (`wall_clearance_m` inward buffer).
      2. Always contains the real observed Stage 2 3D point bounds (never shrinks observed evidence).
      3. Stops cleanly before `stop_before_objects` (e.g., adjacent bathroom vanity) and camera walkway.
      4. Grounds `z0` to `shell.z_floor` when `ground_to_floor` is true.
      5. Rejects implausible hallucinated expansions.
    """
    comp = prior_spec.get("amodal_completion")
    if not isinstance(comp, dict) or not bool(comp.get("needs_completion", False)):
        return None

    ox0, ox1, oy0, oy1, oz0, oz1 = [float(v) for v in obs_box_m]
    wall_by_id = {w.wall_id: w for w in shell.walls}

    # Start with Qwen4's numeric proposal if valid, otherwise start from observed box
    ax0, ax1, ay0, ay1, az0, az1 = ox0, ox1, oy0, oy1, oz0, oz1
    q_box = comp.get("manhattan_box")
    if isinstance(q_box, (list, tuple)) and len(q_box) == 6:
        try:
            qx0, qx1, qy0, qy1, qz0, qz1 = [float(v) for v in q_box]
            if qx1 > qx0 + 0.08 and qy1 > qy0 + 0.08 and qz1 > qz0 + 0.08:
                # Ensure proposal overlaps or touches the observed object (prevents wild hallucination)
                gap_q = math.hypot(max(0.0, ox0 - qx1, qx0 - ox1), max(0.0, oy0 - qy1, qy0 - oy1))
                if gap_q <= 0.35:
                    ax0 = min(ox0, qx0)
                    ax1 = max(ox1, qx1)
                    ay0 = min(oy0, qy0)
                    ay1 = max(oy1, qy1)
                    az0 = min(oz0, qz0)
                    az1 = max(oz1, qz1)
        except (TypeError, ValueError):
            pass

    # Expected physical dimensions from Qwen4 (with sane indoor limits)
    exp_len = float(comp.get("expected_length_m") or max(ax1 - ax0, ay1 - ay0))
    exp_wid = float(comp.get("expected_width_m") or min(ax1 - ax0, ay1 - ay0))
    exp_h = float(comp.get("expected_height_m") or (az1 - az0))
    exp_len = float(np.clip(exp_len, 0.20, 4.20))
    exp_wid = float(np.clip(exp_wid, 0.06, 2.80))
    exp_h = float(np.clip(exp_h, 0.10, 2.40))
    if exp_wid > exp_len:
        exp_len, exp_wid = exp_wid, exp_len

    # 1. Snap/extend explicitly named architectural walls (`extend_to_walls` / `against_walls`)
    ext_wall_ids = list(
        dict.fromkeys(
            [str(w).strip() for w in (comp.get("extend_to_walls") or []) if str(w).strip()]
            + [str(w).strip() for w in (prior_spec.get("against_walls") or []) if str(w).strip()]
        )
    )
    snapped_sides: set[str] = set()  # "-X", "+X", "-Y", "+Y"
    for wid in ext_wall_ids:
        w = wall_by_id.get(wid)
        if w is None:
            continue
        orient, coord, s0, s1, in_sign = _wall_signed_info(w)
        if orient == "H":
            # Wall spans along X; check X relevance to current/proposed X span
            if ax1 < s0 - 1.5 or ax0 > s1 + 1.5:
                continue
            if in_sign > 0:  # South wall: interior is y >= coord
                if abs(oy0 - coord) <= max(1.6, exp_len * 1.15) and coord <= oy1 + 0.10:
                    ay0 = coord + wall_clearance_m
                    snapped_sides.add("-Y")
            else:  # North wall: interior is y <= coord
                if abs(coord - oy1) <= max(1.6, exp_len * 1.15) and coord >= oy0 - 0.10:
                    ay1 = coord - wall_clearance_m
                    snapped_sides.add("+Y")
        else:
            # Wall spans along Y; check Y relevance to current/proposed Y span
            if ay1 < s0 - 1.5 or ay0 > s1 + 1.5:
                continue
            if in_sign > 0:  # West wall: interior is x >= coord
                if abs(ox0 - coord) <= max(2.2, exp_len * 1.25) and coord <= ox1 + 0.10:
                    ax0 = coord + wall_clearance_m
                    snapped_sides.add("-X")
            else:  # East wall: interior is x <= coord
                if abs(coord - ox1) <= max(2.2, exp_len * 1.25) and coord >= ox0 - 0.10:
                    ax1 = coord - wall_clearance_m
                    snapped_sides.add("+X")

    # Ensure open side meets expected width when one side is snapped to a wall (e.g., bathtub backed by south wall)
    open_dir = str(prior_spec.get("open_face_direction") or "").strip().upper()
    if open_dir not in {"+X", "-X", "+Y", "-Y"} and len(snapped_sides) == 3:
        rem = {"+X", "-X", "+Y", "-Y"} - snapped_sides
        if len(rem) == 1:
            open_dir = next(iter(rem))
    if open_dir == "+Y" and "-Y" in snapped_sides:
        target_y1 = ay0 + exp_wid
        ay1 = max(oy1, min(ay1, target_y1 + 0.12)) if (ay1 - ay0) > exp_wid + 0.15 else max(oy1, target_y1)
    elif open_dir == "-Y" and "+Y" in snapped_sides:
        target_y0 = ay1 - exp_wid
        ay0 = min(oy0, max(ay0, target_y0 - 0.12)) if (ay1 - ay0) > exp_wid + 0.15 else min(oy0, target_y0)
    elif open_dir == "+X" and "-X" in snapped_sides:
        target_x1 = ax0 + exp_wid
        ax1 = max(ox1, min(ax1, target_x1 + 0.12)) if (ax1 - ax0) > exp_wid + 0.15 else max(ox1, target_x1)
    elif open_dir == "-X" and "+X" in snapped_sides:
        target_x0 = ax1 - exp_wid
        ax0 = min(ox0, max(ax0, target_x0 - 0.12)) if (ax1 - ax0) > exp_wid + 0.15 else min(ox0, target_x0)

    # 2. Enforce ALL verified walls as hard containment barriers (object can never poke through ANY room wall!)
    for w in shell.walls:
        orient, coord, s0, s1, in_sign = _wall_signed_info(w)
        if orient == "H":
            if ax1 < s0 + 0.05 or ax0 > s1 - 0.05:
                continue
            if in_sign > 0 and ay0 < coord + wall_clearance_m and ay1 > coord + 0.15:
                ay0 = coord + wall_clearance_m
            elif in_sign < 0 and ay1 > coord - wall_clearance_m and ay0 < coord - 0.15:
                ay1 = coord - wall_clearance_m
        else:
            if ay1 < s0 + 0.05 or ay0 > s1 - 0.05:
                continue
            if in_sign > 0 and ax0 < coord + wall_clearance_m and ax1 > coord + 0.15:
                ax0 = coord + wall_clearance_m
            elif in_sign < 0 and ax1 > coord - wall_clearance_m and ax0 < coord - 0.15:
                ax1 = coord - wall_clearance_m

    # 3. Stop cleanly before explicitly named adjacent objects (e.g., vanity cabinet next to bathtub)
    stop_ids = [str(s).strip() for s in (comp.get("stop_before_objects") or []) if str(s).strip()]
    for sid in stop_ids:
        sb = all_boxes_m.get(sid)
        if sb is None:
            continue
        sx0, sx1, sy0, sy1, sz0, sz1 = sb
        # Check if Z ranges overlap (or could collide vertically)
        if az1 < sz0 - 0.15 or az0 > sz1 + 0.15:
            continue
        # Only trim the open/unobserved expansion side that is approaching `sid`
        ov_x = min(ax1, sx1) - max(ax0, sx0)
        ov_y = min(ay1, sy1) - max(ay0, sy0)
        if ov_x > 0.04 and ov_y > 0.04:
            # Determine which side of observed box `sid` lies on
            ocx, ocy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
            scx, scy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
            if abs(scy - ocy) >= abs(scx - ocx):
                if scy > ocy and "+Y" not in snapped_sides:
                    ay1 = min(ay1, max(oy1, sy0 - neighbor_clearance_m))
                elif scy < ocy and "-Y" not in snapped_sides:
                    ay0 = max(ay0, min(oy0, sy1 + neighbor_clearance_m))
            else:
                if scx > ocx and "+X" not in snapped_sides:
                    ax1 = min(ax1, max(ox1, sx0 - neighbor_clearance_m))
                elif scx < ocx and "-X" not in snapped_sides:
                    ax0 = max(ax0, min(ox0, sx1 + neighbor_clearance_m))

    # 4. Walked camera free-space guard: never expand into floor area where camera stood
    if cam_xyz is not None and len(cam_xyz) >= 2:
        cam_m = world_to_manhattan(cam_xyz.astype(np.float64), shell.theta)[:, :2]
        for cx_p, cy_p in cam_m:
            # If camera stood inside the EXPANDED box (outside the observed box), trim the nearest open side
            if (ax0 - walkway_clearance_m < cx_p < ax1 + walkway_clearance_m) and (
                ay0 - walkway_clearance_m < cy_p < ay1 + walkway_clearance_m
            ):
                if open_dir == "+Y" and cy_p > oy1:
                    ay1 = min(ay1, max(oy1, float(cy_p) - walkway_clearance_m))
                elif open_dir == "-Y" and cy_p < oy0:
                    ay0 = max(ay0, min(oy0, float(cy_p) + walkway_clearance_m))
                elif open_dir == "+X" and cx_p > ox1:
                    ax1 = min(ax1, max(ox1, float(cx_p) - walkway_clearance_m))
                elif open_dir == "-X" and cx_p < ox0:
                    ax0 = max(ax0, min(ox0, float(cx_p) + walkway_clearance_m))

    # 5. Vertical Z grounding
    mtype_l = str(prior_spec.get("mounting_type") or "").strip().lower()
    if (bool(comp.get("ground_to_floor", False)) and mtype_l != "wall_mounted") or mtype_l in {
        "built_in_alcove",
        "floor_standing",
    }:
        az0 = float(shell.z_floor)
        obs_h = oz1 - az0
        if 0.25 <= obs_h <= 1.65:
            # Real observed rim/top height is authoritative when plausible!
            az1 = float(oz1)
        else:
            az1 = float(az0 + exp_h)
    elif mtype_l == "wall_mounted" and not bool(comp.get("ground_to_floor", False)):
        # Floating wall-mounted fixtures (e.g. wall-hung bathroom vanity) must keep their observed bottom clearance!
        az0 = max(float(shell.z_floor), max(oz0 - 0.06, az0))
        az1 = min(float(shell.z_ceil), min(oz1 + 0.08, max(oz1, az1)))
    else:
        az0 = max(float(shell.z_floor), min(oz0, az0))
        az1 = min(float(shell.z_ceil), max(oz1, az1))

    # Clamp max spans to avoid runaway hallucination (never > 1.35x expected unless alcove-snapped on BOTH ends)
    dx, dy, dz = ax1 - ax0, ay1 - ay0, az1 - az0
    if dx < 0.15 or dy < 0.15 or dz < 0.10 or max(dx, dy) > 4.5:
        return None
    if not ("-X" in snapped_sides and "+X" in snapped_sides) and dx > max(exp_len, exp_wid) * 1.45:
        if "-X" in snapped_sides:
            ax1 = max(ox1, ax0 + exp_len)
        elif "+X" in snapped_sides:
            ax0 = min(ox0, ax1 - exp_len)
    if not ("-Y" in snapped_sides and "+Y" in snapped_sides) and dy > max(exp_len, exp_wid) * 1.45:
        if "-Y" in snapped_sides:
            ay1 = max(oy1, ay0 + exp_len)
        elif "+Y" in snapped_sides:
            ay0 = min(oy0, ay1 - exp_len)

    dx, dy, dz = ax1 - ax0, ay1 - ay0, az1 - az0
    obs_dx, obs_dy, obs_dz = max(0.05, ox1 - ox0), max(0.05, oy1 - oy0), max(0.05, oz1 - oz0)
    vol_ratio = (dx * dy * dz) / max(obs_dx * obs_dy * obs_dz, 1e-4)
    max_axis_ratio = max(dx, dy) / max(obs_dx, obs_dy, 0.05)

    # Check if interior_poly contains the box center
    ctr_pt = ShpPoint(0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1))
    if not shell.interior_poly.buffer(0.25).contains(ctr_pt):
        return None

    # Only activate if the completion meaningfully expands or grounds the object
    changed_z = abs(az0 - oz0) >= 0.08 or abs(az1 - oz1) >= 0.08
    changed_xy = max(abs(ax0 - ox0), abs(ax1 - ox1), abs(ay0 - oy0), abs(ay1 - oy1)) >= 0.12
    if not (changed_xy or changed_z or vol_ratio >= 1.15):
        return None

    # Compute world-frame open-face normal vector
    open_n_m = {
        "+X": np.array([[1.0, 0.0, 0.0]]),
        "-X": np.array([[-1.0, 0.0, 0.0]]),
        "+Y": np.array([[0.0, 1.0, 0.0]]),
        "-Y": np.array([[0.0, -1.0, 0.0]]),
    }.get(open_dir)
    if open_n_m is not None:
        n_w = manhattan_to_world(open_n_m, shell.theta)[0] - manhattan_to_world(np.zeros((1, 3)), shell.theta)[0]
        n_w /= max(float(np.linalg.norm(n_w)), 1e-8)
        open_face_world_normal = [round(float(v), 4) for v in n_w]
    else:
        open_face_world_normal = None

    amodal_obb = manhattan_box_to_obb(ax0, ax1, ay0, ay1, az0, az1, shell.theta)
    return {
        "active": True,
        "true_category": normalize_category_label(prior_spec.get("true_category")) or "",
        "mounting_type": str(prior_spec.get("mounting_type") or "floor_standing"),
        "is_partial_observation": bool(prior_spec.get("is_partial_observation", True)),
        "occlusion_reason": prior_spec.get("occlusion_reason"),
        "against_walls": ext_wall_ids,
        "snapped_sides": sorted(snapped_sides),
        "open_face_direction": open_dir or None,
        "open_face_world_normal": open_face_world_normal,
        "spatial_relations": [str(s) for s in (prior_spec.get("spatial_relations") or []) if str(s).strip()],
        "observed_manhattan_box": [round(v, 4) for v in (ox0, ox1, oy0, oy1, oz0, oz1)],
        "amodal_manhattan_box": [round(v, 4) for v in (ax0, ax1, ay0, ay1, az0, az1)],
        "amodal_extents_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
        "manhattan_yaw_rad": round(float(shell.theta), 6),
        "expansion_volume_ratio": round(float(vol_ratio), 3),
        "expansion_max_axis_ratio": round(float(max_axis_ratio), 3),
        "obb": amodal_obb.model_dump(mode="json"),
        "confidence": float(comp.get("confidence", 0.85)),
    }


@dataclass
class SpatialReasoningResult:
    """Output of Stage 3a pre-Stage-4 Qwen4 spatial & amodal reasoning."""

    room_type: str = ""
    layout_summary: str = ""
    model_name: str = ""
    applied_merges: list[dict[str, Any]] = field(default_factory=list)
    amodal_priors: dict[str, dict[str, Any]] = field(default_factory=dict)
    object_relations: dict[str, list[str]] = field(default_factory=dict)
    occlusion_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    floorplan_image_path: str = ""
    raw_parsed: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "room_type": self.room_type,
            "layout_summary": self.layout_summary,
            "model_name": self.model_name,
            "applied_merges": self.applied_merges,
            "amodal_priors": self.amodal_priors,
            "object_relations": self.object_relations,
            "occlusion_stats": self.occlusion_stats,
            "floorplan_image_path": self.floorplan_image_path,
        }


def _complete_unlisted_wall_builtins(
    *,
    stage2_map: SceneMap,
    obj_boxes_m: dict[str, tuple[float, float, float, float, float, float]],
    occ_stats: dict[str, dict[str, Any]],
    shell: ArchitecturalShell,
    cam_xyz: np.ndarray | None,
    result: SpatialReasoningResult,
) -> int:
    """Deterministic Stage 5a wall-shell completion for front-surface-only built-in cabinets & appliances.

    In large multi-room apartments (40-60+ objects), RGB-D scans of built-in upper/base kitchen cabinets,
    under-counter front-load washing machines, ovens, dishwashers, and refrigerators typically observe
    ONLY the flat front door panel (4-25 cm thick) while the full cabinet/appliance depth extends back
    to the Stage 5a wall behind it. Any such object not already completed by Qwen4 is deterministically
    extended back to its backing Stage 5a wall using `ground_amodal_box_in_shell`.
    """
    if not shell.walls:
        return 0

    builtin_cats = {
        "cabinet",
        "kitchen cabinet",
        "bathroom vanity",
        "vanity",
        "wardrobe",
        "washer",
        "washing machine",
        "dishwasher",
        "oven",
        "refrigerator",
    }
    completed = 0
    zf = float(shell.z_floor)

    for obj in stage2_map.objects:
        iid = obj.instance_id
        if iid in result.amodal_priors or iid not in obj_boxes_m:
            continue
        cat_l = obj.profile.category.strip().lower()
        is_cab_variant = any(k in cat_l for k in ("cabinet", "vanity", "wardrobe", "cupboard")) and ("tv" not in cat_l)
        if (cat_l not in builtin_cats) and (not is_cab_variant):
            continue
        ox0, ox1, oy0, oy1, oz0, oz1 = obj_boxes_m[iid]
        odx, ody, odz = ox1 - ox0, oy1 - oy0, oz1 - oz0
        if max(odx, ody) < 0.24 or odz < 0.24:
            continue

        # Choose physically grounded depth & mounting prior for this built-in category + elevation
        depth_trigger_ratio = 0.72
        if cat_l in {"washer", "washing machine", "dishwasher"}:
            target_d, max_wd, mtype, g2f = 0.58, 0.78, "built_in_wall", (oz0 <= zf + 0.22)
        elif cat_l == "oven":
            target_d, max_wd, mtype, g2f = 0.56, 0.78, "built_in_wall", False
        elif cat_l == "refrigerator":
            target_d, max_wd, mtype, g2f = 0.66, 0.85, "built_in_wall", (oz0 <= zf + 0.25)
        else:
            if oz0 > zf + 1.05:
                target_d, max_wd, mtype, g2f = 0.38, 0.58, "wall_mounted", False
                depth_trigger_ratio = 0.92
            elif ("vanity" in cat_l) and oz0 > zf + 0.14:
                target_d, max_wd, mtype, g2f = 0.48, 0.65, "wall_mounted", False
            else:
                target_d, max_wd, mtype, g2f = 0.58, 0.78, "built_in_wall", (oz0 <= zf + 0.25)

        # Find the closest backing Stage 5a wall along whose normal the observed box is front-surface-thin
        best_wall: VerifiedWall | None = None
        best_open_dir = ""
        best_score = 1e9
        best_box: list[float] | None = None

        for w in shell.walls:
            in_n = np.asarray(w.inward_n_m, dtype=np.float64)
            if float(np.linalg.norm(in_n)) < 0.5:
                continue
            in_n = in_n / float(np.linalg.norm(in_n))
            is_vert_w = abs(float(w.a_m[0] - w.b_m[0])) <= abs(float(w.a_m[1] - w.b_m[1]))
            if is_vert_w:
                wx = 0.5 * float(w.a_m[0] + w.b_m[0])
                wy0, wy1 = min(float(w.a_m[1]), float(w.b_m[1])), max(float(w.a_m[1]), float(w.b_m[1]))
                overlap = min(oy1, wy1 + 0.08) - max(oy0, wy0 - 0.08)
                if overlap < min(0.20, 0.45 * max(ody, 0.10)):
                    continue
                if in_n[0] > 0.5:
                    # Wall on -X side, open face points +X
                    d_back = ox0 - wx
                    d_front = ox1 - wx
                    obs_d = odx
                    open_dir = "+X"
                    cand_x0 = max(wx + 0.015, ox1 - max(target_d, d_front))
                    cand_x0 = min(cand_x0, ox0)
                    cand_box = [cand_x0, ox1, oy0, oy1, oz0, oz1]
                elif in_n[0] < -0.5:
                    # Wall on +X side, open face points -X
                    d_back = wx - ox1
                    d_front = wx - ox0
                    obs_d = odx
                    open_dir = "-X"
                    cand_x1 = min(wx - 0.015, ox0 + max(target_d, d_front))
                    cand_x1 = max(cand_x1, ox1)
                    cand_box = [ox0, cand_x1, oy0, oy1, oz0, oz1]
                else:
                    continue
            else:
                wy = 0.5 * float(w.a_m[1] + w.b_m[1])
                wx0, wx1 = min(float(w.a_m[0]), float(w.b_m[0])), max(float(w.a_m[0]), float(w.b_m[0]))
                overlap = min(ox1, wx1 + 0.08) - max(ox0, wx0 - 0.08)
                if overlap < min(0.20, 0.45 * max(odx, 0.10)):
                    continue
                if in_n[1] > 0.5:
                    # Wall on -Y side, open face points +Y
                    d_back = oy0 - wy
                    d_front = oy1 - wy
                    obs_d = ody
                    open_dir = "+Y"
                    cand_y0 = max(wy + 0.015, oy1 - max(target_d, d_front))
                    cand_y0 = min(cand_y0, oy0)
                    cand_box = [ox0, ox1, cand_y0, oy1, oz0, oz1]
                elif in_n[1] < -0.5:
                    # Wall on +Y side, open face points -Y
                    d_back = wy - oy1
                    d_front = wy - oy0
                    obs_d = ody
                    open_dir = "-Y"
                    cand_y1 = min(wy - 0.015, oy0 + max(target_d, d_front))
                    cand_y1 = max(cand_y1, oy1)
                    cand_box = [ox0, ox1, oy0, cand_y1, oz0, oz1]
                else:
                    continue

            # Must sit right in front of this wall on the interior side AND have truncated depth!
            if d_front < 0.10 or d_front > (max_wd + 0.18):
                continue
            if d_back < -0.10 or d_back > max_wd:
                continue
            if obs_d >= depth_trigger_ratio * target_d:
                continue
            score = abs(d_front - target_d) + 0.35 * max(0.0, d_back)
            if score < best_score:
                best_score = score
                best_wall = w
                best_open_dir = open_dir
                best_box = cand_box

        if best_wall is None or best_box is None:
            continue

        # Clamp back-to-wall expansion cleanly to realistic target depth when wall is slightly farther
        bx0, bx1, by0, by1, bz0, bz1 = best_box
        exp_l = max(bx1 - bx0, by1 - by0)
        exp_w = target_d
        spec = {
            "instance_id": iid,
            "true_category": cat_l,
            "mounting_type": mtype,
            "is_partial_observation": True,
            "occlusion_reason": (
                f"Front-surface-only built-in {cat_l} scan against {best_wall.wall_id}; "
                f"back depth completed to wall shell."
            ),
            "against_walls": [best_wall.wall_id],
            "open_face_direction": best_open_dir,
            "spatial_relations": [f"built-in against {best_wall.wall_id}, open face {best_open_dir}"],
            "amodal_completion": {
                "needs_completion": True,
                "expected_length_m": round(exp_l, 3),
                "expected_width_m": round(exp_w, 3),
                "expected_height_m": round((bz1 - zf) if g2f else (bz1 - bz0), 3),
                "extend_to_walls": [best_wall.wall_id],
                "stop_before_objects": [],
                "ground_to_floor": g2f,
                "manhattan_box": [round(v, 4) for v in best_box],
                "confidence": 0.85,
            },
        }
        grounded = ground_amodal_box_in_shell(
            obj_boxes_m[iid],
            spec,
            shell,
            obj_boxes_m,
            cam_xyz=cam_xyz,
        )
        if grounded is not None:
            oc = occ_stats.get(iid) or {}
            grounded["min_fg_occ_ratio"] = float(oc.get("min_fg_occ_ratio", 0.0))
            grounded["mean_fg_occ_ratio"] = float(oc.get("mean_fg_occ_ratio", 0.0))
            grounded["all_views_partial"] = bool(oc.get("all_views_partial", False))
            grounded["source"] = "stage3a_wall_builtin_shell"
            result.amodal_priors[iid] = grounded
            result.object_relations.setdefault(iid, []).extend(spec["spatial_relations"])
            obj.extra = dict(obj.extra or {})
            obj.extra["amodal_prior"] = grounded
            obj.extra["stage3a_relations"] = result.object_relations[iid]
            completed += 1
            print(
                f"[stage3a_builtin_shell] {iid} ({cat_l}, {mtype}): "
                f"obs_box->{grounded['amodal_extents_m']}m "
                f"(vol x{grounded['expansion_volume_ratio']:.2f}, wall={best_wall.wall_id}, open={best_open_dir})",
                flush=True,
            )
    return completed


def run_stage3a_spatial_reasoning(
    *,
    stage2_map: SceneMap,
    stage2_dir: Path,
    dataset: BaseRGBDDataset,
    observations: list[Any],
    shell: ArchitecturalShell,
    cam_xyz: np.ndarray | None,
    out_dir: Path,
    vlm_model_dir: Path = DEFAULT_QWEN4_MODEL_DIR,
    vlm_api_base: str = "",
    vlm_api_model: str = DEFAULT_QWEN4_MODEL_NAME,
    skip_vlm: bool = False,
    progress_cb: Any = None,
) -> SpatialReasoningResult:
    """Stage 3a: Run Qwen4 over Stage 5a walls + Stage 2 observations BEFORE Stage 4 3D reconstruction."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    result = SpatialReasoningResult()

    if not stage2_map.objects:
        return result

    # 1. Depth-based foreground occlusion & clipping metrics for every Stage 2 candidate object
    occ_stats = analyze_stage2_object_occlusions(stage2_map, dataset, observations)
    result.occlusion_stats = occ_stats

    # 2. Compute Manhattan AABBs and render annotated floorplan image
    obj_boxes_m = {o.instance_id: _object_manhattan_aabb(o, stage2_dir, shell.theta) for o in stage2_map.objects}
    fp_path = out_dir / "stage3a_reasoning_floorplan.png"
    fp_img = render_reasoning_floorplan(shell, obj_boxes_m, stage2_map, cam_xyz, fp_path)
    result.floorplan_image_path = str(fp_path)

    use_vllm = (not skip_vlm) and bool(
        vlm_api_base
        or os.environ.get("SCENEDEX_VLM_API_BASE", "").strip()
        or discover_qwen4_vllm_bin() is not None
    )
    if use_vllm:
        # 3. Collect context images for high-priority / partial / duplicate-category objects
        ctx_ids = _select_context_image_ids(stage2_map, obj_boxes_m, occ_stats, max_context_images=6)
        prompt_images: list[Image.Image] = [fp_img]
        shown_ids: list[str] = []
        by_id = {o.instance_id: o for o in stage2_map.objects}
        for cid in ctx_ids:
            oc = occ_stats.get(cid) or {}
            fid = str(oc.get("best_frame_id") or "")
            if not fid and by_id[cid].observed_frame_ids:
                fid = str(by_id[cid].observed_frame_ids[0])
            if not fid:
                continue
            banner = f"{cid} ({by_id[cid].profile.category})"
            im_ctx = _render_labeled_context_image(dataset, fid, oc.get("best_xyxy"), banner)
            if im_ctx is not None:
                im_ctx.save(out_dir / f"ctx_{cid}.jpg", format="JPEG", quality=92)
                prompt_images.append(im_ctx)
                shown_ids.append(cid)

        user_prompt = build_spatial_reasoning_prompt(shell, stage2_map, stage2_dir, obj_boxes_m, occ_stats, shown_ids)
        (out_dir / "stage3a_prompt.txt").write_text(user_prompt, encoding="utf-8")

        if progress_cb:
            progress_cb(
                "stage3_reasoning",
                42,
                f"Stage 3：Qwen4 正在结合房间墙体骨架与 {len(stage2_map.objects)} 个已定类物体推理全局空间关系与非模态补全...",
            )

        parsed: dict[str, Any] = {}
        raw_out = ""
        model_tag = vlm_api_model or DEFAULT_QWEN4_MODEL_NAME
        try:
            with LocalQwen4Server(
                api_base=vlm_api_base,
                api_model=vlm_api_model,
                model_dir=vlm_model_dir,
                max_model_len=16384,
                max_images_per_prompt=max(8, len(prompt_images) + 1),
                log_path=out_dir / "qwen4_stage3a_vllm.log",
            ) as (api_base, m_tag):
                model_tag = m_tag
                for attempt, (effort, max_tok, t_out) in enumerate((("low", 4096, 120.0), ("off", 4096, 180.0))):
                    try:
                        parsed, raw_out = _call_qwen4_spatial_reasoning(
                            api_base,
                            m_tag,
                            prompt_images,
                            user_prompt,
                            reasoning_effort=effort,
                            max_tokens=max_tok,
                            timeout_s=t_out,
                        )
                        if parsed:
                            break
                        print(
                            f"[stage3a] Attempt {attempt + 1} (effort={effort}, max_tokens={max_tok}) "
                            f"produced unparseable/truncated JSON ({len(raw_out)} chars); retrying...",
                            flush=True,
                        )
                    except urllib.error.HTTPError as exc:
                        err_body = ""
                        try:
                            err_body = exc.read().decode("utf-8", errors="ignore")[:300]
                        except Exception:
                            pass
                        print(f"[stage3a] Warning: Qwen4 call attempt {attempt + 1} failed: {exc} {err_body}", flush=True)
                    except Exception as exc:
                        print(f"[stage3a] Warning: Qwen4 call attempt {attempt + 1} failed: {exc}", flush=True)
        except Exception as exc:
            print(f"[stage3a] Warning: Qwen4 spatial reasoning unavailable ({exc}); applying geometric wall-builtin completion.", flush=True)

        (out_dir / "stage3a_raw_response.txt").write_text(raw_out, encoding="utf-8")
        result.model_name = model_tag
        result.raw_parsed = parsed
        if parsed:
            result.room_type = str(parsed.get("room_type") or "").strip()
            result.layout_summary = str(parsed.get("layout_summary") or "").strip()
            print(f"[stage3a] Room reasoned as '{result.room_type}': {result.layout_summary}", flush=True)

            # 4. Apply validated split-object merges BEFORE grounding amodal priors
            merge_groups = parsed.get("merge_groups") or []
            if isinstance(merge_groups, list) and merge_groups:
                result.applied_merges = apply_spatial_merges_to_stage2(
                    stage2_map, stage2_dir, observations, merge_groups, shell.theta
                )
                # Recompute Manhattan boxes & occlusion stats after merging
                obj_boxes_m = {o.instance_id: _object_manhattan_aabb(o, stage2_dir, shell.theta) for o in stage2_map.objects}
                occ_stats = analyze_stage2_object_occlusions(stage2_map, dataset, observations)
                result.occlusion_stats = occ_stats

            # Map any merged_id -> keep_id so Qwen4 priors referencing merged_id still apply to keep_id!
            remap_id: dict[str, str] = {}
            for mg in result.applied_merges:
                for mid in mg.get("merged_ids") or []:
                    remap_id[str(mid)] = str(mg["keep_id"])

            # 5. Deterministically ground every amodal completion prior into the Stage 5a wall shell
            by_id_now = {o.instance_id: o for o in stage2_map.objects}
            for spec in parsed.get("object_priors") or []:
                if not isinstance(spec, dict):
                    continue
                raw_iid = str(spec.get("instance_id") or "").strip()
                iid = remap_id.get(raw_iid, raw_iid)
                if iid not in by_id_now or iid not in obj_boxes_m:
                    continue

                obj = by_id_now[iid]
                rels = [str(r).strip() for r in (spec.get("spatial_relations") or []) if str(r).strip()]
                if rels:
                    result.object_relations[iid] = rels

                # Update authoritative category if Qwen4 clearly corrects a gross SAM 3 label before Stage 4,
                # while preserving any detailed per-object Stage 3 close-up classification already completed.
                q_cat = normalize_category_label(spec.get("true_category"))
                if (
                    q_cat
                    and q_cat != obj.profile.category.strip().lower()
                    and not bool((obj.extra or {}).get("stage3_profiled"))
                ):
                    obj.extra = dict(obj.extra or {})
                    obj.extra.setdefault("sam3_category", obj.profile.category)
                    obj.profile.category = q_cat
                    obj.extra["stage3a_category_override"] = True

                grounded = ground_amodal_box_in_shell(
                    obj_boxes_m[iid],
                    spec,
                    shell,
                    obj_boxes_m,
                    cam_xyz=cam_xyz,
                )
                if grounded is not None:
                    # Attach occlusion evidence so Stage 4b knows whether the reference view is heavily occluded
                    oc = occ_stats.get(iid) or {}
                    grounded["min_fg_occ_ratio"] = float(oc.get("min_fg_occ_ratio", 0.0))
                    grounded["mean_fg_occ_ratio"] = float(oc.get("mean_fg_occ_ratio", 0.0))
                    grounded["all_views_partial"] = bool(oc.get("all_views_partial", False))
                    # Prefer higher-confidence prior if multiple specs mapped to same merged object
                    prev = result.amodal_priors.get(iid)
                    if prev is None or grounded["confidence"] >= prev.get("confidence", 0.0):
                        result.amodal_priors[iid] = grounded
                        obj.extra = dict(obj.extra or {})
                        obj.extra["amodal_prior"] = grounded
                        obj.extra["stage3a_relations"] = rels
                        print(
                            f"[stage3a_amodal] {iid} ({obj.profile.category}, {grounded['mounting_type']}): "
                            f"obs_box->{grounded['amodal_extents_m']}m "
                            f"(vol x{grounded['expansion_volume_ratio']:.2f}, walls={grounded['against_walls']}, "
                            f"open={grounded['open_face_direction']})",
                            flush=True,
                        )
        else:
            print("[stage3a] Warning: Qwen4 returned empty/unparseable spatial reasoning JSON; applying geometric wall-builtin completion.", flush=True)
    else:
        print("[stage3a] Skipped Qwen4 spatial reasoning (VLM disabled or unavailable); applying geometric wall-builtin completion.", flush=True)

    # 6. Deterministic Stage 5a wall-shell safety net for front-surface-only built-in cabinets & appliances
    #    (catches any remaining kitchen wall/base cabinet, under-counter washer, oven, dishwasher, or fridge
    #    omitted by Qwen4 in crowded 40-60 object apartments so none stay as 1-sided thin front panels!)
    _complete_unlisted_wall_builtins(
        stage2_map=stage2_map,
        obj_boxes_m=obj_boxes_m,
        occ_stats=occ_stats,
        shell=shell,
        cam_xyz=cam_xyz,
        result=result,
    )

    stage2_map.metadata = dict(stage2_map.metadata or {})
    stage2_map.metadata["stage3a_spatial_reasoning"] = {
        "room_type": result.room_type,
        "layout_summary": result.layout_summary,
        "model": result.model_name,
        "num_merges": len(result.applied_merges),
        "num_amodal_priors": len(result.amodal_priors),
    }
    stage2_map.save(stage2_dir)

    (out_dir / "spatial_reasoning.json").write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result
