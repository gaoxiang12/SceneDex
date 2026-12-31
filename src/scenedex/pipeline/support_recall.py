"""Stage 3.2: Relation-Guided Targeted SAM 3 Support Recall & Partial-Object Augmentation.

Uses Qwen4's structured Stage 3.1 support relations (e.g. `obj_015_pillow` -> `on` -> `armchair`)
combined with strict 3D geometric & RGB-D point-cloud verification to recover missing or severely
truncated supporting furniture BEFORE Stage 4 3D reconstruction:

  1. Semantic Support Gate: child explicitly declares `support_relation in {"on", "inside"}` with a
     major supporting furniture `supported_by_category` (never floor/wall/ceiling).
  2. 3D Floating & Supporter-Gap Gate: child bottom sits `>= 0.14m` above `z_floor` and either:
       - `recall_missing`: no matching supporting furniture exists beneath the child, OR
       - `augment_partial`: a matching candidate exists beneath the child, but is severely partial
         (very few views or strongly truncated height, e.g. a 4-view 35cm armchair mislabeled `rug`).
  3. Underlying RGB-D Geometry Gate: `room_rgbd_fused.ply` must contain real non-child 3D points
     filling the vertical space between `z_floor` and the child's bottom (prevents text hallucination).

When a ticket passes all three gates, runs targeted SAM 3 (+ DINOv3) ONLY on the top-K widest-context
keyframes observing the anchor child(ren), geometrically anchors recalled 3D observations directly
under the child, and either creates a new `ObjectInstance` or augments the partial candidate in-place.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gc
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from scenedex.datasets.base import BaseRGBDDataset
from scenedex.geometry.transforms import compute_sharpness
from scenedex.pipeline.dinov3_encoder import DINOv3Encoder
from scenedex.pipeline.instance_clustering import (
    Observation3D,
    fit_gravity_aligned_obb,
    keep_largest_spatial_component,
    lift_detection_to_3d,
    statistical_outlier_filter,
    voxel_downsample,
)
from scenedex.pipeline.sam3_segmenter import SAM3Segmenter
from scenedex.pipeline.stage3_profiler import normalize_category_label, obb_world_z_extent_m
from scenedex.schema import ObjectInstance, ObjectProfile, SceneMap

# Targeted SAM 3 prompt bank per canonical supporting furniture category.
SUPPORT_FURNITURE_PROMPTS: dict[str, tuple[str, ...]] = {
    "armchair": ("armchair", "chair", "sofa"),
    "chair": ("chair", "armchair", "dining chair", "office chair"),
    "office chair": ("office chair", "chair", "armchair"),
    "dining chair": ("dining chair", "chair", "armchair"),
    "lounge chair": ("armchair", "chair", "sofa"),
    "accent chair": ("armchair", "chair"),
    "sofa": ("sofa", "armchair", "couch", "bench"),
    "couch": ("sofa", "couch", "armchair"),
    "bed": ("bed", "sofa"),
    "table": ("table", "dining table", "coffee table", "desk", "side table"),
    "dining table": ("dining table", "table", "desk"),
    "coffee table": ("coffee table", "table", "side table", "ottoman"),
    "side table": ("side table", "nightstand", "table", "coffee table"),
    "end table": ("side table", "nightstand", "table"),
    "console table": ("console table", "table", "cabinet", "desk"),
    "desk": ("desk", "table", "dining table"),
    "nightstand": ("nightstand", "cabinet", "side table", "dresser"),
    "cabinet": ("cabinet", "dresser", "sideboard", "nightstand", "shelf"),
    "sideboard": ("cabinet", "sideboard", "dresser", "table"),
    "dresser": ("dresser", "cabinet", "nightstand"),
    "shelf": ("shelf", "bookshelf", "cabinet"),
    "bookshelf": ("bookshelf", "shelf", "cabinet"),
    "bookcase": ("bookshelf", "shelf", "cabinet"),
    "wardrobe": ("wardrobe", "cabinet"),
    "bench": ("bench", "ottoman", "sofa", "chair"),
    "ottoman": ("ottoman", "bench", "stool", "coffee table"),
    "stool": ("stool", "chair", "ottoman"),
    "countertop": ("countertop", "cabinet", "table", "desk"),
    "vanity": ("cabinet", "vanity", "table"),
    "bathroom vanity": ("cabinet", "vanity", "table"),
    "fireplace": ("fireplace", "cabinet"),
}

_SUPPORT_FAMILY_MAP: dict[str, str] = {
    "armchair": "seating",
    "chair": "seating",
    "office chair": "seating",
    "dining chair": "seating",
    "lounge chair": "seating",
    "accent chair": "seating",
    "sofa": "seating",
    "couch": "seating",
    "loveseat": "seating",
    "bench": "seating",
    "ottoman": "seating",
    "stool": "seating",
    "bed": "bed",
    "mattress": "bed",
    "daybed": "bed",
    "table": "table",
    "dining table": "table",
    "coffee table": "table",
    "side table": "table",
    "end table": "table",
    "console table": "table",
    "desk": "table",
    "work table": "table",
    "countertop": "table",
    "cabinet": "storage",
    "nightstand": "storage",
    "dresser": "storage",
    "wardrobe": "storage",
    "sideboard": "storage",
    "shelf": "storage",
    "bookshelf": "storage",
    "bookcase": "storage",
    "vanity": "storage",
    "bathroom vanity": "storage",
    "fireplace": "fireplace",
}

_MIN_COMPLETE_HEIGHT_M: dict[str, float] = {
    "seating": 0.56,
    "bed": 0.40,
    "table": 0.36,
    "storage": 0.38,
    "fireplace": 0.60,
}

# Ordered longest-first for fallback extraction from legacy prose spatial descriptions
_SUPPORT_TEXT_KEYWORDS: tuple[str, ...] = tuple(
    sorted(SUPPORT_FURNITURE_PROMPTS.keys(), key=len, reverse=True)
)


def support_family(category: str | None) -> str | None:
    """Map a normalized object category into a coarse physical support family."""
    norm = normalize_category_label(category)
    if not norm:
        return None
    if norm in _SUPPORT_FAMILY_MAP:
        return _SUPPORT_FAMILY_MAP[norm]
    for key, fam in _SUPPORT_FAMILY_MAP.items():
        if key in norm:
            return fam
    return None


def extract_support_cue(obj: ObjectInstance) -> tuple[str | None, str | None]:
    """Return `(canonical_support_category, support_relation)` if `obj` rests on/inside furniture.

    Prefers structured Stage 3 fields (`supported_by_category`, `support_relation`); falls back to
    explicit English prose (`resting on an upholstered armchair`) for legacy profiled objects.
    """
    ex = obj.extra or {}
    raw_sup = normalize_category_label(ex.get("supported_by_category"))
    raw_rel = str(ex.get("support_relation") or "").strip().lower()

    if raw_sup:
        if raw_sup in {"floor", "ground", "wall", "ceiling", "air"}:
            return None, None
        rel = raw_rel if raw_rel in {"on", "inside"} else ("on" if raw_rel in {"", "none"} else None)
        if rel is None:
            return None, None
        if raw_sup in SUPPORT_FURNITURE_PROMPTS:
            return raw_sup, rel
        # Substring fallback for qualified categories like "upholstered armchair" or "wooden desk"
        for kw in _SUPPORT_TEXT_KEYWORDS:
            if re.search(rf"\b{re.escape(kw)}\b", raw_sup):
                return kw, rel
        return None, None

    # Gentle prose fallback for legacy Stage 3 profiles lacking `supported_by_category`
    texts = [
        str(obj.profile.spatial_relation or ""),
        str(obj.profile.description or ""),
        str(obj.profile.state or ""),
    ]
    combined = " ".join(t for t in texts if t).lower()
    if not combined:
        return None, None

    m = re.search(
        r"\b(?:resting|placed|sitting|lying|standing|draped|positioned|set|stored)\s+"
        r"(on(?:\s+top\s+of)?|in(?:side)?)\s+(?:a|an|the)\s+([a-z][a-z\s-]{2,36})",
        combined,
    )
    if not m:
        return None, None
    rel_tok = "inside" if m.group(1).startswith("in") else "on"
    phrase = m.group(2)
    for kw in _SUPPORT_TEXT_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", phrase):
            return kw, rel_tok
    return None, None


@dataclass
class MissingSupportTicket:
    """Validated work order to recall a missing or severely truncated supporting piece of furniture."""

    ticket_id: str
    support_category: str
    support_family: str
    prompts: list[str]
    mode: str  # "recall_missing" | "augment_partial"
    child_ids: list[str]
    anchor_xy: list[float]  # [x, y] in world meters
    anchor_z_lo: float  # minimum bottom Z of anchor child(ren)
    anchor_z_hi: float  # maximum top Z of anchor child(ren)
    child_span_xy_m: float
    floating_height_m: float
    underlying_points_count: int
    underlying_z_span_m: float
    candidate_frame_ids: list[str] = field(default_factory=list)
    existing_target_id: str | None = None
    existing_target_views: int = 0
    existing_target_height_m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _obj_world_z_bounds(obj: ObjectInstance) -> tuple[float, float]:
    c = obj.obb.center_array()
    hz = 0.5 * obb_world_z_extent_m(obj)
    return float(c[2] - hz), float(c[2] + hz)


def _obj_world_xy_span(obj: ObjectInstance) -> float:
    corners = obj.obb.corners()
    dx = float(corners[:, 0].max() - corners[:, 0].min())
    dy = float(corners[:, 1].max() - corners[:, 1].min())
    return max(dx, dy, 0.10)


def _count_underlying_rgbd_points(
    room_pts: np.ndarray | None,
    child_objs: list[ObjectInstance],
    anchor_xy: np.ndarray,
    anchor_z_lo: float,
    z_floor: float,
    radius_m: float,
) -> tuple[int, float]:
    """Count non-child real RGB-D points inside the cylinder beneath the anchor child(ren)."""
    if room_pts is None or len(room_pts) == 0:
        return 0, 0.0
    pts = np.asarray(room_pts[:, :3], dtype=np.float64)
    z_lo_lim = z_floor + 0.04
    z_hi_lim = anchor_z_lo + 0.08
    if z_hi_lim <= z_lo_lim + 0.05:
        return 0, 0.0

    dxy2 = (pts[:, 0] - anchor_xy[0]) ** 2 + (pts[:, 1] - anchor_xy[1]) ** 2
    in_cyl = (dxy2 <= radius_m ** 2) & (pts[:, 2] >= z_lo_lim) & (pts[:, 2] <= z_hi_lim)
    if not np.any(in_cyl):
        return 0, 0.0
    sub = pts[in_cyl]

    # Exclude points inside any anchor child's own 3D AABB (with 3cm margin)
    keep = np.ones(len(sub), dtype=bool)
    for ch in child_objs:
        corners = ch.obb.corners()
        c_lo = corners.min(axis=0) - 0.03
        c_hi = corners.max(axis=0) + 0.03
        in_ch = (
            (sub[:, 0] >= c_lo[0])
            & (sub[:, 0] <= c_hi[0])
            & (sub[:, 1] >= c_lo[1])
            & (sub[:, 1] <= c_hi[1])
            & (sub[:, 2] >= c_lo[2])
            & (sub[:, 2] <= c_hi[2])
        )
        keep &= ~in_ch

    rem = sub[keep]
    if len(rem) < 10:
        return int(len(rem)), 0.0
    z_span = float(np.percentile(rem[:, 2], 95) - np.percentile(rem[:, 2], 5))
    return int(len(rem)), z_span


def detect_missing_support_tickets(
    scene_map: SceneMap,
    *,
    z_floor: float,
    room_pts: np.ndarray | None = None,
    min_floating_height_m: float = 0.14,
    max_floating_height_m: float = 1.85,
    min_underlying_pts: int = 120,
    min_underlying_z_span_m: float = 0.14,
    partial_max_views: int = 6,
    max_tickets: int = 5,
) -> list[MissingSupportTicket]:
    """Identify triple-gated missing or severely partial supporting furniture tickets."""
    if not scene_map.objects:
        return []

    objs = list(scene_map.objects)
    z_bounds = {o.instance_id: _obj_world_z_bounds(o) for o in objs}
    xy_spans = {o.instance_id: _obj_world_xy_span(o) for o in objs}
    centers = {o.instance_id: o.obb.center_array() for o in objs}

    raw_tickets: list[MissingSupportTicket] = []

    for child in objs:
        if (child.extra or {}).get("stage5_fixture"):
            continue
        sup_cat, sup_rel = extract_support_cue(child)
        if not sup_cat or sup_rel not in {"on", "inside"}:
            continue
        sup_fam = support_family(sup_cat)
        if not sup_fam:
            continue

        # Never let a large piece of furniture spawn a same-family supporter underneath itself
        child_fam = support_family(child.profile.category)
        child_span = xy_spans[child.instance_id]
        if child_fam == sup_fam and child_span >= 0.55:
            continue

        # Gate 1: 3D physical floating height above room floor
        cz_lo, cz_hi = z_bounds[child.instance_id]
        float_h = cz_lo - float(z_floor)
        if float_h < min_floating_height_m or float_h > max_floating_height_m:
            continue

        cc = centers[child.instance_id]

        # Gate 2: Check whether a healthy or severely partial supporter already exists beneath child
        healthy_found = False
        best_partial: tuple[float, ObjectInstance, int, float] | None = None
        min_full_h = _MIN_COMPLETE_HEIGHT_M.get(sup_fam, 0.40)

        for cand in objs:
            if cand.instance_id == child.instance_id:
                continue
            cand_fam = support_family(cand.profile.category)
            # Accept matching support family OR any valid physical table/storage/seating/bed directly underneath
            if cand_fam != sup_fam:
                # Allow table <-> storage compatibility (e.g. nightstand vs side table) when directly underneath
                if not ({cand_fam, sup_fam} <= {"table", "storage"}):
                    continue
            cand_c = centers[cand.instance_id]
            cand_span = xy_spans[cand.instance_id]
            dxy = float(np.linalg.norm(cand_c[:2] - cc[:2]))
            max_r = max(0.75, 0.55 * (child_span + cand_span))
            if dxy > max_r:
                continue
            kz_lo, kz_hi = z_bounds[cand.instance_id]
            # Must overlap vertically below or around child's bottom
            if kz_lo > cz_lo + 0.18:
                continue
            cand_h = max(0.0, kz_hi - kz_lo)
            cand_views = int((cand.extra or {}).get("merged_views", len(cand.observed_frame_ids or [])))
            sunk_below_floor = (kz_lo < z_floor - 0.18)
            is_fixture = bool((cand.extra or {}).get("stage5_fixture"))

            if is_fixture or (cand_views > partial_max_views and cand_h >= min_full_h and not sunk_below_floor and kz_hi >= cz_lo - 0.30):
                healthy_found = True
                break

            # Candidate matches semantic family & XY neighborhood, but is severely partial/truncated
            if best_partial is None or dxy < best_partial[0]:
                best_partial = (dxy, cand, cand_views, cand_h)

        if healthy_found:
            continue

        # Gate 3: Underlying real RGB-D point-cloud existence verification (anti-hallucination guard)
        search_r = max(0.60, 0.5 * child_span + 0.35)
        if room_pts is not None and len(room_pts) > 0:
            n_pts, z_span = _count_underlying_rgbd_points(
                room_pts, [child], cc[:2], cz_lo, float(z_floor), search_r
            )
            if n_pts < min_underlying_pts or z_span < min_underlying_z_span_m:
                continue
        else:
            n_pts, z_span = 0, float_h

        mode = "augment_partial" if best_partial is not None else "recall_missing"
        ex_id = best_partial[1].instance_id if best_partial is not None else None
        ex_views = best_partial[2] if best_partial is not None else 0
        ex_h = round(best_partial[3], 3) if best_partial is not None else 0.0
        prompts = list(SUPPORT_FURNITURE_PROMPTS.get(sup_cat, (sup_cat,)))

        raw_tickets.append(
            MissingSupportTicket(
                ticket_id=f"recall_{len(raw_tickets)+1:02d}_{sup_cat.replace(' ', '_')}",
                support_category=sup_cat,
                support_family=sup_fam,
                prompts=prompts,
                mode=mode,
                child_ids=[child.instance_id],
                anchor_xy=[round(float(cc[0]), 4), round(float(cc[1]), 4)],
                anchor_z_lo=round(float(cz_lo), 4),
                anchor_z_hi=round(float(cz_hi), 4),
                child_span_xy_m=round(float(child_span), 3),
                floating_height_m=round(float(float_h), 3),
                underlying_points_count=n_pts,
                underlying_z_span_m=round(float(z_span), 3),
                candidate_frame_ids=list(dict.fromkeys(child.observed_frame_ids or [])),
                existing_target_id=ex_id,
                existing_target_views=ex_views,
                existing_target_height_m=ex_h,
            )
        )

    if not raw_tickets:
        return []

    # Merge nearby tickets pointing to the same support family (e.g. 3 pillows on 1 missing bed)
    merged: list[MissingSupportTicket] = []
    for t in raw_tickets:
        placed = False
        t_xy = np.asarray(t.anchor_xy, dtype=np.float64)
        for m in merged:
            if m.support_family != t.support_family:
                continue
            m_xy = np.asarray(m.anchor_xy, dtype=np.float64)
            merge_r = 1.35 if m.support_family == "bed" else 0.95
            same_target = (
                m.existing_target_id is not None
                and t.existing_target_id is not None
                and m.existing_target_id == t.existing_target_id
            )
            if same_target or float(np.linalg.norm(t_xy - m_xy)) <= merge_r:
                n_prev = len(m.child_ids)
                m.child_ids = list(dict.fromkeys(m.child_ids + t.child_ids))
                m.candidate_frame_ids = list(dict.fromkeys(m.candidate_frame_ids + t.candidate_frame_ids))
                m.prompts = list(dict.fromkeys(m.prompts + t.prompts))
                w_xy = (m_xy * n_prev + t_xy) / float(n_prev + 1)
                m.anchor_xy = [round(float(w_xy[0]), 4), round(float(w_xy[1]), 4)]
                m.anchor_z_lo = round(min(m.anchor_z_lo, t.anchor_z_lo), 4)
                m.anchor_z_hi = round(max(m.anchor_z_hi, t.anchor_z_hi), 4)
                m.child_span_xy_m = round(max(m.child_span_xy_m, t.child_span_xy_m), 3)
                m.underlying_points_count = max(m.underlying_points_count, t.underlying_points_count)
                m.underlying_z_span_m = round(max(m.underlying_z_span_m, t.underlying_z_span_m), 3)
                if m.existing_target_id is None and t.existing_target_id is not None:
                    m.mode = "augment_partial"
                    m.existing_target_id = t.existing_target_id
                    m.existing_target_views = t.existing_target_views
                    m.existing_target_height_m = t.existing_target_height_m
                placed = True
                break
        if not placed:
            merged.append(t)

    merged.sort(
        key=lambda x: (
            1 if x.mode == "augment_partial" else 0,
            len(x.child_ids),
            x.underlying_points_count,
        ),
        reverse=True,
    )
    for idx, t in enumerate(merged[:max_tickets], 1):
        t.ticket_id = f"recall_{idx:02d}_{t.support_category.replace(' ', '_')}"
    return merged[:max_tickets]


def _select_anchor_keyframes(
    ticket: MissingSupportTicket,
    dataset: BaseRGBDDataset,
    bundles_dir: Path | None,
    *,
    max_frames: int = 12,
) -> list[tuple[int, str]]:
    """Pick up to `max_frames` diverse keyframes where the anchor child has generous space beneath it."""
    frames_by_id = {str(f.frame_id): i for i, f in enumerate(dataset.frames)}
    anchor_3d = np.array([ticket.anchor_xy[0], ticket.anchor_xy[1], ticket.anchor_z_lo], dtype=np.float64)

    # Pull view geometry from Stage 2/3 bundles when available to prefer frames with open space below child
    view_info_by_fid: dict[str, dict[str, Any]] = {}
    if bundles_dir is not None:
        for cid in ticket.child_ids:
            bp = bundles_dir / cid / "views_bundle.json"
            if not bp.is_file():
                continue
            try:
                b = json_load_safe(bp)
                for v in b.get("views") or []:
                    fid = str(v.get("frame_id") or "")
                    if fid and fid not in view_info_by_fid:
                        view_info_by_fid[fid] = v
            except Exception:
                pass

    scored: list[tuple[float, float, int, str]] = []
    seen_fids: set[str] = set()
    for fid in ticket.candidate_frame_ids:
        fid_s = str(fid)
        if fid_s in seen_fids or fid_s not in frames_by_id:
            continue
        seen_fids.add(fid_s)
        f_idx = frames_by_id[fid_s]
        f = dataset[f_idx]
        vdir = f.pose_c2w[:3, 3] - anchor_3d
        dist = float(np.linalg.norm(vdir))
        az = float(np.degrees(np.arctan2(vdir[1], vdir[0])))

        # Prefer mid-range views (1.1m..3.5m) where the full supporting furniture fits cleanly in frame
        dist_score = 1.0 if (1.0 <= dist <= 3.6) else max(0.25, 1.0 - 0.25 * abs(dist - 2.0))
        below_room_score = 0.65
        vi = view_info_by_fid.get(fid_s)
        if vi and vi.get("xyxy") and vi.get("img_wh"):
            _, _, _, y2 = vi["xyxy"]
            _, H = vi["img_wh"]
            below_frac = max(0.0, (float(H) - float(y2)) / max(float(H), 1.0))
            # Frames with >= 22% image height visible below the child show the full furniture base/legs!
            below_room_score = min(1.5, 0.35 + 3.2 * below_frac)
        sharp_bonus = 1.0
        if vi and vi.get("sharpness"):
            sharp_bonus = min(1.4, float(max(vi["sharpness"], 10.0)) ** 0.12 / 1.5)
        scored.append((dist_score * below_room_score * sharp_bonus, az, f_idx, fid_s))

    if not scored:
        return []

    scored.sort(key=lambda x: x[0], reverse=True)
    # Greedy azimuth-diverse selection so we get front + left + right perspectives of the furniture
    picked: list[tuple[int, str]] = []
    picked_az: list[float] = []
    remaining = list(scored)
    while remaining and len(picked) < max_frames:
        if not picked_az:
            best = remaining.pop(0)
        else:
            best_i = 0
            best_val = -1.0
            for i, (sc, az, _, _) in enumerate(remaining):
                min_daz = min(min(abs(az - pa), 360.0 - abs(az - pa)) for pa in picked_az)
                div_bonus = 0.55 + 0.45 * min(1.0, min_daz / 35.0)
                val = sc * div_bonus
                if val > best_val:
                    best_val = val
                    best_i = i
            best = remaining.pop(best_i)
        picked.append((best[2], best[3]))
        picked_az.append(best[1])
    return picked


def json_load_safe(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def _obs_matches_support_ticket(
    obs: Observation3D,
    ticket: MissingSupportTicket,
    child_objs: list[ObjectInstance],
    other_healthy_objs: list[ObjectInstance],
    z_floor: float,
) -> bool:
    """Strictly verify that a recalled 3D observation physically anchors beneath the ticket's child(ren)."""
    pts = np.asarray(obs.points_w, dtype=np.float64)
    if len(pts) < 40:
        return False

    p_lo = np.percentile(pts, 4, axis=0)
    p_hi = np.percentile(pts, 96, axis=0)
    o_ext = p_hi - p_lo
    o_xy_span = float(max(o_ext[0], o_ext[1]))
    o_h = float(o_ext[2])
    if o_xy_span < 0.25 or o_h < 0.16 or o_xy_span > 3.6:
        return False

    # Vertical plausibility: must reach near/below the child bottom and sit reasonably above/near floor
    if float(p_hi[2]) < ticket.anchor_z_lo - 0.35:
        return False
    if float(p_lo[2]) > ticket.anchor_z_lo + 0.12:
        return False
    if float(p_lo[2]) < z_floor - 0.35:
        # Trim sunken noise later, but reject observations completely floating below the room
        if float(p_hi[2]) < z_floor + 0.15:
            return False

    # Horizontal proximity to anchor XY: either anchor lies near/inside obs XY footprint or within 0.45m
    ax, ay = ticket.anchor_xy[0], ticket.anchor_xy[1]
    d_pt_xy = np.hypot(pts[:, 0] - ax, pts[:, 1] - ay)
    min_xy = float(np.percentile(d_pt_xy, 5))
    ctr_xy = float(np.hypot(float(obs.centroid[0]) - ax, float(obs.centroid[1]) - ay))
    max_ctr = 1.65 if ticket.support_family == "bed" else max(1.10, 0.65 * o_xy_span + 0.35)
    if min_xy > 0.45 or ctr_xy > max_ctr:
        return False

    # Reject if observation is actually just re-segmenting the child itself!
    for ch in child_objs:
        ch_c = ch.obb.center_array()
        ch_span = _obj_world_xy_span(ch)
        ch_h = obb_world_z_extent_m(ch)
        if (
            float(np.linalg.norm(obs.centroid - ch_c)) < 0.22
            and o_xy_span <= ch_span * 1.28
            and o_h <= ch_h * 1.35
        ):
            return False

    # Reject if observation heavily duplicates an unrelated existing healthy furniture piece
    o_vol = max(1e-4, float(np.prod(np.maximum(o_ext, 0.05))))
    for other in other_healthy_objs:
        corners = other.obb.corners()
        c_lo, c_hi = corners.min(axis=0), corners.max(axis=0)
        inter = np.maximum(0.0, np.minimum(p_hi, c_hi) - np.maximum(p_lo, c_lo))
        v_inter = float(np.prod(inter))
        if v_inter <= 0.0:
            continue
        other_vol = max(1e-4, float(np.prod(np.maximum(c_hi - c_lo, 0.05))))
        if v_inter / min(o_vol, other_vol) >= 0.62:
            return False

    return True


def _next_instance_id(scene_map: SceneMap, category: str) -> str:
    max_num = 0
    for o in scene_map.objects:
        m = re.match(r"obj_(\d+)_", o.instance_id)
        if m:
            max_num = max(max_num, int(m.group(1)))
    slug = re.sub(r"[^a-z0-9]+", "_", category.strip().lower()).strip("_") or "furniture"
    return f"obj_{max_num + 1:03d}_{slug}"


def execute_targeted_support_recall(
    *,
    stage2_map: SceneMap,
    stage2_dir: Path,
    dataset: BaseRGBDDataset,
    observations: list[Observation3D],
    tickets: list[MissingSupportTicket],
    z_floor: float,
    sam3_weights: str | Path = "playground/Pretrained/sam3",
    dinov3_weights: str | Path = "playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m",
    device: str = "cuda",
    bundles_dir: Path | None = None,
    max_frames_per_ticket: int = 12,
    recall_score_thresh: float = 0.20,
    min_recalled_views: int = 2,
) -> dict[str, Any]:
    """Run targeted SAM 3 + DINOv3 recall on validated missing-support tickets and update `stage2_map`."""
    report: dict[str, Any] = {
        "tickets_attempted": len(tickets),
        "recalled_ids": [],
        "augmented_ids": [],
        "results": [],
    }
    if not tickets:
        return report

    obj_by_id = {o.instance_id: o for o in stage2_map.objects}
    next_obs_id = (max((int(ob.obs_id) for ob in observations), default=-1) + 1)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    segmenter = SAM3Segmenter(
        weights_dir=sam3_weights,
        device=device,
        score_threshold=recall_score_thresh,
    )
    encoder = DINOv3Encoder(
        weights_dir=dinov3_weights,
        device=device,
    )

    try:
        # Cache RGB/depth reads across tickets if multiple tickets share keyframes
        for ticket in tickets:
            child_objs = [obj_by_id[cid] for cid in ticket.child_ids if cid in obj_by_id]
            excluded_ids = set(ticket.child_ids)
            if ticket.existing_target_id:
                excluded_ids.add(ticket.existing_target_id)
            other_healthy = [
                o
                for o in stage2_map.objects
                if o.instance_id not in excluded_ids
                and support_family(o.profile.category) is not None
            ]

            selected_frames = _select_anchor_keyframes(
                ticket,
                dataset,
                bundles_dir=bundles_dir,
                max_frames=max_frames_per_ticket,
            )
            matched_obs: list[Observation3D] = []
            for f_idx, f_id in selected_frames:
                frame = dataset[f_idx]
                rgb = frame.load_rgb()
                depth_m = frame.load_depth_m(match_rgb_size=False, min_confidence=1)
                if depth_m is None:
                    continue
                sharp = compute_sharpness(rgb)
                dets = segmenter.segment_image(
                    rgb,
                    prompts=ticket.prompts,
                    frame_idx=f_idx,
                    frame_id=frame.frame_id,
                    score_threshold=recall_score_thresh,
                )
                if not dets:
                    continue
                feats = encoder.encode_detections(rgb, dets)

                # Keep at most the single best geometrically anchored observation per keyframe
                frame_cands: list[tuple[float, Observation3D]] = []
                for det, feat in zip(dets, feats):
                    obs = lift_detection_to_3d(
                        obs_id=next_obs_id,
                        det=det,
                        dino_feat=feat,
                        frame=frame,
                        rgb_u8=rgb,
                        depth_m=depth_m,
                        sharpness=sharp,
                    )
                    if obs is None:
                        continue
                    if not _obs_matches_support_ticket(obs, ticket, child_objs, other_healthy, z_floor):
                        continue
                    # Score candidate by prompt relevance + detection score + vertical height plausibility
                    p_hi_z = float(np.percentile(obs.points_w[:, 2], 95))
                    p_lo_z = float(np.percentile(obs.points_w[:, 2], 5))
                    h_obs = max(0.0, p_hi_z - p_lo_z)
                    exact_bonus = 1.18 if det.label.strip().lower() == ticket.support_category else 1.0
                    cand_score = float(det.score) * exact_bonus * (0.6 + min(0.8, h_obs))
                    frame_cands.append((cand_score, obs))
                    next_obs_id += 1

                if frame_cands:
                    frame_cands.sort(key=lambda x: x[0], reverse=True)
                    best_obs = frame_cands[0][1]
                    # Tag label with target canonical support category for clean Stage 4 matching
                    alt_existing = list(best_obs.alt_labels or [])
                    alt_names = {str(a[0]) if isinstance(a, tuple) else str(a) for a in alt_existing}
                    if best_obs.label not in alt_names:
                        alt_existing.append((best_obs.label, float(best_obs.score)))
                    if ticket.support_category not in alt_names:
                        alt_existing.append((ticket.support_category, float(best_obs.score)))
                    best_obs.alt_labels = alt_existing
                    best_obs.label = ticket.support_category
                    matched_obs.append(best_obs)

            if len(matched_obs) < min_recalled_views:
                report["results"].append(
                    {
                        "ticket_id": ticket.ticket_id,
                        "mode": ticket.mode,
                        "support_category": ticket.support_category,
                        "child_ids": ticket.child_ids,
                        "status": "insufficient_recalled_views",
                        "recalled_views": len(matched_obs),
                    }
                )
                print(
                    f"[stage3_recall] {ticket.ticket_id} ({ticket.support_category} under {ticket.child_ids}): "
                    f"only {len(matched_obs)}/{len(selected_frames)} matched views -> skipped.",
                    flush=True,
                )
                continue

            # Spatially filter matched observations to the tightest consistent cluster around median centroid
            ctrs = np.vstack([ob.centroid for ob in matched_obs])
            med_ctr = np.median(ctrs, axis=0)
            max_dev = 1.10 if ticket.support_family == "bed" else 0.70
            coherent_obs = [
                ob for ob in matched_obs if float(np.linalg.norm(ob.centroid[:2] - med_ctr[:2])) <= max_dev
            ]
            if len(coherent_obs) < min_recalled_views:
                coherent_obs = matched_obs

            # Fuse recalled 3D points, trim anything deeply below room floor, and denoise
            all_pts = np.vstack([ob.points_w for ob in coherent_obs]).astype(np.float64)
            all_cols = np.vstack([ob.colors_rgb for ob in coherent_obs]).astype(np.uint8)
            above_floor = all_pts[:, 2] >= (float(z_floor) - 0.08)
            if int(above_floor.sum()) >= 60:
                all_pts = all_pts[above_floor]
                all_cols = all_cols[above_floor]

            # If augmenting a partial target that already has valid above-floor points, blend gently ONLY if
            # the old points are not badly sunken noise (otherwise replace with the clean recalled views!)
            target_obj = obj_by_id.get(ticket.existing_target_id) if ticket.existing_target_id else None
            if target_obj is not None and target_obj.pointcloud_path:
                old_ply = stage2_dir / target_obj.pointcloud_path
                if old_ply.is_file() and len(coherent_obs) < max(4, ticket.existing_target_views * 2):
                    try:
                        pc_old = trimesh.load(str(old_ply), process=False)
                        old_pts = np.asarray(pc_old.vertices, dtype=np.float64)
                        old_cols = (
                            np.asarray(pc_old.colors, dtype=np.uint8)[:, :3]
                            if getattr(pc_old, "colors", None) is not None and len(pc_old.colors) == len(old_pts)
                            else np.full((len(old_pts), 3), 160, dtype=np.uint8)
                        )
                        valid_old = old_pts[:, 2] >= (float(z_floor) - 0.06)
                        if int(valid_old.sum()) >= 40:
                            # Keep only old points within 0.35m of recalled cloud
                            rec_tree = cKDTree(all_pts)
                            d_old, _ = rec_tree.query(old_pts[valid_old], k=1)
                            near_old = d_old <= 0.35
                            if int(near_old.sum()) >= 30:
                                all_pts = np.vstack([all_pts, old_pts[valid_old][near_old]])
                                all_cols = np.vstack([all_cols, old_cols[valid_old][near_old]])
                    except Exception:
                        pass

            all_pts, all_cols = voxel_downsample(all_pts, all_cols, voxel_size=0.015)
            all_pts, all_cols = statistical_outlier_filter(all_pts, all_cols, k=12, std_ratio=2.0)
            all_pts, all_cols = keep_largest_spatial_component(all_pts, all_cols, radius=0.09)
            if len(all_pts) < 60:
                report["results"].append(
                    {
                        "ticket_id": ticket.ticket_id,
                        "mode": ticket.mode,
                        "support_category": ticket.support_category,
                        "status": "too_few_fused_points",
                        "num_points": int(len(all_pts)),
                    }
                )
                continue

            new_obb = fit_gravity_aligned_obb(all_pts)
            new_fids = [str(ob.frame_id) for ob in coherent_obs]
            observations.extend(coherent_obs)

            obj_dir = stage2_dir / "assets" / "objects"
            obj_dir.mkdir(parents=True, exist_ok=True)

            if target_obj is not None:
                iid = target_obj.instance_id
                rel_ply = target_obj.pointcloud_path or f"assets/objects/{iid}.ply"
                trimesh.PointCloud(vertices=all_pts, colors=all_cols).export(str(stage2_dir / rel_ply))
                target_obj.pointcloud_path = rel_ply
                target_obj.obb = new_obb
                target_obj.observed_frame_ids = list(
                    dict.fromkeys(new_fids + list(target_obj.observed_frame_ids or []))
                )
                target_obj.profile.category = ticket.support_category
                ex = dict(target_obj.extra or {})
                ex["merged_views"] = len(target_obj.observed_frame_ids)
                ex["num_points_3d"] = int(len(all_pts))
                ex["support_recalled"] = True
                ex["support_recall_mode"] = "augment_partial"
                ex["support_recall_children"] = list(ticket.child_ids)
                ex["stage3_needs_reprofile"] = True
                target_obj.extra = ex
                report["augmented_ids"].append(iid)
                status_tag = "augmented"
            else:
                iid = _next_instance_id(stage2_map, ticket.support_category)
                rel_ply = f"assets/objects/{iid}.ply"
                trimesh.PointCloud(vertices=all_pts, colors=all_cols).export(str(stage2_dir / rel_ply))
                new_obj = ObjectInstance(
                    instance_id=iid,
                    obb=new_obb,
                    profile=ObjectProfile(
                        category=ticket.support_category,
                        fine_grained_name=ticket.support_category,
                        source="stage3_support_recall",
                    ),
                    pointcloud_path=rel_ply,
                    observed_frame_ids=list(dict.fromkeys(new_fids)),
                    extra={
                        "sam3_category": ticket.support_category,
                        "merged_views": len(set(new_fids)),
                        "total_detections": len(coherent_obs),
                        "num_points_3d": int(len(all_pts)),
                        "label_votes": {ticket.support_category: len(coherent_obs)},
                        "semantic_group": ticket.support_category,
                        "support_recalled": True,
                        "support_recall_mode": "recall_missing",
                        "support_recall_children": list(ticket.child_ids),
                        "stage3_needs_reprofile": True,
                    },
                )
                stage2_map.objects.append(new_obj)
                obj_by_id[iid] = new_obj
                report["recalled_ids"].append(iid)
                status_tag = "recalled"

            z_lo_n, z_hi_n = _obj_world_z_bounds(obj_by_id[iid])
            report["results"].append(
                {
                    "ticket_id": ticket.ticket_id,
                    "mode": ticket.mode,
                    "status": status_tag,
                    "instance_id": iid,
                    "support_category": ticket.support_category,
                    "child_ids": ticket.child_ids,
                    "recalled_views": len(coherent_obs),
                    "total_views": len(obj_by_id[iid].observed_frame_ids or []),
                    "num_points_3d": int(len(all_pts)),
                    "height_m": round(z_hi_n - z_lo_n, 3),
                }
            )
            print(
                f"[stage3_recall] {status_tag.upper()} {iid} ({ticket.support_category}) under {ticket.child_ids}: "
                f"+{len(coherent_obs)} views -> {len(obj_by_id[iid].observed_frame_ids or [])} total views, "
                f"{len(all_pts)} pts, H={z_hi_n - z_lo_n:.2f}m",
                flush=True,
            )
    finally:
        del segmenter
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    stage2_map.metadata = dict(stage2_map.metadata or {})
    stage2_map.metadata["stage3_support_recall"] = report
    stage2_map.save(stage2_dir)
    return report
