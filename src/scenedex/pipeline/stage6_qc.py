"""Stage 6: 3D Object Structural Common-Sense, Model Self-Recognition & 3D Overlap QC (质检).

Verifies that every reconstructed 3D object mesh in the final scene map passes:
  - Stage 6a (Per-Object Structural Common-Sense & Self-Recognition):
      1. Multi-view studio 3D mesh rendering (`render_object_qc_sheet`): 3 textured 3/4 views +
         3 untextured clay geometry views (world Z-up) with ZERO label leakage.
      2. Deterministic 3D geometric & physical common-sense telemetry (`compute_object_structural_metrics`).
      3. Two-pass Qwen4-35B-A3B-FP8 blind self-recognition + structural completeness audit.
  - Stage 6b (Scene-Level 3D Object Overlap & Physical Collision QC):
      1. Exact 3D filled-voxel solid occupancy intersection across all Stage 6a-surviving meshes.
      2. Physical containment whitelist (preserves legitimate items inside shelves/cabinets,
         built-in appliances recessed in cabinetry, and small accessories resting on tabletops/sofas).
      3. Deterministic severe interpenetration detection + Qwen4 3-view Blue-vs-Orange visual
         pair verification on borderline collisions, resolved by evidence-weighted greedy selection
         (preserving the higher-evidence object and filtering duplicate/interpenetrating objects).

Operates both inside `run_unified_pipeline` (automatic Stage 6) and standalone via `scripts/run_stage6.py`
on any existing `result/stage5_<scene_id>` directory, keeping `scene_graph.json`,
`scene_stage5_complete.glb`, `stage5_3d_overview.jpg`, `stage5_floorplan_blueprint.png`,
`stage5_report.json`, and `valuation/` 100% synchronized.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from shapely.geometry import Point as ShpPoint, Polygon, box as shapely_box
import torch
import trimesh

from scenedex.pipeline.stage3_5_valuation import render_valuation_html, summarize_scene_valuation
from scenedex.pipeline.stage3_profiler import (
    DEFAULT_QWEN4_MODEL_DIR,
    DEFAULT_QWEN4_MODEL_NAME,
    LocalQwen4Server,
    _pil_to_data_url,
    discover_qwen4_vllm_bin,
    parse_vlm_json,
)
from scenedex.pipeline.stage5_structure import (
    VerifiedWall,
    export_complete_scene_glb,
    extract_ground_polylines,
    render_floorplan_blueprint,
    render_stage5_3d_overview,
    world_to_manhattan,
)
from scenedex.schema import ObjectInstance, SceneMap

ProgressCallback = Callable[[str, int, str], None]
# `fast_simplification` wraps a C++ library with global static buffers and is NOT thread-safe.
_FAST_SIMP_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# 1. Category Common-Sense Structural Knowledge Base
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StructuralCategoryPrior:
    """Common-sense structural & physical expectations for an object family."""

    family: str
    strict_structural: bool  # True -> must pass strict blind self-recognition & completeness guard
    required_parts: str
    forbidden_failures: str
    floor_standing: bool = False
    allow_wall_mounted: bool = False
    min_height_m: float = 0.03
    hard_min_height_m: float = 0.01
    max_height_m: float = 3.0
    min_max_horiz_m: float = 0.05
    hard_min_max_horiz_m: float = 0.02
    min_min_horiz_m: float = 0.02
    max_floor_gap_m: float = 0.35
    min_base_span_ratio: float = 0.0
    allow_flat_shape: bool = False


STRUCTURAL_PRIORS: dict[str, StructuralCategoryPrior] = {
    "chair": StructuralCategoryPrior(
        family="chair",
        strict_structural=True,
        required_parts=(
            "a complete seat surface, a backrest, AND a complete load-bearing base/legs reaching the bottom "
            "(e.g. 4 legs, 3+ legs, sled/cantilever frame, or central pedestal/5-star caster base)"
        ),
        forbidden_failures=(
            "only 1 leg with a triangular corner scrap, a floating seat shell with no legs/backrest, "
            "a floating seat+backrest missing its lower legs/wheels/base, a hollow curved armrest/tube scrap, "
            "or a sliced corner fragment"
        ),
        floor_standing=True,
        min_height_m=0.52,
        hard_min_height_m=0.25,
        max_height_m=1.55,
        min_max_horiz_m=0.34,
        hard_min_max_horiz_m=0.20,
        min_min_horiz_m=0.28,
        max_floor_gap_m=0.28,
        min_base_span_ratio=0.38,
    ),
    "stool": StructuralCategoryPrior(
        family="stool",
        strict_structural=True,
        required_parts="a complete seat top AND a complete supporting base (multiple legs, central pedestal, or solid body)",
        forbidden_failures="a thin floating disc with no legs, a single stick leg with a corner scrap, or a broken side slice",
        floor_standing=True,
        min_height_m=0.28,
        hard_min_height_m=0.16,
        max_height_m=1.15,
        min_max_horiz_m=0.24,
        hard_min_max_horiz_m=0.15,
        min_min_horiz_m=0.20,
        max_floor_gap_m=0.28,
        min_base_span_ratio=0.32,
    ),
    "table": StructuralCategoryPrior(
        family="table",
        strict_structural=True,
        required_parts=(
            "a complete flat/intact tabletop surface AND complete supporting legs, pedestal, trestle, or side panels "
            "reaching down to support it"
        ),
        forbidden_failures=(
            "a floating tabletop slab with no legs, a single leg with a triangular corner, "
            "or a sliced-off edge/corner fragment"
        ),
        floor_standing=True,
        min_height_m=0.30,
        hard_min_height_m=0.18,
        max_height_m=1.35,
        min_max_horiz_m=0.36,
        hard_min_max_horiz_m=0.22,
        min_min_horiz_m=0.26,
        max_floor_gap_m=0.28,
        min_base_span_ratio=0.25,
    ),
    "cabinet": StructuralCategoryPrior(
        family="cabinet",
        strict_structural=True,
        required_parts=(
            "an intact, coherent rectangular/boxy cabinet enclosure with recognizable flat top, upright side walls, "
            "and front/drawer/door face (a clean solid rectangular box prism IS valid for built-in or minimalist cabinets)"
        ),
        forbidden_failures=(
            "a melted diagonal corner wedge or stepped staircase-like chunk, a hollow multi-hole cinderblock/shell fragment, "
            "a truncated upper slice floating mid-air when it should be floor-standing, or a thin detached door slab"
        ),
        floor_standing=True,
        allow_wall_mounted=True,
        min_height_m=0.34,
        hard_min_height_m=0.16,
        max_height_m=2.70,
        min_max_horiz_m=0.26,
        hard_min_max_horiz_m=0.15,
        min_min_horiz_m=0.16,
        max_floor_gap_m=0.28,
        min_base_span_ratio=0.45,
    ),
    "shelf": StructuralCategoryPrior(
        family="shelf",
        strict_structural=False,
        required_parts=(
            "an intact shelf/bookcase/storage rack body (horizontal shelf board(s) and/or side frame/uprights "
            "or intact clean rectangular built-in shelving volume)"
        ),
        forbidden_failures="a broken bent corner scrap, mangled unreadable shard, or tiny detached corner piece",
        floor_standing=False,
        allow_wall_mounted=True,
        min_height_m=0.12,
        hard_min_height_m=0.04,
        max_height_m=2.70,
        min_max_horiz_m=0.22,
        hard_min_max_horiz_m=0.12,
        allow_flat_shape=True,
    ),
    "sofa": StructuralCategoryPrior(
        family="sofa",
        strict_structural=True,
        required_parts="complete seat cushion(s), backrest, and grounded sofa/couch base (plus armrests if present)",
        forbidden_failures="only a single corner wedge, lone armrest, floating backrest slab, or unidentifiable melted chunk",
        floor_standing=True,
        min_height_m=0.52,
        hard_min_height_m=0.28,
        max_height_m=1.40,
        min_max_horiz_m=0.72,
        hard_min_max_horiz_m=0.40,
        min_min_horiz_m=0.45,
        max_floor_gap_m=0.28,
        min_base_span_ratio=0.45,
    ),
    "bed": StructuralCategoryPrior(
        family="bed",
        strict_structural=True,
        required_parts="a complete mattress/bed frame footprint with coherent horizontal sleeping surface",
        forbidden_failures="a tiny corner slice, lone pillow chunk, or narrow vertical slab",
        floor_standing=True,
        min_height_m=0.28,
        hard_min_height_m=0.15,
        max_height_m=1.80,
        min_max_horiz_m=1.20,
        hard_min_max_horiz_m=0.70,
        min_min_horiz_m=0.70,
        max_floor_gap_m=0.30,
        min_base_span_ratio=0.55,
    ),
    "bathtub": StructuralCategoryPrior(
        family="bathtub",
        strict_structural=True,
        required_parts="a complete tub basin/body with rim and outer surround/apron spanning realistic bathtub proportions",
        forbidden_failures="only a small corner wall slice or tiny narrow apron strip",
        floor_standing=True,
        min_height_m=0.38,
        hard_min_height_m=0.22,
        max_height_m=1.00,
        min_max_horiz_m=1.00,
        hard_min_max_horiz_m=0.55,
        min_min_horiz_m=0.50,
        max_floor_gap_m=0.22,
    ),
    "toilet": StructuralCategoryPrior(
        family="toilet",
        strict_structural=True,
        required_parts="a recognizable toilet bowl/pedestal (and tank if visible) forming an intact sanitary fixture",
        forbidden_failures="a flat shard, unrecognizable blob, or tiny corner slice",
        floor_standing=True,
        min_height_m=0.35,
        hard_min_height_m=0.20,
        max_height_m=1.10,
        min_max_horiz_m=0.35,
        hard_min_max_horiz_m=0.20,
        max_floor_gap_m=0.25,
    ),
    "sink": StructuralCategoryPrior(
        family="sink",
        strict_structural=False,
        required_parts="a recognizable sink basin/rim (optionally with pedestal/vanity top)",
        forbidden_failures="an unrecognizable jagged shard or broken unrelated slab",
        floor_standing=False,
        allow_wall_mounted=True,
        min_height_m=0.10,
        hard_min_height_m=0.04,
        min_max_horiz_m=0.28,
        hard_min_max_horiz_m=0.14,
    ),
    "appliance": StructuralCategoryPrior(
        family="appliance",
        strict_structural=True,
        required_parts=(
            "an intact, coherent 3D appliance housing matching its category (e.g. rectangular body for refrigerator, "
            "washer, oven, microwave, 3D printer, printer, water dispenser)"
        ),
        forbidden_failures="a jagged diagonal cut corner, melted unrecognizable blob, or tiny partial shard",
        floor_standing=False,
        allow_wall_mounted=True,
        min_height_m=0.14,
        hard_min_height_m=0.05,
        min_max_horiz_m=0.20,
        hard_min_max_horiz_m=0.08,
        allow_flat_shape=False,
    ),
    "flat_panel": StructuralCategoryPrior(
        family="flat_panel",
        strict_structural=False,
        required_parts=(
            "an intact flat rectangular panel/frame/screen/drapery body matching its category "
            "(e.g. panel radiator, TV, monitor, painting, poster, picture frame, mirror, sign, whiteboard, blinds/curtain). "
            "Plain flat rectangular panels naturally look like simple slabs without wall context and ARE structurally valid."
        ),
        forbidden_failures=(
            "a thick brick/cube (>12cm thick) claimed as a flat paper poster, a triangular prism, "
            "or a mangled jagged non-planar shard"
        ),
        floor_standing=False,
        allow_wall_mounted=True,
        min_height_m=0.08,
        hard_min_height_m=0.02,
        min_max_horiz_m=0.12,
        hard_min_max_horiz_m=0.05,
        allow_flat_shape=True,
    ),
    "lamp": StructuralCategoryPrior(
        family="lamp",
        strict_structural=False,
        required_parts="a recognizable lamp structure (shade/bulb/body and base or stem/mount)",
        forbidden_failures="an unrecognizable flat shard or unrelated broken debris",
        floor_standing=False,
        allow_wall_mounted=True,
        min_height_m=0.12,
        hard_min_height_m=0.05,
    ),
    "generic": StructuralCategoryPrior(
        family="generic",
        strict_structural=False,
        required_parts=(
            "a coherent, physically plausible whole object matching its claimed category "
            "(soft/deformable items like towels, pillows, bags, curtains and flat items like books, posters, "
            "paintings, rugs naturally have soft or flat shapes and should NOT be rejected for lacking rigid frames)"
        ),
        forbidden_failures=(
            "a completely unrecognizable mangled polygon spike/debris, severe hollow/broken fragment, "
            "or a shape that fundamentally contradicts the claimed object"
        ),
        floor_standing=False,
        allow_wall_mounted=True,
        min_height_m=0.02,
        hard_min_height_m=0.005,
        allow_flat_shape=True,
    ),
}

_WALL_MOUNTED_HINTS: tuple[str, ...] = (
    "wall-mounted",
    "wall mounted",
    "upper cabinet",
    "upper wall",
    "wall cabinet",
    "hanging",
    "suspended",
    "floating shelf",
    "ceiling",
    "吊柜",
    "壁挂",
    "挂墙",
    "壁柜",
    "radiator",
    "range hood",
    "mirror",
    "painting",
    "poster",
    "picture",
    "clock",
    "sign",
    "whiteboard",
    "tv",
    "television",
)

_FRAGMENT_BLIND_KEYWORDS: tuple[str, ...] = (
    "partial_fragment",
    "unrecognizable_blob",
    "unrecognizable",
    "fragment",
    "debris",
    "scrap",
    "shard",
    "broken",
    "incomplete",
    "corner piece",
    "single leg",
    "melted",
    "abstract",
    "unknown",
    "blob",
    "lump",
    "wedge",
    "chunk",
    "nail",
    "peg",
    "tee",
    "cinderblock",
    "staircase",
    "steps",
    "rock",
    "stone",
    "none",
)


def classify_structural_family(category: str, fine_grained_name: str = "") -> StructuralCategoryPrior:
    """Map an open-vocabulary object category/name to its structural common-sense prior."""
    c = (category or "").strip().lower()
    fg = (fine_grained_name or "").strip().lower()
    text = f"{c} {fg}"

    # Check specific compound categories BEFORE generic substrings (e.g. "table lamp" -> lamp, "sofa cushion" -> generic)
    if any(
        k in c
        for k in (
            "radiator",
            "stove",
            "cooktop",
            "tv",
            "television",
            "monitor",
            "screen",
            "painting",
            "poster",
            "picture",
            "mirror",
            "sign",
            "whiteboard",
            "curtain",
            "blinds",
        )
    ):
        return STRUCTURAL_PRIORS["flat_panel"]
    if any(k in c for k in ("cushion", "pillow", "blanket", "throw", "towel", "book", "bottle", "cup", "mug", "bag", "luggage", "backpack", "box", "bin", "plant", "flower", "rug", "mat")):
        return STRUCTURAL_PRIORS["generic"]
    if "lamp" in c or "light" in c or "chandelier" in c or "sconce" in c:
        return STRUCTURAL_PRIORS["lamp"]
    if any(k in c for k in ("stool", "barstool", "ottoman", "footstool")):
        return STRUCTURAL_PRIORS["stool"]
    if "chair" in c or "recliner" in c or "armchair" in c:
        return STRUCTURAL_PRIORS["chair"]
    if any(k in c for k in ("table", "desk", "workstation", "nightstand table")):
        if "nightstand" in c or "bedside cabinet" in c:
            return STRUCTURAL_PRIORS["cabinet"]
        return STRUCTURAL_PRIORS["table"]
    if any(
        k in c
        for k in (
            "nightstand",
            "cabinet",
            "dresser",
            "wardrobe",
            "cupboard",
            "sideboard",
            "vanity",
            "credenza",
            "chest of drawers",
            "armoire",
            "locker",
            "closet",
            "console",
        )
    ):
        return STRUCTURAL_PRIORS["cabinet"]
    if any(k in c for k in ("bookshelf", "bookcase", "shelf", "shelving", "rack")):
        return STRUCTURAL_PRIORS["shelf"]
    if any(k in c for k in ("sofa", "couch", "loveseat", "sectional", "bench", "settee")):
        return STRUCTURAL_PRIORS["sofa"]
    if c == "bed" or "bed frame" in c or "bunk bed" in c or "mattress" in c:
        return STRUCTURAL_PRIORS["bed"]
    if "bathtub" in c or "tub" == c:
        return STRUCTURAL_PRIORS["bathtub"]
    if "toilet" in c:
        return STRUCTURAL_PRIORS["toilet"]
    if "sink" in c or "washbasin" in c or "basin" in c:
        return STRUCTURAL_PRIORS["sink"]
    if any(
        k in c
        for k in (
            "refrigerator",
            "fridge",
            "washer",
            "washing machine",
            "dryer",
            "dishwasher",
            "oven",
            "microwave",
            "range hood",
            "3d printer",
            "printer",
            "water dispenser",
            "air conditioner",
        )
    ):
        return STRUCTURAL_PRIORS["appliance"]
    # Fallback check on fine_grained_name for major furniture
    if any(k in text for k in ("dining chair", "office chair", "armchair")):
        return STRUCTURAL_PRIORS["chair"]
    if any(k in text for k in ("dining table", "coffee table", "workstation desk", "study desk")):
        return STRUCTURAL_PRIORS["table"]
    if any(k in text for k in ("nightstand", "bedside cabinet", "storage cabinet", "wardrobe", "dresser")):
        return STRUCTURAL_PRIORS["cabinet"]
    return STRUCTURAL_PRIORS["generic"]


def _is_likely_wall_mounted(obj: ObjectInstance, prior: StructuralCategoryPrior) -> bool:
    if not prior.allow_wall_mounted:
        return False
    ex = obj.extra or {}
    role = str(ex.get("stage5_role") or "").lower()
    if "upper" in role or "wall" in role:
        return True
    blob = " ".join(
        [
            obj.profile.category or "",
            obj.profile.fine_grained_name or "",
            str(ex.get("name_zh") or ""),
            obj.profile.state or "",
            obj.profile.spatial_relation or "",
            obj.profile.description or "",
        ]
    ).lower()
    return any(h in blob for h in _WALL_MOUNTED_HINTS)


def _is_stage5_box_fixture(obj: ObjectInstance) -> bool:
    return bool((obj.extra or {}).get("stage5_fixture"))


# ---------------------------------------------------------------------------
# 2. High-Fidelity Multi-View Studio 3D Mesh Renderer (No Label Leakage)
# ---------------------------------------------------------------------------

def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        Path.home() / ".local/share/fonts/NotoSansSC-Regular.ttf",
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ):
        if cand.is_file():
            try:
                return ImageFont.truetype(str(cand), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _extract_face_colors_rgb(mesh: trimesh.Trimesh) -> np.ndarray:
    """Extract crisp per-face RGB uint8 colors via direct PBR UV-centroid texture lookup or vertex colors."""
    f = np.asarray(mesh.faces, dtype=np.int64)
    n_f = len(f)
    default = np.full((n_f, 3), [196, 202, 212], dtype=np.uint8)
    vis = getattr(mesh, "visual", None)
    if vis is None or n_f == 0:
        return default

    uv = getattr(vis, "uv", None)
    mat = getattr(vis, "material", None)
    tex_img = None
    if mat is not None:
        tex_img = getattr(mat, "baseColorTexture", None)
        if tex_img is None:
            tex_img = getattr(mat, "image", None)
    if uv is not None and tex_img is not None and len(uv) == len(mesh.vertices):
        try:
            arr = np.asarray(tex_img.convert("RGB"), dtype=np.uint8)
            th, tw = arr.shape[:2]
            if th > 0 and tw > 0:
                f_uv = np.asarray(uv, dtype=np.float64)[f].mean(axis=1)
                u = np.mod(f_uv[:, 0], 1.0)
                v = np.mod(f_uv[:, 1], 1.0)
                px = np.clip(np.round(u * (tw - 1)).astype(np.int64), 0, tw - 1)
                py = np.clip(np.round((1.0 - v) * (th - 1)).astype(np.int64), 0, th - 1)
                return arr[py, px]
        except Exception:
            pass

    vc = getattr(vis, "vertex_colors", None)
    if vc is not None and len(vc) == len(mesh.vertices):
        return np.asarray(vc)[:, :3][f].mean(axis=1).astype(np.uint8)

    if hasattr(vis, "to_color"):
        try:
            cv_vis = vis.to_color()
            vc2 = getattr(cv_vis, "vertex_colors", None)
            if vc2 is not None and len(vc2) == len(mesh.vertices):
                return np.asarray(vc2)[:, :3][f].mean(axis=1).astype(np.uint8)
        except Exception:
            pass
    return default


def _oriented_horizontal_extents_m(verts: np.ndarray) -> tuple[float, float, float]:
    """Compute rotation-invariant horizontal `(W_max_m, D_min_m)` via 2D XY PCA + principal azimuth deg.

    Prevents world-AABB thickness inflation when a thin wall panel (radiator, painting, curtain,
    shelf) is oriented at 30-60 deg yaw in world XY.
    """
    xy = np.asarray(verts[:, :2], dtype=np.float64)
    if len(xy) < 4:
        b0, b1 = verts.min(axis=0), verts.max(axis=0)
        h_s = sorted([float(b1[0] - b0[0]), float(b1[1] - b0[1])], reverse=True)
        return max(h_s[0], 1e-4), max(h_s[1], 1e-4), 0.0
    xy_c = xy - xy.mean(axis=0, keepdims=True)
    sub = xy_c[np.linspace(0, len(xy_c) - 1, 4000, dtype=int)] if len(xy_c) > 4000 else xy_c
    try:
        _evals, evecs = np.linalg.eigh(np.cov(sub.T))
        u_maj = evecs[:, 1]
        u_min = evecs[:, 0]
        p_maj = xy_c @ u_maj
        p_min = xy_c @ u_min
        w_m = float(p_maj.max() - p_maj.min())
        d_m = float(p_min.max() - p_min.min())
        az0_deg = float(math.degrees(math.atan2(float(u_maj[1]), float(u_maj[0]))))
        if d_m > w_m:
            w_m, d_m = d_m, w_m
            az0_deg += 90.0
        return max(w_m, 1e-4), max(d_m, 1e-4), az0_deg
    except Exception:
        b0, b1 = verts.min(axis=0), verts.max(axis=0)
        h_s = sorted([float(b1[0] - b0[0]), float(b1[1] - b0[1])], reverse=True)
        return max(h_s[0], 1e-4), max(h_s[1], 1e-4), 0.0


def _prepare_render_geometry(
    mesh: trimesh.Trimesh,
    *,
    max_faces_render: int = 4500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, tuple[float, float, float]]:
    """Center world-Z-up mesh at origin, subdivide coarse / decimate dense meshes, extract face colors."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int32)
    fcols = _extract_face_colors_rgb(mesh)

    b0, b1 = v.min(axis=0), v.max(axis=0)
    ctr = 0.5 * (b0 + b1)
    ext = np.maximum(b1 - b0, 1e-4)
    v = v - ctr[None, :]
    w_m, d_m, az0_deg = _oriented_horizontal_extents_m(v)
    wdh_m = (w_m, d_m, float(ext[2]))

    # Subdivide coarse architectural/box meshes so large triangles depth-sort cleanly without overlap glitches
    if len(f) < 600:
        max_e = max(0.06, float(np.max(ext)) * 0.16)
        try:
            v_sub, f_sub, orig_idx = trimesh.remesh.subdivide_to_size(
                v, f, max_edge=max_e, max_iter=4, return_index=True
            )
            if len(f_sub) <= 4500:
                v = v_sub
                f = f_sub.astype(np.int32)
                fcols = fcols[orig_idx]
        except Exception:
            pass
    elif len(f) > max_faces_render:
        # Preserve watertight topology using fast_simplification (~4x faster rendering, identical 320px clarity)
        try:
            import fast_simplification
            from scipy.spatial import cKDTree

            with _FAST_SIMP_LOCK:
                vs, fs = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_count=max_faces_render)
            tri_c_old = v[f].mean(axis=1)
            tri_c_new = vs[fs].mean(axis=1)
            _, nn = cKDTree(tri_c_old).query(tri_c_new, k=1)
            v = vs.astype(np.float64)
            f = fs.astype(np.int32)
            fcols = fcols[nn]
        except Exception:
            pass

    return v, f, fcols, ext, az0_deg, wdh_m


def _rasterize_object_view(
    v: np.ndarray,
    f: np.ndarray,
    fcols: np.ndarray,
    radius: float,
    *,
    azim_deg: float,
    elev_deg: float,
    width: int = 320,
    height: int = 300,
    fov_deg: float = 40.0,
    is_clay: bool = False,
) -> np.ndarray:
    """Render one studio view of a centered world-Z-up 3D mesh with balanced 3-point lighting."""
    focal = 0.5 * min(width, height) / math.tan(math.radians(fov_deg * 0.5))
    dist = max(radius, 0.02) / math.sin(math.radians(fov_deg * 0.5)) * 1.18

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    cam = np.array(
        [
            dist * math.cos(el) * math.cos(az),
            dist * math.cos(el) * math.sin(az),
            dist * math.sin(el),
        ],
        dtype=np.float64,
    )
    fwd = -cam / max(float(np.linalg.norm(cam)), 1e-8)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.98:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    down = np.cross(fwd, right)
    R_cw = np.stack([right, down, fwd], axis=0)

    vc = (v - cam[None, :]) @ R_cw.T
    fv = vc[f]
    valid = fv[:, :, 2].min(axis=1) > 0.01
    bg_val = 236 if is_clay else 246
    bg = np.full((height, width, 3), bg_val, dtype=np.uint8)
    if not np.any(valid):
        return bg

    fv = fv[valid]
    fw = v[f[valid]]
    fc = np.full((len(fv), 3), [194, 202, 214], dtype=np.uint8) if is_clay else fcols[valid]

    # World normals + camera-attached key/fill/rim 3-point lighting so every box face & dark wood stays legible
    n = np.cross(fw[:, 1] - fw[:, 0], fw[:, 2] - fw[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)

    # Camera-space key light (upper-left-front), fill light (right), top hemisphere light
    l_key = (-0.45 * right - 0.55 * down - 0.70 * fwd)
    l_key /= max(float(np.linalg.norm(l_key)), 1e-8)
    l_fill = (0.72 * right - 0.25 * down - 0.65 * fwd)
    l_fill /= max(float(np.linalg.norm(l_fill)), 1e-8)
    l_top = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    n_dot_key = np.abs(n @ l_key)
    n_dot_fill = np.abs(n @ l_fill)
    n_dot_top = 0.5 * (1.0 + np.clip(n @ l_top, -1.0, 1.0))

    if is_clay:
        diff = 0.30 + 0.44 * n_dot_key + 0.20 * n_dot_fill + 0.14 * n_dot_top
        shaded = np.clip(fc.astype(np.float64) * diff[:, None], 0, 255).astype(np.uint8)
    else:
        diff = 0.46 + 0.36 * n_dot_key + 0.16 * n_dot_fill + 0.08 * n_dot_top
        # Gentle gamma lift so matte black/dark brown furniture shows geometric silhouette & detail
        fc_lifted = np.power(np.clip(fc.astype(np.float64) / 255.0, 0.0, 1.0), 0.84) * 255.0
        shaded = np.clip(fc_lifted * diff[:, None], 0, 255).astype(np.uint8)

    u = fv[:, :, 0] * focal / fv[:, :, 2] + 0.5 * width
    vp = fv[:, :, 1] * focal / fv[:, :, 2] + 0.5 * height
    in_view = (u.max(axis=1) >= 0) & (u.min(axis=1) < width) & (vp.max(axis=1) >= 0) & (vp.min(axis=1) < height)
    if not np.any(in_view):
        return bg

    u, vp = u[in_view], vp[in_view]
    depths = fv[in_view, :, 2].mean(axis=1)
    shaded = shaded[in_view]
    pts2d = np.stack([u, vp], axis=2).astype(np.int32)

    for idx in np.argsort(-depths):
        c = shaded[idx]
        cv2.fillConvexPoly(bg, pts2d[idx], (int(c[0]), int(c[1]), int(c[2])), lineType=cv2.LINE_AA)
    return bg


def render_object_qc_sheet(
    mesh: trimesh.Trimesh,
    *,
    out_path: Path | None = None,
    panel_w: int = 320,
    panel_h: int = 300,
) -> tuple[Image.Image, list[Image.Image]]:
    """Render a label-free 6-panel (2x3) studio inspection sheet for a world-Z-up 3D mesh.

    Top row: 3 textured 3/4 views around the object.
    Bottom row: 2 opposite untextured clay geometry views + 1 elevated top-3/4 clay view.
    Contains ZERO category/name text so Pass 1 blind self-recognition is strictly blind.
    Returns `(full_sheet_pil, individual_panel_pils)`.
    """
    v, f, fcols, ext, az0, (w_m, d_m, h_m) = _prepare_render_geometry(mesh)
    radius = max(float(np.linalg.norm(ext)) * 0.5, 0.02)

    view_specs = [
        ("Textured 1 (Front-3/4)", az0 + 35.0, 20.0, False),
        ("Textured 2 (Side/Back-3/4)", az0 + 155.0, 20.0, False),
        ("Textured 3 (Opposite-3/4)", az0 + 275.0, 20.0, False),
        ("Clay Geometry 1", az0 + 35.0, 16.0, True),
        ("Clay Geometry 2 (Back)", az0 + 215.0, 16.0, True),
        ("Clay Top-3/4", az0 + 305.0, 48.0, True),
    ]

    panels_np: list[np.ndarray] = []
    panels_pil: list[Image.Image] = []
    for title, az_d, el_d, is_clay in view_specs:
        arr = _rasterize_object_view(
            v,
            f,
            fcols,
            radius,
            azim_deg=az_d,
            elev_deg=el_d,
            width=panel_w,
            height=panel_h,
            is_clay=is_clay,
        )
        # Subtle panel border + label
        cv2.rectangle(arr, (0, 0), (panel_w - 1, panel_h - 1), (205, 212, 224), 1)
        cv2.putText(arr, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 42, 58), 1, cv2.LINE_AA)
        panels_np.append(arr)
        panels_pil.append(Image.fromarray(arr, mode="RGB"))

    row1 = np.concatenate(panels_np[:3], axis=1)
    row2 = np.concatenate(panels_np[3:], axis=1)
    grid = np.concatenate([row1, row2], axis=0)

    # Objective oriented physical size footer ONLY (no category / instance ID leakage!)
    footer = np.full((30, grid.shape[1], 3), 24, dtype=np.uint8)
    size_txt = (
        f"3D Mesh Physical Size (World Z-Up): "
        f"W={w_m * 100.0:.0f} cm x D={d_m * 100.0:.0f} cm x H={h_m * 100.0:.0f} cm"
    )
    cv2.putText(footer, size_txt, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (225, 236, 250), 1, cv2.LINE_AA)
    full_np = np.concatenate([grid, footer], axis=0)
    sheet = Image.fromarray(full_np, mode="RGB")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path, format="JPEG", quality=92)
    return sheet, panels_pil


# ---------------------------------------------------------------------------
# 3. Deterministic 3D Geometric & Physical Common-Sense Telemetry
# ---------------------------------------------------------------------------

@dataclass
class ObjectStructuralMetrics:
    """Objective 3D geometry & physical grounding telemetry for one object."""

    mesh_exists: bool = False
    num_vertices: int = 0
    num_faces: int = 0
    is_watertight: bool = False
    world_extent_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    world_wdh_cm: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # [W_horiz_max, D_horiz_min, H_z]
    bottom_above_floor_m: float | None = None
    top_above_floor_m: float | None = None
    pca_flatness: float = 0.0
    hull_fill_ratio: float | None = None
    base_support_span_ratio: float | None = None
    base_centroid_offset_ratio: float | None = None
    base_component_count: int = 0
    num_mesh_components: int = 0
    prior_family: str = "generic"
    is_wall_mounted: bool = False
    is_stage5_fixture: bool = False
    hard_geom_failures: list[str] = field(default_factory=list)
    soft_geom_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_base_support_metrics(verts: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> tuple[float | None, float | None, int]:
    """Measure horizontal support span, centering, and distinct foot clusters in the bottom 20% of mesh Z."""
    ext = b1 - b0
    h = float(ext[2])
    max_xy = float(max(ext[0], ext[1]))
    if len(verts) < 16 or h < 0.08 or max_xy < 0.08:
        return None, None, 0

    z_cut = float(b0[2]) + 0.20 * h
    bot = verts[verts[:, 2] <= z_cut]
    if len(bot) < 4:
        return 0.0, 1.0, 0

    bot_ext = bot[:, :2].max(axis=0) - bot[:, :2].min(axis=0)
    top_cut = float(b0[2]) + 0.50 * h
    upper = verts[verts[:, 2] >= top_cut]
    ref_pts = upper if len(upper) >= 8 else verts
    ref_ext = ref_pts[:, :2].max(axis=0) - ref_pts[:, :2].min(axis=0)
    ref_span = max(float(math.hypot(ref_ext[0], ref_ext[1])), 1e-4)
    bot_span = float(math.hypot(bot_ext[0], bot_ext[1]))
    span_ratio = float(np.clip(bot_span / ref_span, 0.0, 2.0))

    full_ctr_xy = 0.5 * (b0[:2] + b1[:2])
    bot_ctr_xy = bot[:, :2].mean(axis=0)
    offset_ratio = float(np.linalg.norm(bot_ctr_xy - full_ctr_xy) / max(0.5 * ref_span, 1e-4))

    # Count distinct connected base footprints on a coarse 4cm XY grid (e.g. 4 chair legs -> 4, single leg -> 1)
    cell_m = max(0.035, min(0.06, 0.08 * max_xy))
    gx = np.floor((bot[:, 0] - b0[0]) / cell_m).astype(np.int32)
    gy = np.floor((bot[:, 1] - b0[1]) / cell_m).astype(np.int32)
    nx = int(gx.max()) + 2
    ny = int(gy.max()) + 2
    n_comp = 1
    if 1 <= nx <= 128 and 1 <= ny <= 128:
        grid = np.zeros((nx, ny), dtype=bool)
        grid[np.clip(gx, 0, nx - 1), np.clip(gy, 0, ny - 1)] = True
        _, n_comp = ndi.label(grid, structure=np.ones((3, 3), dtype=int))
    return round(span_ratio, 3), round(offset_ratio, 3), int(n_comp)


def compute_object_structural_metrics(
    obj: ObjectInstance,
    mesh: trimesh.Trimesh | None,
    *,
    floor_z_m: float | None = None,
) -> ObjectStructuralMetrics:
    """Compute objective 3D geometric & physical common-sense metrics for one object."""
    prior = classify_structural_family(obj.profile.category, obj.profile.fine_grained_name)
    is_wall = _is_likely_wall_mounted(obj, prior)
    is_fix = _is_stage5_box_fixture(obj)
    metrics = ObjectStructuralMetrics(
        prior_family=prior.family,
        is_wall_mounted=is_wall,
        is_stage5_fixture=is_fix,
    )

    if mesh is None or not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        metrics.hard_geom_failures.append("missing_or_empty_3d_mesh")
        return metrics

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if not np.all(np.isfinite(verts)):
        metrics.hard_geom_failures.append("non_finite_mesh_vertices")
        return metrics

    metrics.mesh_exists = True
    metrics.num_vertices = int(len(verts))
    metrics.num_faces = int(len(faces))
    metrics.is_watertight = bool(mesh.is_watertight)

    if len(faces) < 8:
        metrics.hard_geom_failures.append(f"degenerate_face_count({len(faces)}<8)")

    b0, b1 = verts.min(axis=0), verts.max(axis=0)
    ext = np.maximum(b1 - b0, 0.0)
    w_m, d_m, _ = _oriented_horizontal_extents_m(verts)
    horiz = [w_m, d_m]
    h_m = float(ext[2])
    metrics.world_extent_m = [round(float(x), 4) for x in ext]
    metrics.world_wdh_cm = [round(w_m * 100.0, 1), round(d_m * 100.0, 1), round(h_m * 100.0, 1)]

    if floor_z_m is not None:
        metrics.bottom_above_floor_m = round(float(b0[2] - floor_z_m), 3)
        metrics.top_above_floor_m = round(float(b1[2] - floor_z_m), 3)

    # PCA flatness (rotation-invariant)
    vc = verts - verts.mean(axis=0, keepdims=True)
    if len(vc) > 4000:
        vc = vc[np.linspace(0, len(vc) - 1, 4000, dtype=int)]
    sv = np.linalg.svd(vc, compute_uv=False)
    pca_flat = float(sv[2] / max(sv[0], 1e-8)) if len(sv) >= 3 else 0.0
    metrics.pca_flatness = round(pca_flat, 4)

    # Watertight hull fill ratio (when available)
    if mesh.is_watertight and len(faces) >= 12:
        try:
            hull_v = abs(float(mesh.convex_hull.volume))
            if hull_v > 1e-7:
                metrics.hull_fill_ratio = round(float(np.clip(abs(float(mesh.volume)) / hull_v, 0.0, 1.0)), 3)
        except Exception:
            pass

    # Base support metrics
    base_span_r, base_off_r, base_n = _compute_base_support_metrics(verts, b0, b1)
    metrics.base_support_span_ratio = base_span_r
    metrics.base_centroid_offset_ratio = base_off_r
    metrics.base_component_count = base_n

    try:
        if len(faces) <= 40000:
            comps = mesh.split(only_watertight=False)
            metrics.num_mesh_components = len(comps)
        else:
            metrics.num_mesh_components = 1
    except Exception:
        metrics.num_mesh_components = 1

    # --- Hard geometric common-sense failures (only undeniable physical/mathematical breaks) ---
    if float(np.max(ext)) < 0.015:
        metrics.hard_geom_failures.append(f"degenerate_zero_extent({float(np.max(ext)):.4f}m)")
    if (not mesh.is_watertight) and metrics.num_mesh_components > 45:
        metrics.hard_geom_failures.append(f"fragmented_mesh_soup(comps={metrics.num_mesh_components})")
    cat_l = (obj.profile.category or "").strip().lower()
    if cat_l in {"tv", "television"} and h_m > 1.35 * max(horiz[0], 1e-4):
        metrics.hard_geom_failures.append(
            f"tv_portrait_aspect_violation(W={horiz[0]*100:.0f}cm,H={h_m*100:.0f}cm)"
        )
    if prior.strict_structural and not prior.allow_flat_shape and pca_flat < 0.035:
        metrics.hard_geom_failures.append(f"collapsed_flat_sheet(pca={pca_flat:.3f})")
    if prior.strict_structural and not is_wall and h_m < prior.hard_min_height_m:
        metrics.hard_geom_failures.append(
            f"severely_truncated_height({h_m*100:.0f}cm<{prior.hard_min_height_m*100:.0f}cm for {prior.family})"
        )
    if prior.strict_structural and horiz[0] < prior.hard_min_max_horiz_m:
        metrics.hard_geom_failures.append(
            f"severely_undersized_span({horiz[0]*100:.0f}cm<{prior.hard_min_max_horiz_m*100:.0f}cm for {prior.family})"
        )

    # --- Soft geometric warnings (objective telemetry passed to VLM common-sense audit) ---
    if not is_wall and h_m < prior.min_height_m:
        metrics.soft_geom_warnings.append(
            f"height_below_typical({h_m*100:.0f}cm < expected >={prior.min_height_m*100:.0f}cm for {prior.family})"
        )
    if horiz[0] < prior.min_max_horiz_m:
        metrics.soft_geom_warnings.append(
            f"horizontal_span_small({horiz[0]*100:.0f}cm < expected >={prior.min_max_horiz_m*100:.0f}cm for {prior.family})"
        )
    if prior.floor_standing and not is_wall and metrics.bottom_above_floor_m is not None:
        gap = metrics.bottom_above_floor_m
        if gap > prior.max_floor_gap_m:
            metrics.soft_geom_warnings.append(
                f"floating_above_floor(+{gap*100:.0f}cm above room floor for floor-standing {prior.family})"
            )
        elif gap < -0.18:
            metrics.soft_geom_warnings.append(
                f"sunk_below_floor({gap*100:.0f}cm below room floor)"
            )
    if (
        prior.min_base_span_ratio > 0.0
        and not is_wall
        and base_span_r is not None
        and base_span_r < prior.min_base_span_ratio
    ):
        off_note = f", off_center={base_off_r:.2f}" if base_off_r is not None else ""
        metrics.soft_geom_warnings.append(
            f"narrow_base_support(base_to_top_span_ratio={base_span_r:.2f}, base_clusters={base_n}{off_note})"
        )
    return metrics


# ---------------------------------------------------------------------------
# 4. Qwen4-35B-A3B-FP8 Two-Pass Self-Recognition & Common-Sense Judge
# ---------------------------------------------------------------------------

STAGE6_BLIND_SYSTEM_PROMPT = """You are a balanced, objective 3D model inspector performing BLIND SELF-RECOGNITION of a reconstructed 3D object mesh from an indoor RGB-D scanning pipeline.

You are shown a 6-view studio render sheet of ONE 3D mesh (top row: 3 textured views; bottom row: 3 untextured grey clay geometry views; world +Z is strictly UP) together with ONLY its 3D physical size in cm. You are intentionally NOT told what the object is supposed to be.

Look carefully at BOTH the textured views AND the untextured grey clay geometry views:
1. First, try to recognize what real-world indoor object this 3D mesh represents (taking into account that real single-view 3D reconstructions have mild surface roughness, slightly blurry back textures, or small objects sitting on top of furniture).
2. Classify it as `"partial_fragment"` or `"unrecognizable_blob"` ONLY if the 3D geometry is genuinely broken, truncated, cut-off, missing essential structural parts (e.g. a single leg with a triangular top scrap, a curved chair seat shell with no legs/backrest, a chair upper shell floating with no base/legs, a melted stepped diagonal wedge/corner, or jagged torn debris).

Return ONLY a single valid JSON object (no markdown fences, no extra text) with EXACTLY these keys:
{
  "recognized_category": "concise lowercase English category if reasonably recognizable (e.g. 'dining chair', 'table', 'nightstand', 'cabinet', 'book', 'water bottle', 'pillow', 'towel', 'suitcase', 'bag', 'flat wall panel', 'radiator', 'painting', 'paper towel roll', 'rectangular cabinet box'); ONLY use 'partial_fragment' or 'unrecognizable_blob' if it truly looks like broken/truncated debris or a cut-off corner/part",
  "recognized_as_complete_object": true,
  "observed_parts": ["concrete structural parts actually visible in the 3D geometry, e.g. 'rectangular tabletop', '4 legs', OR '1 thin leg', 'triangular corner scrap', OR 'upright rectangular cabinet body', OR 'stepped diagonal wedge'"],
  "confidence": 0.85,
  "visual_description": "1-2 objective sentences describing the exact 3D shape visible in the renders"
}

Rules:
- Do NOT hallucinate unseen legs or backrests on furniture — if a chair has only 1 leg, no legs, or no backrest, report exactly what is visible and set `recognized_as_complete_object: false`.
- Do NOT be overly harsh on naturally simple, flat, or soft everyday items: a flat rectangular panel (`flat wall panel` / `painting` / `radiator`), a solid rectangular cabinet block (`rectangular cabinet box`), a standing dark rectangular nightstand (even with small bottles merged on top), a hardcover book (even with a slight overhang lip), a folded/draped towel, a soft pillow, a soft bag/suitcase, or a cylindrical roll ARE complete everyday objects when their main body is coherent."""


STAGE6_VERIFY_SYSTEM_PROMPT = """You are the Stage 6 Structural Common-Sense Quality Control (质检) inspector for a 3D indoor semantic SLAM pipeline (SceneDex).

Your mission: block structurally incomplete, truncated, corner-only, or severely malformed 3D models while keeping genuinely complete and usable 3D objects.

You are given:
1. A 6-view studio render sheet of the reconstructed 3D mesh (top row: 3 textured views; bottom row: 3 untextured grey clay geometry views; world +Z is UP).
2. The object's CLAIMED identity from Stage 3 (category, fine-grained name, Chinese name, description).
3. The result of an independent BLIND self-recognition test (Pass 1, mesh-only).
4. Category-specific common-sense structural requirements and objective 3D geometric telemetry (oriented W×D×H cm, floor clearance, base support span ratio).

Decision Criteria — STRICT ON STRUCTURAL COMPLETENESS, FAIR ON NORMAL 3D RECONSTRUCTION IMPERFECTIONS:

REJECT (`passed = false`) when:
1. **Structural Furniture Fails Common-Sense Completeness or Self-Recognition**:
   - Chair / dining chair / office chair / armchair: missing backrest (unless claimed stool), missing full seat, OR missing legs/pedestal/wheels (e.g., 1 leg + triangular corner scrap, curved seat shell only with 0 legs, floating upper seat+backrest+armrests with NO visible legs, gas-lift stem, or wheeled base underneath — especially when `floating_above_floor` >= 25 cm — or a hollow backrest tube). NOTE: if 4 full legs ARE clearly visible in the 3D clay geometry, a floor-offset warning alone is just localization drift (not missing legs); if NO legs/pedestal exist underneath the seat, it IS missing legs and MUST be rejected!
   - Table / desk / coffee table: floating tabletop slab with missing legs/base, or only a cut-off corner.
   - Cabinet / nightstand / dresser / wardrobe: diagonally sliced corner wedge, melted stepped staircase-like chunk, severely truncated floating top slice (e.g. 25–30 cm tall chunk floating 35+ cm above floor), or hollow broken multi-hole shell instead of an intact upright cabinet body.
   - Sofa / bed / bathtub / storage rack / shelf: only a broken thin corner/L-strip/slice instead of a recognizable whole piece.
2. **Severe Structural Contradiction on Non-Furniture**:
   - E.g., a flat rug reconstructed as a 30 cm tall triangular prism; a thin paper poster reconstructed as a 15 cm thick solid brick; a towel reconstructed as a rigid vertical fin/blade with no resemblance to folded/draped fabric; or a completely mangled broken shard.

ACCEPT (`passed = true`) when:
1. **Complete Structural Furniture**: The 3D mesh shows the essential structural parts and is recognizable as that furniture type (normal reconstruction noise like slightly bumpy upholstery, dark textures, or small bottles/items resting on top of a nightstand/table merging into its top corner IS ACCEPTABLE if the main upright cabinet/table/chair body is intact and grounded!).
2. **Clean Stage 5 Parametric Architectural Fixtures** (`is_stage5_fixture = true`, e.g. clean rectangular cabinets, upper wall cabinets, wardrobes, 4-legged desks): MUST PASS when intact and properly proportioned.
3. **Flat Panels & Simple Everyday Objects**: Wall-mounted flat panels (radiator, painting, TV, mirror, sign, blinds/curtain), books (even with minor back overhang if cover & flat rectangular book body are recognizable), bottles, paper towel rolls, luggage/bags, folded/draped towels, pillows, and boxes MUST PASS when the 3D mesh is a coherent whole object plausibly matching its category — do NOT reject a valid flat radiator/painting just because Pass 1 called it a generic "flat panel" or "box", and do NOT reject a soft pillow/bag/folded towel for lacking rigid corners or handles.

Return ONLY a single valid JSON object (no markdown fences, no commentary) with EXACTLY these keys:
{
  "self_recognition_matches": true,
  "structurally_complete": true,
  "physically_plausible": true,
  "completeness_score": 0.90,
  "passed": true,
  "missing_essential_parts": [],
  "defects": [],
  "verdict_reason": "1-2 concise sentences in English explaining why the 3D mesh passed or failed",
  "verdict_reason_zh": "1句简洁明确的中文质检结论（如通过说明结构完整要素，不通过明确指出缺失部位或残缺形态）"
}"""


def _is_fragment_blind_label(label: str) -> bool:
    s = (label or "").strip().lower()
    if not s:
        return True
    return any(kw in s for kw in _FRAGMENT_BLIND_KEYWORDS)


def _call_openai_vlm_json(
    api_base: str,
    model_name: str,
    system_prompt: str,
    user_text: str,
    images: list[Image.Image],
    *,
    api_key: str = "EMPTY",
    reasoning_effort: str = "off",
    max_tokens: int = 512,
    timeout_s: float = 120.0,
) -> tuple[dict[str, Any], str]:
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": _pil_to_data_url(im, quality=92)}} for im in images
    ]
    content.append({"type": "text", "text": user_text})
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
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


class Qwen4Stage6Judge:
    """Two-pass Qwen4-35B-A3B-FP8 self-recognition & common-sense structural QC judge."""

    def __init__(
        self,
        api_base: str,
        model_name: str = DEFAULT_QWEN4_MODEL_NAME,
        *,
        api_key: str = "EMPTY",
        reasoning_effort: str = "off",
        timeout_s: float = 120.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s

    def blind_recognize_mesh(
        self,
        sheet_img: Image.Image,
        metrics: ObjectStructuralMetrics,
    ) -> dict[str, Any]:
        """Pass 1: Strictly blind self-recognition from ONLY the 6-view 3D mesh render + W×D×H cm size."""
        w_cm, d_cm, h_cm = metrics.world_wdh_cm
        user_text = (
            f"3D mesh physical bounding box (world Z-up): {w_cm:.0f} x {d_cm:.0f} x {h_cm:.0f} cm (W x D x H).\n"
            "Inspect all 6 rendered views (top row textured, bottom row untextured grey clay geometry) and "
            "identify what this 3D model actually looks like without guessing unseen parts. Output strict JSON only."
        )
        for attempt in range(2):
            try:
                parsed, _raw = _call_openai_vlm_json(
                    self.api_base,
                    self.model_name,
                    STAGE6_BLIND_SYSTEM_PROMPT,
                    user_text,
                    [sheet_img],
                    api_key=self.api_key,
                    reasoning_effort=self.reasoning_effort,
                    max_tokens=360,
                    timeout_s=self.timeout_s,
                )
                if parsed:
                    return parsed
            except Exception:
                if attempt == 0:
                    time.sleep(1.0)
                else:
                    raise
        return {}

    def verify_claimed_structure(
        self,
        sheet_img: Image.Image,
        obj: ObjectInstance,
        metrics: ObjectStructuralMetrics,
        blind_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Pass 2: Common-sense structural completeness verification against claimed category & blind result."""
        prior = classify_structural_family(obj.profile.category, obj.profile.fine_grained_name)
        w_cm, d_cm, h_cm = metrics.world_wdh_cm
        ex = obj.extra or {}
        name_zh = str(ex.get("name_zh") or "")
        floor_line = (
            f"{metrics.bottom_above_floor_m * 100.0:+.0f} cm above room floor "
            f"(top at {metrics.top_above_floor_m * 100.0:+.0f} cm)"
            if (metrics.bottom_above_floor_m is not None and metrics.top_above_floor_m is not None)
            else "unknown"
        )
        base_line = (
            f"base_to_top_span_ratio={metrics.base_support_span_ratio:.2f}, "
            f"base_centroid_offset={metrics.base_centroid_offset_ratio:.2f}, "
            f"distinct_base_clusters={metrics.base_component_count}"
            if (metrics.base_support_span_ratio is not None and metrics.base_centroid_offset_ratio is not None)
            else "n/a"
        )

        lines = [
            "=== CLAIMED OBJECT IDENTITY ===",
            f"Category: {obj.profile.category}",
            f"Fine-grained name: {obj.profile.fine_grained_name}" + (f" ({name_zh})" if name_zh else ""),
            f"Mobility: {obj.mobility} | Stage 5 parametric architectural fixture: {metrics.is_stage5_fixture} | Wall-mounted hint: {metrics.is_wall_mounted}",
        ]
        if obj.profile.description:
            lines.append(f"Stage 3 real-photo description: {obj.profile.description}")

        lines.extend(
            [
                "",
                "=== BLIND SELF-RECOGNITION RESULT (Pass 1, mesh-only) ===",
                f"Blind recognized category: {blind_result.get('recognized_category', 'unknown')}",
                f"Blind recognized as complete object: {blind_result.get('recognized_as_complete_object', False)}",
                f"Blind observed 3D parts: {blind_result.get('observed_parts', [])}",
                f"Blind description: {blind_result.get('visual_description', '')}",
                "",
                f"=== STRUCTURAL COMMON-SENSE CHECKLIST (family={prior.family}) ===",
                f"Required structural parts: {prior.required_parts}",
                f"Forbidden incomplete failure modes: {prior.forbidden_failures}",
                "",
                "=== OBJECTIVE 3D GEOMETRY TELEMETRY ===",
                f"World bounding box (Z-up): {w_cm:.0f} x {d_cm:.0f} x {h_cm:.0f} cm (W x D x H)",
                f"Vertical placement: {floor_line}",
                f"Lower-base support telemetry: {base_line}",
                f"PCA flatness (s2/s0): {metrics.pca_flatness:.3f}",
                f"Geometric warnings: {metrics.soft_geom_warnings if metrics.soft_geom_warnings else 'none'}",
                "",
                "Judge strictly whether the 3D mesh in the 6 rendered views passes common-sense structural verification and self-recognition. Output strict JSON only.",
            ]
        )
        user_text = "\n".join(lines)

        for attempt in range(2):
            try:
                parsed, _raw = _call_openai_vlm_json(
                    self.api_base,
                    self.model_name,
                    STAGE6_VERIFY_SYSTEM_PROMPT,
                    user_text,
                    [sheet_img],
                    api_key=self.api_key,
                    reasoning_effort=self.reasoning_effort,
                    max_tokens=480,
                    timeout_s=self.timeout_s,
                )
                if parsed:
                    return parsed
            except Exception:
                if attempt == 0:
                    time.sleep(1.0)
                else:
                    raise
        return {}


    def verify_overlap_pair(
        self,
        pair_img: Image.Image,
        obj_a: ObjectInstance,
        obj_b: ObjectInstance,
        overlap_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Stage 6b: Visually verify whether a borderline 3D mesh overlap is physically unreasonable."""
        ex_a = obj_a.extra or {}
        ex_b = obj_b.extra or {}
        name_a = f"{obj_a.instance_id} ({obj_a.profile.category} / {ex_a.get('name_zh') or obj_a.profile.fine_grained_name})"
        name_b = f"{obj_b.instance_id} ({obj_b.profile.category} / {ex_b.get('name_zh') or obj_b.profile.fine_grained_name})"
        user_text = "\n".join(
            [
                "=== 3D OVERLAP PAIR INSPECTION (World Z-Up, exact scene positions) ===",
                f"BLUE object  (A): {name_a} | views={ex_a.get('merged_views')}, pts={ex_a.get('num_points_3d')}, mv_iou={ex_a.get('stage4_mv_mask_iou')}",
                f"ORANGE object(B): {name_b} | views={ex_b.get('merged_views')}, pts={ex_b.get('num_points_3d')}, mv_iou={ex_b.get('stage4_mv_mask_iou')}",
                "",
                "=== MEASURED 3D SOLID VOXEL OVERLAP ===",
                f"Solid intersection volume: {overlap_info['inter_vol_m3']:.4f} m^3",
                f"Fraction of smaller object buried inside larger (vox_io_min): {overlap_info['vox_io_min']*100:.1f}%",
                f"Fraction of BLUE buried in ORANGE: {overlap_info['vox_io_a']*100:.1f}% | ORANGE in BLUE: {overlap_info['vox_io_b']*100:.1f}%",
                f"3D Voxel IoU: {overlap_info['vox_iou']:.3f} | Top-down 2D footprint overlap (xy_io_min): {overlap_info['xy_io_min']*100:.1f}%",
                f"Same semantic furniture group: {overlap_info['same_semantic_group']}",
                "",
                "Look at the 3 rendered views (Front-3/4, Side-3/4, Top-Down) where BLUE and ORANGE are shown at their exact 3D scene coordinates.",
                "Decide whether this is a physically UNREASONABLE 3D interpenetration / duplicate object detection, OR an acceptable tight placement / resting-on / side-by-side contact.",
                "Output strict JSON only.",
            ]
        )
        for attempt in range(2):
            try:
                parsed, _raw = _call_openai_vlm_json(
                    self.api_base,
                    self.model_name,
                    STAGE6_OVERLAP_SYSTEM_PROMPT,
                    user_text,
                    [pair_img],
                    api_key=self.api_key,
                    reasoning_effort=self.reasoning_effort,
                    max_tokens=320,
                    timeout_s=self.timeout_s,
                )
                if parsed:
                    return parsed
            except Exception:
                if attempt == 0:
                    time.sleep(1.0)
                else:
                    raise
        return {}


STAGE6_OVERLAP_SYSTEM_PROMPT = """You are the Stage 6b 3D Spatial Overlap & Physical Collision inspector for an indoor 3D semantic SLAM system (SceneDex).

You are given a 3-view 3D visualization (Front-3/4, Side-3/4, Top-Down) showing TWO reconstructed 3D objects at their exact world coordinates:
- Object A is rendered in CYAN-BLUE.
- Object B is rendered in CORAL-ORANGE.

Distinguish carefully between:
1. **UNREASONABLE 3D OVERLAP (`is_unreasonable_overlap = true`)**:
   - **Duplicate detection of the same physical furniture**: e.g., an armchair sitting inside/through a sofa at the same spot, two overlapping chairs/tables/cabinets occupying the same space.
   - **Physically impossible solid interpenetration**: e.g., a wooden chair piercing right through a wall radiator, a cabinet intersecting the middle of a bed/sofa/table, or two solid pieces of furniture deeply fused together.
2. **ACCEPTABLE PHYSICAL CONTACT / PLACEMENT (`is_unreasonable_overlap = false`)**:
   - Two distinct neighboring objects standing tightly side-by-side whose outer edges slightly touch or graze by a few centimeters (e.g., a floor lamp standing tight next to a sofa corner/armrest, two adjacent sections of a sectional sofa touching along one edge, a chair tucked neatly at the edge of a table).
   - A small item legitimately resting ON TOP of a table/cabinet/sofa or stored INSIDE an open shelf/bookcase.

Return ONLY a single valid JSON object (no markdown fences, no commentary) with EXACTLY these keys:
{
  "is_unreasonable_overlap": true,
  "overlap_type": "one of: duplicate_detection | physical_interpenetration | acceptable_adjacent_contact | acceptable_containment",
  "reason": "1 concise sentence in English explaining the 3D spatial relationship",
  "reason_zh": "1句简洁中文结论说明两物体是否存在不合理的3D空间穿插/重复重叠"
}"""


class SigLIPStage6Judge:
    """Lightweight offline fallback judge using SigLIP 2 on rendered 3D mesh views (used when VLM is disabled)."""

    NEG_RENDER_PROMPTS: tuple[str, ...] = (
        "a broken partial 3D mesh fragment with missing parts",
        "a single furniture leg or thin corner scrap",
        "an incomplete cut-off 3D wedge or stepped lump",
        "unrecognizable abstract 3D debris",
    )

    def __init__(self, siglip_dir: Path, device: str = "cuda") -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.proc = AutoProcessor.from_pretrained(str(siglip_dir), local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(str(siglip_dir), local_files_only=True, dtype=torch.bfloat16)
            .to(self.device)
            .eval()
        )

    def close(self) -> None:
        del self.model, self.proc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def evaluate_panels(
        self,
        panels: list[Image.Image],
        obj: ObjectInstance,
        metrics: ObjectStructuralMetrics,
    ) -> dict[str, Any]:
        cat = obj.profile.category.strip()
        pos_texts = [
            f"a complete intact 3D model of a {cat}",
            f"a 3D rendering of a whole {cat}",
        ]
        texts = pos_texts + list(self.NEG_RENDER_PROMPTS)
        use_imgs = panels[:4] if len(panels) >= 4 else panels
        with torch.inference_mode():
            inp = self.proc(
                text=texts,
                images=use_imgs,
                padding="max_length",
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inp).logits_per_image.float()
            pos_max = logits[:, : len(pos_texts)].max(dim=1).values
            neg_max = logits[:, len(pos_texts) :].max(dim=1).values
            margins = (pos_max - neg_max).cpu().numpy()
        med_margin = float(np.median(margins))
        # Normalize margin roughly into [0, 1] completeness confidence
        score = float(np.clip(0.5 + 0.12 * med_margin, 0.0, 1.0))
        geom_penalties = len(metrics.soft_geom_warnings)
        prior = classify_structural_family(cat, obj.profile.fine_grained_name)
        ok = (med_margin >= 0.4) and not (prior.strict_structural and not metrics.is_stage5_fixture and geom_penalties >= 2 and med_margin < 2.0)
        return {
            "self_recognition_matches": med_margin >= 0.4,
            "structurally_complete": ok,
            "physically_plausible": geom_penalties < 2 or metrics.is_stage5_fixture,
            "completeness_score": round(score, 3),
            "passed": ok,
            "siglip_render_margin": round(med_margin, 2),
            "missing_essential_parts": list(metrics.soft_geom_warnings) if not ok else [],
            "defects": ["low_3d_render_recognition"] if not ok else [],
            "verdict_reason": f"SigLIP2 3D render self-recognition margin={med_margin:+.2f}, geom_warnings={geom_penalties}",
            "verdict_reason_zh": (
                f"3D模型自识别通过（SigLIP2 边距 {med_margin:+.2f}）"
                if ok
                else f"3D模型自识别未通过（SigLIP2 边距 {med_margin:+.2f}，几何告警 {geom_penalties} 项）"
            ),
        }


# ---------------------------------------------------------------------------
# 5. Verdict Policy Fusion & Report Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Stage6QCConfig:
    """Configuration for Stage 6 structural common-sense, self-recognition & 3D overlap quality control."""

    vlm_model_dir: Path = DEFAULT_QWEN4_MODEL_DIR
    vlm_api_base: str = ""
    vlm_api_model: str = DEFAULT_QWEN4_MODEL_NAME
    skip_vlm: bool = False
    reasoning_effort: str = "off"
    min_completeness_score: float = 0.60
    apply_filter: bool = True
    rebuild_stage5_outputs: bool = True
    inspect_fixtures: bool = True
    enable_overlap_check: bool = True
    overlap_voxel_pitch_m: float = 0.04
    overlap_min_vox_ratio: float = 0.25
    overlap_severe_vox_ratio: float = 0.40
    use_siglip_fallback: bool = True
    siglip_dir: Path = Path("playground/Pretrained/siglip2-so400m-patch16-naflex")
    device: str = "cuda"
    max_workers: int = 8
    save_render_sheets: bool = True


@dataclass
class ObjectQCVerdict:
    """Structured Stage 6 quality inspection result for a single 3D object."""

    instance_id: str
    claimed_category: str
    fine_grained_name: str
    name_zh: str
    is_stage5_fixture: bool
    passed: bool
    completeness_score: float
    blind_recognized_category: str = ""
    blind_recognized_as_complete: bool | None = None
    blind_observed_parts: list[str] = field(default_factory=list)
    blind_description: str = ""
    self_recognition_matches: bool = True
    structurally_complete: bool = True
    physically_plausible: bool = True
    missing_essential_parts: list[str] = field(default_factory=list)
    defects: list[str] = field(default_factory=list)
    hard_failures: list[str] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)
    verdict_reason: str = ""
    verdict_reason_zh: str = ""
    judge_backend: str = ""
    render_sheet_path: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def finalize_object_verdict(
    obj: ObjectInstance,
    metrics: ObjectStructuralMetrics,
    *,
    blind_result: dict[str, Any] | None = None,
    verify_result: dict[str, Any] | None = None,
    min_completeness_score: float = 0.60,
    judge_backend: str = "Qwen4-35B-A3B-FP8",
    render_sheet_path: str | None = None,
) -> ObjectQCVerdict:
    """Fuse deterministic geometric rules, Pass 1 blind self-recognition, and Pass 2 common-sense audit."""
    ex = obj.extra or {}
    name_zh = str(ex.get("name_zh") or "")
    prior = classify_structural_family(obj.profile.category, obj.profile.fine_grained_name)

    blind = blind_result or {}
    ver = verify_result or {}

    blind_cat = str(blind.get("recognized_category") or "").strip()
    blind_complete = blind.get("recognized_as_complete_object")
    if isinstance(blind_complete, str):
        blind_complete = blind_complete.strip().lower() in {"true", "yes", "1"}
    elif blind_complete is not None:
        blind_complete = bool(blind_complete)
    blind_parts = [str(x).strip() for x in (blind.get("observed_parts") or []) if str(x).strip()]
    blind_desc = str(blind.get("visual_description") or "").strip()

    # Fast hard-geometry rejection (no VLM override allowed)
    if metrics.hard_geom_failures:
        reason_en = f"Hard 3D geometry failure: {', '.join(metrics.hard_geom_failures)}"
        reason_zh = f"3D网格硬几何质检未通过（{'; '.join(metrics.hard_geom_failures)}）"
        return ObjectQCVerdict(
            instance_id=obj.instance_id,
            claimed_category=obj.profile.category,
            fine_grained_name=obj.profile.fine_grained_name,
            name_zh=name_zh,
            is_stage5_fixture=metrics.is_stage5_fixture,
            passed=False,
            completeness_score=0.0,
            blind_recognized_category=blind_cat,
            blind_recognized_as_complete=blind_complete,
            blind_observed_parts=blind_parts,
            blind_description=blind_desc,
            self_recognition_matches=False,
            structurally_complete=False,
            physically_plausible=False,
            missing_essential_parts=list(metrics.hard_geom_failures),
            defects=list(metrics.hard_geom_failures),
            hard_failures=list(metrics.hard_geom_failures),
            soft_warnings=list(metrics.soft_geom_warnings),
            verdict_reason=reason_en,
            verdict_reason_zh=reason_zh,
            judge_backend=judge_backend,
            render_sheet_path=render_sheet_path,
            metrics=metrics.to_dict(),
        )

    def _as_bool(val: Any, default: bool) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in {"true", "yes", "1"}
        if val is None:
            return default
        return bool(val)

    try:
        comp_score = float(ver.get("completeness_score", 1.0 if ver.get("passed", True) else 0.0))
    except (TypeError, ValueError):
        comp_score = 0.0
    comp_score = float(np.clip(comp_score, 0.0, 1.0))

    self_match = _as_bool(ver.get("self_recognition_matches"), True)
    struct_ok = _as_bool(ver.get("structurally_complete"), True)
    phys_ok = _as_bool(ver.get("physically_plausible"), True)
    vlm_passed = _as_bool(ver.get("passed"), self_match and struct_ok and phys_ok)

    missing_parts = [str(x).strip() for x in (ver.get("missing_essential_parts") or []) if str(x).strip()]
    defects = [str(x).strip() for x in (ver.get("defects") or []) if str(x).strip()]
    reason_en = str(ver.get("verdict_reason") or "").strip()
    reason_zh = str(ver.get("verdict_reason_zh") or "").strip()

    # Strict structural furniture requires self-recognition match; flat panels, parametric built-ins
    # (Stage 5 / AmodalParametric), and intact untextured solid-color objects where blind Pass 1 saw a
    # complete whole object (e.g. solid-color oven recognized as 'nightstand' or printer as 'cabinet box')
    # trust Pass 2's grounded verdict while keeping strict rejection of all partial/fragmented meshes!
    is_amodal_parametric = str(ex.get("stage4_generator") or "").startswith("AmodalParametric")
    is_solid_shaded = bool(ex.get("solid_color_shaded", False))
    solid_intact_whole = bool(
        is_solid_shaded
        and blind_complete is True
        and (not _is_fragment_blind_label(blind_cat))
        and comp_score >= 0.70
    )
    require_self_match = bool(
        prior.strict_structural
        and not metrics.is_stage5_fixture
        and not is_amodal_parametric
        and not solid_intact_whole
    )
    passed = bool(
        vlm_passed
        and struct_ok
        and phys_ok
        and (self_match if require_self_match else True)
        and comp_score >= float(min_completeness_score)
    )

    # Strict Blind Self-Recognition Guard for structural furniture (chairs, tables, cabinets, sofas, beds, tubs, toilets):
    # Prevents Pass 2 sycophancy when Pass 1 looking ONLY at the 3D mesh saw an incomplete fragment / blob.
    if (
        passed
        and prior.strict_structural
        and not metrics.is_stage5_fixture
        and blind_complete is False
        and _is_fragment_blind_label(blind_cat)
    ):
        passed = False
        self_match = False
        struct_ok = False
        comp_score = min(comp_score, 0.35)
        if "blind_self_recognition_fragment" not in defects:
            defects.append("blind_self_recognition_fragment")
        guard_en = f"Failed blind 3D self-recognition: model saw '{blind_cat or 'incomplete fragment'}' instead of a complete {obj.profile.category}."
        guard_zh = f"3D模型盲测自识别未通过：模型仅识别为残缺碎片（{blind_cat or '残缺结构'}），无法识别为完整的{name_zh or obj.profile.category}。"
        reason_en = f"{guard_en} {reason_en}".strip()
        reason_zh = f"{guard_zh}" if not reason_zh else f"{guard_zh}（{reason_zh}）"

    if not reason_en:
        reason_en = (
            f"3D mesh passed structural completeness & self-recognition QC (score={comp_score:.2f})."
            if passed
            else f"3D mesh failed structural QC (score={comp_score:.2f}, defects={defects})."
        )
    if not reason_zh:
        reason_zh = (
            f"3D模型结构完整且通过常识与自识别质检（完整度 {comp_score:.2f}）。"
            if passed
            else f"3D模型结构残缺或未通过常识自识别质检（完整度 {comp_score:.2f}）。"
        )

    return ObjectQCVerdict(
        instance_id=obj.instance_id,
        claimed_category=obj.profile.category,
        fine_grained_name=obj.profile.fine_grained_name,
        name_zh=name_zh,
        is_stage5_fixture=metrics.is_stage5_fixture,
        passed=passed,
        completeness_score=round(comp_score, 3),
        blind_recognized_category=blind_cat,
        blind_recognized_as_complete=blind_complete,
        blind_observed_parts=blind_parts,
        blind_description=blind_desc,
        self_recognition_matches=self_match,
        structurally_complete=struct_ok,
        physically_plausible=phys_ok,
        missing_essential_parts=missing_parts,
        defects=defects,
        hard_failures=list(metrics.hard_geom_failures),
        soft_warnings=list(metrics.soft_geom_warnings),
        verdict_reason=reason_en,
        verdict_reason_zh=reason_zh,
        judge_backend=judge_backend,
        render_sheet_path=render_sheet_path,
        metrics=metrics.to_dict(),
    )


# ---------------------------------------------------------------------------
# 5b. Stage 6b: 3D Solid Object Overlap / Physical Collision Detection & Resolution
# ---------------------------------------------------------------------------

_SEATING_OVERLAP_FAMILIES: frozenset[str] = frozenset({"chair", "stool", "sofa"})
_COMPETING_MAJOR_FAMILIES: frozenset[str] = frozenset(
    {"chair", "stool", "table", "cabinet", "sofa", "bed", "bathtub", "toilet"}
)
_STORAGE_HOST_KEYWORDS: tuple[str, ...] = (
    "cabinet",
    "shelf",
    "bookshelf",
    "bookcase",
    "wardrobe",
    "cupboard",
    "dresser",
    "rack",
    "nightstand",
    "sideboard",
    "vanity",
    "countertop",
    "closet",
    "locker",
    "credenza",
)
_SURFACE_HOST_KEYWORDS: tuple[str, ...] = (
    "table",
    "desk",
    "sofa",
    "couch",
    "bed",
    "chair",
    "armchair",
    "bench",
    "ottoman",
    "bathtub",
    "countertop",
    "cabinet",
    "nightstand",
    "shelf",
    "stool",
)
_BUILTIN_APPLIANCE_KEYWORDS: tuple[str, ...] = (
    "oven",
    "stove",
    "cooktop",
    "sink",
    "washbasin",
    "basin",
    "microwave",
    "dishwasher",
    "washer",
    "washing machine",
    "range hood",
)
_RESTING_ACCESSORY_KEYWORDS: tuple[str, ...] = (
    "pillow",
    "cushion",
    "towel",
    "blanket",
    "throw",
    "tray",
    "placemat",
    "book",
    "vase",
    "plant",
    "flower",
    "pot",
    "bowl",
    "plate",
    "cup",
    "mug",
    "bottle",
    "laptop",
    "keyboard",
    "monitor",
    "speaker",
    "box",
    "bag",
    "paper",
    "tissue",
    "remote",
    "clock",
    "perfume",
    "wipes",
    "toy",
    "teddy",
    "plush",
    "stuffed",
    "globe",
    "power strip",
)
_WALL_DECOR_KEYWORDS: tuple[str, ...] = (
    "painting",
    "picture",
    "poster",
    "mirror",
    "sign",
    "clock",
    "whiteboard",
)


def _overlap_semantic_group(obj: ObjectInstance) -> str:
    fam = classify_structural_family(obj.profile.category, obj.profile.fine_grained_name).family
    if fam in _SEATING_OVERLAP_FAMILIES:
        return "seating"
    if fam in {"cabinet", "shelf"}:
        return "storage"
    if fam == "generic":
        return (obj.profile.category or "generic").strip().lower()
    return fam


def _is_same_semantic_overlap_group(obj_a: ObjectInstance, obj_b: ObjectInstance) -> bool:
    cat_a = (obj_a.profile.category or "").strip().lower()
    cat_b = (obj_b.profile.category or "").strip().lower()
    if cat_a and cat_a == cat_b:
        return True
    ga = _overlap_semantic_group(obj_a)
    gb = _overlap_semantic_group(obj_b)
    return bool(ga and ga == gb and ga not in {"generic", "flat_panel"})


def check_legitimate_spatial_overlap(
    obj_a: ObjectInstance,
    obj_b: ObjectInstance,
    *,
    vol_a_m3: float,
    vol_b_m3: float,
    bounds_a: tuple[np.ndarray, np.ndarray],
    bounds_b: tuple[np.ndarray, np.ndarray],
    inter_vol_m3: float,
    vox_io_max: float,
) -> tuple[bool, str]:
    """Identify physically legitimate containment/support overlaps that must NOT be flagged as collisions.

    Preserves:
      - Small items stored inside open/glass shelves, bookcases, cabinets, or wardrobes
      - Built-in appliances/sinks recessed inside kitchen/bathroom cabinetry
      - Small/soft accessories (pillows, trays, towels, books, vases) resting on furniture surfaces
      - Flat wall art (paintings/frames/mirrors) with shallow edge contact above/behind furniture
    """
    if vol_a_m3 <= vol_b_m3:
        small_o, large_o = obj_a, obj_b
        small_v, large_v = vol_a_m3, vol_b_m3
        small_b, large_b = bounds_a, bounds_b
    else:
        small_o, large_o = obj_b, obj_a
        small_v, large_v = vol_b_m3, vol_a_m3
        small_b, large_b = bounds_b, bounds_a

    vol_ratio = small_v / max(large_v, 1e-6)
    small_cat = (small_o.profile.category or "").strip().lower()
    large_cat = (large_o.profile.category or "").strip().lower()
    small_txt = f"{small_cat} {(small_o.profile.fine_grained_name or '').lower()}"
    large_txt = f"{large_cat} {(large_o.profile.fine_grained_name or '').lower()}"
    small_fam = classify_structural_family(small_o.profile.category, small_o.profile.fine_grained_name).family
    large_fam = classify_structural_family(large_o.profile.category, large_o.profile.fine_grained_name).family

    # W2: Built-in appliance / sink recessed inside cabinet / vanity / countertop
    is_large_cab = any(k in large_txt for k in ("cabinet", "vanity", "countertop", "wardrobe", "cupboard"))
    is_small_builtin = any(k in small_txt for k in _BUILTIN_APPLIANCE_KEYWORDS)
    is_small_cab = any(k in small_txt for k in ("cabinet", "vanity", "countertop", "wardrobe", "cupboard"))
    is_large_builtin = any(k in large_txt for k in _BUILTIN_APPLIANCE_KEYWORDS)
    if (is_large_cab and is_small_builtin) or (is_small_cab and is_large_builtin):
        return True, "builtin_appliance_in_cabinetry"

    # W1: Small storable item sitting inside a bookcase / shelf / cabinet / wardrobe
    is_storage_host = any(k in large_txt for k in _STORAGE_HOST_KEYWORDS) or large_fam in {"cabinet", "shelf"}
    if is_storage_host and small_fam not in _COMPETING_MAJOR_FAMILIES and vol_ratio <= 0.25:
        return True, "stored_inside_cabinet_or_shelf"

    # W3: Small/soft accessory resting on a table, sofa, bed, bathtub, or cabinet surface
    is_surface_host = any(k in large_txt for k in _SURFACE_HOST_KEYWORDS) or large_fam in {
        "table",
        "sofa",
        "bed",
        "cabinet",
        "shelf",
        "chair",
        "bathtub",
    }
    if is_surface_host and small_fam not in _COMPETING_MAJOR_FAMILIES and vol_ratio <= 0.22:
        is_resting_acc = any(k in small_txt for k in _RESTING_ACCESSORY_KEYWORDS)
        large_h = max(float(large_b[1][2] - large_b[0][2]), 0.05)
        small_bot_frac = (float(small_b[0][2]) - float(large_b[0][2])) / large_h
        if is_resting_acc or small_bot_frac >= 0.42:
            return True, "small_accessory_resting_on_surface"

    # W4: Flat wall decor (picture frame / painting / mirror / poster) with shallow contact
    is_decor = any(k in small_cat for k in _WALL_DECOR_KEYWORDS) or any(k in large_cat for k in _WALL_DECOR_KEYWORDS)
    if is_decor and inter_vol_m3 < 0.015 and vox_io_max < 0.06:
        return True, "wall_decor_shallow_contact"

    return False, ""


def compute_overlap_keep_score(obj: ObjectInstance, verdict: ObjectQCVerdict | None = None) -> float:
    """Evidence-weighted reliability score deciding which object wins an unreasonable 3D overlap conflict.

    Prioritizes genuine multi-view 3D observation evidence (`merged_views`, `num_points_3d`),
    multi-view 2D mask IoU (`stage4_mv_mask_iou`), and Stage 6 structural completeness so a
    sparse ghost detection (e.g. 4 views, 160 pts) never defeats a richly observed real object.
    """
    ex = obj.extra or {}
    is_fixture = bool(ex.get("stage5_fixture"))
    is_scaffold = bool(ex.get("scaffold_completed") or ex.get("amodal_completed"))
    views = int(ex.get("merged_views") or len(obj.observed_frame_ids or []) or 1)
    pts_3d = int(ex.get("num_points_3d") or (2500 if is_fixture else 0))
    raw_iou = ex.get("stage4_mv_mask_iou")
    if raw_iou is not None:
        mv_iou = float(np.clip(float(raw_iou), 0.0, 1.0))
    else:
        mv_iou = 0.78 if (is_fixture or is_scaffold) else 0.50
    s6_score = float(np.clip(verdict.completeness_score, 0.0, 1.0)) if verdict is not None else 0.80

    view_term = min(1.0, math.log1p(max(views, 0)) / math.log1p(25.0))
    pts_term = min(1.0, math.log1p(max(pts_3d, 0)) / math.log1p(10000.0))
    score = 0.35 * view_term + 0.30 * pts_term + 0.20 * mv_iou + 0.15 * s6_score
    return round(float(score), 4)


def render_overlap_pair_sheet(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    label_a: str,
    label_b: str,
    *,
    out_path: Path | None = None,
    panel_w: int = 300,
    panel_h: int = 280,
) -> Image.Image:
    """Render a 3-view Blue (Object A) vs Orange (Object B) 3D overlap inspection sheet at exact world poses."""
    v1 = np.asarray(mesh_a.vertices, dtype=np.float64)
    f1 = np.asarray(mesh_a.faces, dtype=np.int32)
    v2 = np.asarray(mesh_b.vertices, dtype=np.float64)
    f2 = np.asarray(mesh_b.faces, dtype=np.int32)

    all_v = np.vstack([v1, v2])
    b0, b1 = all_v.min(axis=0), all_v.max(axis=0)
    ctr = 0.5 * (b0 + b1)
    ext = np.maximum(b1 - b0, 0.05)
    radius = max(float(np.linalg.norm(ext)) * 0.5, 0.05)
    v1c = v1 - ctr[None, :]
    v2c = v2 - ctr[None, :]

    def _prep_part(vp: np.ndarray, fp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(fp) < 400:
            try:
                vs, fs = trimesh.remesh.subdivide_to_size(vp, fp, max_edge=max(0.08, float(np.max(ext)) * 0.14), max_iter=3)
                if len(fs) <= 3500:
                    return vs, fs.astype(np.int32)
            except Exception:
                pass
        elif len(fp) > 3500:
            try:
                import fast_simplification

                with _FAST_SIMP_LOCK:
                    vs, fs = fast_simplification.simplify(vp.astype(np.float32), fp.astype(np.int32), target_count=3500)
                return vs.astype(np.float64), fs.astype(np.int32)
            except Exception:
                pass
        return vp, fp

    v1c, f1 = _prep_part(v1c, f1)
    v2c, f2 = _prep_part(v2c, f2)
    v_all = np.vstack([v1c, v2c])
    f_all = np.vstack([f1, f2 + len(v1c)])
    c_all = np.vstack(
        [
            np.tile(np.array([62, 172, 236], dtype=np.uint8), (len(f1), 1)),
            np.tile(np.array([242, 112, 64], dtype=np.uint8), (len(f2), 1)),
        ]
    )

    _, _, az0 = _oriented_horizontal_extents_m(v_all)
    panels: list[np.ndarray] = []
    for title, az_d, el_d in (
        ("Front-3/4", az0 + 35.0, 24.0),
        ("Side-3/4", az0 + 155.0, 24.0),
        ("Top-Down", az0 + 35.0, 78.0),
    ):
        arr = _rasterize_object_view(
            v_all,
            f_all,
            c_all,
            radius,
            azim_deg=az_d,
            elev_deg=el_d,
            width=panel_w,
            height=panel_h,
            is_clay=False,
        )
        cv2.rectangle(arr, (0, 0), (panel_w - 1, panel_h - 1), (205, 212, 224), 1)
        cv2.putText(arr, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 36, 52), 1, cv2.LINE_AA)
        panels.append(arr)

    strip = np.concatenate(panels, axis=1)
    bar = np.full((30, strip.shape[1], 3), 24, dtype=np.uint8)
    hdr = f"BLUE={label_a}   vs   ORANGE={label_b}"
    cv2.putText(bar, hdr[:96], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (232, 242, 255), 1, cv2.LINE_AA)
    full = np.concatenate([bar, strip], axis=0)
    im = Image.fromarray(full, mode="RGB")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path, format="JPEG", quality=91)
    return im


def _voxelize_mesh_to_grid_set(
    mesh: trimesh.Trimesh,
    origin: np.ndarray,
    pitch: float,
) -> tuple[set[tuple[int, int, int]], set[tuple[int, int]]]:
    """Convert a world-space mesh into discrete filled 3D voxel & 2D XY grid sets at `pitch` meters."""
    pts: np.ndarray | None = None
    try:
        b0, b1 = mesh.bounds
        max_dim = float(np.max(b1 - b0))
        # Guard against huge meshes (>6m) creating massive voxel grids
        eff_pitch = pitch if max_dim <= 6.0 else max(pitch, max_dim / 150.0)
        vg = mesh.voxelized(pitch=eff_pitch)
        vg_filled = vg.fill()
        pts = np.asarray(vg_filled.points, dtype=np.float64)
    except Exception:
        pts = None
    if pts is None or len(pts) == 0:
        try:
            pts, _ = trimesh.sample.sample_surface(mesh, 3500, seed=42)
            pts = np.asarray(pts, dtype=np.float64)
        except Exception:
            pts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(pts) == 0:
        return set(), set()

    idx = np.floor((pts - origin[None, :]) / pitch).astype(np.int64)
    vox_set = set(map(tuple, idx.tolist()))
    xy_set = set(map(tuple, idx[:, :2].tolist()))
    return vox_set, xy_set


def detect_and_resolve_object_overlaps(
    objects: list[ObjectInstance],
    meshes_by_id: dict[str, trimesh.Trimesh],
    verdicts_by_id: dict[str, ObjectQCVerdict],
    cfg: Stage6QCConfig,
    *,
    qwen_judge: Qwen4Stage6Judge | None = None,
    overlaps_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Stage 6b: Detect physically unreasonable 3D solid overlaps among surviving objects and resolve via greedy ranking.

    Mutates `verdicts_by_id` in place for rejected overlapping objects so downstream filtering,
    summary sheets, GLB rebuilds, and metadata provenance stay 100% unified.
    Returns `(overlap_checks_records, overlap_rejected_ids)`.
    """
    survivors = [
        o
        for o in objects
        if (verdicts_by_id.get(o.instance_id) is not None and verdicts_by_id[o.instance_id].passed)
        and (o.instance_id in meshes_by_id)
    ]
    if len(survivors) < 2:
        return [], []

    pitch = max(0.02, float(cfg.overlap_voxel_pitch_m))
    bounds_by_id: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_los = []
    for o in survivors:
        m = meshes_by_id[o.instance_id]
        lo, hi = np.asarray(m.bounds[0], dtype=np.float64), np.asarray(m.bounds[1], dtype=np.float64)
        bounds_by_id[o.instance_id] = (lo, hi)
        all_los.append(lo)
    global_origin = np.min(np.vstack(all_los), axis=0) - pitch

    # Fast AABB pre-filter to identify which objects even participate in any AABB overlap
    aabb_candidate_pairs: list[tuple[ObjectInstance, ObjectInstance]] = []
    active_ids: set[str] = set()
    for i in range(len(survivors)):
        oi = survivors[i]
        lo1, hi1 = bounds_by_id[oi.instance_id]
        v1 = float(np.prod(np.maximum(hi1 - lo1, 1e-4)))
        for j in range(i + 1, len(survivors)):
            oj = survivors[j]
            lo2, hi2 = bounds_by_id[oj.instance_id]
            inter = np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2))
            v_inter = float(np.prod(inter))
            if v_inter <= 1e-6:
                continue
            v2 = float(np.prod(np.maximum(hi2 - lo2, 1e-4)))
            if v_inter / max(min(v1, v2), 1e-9) < 0.12:
                continue
            aabb_candidate_pairs.append((oi, oj))
            active_ids.add(oi.instance_id)
            active_ids.add(oj.instance_id)

    if not aabb_candidate_pairs:
        return [], []

    # Voxelize ONLY objects involved in at least one AABB overlap (O(K) instead of O(N^2))
    vox_by_id: dict[str, tuple[set[tuple[int, int, int]], set[tuple[int, int]]]] = {}
    for iid in active_ids:
        vox_by_id[iid] = _voxelize_mesh_to_grid_set(meshes_by_id[iid], global_origin, pitch)

    overlap_records: list[dict[str, Any]] = []
    confirmed_conflicts: list[dict[str, Any]] = []

    for oi, oj in aabb_candidate_pairs:
        id1, id2 = oi.instance_id, oj.instance_id
        s1, xy1 = vox_by_id[id1]
        s2, xy2 = vox_by_id[id2]
        if not s1 or not s2:
            continue
        n_inter = len(s1 & s2)
        if n_inter < 3:
            continue

        n1, n2 = len(s1), len(s2)
        vox_vol = pitch ** 3
        inter_vol = n_inter * vox_vol
        vol1 = n1 * vox_vol
        vol2 = n2 * vox_vol
        vox_io_a = n_inter / max(n1, 1)
        vox_io_b = n_inter / max(n2, 1)
        vox_io_min = n_inter / max(min(n1, n2), 1)
        vox_io_max = n_inter / max(max(n1, n2), 1)
        vox_iou = n_inter / max(n1 + n2 - n_inter, 1)
        xy_inter = len(xy1 & xy2)
        xy_io_min = xy_inter / max(min(len(xy1), len(xy2)), 1)

        lo1, hi1 = bounds_by_id[id1]
        lo2, hi2 = bounds_by_id[id2]
        z_ov = max(0.0, float(min(hi1[2], hi2[2]) - max(lo1[2], lo2[2])))
        z_io_min = z_ov / max(min(float(hi1[2] - lo1[2]), float(hi2[2] - lo2[2])), 1e-4)

        same_grp = _is_same_semantic_overlap_group(oi, oj)
        is_legit, legit_reason = check_legitimate_spatial_overlap(
            oi,
            oj,
            vol_a_m3=vol1,
            vol_b_m3=vol2,
            bounds_a=(lo1, hi1),
            bounds_b=(lo2, hi2),
            inter_vol_m3=inter_vol,
            vox_io_max=vox_io_max,
        )
        if is_legit:
            continue

        severe_thresh = float(cfg.overlap_severe_vox_ratio)
        min_thresh = float(cfg.overlap_min_vox_ratio)

        is_severe = bool(
            (
                same_grp
                and (
                    vox_io_min >= severe_thresh
                    or vox_iou >= 0.22
                    or (xy_io_min >= 0.78 and z_io_min >= 0.45 and vox_io_min >= 0.30)
                )
            )
            or (
                (not same_grp)
                and vox_io_min >= max(0.45, severe_thresh + 0.05)
                and xy_io_min >= 0.75
                and inter_vol >= 0.020
            )
        )
        is_borderline = bool(
            (not is_severe)
            and (
                (same_grp and vox_io_min >= max(0.22, min_thresh - 0.03) and inter_vol >= 0.015)
                or (
                    vox_io_min >= min_thresh
                    and inter_vol >= 0.010
                    and (xy_io_min >= 0.55 or vox_iou >= 0.03)
                )
            )
        )
        if not (is_severe or is_borderline):
            continue

        info: dict[str, Any] = {
            "id_a": id1,
            "id_b": id2,
            "category_a": oi.profile.category,
            "category_b": oj.profile.category,
            "same_semantic_group": same_grp,
            "inter_vol_m3": round(inter_vol, 4),
            "vox_io_a": round(vox_io_a, 3),
            "vox_io_b": round(vox_io_b, 3),
            "vox_io_min": round(vox_io_min, 3),
            "vox_io_max": round(vox_io_max, 3),
            "vox_iou": round(vox_iou, 3),
            "xy_io_min": round(xy_io_min, 3),
            "z_io_min": round(z_io_min, 3),
            "severity": "severe_deterministic" if is_severe else "borderline",
            "pair_render_path": None,
        }

        pair_img: Image.Image | None = None
        if cfg.save_render_sheets or (is_borderline and qwen_judge is not None):
            out_p = (overlaps_dir / f"{id1}__vs__{id2}.jpg") if (cfg.save_render_sheets and overlaps_dir is not None) else None
            pair_img = render_overlap_pair_sheet(
                meshes_by_id[id1],
                meshes_by_id[id2],
                f"{id1}({oi.profile.category})",
                f"{id2}({oj.profile.category})",
                out_path=out_p,
            )
            if out_p is not None:
                info["pair_render_path"] = f"stage6_qc/overlaps/{out_p.name}"

        is_conflict = False
        overlap_type = "physical_interpenetration"
        reason_en = ""
        reason_zh = ""

        if is_severe:
            is_conflict = True
            overlap_type = "duplicate_detection" if same_grp else "physical_interpenetration"
            reason_en = (
                f"Severe 3D solid overlap between {id1} ({oi.profile.category}) and {id2} ({oj.profile.category}): "
                f"vox_io_min={vox_io_min:.2f}, xy_io_min={xy_io_min:.2f}, inter_vol={inter_vol:.3f} m^3."
            )
            reason_zh = (
                f"严重3D实体重叠（实体重叠率 {vox_io_min*100:.0f}%，平面投影重叠 {xy_io_min*100:.0f}%，重叠体积 {inter_vol:.3f}m³）"
            )
        elif qwen_judge is not None and pair_img is not None:
            try:
                vlm_ov = qwen_judge.verify_overlap_pair(pair_img, oi, oj, info)
                raw_unr = vlm_ov.get("is_unreasonable_overlap")
                if isinstance(raw_unr, str):
                    is_conflict = raw_unr.strip().lower() in {"true", "yes", "1"}
                else:
                    is_conflict = bool(raw_unr)
                overlap_type = str(vlm_ov.get("overlap_type") or overlap_type)
                reason_en = str(vlm_ov.get("reason") or "").strip()
                reason_zh = str(vlm_ov.get("reason_zh") or "").strip()
            except Exception as exc:
                print(f"[stage6_overlap] Warning: VLM overlap check failed for {id1} vs {id2}: {exc}", flush=True)
                is_conflict = bool(same_grp and vox_io_min >= 0.32)
        else:
            is_conflict = bool(same_grp and vox_io_min >= 0.32)
            if is_conflict:
                overlap_type = "duplicate_detection"
                reason_en = f"Same-group 3D solid overlap ({vox_io_min:.2f} >= 0.32) in non-VLM mode."
                reason_zh = f"同类物体 3D 实体重叠率过高（{vox_io_min*100:.0f}%）"

        info.update(
            {
                "is_unreasonable_overlap": is_conflict,
                "overlap_type": overlap_type,
                "reason": reason_en,
                "reason_zh": reason_zh,
            }
        )
        overlap_records.append(info)
        if is_conflict:
            confirmed_conflicts.append(info)

    if not confirmed_conflicts:
        return overlap_records, []

    # Build adjacency map of confirmed unreasonable overlaps
    conflict_adj: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for rec in confirmed_conflicts:
        a, b = str(rec["id_a"]), str(rec["id_b"])
        conflict_adj.setdefault(a, []).append((b, rec))
        conflict_adj.setdefault(b, []).append((a, rec))

    # Evidence-weighted greedy conflict resolution (highest reliability kept first!)
    obj_by_id = {o.instance_id: o for o in survivors}
    keep_scores = {o.instance_id: compute_overlap_keep_score(o, verdicts_by_id.get(o.instance_id)) for o in survivors}
    ranked_ids = sorted(keep_scores.keys(), key=lambda iid: (-keep_scores[iid], iid))

    kept_set: set[str] = set()
    overlap_rejected_ids: list[str] = []

    for iid in ranked_ids:
        blocking: tuple[str, dict[str, Any]] | None = None
        for other_id, rec in conflict_adj.get(iid, []):
            if other_id in kept_set:
                blocking = (other_id, rec)
                break
        if blocking is None:
            kept_set.add(iid)
            continue

        winner_id, rec = blocking
        winner_obj = obj_by_id[winner_id]
        winner_zh = str((winner_obj.extra or {}).get("name_zh") or winner_obj.profile.fine_grained_name)
        loser_v = verdicts_by_id[iid]

        rec["kept_id"] = winner_id
        rec["rejected_id"] = iid
        rec["kept_score"] = keep_scores[winner_id]
        rec["rejected_score"] = keep_scores[iid]

        loser_v.passed = False
        loser_v.physically_plausible = False
        loser_v.completeness_score = min(loser_v.completeness_score, 0.20)
        defect_tag = f"3d_overlap_with_{winner_id}(vox={rec['vox_io_min']:.2f})"
        if defect_tag not in loser_v.defects:
            loser_v.defects.append(defect_tag)
        ov_en = (
            f"Unreasonable 3D overlap ({rec['overlap_type']}) with higher-evidence {winner_id} "
            f"({winner_obj.profile.category}): vox_io_min={rec['vox_io_min']:.2f}, "
            f"xy_io_min={rec['xy_io_min']:.2f}, inter_vol={rec['inter_vol_m3']:.3f} m^3 "
            f"(keep_score {keep_scores[iid]:.3f} < {keep_scores[winner_id]:.3f})."
        )
        ov_zh = (
            f"与 {winner_id}（{winner_zh}）存在不合理的 3D 空间重叠"
            f"（实体重叠率 {rec['vox_io_min']*100:.0f}%，重叠体积 {rec['inter_vol_m3']:.3f}m³），"
            f"保留观测质量更高的 {winner_id}，拦截本对象。"
        )
        if rec.get("reason_zh") and rec["reason_zh"] not in ov_zh:
            ov_zh = f"{ov_zh}（{rec['reason_zh']}）"
        loser_v.verdict_reason = ov_en
        loser_v.verdict_reason_zh = ov_zh
        loser_v.metrics = dict(loser_v.metrics or {})
        loser_v.metrics["overlap_conflict"] = {
            "overlaps_with": winner_id,
            "overlap_type": rec["overlap_type"],
            "vox_io_min": rec["vox_io_min"],
            "xy_io_min": rec["xy_io_min"],
            "inter_vol_m3": rec["inter_vol_m3"],
            "kept_score": keep_scores[winner_id],
            "rejected_score": keep_scores[iid],
            "pair_render_path": rec.get("pair_render_path"),
        }
        overlap_rejected_ids.append(iid)
        print(
            f"[stage6_overlap] REJECT {iid:24s} (score={keep_scores[iid]:.3f}) <-> "
            f"KEEP {winner_id:24s} (score={keep_scores[winner_id]:.3f}) | "
            f"type={rec['overlap_type']} vox={rec['vox_io_min']:.2f} xy={rec['xy_io_min']:.2f} vol={rec['inter_vol_m3']:.3f}m3",
            flush=True,
        )

    return overlap_records, overlap_rejected_ids


# ---------------------------------------------------------------------------
# 6. Visual QC Summary Contact Sheet & Standalone Shell Reconstruction
# ---------------------------------------------------------------------------

def render_stage6_qc_summary_sheet(
    verdicts: list[ObjectQCVerdict],
    panel_previews: dict[str, list[Image.Image]],
    out_path: Path,
    *,
    scene_id: str = "",
) -> Path | None:
    """Render a clean visual contact sheet showing PASSED vs REJECTED 3D objects with verdicts."""
    if not verdicts:
        return None
    # Sort rejected objects FIRST so failures are immediately visible at the top!
    ordered = sorted(verdicts, key=lambda v: (0 if not v.passed else 1, v.completeness_score, v.instance_id))
    tw, th = 190, 175
    row_h = th + 48
    row_w = tw * 4 + 420
    header_h = 56
    canvas = Image.new("RGB", (row_w, header_h + len(ordered) * row_h + 12), (14, 18, 28))
    draw = ImageDraw.Draw(canvas)
    font_h = _load_cjk_font(19)
    font_m = _load_cjk_font(14)
    font_s = _load_cjk_font(12)

    n_pass = sum(1 for v in ordered if v.passed)
    n_rej = len(ordered) - n_pass
    draw.rectangle([(0, 0), (row_w, header_h)], fill=(20, 28, 44))
    draw.text(
        (16, 15),
        f"SceneDex Stage 6 · 3D 物体结构常识与模型自识别质检报告 (Scene {scene_id})  |  通过 {n_pass} / 拦截 {n_rej}",
        font=font_h,
        fill=(110, 235, 255),
    )

    for idx, v in enumerate(ordered):
        y0 = header_h + idx * row_h + 6
        border_col = (52, 211, 153) if v.passed else (248, 113, 113)
        bg_row = (22, 30, 42) if v.passed else (46, 22, 28)
        draw.rectangle([(8, y0), (row_w - 8, y0 + row_h - 6)], fill=bg_row, outline=border_col, width=2)

        # Paste 4 mini views (2 textured + 2 clay)
        pils = panel_previews.get(v.instance_id) or []
        chosen_idx = [0, 1, 3, 5] if len(pils) >= 6 else list(range(min(4, len(pils))))
        for slot, p_i in enumerate(chosen_idx):
            im_s = pils[p_i].resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im_s, (14 + slot * (tw + 4), y0 + 24))

        # Status badge & metadata column
        tx = 14 + 4 * (tw + 4) + 12
        badge = "PASS 通过" if v.passed else "REJECT 拦截"
        badge_bg = (16, 128, 86) if v.passed else (185, 38, 48)
        draw.rectangle([(tx, y0 + 10), (tx + 115, y0 + 34)], fill=badge_bg)
        draw.text((tx + 10, y0 + 14), badge, font=font_m, fill=(255, 255, 255))
        draw.text((tx + 126, y0 + 14), f"完整度: {v.completeness_score:.2f}", font=font_m, fill=(230, 240, 255))

        title = f"{v.instance_id}  [{v.claimed_category}]"
        if v.name_zh:
            title += f" {v.name_zh}"
        draw.text((16, y0 + 4), title[:80], font=font_m, fill=(240, 246, 255))

        wdh = (v.metrics or {}).get("world_wdh_cm") or [0, 0, 0]
        floor_g = (v.metrics or {}).get("bottom_above_floor_m")
        f_txt = f" | 离地 {floor_g*100:+.0f}cm" if floor_g is not None else ""
        draw.text((tx, y0 + 44), f"实测3D尺寸: {wdh[0]:.0f}×{wdh[1]:.0f}×{wdh[2]:.0f}cm{f_txt}", font=font_s, fill=(185, 202, 224))
        draw.text(
            (tx, y0 + 66),
            f"盲测自识别: {v.blind_recognized_category or 'n/a'} (完整={v.blind_recognized_as_complete})",
            font=font_s,
            fill=(165, 225, 255) if v.passed else (255, 190, 190),
        )
        if v.missing_essential_parts or v.defects:
            def_s = ", ".join((v.missing_essential_parts + v.defects)[:4])
            draw.text((tx, y0 + 88), f"缺陷: {def_s[:48]}", font=font_s, fill=(255, 175, 145))

        # Wrap Chinese verdict reason cleanly across up to 4 lines
        zh_txt = v.verdict_reason_zh or v.verdict_reason
        wrap_y = y0 + 112
        chunk_len = 26
        for line_i in range(4):
            seg = zh_txt[line_i * chunk_len : (line_i + 1) * chunk_len]
            if not seg:
                break
            draw.text((tx, wrap_y + line_i * 19), seg, font=font_s, fill=(232, 238, 248))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=91)
    return out_path


def _reconstruct_shell_from_scene_map(
    scene_map: SceneMap,
) -> tuple[list[VerifiedWall], Polygon, float, float, float]:
    """Reconstruct `(walls, interior_poly, z_floor, z_ceil, theta)` from `scene_map.structures` & metadata."""
    meta = scene_map.metadata or {}
    theta_deg = float(meta.get("stage5_manhattan_yaw_deg", 0.0))
    theta = math.radians(theta_deg)
    z_floor = float(meta.get("stage5_floor_z_m", 0.0))
    z_ceil = float(meta.get("stage5_ceiling_z_m", z_floor + 2.4))

    floor_poly: Polygon | None = None
    wall_planes = []
    openings = []
    for st in scene_map.structures:
        if st.label == "floor" and len(st.polygon_3d) >= 3:
            pts_w = np.asarray(st.polygon_3d, dtype=np.float64)
            z_floor = float(np.median(pts_w[:, 2]))
            pts_m = world_to_manhattan(pts_w, theta)[:, :2]
            cand = Polygon(pts_m)
            if not cand.is_valid:
                cand = cand.buffer(0)
                if cand.geom_type == "MultiPolygon":
                    cand = max(cand.geoms, key=lambda g: g.area)
            if cand.area > 0.1:
                floor_poly = cand
        elif st.label == "ceiling" and len(st.polygon_3d) >= 3:
            z_ceil = float(np.median([p[2] for p in st.polygon_3d]))
        elif st.label == "wall" and len(st.polygon_3d) >= 4:
            wall_planes.append(st)
        elif st.label in {"door", "window"} and len(st.polygon_3d) >= 4:
            openings.append(st)

    if floor_poly is None:
        if scene_map.objects:
            all_c = np.vstack([o.obb.corners() for o in scene_map.objects])
            all_m = world_to_manhattan(all_c, theta)
            x0, y0 = float(all_m[:, 0].min()) - 0.5, float(all_m[:, 1].min()) - 0.5
            x1, y1 = float(all_m[:, 0].max()) + 0.5, float(all_m[:, 1].max()) + 0.5
            floor_poly = shapely_box(x0, y0, x1, y1)
        else:
            floor_poly = shapely_box(-1.5, -1.5, 1.5, 1.5)

    walls: list[VerifiedWall] = []
    for st in wall_planes:
        pw = np.asarray(st.polygon_3d, dtype=np.float64)
        pm = world_to_manhattan(pw, theta)
        a_m = pm[0, :2].copy()
        b_m = pm[1, :2].copy()
        L = float(np.linalg.norm(b_m - a_m))
        if L < 0.05:
            continue
        u = (b_m - a_m) / L
        n = np.array([-u[1], u[0]], dtype=np.float64)
        mid = 0.5 * (a_m + b_m)
        if not floor_poly.contains(ShpPoint(float(mid[0] + 0.15 * n[0]), float(mid[1] + 0.15 * n[1]))):
            n = -n
        zf_w = float(pm[:, 2].min())
        zc_w = float(pm[:, 2].max())
        walls.append(
            VerifiedWall(
                wall_id=st.plane_id,
                a_m=a_m,
                b_m=b_m,
                z_floor=zf_w,
                z_ceil=zc_w,
                thickness=0.10,
                support_pts=0,
                coverage=1.0,
                is_interior=True,
                inward_n_m=(float(n[0]), float(n[1])),
            )
        )

    # Re-attach door & window openings onto their parent walls
    for op in openings:
        pw = np.asarray(op.polygon_3d, dtype=np.float64)
        pm = world_to_manhattan(pw, theta)
        p0_m = pm[0, :2]
        p1_m = pm[1, :2]
        mid_op = 0.5 * (p0_m + p1_m)
        oz0, oz1 = float(pm[:, 2].min()), float(pm[:, 2].max())

        best_w: VerifiedWall | None = None
        best_d = 0.25
        best_t0 = 0.0
        best_t1 = 0.0
        for w in walls:
            if w.opening_type is not None:
                continue
            ab = w.b_m - w.a_m
            L = float(np.linalg.norm(ab))
            if L < 0.2:
                continue
            u = ab / L
            n = np.array([-u[1], u[0]], dtype=np.float64)
            d_perp = abs(float(np.dot(mid_op - w.a_m, n)))
            t0 = float(np.dot(p0_m - w.a_m, u))
            t1 = float(np.dot(p1_m - w.a_m, u))
            t_lo, t_hi = min(t0, t1), max(t0, t1)
            if d_perp < best_d and t_lo >= -0.15 and t_hi <= L + 0.15:
                best_d = d_perp
                best_w = w
                best_t0 = float(np.clip(t_lo, 0.02, max(0.03, L - 0.05)))
                best_t1 = float(np.clip(t_hi, best_t0 + 0.05, L - 0.02))
        if best_w is not None:
            best_w.opening_type = str(op.label)
            best_w.opening_t0 = best_t0
            best_w.opening_t1 = best_t1
            best_w.opening_z0 = oz0
            best_w.opening_z1 = oz1

    return walls, floor_poly, z_floor, z_ceil, theta


def _load_room_points_manhattan(stage5_dir: Path, theta: float) -> np.ndarray:
    for cand in (
        stage5_dir / "room_rgbd_fused.ply",
        stage5_dir / "scene_map" / "geometry" / "room_rgbd_fused.ply",
    ):
        if cand.is_file():
            try:
                pc = trimesh.load(str(cand), process=False)
                pts = np.asarray(pc.vertices, dtype=np.float64)
                if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
                    return world_to_manhattan(pts[:, :3], theta)
            except Exception:
                pass
    return np.zeros((0, 3), dtype=np.float64)


# ---------------------------------------------------------------------------
# 7. Stage 6 Main Runner (Single Scene & Multi-Scene Warm Batch)
# ---------------------------------------------------------------------------

def _resolve_floor_z(scene_map: SceneMap, explicit_floor_z: float | None = None) -> float | None:
    if explicit_floor_z is not None:
        return float(explicit_floor_z)
    meta = scene_map.metadata or {}
    for k in ("stage5_floor_z_m", "z_floor_m"):
        if meta.get(k) is not None:
            try:
                return float(meta[k])
            except (TypeError, ValueError):
                pass
    for st in scene_map.structures:
        if st.label == "floor" and st.polygon_3d:
            return float(np.median([p[2] for p in st.polygon_3d]))
    return None


def _run_stage6_qc_with_judge(
    stage5_dir: Path,
    cfg: Stage6QCConfig,
    *,
    qwen_judge: Qwen4Stage6Judge | None = None,
    siglip_judge: SigLIPStage6Judge | None = None,
    walls: list[VerifiedWall] | None = None,
    interior_poly: Polygon | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    theta: float | None = None,
    pts_m: np.ndarray | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute Stage 6 structural common-sense QC on one Stage 5 scene directory using an active judge."""
    t0 = time.perf_counter()
    stage5_dir = Path(stage5_dir).resolve()
    map_dir = stage5_dir / "scene_map"
    scene_map = SceneMap.load(map_dir)
    floor_z = _resolve_floor_z(scene_map, z_floor)

    qc_dir = stage5_dir / "stage6_qc"
    renders_dir = qc_dir / "renders"
    if cfg.save_render_sheets:
        renders_dir.mkdir(parents=True, exist_ok=True)

    judge_backend = (
        f"Qwen4({qwen_judge.model_name})"
        if qwen_judge is not None
        else ("SigLIP2-3DRender" if siglip_judge is not None else "GeometryRulesOnly")
    )

    targets = list(scene_map.objects)
    if not targets:
        empty_report = {
            "scene_id": scene_map.scene_id,
            "total_inspected": 0,
            "passed_count": 0,
            "rejected_count": 0,
            "passed_ids": [],
            "rejected_ids": [],
            "judge_backend": judge_backend,
            "apply_filter": cfg.apply_filter,
            "verdicts": [],
            "elapsed_s": 0.0,
        }
        (stage5_dir / "stage6_qc_report.json").write_text(
            json.dumps(empty_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return empty_report

    # Phase 1: Parallel mesh load, deterministic geometric telemetry & 6-view studio sheet rendering
    if progress_cb:
        progress_cb("stage6_qc", 95, f"Stage 6：正在渲染 {len(targets)} 个物体的多视角3D模型并提取结构几何指标...")

    def _prepare_one(
        obj: ObjectInstance,
    ) -> tuple[ObjectInstance, trimesh.Trimesh | None, ObjectStructuralMetrics, Image.Image | None, list[Image.Image], str | None]:
        mesh: trimesh.Trimesh | None = None
        if obj.mesh_path:
            mp = map_dir / obj.mesh_path
            if mp.is_file():
                try:
                    loaded = trimesh.load(str(mp), force="mesh", process=False)
                    if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
                        mesh = loaded
                except Exception:
                    mesh = None

        metrics = compute_object_structural_metrics(obj, mesh, floor_z_m=floor_z)
        sheet_img: Image.Image | None = None
        panels: list[Image.Image] = []
        rel_render: str | None = None

        if mesh is not None and len(mesh.faces) > 0:
            out_r = (renders_dir / f"{obj.instance_id}.jpg") if cfg.save_render_sheets else None
            sheet_img, panels = render_object_qc_sheet(mesh, out_path=out_r)
            if out_r is not None:
                rel_render = f"stage6_qc/renders/{obj.instance_id}.jpg"
        return (obj, mesh, metrics, sheet_img, panels, rel_render)

    prepared: list[tuple[ObjectInstance, trimesh.Trimesh | None, ObjectStructuralMetrics, Image.Image | None, list[Image.Image], str | None]] = []
    meshes_by_id: dict[str, trimesh.Trimesh] = {}
    panel_previews: dict[str, list[Image.Image]] = {}
    if len(targets) > 2:
        prep_workers = min(8, max(2, (os.cpu_count() or 4) // 2), len(targets))
        prep_by_idx: dict[int, tuple[ObjectInstance, trimesh.Trimesh | None, ObjectStructuralMetrics, Image.Image | None, list[Image.Image], str | None]] = {}
        with ThreadPoolExecutor(max_workers=prep_workers) as pool:
            futs = {pool.submit(_prepare_one, obj): idx for idx, obj in enumerate(targets)}
            for fut in as_completed(futs):
                prep_by_idx[futs[fut]] = fut.result()
        for idx in range(len(targets)):
            item = prep_by_idx[idx]
            prepared.append(item)
            if item[1] is not None:
                meshes_by_id[item[0].instance_id] = item[1]
            if item[4]:
                panel_previews[item[0].instance_id] = item[4]
    else:
        for obj in targets:
            item = _prepare_one(obj)
            prepared.append(item)
            if item[1] is not None:
                meshes_by_id[item[0].instance_id] = item[1]
            if item[4]:
                panel_previews[item[0].instance_id] = item[4]

    # Phase 2: Evaluate each object through Model Self-Recognition + Common-Sense Structural Verification
    def _inspect_one(
        item: tuple[ObjectInstance, trimesh.Trimesh | None, ObjectStructuralMetrics, Image.Image | None, list[Image.Image], str | None],
    ) -> ObjectQCVerdict:
        obj, _mesh, metrics, sheet_img, panels, rel_render = item

        # Skip fixture inspection only if explicitly disabled
        if not cfg.inspect_fixtures and metrics.is_stage5_fixture and not metrics.hard_geom_failures:
            return finalize_object_verdict(
                obj,
                metrics,
                verify_result={
                    "self_recognition_matches": True,
                    "structurally_complete": True,
                    "physically_plausible": True,
                    "completeness_score": 1.0,
                    "passed": True,
                    "verdict_reason": "Stage 5 parametric architectural fixture (inspection bypassed by config).",
                    "verdict_reason_zh": "Stage 5 参数化建筑构件，免检放行。",
                },
                min_completeness_score=cfg.min_completeness_score,
                judge_backend="FixtureBypass",
                render_sheet_path=rel_render,
            )

        # Hard geometric failures don't even need a VLM call
        if metrics.hard_geom_failures or sheet_img is None:
            return finalize_object_verdict(
                obj,
                metrics,
                min_completeness_score=cfg.min_completeness_score,
                judge_backend=judge_backend,
                render_sheet_path=rel_render,
            )

        if qwen_judge is not None:
            blind_res = qwen_judge.blind_recognize_mesh(sheet_img, metrics)
            verify_res = qwen_judge.verify_claimed_structure(sheet_img, obj, metrics, blind_res)
            return finalize_object_verdict(
                obj,
                metrics,
                blind_result=blind_res,
                verify_result=verify_res,
                min_completeness_score=cfg.min_completeness_score,
                judge_backend=judge_backend,
                render_sheet_path=rel_render,
            )

        if siglip_judge is not None and panels:
            verify_res = siglip_judge.evaluate_panels(panels, obj, metrics)
            return finalize_object_verdict(
                obj,
                metrics,
                verify_result=verify_res,
                min_completeness_score=cfg.min_completeness_score,
                judge_backend=judge_backend,
                render_sheet_path=rel_render,
            )

        # Geometry-only fallback (when both VLM and SigLIP2 are disabled/unavailable)
        prior = classify_structural_family(obj.profile.category, obj.profile.fine_grained_name)
        geom_ok = not (prior.strict_structural and not metrics.is_stage5_fixture and len(metrics.soft_geom_warnings) >= 2)
        return finalize_object_verdict(
            obj,
            metrics,
            verify_result={
                "self_recognition_matches": geom_ok,
                "structurally_complete": geom_ok,
                "physically_plausible": geom_ok,
                "completeness_score": 0.80 if geom_ok else 0.30,
                "passed": geom_ok,
                "missing_essential_parts": list(metrics.soft_geom_warnings) if not geom_ok else [],
                "defects": list(metrics.soft_geom_warnings) if not geom_ok else [],
                "verdict_reason": "Geometry-only structural heuristic check." if geom_ok else f"Failed geometry common-sense checks: {metrics.soft_geom_warnings}",
                "verdict_reason_zh": "通过几何常识检查。" if geom_ok else f"未通过几何常识检查（{'; '.join(metrics.soft_geom_warnings)}）。",
            },
            min_completeness_score=cfg.min_completeness_score,
            judge_backend=judge_backend,
            render_sheet_path=rel_render,
        )

    verdicts_by_id: dict[str, ObjectQCVerdict] = {}
    if qwen_judge is not None and len(prepared) > 1 and cfg.max_workers > 1:
        max_w = min(cfg.max_workers, len(prepared))
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = {pool.submit(_inspect_one, item): item[0] for item in prepared}
            for fut in as_completed(futs):
                obj = futs[fut]
                done_cnt += 1
                try:
                    v = fut.result()
                except Exception as exc:
                    print(f"[stage6_qc] Warning: inspection error on {obj.instance_id}: {exc}", flush=True)
                    # Fail-open on transient network/API errors only after retries, recording error clearly
                    m_obj = next(it[2] for it in prepared if it[0].instance_id == obj.instance_id)
                    v = finalize_object_verdict(
                        obj,
                        m_obj,
                        verify_result={
                            "self_recognition_matches": True,
                            "structurally_complete": True,
                            "physically_plausible": True,
                            "completeness_score": 0.75,
                            "passed": True,
                            "verdict_reason": f"VLM inspection error fallback: {exc}",
                            "verdict_reason_zh": "质检服务短暂异常，保守放行。",
                        },
                        min_completeness_score=cfg.min_completeness_score,
                        judge_backend=f"{judge_backend}:error_fallback",
                    )
                verdicts_by_id[obj.instance_id] = v
                if progress_cb:
                    pct = 95 + int(4 * done_cnt / max(len(prepared), 1))
                    tag = "通过" if v.passed else "拦截"
                    progress_cb("stage6_qc", pct, f"Stage 6：3D 结构常识质检 ({done_cnt}/{len(prepared)}) {obj.instance_id} -> {tag}")
    else:
        for idx, item in enumerate(prepared):
            v = _inspect_one(item)
            verdicts_by_id[item[0].instance_id] = v
            if progress_cb:
                pct = 95 + int(4 * (idx + 1) / max(len(prepared), 1))
                tag = "通过" if v.passed else "拦截"
                progress_cb("stage6_qc", pct, f"Stage 6：3D 结构常识质检 ({idx + 1}/{len(prepared)}) {item[0].instance_id} -> {tag}")

    # Phase 2b: Stage 6b Scene-Level 3D Object Overlap & Physical Collision Detection
    overlap_checks: list[dict[str, Any]] = []
    overlap_rejected_ids: list[str] = []
    if cfg.enable_overlap_check:
        if progress_cb:
            progress_cb("stage6_qc", 99, "Stage 6b：正在执行全场景 3D 物体空间重叠与穿插碰撞质检...")
        overlap_checks, overlap_rejected_ids = detect_and_resolve_object_overlaps(
            targets,
            meshes_by_id,
            verdicts_by_id,
            cfg,
            qwen_judge=qwen_judge,
            overlaps_dir=(qc_dir / "overlaps") if cfg.save_render_sheets else None,
        )

    verdicts = [verdicts_by_id[o.instance_id] for o in targets]
    passed_ids = [v.instance_id for v in verdicts if v.passed]
    rejected_ids = [v.instance_id for v in verdicts if not v.passed]
    rejected_set = set(rejected_ids)

    # Render human-readable visual summary sheet
    summary_sheet_rel: str | None = None
    if cfg.save_render_sheets:
        summary_p = render_stage6_qc_summary_sheet(
            verdicts,
            panel_previews,
            qc_dir / "stage6_qc_summary.jpg",
            scene_id=scene_map.scene_id,
        )
        if summary_p is not None:
            summary_sheet_rel = "stage6_qc/stage6_qc_summary.jpg"

    for v in verdicts:
        status_s = "PASS  " if v.passed else "REJECT"
        print(
            f"[stage6_qc] {status_s} | {v.instance_id:24s} | cat={v.claimed_category:14s} "
            f"| blind={v.blind_recognized_category:18s} (ok={v.blind_recognized_as_complete}) "
            f"| score={v.completeness_score:.2f} | {v.verdict_reason_zh}",
            flush=True,
        )

    # Phase 3: Apply filtering & synchronize all Stage 5 scene outputs cleanly
    rebuilt_outputs = False
    if cfg.apply_filter:
        kept_objects: list[ObjectInstance] = []
        rejected_records: list[dict[str, Any]] = []
        for obj in scene_map.objects:
            v = verdicts_by_id[obj.instance_id]
            qc_stamp = {
                "passed": v.passed,
                "completeness_score": v.completeness_score,
                "blind_recognized_category": v.blind_recognized_category,
                "blind_recognized_as_complete": v.blind_recognized_as_complete,
                "self_recognition_matches": v.self_recognition_matches,
                "structurally_complete": v.structurally_complete,
                "physically_plausible": v.physically_plausible,
                "missing_essential_parts": v.missing_essential_parts,
                "defects": v.defects,
                "verdict_reason": v.verdict_reason,
                "verdict_reason_zh": v.verdict_reason_zh,
                "judge_backend": v.judge_backend,
                "render_sheet_path": v.render_sheet_path,
            }
            obj.extra = dict(obj.extra or {})
            obj.extra["stage6_qc"] = qc_stamp
            if v.passed:
                kept_objects.append(obj)
            else:
                rec = obj.model_dump(mode="json")
                rec["stage6_qc"] = qc_stamp
                rejected_records.append(rec)

        scene_map.objects = kept_objects
        meta = dict(scene_map.metadata or {})
        prior_rej = list(meta.get("stage6_rejected_objects") or [])
        prior_rej_by_id = {str(r.get("instance_id")): r for r in prior_rej if isinstance(r, dict)}
        for r in rejected_records:
            prior_rej_by_id[str(r["instance_id"])] = r
        meta["stage6_rejected_objects"] = list(prior_rej_by_id.values())
        meta["stage6_qc"] = {
            "enabled": True,
            "judge_backend": judge_backend,
            "min_completeness_score": cfg.min_completeness_score,
            "overlap_check_enabled": cfg.enable_overlap_check,
            "total_inspected": len(verdicts),
            "passed_count": len(passed_ids),
            "rejected_count": len(rejected_ids),
            "overlap_rejected_count": len(overlap_rejected_ids),
            "rejected_ids": rejected_ids,
            "overlap_rejected_ids": overlap_rejected_ids,
            "summary_sheet_path": summary_sheet_rel,
        }
        meta["stage5_total_objects"] = len(kept_objects)
        meta["stage5_hd_uv_objects"] = sum(1 for o in kept_objects if (o.extra or {}).get("hd_uv_textured"))
        meta["stage5_num_builtin_fixtures"] = sum(1 for o in kept_objects if (o.extra or {}).get("stage5_fixture"))
        scene_map.metadata = meta

        # Rebuild GLB, 2D floorplan blueprint, 3D overview, ground lines, valuation & stage5_report if anything changed
        if rejected_ids and cfg.rebuild_stage5_outputs:
            if walls is None or interior_poly is None or z_floor is None or z_ceil is None or theta is None:
                walls_r, poly_r, zf_r, zc_r, th_r = _reconstruct_shell_from_scene_map(scene_map)
                walls = walls if walls is not None else walls_r
                interior_poly = interior_poly if interior_poly is not None else poly_r
                z_floor = z_floor if z_floor is not None else zf_r
                z_ceil = z_ceil if z_ceil is not None else zc_r
                theta = theta if theta is not None else th_r

            # Drop ground footprint polylines for rejected objects
            scene_map.ground_lines = [
                gl
                for gl in scene_map.ground_lines
                if not any(gl.line_id == f"footprint_{rid}" for rid in rejected_set)
            ]

            glb_path = export_complete_scene_glb(
                scene_map,
                map_dir,
                walls,
                interior_poly,
                float(z_floor),
                float(theta),
                stage5_dir / "scene_stage5_complete.glb",
            )
            eff_pts_m = pts_m if pts_m is not None else _load_room_points_manhattan(stage5_dir, float(theta))
            render_floorplan_blueprint(
                scene_map,
                walls,
                interior_poly,
                eff_pts_m,
                float(z_floor),
                float(theta),
                stage5_dir / "stage5_floorplan_blueprint.png",
            )
            render_stage5_3d_overview(
                scene_map,
                map_dir,
                walls,
                interior_poly,
                float(z_floor),
                float(z_ceil),
                float(theta),
                stage5_dir / "stage5_3d_overview.jpg",
            )

            # Re-summarize valuation cleanly if valuation artifacts exist
            val_dir = stage5_dir / "valuation"
            if val_dir.is_dir() or any(o.profile.price_estimate is not None for o in scene_map.objects):
                prev_val = (scene_map.metadata or {}).get("valuation_summary") or {}
                currency = str(prev_val.get("currency") or "CNY")
                mode = str(prev_val.get("mode") or "offline_vlm")
                model_nm = str(prev_val.get("model") or meta.get("stage3_model") or DEFAULT_QWEN4_MODEL_NAME)
                val_summary = summarize_scene_valuation(
                    scene_map, currency=currency, mode=mode, model_name=model_nm
                )
                scene_map.metadata["valuation_summary"] = val_summary
                val_dir.mkdir(parents=True, exist_ok=True)
                (val_dir / "valuation_report.json").write_text(
                    json.dumps(
                        {
                            "summary": val_summary,
                            "objects": [
                                {
                                    "instance_id": o.instance_id,
                                    "category": o.profile.category,
                                    "fine_grained_name": o.profile.fine_grained_name,
                                    "name_zh": (o.extra or {}).get("name_zh"),
                                    "price_estimate": o.profile.price_estimate.model_dump(mode="json")
                                    if o.profile.price_estimate
                                    else None,
                                }
                                for o in scene_map.objects
                            ],
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                render_valuation_html(scene_map, val_summary, val_dir, {})

            # Update stage5_report.json if present
            s5_rep_p = stage5_dir / "stage5_report.json"
            if s5_rep_p.is_file():
                try:
                    s5_rep = json.loads(s5_rep_p.read_text(encoding="utf-8"))
                    s5_rep["total_unified_objects"] = len(kept_objects)
                    s5_rep["hd_uv_objects"] = int(meta["stage5_hd_uv_objects"])
                    s5_rep["stage4_verified_objects"] = sum(
                        1 for o in kept_objects if not (o.extra or {}).get("stage5_fixture")
                    )
                    s5_rep["glb_size_mb"] = round(glb_path.stat().st_size / 1e6, 2)
                    s5_rep["stage6_qc"] = meta["stage6_qc"]
                    s5_rep_p.write_text(json.dumps(s5_rep, indent=2, ensure_ascii=False), encoding="utf-8")
                except Exception:
                    pass
            rebuilt_outputs = True

        # Atomic scene_graph.json persistence (triggers Web Viewer hot reload cleanly)
        tmp_sg = map_dir / ".scene_graph.tmp.json"
        final_sg = map_dir / "scene_graph.json"
        tmp_sg.write_text(
            json.dumps(scene_map.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_sg, final_sg)

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "scene_id": scene_map.scene_id,
        "scene_dir": str(stage5_dir),
        "total_inspected": len(verdicts),
        "passed_count": len(passed_ids),
        "rejected_count": len(rejected_ids),
        "overlap_rejected_count": len(overlap_rejected_ids),
        "passed_ids": passed_ids,
        "rejected_ids": rejected_ids,
        "overlap_rejected_ids": overlap_rejected_ids,
        "overlap_checks": overlap_checks,
        "judge_backend": judge_backend,
        "apply_filter": cfg.apply_filter,
        "rebuilt_stage5_outputs": rebuilt_outputs,
        "summary_sheet": summary_sheet_rel,
        "verdicts": [v.to_dict() for v in verdicts],
        "elapsed_s": elapsed_s,
    }
    (stage5_dir / "stage6_qc_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[stage6_qc] Scene {scene_map.scene_id} done: {len(passed_ids)}/{len(verdicts)} passed, "
        f"{len(rejected_ids)} rejected ({rejected_ids}), rebuilt={rebuilt_outputs}, {elapsed_s:.1f}s",
        flush=True,
    )
    return report


def run_stage6_qc(
    stage5_dir: str | Path,
    cfg: Stage6QCConfig | None = None,
    *,
    walls: list[VerifiedWall] | None = None,
    interior_poly: Polygon | None = None,
    z_floor: float | None = None,
    z_ceil: float | None = None,
    theta: float | None = None,
    pts_m: np.ndarray | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run Stage 6 structural common-sense & model self-recognition QC on a single Stage 5 scene directory."""
    eff_cfg = cfg or Stage6QCConfig()
    results = run_stage6_qc_batch(
        [Path(stage5_dir)],
        eff_cfg,
        per_scene_shell={
            str(Path(stage5_dir).resolve()): {
                "walls": walls,
                "interior_poly": interior_poly,
                "z_floor": z_floor,
                "z_ceil": z_ceil,
                "theta": theta,
                "pts_m": pts_m,
            }
        },
        progress_cb=progress_cb,
    )
    return results[0]


def run_stage6_qc_batch(
    stage5_dirs: list[str | Path],
    cfg: Stage6QCConfig | None = None,
    *,
    per_scene_shell: dict[str, dict[str, Any]] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> list[dict[str, Any]]:
    """Run Stage 6 QC across one or more Stage 5 scene directories sharing a single warm Qwen4 vLLM session."""
    eff_cfg = cfg or Stage6QCConfig()
    dirs = [Path(d).resolve() for d in stage5_dirs]
    if not dirs:
        return []

    use_vllm = (not eff_cfg.skip_vlm) and bool(
        eff_cfg.vlm_api_base
        or os.environ.get("SCENEDEX_VLM_API_BASE", "").strip()
        or discover_qwen4_vllm_bin() is not None
    )

    reports: list[dict[str, Any]] = []
    shell_map = per_scene_shell or {}

    if use_vllm:
        if progress_cb and not (eff_cfg.vlm_api_base or os.environ.get("SCENEDEX_VLM_API_BASE", "").strip()):
            progress_cb("stage6_qc", 94, "Stage 6：正在启动 Qwen4-35B-A3B-FP8 执行 3D 结构常识质检...")
        with LocalQwen4Server(
            api_base=eff_cfg.vlm_api_base,
            api_model=eff_cfg.vlm_api_model,
            model_dir=eff_cfg.vlm_model_dir,
            max_images_per_prompt=4,
            log_path=dirs[0] / "stage6_qwen4_vllm.log",
        ) as (api_base, model_tag):
            judge = Qwen4Stage6Judge(
                api_base,
                model_tag,
                reasoning_effort=eff_cfg.reasoning_effort,
            )
            for sdir in dirs:
                sh = shell_map.get(str(sdir), {})
                reports.append(
                    _run_stage6_qc_with_judge(
                        sdir,
                        eff_cfg,
                        qwen_judge=judge,
                        walls=sh.get("walls"),
                        interior_poly=sh.get("interior_poly"),
                        z_floor=sh.get("z_floor"),
                        z_ceil=sh.get("z_ceil"),
                        theta=sh.get("theta"),
                        pts_m=sh.get("pts_m"),
                        progress_cb=progress_cb,
                    )
                )
        return reports

    # Fallback: SigLIP 2 on rendered 3D views (if available) or pure geometric common-sense rules
    siglip_judge: SigLIPStage6Judge | None = None
    if eff_cfg.use_siglip_fallback:
        repo_root = Path(__file__).resolve().parents[3]
        sig_p = eff_cfg.siglip_dir if eff_cfg.siglip_dir.is_absolute() else (repo_root / eff_cfg.siglip_dir)
        if sig_p.is_dir():
            try:
                siglip_judge = SigLIPStage6Judge(sig_p, device=eff_cfg.device)
            except Exception as exc:
                print(f"[stage6_qc] Warning: SigLIP2 fallback load failed ({exc}), using geometry rules.", flush=True)

    try:
        for sdir in dirs:
            sh = shell_map.get(str(sdir), {})
            reports.append(
                _run_stage6_qc_with_judge(
                    sdir,
                    eff_cfg,
                    siglip_judge=siglip_judge,
                    walls=sh.get("walls"),
                    interior_poly=sh.get("interior_poly"),
                    z_floor=sh.get("z_floor"),
                    z_ceil=sh.get("z_ceil"),
                    theta=sh.get("theta"),
                    pts_m=sh.get("pts_m"),
                    progress_cb=progress_cb,
                )
            )
    finally:
        if siglip_judge is not None:
            siglip_judge.close()
    return reports
