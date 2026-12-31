"""Unit tests for furniture coarse-scaffold completion, Metric6D-free grounded alignment,
DINOv3+VLM same-model prototype clustering, and Stage 5 wall containment guards.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Point, box as shapely_box
import trimesh

from scenedex.pipeline.furniture_completion import (
    ScaffoldPlan,
    align_scaffold_furniture_world,
    build_furniture_scaffold_points,
    detect_furniture_scaffold_plan,
    detect_shelf_tier_fractions,
    estimate_room_floor_z,
    fit_room_floor_plane,
)
from scenedex.pipeline.prototype_instancing import (
    PROTOTYPE_SHAREABLE_FAMILIES,
    cluster_identical_prototypes_from_embeddings,
)
from scenedex.pipeline.stage4_pipeline import (
    _evaluate_pose_geometric_gates,
    rank_stage4_bundle_views,
    select_hybrid_a_fallback_ids,
)
from scenedex.pipeline.stage5_structure import (
    VerifiedWall,
    expand_walls_to_contain_objects,
    manhattan_box_to_obb,
)
from scenedex.schema import ObjectInstance, ObjectProfile


def _write_rgba_mask(path: Path, mask_bool: np.ndarray) -> Path:
    h, w = mask_bool.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = 160
    rgba[:, :, 3] = np.where(mask_bool, 255, 0).astype(np.uint8)
    cv2.imwrite(str(path), rgba)
    return path


def _make_box_points(lo: tuple[float, float, float], hi: tuple[float, float, float], n: int = 500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            rng.uniform(lo[0], hi[0], n),
            rng.uniform(lo[1], hi[1], n),
            rng.uniform(lo[2], hi[2], n),
        ]
    )


def test_floor_estimation_and_plane_fit() -> None:
    rng = np.random.default_rng(1)
    # Tilted floor z = 0.08 * x - 0.04 * y - 1.20 plus room wall/furniture points above it
    fx = rng.uniform(-2.0, 2.0, 1200)
    fy = rng.uniform(-2.0, 2.0, 1200)
    fz = 0.08 * fx - 0.04 * fy - 1.20 + rng.normal(0.0, 0.005, 1200)
    wall_pts = _make_box_points((-2.0, -2.0, -0.8), (2.0, 2.0, 1.2), n=600, seed=2)
    pts = np.vstack([np.column_stack([fx, fy, fz]), wall_pts])

    z_est = estimate_room_floor_z(pts)
    assert z_est is not None and abs(z_est - (-1.20)) < 0.12

    plane = fit_room_floor_plane(pts, z_est)
    assert plane is not None
    a, b, c = plane
    assert abs(a - 0.08) < 0.02
    assert abs(b - (-0.04)) < 0.02
    assert abs(c - (-1.20)) < 0.05


def test_detect_furniture_scaffold_plan_triggers_and_guards(tmp_path: Path) -> None:
    floor_z = -1.20

    # 1. Leg-truncated dining chair (only backrest + seat top observed, hovering 0.45m above floor)
    chair_trunc = _make_box_points((-0.24, -0.22, -0.75), (0.24, 0.22, -0.22), n=400, seed=10)
    plan_ch = detect_furniture_scaffold_plan("chair", chair_trunc, floor_z_m=floor_z)
    assert plan_ch is not None
    assert plan_ch.role == "dining_chair"
    assert not plan_ch.use_raw_crop_image
    assert 0.85 <= plan_ch.target_extents_m[1] <= 1.05

    # 2. Truncated office chair -> office_chair role
    plan_off = detect_furniture_scaffold_plan("office chair", chair_trunc, floor_z_m=floor_z)
    assert plan_off is not None and plan_off.role == "office_chair"

    # 3. Complete well-scanned dining chair touching floor -> MUST NOT trigger
    chair_full = _make_box_points((-0.24, -0.22, -1.19), (0.24, 0.22, -0.24), n=500, seed=11)
    assert detect_furniture_scaffold_plan("chair", chair_full, floor_z_m=floor_z) is None

    # 4. Leg-truncated dining table (tabletop only, hovering 0.62m above floor)
    table_trunc = _make_box_points((-0.90, -0.45, -0.56), (0.90, 0.45, -0.44), n=600, seed=12)
    plan_tbl = detect_furniture_scaffold_plan("dining table", table_trunc, floor_z_m=floor_z)
    assert plan_tbl is not None and plan_tbl.role == "dining_table"
    assert 1.65 <= plan_tbl.target_extents_m[0] <= 1.90
    assert 0.70 <= plan_tbl.target_extents_m[1] <= 0.82

    # 5. Leg-truncated coffee table -> coffee_table role
    coffee_trunc = _make_box_points((-0.55, -0.32, -0.86), (0.55, 0.32, -0.76), n=400, seed=13)
    plan_cof = detect_furniture_scaffold_plan("coffee table", coffee_trunc, floor_z_m=floor_z)
    assert plan_cof is not None and plan_cof.role == "coffee_table"

    # 6. Complete table reaching floor -> MUST NOT trigger
    table_full = _make_box_points((-0.90, -0.45, -1.19), (0.90, 0.45, -0.44), n=600, seed=14)
    assert detect_furniture_scaffold_plan("table", table_full, floor_z_m=floor_z) is None

    # 7. Truncated stool -> stool role
    stool_trunc = _make_box_points((-0.18, -0.18, -0.80), (0.18, 0.18, -0.68), n=300, seed=15)
    plan_st = detect_furniture_scaffold_plan("stool", stool_trunc, floor_z_m=floor_z)
    assert plan_st is not None and plan_st.role == "stool"

    # 8. Multi-tier shelf with heavy foreground occlusion holes in SAM 3 mask -> triggers shelf
    rng = np.random.default_rng(16)
    tier_zs = [-1.10, -0.70, -0.30, 0.10]
    shelf_pts = np.vstack(
        [
            np.column_stack([rng.uniform(-0.75, 0.75, 250), rng.uniform(-0.20, 0.20, 250), rng.normal(tz, 0.012, 250)])
            for tz in tier_zs
        ]
    )
    holey_mask = np.zeros((200, 200), dtype=bool)
    holey_mask[20:180, 20:180] = True
    # Punch large foreground decor holes inside the convex hull (fill ratio ~0.46)
    holey_mask[35:85, 35:165] = False
    holey_mask[100:155, 40:160] = False
    holey_p = _write_rgba_mask(tmp_path / "shelf_holey.png", holey_mask)

    plan_sh = detect_furniture_scaffold_plan("shelf", shelf_pts, floor_z_m=floor_z, ref_rgba_path=holey_p)
    assert plan_sh is not None
    assert plan_sh.role == "shelf"
    assert plan_sh.use_raw_crop_image is True
    assert len(plan_sh.tier_fracs) == 4
    assert plan_sh.mask_fill_ratio is not None and plan_sh.mask_fill_ratio < 0.72

    # 9. Solid unoccluded bookcase (convex fill ~1.0) -> MUST NOT trigger
    solid_mask = np.zeros((200, 200), dtype=bool)
    solid_mask[20:180, 20:180] = True
    solid_p = _write_rgba_mask(tmp_path / "shelf_solid.png", solid_mask)
    assert detect_furniture_scaffold_plan("shelf", shelf_pts, floor_z_m=floor_z, ref_rgba_path=solid_p) is None

    # 10. Non-furniture & non-indoor scene guards
    assert detect_furniture_scaffold_plan("vase", chair_trunc, floor_z_m=floor_z) is None
    assert detect_furniture_scaffold_plan("chair", chair_trunc, floor_z_m=floor_z, scene_type="retail") is None

    # 11. Truncated desk with an active Stage 3a amodal_prior still builds a full table scaffold
    narrow_desk = _make_box_points((-0.60, -0.18, -0.48), (0.60, 0.18, -0.42), n=300, seed=17)
    am_prior = {"active": True, "amodal_extents_m": [1.50, 0.85, 0.76], "manhattan_yaw_rad": 0.0}
    plan_am = detect_furniture_scaffold_plan("desk", narrow_desk, floor_z_m=floor_z, amodal_prior=am_prior)
    assert plan_am is not None and plan_am.role == "dining_table"
    assert plan_am.target_extents_m[0] >= 1.45 and plan_am.target_extents_m[2] >= 0.80
    assert plan_am.manhattan_yaw_rad == 0.0

    # 12. Nearly-square desk with diagonally skewed point density must align to straight edges, NOT diagonal PCA!
    rng_sq = np.random.default_rng(77)
    base_sq = _make_box_points((-0.65, -0.60, -0.46), (0.65, 0.60, -0.42), n=500, seed=78)
    # Add heavy point density on two opposite corners (+X,+Y) and (-X,-Y) which twists PCA 45 deg!
    c1 = _make_box_points((0.25, 0.25, -0.46), (0.65, 0.60, -0.42), n=400, seed=79)
    c2 = _make_box_points((-0.65, -0.60, -0.46), (-0.25, -0.25, -0.42), n=400, seed=80)
    skewed_pts = np.vstack([base_sq, c1, c2])
    plan_sq = ScaffoldPlan("dining_table", "test", [1.30, 0.78, 1.20], [], False, floor_z, floor_z, 0.04, 0.74)
    sq_res = align_scaffold_furniture_world(_build_synthetic_table_mesh(), skewed_pts, plan_sq)
    u_x = sq_res["T_world_obj_m"][:2, 0]
    yaw_err = min(abs(np.degrees(np.arctan2(u_x[1], u_x[0]))), abs(90.0 - abs(np.degrees(np.arctan2(u_x[1], u_x[0])))))
    assert yaw_err < 6.0  # aligned cleanly to straight edges, not 45° diagonal!


def test_rank_stage4_bundle_views_blocks_unclipped_sliver_hijack() -> None:
    # Large desk: a tiny unclipped sliver behind monitors (1.2% area) must NOT beat a clear 26% clipped view!
    views_desk = [
        {"frame_id": "sliver", "area_frac": 0.012, "occ_boundary_ratio": 0.05, "completeness_tier": 2, "clipped": False, "ref_quality": 1800.0},
        {"frame_id": "full_clipped", "area_frac": 0.26, "occ_boundary_ratio": 0.04, "completeness_tier": 0, "clipped": True, "ref_quality": 5500.0},
    ]
    ranked = rank_stage4_bundle_views(views_desk, is_large_object=True)
    assert ranked[0]["frame_id"] == "full_clipped"

    # Regular object: a genuinely substantial unclipped view (14% area vs 22% clipped) STILL wins rank 0!
    views_chair = [
        {"frame_id": "complete", "area_frac": 0.14, "occ_boundary_ratio": 0.05, "completeness_tier": 2, "clipped": False, "ref_quality": 14000.0},
        {"frame_id": "closeup_clipped", "area_frac": 0.22, "occ_boundary_ratio": 0.02, "completeness_tier": 0, "clipped": True, "ref_quality": 5200.0},
    ]
    ranked_ch = rank_stage4_bundle_views(views_chair, is_large_object=False)
    assert ranked_ch[0]["frame_id"] == "complete"


def test_detect_shelf_tier_fractions() -> None:
    rng = np.random.default_rng(21)
    # 4 distinct shelves across 1.2m vertical span
    zs4 = [0.05, 0.45, 0.85, 1.25]
    pts4 = np.vstack(
        [np.column_stack([rng.uniform(0, 1.4, 300), rng.uniform(0, 0.4, 300), rng.normal(z, 0.01, 300)]) for z in zs4]
    )
    fracs4 = detect_shelf_tier_fractions(pts4)
    assert len(fracs4) == 4
    assert np.allclose(fracs4, [0.0, 0.333, 0.667, 1.0], atol=0.09)

    # 3 distinct shelves
    zs3 = [0.0, 0.50, 1.00]
    pts3 = np.vstack(
        [np.column_stack([rng.uniform(0, 1.0, 300), rng.uniform(0, 0.35, 300), rng.normal(z, 0.01, 300)]) for z in zs3]
    )
    fracs3 = detect_shelf_tier_fractions(pts3)
    assert len(fracs3) == 3
    assert abs(fracs3[1] - 0.50) < 0.09


def test_build_furniture_scaffold_points_all_roles() -> None:
    roles = [
        ("dining_chair", [0.48, 0.96, 0.50], []),
        ("office_chair", [0.60, 1.05, 0.58], []),
        ("dining_table", [1.80, 0.76, 0.90], []),
        ("coffee_table", [1.10, 0.44, 0.62], []),
        ("shelf", [1.50, 1.25, 0.42], [0.05, 0.37, 0.68, 0.98]),
        ("stool", [0.38, 0.65, 0.38], []),
    ]
    for role, ext, tiers in roles:
        plan = ScaffoldPlan(
            role=role,
            reason="unit_test",
            target_extents_m=ext,
            tier_fracs=tiers,
            use_raw_crop_image=(role == "shelf"),
            floor_z_local=-1.2,
            floor_z_clamp=-1.2,
            observed_height_m=0.5,
            floor_gap_m=0.3,
        )
        pts = build_furniture_scaffold_points(plan, n_points=2048)
        assert pts.shape == (2048, 3)
        assert pts.dtype == np.float32
        assert np.all(np.isfinite(pts))
        assert float(np.abs(pts).max()) <= 1.01

        if role == "dining_chair":
            top_pts = pts[pts[:, 1] > 0.35]
            bot_pts = pts[pts[:, 1] < -0.50]
            assert len(top_pts) > 80 and float(np.median(top_pts[:, 2])) < -0.15  # backrest on -Z
            assert len(bot_pts) > 80  # 4 grounded legs exist near bottom


def _build_synthetic_chair_mesh() -> trimesh.Trimesh:
    """Clean OpenGL Y-up (+Z front, -Z backrest) chair mesh for alignment tests."""
    seat = trimesh.creation.box(extents=[0.46, 0.06, 0.46])
    seat.apply_translation([0.0, 0.46, 0.0])
    back = trimesh.creation.box(extents=[0.46, 0.50, 0.06])
    back.apply_translation([0.0, 0.71, -0.20])
    parts = [seat, back]
    for sx in (-0.19, 0.19):
        for sz in (-0.19, 0.19):
            leg = trimesh.creation.box(extents=[0.04, 0.45, 0.04])
            leg.apply_translation([sx, 0.225, sz])
            parts.append(leg)
    return trimesh.util.concatenate(parts)


def _build_synthetic_table_mesh() -> trimesh.Trimesh:
    top = trimesh.creation.box(extents=[1.80, 0.05, 0.90])
    top.apply_translation([0.0, 0.735, 0.0])
    parts = [top]
    for sx in (-0.78, 0.78):
        for sz in (-0.36, 0.36):
            leg = trimesh.creation.box(extents=[0.06, 0.71, 0.06])
            leg.apply_translation([sx, 0.355, sz])
            parts.append(leg)
    return trimesh.util.concatenate(parts)


def _build_synthetic_shelf_mesh() -> trimesh.Trimesh:
    parts = []
    for y in (0.05, 0.43, 0.81, 1.18):
        b = trimesh.creation.box(extents=[1.50, 0.04, 0.40])
        b.apply_translation([0.0, y, 0.0])
        parts.append(b)
    for sx in (-0.73, 0.73):
        for sz in (-0.18, 0.18):
            p = trimesh.creation.box(extents=[0.04, 1.20, 0.04])
            p.apply_translation([sx, 0.60, sz])
            parts.append(p)
    return trimesh.util.concatenate(parts)


def test_align_scaffold_furniture_world_table_chair_and_shelf() -> None:
    floor_z = -1.20

    # 1. Dining table alignment from tabletop-only Stage 2 point cloud
    tbl_s2 = _make_box_points((0.10, -0.45, -0.48), (1.90, 0.45, -0.43), n=600, seed=30)
    tbl_plan = ScaffoldPlan("dining_table", "test", [1.80, 0.76, 0.90], [], False, floor_z, floor_z, 0.05, 0.72)
    tbl_res = align_scaffold_furniture_world(_build_synthetic_table_mesh(), tbl_s2, tbl_plan)
    assert tbl_res["stage2_chamfer_med_mm"] < 35.0
    wm_tbl = tbl_res["world_mesh"]
    assert abs(float(wm_tbl.bounds[0][2]) - floor_z) <= 0.02
    assert abs(float(wm_tbl.bounds[1][2]) - (-0.43)) <= 0.04

    # 2. Dining chair (backrest-only Stage 2 points) facing a dining table along +Y
    table_hints = [{"instance_id": "obj_001_table", "seg_a": [0.40, 0.0, -0.44], "seg_b": [1.60, 0.0, -0.44], "n_up": [0.0, 0.0, 1.0]}]
    # Chair sits at (1.0, -0.70), backrest at y = -0.90, z in [-0.74, -0.24], facing +Y toward table
    ch_s2 = _make_box_points((0.77, -0.93, -0.74), (1.23, -0.87, -0.24), n=450, seed=31)
    ch_plan = ScaffoldPlan("dining_chair", "test", [0.46, 0.96, 0.46], [], False, floor_z, floor_z, 0.50, 0.46)
    ch_res = align_scaffold_furniture_world(_build_synthetic_chair_mesh(), ch_s2, ch_plan, table_hints=table_hints)
    assert ch_res["stage2_chamfer_med_mm"] < 35.0
    front_dir = ch_res["T_world_obj_m"][:3, 2]  # canonical +Z in world
    assert float(front_dir[1]) > 0.85  # faces +Y toward table!
    assert abs(float(ch_res["world_mesh"].bounds[0][2]) - floor_z) <= 0.02

    # 3. Chair alignment WITHOUT table hints (full 360° search)
    ch_res_free = align_scaffold_furniture_world(_build_synthetic_chair_mesh(), ch_s2, ch_plan, table_hints=None)
    assert ch_res_free["stage2_chamfer_med_mm"] < 40.0

    # 4. Multi-tier shelf alignment facing interior cameras (+X), with foot extension down to floor
    rng = np.random.default_rng(32)
    sh_s2 = np.vstack(
        [
            np.column_stack([rng.uniform(-0.40, 0.00, 200), rng.uniform(-0.75, 0.75, 200), rng.normal(tz, 0.015, 200)])
            for tz in (-1.05, -0.65, -0.25, 0.15)
        ]
    )
    cam_pos = np.array([[1.60, 0.0, 0.2], [1.40, 0.5, 0.2]], dtype=np.float64)
    sh_plan = ScaffoldPlan("shelf", "test", [1.50, 1.20, 0.40], [0.05, 0.37, 0.68, 0.98], True, floor_z, floor_z, 1.20, 0.15)
    sh_res = align_scaffold_furniture_world(_build_synthetic_shelf_mesh(), sh_s2, sh_plan, camera_positions=cam_pos)
    assert sh_res["stage2_chamfer_med_mm"] < 45.0
    assert float(sh_res["T_world_obj_m"][0, 2]) > 0.85  # shelf +Z front faces +X cameras!
    # Foot extension brings lowest Z down to floor_z (-1.20)
    assert float(sh_res["world_mesh"].bounds[0][2]) <= floor_z + 0.03


def test_stage4_qa_scaffold_geometric_gates_and_fallback_exclusion() -> None:
    # Backrest-only Stage 2 OBB centered at z=-0.45 with height=0.45m; completed chair centered at z=-0.72, height=0.96m
    s2_obj = {
        "obb": {"center": [1.0, -0.70, -0.45], "extent": [0.48, 0.22, 0.45]},
        "profile": {"category": "chair"},
    }
    T_wo = np.eye(4, dtype=np.float64)
    T_wo[:3, 3] = [1.02, -0.68, -0.72]

    pose_ok = {
        "category": "chair",
        "method": "scaffold_3d_grounded",
        "scaffold_role": "dining_chair",
        "stage2_chamfer_med_mm": 24.5,
        "final_multiview_mask_iou": 0.22,  # raw occluded 2D IoU would fail normal gate!
        "extents_m": [0.46, 0.96, 0.48],
        "T_world_obj_m": T_wo.tolist(),
    }
    ok, reasons, _ = _evaluate_pose_geometric_gates(pose_ok, s2_obj, min_iou=0.48, min_iou_large=0.38)
    assert ok and reasons == []

    # Reject if 3D Stage 2 Chamfer error is too large
    pose_bad_chamf = dict(pose_ok, stage2_chamfer_med_mm=88.0)
    ok_c, reasons_c, _ = _evaluate_pose_geometric_gates(pose_bad_chamf, s2_obj, min_iou=0.48, min_iou_large=0.38)
    assert not ok_c and any("scaffold_3d_chamfer" in r for r in reasons_c)

    # Reject if horizontal XY drift is excessive
    T_drift = np.eye(4, dtype=np.float64)
    T_drift[:3, 3] = [1.85, -0.70, -0.72]
    pose_bad_xy = dict(pose_ok, T_world_obj_m=T_drift.tolist())
    ok_xy, reasons_xy, _ = _evaluate_pose_geometric_gates(pose_bad_xy, s2_obj, min_iou=0.48, min_iou_large=0.38)
    assert not ok_xy and any("scaffold_xy_drift" in r for r in reasons_xy)

    # Verify scaffold generators are excluded from automatic TripoSG fallback
    fb_ids = select_hybrid_a_fallback_ids(
        qa_report={"rejected": [{"instance_id": "obj_006_chair", "reject_reasons": ["low_mv_iou(0.20<0.38)"]}]},
        gen_metadata={"obj_006_chair": {"generator": "Hunyuan3D-Omni(scaffold:dining_chair)"}},
        manifest=[{"instance_id": "obj_006_chair", "planar_wall_art": False}],
    )
    assert fb_ids == []


def test_cluster_identical_prototypes_from_embeddings() -> None:
    def _mk_obj(iid: str, cat: str, ext: tuple[float, float, float], n_pts: int) -> ObjectInstance:
        return ObjectInstance(
            instance_id=iid,
            obb=manhattan_box_to_obb(0.0, ext[0], 0.0, ext[1], 0.0, ext[2], 0.0),
            profile=ObjectProfile(category=cat, fine_grained_name=cat),
            extra={"num_points_3d": n_pts, "merged_views": 8},
        )

    def _unit(vec: list[float]) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64)
        return v / np.linalg.norm(v)

    # 5 matching dining chairs + 1 different-style chair + 1 oversized chair + 1 dining table
    objs = [
        _mk_obj("obj_002_chair", "chair", (0.46, 0.48, 0.96), 4200),  # hero (most 3D points)
        _mk_obj("obj_003_chair", "chair", (0.47, 0.48, 0.95), 2500),
        _mk_obj("obj_006_chair", "chair", (0.46, 0.47, 0.96), 1900),
        _mk_obj("obj_008_chair", "chair", (0.46, 0.48, 0.96), 3100),
        _mk_obj("obj_010_chair", "chair", (0.48, 0.49, 0.96), 2800),
        _mk_obj("obj_011_chair_diff", "chair", (0.46, 0.48, 0.96), 2000),  # visually different
        _mk_obj("obj_012_chair_wide", "chair", (0.85, 0.85, 0.96), 2000),  # width ratio > 1.40
        _mk_obj("obj_001_table", "dining table", (1.80, 0.90, 0.76), 9000),  # different family
    ]
    base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    emb = {
        "obj_002_chair": _unit([1.0, 0.05, 0.0, 0.0]),
        "obj_003_chair": _unit([0.95, 0.30, 0.0, 0.0]),
        "obj_006_chair": _unit([0.92, -0.35, 0.15, 0.0]),
        "obj_008_chair": _unit([0.94, 0.25, -0.20, 0.0]),
        "obj_010_chair": _unit([0.96, -0.20, 0.15, 0.0]),
        "obj_011_chair_diff": _unit([0.20, 0.0, 0.98, 0.0]),  # low sim (~0.20)
        "obj_012_chair_wide": base.copy(),  # identical feature, but physically too wide!
        "obj_001_table": base.copy(),  # identical feature, but table != chair
    }

    clusters = cluster_identical_prototypes_from_embeddings(
        objs,
        emb,
        allowed_families=PROTOTYPE_SHAREABLE_FAMILIES,
    )
    assert len(clusters) == 1
    c = clusters[0]
    assert c.family == "chair"
    assert c.hero_id == "obj_002_chair"
    assert c.member_ids == ["obj_002_chair", "obj_003_chair", "obj_006_chair", "obj_008_chair", "obj_010_chair"]
    assert c.verified_by == "dinov3"

    # Gray-zone VLM test: similarity = 0.68 in [0.64, 0.72)
    o_a = _mk_obj("s1", "stool", (0.36, 0.36, 0.65), 1000)
    o_b = _mk_obj("s2", "stool", (0.37, 0.37, 0.65), 1800)
    emb_gray = {
        "s1": _unit([1.0, 0.0]),
        "s2": _unit([0.68, float(np.sqrt(1.0 - 0.68**2))]),
    }
    dummy_img = Image.new("RGB", (32, 32), (200, 200, 200))
    imgs = {"s1": dummy_img, "s2": dummy_img}

    # Without VLM -> does not merge
    assert cluster_identical_prototypes_from_embeddings([o_a, o_b], emb_gray, images_by_id=imgs) == []
    # With VLM rejecting -> does not merge
    assert cluster_identical_prototypes_from_embeddings(
        [o_a, o_b], emb_gray, images_by_id=imgs, vlm_verify_fn=lambda _a, _b, _c: False
    ) == []
    # With VLM confirming -> merges with hero=s2 and verified_by="dinov3+vlm"
    cl_vlm = cluster_identical_prototypes_from_embeddings(
        [o_a, o_b], emb_gray, images_by_id=imgs, vlm_verify_fn=lambda _a, _b, _c: True
    )
    assert len(cl_vlm) == 1
    assert cl_vlm[0].hero_id == "s2"
    assert cl_vlm[0].verified_by == "dinov3+vlm"


def test_expand_walls_to_contain_objects_and_false_window_guard() -> None:
    z_floor, z_ceil = -1.20, 1.30
    # Room box x in [0.08, 3.80], y in [-2.60, 1.40]
    # wall_01 (left) has a false heuristic window; wall_00 (bottom) has a real door at x in [1.20, 2.00]
    walls = [
        VerifiedWall(
            "wall_00",
            np.array([0.08, -2.60]),
            np.array([3.80, -2.60]),
            z_floor,
            z_ceil,
            0.10,
            2000,
            0.95,
            True,
            (0.0, 1.0),
            opening_type="door",
            opening_t0=1.12,  # 0.08 + 1.12 = 1.20
            opening_t1=1.92,  # 0.08 + 1.92 = 2.00
            opening_z0=z_floor,
            opening_z1=0.80,
        ),
        VerifiedWall(
            "wall_01",
            np.array([0.08, -2.60]),
            np.array([0.08, 1.40]),
            z_floor,
            z_ceil,
            0.10,
            1200,
            0.80,
            True,
            (1.0, 0.0),
            opening_type="window",
            opening_t0=0.80,
            opening_t1=2.60,
            opening_z0=-0.50,
            opening_z1=1.00,
        ),
        VerifiedWall("wall_02", np.array([3.80, -2.60]), np.array([3.80, 1.40]), z_floor, z_ceil, 0.10, 2000, 0.95, True, (-1.0, 0.0)),
        VerifiedWall("wall_03", np.array([0.08, 1.40]), np.array([3.80, 1.40]), z_floor, z_ceil, 0.10, 2000, 0.95, True, (0.0, -1.0)),
    ]
    poly = shapely_box(0.08, -2.60, 3.80, 1.40)

    # Shelf protrudes past left wall to x = -0.44; distant outlier sits at x = -2.40 (must be ignored!)
    shelf_obj = ObjectInstance(
        instance_id="obj_009_shelf",
        obb=manhattan_box_to_obb(-0.44, 0.07, -1.40, 0.10, -1.20, 0.05, 0.0),
        profile=ObjectProfile(category="shelf", fine_grained_name="4-tier shelf"),
    )
    outlier_obj = ObjectInstance(
        instance_id="obj_099_outlier",
        obb=manhattan_box_to_obb(-2.40, -1.90, -0.50, 0.20, -1.00, 0.20, 0.0),
        profile=ObjectProfile(category="chair", fine_grained_name="stray chair"),
    )
    # Real wall-band RGB-D scan points reaching x = -0.45 behind the shelf (zero points near outlier)
    pts_m = _make_box_points((-0.45, -1.45, -0.90), (0.06, 0.15, 0.40), n=400, seed=40)

    new_walls, new_poly, expanded = expand_walls_to_contain_objects(
        walls,
        poly,
        [shelf_obj, outlier_obj],
        None,
        pts_m,
        0.0,
        raw_windows=[],
        margin_m=0.03,
    )
    assert expanded == ["wall_01"]
    w_by_id = {w.wall_id: w for w in new_walls}

    # Left wall moved flush behind shelf (-0.44 - 0.03 = -0.47) and false heuristic window cleared!
    assert abs(float(w_by_id["wall_01"].a_m[0]) - (-0.47)) < 1e-4
    assert abs(float(w_by_id["wall_01"].b_m[0]) - (-0.47)) < 1e-4
    assert w_by_id["wall_01"].opening_type is None

    # Bottom wall extended to x = -0.47 while door stayed at EXACT world x in [1.20, 2.00]!
    w0 = w_by_id["wall_00"]
    assert abs(float(w0.a_m[0]) - (-0.47)) < 1e-4
    door_x0 = float(w0.a_m[0]) + w0.opening_t0
    door_x1 = float(w0.a_m[0]) + w0.opening_t1
    assert abs(door_x0 - 1.20) < 1e-3
    assert abs(door_x1 - 2.00) < 1e-3

    # Interior polygon now contains the shelf and ignores the outlier
    assert new_poly.contains(Point(-0.44, -0.65))
    assert not new_poly.contains(Point(-2.10, -0.10))

    # When SpatialLM genuinely predicted a window on wall_01, preserve it!
    new_walls_win, _, _ = expand_walls_to_contain_objects(
        walls,
        poly,
        [shelf_obj],
        None,
        pts_m,
        0.0,
        raw_windows=[{"position": [-0.15, -0.50, 0.25], "width": 1.2, "height": 1.1}],
        margin_m=0.03,
    )
    w1_win = next(w for w in new_walls_win if w.wall_id == "wall_01")
    assert w1_win.opening_type == "window"
