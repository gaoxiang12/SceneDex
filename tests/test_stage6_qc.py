"""Unit tests for Stage 6: 3D Object Structural Common-Sense & Model Self-Recognition QC."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from scenedex.pipeline.job_manager import _sanitize_public_stage_and_message
from scenedex.pipeline.stage5_structure import manhattan_box_to_obb
from scenedex.pipeline.stage6_qc import (
    ObjectQCVerdict,
    Stage6QCConfig,
    _reconstruct_shell_from_scene_map,
    check_legitimate_spatial_overlap,
    classify_structural_family,
    compute_object_structural_metrics,
    compute_overlap_keep_score,
    detect_and_resolve_object_overlaps,
    finalize_object_verdict,
    render_object_qc_sheet,
    render_overlap_pair_sheet,
    run_stage6_qc,
)
from scenedex.schema import (
    GroundPolyline,
    ObjectInstance,
    ObjectProfile,
    PriceEstimate,
    SceneMap,
    StructurePlane,
)


def _make_complete_table_mesh(z_floor: float = -1.0) -> trimesh.Trimesh:
    """Create a complete 4-legged table mesh (60x45x75cm) resting on `z_floor`."""
    parts = []
    top = trimesh.creation.box(extents=[0.60, 0.45, 0.04])
    top.apply_translation([0.0, 0.0, z_floor + 0.73])
    parts.append(top)
    for sx in (-0.25, 0.25):
        for sy in (-0.18, 0.18):
            leg = trimesh.creation.box(extents=[0.04, 0.04, 0.71])
            leg.apply_translation([sx, sy, z_floor + 0.355])
            parts.append(leg)
    m = trimesh.util.concatenate(parts)
    rgba = np.tile(np.array([185, 175, 160, 255], dtype=np.uint8), (len(m.vertices), 1))
    m.visual = trimesh.visual.ColorVisuals(mesh=m, vertex_colors=rgba)
    return m


def _make_broken_single_leg_chair_mesh(z_floor: float = -1.0) -> trimesh.Trimesh:
    """Reproduce the 42444866 failure mode: 1 single stick leg + small triangular corner scrap."""
    leg = trimesh.creation.cylinder(radius=0.018, height=0.72, sections=10)
    leg.apply_translation([-0.15, -0.15, z_floor + 0.36])
    corner = trimesh.creation.box(extents=[0.35, 0.35, 0.025])
    corner.apply_translation([0.0, 0.0, z_floor + 0.72])
    m = trimesh.util.concatenate([leg, corner])
    rgba = np.tile(np.array([110, 96, 78, 255], dtype=np.uint8), (len(m.vertices), 1))
    m.visual = trimesh.visual.ColorVisuals(mesh=m, vertex_colors=rgba)
    return m


def _make_floating_truncated_cabinet_mesh(z_floor: float = -1.0) -> trimesh.Trimesh:
    """Reproduce the 42446527 #33 failure mode: 26cm tall truncated wedge floating +37cm above floor."""
    wedge = trimesh.creation.box(extents=[0.50, 0.28, 0.26])
    wedge.apply_translation([0.0, 0.0, z_floor + 0.50])
    rgba = np.tile(np.array([62, 48, 36, 255], dtype=np.uint8), (len(wedge.vertices), 1))
    wedge.visual = trimesh.visual.ColorVisuals(mesh=wedge, vertex_colors=rgba)
    return wedge


def _make_obj(
    iid: str,
    category: str,
    name: str,
    mesh_path: str,
    mesh: trimesh.Trimesh,
    *,
    is_fixture: bool = False,
    price_med: float | None = None,
) -> ObjectInstance:
    b0, b1 = mesh.bounds
    obb = manhattan_box_to_obb(float(b0[0]), float(b1[0]), float(b0[1]), float(b1[1]), float(b0[2]), float(b1[2]), 0.0)
    pe = (
        PriceEstimate(
            currency="CNY",
            replacement_low=price_med * 0.7,
            replacement_high=price_med * 1.3,
            replacement_median=price_med,
            resale_low=price_med * 0.3,
            resale_high=price_med * 0.5,
            asset_class="furniture",
            confidence=0.6,
        )
        if price_med is not None
        else None
    )
    return ObjectInstance(
        instance_id=iid,
        obb=obb,
        profile=ObjectProfile(
            category=category,
            fine_grained_name=name,
            price_estimate=pe,
        ),
        mesh_path=mesh_path,
        extra={
            "name_zh": name,
            "hd_uv_textured": not is_fixture,
            "stage5_fixture": is_fixture,
        },
    )


def test_classify_structural_family_mappings() -> None:
    assert classify_structural_family("dining chair").family == "chair"
    assert classify_structural_family("office chair").strict_structural is True
    assert classify_structural_family("dining table").family == "table"
    assert classify_structural_family("nightstand").family == "cabinet"
    assert classify_structural_family("radiator").family == "flat_panel"
    assert classify_structural_family("radiator").strict_structural is False
    assert classify_structural_family("painting").family == "flat_panel"
    assert classify_structural_family("table lamp").family == "lamp"
    assert classify_structural_family("sofa cushion").family == "generic"


def test_structural_metrics_detect_single_leg_and_floating_cabinet() -> None:
    z_floor = -1.0

    # Complete 4-legged table -> wide centered base with 4 distinct foot clusters, zero warnings
    m_table = _make_complete_table_mesh(z_floor)
    o_table = _make_obj("obj_001_table", "desk", "Office Desk", "assets/objects/t.glb", m_table)
    mt = compute_object_structural_metrics(o_table, m_table, floor_z_m=z_floor)
    assert mt.mesh_exists
    assert not mt.hard_geom_failures
    assert not mt.soft_geom_warnings
    assert mt.base_component_count == 4
    assert mt.base_support_span_ratio is not None and mt.base_support_span_ratio >= 0.70

    # Single-leg chair corner -> narrow asymmetric base warning (1 base cluster, low span ratio)
    m_chair = _make_broken_single_leg_chair_mesh(z_floor)
    o_chair = _make_obj("obj_005_chair", "dining chair", "Broken Chair", "assets/objects/c.glb", m_chair)
    mc = compute_object_structural_metrics(o_chair, m_chair, floor_z_m=z_floor)
    assert mc.base_component_count == 1
    assert mc.base_support_span_ratio is not None and mc.base_support_span_ratio < 0.25
    assert any(w.startswith("narrow_base_support") for w in mc.soft_geom_warnings)

    # Severely truncated 18cm chair fragment -> hard geometric failure
    m_tiny = trimesh.creation.box(extents=[0.40, 0.35, 0.18])
    m_tiny.apply_translation([0.0, 0.0, z_floor + 0.55])
    o_tiny = _make_obj("obj_008_chair", "chair", "Chair Tube", "assets/objects/c2.glb", m_tiny)
    m_tiny_met = compute_object_structural_metrics(o_tiny, m_tiny, floor_z_m=z_floor)
    assert any("severely_truncated_height" in f for f in m_tiny_met.hard_geom_failures)

    # Floating truncated #33 nightstand -> height + floating warnings
    m_cab = _make_floating_truncated_cabinet_mesh(z_floor)
    o_cab = _make_obj("obj_033_nightstand", "nightstand", "Truncated Nightstand", "assets/objects/n.glb", m_cab)
    mn = compute_object_structural_metrics(o_cab, m_cab, floor_z_m=z_floor)
    assert any(w.startswith("height_below_typical") for w in mn.soft_geom_warnings)
    assert any(w.startswith("floating_above_floor") for w in mn.soft_geom_warnings)

    # Rotated thin wall radiator -> oriented XY PCA keeps true ~6cm depth (not AABB-inflated!)
    m_rad = trimesh.creation.box(extents=[0.95, 0.06, 0.52])
    m_rad.apply_transform(trimesh.transformations.rotation_matrix(np.radians(45.0), [0, 0, 1]))
    o_rad = _make_obj("obj_003_radiator", "radiator", "White Panel Radiator", "assets/objects/r.glb", m_rad)
    mr = compute_object_structural_metrics(o_rad, m_rad, floor_z_m=z_floor)
    assert 90.0 <= mr.world_wdh_cm[0] <= 100.0
    assert mr.world_wdh_cm[1] <= 9.0  # true oriented thickness, NOT ~70cm world AABB!


def test_render_object_qc_sheet_and_blind_guard(tmp_path: Path) -> None:
    m_chair = _make_broken_single_leg_chair_mesh(-1.0)
    out_jpg = tmp_path / "chair_sheet.jpg"
    sheet, panels = render_object_qc_sheet(m_chair, out_path=out_jpg)
    assert out_jpg.is_file()
    assert isinstance(sheet, Image.Image)
    assert len(panels) == 6
    assert sheet.width == 320 * 3
    assert sheet.height == 300 * 2 + 30

    # Strict Blind Self-Recognition Guard: even if Pass 2 is sycophantic and returns passed=True,
    # a non-fixture structural furniture object whose blind Pass 1 saw "partial_fragment" MUST be rejected!
    o_chair = _make_obj("obj_005_chair", "dining chair", "Broken Chair", "assets/objects/c.glb", m_chair)
    mc = compute_object_structural_metrics(o_chair, m_chair, floor_z_m=-1.0)
    verdict = finalize_object_verdict(
        o_chair,
        mc,
        blind_result={
            "recognized_category": "partial_fragment",
            "recognized_as_complete_object": False,
            "observed_parts": ["1 leg", "triangular corner"],
        },
        verify_result={
            "self_recognition_matches": True,
            "structurally_complete": True,
            "physically_plausible": True,
            "completeness_score": 0.72,
            "passed": True,
        },
    )
    assert not verdict.passed
    assert "blind_self_recognition_fragment" in verdict.defects
    assert verdict.completeness_score <= 0.35

    # Flat panel (painting / radiator) trusts Pass 2 even when blind Pass 1 called it a generic slab/box
    m_paint = trimesh.creation.box(extents=[0.90, 0.02, 1.20])
    o_paint = _make_obj("obj_005_painting", "painting", "Framed Painting", "assets/objects/p.glb", m_paint)
    mp = compute_object_structural_metrics(o_paint, m_paint, floor_z_m=-1.0)
    v_paint = finalize_object_verdict(
        o_paint,
        mp,
        blind_result={"recognized_category": "flat wall panel", "recognized_as_complete_object": True},
        verify_result={
            "self_recognition_matches": False,
            "structurally_complete": True,
            "physically_plausible": True,
            "completeness_score": 0.90,
            "passed": True,
            "verdict_reason_zh": "完整平面挂画",
        },
    )
    assert v_paint.passed


def test_run_stage6_qc_filters_and_rebuilds_outputs(tmp_path: Path) -> None:
    z_floor, z_ceil = -1.0, 1.6
    s5_dir = tmp_path / "stage5_test_scene"
    map_dir = s5_dir / "scene_map"
    obj_dir = map_dir / "assets" / "objects"
    obj_dir.mkdir(parents=True)

    m_table = _make_complete_table_mesh(z_floor)
    m_chair = _make_broken_single_leg_chair_mesh(z_floor)
    m_cab = _make_floating_truncated_cabinet_mesh(z_floor)
    m_table.export(str(obj_dir / "obj_002_table.glb"))
    m_chair.export(str(obj_dir / "obj_005_chair.glb"))
    m_cab.export(str(obj_dir / "obj_033_nightstand.glb"))

    o_table = _make_obj("obj_002_table", "desk", "Office Desk", "assets/objects/obj_002_table.glb", m_table, is_fixture=True, price_med=500.0)
    o_chair = _make_obj("obj_005_chair", "dining chair", "Broken Chair", "assets/objects/obj_005_chair.glb", m_chair, price_med=650.0)
    o_cab = _make_obj("obj_033_nightstand", "nightstand", "Broken Nightstand", "assets/objects/obj_033_nightstand.glb", m_cab, price_med=400.0)

    floor_poly = [(-1.5, -1.5, z_floor), (1.5, -1.5, z_floor), (1.5, 1.5, z_floor), (-1.5, 1.5, z_floor)]
    ceil_poly = [(-1.5, -1.5, z_ceil), (1.5, -1.5, z_ceil), (1.5, 1.5, z_ceil), (-1.5, 1.5, z_ceil)]
    walls_struct = [
        StructurePlane(plane_id="floor_00", label="floor", normal=(0, 0, 1), offset=-z_floor, polygon_3d=floor_poly),
        StructurePlane(plane_id="ceiling_00", label="ceiling", normal=(0, 0, -1), offset=z_ceil, polygon_3d=ceil_poly),
        StructurePlane(plane_id="wall_00", label="wall", normal=(0, 1, 0), offset=1.5, polygon_3d=[(-1.5, -1.5, z_floor), (1.5, -1.5, z_floor), (1.5, -1.5, z_ceil), (-1.5, -1.5, z_ceil)]),
        StructurePlane(plane_id="wall_01", label="wall", normal=(-1, 0, 0), offset=1.5, polygon_3d=[(1.5, -1.5, z_floor), (1.5, 1.5, z_floor), (1.5, 1.5, z_ceil), (1.5, -1.5, z_ceil)]),
        StructurePlane(plane_id="wall_02", label="wall", normal=(0, -1, 0), offset=1.5, polygon_3d=[(1.5, 1.5, z_floor), (-1.5, 1.5, z_floor), (-1.5, 1.5, z_ceil), (1.5, 1.5, z_ceil)]),
        StructurePlane(plane_id="wall_03", label="wall", normal=(1, 0, 0), offset=1.5, polygon_3d=[(-1.5, 1.5, z_floor), (-1.5, -1.5, z_floor), (-1.5, -1.5, z_ceil), (-1.5, 1.5, z_ceil)]),
    ]
    smap = SceneMap(
        scene_id="test_scene",
        dataset="arkitscenes",
        objects=[o_table, o_chair, o_cab],
        structures=walls_struct,
        ground_lines=[
            GroundPolyline(line_id="footprint_obj_002_table", label="footprint_desk", points_3d=floor_poly, closed=True),
            GroundPolyline(line_id="footprint_obj_005_chair", label="footprint_chair", points_3d=floor_poly, closed=True),
            GroundPolyline(line_id="footprint_obj_033_nightstand", label="footprint_nightstand", points_3d=floor_poly, closed=True),
        ],
        metadata={
            "stage5_manhattan_yaw_deg": 0.0,
            "stage5_floor_z_m": z_floor,
            "stage5_ceiling_z_m": z_ceil,
            "stage5_total_objects": 3,
        },
    )
    smap.save(map_dir)
    (s5_dir / "stage5_report.json").write_text(
        json.dumps({"scene_id": "test_scene", "total_unified_objects": 3, "hd_uv_objects": 2}),
        encoding="utf-8",
    )

    # Reconstruct shell directly from SceneMap.structures
    walls_r, poly_r, zf_r, zc_r, th_r = _reconstruct_shell_from_scene_map(smap)
    assert len(walls_r) == 4
    assert abs(poly_r.area - 9.0) < 1e-3
    assert abs(zf_r - z_floor) < 1e-4

    # Mock Qwen4 judge to test complete Stage 6 filtering + GLB/blueprint/overview/valuation synchronization
    def _fake_blind(self, sheet_img, metrics):
        if metrics.prior_family == "table":
            return {"recognized_category": "table", "recognized_as_complete_object": True, "observed_parts": ["tabletop", "4 legs"]}
        return {"recognized_category": "partial_fragment", "recognized_as_complete_object": False, "observed_parts": ["incomplete corner"]}

    def _fake_verify(self, sheet_img, obj, metrics, blind_res):
        if obj.instance_id == "obj_002_table":
            return {
                "self_recognition_matches": True,
                "structurally_complete": True,
                "physically_plausible": True,
                "completeness_score": 0.95,
                "passed": True,
                "verdict_reason": "Complete 4-legged desk.",
                "verdict_reason_zh": "完整四腿桌，通过质检。",
            }
        return {
            "self_recognition_matches": False,
            "structurally_complete": False,
            "physically_plausible": False,
            "completeness_score": 0.12,
            "passed": False,
            "missing_essential_parts": ["legs", "body"],
            "defects": ["partial_fragment"],
            "verdict_reason": "Incomplete partial fragment.",
            "verdict_reason_zh": "模型残缺不完整，拦截。",
        }

    cfg = Stage6QCConfig(
        vlm_api_base="http://127.0.0.1:9999/v1",
        vlm_api_model="MockQwen4",
        apply_filter=True,
        rebuild_stage5_outputs=True,
        max_workers=1,
    )
    with (
        patch("scenedex.pipeline.stage6_qc.Qwen4Stage6Judge.blind_recognize_mesh", _fake_blind),
        patch("scenedex.pipeline.stage6_qc.Qwen4Stage6Judge.verify_claimed_structure", _fake_verify),
    ):
        report = run_stage6_qc(s5_dir, cfg)

    assert report["total_inspected"] == 3
    assert report["passed_ids"] == ["obj_002_table"]
    assert set(report["rejected_ids"]) == {"obj_005_chair", "obj_033_nightstand"}
    assert report["rebuilt_stage5_outputs"] is True
    assert (s5_dir / "stage6_qc_report.json").is_file()
    assert (s5_dir / "stage6_qc" / "stage6_qc_summary.jpg").is_file()
    assert (s5_dir / "scene_stage5_complete.glb").is_file()
    assert (s5_dir / "stage5_floorplan_blueprint.png").is_file()
    assert (s5_dir / "stage5_3d_overview.jpg").is_file()
    assert (s5_dir / "valuation" / "valuation_report.json").is_file()

    # Reload persisted SceneMap & verify GLB only contains surviving object node
    cleaned = SceneMap.load(map_dir)
    assert [o.instance_id for o in cleaned.objects] == ["obj_002_table"]
    assert cleaned.objects[0].extra["stage6_qc"]["passed"] is True
    assert len(cleaned.metadata["stage6_rejected_objects"]) == 2
    assert cleaned.metadata["stage5_total_objects"] == 1
    assert [gl.line_id for gl in cleaned.ground_lines] == ["footprint_obj_002_table"]

    glb_scene = trimesh.load(str(s5_dir / "scene_stage5_complete.glb"), force="scene")
    geom_names = set(glb_scene.geometry.keys())
    assert "obj_002_table" in geom_names
    assert "obj_005_chair" not in geom_names
    assert "obj_033_nightstand" not in geom_names

    s5_rep = json.loads((s5_dir / "stage5_report.json").read_text(encoding="utf-8"))
    assert s5_rep["total_unified_objects"] == 1
    assert s5_rep["stage6_qc"]["rejected_count"] == 2


def test_job_manager_public_stage6_mapping() -> None:
    st, msg = _sanitize_public_stage_and_message("stage6_qc", "Stage 6：正在执行 Qwen4 质检...")
    assert st == "结构质检"
    assert "Qwen4" not in msg


def _make_box_obj(
    iid: str,
    cat: str,
    name: str,
    center: tuple[float, float, float],
    extents: tuple[float, float, float],
    *,
    views: int = 10,
    pts: int = 2000,
    mv_iou: float = 0.80,
    s6_score: float = 0.90,
) -> tuple[ObjectInstance, trimesh.Trimesh, ObjectQCVerdict]:
    m = trimesh.creation.box(extents=list(extents))
    m.apply_translation(list(center))
    obj = _make_obj(iid, cat, name, f"assets/objects/{iid}.glb", m)
    obj.extra.update({"merged_views": views, "num_points_3d": pts, "stage4_mv_mask_iou": mv_iou})
    v = ObjectQCVerdict(
        instance_id=iid,
        claimed_category=cat,
        fine_grained_name=name,
        name_zh=name,
        is_stage5_fixture=False,
        passed=True,
        completeness_score=s6_score,
    )
    return obj, m, v


def test_stage6b_detects_armchair_sofa_and_radiator_chair_overlaps_without_false_positives(tmp_path: Path) -> None:
    # 1. Exact 47331265 #14 armchair vs #32 sofa duplicate overlap -> keep #14, reject #32
    o14, m14, v14 = _make_box_obj(
        "obj_014_chair", "armchair", "Beige Armchair",
        (1.85, 3.97, -1.03), (1.00, 1.00, 0.91),
        views=21, pts=12399, mv_iou=0.90, s6_score=0.95,
    )
    o32, m32, v32 = _make_box_obj(
        "obj_032_sofa", "sofa", "Cream Sofa",
        (2.05, 4.16, -1.24), (1.74, 1.77, 0.51),
        views=13, pts=3308, mv_iou=0.74, s6_score=0.92,
    )

    # 2. Cross-category severe collision: #21 radiator vs sparse ghost #86 chair -> keep #21, reject #86
    o21, m21, v21 = _make_box_obj(
        "obj_021_radiator", "radiator", "White Radiator",
        (6.00, 4.40, -1.06), (1.10, 0.50, 0.53),
        views=18, pts=5942, mv_iou=0.83, s6_score=0.85,
    )
    o86, m86, v86 = _make_box_obj(
        "obj_086_chair", "chair", "Ghost Chair",
        (6.00, 4.40, -1.00), (0.50, 0.45, 0.70),
        views=4, pts=162, mv_iou=0.87, s6_score=0.97,
    )

    # 3. Legitimate containment: bookcase + book inside shelf -> BOTH MUST SURVIVE!
    o_cab, m_cab, v_cab = _make_box_obj(
        "obj_006_cabinet", "cabinet", "Glass Bookcase",
        (-4.0, 0.0, -0.45), (0.90, 2.50, 2.00),
        views=28, pts=21000, mv_iou=0.44, s6_score=0.92,
    )
    o_book, m_book, v_book = _make_box_obj(
        "obj_035_book", "book", "Hardcover Book",
        (-4.0, 0.1, -0.30), (0.22, 0.28, 0.12),
        views=10, pts=500, mv_iou=0.80, s6_score=0.85,
    )

    # 4. Legitimate resting-on-surface: coffee table + tray on top -> BOTH MUST SURVIVE!
    o_tbl, m_tbl, v_tbl = _make_box_obj(
        "obj_016_coffee_table", "coffee table", "Coffee Table",
        (-4.0, 5.0, -1.28), (1.30, 1.20, 0.42),
        views=21, pts=3300, mv_iou=0.43, s6_score=0.92,
    )
    o_tray, m_tray, v_tray = _make_box_obj(
        "obj_033_tray", "tray", "Decorative Tray",
        (-4.0, 5.0, -1.09), (0.33, 0.35, 0.14),
        views=13, pts=627, mv_iou=0.55, s6_score=0.82,
    )

    # 5. Built-in oven inside kitchen cabinet -> BOTH MUST SURVIVE!
    o_kcab, m_kcab, v_kcab = _make_box_obj(
        "obj_014_cabinet", "cabinet", "Kitchen Base Cabinet",
        (0.0, -5.0, -1.00), (1.60, 0.65, 0.90),
        views=20, pts=8000, mv_iou=0.75, s6_score=0.95,
    )
    o_oven, m_oven, v_oven = _make_box_obj(
        "obj_018_oven", "oven", "Built-in Oven",
        (0.0, -5.0, -1.00), (0.60, 0.55, 0.60),
        views=12, pts=2000, mv_iou=0.78, s6_score=0.90,
    )

    # 6. Adjacent sectional sofas barely grazing (~8% overlap) -> BOTH MUST SURVIVE!
    o_s1, m_s1, v_s1 = _make_box_obj(
        "obj_008_sofa", "sofa", "Main Sofa",
        (-6.0, -5.0, -1.10), (1.00, 2.00, 0.80),
        views=26, pts=8800, mv_iou=0.60, s6_score=0.95,
    )
    o_s2, m_s2, v_s2 = _make_box_obj(
        "obj_031_sofa", "sofa", "Side Sofa",
        (-6.0, -6.42, -1.10), (1.00, 1.00, 0.80),  # only ~8cm edge graze
        views=13, pts=5700, mv_iou=0.73, s6_score=0.95,
    )

    objs = [o14, o32, o21, o86, o_cab, o_book, o_tbl, o_tray, o_kcab, o_oven, o_s1, o_s2]
    meshes = {
        o.instance_id: m
        for o, m in [
            (o14, m14), (o32, m32), (o21, m21), (o86, m86),
            (o_cab, m_cab), (o_book, m_book), (o_tbl, m_tbl), (o_tray, m_tray),
            (o_kcab, m_kcab), (o_oven, m_oven), (o_s1, m_s1), (o_s2, m_s2),
        ]
    }
    verdicts = {
        v.instance_id: v
        for v in [v14, v32, v21, v86, v_cab, v_book, v_tbl, v_tray, v_kcab, v_oven, v_s1, v_s2]
    }

    assert compute_overlap_keep_score(o14, v14) > compute_overlap_keep_score(o32, v32)
    assert compute_overlap_keep_score(o21, v21) > compute_overlap_keep_score(o86, v86)

    cfg = Stage6QCConfig(enable_overlap_check=True, save_render_sheets=True)
    checks, rej_ids = detect_and_resolve_object_overlaps(
        objs, meshes, verdicts, cfg, qwen_judge=None, overlaps_dir=tmp_path / "overlaps"
    )

    assert set(rej_ids) == {"obj_032_sofa", "obj_086_chair"}
    assert verdicts["obj_014_chair"].passed is True
    assert verdicts["obj_032_sofa"].passed is False
    assert verdicts["obj_021_radiator"].passed is True
    assert verdicts["obj_086_chair"].passed is False
    # All legitimate containment & adjacent pairs preserved!
    for keep_id in ("obj_006_cabinet", "obj_035_book", "obj_016_coffee_table", "obj_033_tray", "obj_014_cabinet", "obj_018_oven", "obj_008_sofa", "obj_031_sofa"):
        assert verdicts[keep_id].passed is True, f"{keep_id} should NOT have been falsely rejected!"
    assert any(c.get("pair_render_path") for c in checks)
    assert len(list((tmp_path / "overlaps").glob("*.jpg"))) == 2


def test_stage6b_greedy_chain_keeps_both_non_overlapping_real_objects() -> None:
    # A (best) and C (second) do NOT overlap; giant duplicate B (worst) overlaps BOTH A and C.
    # Greedy highest-score-first MUST keep A and C and reject ONLY B!
    oa, ma, va = _make_box_obj("obj_a", "chair", "Chair A", (0.0, 0.0, 0.0), (0.6, 0.6, 0.8), views=25, pts=8000, mv_iou=0.90)
    oc, mc, vc = _make_box_obj("obj_c", "chair", "Chair C", (0.9, 0.0, 0.0), (0.6, 0.6, 0.8), views=20, pts=6000, mv_iou=0.85)
    ob, mb, vb = _make_box_obj("obj_b", "sofa", "Bloated Dup B", (0.45, 0.0, 0.0), (1.5, 0.6, 0.8), views=5, pts=500, mv_iou=0.55)

    verdicts = {"obj_a": va, "obj_b": vb, "obj_c": vc}
    cfg = Stage6QCConfig(enable_overlap_check=True, save_render_sheets=False)
    _checks, rej = detect_and_resolve_object_overlaps(
        [oa, ob, oc], {"obj_a": ma, "obj_b": mb, "obj_c": mc}, verdicts, cfg
    )
    assert rej == ["obj_b"]
    assert verdicts["obj_a"].passed and verdicts["obj_c"].passed and not verdicts["obj_b"].passed


def test_render_overlap_pair_sheet_produces_valid_image(tmp_path: Path) -> None:
    m1 = trimesh.creation.box(extents=[1.0, 1.0, 0.9])
    m2 = trimesh.creation.box(extents=[1.6, 1.6, 0.5])
    out = tmp_path / "pair.jpg"
    im = render_overlap_pair_sheet(m1, m2, "obj_014_chair", "obj_032_sofa", out_path=out)
    assert out.is_file()
    assert im.width == 900
    assert im.height == 310
