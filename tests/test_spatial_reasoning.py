"""Unit tests for Pre-Stage-4 Stage 5a Shell, Stage 3a Qwen4 Spatial Reasoning & Amodal Stage 4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import box as shapely_box
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from scenedex.pipeline.spatial_reasoner import (
    apply_spatial_merges_to_stage2,
    compute_view_occlusion_metrics,
    ground_amodal_box_in_shell,
)
from scenedex.pipeline.stage4_pipeline import (
    MAJOR_FURNITURE_CATEGORIES,
    _evaluate_pose_geometric_gates,
)
from scenedex.pipeline.stage5_structure import (
    ArchitecturalShell,
    VerifiedWall,
    build_structure_planes,
    manhattan_box_to_obb,
)
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap
from stage4_batch_gen_meshes import (
    extract_camera_aligned_stage2_bbox,
    should_use_amodal_parametric_fixture,
    synthesize_amodal_builtin_bathtub_mesh,
)
from stage4_localize_metric6d import _compute_occlusion_aware_iou_batch


def _make_bathroom_shell() -> ArchitecturalShell:
    """Synthetic bathroom alcove matching scene 42444511 geometry (walls at y=-1.53, x=0.66, x=2.60)."""
    z_floor, z_ceil = -0.566, 1.757
    walls = [
        VerifiedWall("wall_00", np.array([0.66, -1.53]), np.array([2.60, -1.53]), z_floor, z_ceil, 0.10, 2000, 0.95, True, (0.0, 1.0)),
        VerifiedWall("wall_01", np.array([0.66, -1.53]), np.array([0.66, -0.49]), z_floor, z_ceil, 0.10, 1500, 1.0, True, (1.0, 0.0)),
        VerifiedWall("wall_02", np.array([2.60, -1.53]), np.array([2.60, 0.60]), z_floor, z_ceil, 0.10, 2000, 1.0, True, (-1.0, 0.0)),
        VerifiedWall("wall_05", np.array([0.66, 0.60]), np.array([2.60, 0.60]), z_floor, z_ceil, 0.10, 1500, 1.0, True, (0.0, -1.0)),
    ]
    poly = shapely_box(0.66, -1.53, 2.60, 0.60)
    return ArchitecturalShell(
        theta=0.0,
        walls=walls,
        interior_poly=poly,
        z_floor=z_floor,
        z_ceil=z_ceil,
        structures=build_structure_planes(walls, poly, z_floor, z_ceil, 0.0),
        arch_data={},
        obj_data={},
    )


def test_compute_view_occlusion_metrics_foreground_door() -> None:
    H, W = 120, 160
    mask = np.zeros((H, W), dtype=bool)
    mask[30:90, 40:95] = True

    # Background wall behind object (2.4m), object at 1.8m, foreground door on right at 0.9m
    depth = np.full((H, W), 2.4, dtype=np.float32)
    depth[mask] = 1.8
    depth[20:105, 95:140] = 0.9  # closer door occluding right edge!

    m_occ = compute_view_occlusion_metrics(mask, depth)
    assert not m_occ["clipped"]
    assert m_occ["occ_boundary_ratio"] >= 0.20
    assert "right" in m_occ["occ_sides"]
    assert m_occ["is_partial_view"]

    # Clean unoccluded object surrounded only by farther background
    depth_clean = np.full((H, W), 2.4, dtype=np.float32)
    depth_clean[mask] = 1.8
    m_clean = compute_view_occlusion_metrics(mask, depth_clean)
    assert m_clean["occ_boundary_ratio"] == 0.0
    assert not m_clean["is_partial_view"]


def test_ground_amodal_box_in_shell_corner_bathtub() -> None:
    shell = _make_bathroom_shell()
    # Corner-only bathtub observation (front apron corner behind half-open door)
    obs_tub = (1.58, 2.33, -0.94, -0.87, -0.52, 0.02)
    vanity_box = (1.92, 2.55, -0.78, -0.10, -0.12, 0.22)
    all_boxes = {"obj_012_bathtub": obs_tub, "obj_005_cabinet": vanity_box}
    cam_xyz = np.array([[1.40, -0.25, 1.1], [1.65, -0.35, 1.1], [1.20, 0.10, 1.1]])

    qwen_prior = {
        "instance_id": "obj_012_bathtub",
        "true_category": "bathtub",
        "mounting_type": "built_in_alcove",
        "is_partial_observation": True,
        "occlusion_reason": "Door occludes left/west 70% of bathtub",
        "against_walls": ["wall_00", "wall_01", "wall_02"],
        "open_face_direction": "+Y",
        "spatial_relations": ["tucked in south alcove", "next to obj_005_cabinet"],
        "amodal_completion": {
            "needs_completion": True,
            "expected_length_m": 1.85,
            "expected_width_m": 0.72,
            "expected_height_m": 0.60,
            "extend_to_walls": ["wall_00", "wall_01", "wall_02"],
            "stop_before_objects": ["obj_005_cabinet"],
            "ground_to_floor": True,
            "manhattan_box": [0.68, 2.58, -1.52, -0.80, -0.566, 0.02],
            "confidence": 0.92,
        },
    }

    grounded = ground_amodal_box_in_shell(obs_tub, qwen_prior, shell, all_boxes, cam_xyz=cam_xyz)
    assert grounded is not None and grounded["active"]
    ax0, ax1, ay0, ay1, az0, az1 = grounded["amodal_manhattan_box"]
    # Snapped strictly inside all 3 alcove walls (1.91m span vs 1.94m GT)
    assert 0.66 < ax0 <= 0.69
    assert 2.57 <= ax1 < 2.60
    assert -1.53 < ay0 <= -1.50
    # Stopped cleanly before vanity (y=-0.78) and expanded to realistic ~0.70m width
    assert -0.84 <= ay1 <= -0.78
    assert abs(az0 - shell.z_floor) < 1e-3
    assert abs(az1 - 0.02) < 1e-3
    assert grounded["expansion_volume_ratio"] > 5.0
    assert grounded["open_face_world_normal"] == [0.0, 1.0, 0.0]


def test_apply_spatial_merges_to_stage2(tmp_path: Path) -> None:
    s2_dir = tmp_path / "stage2"
    (s2_dir / "assets" / "objects").mkdir(parents=True)

    rng = np.random.default_rng(42)
    pts1 = np.column_stack([rng.uniform(0.9, 2.5, 400), rng.uniform(-1.5, -0.95, 400), rng.uniform(-0.4, 0.04, 400)])
    pts2 = np.column_stack([rng.uniform(1.5, 2.4, 200), rng.uniform(-0.92, -0.84, 200), rng.uniform(-0.55, 0.04, 200)])
    pts_far = np.column_stack([rng.uniform(0.0, 0.3, 100), rng.uniform(2.0, 2.3, 100), rng.uniform(0.0, 0.5, 100)])

    trimesh.PointCloud(pts1).export(str(s2_dir / "assets/objects/obj_001_bathtub.ply"))
    trimesh.PointCloud(pts2).export(str(s2_dir / "assets/objects/obj_012_bathtub.ply"))
    trimesh.PointCloud(pts_far).export(str(s2_dir / "assets/objects/obj_099_far.ply"))

    o1 = ObjectInstance(
        instance_id="obj_001_bathtub",
        obb=manhattan_box_to_obb(0.9, 2.5, -1.5, -0.95, -0.4, 0.04, 0.0),
        profile=ObjectProfile(category="bathtub", fine_grained_name="bathtub"),
        pointcloud_path="assets/objects/obj_001_bathtub.ply",
        observed_frame_ids=["f1", "f2"],
        extra={"merged_views": 2, "num_points_3d": 400},
    )
    o2 = ObjectInstance(
        instance_id="obj_012_bathtub",
        obb=manhattan_box_to_obb(1.5, 2.4, -0.92, -0.84, -0.55, 0.04, 0.0),
        profile=ObjectProfile(category="bathtub", fine_grained_name="bathtub"),
        pointcloud_path="assets/objects/obj_012_bathtub.ply",
        observed_frame_ids=["f2", "f3"],
        extra={"merged_views": 2, "num_points_3d": 200},
    )
    o_far = ObjectInstance(
        instance_id="obj_099_far",
        obb=manhattan_box_to_obb(0.0, 0.3, 2.0, 2.3, 0.0, 0.5, 0.0),
        profile=ObjectProfile(category="bathtub", fine_grained_name="bathtub"),
        pointcloud_path="assets/objects/obj_099_far.ply",
        observed_frame_ids=["f4"],
        extra={"merged_views": 1, "num_points_3d": 100},
    )
    smap = SceneMap(scene_id="test", dataset="arkitscenes", objects=[o1, o2, o_far])
    smap.save(s2_dir)

    applied = apply_spatial_merges_to_stage2(
        smap,
        s2_dir,
        observations=[],
        merge_groups=[
            {"keep_id": "obj_001_bathtub", "merge_ids": ["obj_012_bathtub", "obj_099_far"], "reason": "same tub"}
        ],
        theta=0.0,
    )
    assert len(applied) == 1
    assert applied[0]["merged_ids"] == ["obj_012_bathtub"]  # far cluster rejected!
    ids_left = [o.instance_id for o in smap.objects]
    assert "obj_001_bathtub" in ids_left and "obj_012_bathtub" not in ids_left and "obj_099_far" in ids_left
    merged_obj = next(o for o in smap.objects if o.instance_id == "obj_001_bathtub")
    assert set(merged_obj.observed_frame_ids) == {"f1", "f2", "f3"}
    assert merged_obj.obb.extent[2] > 0.50  # now reaches down to apron floor


def test_synthesize_amodal_bathtub_and_bbox_override(tmp_path: Path) -> None:
    mesh = synthesize_amodal_builtin_bathtub_mesh(1.90, 0.70, 0.60, target_faces=12000, grid_res=96)
    assert mesh.is_watertight
    assert len(mesh.faces) >= 4000
    ext = np.asarray(mesh.extents)
    # Normalized canonical [L, H, W] proportions: [1.0, 0.60/1.90=0.316, 0.70/1.90=0.368]
    assert np.allclose(ext, [1.0, 0.60 / 1.90, 0.70 / 1.90], atol=0.03)
    # Concave basin: center region (|x|<0.25, |z|<0.06) vertices must lie recessed near the bottom floor, NOT at the top rim!
    verts = np.asarray(mesh.vertices)
    center_col = verts[(np.abs(verts[:, 0]) < 0.25) & (np.abs(verts[:, 2]) < 0.06)]
    assert len(center_col) > 50
    assert float(center_col[:, 1].max()) < 0.0  # recessed well below mid-height (top rim is at +0.158)
    # Two-tone semantic vertex colors (beige apron + glossy white basin)
    vcols = np.asarray(mesh.visual.vertex_colors)[:, :3]
    assert float(np.std(vcols)) > 15.0

    # Verify amodal_prior overrides truncated Stage 2 bbox in extract_camera_aligned_stage2_bbox
    amodal_obb = manhattan_box_to_obb(0.68, 2.58, -1.52, -0.82, -0.56, 0.04, 0.0)
    T_c2w = np.eye(4, dtype=np.float64)
    T_c2w[:3, 3] = [1.63, 0.5, 1.0]
    bundle_p = tmp_path / "views_bundle.json"
    bundle_p.write_text(
        json.dumps(
            {
                "views": [{"T_c2w": T_c2w.tolist()}],
                "amodal_prior": {
                    "active": True,
                    "true_category": "bathtub",
                    "mounting_type": "built_in_alcove",
                    "obb": amodal_obb.model_dump(mode="json"),
                },
            }
        ),
        encoding="utf-8",
    )
    item = {"bundle_path": str(bundle_p), "category": "bathtub"}
    bbox_norm, n_pts = extract_camera_aligned_stage2_bbox(item)
    assert bbox_norm is not None and n_pts >= 100
    assert np.allclose(bbox_norm, [1.0, 0.60 / 1.90, 0.70 / 1.90], atol=0.04)
    assert should_use_amodal_parametric_fixture(item, json.loads(bundle_p.read_text())["amodal_prior"])


def test_occlusion_aware_iou_ignores_closer_foreground_door() -> None:
    H, W = 64, 64
    # Complete bathtub spans columns 10..55; SAM 3 only saw left corner 10..28 because door occludes 28..55
    gt = torch.zeros((H, W), dtype=torch.bool)
    gt[20:50, 10:28] = True

    pred_m = torch.zeros((1, H, W), dtype=torch.bool)
    pred_m[0, 20:50, 10:55] = True
    pred_d = torch.where(pred_m, torch.full((1, H, W), 1800.0), torch.zeros((1, H, W)))

    in_img = torch.ones((H, W), dtype=torch.bool)
    depth_obs = torch.full((H, W), 2400.0)
    depth_obs[20:50, 10:28] = 1800.0  # visible tub corner
    depth_obs[:, 28:64] = 900.0  # closer foreground door blocking right side!

    occ_iou, raw_iou = _compute_occlusion_aware_iou_batch(pred_m, pred_d, gt, in_img, depth_obs)
    assert float(raw_iou[0]) < 0.45  # raw modal IoU would fail QA!
    assert float(occ_iou[0]) > 0.98  # occlusion-aware IoU recognizes exact match!

    # If the mesh falsely protrudes into OPEN floor (left columns 0..10 where obs depth is 2400 > 1800), it IS penalized!
    pred_bad = pred_m.clone()
    pred_bad[0, 20:50, 0:10] = True
    pred_bad_d = torch.where(pred_bad, torch.full((1, H, W), 1800.0), torch.zeros((1, H, W)))
    occ_iou_bad, _ = _compute_occlusion_aware_iou_batch(pred_bad, pred_bad_d, gt, in_img, depth_obs)
    assert float(occ_iou_bad[0]) < 0.70


def test_stage4_qa_amodal_geometric_gates() -> None:
    assert "bathtub" in MAJOR_FURNITURE_CATEGORIES
    s2_obj = {
        "obb": {"center": [2.05, -0.90, -0.25], "extent": [0.75, 0.18, 0.55]},
        "profile": {"category": "bathtub"},
    }
    T_wo = np.eye(4, dtype=np.float64)
    T_wo[:3, 3] = [1.62, -1.18, -0.27]  # 0.52m shifted from partial corner centroid!

    pose_ok = {
        "category": "bathtub",
        "final_multiview_mask_iou": 0.78,
        "extents_m": [1.91, 0.59, 0.70],
        "T_world_obj_m": T_wo.tolist(),
        "amodal_prior_used": True,
        "amodal_center_drift_m": 0.03,
        "stage2_inlier_ratio_10cm": 0.94,
    }
    ok, reasons, _ = _evaluate_pose_geometric_gates(pose_ok, s2_obj, min_iou=0.48, min_iou_large=0.38)
    assert ok and reasons == []

    # Reject if observed corner points don't actually touch the completed mesh!
    pose_floating = dict(pose_ok, stage2_inlier_ratio_10cm=0.12)
    ok_bad, reasons_bad, _ = _evaluate_pose_geometric_gates(pose_floating, s2_obj, min_iou=0.48, min_iou_large=0.38)
    assert not ok_bad and any("amodal_low_s2_inlier" in r for r in reasons_bad)


def test_wall_mounted_vanity_preserves_bottom_clearance() -> None:
    shell = _make_bathroom_shell()
    # Wall-hung vanity: observed floating 32cm above floor (z_floor=-0.566, obs z0=-0.240)
    obs_box = (2.15, 2.23, -0.76, 0.00, -0.240, 0.210)
    prior_spec = {
        "instance_id": "obj_005_cabinet",
        "true_category": "bathroom vanity",
        "mounting_type": "wall_mounted",
        "is_partial_observation": True,
        "against_walls": ["wall_02"],
        "open_face_direction": "-X",
        "amodal_completion": {
            "needs_completion": True,
            "expected_length_m": 0.80,
            "expected_width_m": 0.46,
            "expected_height_m": 0.45,
            "extend_to_walls": ["wall_02"],
            "ground_to_floor": False,
            # Simulate VLM erroneously putting z_floor=-0.566 as z0!
            "manhattan_box": [2.15, 2.61, -0.78, 0.00, -0.566, 0.22],
            "confidence": 0.90,
        },
    }
    res = ground_amodal_box_in_shell(
        obs_box, prior_spec, shell, {"obj_005_cabinet": obs_box}, cam_xyz=None
    )
    assert res is not None and res["active"] is True
    ax0, ax1, ay0, ay1, az0, az1 = res["amodal_manhattan_box"]
    assert abs(ax1 - 2.58) <= 0.03  # snapped cleanly inside east wall
    assert az0 >= -0.30  # preserved floating bottom clearance above floor (-0.566)!


def test_hd_uv_baking_blocks_foreground_door_occlusion(tmp_path: Path) -> None:
    import cv2
    from scenedex.pipeline.uv_texturing import bake_object_hd_uv_mesh

    # Build a flat white bathtub panel at z = 2.0m in camera space (x in [-0.4, +0.4], y in [-0.2, +0.2])
    mesh = trimesh.creation.box(extents=[0.8, 0.4, 0.04])
    mesh.apply_translation([0.0, 0.0, 2.0])
    mesh.visual.vertex_colors = np.tile(np.array([[240, 240, 240, 255]], dtype=np.uint8), (len(mesh.vertices), 1))

    H, W = 128, 128
    # Left half of photo shows bright white tub (235, 235, 235) at 2.0m; right half is blocked by dark brown door (30, 15, 5) at 0.85m!
    rgb = np.full((H, W, 3), 235, dtype=np.uint8)
    rgb[:, W // 2 :] = [30, 15, 5]  # dark brown door on right half
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[20:108, 16:112] = 255  # even if mask overlaps into the door region!
    depth_mm = np.full((H, W), 2000, dtype=np.uint16)
    depth_mm[:, W // 2 :] = 850  # closer foreground door at 0.85m!

    rgb_p = tmp_path / "rgb.jpg"
    mask_p = tmp_path / "mask.png"
    depth_p = tmp_path / "depth.png"
    cv2.imwrite(str(rgb_p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_p), mask)
    cv2.imwrite(str(depth_p), depth_mm)

    K = np.array([[120.0, 0.0, 64.0], [0.0, 120.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    bundle = {
        "instance_id": "obj_test_tub",
        "amodal_prior": {"active": True},
        "views": [
            {
                "rgb_path": str(rgb_p),
                "mask_path": str(mask_p),
                "depth_path": str(depth_p),
                "depth_scale": 1000.0,
                "T_cw": np.eye(4).tolist(),
                "K": K.tolist(),
                "xyxy": [16, 20, 112, 108],
                "clipped": False,
                "azim_deg": 0.0,
                "sharpness": 100.0,
            }
        ],
    }
    baked = bake_object_hd_uv_mesh(mesh, bundle, max_views=1, tile_size=128)
    tex = np.asarray(baked.visual.material.baseColorTexture.convert("RGB"))
    uv = np.asarray(baked.visual.uv)
    th, tw = tex.shape[:2]
    u_px = np.clip((uv[:, 0] * (tw - 1)).astype(int), 0, tw - 1)
    v_px = np.clip(((1.0 - uv[:, 1]) * (th - 1)).astype(int), 0, th - 1)
    sampled = tex[v_px, u_px]
    # Because depth occlusion gated out the closer door (0.85m < 2.0m), ZERO dark door pixels should bake onto the tub!
    lum = 0.299 * sampled[:, 0] + 0.587 * sampled[:, 1] + 0.114 * sampled[:, 2]
    assert float(lum.min()) > 150.0, f"Foreground door leaked into UV texture! min lum={lum.min()}"


def test_solid_color_mesh_and_gravity_leveling_and_cylinder_straightening(tmp_path: Path) -> None:
    import cv2
    from scipy.spatial.transform import Rotation
    from scenedex.pipeline.stage4_pipeline import extract_leveled_rgba
    from scenedex.pipeline.stage5_structure import _ground_and_declip_objects_in_shell
    from scenedex.pipeline.uv_texturing import bake_object_solid_color_mesh
    from stage4_batch_gen_meshes import _straighten_tall_upright_canonical

    # 1. Verify extract_leveled_rgba levels a -25° rolled image BACK to vertical (instead of doubling to -50°!)
    H, W = 128, 128
    # Draw a vertical bar tilted 25° LEFT in image coords (top shifted left, bottom shifted right)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    mask = np.zeros((H, W), dtype=np.uint8)
    cx0, cy0 = 64.0, 64.0
    ang = np.deg2rad(-25.0)
    dx, dy = np.sin(ang) * 32.0, -np.cos(ang) * 32.0  # up vector tilted 25° left
    cv2.line(mask, (int(cx0 - dx), int(cy0 - dy)), (int(cx0 + dx), int(cy0 + dy)), 255, 8)
    rgb[mask > 0] = (105, 98, 90)
    # Build T_cw whose world +Z maps to [sin(-25°), -cos(-25°), 0] in camera space
    T_cw = np.eye(4, dtype=np.float64)
    T_cw[:3, 2] = [np.sin(ang), -np.cos(ang), 0.0]
    T_cw[:3, 0] = [np.cos(ang), np.sin(ang), 0.0]
    T_cw[:3, 1] = [0.0, 0.0, 1.0]
    rgba_p = tmp_path / "leveled.png"
    extract_leveled_rgba(rgb, mask, T_cw, rgba_p, size=128)
    out_rgba = cv2.imread(str(rgba_p), cv2.IMREAD_UNCHANGED)
    ys, xs = np.nonzero(out_rgba[:, :, 3] > 127)
    # After leveling, the tall bar should be strictly VERTICAL (x-spread << y-spread!)
    assert float(xs.max() - xs.min()) < 0.45 * float(ys.max() - ys.min())

    # 2. Verify tilted cylindrical trash can is straightened back to canonical +Y!
    cyl = trimesh.creation.cylinder(radius=0.10, height=0.31, sections=32)
    # trimesh cylinder axis is Z -> map to Y, then tilt 24° off Y
    cyl.apply_transform(Rotation.from_euler("x", 90.0, degrees=True).as_matrix() @ np.eye(3) if False else np.vstack([np.hstack([Rotation.from_euler("x", 90.0, degrees=True).as_matrix(), np.zeros((3, 1))]), [0, 0, 0, 1]]))
    T_tilt = np.eye(4)
    T_tilt[:3, :3] = Rotation.from_euler("z", 24.0, degrees=True).as_matrix()
    cyl.apply_transform(T_tilt)
    straight = _straighten_tall_upright_canonical(cyl, "trash can")
    vc = np.asarray(straight.vertices) - np.asarray(straight.vertices).mean(axis=0)
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    assert abs(float(vt[0, 1])) > 0.995  # cylinder axis is strictly canonical +Y!

    # 3. Verify solid-color PBR shading strips UV texture & matches photo foreground color cleanly
    rgb_p = tmp_path / "obj.jpg"
    msk_p = tmp_path / "obj_mask.png"
    photo = np.full((64, 64, 3), 240, dtype=np.uint8)
    photo[12:52, 16:48] = [110, 102, 92]  # matte grey trash can
    m_obj = np.zeros((64, 64), dtype=np.uint8)
    m_obj[12:52, 16:48] = 255
    cv2.imwrite(str(rgb_p), cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(msk_p), m_obj)
    bundle = {
        "instance_id": "obj_008_trash_can",
        "views": [{"rgb_path": str(rgb_p), "mask_path": str(msk_p), "clipped": False, "azim_deg": 0.0}],
    }
    solid_m, rgb_out = bake_object_solid_color_mesh(straight, bundle)
    assert isinstance(solid_m.visual, trimesh.visual.ColorVisuals)
    assert abs(rgb_out[0] - 110) <= 3 and abs(rgb_out[1] - 102) <= 3 and abs(rgb_out[2] - 92) <= 3
    vcols = np.asarray(solid_m.visual.vertex_colors)
    assert np.all(vcols[:, :3] == np.array(rgb_out, dtype=np.uint8))

    # 4. Verify Stage 5 floor grounding + wall de-clipping pulls trash can onto floor & out of wall_05
    shell = _make_bathroom_shell()
    map_dir = tmp_path / "map"
    (map_dir / "assets/objects").mkdir(parents=True)
    # Place upright trash can floating +8cm above floor AND poking 8cm into wall_05 (y=0.60, inward_n=(0,-1))
    tc_m = trimesh.creation.cylinder(radius=0.10, height=0.28, sections=24)
    tc_m.apply_translation([1.80, 0.58, shell.z_floor + 0.08 + 0.14])  # y in [0.48, 0.68] vs wall y=0.60!
    tc_rel = "assets/objects/obj_008_trash_can_stage4_world.glb"
    tc_m.export(str(map_dir / tc_rel))
    tc_obj = ObjectInstance(
        instance_id="obj_008_trash_can",
        obb=manhattan_box_to_obb(1.70, 1.90, 0.48, 0.68, shell.z_floor + 0.08, shell.z_floor + 0.36, 0.0),
        profile=ObjectProfile(category="trash can", fine_grained_name="Grey Round Trash Can"),
        mesh_path=tc_rel,
        extra={"solid_color_shaded": True},
    )
    # Add a wall-hung vanity floating 25cm above floor -> MUST NOT be dragged to floor!
    van_m = trimesh.creation.box(extents=[0.46, 0.80, 0.45])
    van_m.apply_translation([2.35, -0.40, shell.z_floor + 0.25 + 0.225])
    van_rel = "assets/objects/obj_005_cabinet_stage4_world.glb"
    van_m.export(str(map_dir / van_rel))
    van_obj = ObjectInstance(
        instance_id="obj_005_cabinet",
        obb=manhattan_box_to_obb(2.12, 2.58, -0.80, 0.00, shell.z_floor + 0.25, shell.z_floor + 0.70, 0.0),
        profile=ObjectProfile(category="bathroom vanity", fine_grained_name="Wall-Hung Vanity"),
        mesh_path=van_rel,
        extra={"amodal_completed": True},
    )
    n_adj = _ground_and_declip_objects_in_shell([tc_obj, van_obj], map_dir, shell.walls, shell.z_floor, shell.theta)
    assert n_adj == 1  # only trash can adjusted; floating wall-hung vanity untouched!
    tc_fixed = trimesh.load(str(map_dir / tc_rel), force="mesh")
    assert abs(float(tc_fixed.bounds[0, 2]) - shell.z_floor) < 0.005  # flush on floor!
    assert float(tc_fixed.bounds[1, 1]) <= 0.595  # pulled completely out of wall_05 (y=0.60)!
    van_after = trimesh.load(str(map_dir / van_rel), force="mesh")
    assert float(van_after.bounds[0, 2]) >= shell.z_floor + 0.24  # vanity still floating!


def test_builtin_kitchen_cabinets_and_washer_amodal_completion_and_synthesis() -> None:
    from scenedex.pipeline.spatial_reasoner import (
        SpatialReasoningResult,
        _complete_unlisted_wall_builtins,
    )
    from stage4_batch_gen_meshes import (
        synthesize_amodal_builtin_appliance_mesh,
        synthesize_amodal_builtin_cabinet_mesh,
        synthesize_amodal_builtin_washer_mesh,
    )

    shell = _make_bathroom_shell()  # wall_01 at x=0.66 (y in [-1.53,-0.49]), wall_02 at x=2.60 (y in [-1.53,0.60])
    # Front-surface-only built-in washer against east wall_02 (only 8cm front face visible at x in [2.00, 2.08])
    washer_obs = (2.00, 2.08, -0.40, 0.20, -0.55, 0.28)
    # Front-surface-only upper wall cabinet (only 6cm front door visible at x in [0.96, 1.02], floating at z=+0.75..1.55)
    upper_obs = (0.96, 1.02, -1.10, -0.55, 0.75, 1.55)
    # Front-surface-only under-counter base cabinet (only 7cm front door at x in [1.17, 1.24], floor-standing)
    base_obs = (1.17, 1.24, -1.10, -0.45, -0.54, 0.26)

    objs = [
        ObjectInstance(
            instance_id="obj_041_washer",
            obb=manhattan_box_to_obb(*washer_obs, 0.0),
            profile=ObjectProfile(category="washer", fine_grained_name="Front-Load Washer"),
        ),
        ObjectInstance(
            instance_id="obj_001_cabinet",
            obb=manhattan_box_to_obb(*upper_obs, 0.0),
            profile=ObjectProfile(category="cabinet", fine_grained_name="Upper Kitchen Cabinet"),
        ),
        ObjectInstance(
            instance_id="obj_004_cabinet",
            obb=manhattan_box_to_obb(*base_obs, 0.0),
            profile=ObjectProfile(category="cabinet", fine_grained_name="Base Kitchen Cabinet"),
        ),
    ]
    s2_map = SceneMap(scene_id="kitchen_test", dataset="arkitscenes", objects=objs)
    boxes = {
        "obj_041_washer": washer_obs,
        "obj_001_cabinet": upper_obs,
        "obj_004_cabinet": base_obs,
    }
    res = SpatialReasoningResult()
    n = _complete_unlisted_wall_builtins(
        stage2_map=s2_map, obj_boxes_m=boxes, occ_stats={}, shell=shell, cam_xyz=None, result=res
    )
    assert n == 3

    # Washer completed to full ~0.58m depth back to west wall & grounded to floor!
    w_prior = res.amodal_priors["obj_041_washer"]
    assert w_prior["amodal_extents_m"][0] >= 0.50
    assert abs(w_prior["amodal_manhattan_box"][4] - shell.z_floor) < 0.01
    assert should_use_amodal_parametric_fixture({"category": "washer"}, w_prior)

    # Upper cabinet completed to ~0.35m depth while strictly preserving wall-mounted height (z0 >= 0.69)!
    u_prior = res.amodal_priors["obj_001_cabinet"]
    assert 0.30 <= u_prior["amodal_extents_m"][0] <= 0.42
    assert u_prior["amodal_manhattan_box"][4] >= 0.68
    assert should_use_amodal_parametric_fixture({"category": "cabinet"}, u_prior)

    # Base cabinet completed to full ~0.58m depth back to west wall & grounded to floor!
    b_prior = res.amodal_priors["obj_004_cabinet"]
    assert b_prior["amodal_extents_m"][0] >= 0.50
    assert abs(b_prior["amodal_manhattan_box"][4] - shell.z_floor) < 0.01
    assert should_use_amodal_parametric_fixture({"category": "cabinet"}, b_prior)

    # Synthesized 3D washer, upper cabinet, base cabinet, and oven must all be solid full-depth watertight meshes!
    m_wash = synthesize_amodal_builtin_washer_mesh(0.60, 0.58, 0.84, target_faces=12000, grid_res=72)
    m_up = synthesize_amodal_builtin_cabinet_mesh(0.55, 0.36, 0.80, is_upper=True, target_faces=12000, grid_res=64)
    m_base = synthesize_amodal_builtin_cabinet_mesh(0.85, 0.58, 0.82, is_upper=False, target_faces=12000, grid_res=64)
    m_oven = synthesize_amodal_builtin_appliance_mesh(0.60, 0.56, 0.60, kind="oven", target_faces=12000, grid_res=64)
    for m in (m_wash, m_up, m_base, m_oven):
        assert len(m.faces) > 2000
        assert float(np.min(m.extents) / np.max(m.extents)) >= 0.35  # full 3D solid, NEVER a flat sheet!


def test_post_decimation_shard_pruning_and_fragmentation_detection() -> None:
    from stage4_batch_gen_meshes import _check_mesh_fragmentation, _clean_and_simplify

    # Main intact body (~500 faces) + 60 tiny disconnected 2-face micro-shards
    main_box = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
    shards = []
    for i in range(60):
        ox = 0.6 + 0.04 * (i % 10)
        oy = 0.04 * (i // 10)
        v = np.array([[ox, oy, 0.0], [ox + 0.01, oy, 0.0], [ox, oy + 0.01, 0.0], [ox + 0.01, oy + 0.01, 0.01]])
        f = np.array([[0, 1, 2], [1, 3, 2]])
        shards.append(trimesh.Trimesh(vertices=v, faces=f, process=False))
    dirty = trimesh.util.concatenate([main_box, *shards])

    is_frag_raw, n_c_raw, _ = _check_mesh_fragmentation(dirty)
    assert is_frag_raw is True and n_c_raw >= 50

    cleaned = _clean_and_simplify(dirty, target_faces=1000)
    is_frag_clean, n_c_clean, main_r = _check_mesh_fragmentation(cleaned)
    assert is_frag_clean is False and n_c_clean == 1 and main_r > 0.99


def test_stage4_fragmented_mesh_and_tv_aspect_gates_and_fallback(tmp_path: Path) -> None:
    from scenedex.pipeline.stage4_pipeline import (
        _evaluate_pose_geometric_gates,
        select_hybrid_a_fallback_ids,
    )

    # Portrait-inverted TV (W=0.32m, H=0.80m) must fail Stage 4 geometric gate and trigger TripoSG fallback
    tv_bad = trimesh.creation.box(extents=[0.32, 0.08, 0.80])
    tv_bad_p = tmp_path / "obj_023_tv_world.glb"
    tv_bad.export(str(tv_bad_p))
    pose_tv = {
        "instance_id": "obj_023_tv",
        "category": "tv",
        "final_multiview_mask_iou": 0.72,
        "extents_m": [0.32, 0.80, 0.08],
        "T_world_obj_m": np.eye(4).tolist(),
        "world_mesh_glb": str(tv_bad_p),
    }
    s2_tv = {"obb": {"center": [0.0, 0.0, 0.0], "extent": [0.35, 0.10, 0.75]}, "profile": {"category": "tv"}}
    ok_tv, reasons_tv, _ = _evaluate_pose_geometric_gates(pose_tv, s2_tv, min_iou=0.48, min_iou_large=0.38)
    assert not ok_tv and any(r.startswith("tv_inverted_aspect") for r in reasons_tv)

    # Landscape TV (W=0.95m, H=0.56m) passes cleanly
    tv_ok = trimesh.creation.box(extents=[0.95, 0.08, 0.56])
    tv_ok_p = tmp_path / "obj_023_tv_ok_world.glb"
    tv_ok.export(str(tv_ok_p))
    pose_tv_ok = dict(pose_tv, extents_m=[0.95, 0.56, 0.08], world_mesh_glb=str(tv_ok_p))
    ok2, reasons2, _ = _evaluate_pose_geometric_gates(pose_tv_ok, s2_tv, min_iou=0.48, min_iou_large=0.38)
    assert ok2 and reasons2 == []

    # Fallback selector routes Omni-generated tv_inverted_aspect / fragmented_mesh to TripoSG
    qa_rep = {
        "rejected": [
            {"instance_id": "obj_023_tv", "reject_reasons": reasons_tv},
            {"instance_id": "obj_045_chair", "reject_reasons": ["fragmented_mesh(comps=120,main=0.40)"]},
        ]
    }
    gen_meta = {
        "obj_023_tv": {"generator": "Hunyuan3D-Omni(bbox)"},
        "obj_045_chair": {"generator": "Hunyuan3D-Omni(bbox)"},
    }
    manifest = [
        {"instance_id": "obj_023_tv", "planar_wall_art": False},
        {"instance_id": "obj_045_chair", "planar_wall_art": False},
    ]
    fb_ids = select_hybrid_a_fallback_ids(qa_rep, gen_meta, manifest)
    assert set(fb_ids) == {"obj_023_tv", "obj_045_chair"}


def test_stage5_wide_floor_grounding_and_coffee_table_glass_scaffold(tmp_path: Path) -> None:
    from scenedex.pipeline.furniture_completion import detect_furniture_scaffold_plan
    from scenedex.pipeline.stage5_structure import _ground_and_declip_objects_in_shell

    shell = _make_bathroom_shell()
    map_dir = tmp_path / "map"
    (map_dir / "assets/objects").mkdir(parents=True)

    # Sunk tv stand (-17cm below floor) and floating base cabinet (+23cm above floor) -> both grounded!
    tvs_m = trimesh.creation.box(extents=[1.20, 0.50, 0.60])
    tvs_m.apply_translation([1.40, -0.50, shell.z_floor - 0.17 + 0.30])
    tvs_rel = "assets/objects/obj_021_tv_stand.glb"
    tvs_m.export(str(map_dir / tvs_rel))
    tvs_obj = ObjectInstance(
        instance_id="obj_021_cabinet",
        obb=manhattan_box_to_obb(0.80, 2.00, -0.75, -0.25, shell.z_floor - 0.17, shell.z_floor + 0.43, 0.0),
        profile=ObjectProfile(category="tv stand", fine_grained_name="Wood TV Stand"),
        mesh_path=tvs_rel,
    )

    cab_m = trimesh.creation.box(extents=[0.65, 0.58, 0.60])
    cab_m.apply_translation([1.40, -1.10, shell.z_floor + 0.23 + 0.30])
    cab_rel = "assets/objects/obj_011_cabinet.glb"
    cab_m.export(str(map_dir / cab_rel))
    cab_obj = ObjectInstance(
        instance_id="obj_011_cabinet",
        obb=manhattan_box_to_obb(1.07, 1.72, -1.39, -0.81, shell.z_floor + 0.23, shell.z_floor + 0.83, 0.0),
        profile=ObjectProfile(category="cabinet", fine_grained_name="White Kitchen Base Cabinet"),
        mesh_path=cab_rel,
        extra={"amodal_completed": True},
    )

    # Built-in mid-height oven (+26cm above floor) and wall-hung vanity (+25cm above floor) -> untouched!
    oven_m = trimesh.creation.box(extents=[0.60, 0.58, 0.57])
    oven_m.apply_translation([2.10, -1.10, shell.z_floor + 0.26 + 0.285])
    oven_rel = "assets/objects/obj_006_oven.glb"
    oven_m.export(str(map_dir / oven_rel))
    oven_obj = ObjectInstance(
        instance_id="obj_006_oven",
        obb=manhattan_box_to_obb(1.80, 2.40, -1.39, -0.81, shell.z_floor + 0.26, shell.z_floor + 0.83, 0.0),
        profile=ObjectProfile(category="oven", fine_grained_name="Built-in Oven"),
        mesh_path=oven_rel,
        extra={"amodal_completed": True},
    )

    n_adj = _ground_and_declip_objects_in_shell([tvs_obj, cab_obj, oven_obj], map_dir, shell.walls, shell.z_floor, shell.theta)
    assert n_adj == 2
    assert abs(float(trimesh.load(str(map_dir / tvs_rel), force="mesh").bounds[0, 2]) - shell.z_floor) < 0.005
    assert abs(float(trimesh.load(str(map_dir / cab_rel), force="mesh").bounds[0, 2]) - shell.z_floor) < 0.005
    assert abs(float(trimesh.load(str(map_dir / oven_rel), force="mesh").bounds[0, 2]) - (shell.z_floor + 0.26)) < 0.005

    # Transparent glass coffee table whose depth reflects downward below floor (-18cm) triggers coffee_table scaffold
    rng = np.random.default_rng(7)
    top_pts = np.column_stack([rng.uniform(-0.5, 0.5, 250), rng.uniform(-0.3, 0.3, 250), rng.normal(0.40, 0.02, 250)])
    floor_leak = np.column_stack([rng.uniform(-0.4, 0.4, 40), rng.uniform(-0.2, 0.2, 40), rng.normal(-0.18, 0.03, 40)])
    plan = detect_furniture_scaffold_plan("coffee table", np.vstack([top_pts, floor_leak]), floor_z_m=0.0)
    assert plan is not None and plan.role == "coffee_table"


def test_stage6_qc_solid_amodal_pass_and_fragment_tv_hard_fail() -> None:
    from scenedex.pipeline.stage6_qc import (
        classify_structural_family,
        compute_object_structural_metrics,
        finalize_object_verdict,
    )

    # 1. Stove/cooktop maps cleanly to flat_panel
    assert classify_structural_family("stove", "Gas Cooktop").family == "flat_panel"

    # 2. Solid-color AmodalParametric built-in oven passes when VLM Pass 2 confirms completeness (0.88),
    #    even if blind untextured Pass 1 called the boxy solid mesh "nightstand"
    oven_mesh = trimesh.creation.box(extents=[0.65, 0.60, 0.57])
    oven_obj = ObjectInstance(
        instance_id="obj_006_oven",
        obb=manhattan_box_to_obb(-0.32, 0.33, -0.30, 0.30, 0.26, 0.83, 0.0),
        profile=ObjectProfile(category="oven", fine_grained_name="Built-in Oven"),
        extra={"stage4_generator": "AmodalParametric(Qwen4+Stage5)", "solid_color_shaded": True},
    )
    m_oven = compute_object_structural_metrics(oven_obj, oven_mesh, floor_z_m=0.0)
    v_oven = finalize_object_verdict(
        oven_obj,
        m_oven,
        blind_result={"recognized_category": "nightstand", "recognized_as_complete_object": True},
        verify_result={
            "self_recognition_matches": False,
            "structurally_complete": True,
            "physically_plausible": True,
            "completeness_score": 0.88,
            "passed": True,
        },
    )
    assert v_oven.passed is True

    # 3. Portrait-inverted TV fails Stage 6 hard geometric check regardless of VLM score
    tv_bad = trimesh.creation.box(extents=[0.33, 0.12, 0.79])
    tv_obj = ObjectInstance(
        instance_id="obj_023_tv",
        obb=manhattan_box_to_obb(-0.16, 0.17, -0.06, 0.06, 0.56, 1.35, 0.0),
        profile=ObjectProfile(category="tv", fine_grained_name="Flat-Screen TV"),
    )
    m_tv = compute_object_structural_metrics(tv_obj, tv_bad, floor_z_m=0.0)
    assert any("tv_portrait_aspect_violation" in f for f in m_tv.hard_geom_failures)
    v_tv = finalize_object_verdict(
        tv_obj,
        m_tv,
        blind_result={"recognized_category": "cutting board", "recognized_as_complete_object": True},
        verify_result={"passed": True, "completeness_score": 0.88},
    )
    assert v_tv.passed is False

    # 4. Severely shattered non-watertight soup (>45 components) fails Stage 6 hard geometric check
    shards = []
    for i in range(55):
        ox = 0.05 * (i % 10)
        oy = 0.05 * (i // 10)
        v = np.array([[ox, oy, 0.0], [ox + 0.02, oy, 0.0], [ox, oy + 0.02, 0.0], [ox + 0.02, oy + 0.02, 0.02]])
        shards.append(trimesh.Trimesh(vertices=v, faces=np.array([[0, 1, 2], [1, 3, 2]]), process=False))
    soup = trimesh.util.concatenate(shards)
    chair_obj = ObjectInstance(
        instance_id="obj_045_chair",
        obb=manhattan_box_to_obb(0.0, 0.5, 0.0, 0.5, 0.0, 0.8, 0.0),
        profile=ObjectProfile(category="chair", fine_grained_name="Dining Chair"),
    )
    m_soup = compute_object_structural_metrics(chair_obj, soup, floor_z_m=0.0)
    assert any("fragmented_mesh_soup" in f for f in m_soup.hard_geom_failures)


def test_stage4_gate5_nms_does_not_suppress_large_sofa_by_small_ottoman(tmp_path: Path) -> None:
    import json as _json
    from scenedex.pipeline.stage4_pipeline import run_stage4_qa_verify

    s2_dir = tmp_path / "stage2"
    s4_dir = tmp_path / "stage4"
    (s2_dir).mkdir(parents=True)
    for iid, cat, ctr, ext, iou in (
        ("obj_001_ottoman", "ottoman", [0.8, -0.5, -0.8], [0.55, 0.55, 0.40], 0.92),
        ("obj_002_sofa", "sofa", [0.85, -0.45, -0.8], [2.20, 1.45, 0.85], 0.80),
        ("obj_003_box_a", "box", [3.0, 0.0, 0.0], [0.40, 0.40, 0.40], 0.90),
        ("obj_004_printer_dup", "printer", [3.0, 0.0, 0.0], [0.41, 0.39, 0.40], 0.78),
    ):
        loc_d = s4_dir / "localized" / iid
        in_d = s4_dir / "inputs" / iid
        loc_d.mkdir(parents=True)
        in_d.mkdir(parents=True)
        m = trimesh.creation.box(extents=ext)
        m.apply_translation(ctr)
        w_glb = loc_d / f"{iid}_world.glb"
        m.export(str(w_glb))
        T = np.eye(4)
        T[:3, 3] = ctr
        (loc_d / "pose_result.json").write_text(
            _json.dumps(
                {
                    "instance_id": iid,
                    "category": cat,
                    "final_multiview_mask_iou": iou,
                    "extents_m": ext,
                    "T_world_obj_m": T.tolist(),
                    "world_mesh_glb": str(w_glb),
                }
            )
        )
        (in_d / "views_bundle.json").write_text(
            _json.dumps({"views": [{"xyxy": [10, 10, 120, 120], "area": 12000, "img_wh": [640, 480]}]})
        )
    sg_objs = [
        {
            "instance_id": iid,
            "profile": {"category": cat},
            "obb": {"center": ctr, "extent": ext},
        }
        for iid, cat, ctr, ext in (
            ("obj_001_ottoman", "ottoman", [0.8, -0.5, -0.8], [0.55, 0.55, 0.40]),
            ("obj_002_sofa", "sofa", [0.85, -0.45, -0.8], [2.20, 1.45, 0.85]),
            ("obj_003_box_a", "box", [3.0, 0.0, 0.0], [0.40, 0.40, 0.40]),
            ("obj_004_printer_dup", "printer", [3.0, 0.0, 0.0], [0.41, 0.39, 0.40]),
        )
    ]
    (s2_dir / "scene_graph.json").write_text(_json.dumps({"objects": sg_objs}))
    rep = run_stage4_qa_verify(s2_dir, s4_dir, siglip_dir=tmp_path / "missing", device="cpu")
    acc = set(rep["accepted_ids"])
    # Small ottoman MUST NOT kill giant sofa; equal-size 98% cross-category duplicate IS suppressed!
    assert "obj_001_ottoman" in acc and "obj_002_sofa" in acc
    assert "obj_003_box_a" in acc and "obj_004_printer_dup" not in acc





