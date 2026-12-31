"""Unit tests for Stage 4 Hybrid A routing (Hunyuan3D-Omni bbox + TripoSG fallback)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from stage4_batch_gen_meshes import (
    extract_camera_aligned_stage2_bbox,
    should_preroute_triposg,
)
from scenedex.pipeline.stage4_pipeline import (
    FLAT_ALLOWED_CATEGORIES,
    _promote_triposg_fallback,
    select_hybrid_a_fallback_ids,
)


def test_hybrid_a_preroute_rules() -> None:
    # Degenerate vertical extent on non-flat glass coffee table -> TripoSG
    to_t, reason = should_preroute_triposg("coffee table", np.array([1.0, 0.09, 1.0], dtype=np.float32), 200)
    assert to_t and "thin_stage2_bbox" in reason

    # Genuinely thin flat-allowed categories stay on Omni-BBox
    for flat_cat in ("laptop", "shelf", "tray", "painting"):
        to_t, reason = should_preroute_triposg(flat_cat, np.array([1.0, 0.08, 0.65], dtype=np.float32), 200)
        assert not to_t and reason == "omni_bbox"

    # Organic foliage routes straight to TripoSG
    for plant_cat in ("potted plant", "plant", "flower vase"):
        to_t, reason = should_preroute_triposg(plant_cat, np.array([0.6, 1.0, 0.6], dtype=np.float32), 500)
        assert to_t and reason == "organic_foliage"

    # Missing or sparse Stage 2 point cloud routes to TripoSG
    to_t, _ = should_preroute_triposg("chair", None, 0)
    assert to_t
    to_t, _ = should_preroute_triposg("chair", np.array([0.8, 1.0, 0.7], dtype=np.float32), 12)
    assert to_t

    # Regular volumetric appliance stays on Omni-BBox
    to_t, reason = should_preroute_triposg("microwave", np.array([1.0, 0.58, 0.73], dtype=np.float32), 300)
    assert not to_t and reason == "omni_bbox"


def test_extract_camera_aligned_stage2_bbox(tmp_path: Path) -> None:
    # Box centered at origin: X width=1.0m, Y depth=0.4m, Z height=0.6m
    # Camera sits at (0, -2.0, 1.0) looking along +Y -> camera +Z points toward -Y,
    # horizontal right x_w = cross(z_up, z_cam) = (+1, 0, 0) => [W_x=1.0, H_y=0.6, D_z=0.4]
    rng = np.random.default_rng(7)
    pts = np.column_stack(
        [
            rng.uniform(-0.5, 0.5, 400),
            rng.uniform(-0.2, 0.2, 400),
            rng.uniform(-0.3, 0.3, 400),
        ]
    )
    ply_p = tmp_path / "obj.ply"
    trimesh.PointCloud(pts).export(str(ply_p))

    T_c2w = np.eye(4, dtype=np.float64)
    T_c2w[:3, 3] = [0.0, -2.0, 1.0]
    bundle_p = tmp_path / "views_bundle.json"
    bundle_p.write_text(json.dumps({"views": [{"T_c2w": T_c2w.tolist()}]}), encoding="utf-8")

    bbox_norm, n_pts = extract_camera_aligned_stage2_bbox(
        {"bundle_path": str(bundle_p), "stage2_ply": str(ply_p)}
    )
    assert bbox_norm is not None
    assert n_pts >= 350
    assert np.allclose(bbox_norm, [1.0, 0.6, 0.4], atol=0.06)


def test_select_hybrid_a_fallback_ids() -> None:
    assert "laptop" in FLAT_ALLOWED_CATEGORIES
    assert "shelf" in FLAT_ALLOWED_CATEGORIES

    manifest = [
        {"instance_id": "obj_01_chair", "planar_wall_art": False},
        {"instance_id": "obj_02_wall_junk", "planar_wall_art": False},
        {"instance_id": "obj_03_tiny", "planar_wall_art": False},
        {"instance_id": "obj_04_plant", "planar_wall_art": False},
        {"instance_id": "obj_05_poster", "planar_wall_art": True},
        {"instance_id": "obj_06_dup", "planar_wall_art": False},
    ]
    gen_meta = {
        "obj_01_chair": {"generator": "Hunyuan3D-Omni(bbox)"},
        "obj_02_wall_junk": {"generator": "Hunyuan3D-Omni(bbox)"},
        "obj_03_tiny": {"generator": "Hunyuan3D-Omni(bbox)"},
        "obj_04_plant": {"generator": "TripoSG"},
        "obj_06_dup": {"generator": "Hunyuan3D-Omni(bbox)"},
    }
    qa_report = {
        "rejected": [
            {"instance_id": "obj_01_chair", "reject_reasons": ["low_mv_iou(0.290<0.38)"]},
            {"instance_id": "obj_02_wall_junk", "reject_reasons": ["semantic_margin(-1.20<1.2)", "low_mv_iou(0.20<0.48)"]},
            {"instance_id": "obj_03_tiny", "reject_reasons": ["low_res(area=800,box=20x40)", "low_mv_iou(0.30<0.48)"]},
            {"instance_id": "obj_04_plant", "reject_reasons": ["low_mv_iou(0.340<0.38)"]},
            {"instance_id": "obj_05_poster", "reject_reasons": ["low_mv_iou(0.300<0.48)"]},
            {"instance_id": "obj_06_dup", "reject_reasons": ["3d_duplicate_of_obj_00(ov=0.81)"]},
        ]
    }
    fb_ids = select_hybrid_a_fallback_ids(qa_report, gen_meta, manifest)
    assert fb_ids == ["obj_01_chair"]


def test_promote_triposg_fallback_rewrites_paths(tmp_path: Path) -> None:
    meshes_dir = tmp_path / "generated_meshes"
    loc_dir = tmp_path / "localized"
    fb_meshes = tmp_path / "fallback_triposg" / "generated_meshes"
    fb_loc = tmp_path / "fallback_triposg" / "localized"
    for d in (meshes_dir, loc_dir / "obj_1", fb_meshes, fb_loc / "obj_1"):
        d.mkdir(parents=True, exist_ok=True)

    (fb_meshes / "obj_1.glb").write_bytes(b"FB_GLB")
    (fb_loc / "obj_1" / "obj_1_canonical.glb").write_bytes(b"CANON")
    (fb_loc / "obj_1" / "obj_1_world.glb").write_bytes(b"WORLD")
    (fb_loc / "obj_1" / "pose_result.json").write_text(
        json.dumps(
            {
                "instance_id": "obj_1",
                "input_mesh": str(fb_meshes / "obj_1.glb"),
                "canonical_mesh_glb": str(fb_loc / "obj_1" / "obj_1_canonical.glb"),
                "world_mesh_glb": str(fb_loc / "obj_1" / "obj_1_world.glb"),
                "final_multiview_mask_iou": 0.72,
            }
        ),
        encoding="utf-8",
    )

    gen_meta = {"obj_1": {"generator": "Hunyuan3D-Omni(bbox)"}}
    fb_meta = {"obj_1": {"generator": "TripoSG(fallback)", "n_faces": 25000}}
    _promote_triposg_fallback(
        "obj_1", fb_meshes, fb_loc, meshes_dir, loc_dir, gen_meta, fb_meta, pass1_iou=0.29, fb_iou=0.72
    )

    assert (meshes_dir / "obj_1.glb").read_bytes() == b"FB_GLB"
    promoted_pose = json.loads((loc_dir / "obj_1" / "pose_result.json").read_text(encoding="utf-8"))
    assert promoted_pose["canonical_mesh_glb"] == str((loc_dir / "obj_1" / "obj_1_canonical.glb").resolve())
    assert promoted_pose["world_mesh_glb"] == str((loc_dir / "obj_1" / "obj_1_world.glb").resolve())
    assert promoted_pose["fallback_promoted"] is True
    assert gen_meta["obj_1"]["generator"] == "TripoSG(fallback)"

