"""Unit and integration tests for ARKitScenes data loader, OBB geometry, and SceneMap I/O."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pytest

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap
from scenedex.viz.viser_viewer import build_viewer_server

SAMPLE_SCENE = Path("data/arkitscenes/Validation/42446540")


def _apple_compute_box_3d(size: list[float], center: np.ndarray, rotmat: np.ndarray) -> np.ndarray:
    """Reference corner computation copied verbatim from apple/ARKitScenes box_utils.py."""
    l, h, w = [i / 2.0 for i in size]
    center = np.reshape(center, (3,))
    x_corners = [l, l, -l, -l, l, l, -l, -l]
    y_corners = [h, -h, -h, h, h, -h, -h, h]
    z_corners = [w, w, w, w, -w, -w, -w, -w]
    corners_3d = np.dot(np.transpose(rotmat), np.vstack([x_corners, y_corners, z_corners]))
    corners_3d[0, :] += center[0]
    corners_3d[1, :] += center[1]
    corners_3d[2, :] += center[2]
    return np.transpose(corners_3d)


def test_scenemap_roundtrip(tmp_path: Path) -> None:
    obb = OBB3D(center=(1.0, 2.0, 0.5), extent=(0.4, 0.3, 0.8))
    obj = ObjectInstance(
        instance_id="obj_001",
        obb=obb,
        profile=ObjectProfile(
            category="beverage_bottle",
            fine_grained_name="农夫山泉 东方树叶 茉莉花茶",
            brand="农夫山泉",
            contents="茉莉花茶",
            ocr_text=["东方树叶", "0糖0卡"],
            confidence=0.95,
            source="qwen3-vl",
        ),
    )
    scene_map = SceneMap(scene_id="test_scene", dataset="unit", objects=[obj])
    scene_map.save(tmp_path)
    loaded = SceneMap.load(tmp_path)
    assert loaded.scene_id == "test_scene"
    assert len(loaded.objects) == 1
    assert loaded.objects[0].profile.brand == "农夫山泉"
    assert np.allclose(loaded.objects[0].obb.corners(), obb.corners())


def test_viser_viewer_builds(tmp_path: Path) -> None:
    obb = OBB3D(center=(0.5, 0.2, 0.4), extent=(0.2, 0.2, 0.4))
    obj = ObjectInstance(
        instance_id="obj_001",
        obb=obb,
        profile=ObjectProfile(
            category="beverage_bottle",
            fine_grained_name="Coca-Cola Zero 500ml",
            brand="Coca-Cola",
            contents="Zero Sugar Cola",
            ocr_text=["Coca-Cola", "ZERO"],
            confidence=0.93,
            source="qwen3-vl",
        ),
    )
    SceneMap(scene_id="unit_viz", dataset="unit", objects=[obj]).save(tmp_path)
    server = build_viewer_server(tmp_path, host="127.0.0.1", port=0)
    server.stop()


@pytest.mark.skipif(not SAMPLE_SCENE.exists(), reason="Sample scene 42446540 not downloaded")
def test_arkitscenes_loader_and_geometry() -> None:
    # Default auto-stream merges sparse HD `wide` with gap-filling `vga_wide` so blind spots are eliminated
    ds_auto = ARKitScenesDataset(SAMPLE_SCENE)
    sum_auto = ds_auto.summary()
    assert sum_auto["rgb_stream"] == "wide+vga_wide"
    assert sum_auto["num_frames"] > 1500
    assert sum_auto["num_highres_depth_frames"] == 138
    assert sum_auto["rgb_resolution"] == "1920x1440+640x480"

    # Explicit `rgb_stream="wide"` preserves exact 138 HD frames
    ds = ARKitScenesDataset(SAMPLE_SCENE, rgb_stream="wide")
    summary = ds.summary()
    assert summary["num_frames"] == 138
    assert summary["rgb_resolution"] == "1920x1440"
    assert summary["num_highres_depth_frames"] == 138
    assert summary["num_gt_objects"] == 26
    assert ds.gt_mesh_path is not None and ds.gt_mesh_path.exists()

    # Check RGB & depth loading
    f0 = ds[0]
    rgb = f0.load_rgb()
    depth = f0.load_depth_m(match_rgb_size=True, min_confidence=1)
    assert rgb.shape == (1440, 1920, 3)
    assert depth is not None and depth.shape == (1440, 1920)
    assert np.nanmax(depth) > 0.5

    # Verify pose is proper SE(3)
    r = f0.pose_c2w[:3, :3]
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-5)
    assert np.isclose(np.linalg.det(r), 1.0, atol=1e-5)

    # Verify every GT OBB corner set matches Apple's reference compute_box_3d (up to corner permutation if reflected)
    ann = json.loads((SAMPLE_SCENE / "42446540_3dod_annotation.json").read_text(encoding="utf-8"))
    for raw_item, obj in zip(ann["data"], ds.gt_objects):
        obb_raw = raw_item["segments"]["obbAligned"]
        ref_corners = _apple_compute_box_3d(
            obb_raw["axesLengths"],
            np.array(obb_raw["centroid"]),
            np.array(obb_raw["normalizedAxes"]).reshape(3, 3),
        )
        got_corners = obj.obb.corners()
        # Sort both corner sets lexicographically to compare exact 3D vertex set
        ref_sorted = ref_corners[np.lexsort((ref_corners[:, 2], ref_corners[:, 1], ref_corners[:, 0]))]
        got_sorted = got_corners[np.lexsort((got_corners[:, 2], got_corners[:, 1], got_corners[:, 0]))]
        assert np.allclose(ref_sorted, got_sorted, atol=1e-5)
