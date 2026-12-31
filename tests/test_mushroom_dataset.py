"""Unit tests for MuSHRoom RGB-D dataset loader and Zenodo URL helper."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from scenedex.datasets.mushroom import MUSHROOM_ROOMS, MuSHRoomDataset


def _write_dummy_rgbd(cap_dir: Path, stems: list[str], w: int = 64, h: int = 48) -> None:
    (cap_dir / "images").mkdir(parents=True, exist_ok=True)
    (cap_dir / "depth").mkdir(parents=True, exist_ok=True)
    for idx, st in enumerate(stems):
        rgb = np.full((h, w, 3), 40 + idx * 20, dtype=np.uint8)
        cv2.imwrite(str(cap_dir / "images" / f"{st}.jpg"), rgb)
        depth_mm = np.full((h, w), 1500 + idx * 100, dtype=np.uint16)
        cv2.imwrite(str(cap_dir / "depth" / f"{st}.png"), depth_mm)


def test_mushroom_iphone_colmap_opengl_to_opencv(tmp_path: Path) -> None:
    room = tmp_path / "coffee_room"
    cap = room / "iphone" / "long_capture"
    _write_dummy_rgbd(cap, ["frame_00001", "frame_00002"])
    (room / "gt_mesh.ply").write_text("ply\nformat ascii 1.0\nend_header\n", encoding="utf-8")

    # Identity OpenGL c2w: camera looks along -Z, +Y up, +X right.
    # After OpenGL -> OpenCV conversion, camera +Z (forward) must map to world -Z,
    # and camera +Y (down) must map to world -Y.
    T_gl = np.eye(4, dtype=np.float64)
    T_gl[:3, 3] = [1.0, 2.0, 1.5]
    meta = {
        "fl_x": 500.0,
        "fl_y": 500.0,
        "cx": 32.0,
        "cy": 24.0,
        "w": 64,
        "h": 48,
        "frames": [
            {"file_path": "images/frame_00002.jpg", "transform_matrix": T_gl.tolist()},
            {"file_path": "images/frame_00001.jpg", "transform_matrix": T_gl.tolist()},
        ],
    }
    (cap / "transformations_colmap.json").write_text(json.dumps(meta), encoding="utf-8")

    ds = MuSHRoomDataset(room)
    assert ds.scene_id == "coffee_room"
    assert ds.sensor_name == "iphone"
    assert ds.gt_mesh_path == room / "gt_mesh.ply"
    assert len(ds) == 2
    assert ds[0].frame_id == "frame_00001"
    assert ds[1].frame_id == "frame_00002"

    # Verify OpenGL -> OpenCV camera basis flip while translation is preserved
    pose = ds[0].pose_c2w
    assert np.allclose(pose[:3, 3], [1.0, 2.0, 1.5])
    assert np.allclose(pose[:3, 0], [1.0, 0.0, 0.0])
    assert np.allclose(pose[:3, 1], [0.0, -1.0, 0.0])
    assert np.allclose(pose[:3, 2], [0.0, 0.0, -1.0])

    # Verify depth scale mm -> meters
    depth_m = ds[0].load_depth_m()
    assert depth_m is not None
    assert np.allclose(depth_m, 1.5)
    assert ds.summary()["num_frames"] == 2


def test_mushroom_kinect_pose_txt_fallback_and_both_captures(tmp_path: Path) -> None:
    room = tmp_path / "koivu"
    for cap_name in ("long_capture", "short_capture"):
        cap = room / "kinect" / cap_name
        _write_dummy_rgbd(cap, ["0000", "0001"])
        (cap / "pose").mkdir(parents=True, exist_ok=True)
        (cap / "intrinsic").mkdir(parents=True, exist_ok=True)
        K = np.array([[520.0, 0.0, 32.0], [0.0, 520.0, 24.0], [0.0, 0.0, 1.0]])
        np.savetxt(cap / "intrinsic" / "intrinsic_color.txt", K)
        for st in ("0000", "0001"):
            np.savetxt(cap / "pose" / f"{st}.txt", np.eye(4))

    ds = MuSHRoomDataset(room, sensor="kinect", capture="both")
    assert ds.sensor_name == "kinect"
    assert len(ds) == 4
    assert ds[0].frame_id == "long_capture_0000"
    assert ds[2].frame_id == "short_capture_0000"
    assert np.allclose(ds[0].pose_c2w, np.eye(4))


def test_mushroom_download_url_builder() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from download_mushroom import build_mushroom_urls

    assert len(MUSHROOM_ROOMS) == 10
    urls = build_mushroom_urls("coffee_room", ["iphone", "faro"])
    assert len(urls) == 2
    assert "10230733" in urls[0][1] and "coffee_room_iphone.tar.gz" in urls[0][1]
    assert "10222321" in urls[1][1] and "coffee_room_mesh_pd.tar.gz" in urls[1][1]
