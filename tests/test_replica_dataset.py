"""Unit tests for Replica RGB-D loader and unlimited-keyframe pointcloud fusion."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from scenedex.datasets.replica import DEFAULT_REPLICA_DEPTH_SCALE, REPLICA_ROOMS, ReplicaDataset
from scenedex.pipeline.spatiallm_runner import fuse_dataset_pointcloud


def _make_synthetic_replica_room(root: Path, room: str = "room0", frame_indices: list[int] | None = None, total_traj: int = 20) -> Path:
    rdir = root / room
    res_dir = rdir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    if frame_indices is None:
        frame_indices = list(range(total_traj))

    with (rdir / "traj.txt").open("w", encoding="utf-8") as f:
        for i in range(total_traj):
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [0.2 * i, 0.0, 1.0]
            f.write(" ".join(f"{v:.6f}" for v in T.reshape(-1)) + "\n")

    for idx in frame_indices:
        rgb = np.full((48, 64, 3), (idx * 7) % 255, dtype=np.uint8)
        cv2.imwrite(str(res_dir / f"frame{idx:06d}.jpg"), rgb)
        depth_raw = np.full((48, 64), int(round(2.0 * DEFAULT_REPLICA_DEPTH_SCALE)), dtype=np.uint16)
        cv2.imwrite(str(res_dir / f"depth{idx:06d}.png"), depth_raw)

    mesh_dir = root / "cull_replica_mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    (mesh_dir / f"{room}.ply").write_text("ply\nformat ascii 1.0\nend_header\n", encoding="utf-8")
    return rdir


def test_replica_loader_full_and_strided_index_alignment(tmp_path: Path) -> None:
    assert len(REPLICA_ROOMS) == 8
    rdir = _make_synthetic_replica_room(tmp_path, "room0", frame_indices=[0, 5, 10, 15], total_traj=20)
    (tmp_path / "cam_params.json").write_text(
        json.dumps({"camera": {"w": 64, "h": 48, "fx": 60.0, "fy": 60.0, "cx": 32.0, "cy": 24.0, "scale": 6553.5}}),
        encoding="utf-8",
    )

    ds = ReplicaDataset(rdir)
    assert ds.scene_id == "room0"
    assert len(ds) == 4
    assert ds.gt_mesh_path == tmp_path / "cull_replica_mesh" / "room0.ply"
    # Frame index 15 must pick line 15 from traj.txt (x = 0.2 * 15 = 3.0 m)
    assert ds[-1].frame_id == "000015"
    assert np.allclose(ds[-1].pose_c2w[:3, 3], [3.0, 0.0, 1.0])
    dm = ds[0].load_depth_m()
    assert dm is not None
    assert np.allclose(dm, 2.0, atol=1e-3)


def test_fuse_dataset_pointcloud_has_no_180_frame_cap(tmp_path: Path) -> None:
    # 260 frames spaced by 0.15m each (> 0.08m motion threshold) spans 39m along X
    # With no 180-frame cap, motion-adaptive fusion retains ALL 260 distinct poses!
    rdir = _make_synthetic_replica_room(tmp_path, "room1", frame_indices=list(range(260)), total_traj=260)
    (rdir / "cam_params.json").write_text(
        json.dumps({"camera": {"w": 64, "h": 48, "fx": 60.0, "fy": 60.0, "cx": 32.0, "cy": 24.0, "scale": 6553.5}}),
        encoding="utf-8",
    )
    ds = ReplicaDataset(rdir)
    kf = ds.select_keyframe_indices(min_translation_m=0.08, min_rotation_deg=6.0)
    assert len(kf) == 260

    pts, cols = fuse_dataset_pointcloud(
        ds,
        num_keyframes=None,
        min_confidence=0,
        pixel_stride=8,
        voxel_size_m=0.05,
    )
    assert len(pts) > 0 and len(cols) == len(pts)
    # Last pose is at x = 0.2 * 259 = 51.8m; verify full trajectory extent was fused!
    assert float(pts[:, 0].max()) > 50.0
