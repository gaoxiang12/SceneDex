"""Unit tests for Redwood Indoor LiDAR-RGBD loader and automatic gravity +Z alignment."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scenedex.datasets.redwood import DEFAULT_REDWOOD_INTRINSICS, RedwoodDataset


def test_redwood_loader_and_gravity_zup_alignment(tmp_path: Path) -> None:
    sdir = tmp_path / "bedroom"
    (sdir / "image").mkdir(parents=True)
    (sdir / "depth").mkdir(parents=True)

    # Simulate Redwood raw world frame where Frame 0 camera is tilted ~20 deg pitch and -Y is roughly UP.
    # Floor lies on a tilted plane in raw world coordinates; gravity alignment must rotate floor to Z=0, +Z up!
    pitch = np.deg2rad(20.0)
    R_tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(pitch), -np.sin(pitch)],
            [0.0, np.sin(pitch), np.cos(pitch)],
        ],
        dtype=np.float64,
    )
    intr = DEFAULT_REDWOOD_INTRINSICS
    w, h = intr.width, intr.height

    # Pre-generate synthetic horizontal floor depth map viewed from a camera 1.2m above floor
    v_g, u_g = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    ray_y = (v_g - intr.cy) / intr.fy
    # Floor is at y_cam = +1.2 m (OpenCV +Y down); pixels with ray_y > 0.25 hit the floor at z = 1.2 / ray_y
    depth_m = np.where(ray_y > 0.25, np.clip(1.2 / np.maximum(ray_y, 1e-3), 0.5, 4.0), 0.0)
    depth_mm = np.round(depth_m * 1000.0).astype(np.uint16)

    log_lines: list[str] = []
    for i in range(6):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_tilt
        T[:3, 3] = R_tilt @ np.array([0.3 * i, 0.0, 0.0])
        log_lines.append(f"{i} {i} 6")
        for r in range(4):
            log_lines.append(" ".join(f"{val:.8f}" for val in T[r]))
        cv2.imwrite(str(sdir / "image" / f"{i:06d}.jpg"), np.full((h, w, 3), 120, dtype=np.uint8))
        cv2.imwrite(str(sdir / "depth" / f"{i:06d}.png"), depth_mm)

    (sdir / "bedroom.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    ds = RedwoodDataset(sdir, align_gravity=True)
    assert ds.scene_id == "bedroom"
    assert len(ds) == 6
    # Verify camera up vector (-Y_cam) is now aligned with world +Z = [0, 0, +1]!
    cam_up_world = -ds[0].pose_c2w[:3, 1]
    assert cam_up_world[2] > 0.99, f"Expected camera up along +Z, got {cam_up_world}"
    # Verify camera center is ~1.2m above the aligned Z=0 floor!
    assert abs(float(ds[0].pose_c2w[2, 3]) - 1.2) < 0.06


def test_redwood_traj_txt_and_one_based_indexing(tmp_path: Path) -> None:
    sdir = tmp_path / "livingroom1"
    (sdir / "color").mkdir(parents=True)
    (sdir / "depth").mkdir(parents=True)

    intr = DEFAULT_REDWOOD_INTRINSICS
    w, h = intr.width, intr.height
    depth_mm = np.full((h, w), 1500, dtype=np.uint16)

    log_lines: list[str] = []
    for i in range(5):
        T = np.eye(4, dtype=np.float64)
        # OpenCV -Y points along world +Y (ICL-NUIM convention)
        T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T[:3, 3] = [0.2 * i, 1.0, 0.0]
        log_lines.append(f"{i} {i} {i + 1}")
        for r in range(4):
            log_lines.append(" ".join(f"{val:.8f}" for val in T[r]))
        # 1-based RGB/depth numbering (000001..000005)
        cv2.imwrite(str(sdir / "color" / f"{i + 1:05d}.jpg"), np.full((h, w, 3), 100, dtype=np.uint8))
        cv2.imwrite(str(sdir / "depth" / f"{i + 1:05d}.png"), depth_mm)

    (sdir / "livingroom1-traj.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    ds = RedwoodDataset(sdir, align_gravity=True)
    assert len(ds) == 5
    assert ds[0].frame_id == "000000"
    assert ds[0].rgb_path.name == "00001.jpg"
    assert (-ds[0].pose_c2w[:3, 1])[2] > 0.99


def test_redwood_stanford_lounge_log_header(tmp_path: Path) -> None:
    sdir = tmp_path / "lounge"
    (sdir / "color").mkdir(parents=True)
    (sdir / "depth").mkdir(parents=True)

    intr = DEFAULT_REDWOOD_INTRINSICS
    w, h = intr.width, intr.height
    depth_mm = np.full((h, w), 1600, dtype=np.uint16)

    log_lines: list[str] = []
    for fid in range(1, 5):
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [0.15 * fid, 0.0, 0.0]
        log_lines.append(f"0\t-1\t{fid}")
        for r in range(4):
            log_lines.append(" ".join(f"{val:.8f}" for val in T[r]))
        cv2.imwrite(str(sdir / "color" / f"{fid:06d}.png"), np.full((h, w, 3), 90, dtype=np.uint8))
        cv2.imwrite(str(sdir / "depth" / f"{fid:06d}.png"), depth_mm)

    (sdir / "lounge_trajectory.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    ds = RedwoodDataset(sdir, align_gravity=True)
    assert len(ds) == 4
    assert ds[0].rgb_path.name == "000001.png"
    assert ds[-1].rgb_path.name == "000004.png"
