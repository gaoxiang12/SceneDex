"""Unit tests for TUM RGB-D loader (`TUMRGBDDataset`)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scenedex.datasets.tum_rgbd import TUM_PRESET_INTRINSICS, TUMRGBDDataset


def test_tum_rgbd_loader_timestamp_matching_and_presets(tmp_path: Path) -> None:
    sdir = tmp_path / "rgbd_dataset_freiburg1_room"
    (sdir / "rgb").mkdir(parents=True)
    (sdir / "depth").mkdir(parents=True)

    rgb_lines = ["# timestamp filename"]
    dep_lines = ["# timestamp filename"]
    gt_lines = ["# timestamp tx ty tz qx qy qz qw"]

    for i in range(4):
        ts = 1305031910.0 + 0.033 * i
        rgb_rel = f"rgb/{ts:.6f}.png"
        dep_rel = f"depth/{ts + 0.004:.6f}.png"
        cv2.imwrite(str(sdir / rgb_rel), np.full((480, 640, 3), 100, dtype=np.uint8))
        cv2.imwrite(str(sdir / dep_rel), np.full((480, 640), 7500, dtype=np.uint16))
        rgb_lines.append(f"{ts:.6f} {rgb_rel}")
        dep_lines.append(f"{ts + 0.004:.6f} {dep_rel}")
        gt_lines.append(f"{ts + 0.002:.6f} {0.1 * i:.4f} 0.0 1.2 0.0 0.0 0.0 1.0")

    # Add an unmatched RGB frame far outside max_time_diff_s
    cv2.imwrite(str(sdir / "rgb" / "1305031999.000000.png"), np.full((480, 640, 3), 50, dtype=np.uint8))
    rgb_lines.append("1305031999.000000 rgb/1305031999.000000.png")

    (sdir / "rgb.txt").write_text("\n".join(rgb_lines) + "\n", encoding="utf-8")
    (sdir / "depth.txt").write_text("\n".join(dep_lines) + "\n", encoding="utf-8")
    (sdir / "groundtruth.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    ds = TUMRGBDDataset(sdir)
    assert ds.dataset_name == "tum_rgbd"
    assert len(ds) == 4
    assert ds.intrinsics == TUM_PRESET_INTRINSICS["freiburg1"]
    assert ds[0].depth_scale == 5000.0
    assert np.allclose(ds[2].pose_c2w[:3, 3], [0.2, 0.0, 1.2], atol=1e-4)
