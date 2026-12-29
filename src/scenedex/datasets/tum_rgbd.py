"""TUM RGB-D dataset loader sharing the unified BaseRGBDDataset interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from scenedex.datasets.base import BaseRGBDDataset, CameraIntrinsics, RGBDFrame

# Standard TUM RGB-D factory calibration presets
TUM_PRESET_INTRINSICS: dict[str, CameraIntrinsics] = {
    "freiburg1": CameraIntrinsics(640, 480, 517.3, 516.5, 318.6, 255.3),
    "freiburg2": CameraIntrinsics(640, 480, 520.9, 521.0, 325.1, 249.7),
    "freiburg3": CameraIntrinsics(640, 480, 535.4, 539.2, 320.1, 247.6),
}


def _read_tum_list(path: Path) -> list[tuple[float, str]]:
    items: list[tuple[float, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                items.append((float(parts[0]), parts[1]))
    items.sort(key=lambda x: x[0])
    return items


def _read_tum_groundtruth(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    entries: list[tuple[float, np.ndarray]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 8:
                continue
            ts = float(parts[0])
            tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            pose[:3, 3] = [tx, ty, tz]
            entries.append((ts, pose))
    entries.sort(key=lambda x: x[0])
    return np.array([e[0] for e in entries], dtype=np.float64), [e[1] for e in entries]


def _nearest_ts_idx(ts_arr: np.ndarray, target: float, max_diff: float) -> int | None:
    if ts_arr.size == 0:
        return None
    idx = int(np.searchsorted(ts_arr, target))
    cands = [c for c in (idx - 1, idx) if 0 <= c < ts_arr.size]
    best = min(cands, key=lambda c: abs(float(ts_arr[c]) - target))
    return best if abs(float(ts_arr[best]) - target) <= max_diff else None


class TUMRGBDDataset(BaseRGBDDataset):
    """Loader for TUM RGB-D sequences with `rgb.txt`, `depth.txt`, and `groundtruth.txt`."""

    dataset_name = "tum_rgbd"

    def __init__(
        self,
        scene_dir: str | Path,
        intrinsics: CameraIntrinsics | None = None,
        max_time_diff_s: float = 0.02,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        self.scene_id = self.scene_dir.name
        self.gt_objects = []
        self.gt_mesh_path = None

        if intrinsics is None:
            lower = self.scene_id.lower()
            for key, preset in TUM_PRESET_INTRINSICS.items():
                if key in lower:
                    intrinsics = preset
                    break
            if intrinsics is None:
                intrinsics = TUM_PRESET_INTRINSICS["freiburg3"]
        self.intrinsics = intrinsics

        rgb_list = _read_tum_list(self.scene_dir / "rgb.txt")
        depth_list = _read_tum_list(self.scene_dir / "depth.txt")
        gt_ts, gt_poses = _read_tum_groundtruth(self.scene_dir / "groundtruth.txt")

        depth_ts = np.array([x[0] for x in depth_list], dtype=np.float64)

        self.frames: list[RGBDFrame] = []
        for idx, (ts, rgb_rel) in enumerate(rgb_list):
            d_idx = _nearest_ts_idx(depth_ts, ts, max_time_diff_s)
            p_idx = _nearest_ts_idx(gt_ts, ts, max_time_diff_s)
            if d_idx is None or p_idx is None:
                continue
            self.frames.append(
                RGBDFrame(
                    frame_id=f"{idx:06d}",
                    timestamp=ts,
                    rgb_path=self.scene_dir / rgb_rel,
                    depth_path=self.scene_dir / depth_list[d_idx][1],
                    intrinsics=self.intrinsics,
                    pose_c2w=gt_poses[p_idx],
                    depth_scale=5000.0,
                    is_highres_depth=True,
                )
            )

    def summary(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "scene_id": self.scene_id,
            "rgb_resolution": f"{self.intrinsics.width}x{self.intrinsics.height}",
            "num_frames": len(self.frames),
            "num_gt_objects": 0,
        }
