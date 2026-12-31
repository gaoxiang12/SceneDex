"""Replica (NICE-SLAM RGB-D) indoor dataset loader sharing the unified BaseRGBDDataset interface.

Official NICE-SLAM / iMAP Replica RGB-D conventions (verified against `cvg/nice-slam` and
`voviktyl/Replica-SLAM` `room0/traj.txt`):
- 8 furnished indoor scenes: `room0`, `room1`, `room2`, `office0`, `office1`, `office2`, `office3`, `office4`.
- RGB images: `results/frameXXXXXX.jpg` (1200x680).
- Depth maps: `results/depthXXXXXX.png` (16-bit PNG, `depth_scale = 6553.5` -> meters).
- Camera intrinsics: `fx = 600.0`, `fy = 600.0`, `cx = 599.5`, `cy = 339.5` (or overridden by `cam_params.json`).
- Camera poses: `traj.txt` with one flattened 4x4 camera-to-world matrix per frame index, natively in
  OpenCV camera coordinates (`+X` right, `+Y` down, `+Z` forward) and world `+Z` up.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from scenedex.datasets.base import BaseRGBDDataset, CameraIntrinsics, RGBDFrame

REPLICA_ROOMS: tuple[str, ...] = (
    "room0",
    "room1",
    "room2",
    "office0",
    "office1",
    "office2",
    "office3",
    "office4",
)

DEFAULT_REPLICA_INTRINSICS = CameraIntrinsics(
    width=1200,
    height=680,
    fx=600.0,
    fy=600.0,
    cx=599.5,
    cy=339.5,
)
DEFAULT_REPLICA_DEPTH_SCALE = 6553.5


def _extract_frame_index(stem: str) -> int | None:
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else None


def _load_replica_cam_params(scene_dir: Path) -> tuple[CameraIntrinsics, float]:
    for cand in (scene_dir / "cam_params.json", scene_dir.parent / "cam_params.json"):
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                cam = raw.get("camera", raw)
                intr = CameraIntrinsics(
                    width=int(cam.get("w", DEFAULT_REPLICA_INTRINSICS.width)),
                    height=int(cam.get("h", DEFAULT_REPLICA_INTRINSICS.height)),
                    fx=float(cam.get("fx", DEFAULT_REPLICA_INTRINSICS.fx)),
                    fy=float(cam.get("fy", DEFAULT_REPLICA_INTRINSICS.fy)),
                    cx=float(cam.get("cx", DEFAULT_REPLICA_INTRINSICS.cx)),
                    cy=float(cam.get("cy", DEFAULT_REPLICA_INTRINSICS.cy)),
                )
                scale = float(cam.get("scale", DEFAULT_REPLICA_DEPTH_SCALE))
                return intr, scale
            except Exception:
                pass
    return DEFAULT_REPLICA_INTRINSICS, DEFAULT_REPLICA_DEPTH_SCALE


def _load_replica_trajectory(traj_path: Path) -> list[np.ndarray]:
    poses: list[np.ndarray] = []
    with traj_path.open("r", encoding="utf-8") as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) != 16:
                continue
            mat = np.array([float(v) for v in vals], dtype=np.float64).reshape(4, 4)
            poses.append(mat)
    return poses


class ReplicaDataset(BaseRGBDDataset):
    """Loader for a NICE-SLAM / iMAP Replica RGB-D indoor scene directory (`room0..2`, `office0..4`)."""

    dataset_name = "replica"

    def __init__(
        self,
        scene_dir: str | Path,
        *,
        intrinsics: CameraIntrinsics | None = None,
        depth_scale: float | None = None,
        require_depth: bool = True,
    ) -> None:
        self.scene_dir = Path(scene_dir).resolve()
        if not self.scene_dir.is_dir():
            raise FileNotFoundError(f"Replica scene directory not found: {self.scene_dir}")
        self.scene_id = self.scene_dir.name
        self.rgb_stream_name = "replica_rgbd"
        self.gt_objects = []

        default_intr, default_scale = _load_replica_cam_params(self.scene_dir)
        self.intrinsics = intrinsics or default_intr
        self.depth_scale = float(depth_scale if depth_scale is not None else default_scale)

        traj_path = self.scene_dir / "traj.txt"
        if not traj_path.is_file():
            raise FileNotFoundError(f"Replica trajectory file missing: {traj_path}")
        poses = _load_replica_trajectory(traj_path)

        results_dir = self.scene_dir / "results"
        if not results_dir.is_dir():
            raise FileNotFoundError(f"Replica results directory missing: {results_dir}")

        # Auto-discover optional GT mesh
        gt_mesh: Path | None = None
        for cand in (
            self.scene_dir / f"{self.scene_id}_mesh.ply",
            self.scene_dir / f"{self.scene_id}.ply",
            self.scene_dir.parent / f"{self.scene_id}_mesh.ply",
            self.scene_dir.parent / "cull_replica_mesh" / f"{self.scene_id}.ply",
        ):
            if cand.is_file():
                gt_mesh = cand
                break
        self.gt_mesh_path = gt_mesh

        rgb_files = sorted(
            [p for p in results_dir.iterdir() if p.name.startswith("frame") and p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
            key=lambda p: (_extract_frame_index(p.stem) or 0, p.name),
        )

        self.frames: list[RGBDFrame] = []
        for rgb_path in rgb_files:
            f_idx = _extract_frame_index(rgb_path.stem)
            if f_idx is None or f_idx < 0 or f_idx >= len(poses):
                continue
            pose = poses[f_idx]
            if not np.all(np.isfinite(pose)):
                continue
            depth_cand = results_dir / f"depth{f_idx:06d}.png"
            depth_path = depth_cand if depth_cand.is_file() else None
            if require_depth and depth_path is None:
                continue
            self.frames.append(
                RGBDFrame(
                    frame_id=f"{f_idx:06d}",
                    timestamp=float(f_idx) / 30.0,
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    intrinsics=self.intrinsics,
                    pose_c2w=pose,
                    depth_scale=self.depth_scale,
                    is_highres_depth=True,
                )
            )

        if not self.frames:
            raise RuntimeError(f"No valid Replica RGB-D frames loaded from {self.scene_dir}")

    def summary(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "scene_id": self.scene_id,
            "rgb_stream": self.rgb_stream_name,
            "rgb_resolution": f"{self.intrinsics.width}x{self.intrinsics.height}",
            "depth_scale": self.depth_scale,
            "num_frames": len(self.frames),
            "num_depth_frames": sum(1 for f in self.frames if f.depth_path is not None),
            "gt_mesh_path": str(self.gt_mesh_path) if self.gt_mesh_path else None,
        }
