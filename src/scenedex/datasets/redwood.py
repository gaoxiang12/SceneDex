"""Redwood Indoor LiDAR-RGBD dataset loader sharing the unified BaseRGBDDataset interface.

Official dataset (Park, Zhou & Koltun, CVPR 2017 — http://redwood-data.org/indoor_lidar_rgbd/):
- 5 real-world large indoor scans: `bedroom` (21 m²), `loft` (35 m²), `boardroom` (61 m²),
  `apartment` (69 m²), `lobby` (86 m²).
- Asus Xtion RGB-D streams (`640x480`, PrimeSense default `fx=fy=525.0, cx=319.5, cy=239.5`,
  16-bit PNG depth in millimeters `depth_scale = 1000.0`).
- Camera poses (`<scene>.log`): 5-line blocks (`idx idx total` + 4x4 OpenCV camera-to-world matrix).
  Because raw Redwood `.log` trajectories are anchored to Frame 0's tilted camera frame (~`-Y` up),
  `RedwoodDataset` automatically gravity-aligns the trajectory to world `+Z` up using camera-up
  prior refined by RANSAC horizontal floor plane estimation from depth frames.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scenedex.datasets.base import BaseRGBDDataset, CameraIntrinsics, RGBDFrame

REDWOOD_SCENE_NAMES: tuple[str, ...] = (
    "bedroom",
    "lounge",
    "loft",
    "boardroom",
    "apartment",
    "lobby",
    "livingroom1",
    "livingroom2",
    "office1",
    "office2",
)

DEFAULT_REDWOOD_INTRINSICS = CameraIntrinsics(
    width=640,
    height=480,
    fx=525.0,
    fy=525.0,
    cx=319.5,
    cy=239.5,
)


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return 3x3 proper rotation matrix aligning unit vector `v_from` to `v_to`."""
    a = np.asarray(v_from, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-9)
    b = np.asarray(v_to, dtype=np.float64)
    b /= max(float(np.linalg.norm(b)), 1e-9)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        # 180-degree rotation around any axis orthogonal to `a`
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    K = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - dot) / max(s * s, 1e-12))


def load_redwood_log_poses(log_path: Path) -> dict[int, np.ndarray]:
    """Parse Redwood/Stanford 5-line `.log` camera-to-world pose blocks into `{frame_idx: 4x4_c2w}`.

    Supports both header conventions:
    - Redwood / Augmented ICL-NUIM: ``<idx> <idx> <total>`` (e.g. ``0 0 21930``)
    - Stanford / Open3D trajectory: ``0 -1 <frame_id>`` (e.g. ``0 -1 1``, ``0 -1 2``, ...)
    """
    lines = [l.strip() for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    poses: dict[int, np.ndarray] = {}
    for block_i, i in enumerate(range(0, len(lines) - 4, 5)):
        hdr = lines[i].split()
        if len(hdr) < 3:
            continue
        h0, h1, h2 = int(hdr[0]), int(hdr[1]), int(hdr[2])
        if h1 < 0:
            frame_idx = h2
        elif h0 == h1:
            frame_idx = h0
        else:
            frame_idx = block_i
        mat = np.array([[float(x) for x in lines[i + k].split()] for k in range(1, 5)], dtype=np.float64)
        if mat.shape == (4, 4) and np.all(np.isfinite(mat)):
            poses[frame_idx] = mat
    return poses


def _extract_num(stem: str) -> int | None:
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else None


def _estimate_gravity_alignment(
    frames_raw: list[tuple[np.ndarray, Path]],
    intr: CameraIntrinsics,
    depth_scale: float,
) -> np.ndarray:
    """Compute a 4x4 rigid transform `T_zup_from_raw` aligning the Redwood room floor to Z=0, +Z up."""
    # 1. Camera-up prior: OpenCV -Y axis averaged across trajectory
    cam_ups = np.array([-pose[:3, 1] for pose, _ in frames_raw], dtype=np.float64)
    u_prior = cam_ups.mean(axis=0)
    u_norm = float(np.linalg.norm(u_prior))
    if u_norm < 1e-6:
        u_prior = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        u_prior /= u_norm

    # 2. Sample sparse 3D points from ~24 depth frames and fit horizontal floor plane near `u_prior`
    sample_idx = np.linspace(0, len(frames_raw) - 1, min(24, len(frames_raw)), dtype=int)
    pts_list: list[np.ndarray] = []
    stride = 16
    for si in sample_idx:
        pose, dp = frames_raw[int(si)]
        raw_d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
        if raw_d is None:
            continue
        d_m = raw_d[::stride, ::stride].astype(np.float64) / float(depth_scale)
        h_s, w_s = d_m.shape
        v_g, u_g = np.meshgrid(
            np.arange(0, raw_d.shape[0], stride, dtype=np.float64)[:h_s],
            np.arange(0, raw_d.shape[1], stride, dtype=np.float64)[:w_s],
            indexing="ij",
        )
        valid = (d_m > 0.4) & (d_m < 4.5)
        if not np.any(valid):
            continue
        z = d_m[valid]
        x = (u_g[valid] - intr.cx) * z / intr.fx
        y = (v_g[valid] - intr.cy) * z / intr.fy
        pc = np.stack([x, y, z], axis=-1)
        pw = pc @ pose[:3, :3].T + pose[:3, 3][None, :]
        pts_list.append(pw)

    u_up = u_prior.copy()
    floor_offset = 0.0
    if pts_list:
        pts = np.concatenate(pts_list, axis=0)
        if len(pts) > 300:
            # Focus on the bottom 25% along `u_prior` (the floor band!) for clean RANSAC floor fit
            h_proj = pts @ u_prior
            h_lo = float(np.percentile(h_proj, 1.0))
            h_cut = float(np.percentile(h_proj, 22.0))
            floor_cand = pts[(h_proj >= h_lo - 0.10) & (h_proj <= max(h_cut, h_lo + 0.35))]
            if len(floor_cand) >= 120:
                rng = np.random.default_rng(42)
                best_inliers = 0
                best_n = u_prior.copy()
                best_d = float(np.median(floor_cand @ u_prior))
                n_cand = len(floor_cand)
                for _ in range(180):
                    i3 = rng.choice(n_cand, size=3, replace=False)
                    p0, p1, p2 = floor_cand[i3]
                    n = np.cross(p1 - p0, p2 - p0)
                    nn = float(np.linalg.norm(n))
                    if nn < 1e-6:
                        continue
                    n /= nn
                    if float(np.dot(n, u_prior)) < 0.0:
                        n = -n
                    if float(np.dot(n, u_prior)) < 0.78:
                        continue
                    d_plane = float(np.dot(n, p0))
                    inl = int(np.sum(np.abs(floor_cand @ n - d_plane) < 0.04))
                    if inl > best_inliers:
                        best_inliers = inl
                        best_n = n
                        best_d = d_plane
                if best_inliers >= max(60, int(0.18 * n_cand)):
                    # Refine plane normal via SVD on inliers
                    inl_pts = floor_cand[np.abs(floor_cand @ best_n - best_d) < 0.05]
                    if len(inl_pts) >= 30:
                        ctr = inl_pts.mean(axis=0)
                        _, _, vt = np.linalg.svd(inl_pts - ctr[None, :], full_matrices=False)
                        n_ref = vt[-1]
                        if float(np.dot(n_ref, u_prior)) < 0.0:
                            n_ref = -n_ref
                        if float(np.dot(n_ref, u_prior)) > 0.78:
                            u_up = n_ref / max(float(np.linalg.norm(n_ref)), 1e-9)
                            floor_offset = float(np.dot(u_up, ctr))
                    else:
                        u_up = best_n
                        floor_offset = best_d

    R_align = _rotation_between_vectors(u_up, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_align
    if pts_list:
        if floor_offset == 0.0:
            pts_all = np.concatenate(pts_list, axis=0)
            z_rot = (pts_all @ R_align.T)[:, 2]
            T[2, 3] = -float(np.percentile(z_rot, 2.0))
        else:
            T[2, 3] = -floor_offset
    return T


class RedwoodDataset(BaseRGBDDataset):
    """Loader for a Redwood Indoor LiDAR-RGBD scene directory with automatic gravity +Z alignment."""

    dataset_name = "redwood"

    def __init__(
        self,
        scene_dir: str | Path,
        *,
        intrinsics: CameraIntrinsics | None = None,
        depth_scale: float = 1000.0,
        align_gravity: bool = True,
        require_depth: bool = True,
    ) -> None:
        self.scene_dir = Path(scene_dir).resolve()
        if not self.scene_dir.is_dir():
            raise FileNotFoundError(f"Redwood scene directory not found: {self.scene_dir}")
        self.scene_id = self.scene_dir.name
        self.rgb_stream_name = "redwood_rgbd"
        self.depth_scale = float(depth_scale)
        self.gt_objects = []
        self.gt_mesh_path = next(
            (p for p in (self.scene_dir / f"{self.scene_id}.ply", self.scene_dir / "reconstruction.ply") if p.is_file()),
            None,
        )

        # Locate RGB & depth directories
        img_dir = next(
            (self.scene_dir / d for d in ("image", "rgb", "color") if (self.scene_dir / d).is_dir()),
            None,
        )
        dep_dir = self.scene_dir / "depth"
        if img_dir is None:
            raise FileNotFoundError(f"Redwood RGB directory ('image'/'rgb'/'color') missing in {self.scene_dir}")
        if require_depth and not dep_dir.is_dir():
            raise FileNotFoundError(f"Redwood depth directory missing in {self.scene_dir}")

        log_path = next(
            (
                p
                for p in [
                    self.scene_dir / f"{self.scene_id}.log",
                    self.scene_dir / f"{self.scene_id}-traj.txt",
                    *sorted(self.scene_dir.glob("*.log")),
                    *sorted(self.scene_dir.glob("*-traj.txt")),
                ]
                if p.is_file()
            ),
            None,
        )
        if log_path is None:
            raise FileNotFoundError(f"Redwood trajectory .log / -traj.txt missing in {self.scene_dir}")
        poses_by_idx = load_redwood_log_poses(log_path)
        if not poses_by_idx:
            raise RuntimeError(f"No poses parsed from {log_path}")

        # Intrinsics (optional JSON override, else PrimeSense default 640x480)
        if intrinsics is None:
            intr = DEFAULT_REDWOOD_INTRINSICS
            for cand in (self.scene_dir / "intrinsic.json", self.scene_dir / "camera.json"):
                if cand.is_file():
                    try:
                        d = json.loads(cand.read_text(encoding="utf-8"))
                        if "intrinsic_matrix" in d:
                            km = np.asarray(d["intrinsic_matrix"], dtype=np.float64).reshape(3, 3, order="F")
                            intr = CameraIntrinsics(
                                width=int(d.get("width", 640)),
                                height=int(d.get("height", 480)),
                                fx=float(km[0, 0]),
                                fy=float(km[1, 1]),
                                cx=float(km[0, 2]),
                                cy=float(km[1, 2]),
                            )
                    except Exception:
                        pass
            self.intrinsics = intr
        else:
            self.intrinsics = intrinsics

        rgb_files = sorted(
            [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
            key=lambda p: (_extract_num(p.stem) or 0, p.name),
        )
        dep_map: dict[int, Path] = {}
        if dep_dir.is_dir():
            for dp in dep_dir.iterdir():
                if dp.suffix.lower() == ".png":
                    num = _extract_num(dp.stem)
                    if num is not None:
                        dep_map[num] = dp

        # Determine whether RGB filenames are 0-based or 1-based relative to poses_by_idx
        min_rgb_num = _extract_num(rgb_files[0].stem) if rgb_files else 0
        max_rgb_num = _extract_num(rgb_files[-1].stem) if rgb_files else 0
        min_pose_idx = min(poses_by_idx.keys())
        max_pose_idx = max(poses_by_idx.keys())
        if (
            min_rgb_num is not None
            and max_rgb_num is not None
            and min_rgb_num != min_pose_idx
            and (max_rgb_num - min_rgb_num) == (max_pose_idx - min_pose_idx)
        ):
            idx_offset = min_rgb_num - min_pose_idx
        elif min_rgb_num is not None and min_rgb_num not in poses_by_idx:
            idx_offset = min_rgb_num - min_pose_idx
        else:
            idx_offset = 0

        matched: list[tuple[int, Path, Path | None, np.ndarray]] = []
        for rgb_p in rgb_files:
            fnum = _extract_num(rgb_p.stem)
            if fnum is None:
                continue
            p_idx = fnum - idx_offset
            pose = poses_by_idx.get(p_idx)
            if pose is None:
                continue
            dp = dep_map.get(fnum) or dep_map.get(p_idx)
            if require_depth and dp is None:
                continue
            matched.append((p_idx, rgb_p, dp, pose))

        if not matched:
            raise RuntimeError(f"No matched RGB-D + pose frames in {self.scene_dir}")

        # Gravity alignment: rotate tilted camera-0 world frame to level Z=0 floor, +Z up
        self.T_zup_from_raw = np.eye(4, dtype=np.float64)
        if align_gravity:
            dp_pairs = [(pose, dp) for _, _, dp, pose in matched if dp is not None]
            if dp_pairs:
                self.T_zup_from_raw = _estimate_gravity_alignment(dp_pairs, self.intrinsics, self.depth_scale)

        self.frames: list[RGBDFrame] = []
        for p_idx, rgb_p, dp, pose in matched:
            pose_aligned = self.T_zup_from_raw @ pose
            self.frames.append(
                RGBDFrame(
                    frame_id=f"{p_idx:06d}",
                    timestamp=float(p_idx) / 30.0,
                    rgb_path=rgb_p,
                    depth_path=dp,
                    intrinsics=self.intrinsics,
                    pose_c2w=pose_aligned,
                    depth_scale=self.depth_scale,
                    is_highres_depth=True,
                )
            )

    def summary(self) -> dict[str, Any]:
        ups = np.array([-f.pose_c2w[:3, 1] for f in self.frames[:: max(1, len(self.frames) // 50)]])
        return {
            "dataset": self.dataset_name,
            "scene_id": self.scene_id,
            "rgb_stream": self.rgb_stream_name,
            "rgb_resolution": f"{self.intrinsics.width}x{self.intrinsics.height}",
            "num_frames": len(self.frames),
            "mean_cam_up_world": [round(float(x), 3) for x in ups.mean(axis=0)],
            "gt_mesh_path": str(self.gt_mesh_path) if self.gt_mesh_path else None,
        }
