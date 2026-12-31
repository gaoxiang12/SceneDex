"""ARKitScenes raw/upsampling RGB-D dataset loader.

Coordinate conventions (verified against apple/ARKitScenes official utils):
- `lowres_wide.traj`: each line is `timestamp rx ry rz tx ty tz`, where `(rx, ry, rz)`
  is an axis-angle rotation and `(tx, ty, tz)` is translation defining `T_cam_from_world`.
  Therefore `T_world_from_cam = inv(T_cam_from_world)`.
- `*.pincam`: `width height fx fy cx cy`.
- `{video_id}_3dod_annotation.json`: `obbAligned.normalizedAxes` (3x3 row-major) has its
  ROWS as the box local unit axes in world space (`R_box_to_world = normalizedAxes.T`),
  `axesLengths` are full box dimensions `(dx, dy, dz)`, and `centroid` is the 3D center.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from scenedex.datasets.base import BaseRGBDDataset, CameraIntrinsics, RGBDFrame
from scenedex.geometry.transforms import orthonormalize_rotation
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile


def parse_timestamp_from_stem(stem: str) -> float:
    """Extract float timestamp from ARKitScenes filename stem `{video_id}_{timestamp}`."""
    parts = stem.split("_", 1)
    if len(parts) != 2:
        raise ValueError(f"Unexpected ARKitScenes filename stem: {stem}")
    return float(parts[1])


def load_pincam_intrinsics(path: Path) -> CameraIntrinsics:
    tokens = path.read_text(encoding="utf-8").strip().split()
    if len(tokens) != 6:
        raise ValueError(f"Invalid .pincam file {path}: expected 6 values, got {len(tokens)}")
    w, h, fx, fy, cx, cy = [float(t) for t in tokens]
    return CameraIntrinsics(
        width=int(round(w)),
        height=int(round(h)),
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    )


def load_arkit_trajectory(traj_path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load ARKitScenes `.traj` file into sorted timestamps and camera-to-world 4x4 matrices."""
    entries: list[tuple[float, np.ndarray]] = []
    with traj_path.open("r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            if not tokens:
                continue
            if len(tokens) != 7:
                raise ValueError(f"Unexpected traj line in {traj_path}: {line!r}")
            ts = float(tokens[0])
            angle_axis = np.array([float(tokens[1]), float(tokens[2]), float(tokens[3])], dtype=np.float64)
            t_w2c = np.array([float(tokens[4]), float(tokens[5]), float(tokens[6])], dtype=np.float64)
            r_w2c, _ = cv2.Rodrigues(angle_axis)

            extrinsics_w2c = np.eye(4, dtype=np.float64)
            extrinsics_w2c[:3, :3] = r_w2c
            extrinsics_w2c[:3, 3] = t_w2c
            pose_c2w = np.linalg.inv(extrinsics_w2c)
            entries.append((ts, pose_c2w))

    entries.sort(key=lambda x: x[0])
    timestamps = np.array([e[0] for e in entries], dtype=np.float64)
    poses = [e[1] for e in entries]
    return timestamps, poses


def _build_timestamp_index(folder: Path, suffix: str) -> tuple[np.ndarray, list[Path]]:
    if not folder.exists():
        return np.zeros((0,), dtype=np.float64), []
    pairs: list[tuple[float, Path]] = []
    for p in folder.iterdir():
        if p.suffix.lower() != suffix:
            continue
        try:
            ts = parse_timestamp_from_stem(p.stem)
        except ValueError:
            continue
        pairs.append((ts, p))
    pairs.sort(key=lambda x: x[0])
    ts_arr = np.array([x[0] for x in pairs], dtype=np.float64)
    paths = [x[1] for x in pairs]
    return ts_arr, paths


def _interpolate_pose(
    sorted_ts: np.ndarray,
    poses: list[np.ndarray],
    target_ts: float,
    max_gap_s: float = 0.25,
) -> tuple[np.ndarray | None, float]:
    """Interpolate SE(3) camera-to-world pose at `target_ts` via linear t + SLERP R.

    Returns `(pose_c2w, nearest_time_diff_s)`. Returns `(None, inf)` if `target_ts`
    is outside the trajectory range (beyond `max_gap_s / 2`) or spans a gap > `max_gap_s`.
    """
    n = sorted_ts.size
    if n == 0:
        return None, float("inf")
    idx = int(np.searchsorted(sorted_ts, target_ts))

    # Exact or boundary clamp within tolerance
    if idx == 0:
        diff = abs(float(sorted_ts[0]) - target_ts)
        return (poses[0].copy(), diff) if diff <= max_gap_s * 0.5 else (None, diff)
    if idx >= n:
        diff = abs(float(sorted_ts[-1]) - target_ts)
        return (poses[-1].copy(), diff) if diff <= max_gap_s * 0.5 else (None, diff)

    t0 = float(sorted_ts[idx - 1])
    t1 = float(sorted_ts[idx])
    gap = t1 - t0
    nearest_diff = min(abs(target_ts - t0), abs(t1 - target_ts))
    if gap > max_gap_s or gap <= 0.0:
        return (poses[idx - 1].copy(), nearest_diff) if nearest_diff <= 0.02 else (None, nearest_diff)

    alpha = (target_ts - t0) / gap
    if alpha <= 1e-6:
        return poses[idx - 1].copy(), nearest_diff
    if alpha >= 1.0 - 1e-6:
        return poses[idx].copy(), nearest_diff

    p0 = poses[idx - 1]
    p1 = poses[idx]
    t_interp = (1.0 - alpha) * p0[:3, 3] + alpha * p1[:3, 3]
    rots = Rotation.from_matrix(np.stack([p0[:3, :3], p1[:3, :3]], axis=0))
    slerp = Slerp([0.0, 1.0], rots)
    r_interp = slerp([alpha]).as_matrix()[0]

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = r_interp
    pose[:3, 3] = t_interp
    return pose, nearest_diff


def _nearest_index(sorted_ts: np.ndarray, target: float, max_diff_s: float) -> int | None:
    if sorted_ts.size == 0:
        return None
    idx = int(np.searchsorted(sorted_ts, target))
    candidates: list[int] = []
    if idx < sorted_ts.size:
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)
    best = min(candidates, key=lambda i: abs(float(sorted_ts[i]) - target))
    if abs(float(sorted_ts[best]) - target) <= max_diff_s:
        return best
    return None


def load_arkit_gt_objects(annotation_path: Path) -> list[ObjectInstance]:
    """Parse `{video_id}_3dod_annotation.json` into unified `ObjectInstance` list."""
    if not annotation_path.exists():
        return []
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    instances: list[ObjectInstance] = []
    for idx, item in enumerate(raw.get("data", [])):
        obb_raw = item.get("segments", {}).get("obbAligned")
        if obb_raw is None:
            continue
        rot_axes = np.asarray(obb_raw["normalizedAxes"], dtype=np.float64).reshape(3, 3)
        # Official Apple convention: corners = rot_axes.T @ local + centroid
        rot_box_to_world = orthonormalize_rotation(rot_axes.T)
        center = tuple(float(v) for v in obb_raw["centroid"])
        extent = tuple(float(v) for v in obb_raw["axesLengths"])

        # Yaw of box local X-axis projected onto XY ground plane
        x_axis_world = rot_box_to_world[:, 0]
        yaw = float(np.arctan2(x_axis_world[1], x_axis_world[0]))

        label = str(item.get("label", "unknown"))
        uid = str(item.get("uid", f"gt_{idx:03d}"))
        attrs = item.get("attributes", {}) or {}

        obb = OBB3D(
            center=center,
            extent=extent,
            rotation=rot_box_to_world.tolist(),
            yaw_rad=yaw,
        )
        profile = ObjectProfile(
            category=label,
            fine_grained_name=label,
            description=f"ARKitScenes GT 3DOD label: {label}",
            confidence=1.0,
            source="arkitscenes_gt",
        )
        instances.append(
            ObjectInstance(
                instance_id=f"gt_{idx:03d}_{uid[:8]}",
                obb=obb,
                profile=profile,
                mobility="static" if label in {"cabinet", "fireplace", "bathtub", "sink", "oven", "stove", "refrigerator", "washer", "toilet"} else "semi_static",
                extra={"arkit_uid": uid, "arkit_attributes": attrs},
            )
        )
    return instances


class ARKitScenesDataset(BaseRGBDDataset):
    """Loader for a single ARKitScenes raw scene directory.

    Supports high-resolution `wide` (1920x1440) RGB with `highres_depth` (1920x1440)
    and automatic fallback to `lowres_depth` (256x192) when highres depth is absent
    for a frame.
    """

    dataset_name = "arkitscenes"

    def __init__(
        self,
        scene_dir: str | Path,
        prefer_highres_rgb: bool = True,
        prefer_highres_depth: bool = True,
        require_depth: bool = True,
        rgb_stream: str | None = None,
        max_pose_time_diff_s: float = 0.25,
        max_depth_time_diff_s: float = 0.02,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        if not self.scene_dir.exists():
            raise FileNotFoundError(f"Scene directory not found: {self.scene_dir}")
        self.scene_id = self.scene_dir.name
        self.scene_meta = self._load_metadata()
        self.sky_direction = self.scene_meta.get("sky_direction", "Up")

        traj_path = self.scene_dir / "lowres_wide.traj"
        if not traj_path.exists():
            raise FileNotFoundError(f"Trajectory file missing: {traj_path}")
        traj_ts, traj_poses = load_arkit_trajectory(traj_path)

        rgb_stream_name, intr_stream = self._select_rgb_stream(
            prefer_highres_rgb, explicit_stream=rgb_stream
        )
        self.rgb_stream_name = rgb_stream_name
        rgb_ts, rgb_paths = _build_timestamp_index(self.scene_dir / rgb_stream_name, ".png")
        intr_ts, intr_paths = _build_timestamp_index(self.scene_dir / intr_stream, ".pincam")

        hi_depth_ts, hi_depth_paths = _build_timestamp_index(
            self.scene_dir / "highres_depth", ".png"
        )
        lo_depth_ts, lo_depth_paths = _build_timestamp_index(
            self.scene_dir / "lowres_depth", ".png"
        )
        conf_ts, conf_paths = _build_timestamp_index(
            self.scene_dir / "confidence", ".png"
        )

        # Build candidate RGB stream entries: (timestamp, rgb_path, intr_ts, intr_paths, stream_label)
        # When `rgb_stream` is auto-selected as sparse `wide`, automatically fill temporal blind spots
        # (>0.20s from any `wide` frame) using continuous `vga_wide` / `lowres_wide` so objects seen
        # fully between `wide` bursts (e.g. 60%+ of a scan) are never missed or corner-clipped.
        stream_entries: list[tuple[float, Path, np.ndarray, list[Path], str]] = [
            (float(ts), p, intr_ts, intr_paths, rgb_stream_name)
            for ts, p in zip(rgb_ts, rgb_paths)
        ]
        if rgb_stream is None and prefer_highres_rgb and rgb_stream_name == "wide":
            for supp_rgb, supp_intr in (
                ("vga_wide", "vga_wide_intrinsics"),
                ("lowres_wide", "lowres_wide_intrinsics"),
            ):
                if not ((self.scene_dir / supp_rgb).is_dir() and (self.scene_dir / supp_intr).is_dir()):
                    continue
                s_ts, s_paths = _build_timestamp_index(self.scene_dir / supp_rgb, ".png")
                if len(s_ts) < max(len(rgb_ts) * 2, len(rgb_ts) + 100):
                    continue
                si_ts, si_paths = _build_timestamp_index(self.scene_dir / supp_intr, ".pincam")
                added_supp = 0
                for ts_v, p_v in zip(s_ts, s_paths):
                    if _nearest_index(rgb_ts, float(ts_v), 0.20) is not None:
                        continue
                    stream_entries.append((float(ts_v), p_v, si_ts, si_paths, supp_rgb))
                    added_supp += 1
                if added_supp > 0:
                    self.rgb_stream_name = f"{rgb_stream_name}+{supp_rgb}"
                    stream_entries.sort(key=lambda x: x[0])
                break

        self.frames: list[RGBDFrame] = []
        seen_fids: set[str] = set()
        for ts, rgb_path, cur_intr_ts, cur_intr_paths, cur_stream in stream_entries:
            pose_c2w, pose_diff = _interpolate_pose(
                traj_ts, traj_poses, float(ts), max_gap_s=max_pose_time_diff_s
            )
            if pose_c2w is None:
                continue
            intr_idx = _nearest_index(cur_intr_ts, float(ts), max_depth_time_diff_s)
            if intr_idx is None:
                continue

            depth_path: Path | None = None
            conf_path: Path | None = None
            is_hi = False

            if prefer_highres_depth and cur_stream == "wide":
                hi_idx = _nearest_index(hi_depth_ts, float(ts), 0.005)
                if hi_idx is not None:
                    depth_path = hi_depth_paths[hi_idx]
                    is_hi = True

            if depth_path is None:
                lo_idx = _nearest_index(lo_depth_ts, float(ts), max_depth_time_diff_s)
                if lo_idx is not None:
                    depth_path = lo_depth_paths[lo_idx]
                    c_idx = _nearest_index(conf_ts, float(ts), max_depth_time_diff_s)
                    if c_idx is not None:
                        conf_path = conf_paths[c_idx]

            if require_depth and depth_path is None:
                continue

            frame_id = rgb_path.stem.split("_", 1)[1]
            if frame_id in seen_fids:
                continue
            seen_fids.add(frame_id)

            intrinsics = load_pincam_intrinsics(cur_intr_paths[intr_idx])
            self.frames.append(
                RGBDFrame(
                    frame_id=frame_id,
                    timestamp=float(ts),
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    confidence_path=conf_path,
                    intrinsics=intrinsics,
                    pose_c2w=pose_c2w,
                    depth_scale=1000.0,
                    is_highres_depth=is_hi,
                    sky_direction=self.sky_direction,
                    metadata={
                        "pose_time_diff_s": pose_diff,
                        "rgb_stream": cur_stream,
                    },
                )
            )

        ann_path = self.scene_dir / f"{self.scene_id}_3dod_annotation.json"
        self.gt_objects = load_arkit_gt_objects(ann_path)

        mesh_path = self.scene_dir / f"{self.scene_id}_3dod_mesh.ply"
        self.gt_mesh_path = mesh_path if mesh_path.exists() else None

    def _load_metadata(self) -> dict[str, str]:
        meta_path = self.scene_dir / "metadata.csv"
        if not meta_path.exists():
            return {}
        with meta_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return rows[0] if rows else {}

    def _select_rgb_stream(
        self, prefer_highres_rgb: bool, explicit_stream: str | None = None
    ) -> tuple[str, str]:
        if explicit_stream is not None:
            intr_name = f"{explicit_stream}_intrinsics"
            if (self.scene_dir / explicit_stream).is_dir() and (
                self.scene_dir / intr_name
            ).is_dir():
                return explicit_stream, intr_name
            raise FileNotFoundError(
                f"Requested RGB stream '{explicit_stream}' or '{intr_name}' not found in {self.scene_dir}"
            )
        candidates = (
            [
                ("wide", "wide_intrinsics"),
                ("vga_wide", "vga_wide_intrinsics"),
                ("lowres_wide", "lowres_wide_intrinsics"),
            ]
            if prefer_highres_rgb
            else [
                ("vga_wide", "vga_wide_intrinsics"),
                ("lowres_wide", "lowres_wide_intrinsics"),
                ("wide", "wide_intrinsics"),
            ]
        )
        for rgb_name, intr_name in candidates:
            if (self.scene_dir / rgb_name).is_dir() and (
                self.scene_dir / intr_name
            ).is_dir():
                return rgb_name, intr_name
        raise FileNotFoundError(
            f"No RGB + intrinsics directory pair found in {self.scene_dir}"
        )

    def summary(self) -> dict[str, Any]:
        n_hi = sum(1 for f in self.frames if f.is_highres_depth)
        n_lo = sum(1 for f in self.frames if f.depth_path is not None and not f.is_highres_depth)
        if self.frames:
            uniq_res = sorted(
                {(f.intrinsics.width, f.intrinsics.height) for f in self.frames},
                key=lambda wh: -(wh[0] * wh[1]),
            )
            res = "+".join(f"{w}x{h}" for w, h in uniq_res)
        else:
            res = "N/A"
        return {
            "dataset": self.dataset_name,
            "scene_id": self.scene_id,
            "rgb_stream": self.rgb_stream_name,
            "rgb_resolution": res,
            "sky_direction": self.sky_direction,
            "num_frames": len(self.frames),
            "num_highres_depth_frames": n_hi,
            "num_lowres_depth_frames": n_lo,
            "num_gt_objects": len(self.gt_objects),
            "gt_mesh_path": str(self.gt_mesh_path) if self.gt_mesh_path else None,
        }
