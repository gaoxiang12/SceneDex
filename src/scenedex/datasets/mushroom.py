"""MuSHRoom (Multi-Sensor Hybrid Room Dataset) RGB-D loader sharing BaseRGBDDataset.

Official dataset & format (TUTvision/MuSHRoom, WACV 2024):
- 10 real-world indoor rooms: coffee_room, computer, classroom, honka, koivu,
  vr_room, kokko, sauna, activity, olohuone.
- Sensors: `iphone` (Polycam / COLMAP RGB-D) and `kinect` (Azure Kinect + SpectacularAI).
- Sequences: `long_capture` and `short_capture` inside `<room>/<sensor>/`.
- Pose conventions:
  * `transformations_colmap.json` / `transformations.json`: Nerfstudio/OpenGL camera-to-world
    4x4 matrices (`+X` right, `+Y` up, `-Z` forward). Converted to SceneDex OpenCV camera-to-world
    (`+X` right, `+Y` down, `+Z` forward) via `pose_cv = pose_gl @ diag(1, -1, -1, 1)`.
  * Kinect `pose/*.txt`: 4x4 camera-to-world matrices already in OpenCV camera convention.
- Depth maps: 16-bit PNG in millimeters (`depth_scale = 1000.0`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scenedex.datasets.base import BaseRGBDDataset, CameraIntrinsics, RGBDFrame

MUSHROOM_ROOMS: tuple[str, ...] = (
    "coffee_room",
    "computer",
    "classroom",
    "honka",
    "koivu",
    "vr_room",
    "kokko",
    "sauna",
    "activity",
    "olohuone",
)

_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def _resolve_capture_dirs(
    scene_dir: Path,
    sensor: str | None = None,
    capture: str = "long_capture",
) -> tuple[str, list[Path], Path]:
    """Resolve `(sensor_name, capture_dirs, room_root)` from flexible input paths."""
    p = scene_dir.resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"MuSHRoom directory not found: {p}")

    # Case 1: direct capture directory (contains transformations*.json or images/)
    if (p / "transformations_colmap.json").is_file() or (p / "transformations.json").is_file() or (p / "images").is_dir():
        inferred_sensor = p.parent.name if p.parent.name in {"iphone", "kinect"} else (sensor or "iphone")
        room_root = p.parent.parent if p.parent.name in {"iphone", "kinect"} else p.parent
        return inferred_sensor, [p], room_root

    # Case 2: sensor directory (`<room>/iphone` or `<room>/kinect`)
    if p.name in {"iphone", "kinect"} and ((p / "long_capture").is_dir() or (p / "short_capture").is_dir()):
        sensor_dir = p
        sensor_name = p.name
        room_root = p.parent
    else:
        # Case 3: room root (`<room>/`)
        room_root = p
        candidates = [sensor] if sensor else ["iphone", "kinect"]
        sensor_dir = None
        sensor_name = ""
        for cand in candidates:
            if cand and (p / cand).is_dir():
                sensor_dir = p / cand
                sensor_name = cand
                break
        if sensor_dir is None:
            raise FileNotFoundError(
                f"No MuSHRoom sensor directory ('iphone' or 'kinect') found under {p}"
            )

    if capture == "both":
        cap_names = ["long_capture", "short_capture"]
    else:
        cap_names = [capture]

    cap_dirs = [sensor_dir / c for c in cap_names if (sensor_dir / c).is_dir()]
    if not cap_dirs:
        # Fallback if only the other capture exists
        for fallback in ("long_capture", "short_capture"):
            if (sensor_dir / fallback).is_dir():
                cap_dirs = [sensor_dir / fallback]
                break
    if not cap_dirs:
        raise FileNotFoundError(f"No capture directory found under {sensor_dir}")
    return sensor_name, cap_dirs, room_root


def _resolve_relative_asset(cap_dir: Path, raw_path: str, default_subdir: str) -> Path | None:
    rel = Path(raw_path)
    for cand in (
        cap_dir / rel,
        cap_dir / default_subdir / rel.name,
        cap_dir / rel.name,
    ):
        if cand.is_file():
            return cand
    return None


def _match_depth_path(cap_dir: Path, rgb_path: Path, frame_dict: dict[str, Any]) -> Path | None:
    for key in ("depth_file_path", "depth_path"):
        val = frame_dict.get(key)
        if isinstance(val, str) and val.strip():
            found = _resolve_relative_asset(cap_dir, val.strip(), "depth")
            if found is not None:
                return found
    depth_dir = cap_dir / "depth"
    if not depth_dir.is_dir():
        return None
    stem = rgb_path.stem
    for cand in (
        depth_dir / f"{stem}.png",
        depth_dir / f"{stem}.tiff",
        depth_dir / f"{stem}.tif",
        depth_dir / f"{stem}.exr",
    ):
        if cand.is_file():
            return cand
    # Handle Polycam `frame_00001.jpg` -> `depth/00001.png` or vice versa
    if stem.startswith("frame_"):
        short_stem = stem[len("frame_") :]
        for cand in (depth_dir / f"{short_stem}.png", depth_dir / f"{short_stem}.tif"):
            if cand.is_file():
                return cand
    return None


def _load_capture_from_transforms_json(
    cap_dir: Path,
    json_path: Path,
    *,
    require_depth: bool,
    depth_scale: float,
    prefix: str,
) -> list[RGBDFrame]:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    frames_raw = meta.get("frames") or []
    if not frames_raw:
        return []

    def _sort_key(item: dict[str, Any]) -> tuple[int, str]:
        stem = Path(str(item.get("file_path", ""))).stem
        digits = "".join(ch for ch in stem if ch.isdigit())
        return (int(digits) if digits else 0, stem)

    frames_sorted = sorted(frames_raw, key=_sort_key)

    g_fx = meta.get("fl_x")
    g_fy = meta.get("fl_y")
    g_cx = meta.get("cx")
    g_cy = meta.get("cy")
    g_w = meta.get("w")
    g_h = meta.get("h")

    # Apply global `applied_transform` if present (3x4 or 4x4)
    applied_tf = np.eye(4, dtype=np.float64)
    if "applied_transform" in meta and meta["applied_transform"] is not None:
        arr = np.asarray(meta["applied_transform"], dtype=np.float64)
        if arr.shape == (3, 4):
            applied_tf[:3, :] = arr
        elif arr.shape == (4, 4):
            applied_tf = arr

    frames: list[RGBDFrame] = []
    for idx, fr in enumerate(frames_sorted):
        raw_fp = str(fr.get("file_path") or "").strip()
        if not raw_fp or "transform_matrix" not in fr:
            continue
        rgb_path = _resolve_relative_asset(cap_dir, raw_fp, "images")
        if rgb_path is None:
            continue
        depth_path = _match_depth_path(cap_dir, rgb_path, fr)
        if require_depth and depth_path is None:
            continue

        fx = float(fr.get("fl_x", g_fx or 0.0))
        fy = float(fr.get("fl_y", g_fy or fx))
        w = int(round(float(fr.get("w", g_w or 0))))
        h = int(round(float(fr.get("h", g_h or 0))))
        if w <= 0 or h <= 0:
            im = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if im is None:
                continue
            h, w = im.shape[:2]
        cx = float(fr.get("cx", g_cx if g_cx is not None else w * 0.5))
        cy = float(fr.get("cy", g_cy if g_cy is not None else h * 0.5))
        if fx <= 0.0 or fy <= 0.0:
            continue

        pose_gl = np.asarray(fr["transform_matrix"], dtype=np.float64)
        if pose_gl.shape == (3, 4):
            full = np.eye(4, dtype=np.float64)
            full[:3, :] = pose_gl
            pose_gl = full
        if pose_gl.shape != (4, 4) or not np.all(np.isfinite(pose_gl)):
            continue

        pose_c2w_cv = (applied_tf @ pose_gl) @ _OPENGL_TO_OPENCV
        fid = f"{prefix}{rgb_path.stem}" if prefix else rgb_path.stem
        frames.append(
            RGBDFrame(
                frame_id=fid,
                timestamp=float(idx) / 10.0,
                rgb_path=rgb_path,
                depth_path=depth_path,
                intrinsics=CameraIntrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy),
                pose_c2w=pose_c2w_cv,
                depth_scale=depth_scale,
                is_highres_depth=True,
                metadata={"capture": cap_dir.name, "pose_source": json_path.name},
            )
        )
    return frames


def _load_capture_from_kinect_pose_txt(
    cap_dir: Path,
    *,
    require_depth: bool,
    depth_scale: float,
    prefix: str,
) -> list[RGBDFrame]:
    """Fallback loader for MuSHRoom Kinect `pose/*.txt` (OpenCV c2w) + `intrinsic/intrinsic_color.txt`."""
    img_dir = cap_dir / "images"
    pose_dir = cap_dir / "pose"
    intr_dir = cap_dir / "intrinsic"
    if not img_dir.is_dir() or not pose_dir.is_dir():
        return []

    K_mat: np.ndarray | None = None
    for cand in (
        intr_dir / "intrinsic_color.txt",
        intr_dir / "intrinsic_depth.txt",
        cap_dir / "intrinsic_color.txt",
    ):
        if cand.is_file():
            mat = np.loadtxt(str(cand), dtype=np.float64)
            if mat.shape[0] >= 3 and mat.shape[1] >= 3:
                K_mat = mat[:3, :3]
                break
    if K_mat is None:
        return []

    img_files = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
        key=lambda p: (int("".join(c for c in p.stem if c.isdigit()) or 0), p.stem),
    )
    if not img_files:
        return []

    sample = cv2.imread(str(img_files[0]), cv2.IMREAD_COLOR)
    if sample is None:
        return []
    h, w = sample.shape[:2]
    intr = CameraIntrinsics(
        width=w,
        height=h,
        fx=float(K_mat[0, 0]),
        fy=float(K_mat[1, 1]),
        cx=float(K_mat[0, 2]),
        cy=float(K_mat[1, 2]),
    )

    frames: list[RGBDFrame] = []
    for idx, rgb_path in enumerate(img_files):
        pose_p = pose_dir / f"{rgb_path.stem}.txt"
        if not pose_p.is_file():
            continue
        pose = np.loadtxt(str(pose_p), dtype=np.float64)
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            continue
        depth_path = _match_depth_path(cap_dir, rgb_path, {})
        if require_depth and depth_path is None:
            continue
        fid = f"{prefix}{rgb_path.stem}" if prefix else rgb_path.stem
        frames.append(
            RGBDFrame(
                frame_id=fid,
                timestamp=float(idx) / 10.0,
                rgb_path=rgb_path,
                depth_path=depth_path,
                intrinsics=intr,
                pose_c2w=pose,
                depth_scale=depth_scale,
                is_highres_depth=True,
                metadata={"capture": cap_dir.name, "pose_source": "pose_txt_opencv"},
            )
        )
    return frames


class MuSHRoomDataset(BaseRGBDDataset):
    """Loader for a MuSHRoom indoor room capture (`iphone` or `kinect`, `long_capture` / `short_capture`)."""

    dataset_name = "mushroom"

    def __init__(
        self,
        scene_dir: str | Path,
        *,
        sensor: str | None = None,
        capture: str = "long_capture",
        prefer_colmap_poses: bool = True,
        require_depth: bool = True,
        depth_scale: float = 1000.0,
    ) -> None:
        sensor_name, cap_dirs, room_root = _resolve_capture_dirs(
            Path(scene_dir), sensor=sensor, capture=capture
        )
        self.scene_dir = room_root
        self.scene_id = room_root.name
        self.sensor_name = sensor_name
        self.rgb_stream_name = f"{sensor_name}_{capture}"
        self.capture_dirs = cap_dirs
        self.gt_objects = []

        gt_mesh = room_root / "gt_mesh.ply"
        self.gt_mesh_path = gt_mesh if gt_mesh.is_file() else None

        self.frames: list[RGBDFrame] = []
        multi_cap = len(cap_dirs) > 1
        for cap_dir in cap_dirs:
            prefix = f"{cap_dir.name}_" if multi_cap else ""
            json_order = (
                ("transformations_colmap.json", "transformations.json")
                if prefer_colmap_poses
                else ("transformations.json", "transformations_colmap.json")
            )
            chosen_json = next((cap_dir / j for j in json_order if (cap_dir / j).is_file()), None)
            if chosen_json is not None:
                loaded = _load_capture_from_transforms_json(
                    cap_dir,
                    chosen_json,
                    require_depth=require_depth,
                    depth_scale=depth_scale,
                    prefix=prefix,
                )
            else:
                loaded = _load_capture_from_kinect_pose_txt(
                    cap_dir,
                    require_depth=require_depth,
                    depth_scale=depth_scale,
                    prefix=prefix,
                )
            self.frames.extend(loaded)

        if not self.frames:
            raise RuntimeError(
                f"No valid MuSHRoom RGB-D frames loaded from {[str(c) for c in cap_dirs]}"
            )

    def summary(self) -> dict[str, Any]:
        res = (
            f"{self.frames[0].intrinsics.width}x{self.frames[0].intrinsics.height}"
            if self.frames
            else "N/A"
        )
        return {
            "dataset": self.dataset_name,
            "scene_id": self.scene_id,
            "sensor": self.sensor_name,
            "rgb_stream": self.rgb_stream_name,
            "rgb_resolution": res,
            "num_frames": len(self.frames),
            "num_depth_frames": sum(1 for f in self.frames if f.depth_path is not None),
            "gt_mesh_path": str(self.gt_mesh_path) if self.gt_mesh_path else None,
        }
