"""Abstract RGB-D dataset interface shared across ARKitScenes, TUM RGB-D, ScanNet++, etc."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scenedex.geometry.transforms import compute_sharpness, select_keyframes
from scenedex.schema import ObjectInstance


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def scale_to(self, new_width: int, new_height: int) -> "CameraIntrinsics":
        sx = new_width / float(self.width)
        sy = new_height / float(self.height)
        return CameraIntrinsics(
            width=new_width,
            height=new_height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
        )


@dataclass
class RGBDFrame:
    """A single posed RGB-D frame with lazy image/depth loading."""

    frame_id: str
    timestamp: float
    rgb_path: Path
    depth_path: Path | None
    intrinsics: CameraIntrinsics
    pose_c2w: np.ndarray  # (4, 4) float64, camera-to-world
    depth_scale: float = 1000.0  # raw uint16 depth / depth_scale = meters
    confidence_path: Path | None = None
    is_highres_depth: bool = False
    sky_direction: str = "Up"
    metadata: dict[str, Any] = field(default_factory=dict)

    def load_rgb(self) -> np.ndarray:
        """Load RGB image as (H, W, 3) uint8 in RGB channel order."""
        bgr = cv2.imread(str(self.rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read RGB image: {self.rgb_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def load_confidence(self) -> np.ndarray | None:
        if self.confidence_path is None or not self.confidence_path.exists():
            return None
        conf = cv2.imread(str(self.confidence_path), cv2.IMREAD_UNCHANGED)
        return conf

    def load_depth_m(
        self,
        match_rgb_size: bool = True,
        min_confidence: int = 0,
    ) -> np.ndarray | None:
        """Load depth map in meters (float32).

        If `match_rgb_size=True` and depth has lower resolution than RGB, resizes with
        nearest-neighbor interpolation to prevent bleeding across object boundaries.
        """
        if self.depth_path is None or not self.depth_path.exists():
            return None
        raw = cv2.imread(str(self.depth_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Failed to read depth image: {self.depth_path}")
        depth_m = raw.astype(np.float32) / float(self.depth_scale)

        if min_confidence > 0 and not self.is_highres_depth:
            conf = self.load_confidence()
            if conf is not None and conf.shape[:2] == depth_m.shape[:2]:
                depth_m = np.where(conf >= min_confidence, depth_m, 0.0)

        if match_rgb_size and (
            depth_m.shape[1] != self.intrinsics.width
            or depth_m.shape[0] != self.intrinsics.height
        ):
            depth_m = cv2.resize(
                depth_m,
                (self.intrinsics.width, self.intrinsics.height),
                interpolation=cv2.INTER_NEAREST,
            )
        return depth_m


class BaseRGBDDataset(ABC):
    """Common interface for indoor RGB-D datasets."""

    dataset_name: str
    scene_id: str
    scene_dir: Path
    frames: list[RGBDFrame]
    gt_objects: list[ObjectInstance]
    gt_mesh_path: Path | None

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> RGBDFrame:
        return self.frames[idx]

    @abstractmethod
    def summary(self) -> dict[str, Any]:
        """Return a human-readable dictionary summarizing the loaded scene."""

    def select_keyframe_indices(
        self,
        min_translation_m: float = 0.15,
        min_rotation_deg: float = 10.0,
        use_sharpness: bool = False,
        sharpness_window: int = 3,
    ) -> list[int]:
        poses = [f.pose_c2w for f in self.frames]
        scores = None
        if use_sharpness:
            scores = [compute_sharpness(f.load_rgb()) for f in self.frames]
        return select_keyframes(
            poses_c2w=poses,
            min_translation_m=min_translation_m,
            min_rotation_deg=min_rotation_deg,
            sharpness_scores=scores,
            sharpness_window=sharpness_window,
        )
