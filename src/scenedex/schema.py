"""Unified Pydantic data schemas for SceneDex layered 3D instance maps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

# Canonical 12 wireframe edges for the 8 corners returned by OBB3D.corners()
OBB_EDGE_INDICES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # +Z face
    (4, 5), (5, 6), (6, 7), (7, 4),  # -Z face
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical edges
)


class OBB3D(BaseModel):
    """Oriented 3D bounding box in world coordinates (meters).

    `rotation` is a 3x3 right-handed rotation matrix `R_box_to_world` whose columns
    are the box local X, Y, Z unit axes expressed in world coordinates.
    `extent` is the full box side length `(dx, dy, dz)` along local X, Y, Z.
    """

    center: tuple[float, float, float]
    extent: tuple[float, float, float]
    rotation: list[list[float]] = Field(
        default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    yaw_rad: float | None = None

    def rotation_matrix(self) -> np.ndarray:
        return np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)

    def center_array(self) -> np.ndarray:
        return np.asarray(self.center, dtype=np.float64).reshape(3)

    def extent_array(self) -> np.ndarray:
        return np.asarray(self.extent, dtype=np.float64).reshape(3)

    def corners(self) -> np.ndarray:
        """Return (8, 3) box corners in world coordinates."""
        hx, hy, hz = self.extent_array() / 2.0
        local = np.array(
            [
                [+hx, +hy, +hz],
                [+hx, -hy, +hz],
                [-hx, -hy, +hz],
                [-hx, +hy, +hz],
                [+hx, +hy, -hz],
                [+hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, +hy, -hz],
            ],
            dtype=np.float64,
        )
        return (local @ self.rotation_matrix().T) + self.center_array()[None, :]


class PriceMatchCandidate(BaseModel):
    """A reference product candidate matched during valuation (online or catalog)."""

    title: str
    price: float
    currency: str = "CNY"
    url: str | None = None
    source: str | None = None
    visual_sim: float | None = None


class PriceEstimate(BaseModel):
    """Structured retail replacement & depreciated asset valuation for a 3D object."""

    currency: str = "CNY"
    replacement_low: float | None = None
    replacement_high: float | None = None
    replacement_median: float | None = None
    resale_low: float | None = None
    resale_high: float | None = None
    pricing_tier: Literal[
        "exact_sku",
        "visual_similar",
        "brand_category_prior",
        "vlm_prior",
        "non_retail_fixture",
        "negligible_or_packaging",
    ] = "vlm_prior"
    asset_class: Literal[
        "electronics",
        "appliance",
        "furniture",
        "equipment",
        "decor",
        "daily_goods",
        "fixture",
        "packaging_or_waste",
        "other",
    ] = "other"
    confidence: float = 0.0
    brand_verified: str | None = None
    model_hint: str | None = None
    size_spec_used: str | None = None
    condition_grade: Literal["new_like", "good_used", "worn", "unknown"] = "unknown"
    matched_candidates: list[PriceMatchCandidate] = Field(default_factory=list)
    rationale: str | None = None
    model: str | None = None


class ObjectProfile(BaseModel):
    """Fine-grained semantic profile of an object instance (e.g. from Qwen3-VL or GT)."""

    category: str
    fine_grained_name: str
    brand: str | None = None
    contents: str | None = None
    volume_estimate: str | None = None
    ocr_text: list[str] = Field(default_factory=list)
    color: list[str] = Field(default_factory=list)
    material: str | None = None
    state: str | None = None
    spatial_relation: str | None = None
    description: str | None = None
    front_view_image_index: int | None = None
    confidence: float = 1.0
    source: str = "gt"
    price_estimate: PriceEstimate | None = None


class ObjectInstance(BaseModel):
    """A single 3D object instance stored in the map."""

    instance_id: str
    obb: OBB3D
    profile: ObjectProfile
    mobility: Literal["static", "semi_static", "dynamic"] = "semi_static"
    mesh_path: str | None = None
    pointcloud_path: str | None = None
    context_image_path: str | None = None
    crop_image_paths: list[str] = Field(default_factory=list)
    observed_frame_ids: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class StructurePlane(BaseModel):
    """An architectural surface element (wall, floor, ceiling, door, window)."""

    plane_id: str
    label: Literal["wall", "floor", "ceiling", "door", "window", "pillar", "other"]
    normal: tuple[float, float, float]
    offset: float
    polygon_3d: list[tuple[float, float, float]] = Field(default_factory=list)


class GroundPolyline(BaseModel):
    """A vectorized ground/floor marking or structural floor boundary."""

    line_id: str
    label: str
    points_3d: list[tuple[float, float, float]]
    closed: bool = False
    color_rgb: tuple[int, int, int] | None = None


class CameraPoseRecord(BaseModel):
    """Camera pose along the trajectory (camera-to-world 4x4 transform)."""

    frame_id: str
    timestamp: float
    pose_c2w: list[list[float]]
    rgb_path: str | None = None


class SceneMap(BaseModel):
    """Top-level container saved as `scene_graph.json` inside a `scene_map/` directory."""

    scene_id: str
    dataset: str
    coordinate_frame: str = "world_z_up"
    room_gs_path: str | None = None
    room_mesh_path: str | None = None
    room_pointcloud_path: str | None = None
    ground_orthophoto_path: str | None = None
    objects: list[ObjectInstance] = Field(default_factory=list)
    structures: list[StructurePlane] = Field(default_factory=list)
    ground_lines: list[GroundPolyline] = Field(default_factory=list)
    cameras: list[CameraPoseRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def save(self, map_dir: str | Path) -> Path:
        map_path = Path(map_dir)
        map_path.mkdir(parents=True, exist_ok=True)
        out_file = map_path / "scene_graph.json"
        out_file.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_file

    @classmethod
    def load(cls, map_dir: str | Path) -> "SceneMap":
        map_path = Path(map_dir)
        json_file = map_path / "scene_graph.json" if map_path.is_dir() else map_path
        data = json.loads(json_file.read_text(encoding="utf-8"))
        return cls.model_validate(data)
