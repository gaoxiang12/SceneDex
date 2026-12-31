"""Unit tests for Stage 3 relation-guided targeted SAM 3 support recall."""

from __future__ import annotations

import numpy as np

from scenedex.pipeline.instance_clustering import Observation3D
from scenedex.pipeline.support_recall import (
    _obs_matches_support_ticket,
    detect_missing_support_tickets,
    extract_support_cue,
)
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap


def _make_obj(
    iid: str,
    cat: str,
    center: tuple[float, float, float],
    extent: tuple[float, float, float],
    *,
    extra: dict | None = None,
    desc: str = "",
    spatial_relation: str = "",
    fids: list[str] | None = None,
) -> ObjectInstance:
    return ObjectInstance(
        instance_id=iid,
        obb=OBB3D(center=center, extent=extent),
        profile=ObjectProfile(
            category=cat,
            fine_grained_name=cat,
            description=desc,
            spatial_relation=spatial_relation,
            source="test",
        ),
        observed_frame_ids=fids or ["f01", "f02", "f03"],
        extra=dict(extra or {}),
    )


def _make_cylinder_pts(cx: float, cy: float, z0: float, z1: float, n: int = 400) -> np.ndarray:
    rng = np.random.default_rng(7)
    r = rng.uniform(0.0, 0.35, size=n)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n)
    z = rng.uniform(z0, z1, size=n)
    return np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang), z])


def test_extract_support_cue_structured_and_prose() -> None:
    pillow = _make_obj(
        "obj_015_pillow",
        "pillow",
        (-1.2, -0.16, 0.66),
        (0.44, 0.21, 0.21),
        extra={"supported_by_category": "armchair", "support_relation": "on"},
    )
    assert extract_support_cue(pillow) == ("armchair", "on")

    floor_chair = _make_obj(
        "obj_005_chair",
        "chair",
        (0.0, 0.0, 0.45),
        (0.5, 0.5, 0.9),
        extra={"supported_by_category": "floor", "support_relation": "standing_on_floor"},
    )
    assert extract_support_cue(floor_chair) == (None, None)

    wall_frame = _make_obj(
        "obj_043_frame",
        "picture frame",
        (0.0, 0.0, 1.5),
        (0.4, 0.02, 0.6),
        extra={"supported_by_category": "wall", "support_relation": "mounted_on"},
    )
    assert extract_support_cue(wall_frame) == (None, None)

    legacy_pillow = _make_obj(
        "obj_015_legacy",
        "pillow",
        (-1.2, -0.16, 0.66),
        (0.44, 0.21, 0.21),
        desc="A decorative throw pillow resting on an upholstered armchair.",
    )
    assert extract_support_cue(legacy_pillow) == ("armchair", "on")


def test_detect_missing_support_tickets_recall_augment_and_guards() -> None:
    z_floor = 0.0
    pillow = _make_obj(
        "obj_015_pillow",
        "pillow",
        (-1.20, -0.16, 0.66),
        (0.44, 0.22, 0.22),
        extra={"supported_by_category": "armchair", "support_relation": "on", "merged_views": 40},
        fids=[f"f{i:02d}" for i in range(10)],
    )
    under_pts = _make_cylinder_pts(-1.20, -0.16, 0.06, 0.58, n=500)

    # Case A: Missing armchair beneath floating pillow + dense RGB-D points -> recall_missing
    smap_missing = SceneMap(scene_id="bedroom", dataset="redwood", objects=[pillow])
    tickets = detect_missing_support_tickets(smap_missing, z_floor=z_floor, room_pts=under_pts)
    assert len(tickets) == 1
    assert tickets[0].mode == "recall_missing"
    assert tickets[0].support_category == "armchair"
    assert tickets[0].child_ids == ["obj_015_pillow"]
    assert tickets[0].existing_target_id is None

    # Case B: Severely partial armchair (4 views, 35cm tall, sunk) -> augment_partial
    partial_chair = _make_obj(
        "obj_083_rug",
        "armchair",
        (-1.10, -0.20, 0.05),
        (0.75, 0.70, 0.35),
        extra={"sam3_category": "rug", "merged_views": 4},
        fids=["f01", "f02", "f03", "f04"],
    )
    smap_partial = SceneMap(scene_id="bedroom", dataset="redwood", objects=[pillow, partial_chair])
    tickets_aug = detect_missing_support_tickets(smap_partial, z_floor=z_floor, room_pts=under_pts)
    assert len(tickets_aug) == 1
    assert tickets_aug[0].mode == "augment_partial"
    assert tickets_aug[0].existing_target_id == "obj_083_rug"

    # Case C: Empty air beneath pillow (no RGB-D points) -> strictly blocked by Gate 3!
    empty_room = _make_cylinder_pts(3.0, 3.0, 0.05, 0.80, n=300)
    assert detect_missing_support_tickets(smap_missing, z_floor=z_floor, room_pts=empty_room) == []

    # Case D: Healthy armchair already exists beneath pillow -> 0 tickets!
    healthy_chair = _make_obj(
        "obj_006_armchair",
        "armchair",
        (-1.18, -0.18, 0.45),
        (0.82, 0.78, 0.90),
        extra={"merged_views": 24},
        fids=[f"f{i:02d}" for i in range(24)],
    )
    smap_ok = SceneMap(scene_id="bedroom", dataset="redwood", objects=[pillow, healthy_chair])
    assert detect_missing_support_tickets(smap_ok, z_floor=z_floor, room_pts=under_pts) == []

    # Case E: Multiple pillows on one missing bed merge into ONE single bed ticket
    p1 = _make_obj(
        "obj_021_pillow",
        "pillow",
        (1.0, 1.0, 0.70),
        (0.45, 0.30, 0.18),
        extra={"supported_by_category": "bed", "support_relation": "on"},
        fids=["f10", "f11"],
    )
    p2 = _make_obj(
        "obj_022_pillow",
        "pillow",
        (1.5, 1.1, 0.72),
        (0.45, 0.30, 0.18),
        extra={"supported_by_category": "bed", "support_relation": "on"},
        fids=["f11", "f12"],
    )
    bed_pts = np.vstack([_make_cylinder_pts(1.0, 1.0, 0.05, 0.62, 300), _make_cylinder_pts(1.5, 1.1, 0.05, 0.62, 300)])
    smap_bed = SceneMap(scene_id="bedroom", dataset="redwood", objects=[p1, p2])
    bed_tickets = detect_missing_support_tickets(smap_bed, z_floor=z_floor, room_pts=bed_pts)
    assert len(bed_tickets) == 1
    assert bed_tickets[0].support_category == "bed"
    assert set(bed_tickets[0].child_ids) == {"obj_021_pillow", "obj_022_pillow"}
    assert set(bed_tickets[0].candidate_frame_ids) == {"f10", "f11", "f12"}


def test_obs_matches_support_ticket_geometry_guards() -> None:
    pillow = _make_obj(
        "obj_015_pillow",
        "pillow",
        (-1.20, -0.16, 0.66),
        (0.44, 0.22, 0.22),
        extra={"supported_by_category": "armchair", "support_relation": "on"},
    )
    under_pts = _make_cylinder_pts(-1.20, -0.16, 0.06, 0.58, n=400)
    smap = SceneMap(scene_id="bedroom", dataset="redwood", objects=[pillow])
    ticket = detect_missing_support_tickets(smap, z_floor=0.0, room_pts=under_pts)[0]

    def _obs_from_pts(pts: np.ndarray, label: str = "armchair") -> Observation3D:
        return Observation3D(
            obs_id=1,
            frame_idx=0,
            frame_id="f01",
            label=label,
            score=0.65,
            xyxy=(10.0, 10.0, 100.0, 100.0),
            mask=np.ones((64, 64), dtype=bool),
            points_w=pts,
            colors_rgb=np.full((len(pts), 3), 128, dtype=np.uint8),
            dino_feat=np.ones(16, dtype=np.float32) / 4.0,
            camera_pos=np.array([0.0, 0.0, 1.3]),
            sharpness=100.0,
        )

    # Real armchair directly beneath pillow -> ACCEPTED
    armchair_pts = _make_cylinder_pts(-1.18, -0.18, 0.02, 0.88, n=400)
    assert _obs_matches_support_ticket(_obs_from_pts(armchair_pts), ticket, [pillow], [], z_floor=0.0) is True

    # Re-segmenting the pillow itself -> REJECTED
    rng = np.random.default_rng(1)
    pillow_pts = np.column_stack([
        rng.uniform(-1.38, -1.02, 120),
        rng.uniform(-0.25, -0.07, 120),
        rng.uniform(0.56, 0.76, 120),
    ])
    assert _obs_matches_support_ticket(_obs_from_pts(pillow_pts), ticket, [pillow], [], z_floor=0.0) is False

    # Distant unrelated armchair 2.5m away -> REJECTED
    far_pts = _make_cylinder_pts(1.5, 1.5, 0.02, 0.88, n=400)
    assert _obs_matches_support_ticket(_obs_from_pts(far_pts), ticket, [pillow], [], z_floor=0.0) is False
