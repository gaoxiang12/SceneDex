"""Unit tests for Stage 2 multi-view 3D instance clustering and OBB fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scenedex.pipeline.instance_clustering import (
    Observation3D,
    cluster_observations_3d,
    fit_gravity_aligned_obb,
)
from scenedex.viz.ar_video import _clip_segment_near_plane, _resolve_label_rect


def _make_box_points(center: tuple[float, float, float], size: tuple[float, float, float], n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = np.array(center, dtype=np.float64)
    s = np.array(size, dtype=np.float64)
    return c[None, :] + (rng.random((n, 3)) - 0.5) * s[None, :]


def _make_obs(
    obs_id: int,
    frame_idx: int,
    label: str,
    pts: np.ndarray,
    feat_vec: np.ndarray,
    score: float = 0.85,
) -> Observation3D:
    feat = feat_vec.astype(np.float32)
    feat = feat / max(float(np.linalg.norm(feat)), 1e-8)
    return Observation3D(
        obs_id=obs_id,
        frame_idx=frame_idx,
        frame_id=f"{frame_idx:04d}",
        label=label,
        score=score,
        xyxy=(10.0, 10.0, 100.0, 100.0),
        mask=np.ones((64, 64), dtype=bool),
        points_w=pts,
        colors_rgb=np.full((len(pts), 3), 180, dtype=np.uint8),
        dino_feat=feat,
        camera_pos=np.array([float(frame_idx), 0.0, 1.5]),
        sharpness=50.0,
    )


def test_multiview_same_object_merges_and_bottle_on_table_stays_separate() -> None:
    rng = np.random.default_rng(42)
    feat_table = rng.standard_normal(64)
    feat_bottle = rng.standard_normal(64)

    # Table observed from 3 viewpoints (slight noise / partial overlap)
    table_v1 = _make_box_points((0.0, 0.0, 0.4), (1.4, 0.8, 0.75), 400, seed=1)
    table_v2 = _make_box_points((0.03, -0.02, 0.4), (1.4, 0.8, 0.75), 400, seed=2)
    table_v3 = _make_box_points((-0.02, 0.02, 0.4), (1.4, 0.8, 0.75), 400, seed=3)

    # Small bottle sitting directly on top of the table, observed from 2 viewpoints
    bottle_v1 = _make_box_points((0.2, 0.1, 0.88), (0.08, 0.08, 0.22), 140, seed=4)
    bottle_v2 = _make_box_points((0.21, 0.10, 0.88), (0.08, 0.08, 0.22), 140, seed=5)

    obs = [
        _make_obs(0, 0, "dining table", table_v1, feat_table),
        _make_obs(1, 1, "table", table_v2, feat_table + 0.05 * rng.standard_normal(64)),
        _make_obs(2, 2, "dining table", table_v3, feat_table + 0.05 * rng.standard_normal(64)),
        _make_obs(3, 0, "bottle", bottle_v1, feat_bottle),
        _make_obs(4, 1, "bottle", bottle_v2, feat_bottle + 0.05 * rng.standard_normal(64)),
    ]

    clusters = cluster_observations_3d(obs, min_views=2, min_points=50)
    assert len(clusters) == 2

    labels = {c.primary_label() for c in clusters}
    assert "bottle" in labels
    assert any("table" in lbl for lbl in labels)

    # Check merged view counts
    by_lbl = {c.primary_label(): c for c in clusters}
    assert len(by_lbl["bottle"].distinct_frames()) == 2
    table_cl = next(c for lbl, c in by_lbl.items() if "table" in lbl)
    assert len(table_cl.distinct_frames()) == 3

    # Verify gravity-aligned OBB size accuracy
    obb = fit_gravity_aligned_obb(table_cl.points_w)
    dx, dy, dz = obb.extent
    assert 1.1 < dx < 1.55
    assert 0.6 < dy < 0.95
    assert 0.6 < dz < 0.85


def test_cushion_does_not_swallow_sofa_cluster() -> None:
    rng = np.random.default_rng(7)
    shared_fabric = rng.standard_normal(64)
    sofa_v1 = _make_box_points((0.0, 0.0, 0.4), (2.2, 1.0, 0.8), 600, seed=10)
    sofa_v2 = _make_box_points((0.02, 0.01, 0.4), (2.2, 1.0, 0.8), 600, seed=11)
    cush_v1 = _make_box_points((0.3, 0.0, 0.55), (0.5, 0.5, 0.35), 250, seed=12)
    cush_v2 = _make_box_points((0.31, -0.01, 0.55), (0.5, 0.5, 0.35), 250, seed=13)

    obs = [
        _make_obs(0, 0, "sofa", sofa_v1, shared_fabric),
        _make_obs(1, 1, "sofa", sofa_v2, shared_fabric),
        _make_obs(2, 0, "cushion", cush_v1, shared_fabric),
        _make_obs(3, 1, "cushion", cush_v2, shared_fabric),
    ]
    clusters = cluster_observations_3d(obs, min_views=2, min_points=50)
    labels = {c.primary_label() for c in clusters}
    assert labels == {"sofa", "cushion"}


def test_near_plane_clipping_and_label_collision() -> None:
    # Segment crossing z=0.08 from behind camera to in front
    p0 = np.array([0.0, 0.0, -0.92])
    p1 = np.array([1.0, 2.0, 0.08])
    clipped = _clip_segment_near_plane(p0, p1, z_near=0.08)
    assert clipped is not None
    q0, q1 = clipped
    assert np.isclose(q0[2], 0.08, atol=1e-6)
    assert np.allclose(q1, p1)

    # Completely behind camera -> None
    assert _clip_segment_near_plane(np.array([0.0, 0.0, -1.0]), np.array([0.5, 0.5, -0.2])) is None

    # Label collision resolution must produce non-overlapping rects
    placed: list[tuple[int, int, int, int]] = []
    for _ in range(4):
        r = _resolve_label_rect(640, 400, 180, 30, placed, img_w=1280, img_h=960)
        for prev in placed:
            assert r[2] <= prev[0] or r[0] >= prev[2] or r[3] <= prev[1] or r[1] >= prev[3]
        placed.append(r)


def test_robust_obb_ignores_outlier_tail_and_carves_glass_floor_bleed() -> None:
    # 1. Core box 0.60 x 0.45 x 0.30 with 3% stray tail sticking 0.50m out to one side
    core = _make_box_points((0.0, 0.0, 0.5), (0.60, 0.45, 0.30), 600, seed=99)
    tail = _make_box_points((0.65, 0.0, 0.5), (0.20, 0.10, 0.10), 15, seed=100)
    obb = fit_gravity_aligned_obb(np.concatenate([core, tail], axis=0))
    dx, dy, dz = obb.extent
    # Robust quantile OBB must stay tight around 0.60 x 0.45, NOT inflated to 1.05m!
    assert 0.50 < dx < 0.72
    assert 0.38 < dy < 0.55
    assert 0.24 < dz < 0.36
