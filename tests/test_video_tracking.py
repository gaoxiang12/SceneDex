"""Unit tests for upgraded SAM3 deduplication and video instance tracking / 3D loop closure."""

from __future__ import annotations

import numpy as np

from scenedex.pipeline.sam3_segmenter import (
    Detection2D,
    _deduplicate_frame_detections,
    resolve_non_overlapping_masks,
)
from scenedex.pipeline.video_instance_tracker import (
    ColmapVideoResult,
    TrackObs,
    Tracklet,
    _compute_trajectory_jitter,
    compute_world_3d_anchor,
    merge_loop_closed_tracklets,
    track_detections_optical_flow,
    triangulate_rays,
)


def _rect_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def test_nested_graphic_suppressed_while_item_on_shelf_preserved() -> None:
    # 1) Printed bowl graphic inside a higher-scoring cup noodle (packaged food) -> MUST be suppressed
    cup = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="packaged food",
        score=0.95,
        xyxy=(100.0, 100.0, 220.0, 240.0),
        mask=_rect_mask(300, 300, 100, 100, 220, 240),
    )
    printed_bowl = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="bowl",
        score=0.58,
        xyxy=(130.0, 150.0, 195.0, 210.0),
        mask=_rect_mask(300, 300, 130, 150, 195, 210),
    )
    deduped = _deduplicate_frame_detections([cup, printed_bowl], suppress_nested_graphics=True)
    assert len(deduped) == 1
    assert deduped[0].label == "packaged food"

    # 2) Bottle sitting inside a shelf's 2D projection -> MUST be preserved
    shelf = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="shelf",
        score=0.90,
        xyxy=(20.0, 20.0, 280.0, 280.0),
        mask=_rect_mask(300, 300, 20, 20, 280, 280),
    )
    bottle = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="bottle",
        score=0.80,
        xyxy=(120.0, 100.0, 160.0, 220.0),
        mask=_rect_mask(300, 300, 120, 100, 160, 220),
    )
    deduped_shelf = _deduplicate_frame_detections([shelf, bottle], suppress_nested_graphics=True)
    assert {d.label for d in deduped_shelf} == {"shelf", "bottle"}

    # 3) High-scoring clump mask covering 3 distinct individual snacks -> MUST drop clump & keep all 3 snacks!
    clump = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="packaged food",
        score=0.92,
        xyxy=(10.0, 50.0, 250.0, 150.0),
        mask=_rect_mask(300, 300, 10, 50, 250, 150),
    )
    s1 = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="packaged food",
        score=0.65,
        xyxy=(15.0, 55.0, 85.0, 145.0),
        mask=_rect_mask(300, 300, 15, 55, 85, 145),
    )
    s2 = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="packaged food",
        score=0.62,
        xyxy=(95.0, 55.0, 165.0, 145.0),
        mask=_rect_mask(300, 300, 95, 55, 165, 145),
    )
    s3 = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="packaged food",
        score=0.60,
        xyxy=(175.0, 55.0, 245.0, 145.0),
        mask=_rect_mask(300, 300, 175, 55, 245, 145),
    )
    deduped_clump = _deduplicate_frame_detections([clump, s1, s2, s3], suppress_nested_graphics=True, suppress_clumps=True)
    assert len(deduped_clump) == 3
    assert all(d.mask.sum() < 8000 for d in deduped_clump)


def test_resolve_non_overlapping_masks_disjoint() -> None:
    d1 = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="packaged food",
        score=0.92,
        xyxy=(20.0, 20.0, 100.0, 100.0),
        mask=_rect_mask(200, 200, 20, 20, 100, 100),
    )
    d2 = Detection2D(
        frame_idx=0,
        frame_id="0",
        label="packaged food",
        score=0.85,
        xyxy=(80.0, 20.0, 160.0, 100.0),
        mask=_rect_mask(200, 200, 80, 20, 160, 100),
    )
    cleaned = resolve_non_overlapping_masks([d1, d2])
    assert len(cleaned) == 2
    assert not np.any(cleaned[0].mask & cleaned[1].mask)


def test_optical_flow_tracking_shifts_and_coasts_cleanly() -> None:
    rng = np.random.default_rng(123)
    h, w = 160, 160
    # Textured background + moving textured boxes simulating smooth camera pan (+4 px/frame in x)
    canvas = rng.integers(30, 220, size=(h, w + 80, 3), dtype=np.uint8)
    frames = []
    dets_all = []
    for fi in range(8):
        shift = fi * 4
        img = canvas[:, shift : shift + w].copy()
        frames.append(img)
        # Box A moves left by 4 px per frame; deliberately drop detection at frame 4 to test coasting
        ax1 = 60 - shift
        bx1 = 110 - shift
        frame_dets = []
        if fi != 4:
            frame_dets.append(
                Detection2D(
                    frame_idx=fi,
                    frame_id=f"{fi}",
                    label="snack",
                    score=0.9,
                    xyxy=(float(ax1), 40.0, float(ax1 + 32), 90.0),
                    mask=_rect_mask(h, w, ax1, 40, ax1 + 32, 90),
                )
            )
        frame_dets.append(
            Detection2D(
                frame_idx=fi,
                frame_id=f"{fi}",
                label="snack",
                score=0.88,
                xyxy=(float(bx1), 40.0, float(bx1 + 32), 90.0),
                mask=_rect_mask(h, w, bx1, 40, bx1 + 32, 90),
            )
        )
        dets_all.append(frame_dets)

    tracks = track_detections_optical_flow(
        frames,
        dets_all,
        mask_hw=(h, w),
        max_coast_frames=3,
        min_mask_area_px=50,
        min_track_det_frames=4,
    )
    assert len(tracks) == 2
    # Track A should survive the dropped frame 4 via optical-flow coasting and span all 8 frames
    spans = sorted((len(t.obs), sum(1 for o in t.obs if o.is_coasted)) for t in tracks)
    assert spans == [(8, 0), (8, 1)]


def test_ray_triangulation_and_loop_closure_respects_cannot_link() -> None:
    # Triangulate a known 3D point (0.2, -0.1, 2.0) from 3 camera origins
    target = np.array([0.2, -0.1, 2.0])
    origins = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.2, 0.4, 0.0]])
    dirs = target[None, :] - origins
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    tri = triangulate_rays(origins, dirs)
    assert tri is not None
    assert np.allclose(tri, target, atol=1e-6)

    # Synthetic pinhole SfM with identical fronto-parallel cameras at frames 0..2 (Pass 1) and 50..52 (Pass 2)
    h, w = 200, 200
    f, cx, cy = 200.0, 100.0, 100.0
    poses = {fi: np.eye(4, dtype=np.float64) for fi in (0, 1, 2, 50, 51, 52)}

    # Two identical snacks side by side at X=-0.3 (u=70) and X=+0.3 (u=130), Z=2.0
    p_left = np.array([-0.3, 0.0, 2.0])
    p_right = np.array([0.3, 0.0, 2.0])
    sfm = ColmapVideoResult(
        poses_c2w=poses,
        keyframe_indices=set(poses.keys()),
        focal_px=f,
        cx=cx,
        cy=cy,
        k1=0.0,
        width=w,
        height=h,
        points3d_xyz={1: p_left, 2: p_right},
        points3d_rgb={1: np.array([255, 0, 0], dtype=np.uint8), 2: np.array([0, 255, 0], dtype=np.uint8)},
        keyframe_obs={},
        num_input_kf=6,
        num_registered_kf=6,
        mean_reproj_err_px=0.4,
    )

    # Identical DINOv3 visual embeddings (hardest possible test: identical snacks!)
    same_feat = np.ones(16, dtype=np.float32)
    same_feat /= float(np.linalg.norm(same_feat))

    def _mk_trk(tid: int, f_list: list[int], u_c: int, pt3: np.ndarray, pid: int) -> Tracklet:
        t = Tracklet(track_id=tid)
        for fi in f_list:
            m = _rect_mask(h, w, u_c - 20, 80, u_c + 20, 120)
            t.obs.append(
                TrackObs(
                    frame_idx=fi,
                    label="packaged food",
                    score=0.9,
                    xyxy=(float(u_c - 20), 80.0, float(u_c + 20), 120.0),
                    mask=m,
                    area_px=int(m.sum()),
                    centroid_mask=(float(u_c), 100.0),
                )
            )
        t.points_3d = pt3[None, :]
        t.colmap_pids = {pid}
        t.centroid_3d = pt3.copy()
        t.radius_3d = 0.22
        t.dino_feat = same_feat.copy()
        return t

    # Pass 1: left & right seen together at frames 0, 1, 2
    t_left_p1 = _mk_trk(1, [0, 1, 2], 70, p_left, pid=1)
    t_right_p1 = _mk_trk(2, [0, 1, 2], 130, p_right, pid=2)
    # Pass 2: left & right revisited at frames 50, 51, 52
    t_left_p2 = _mk_trk(3, [50, 51, 52], 70, p_left + np.array([0.01, 0.0, 0.0]), pid=1)
    t_right_p2 = _mk_trk(4, [50, 51, 52], 130, p_right + np.array([-0.01, 0.0, 0.0]), pid=2)

    groups, merges = merge_loop_closed_tracklets(
        [t_left_p1, t_right_p1, t_left_p2, t_right_p2],
        sfm,
        mask_hw=(h, w),
        orig_hw=(h, w),
    )
    assert len(groups) == 2
    assert len(merges) == 2
    merged_id_sets = [sorted(t.track_id for t in g) for g in groups]
    assert merged_id_sets == [[1, 3], [2, 4]]


def test_world_3d_anchor_centers_on_object_not_corner_sift() -> None:
    """Verify anchor_3d sits at the object's visual center even when SIFT points cluster on one corner."""
    h, w = 200, 200
    f, cx, cy = 200.0, 100.0, 100.0
    # Smooth linear camera translation along +X across frames 0..4
    poses = {}
    for fi in range(5):
        p = np.eye(4, dtype=np.float64)
        p[0, 3] = 0.05 * fi
        poses[fi] = p

    # Object physical center is at world (0.0, 0.0, 2.0), width 0.4m x 0.4m (40x40 px at Z=2.0)
    # Corner-biased SIFT points sit on top-left corner (-0.18, -0.18, 2.0)
    corner_pts = np.array(
        [[-0.18, -0.18, 2.0], [-0.17, -0.16, 2.0], [-0.16, -0.17, 2.0]], dtype=np.float64
    )
    sfm = ColmapVideoResult(
        poses_c2w=poses,
        keyframe_indices=set(poses.keys()),
        focal_px=f,
        cx=cx,
        cy=cy,
        k1=0.0,
        width=w,
        height=h,
        points3d_xyz={i: pt for i, pt in enumerate(corner_pts)},
        points3d_rgb={i: np.array([200, 200, 200], dtype=np.uint8) for i in range(len(corner_pts))},
        keyframe_obs={},
        num_input_kf=5,
        num_registered_kf=5,
        mean_reproj_err_px=0.2,
    )

    trk = Tracklet(track_id=1)
    trk.points_3d = corner_pts
    for fi in range(5):
        # Center of object at world (0,0,2) projects to u = cx - f * cam_x / 2.0
        u_c = int(round(cx - f * (0.05 * fi) / 2.0))
        v_c = int(round(cy))
        m = _rect_mask(h, w, u_c - 20, v_c - 20, u_c + 20, v_c + 20)
        trk.obs.append(
            TrackObs(
                frame_idx=fi,
                label="packaged food",
                score=0.95,
                xyxy=(float(u_c - 20), float(v_c - 20), float(u_c + 20), float(v_c + 20)),
                mask=m,
                area_px=int(m.sum()),
                centroid_mask=(float(u_c), float(v_c)),
            )
        )

    anchor = compute_world_3d_anchor([trk], trk.obs, sfm, mask_hw=(h, w), orig_hw=(h, w))
    assert anchor is not None
    # Must sit near true visual center (0, 0, 2.0), NOT corner (-0.17, -0.17, 2.0)!
    assert np.allclose(anchor, np.array([0.0, 0.0, 2.0]), atol=0.025)

    # Verify zero 2nd-derivative jitter for constant-velocity world-locked projection
    proj_pts = {1: [(fi, cx - f * (0.05 * fi) / 2.0, cy) for fi in range(5)]}
    jitter = _compute_trajectory_jitter(proj_pts)
    assert jitter["median_px"] < 1e-6

