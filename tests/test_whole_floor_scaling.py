"""Tests for whole-floor scalability: unlimited streaming extraction, submap Sim(3) loop closure,
chunked point-cloud fusion, compact Observation3D serialization, tiled >32m SpatialLM merging,
bounded blueprint/GLB export, unlimited upload cap, and floor-relative Stage 3 spatial hints.
"""

from __future__ import annotations

import math
from pathlib import Path
import pickle

import cv2
import numpy as np
from PIL import Image
from pygltflib import GLTF2
from scipy.spatial.transform import Rotation
import trimesh

from scenedex.datasets.base import CameraIntrinsics, RGBDFrame
from scenedex.pipeline.instance_clustering import Observation3D, cluster_observations_3d
from scenedex.pipeline.job_manager import JobManager
from scenedex.pipeline.phone_video_pipeline import (
    PhoneRGBDDataset,
    Sim3,
    Sim3Edge,
    _blend_rotations_chordal,
    normalize_video_and_extract_keyframes,
    optimize_sim3_pose_graph,
    plan_overlapping_submaps,
    ransac_umeyama_sim3,
)
from scenedex.pipeline.spatiallm_runner import (
    SpatialLMResult,
    fuse_dataset_pointcloud,
    merge_tiled_spatiallm_results,
    plan_spatial_tiles,
)
from scenedex.pipeline.stage3_profiler import compute_spatial_neighbors
from scenedex.pipeline.stage5_structure import (
    _build_floor_slab_mesh,
    _snap_walls_orthogonal_manhattan,
    render_floorplan_blueprint,
)
from scenedex.pipeline.uv_texturing import compress_glb_images_to_jpeg
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap


def test_unlimited_streaming_keyframes_break_72_frame_cap(tmp_path: Path) -> None:
    """A 90-second moving video with `num_keyframes=None` extracts >72 sharp keyframes in O(1) RAM."""
    raw_mp4 = tmp_path / "long_walk.mp4"
    w, h, fps = 320, 180, 10.0
    n_frames = 900  # 90 seconds
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, fps, (w, h))
    assert writer.isOpened()

    # First 75s: moving textured scene; last 15s: completely stationary pause (tests dedup!)
    for i in range(n_frames):
        frame = np.full((h, w, 3), 24, dtype=np.uint8)
        t_idx = i if i < 750 else 750
        x = (t_idx * 9) % (w - 40)
        y = (t_idx * 5) % (h - 40)
        cv2.rectangle(frame, (x, y), (x + 36, y + 36), (40, 190, 240), -1)
        cv2.putText(frame, f"F{t_idx:04d}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    src_mp4, kf_records, meta = normalize_video_and_extract_keyframes(
        raw_mp4,
        tmp_path / "work",
        num_keyframes=None,
        target_kf_fps=1.2,
    )
    assert src_mp4.is_file()
    assert (tmp_path / "work" / "preview_grid.jpg").is_file()
    assert len(kf_records) > 80, f"Expected >80 adaptive keyframes for 90s walk, got {len(kf_records)}"
    assert meta["skipped_static_windows"] > 0, "Expected stationary pause windows to be deduplicated"
    assert all(p.is_file() for p, _ in kf_records)


def test_submap_plan_ransac_sim3_and_loop_closure_pose_graph() -> None:
    """Verify overlapping submap planning, outlier-robust Sim(3), and closed-loop drift collapse."""
    # 1. Overlapping submaps cover every frame with no degenerate tiny tail
    wins = plan_overlapping_submaps(320, submap_size=56, overlap=14)
    assert len(wins) >= 7
    covered = set(i for w in wins for i in w)
    assert covered == set(range(320))
    assert all(len(w) == 56 for w in wins)
    for a, b in zip(wins[:-1], wins[1:]):
        assert len(set(a) & set(b)) >= 14

    # 2. RANSAC Umeyama Sim(3) recovers exact transform under 25% gross outliers
    rng = np.random.default_rng(123)
    src = rng.uniform(-5.0, 5.0, (400, 3))
    R_true = Rotation.from_euler("zyx", [35.0, -12.0, 8.0], degrees=True).as_matrix()
    s_true = 1.65
    t_true = np.array([12.5, -7.2, 1.4], dtype=np.float64)
    T_true = Sim3(s_true, R_true, t_true)
    dst = T_true.apply_points(src) + rng.normal(0.0, 0.005, src.shape)
    dst[:100] += rng.uniform(-15.0, 15.0, (100, 3))  # 25% gross outliers

    T_est, inl_r, norm_rmse = ransac_umeyama_sim3(src, dst)
    assert inl_r > 0.70
    assert norm_rmse < 0.01
    assert abs(T_est.scale - s_true) < 0.01
    assert float(np.linalg.norm(T_est.t - t_true)) < 0.05
    assert np.allclose(T_est.R, R_true, atol=1e-2)

    # 3. 8-submap 40m x 40m square office floor loop with accumulated scale + yaw drift
    n_sub = 8
    gt_centers = [
        np.array([0.0, 0.0, 0.0]),
        np.array([20.0, 0.0, 0.0]),
        np.array([40.0, 0.0, 0.0]),
        np.array([40.0, 20.0, 0.0]),
        np.array([40.0, 40.0, 0.0]),
        np.array([20.0, 40.0, 0.0]),
        np.array([0.0, 40.0, 0.0]),
        np.array([0.0, 20.0, 0.0]),
    ]
    gt_globals = [
        Sim3(1.0, Rotation.from_euler("z", k * 45.0, degrees=True).as_matrix(), gt_centers[k])
        for k in range(n_sub)
    ]

    # Inject realistic per-submap odometry drift (+3% scale, +2.5 deg yaw, +0.2m translation)
    drift = Sim3(
        1.03,
        Rotation.from_euler("z", 2.5, degrees=True).as_matrix(),
        np.array([0.20, -0.15, 0.02], dtype=np.float64),
    )
    edges: list[Sim3Edge] = []
    init_globals: list[Sim3] = [Sim3.identity()]
    for k in range(n_sub - 1):
        T_gt_rel = gt_globals[k].inverse().compose(gt_globals[k + 1])
        T_noisy = T_gt_rel.compose(drift)
        edges.append(Sim3Edge(src=k + 1, dst=k, T_dst_src=T_noisy, weight=1.0, is_loop=False))
        init_globals.append(init_globals[-1].compose(T_noisy))

    # Measure open-loop error at submap 7 before loop closure
    T_loop_gt = gt_globals[0].inverse().compose(gt_globals[n_sub - 1])
    open_loop_err = float(np.linalg.norm(init_globals[-1].t - gt_globals[-1].t))
    assert open_loop_err > 5.0, f"Expected large open-loop drift, got {open_loop_err:.2f}m"

    # Add exact loop-closure edge 7 -> 0 and optimize
    edges.append(Sim3Edge(src=n_sub - 1, dst=0, T_dst_src=T_loop_gt, weight=3.0, is_loop=True))
    opt_globals = optimize_sim3_pose_graph(n_sub, edges, init_globals)
    closed_loop_err = float(np.linalg.norm(opt_globals[-1].t - gt_globals[-1].t))
    assert closed_loop_err < 0.25, f"Loop closure failed to collapse drift: {closed_loop_err:.3f}m"

    # 4. Chordal SO(3) blend produces a valid proper rotation midway between two rotations
    R0 = np.eye(3)
    R1 = Rotation.from_euler("z", 20.0, degrees=True).as_matrix()
    R_mid = _blend_rotations_chordal([R0, R1], [0.5, 0.5])
    assert np.allclose(R_mid.T @ R_mid, np.eye(3), atol=1e-6)
    assert np.linalg.det(R_mid) > 0.999
    yaw_mid = Rotation.from_matrix(R_mid).as_euler("zyx", degrees=True)[0]
    assert abs(yaw_mid - 10.0) < 1e-4


def test_streaming_voxel_fusion_and_compact_obs_pickle(tmp_path: Path) -> None:
    """Chunked streaming fusion matches full multi-frame coverage and bit-packed Observation3D roundtrips cleanly."""
    intr = CameraIntrinsics(width=160, height=120, fx=140.0, fy=140.0, cx=80.0, cy=60.0)
    frames: list[RGBDFrame] = []
    for i in range(6):
        rgb = np.full((120, 160, 3), [120, 160, 200], dtype=np.uint8)
        dep = np.full((120, 160), 2000, dtype=np.uint16)  # 2.0m
        rp = tmp_path / f"rgb_{i}.jpg"
        dp = tmp_path / f"dep_{i}.png"
        cv2.imwrite(str(rp), rgb)
        cv2.imwrite(str(dp), dep)
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = float(i * 10.0)  # spans 50 meters!
        frames.append(RGBDFrame(f"{i:.1f}", float(i), rp, dp, intr, pose, depth_scale=1000.0))

    ds = PhoneRGBDDataset("floor_50m", tmp_path, frames)
    pts, cols = fuse_dataset_pointcloud(
        ds,
        num_keyframes=None,
        voxel_size_m=0.04,
        min_confidence=0,
        pixel_stride=2,
        chunk_frames=2,
    )
    assert len(pts) > 500
    assert float(pts[:, 0].max() - pts[:, 0].min()) > 45.0

    # Compact Observation3D mask pickle roundtrip & size reduction
    mask = np.zeros((360, 640), dtype=bool)
    mask[100:160, 200:280] = True
    rng = np.random.default_rng(9)
    obs = Observation3D(
        obs_id=0,
        frame_idx=0,
        frame_id="0.0",
        label="chair",
        score=0.9,
        xyxy=(200.0, 100.0, 280.0, 160.0),
        mask=mask,
        points_w=rng.uniform(0.0, 0.5, (120, 3)),
        colors_rgb=np.full((120, 3), 180, dtype=np.uint8),
        dino_feat=np.ones(64, dtype=np.float32) / 8.0,
        camera_pos=np.array([0.0, 0.0, 1.5]),
        sharpness=80.0,
    )
    blob = pickle.dumps(obs)
    assert len(blob) < 12000, f"Expected compact bit-packed pickle (<12KB), got {len(blob)} bytes"
    restored = pickle.loads(blob)
    assert restored.mask.shape == mask.shape
    assert np.array_equal(restored.mask, mask)

    # Vectorized AABB clustering across 60m floor (40 distinct objects × 2 views = 80 obs)
    many_obs: list[Observation3D] = []
    oid = 0
    for k in range(40):
        base_c = np.array([(k % 10) * 6.0, (k // 10) * 6.0, 0.5], dtype=np.float64)
        feat = rng.standard_normal(32).astype(np.float32)
        feat /= np.linalg.norm(feat)
        for v in range(2):
            pts_k = base_c[None, :] + rng.uniform(-0.25, 0.25, (110, 3))
            many_obs.append(
                Observation3D(
                    obs_id=oid,
                    frame_idx=v,
                    frame_id=f"{v}.0",
                    label="chair",
                    score=0.88,
                    xyxy=(10.0, 10.0, 80.0, 80.0),
                    mask=np.ones((32, 32), dtype=bool),
                    points_w=pts_k,
                    colors_rgb=np.full((110, 3), 150, dtype=np.uint8),
                    dino_feat=feat,
                    camera_pos=base_c + np.array([0.0, -1.5, 1.0]),
                    sharpness=60.0,
                )
            )
            oid += 1
    clusters = cluster_observations_3d(many_obs, min_views=2, min_points=60)
    assert len(clusters) == 40


def test_tiled_spatiallm_merging_and_60m_whole_floor_stage5(tmp_path: Path) -> None:
    """Verify >32m whole-floor SpatialLM tiling, collinear wall merging, floor mesh & bounded blueprint."""
    rng = np.random.default_rng(21)
    # Synthetic 60m x 36m whole office floor with perimeter walls + 2 interior partition walls
    floor_pts = np.column_stack([rng.uniform(0.0, 60.0, 12000), rng.uniform(0.0, 36.0, 12000), np.zeros(12000)])
    south_w = np.column_stack([rng.uniform(0.0, 60.0, 2400), np.zeros(2400), rng.uniform(0.2, 2.6, 2400)])
    north_w = np.column_stack([rng.uniform(0.0, 60.0, 2400), np.full(2400, 36.0), rng.uniform(0.2, 2.6, 2400)])
    west_w = np.column_stack([np.zeros(1600), rng.uniform(0.0, 36.0, 1600), rng.uniform(0.2, 2.6, 1600)])
    east_w = np.column_stack([np.full(1600, 60.0), rng.uniform(0.0, 36.0, 1600), rng.uniform(0.2, 2.6, 1600)])
    part_w = np.column_stack([np.full(1600, 30.0), rng.uniform(0.0, 36.0, 1600), rng.uniform(0.2, 2.6, 1600)])
    pts_m = np.vstack([floor_pts, south_w, north_w, west_w, east_w, part_w])

    # 1. Spatial tile planner splits 60m x 36m into overlapping <22m tiles (safely <32m SpatialLM limit)
    tiles = plan_spatial_tiles(pts_m, tile_size_m=20.0, overlap_m=5.0, min_tile_points=500)
    assert len(tiles) >= 6
    for tx0, tx1, ty0, ty1 in tiles:
        assert (tx1 - tx0) <= 20.5 and (ty1 - ty0) <= 20.5

    # 2. Simulate 3 overlapping tile predictions splitting the 60m south & north walls + duplicate door
    t0 = SpatialLMResult(
        walls=[
            {"id": 0, "ax": 0.0, "ay": 0.0, "az": 0.0, "bx": 20.0, "by": 0.0, "bz": 0.0, "height": 2.8, "thickness": 0.12},
            {"id": 1, "ax": 0.0, "ay": 0.0, "az": 0.0, "bx": 0.0, "by": 36.0, "bz": 0.0, "height": 2.8, "thickness": 0.12},
            {"id": 2, "ax": 0.0, "ay": 36.0, "az": 0.0, "bx": 20.0, "by": 36.0, "bz": 0.0, "height": 2.8, "thickness": 0.12},
        ],
        doors=[{"id": 0, "wall_id": 0, "position": [18.0, 0.0, 1.0], "width": 1.2, "height": 2.1}],
        windows=[],
        bboxes=[],
        manhattan_yaw_rad=0.0,
        raw_language="",
        world_language="",
    )
    t1 = SpatialLMResult(
        walls=[
            {"id": 0, "ax": 15.0, "ay": 0.08, "az": 0.0, "bx": 42.0, "by": 0.08, "bz": 0.0, "height": 2.8, "thickness": 0.12},
            {"id": 1, "ax": 15.0, "ay": 35.95, "az": 0.0, "bx": 42.0, "by": 35.95, "bz": 0.0, "height": 2.8, "thickness": 0.12},
            {"id": 2, "ax": 30.0, "ay": 0.0, "az": 0.0, "bx": 30.0, "by": 36.0, "bz": 0.0, "height": 2.8, "thickness": 0.12},
        ],
        doors=[{"id": 0, "wall_id": 0, "position": [18.15, 0.05, 1.0], "width": 1.2, "height": 2.1}],  # duplicate in overlap!
        windows=[],
        bboxes=[],
        manhattan_yaw_rad=0.0,
        raw_language="",
        world_language="",
    )
    t2 = SpatialLMResult(
        walls=[
            {"id": 0, "ax": 38.0, "ay": -0.04, "az": 0.0, "bx": 60.0, "by": -0.04, "bz": 0.0, "height": 2.8, "thickness": 0.12},
            {"id": 1, "ax": 38.0, "ay": 36.02, "az": 0.0, "bx": 60.0, "by": 36.02, "bz": 0.0, "height": 2.8, "thickness": 0.12},
            {"id": 2, "ax": 60.0, "ay": 0.0, "az": 0.0, "bx": 60.0, "by": 36.0, "bz": 0.0, "height": 2.8, "thickness": 0.12},
        ],
        doors=[],
        windows=[],
        bboxes=[],
        manhattan_yaw_rad=0.0,
        raw_language="",
        world_language="",
    )
    merged = merge_tiled_spatiallm_results([t0, t1, t2], theta=0.0)
    # 2 merged 60m horizontal walls + 3 vertical walls (west, partition, east) = 5 walls!
    assert len(merged.walls) == 5
    lengths = sorted(math.hypot(w["bx"] - w["ax"], w["by"] - w["ay"]) for w in merged.walls)
    assert lengths[-1] > 59.5 and lengths[-2] > 59.5
    assert len(merged.doors) == 1  # duplicate door deduplicated!

    # 3. Snap walls, build floor slab mesh, and render bounded blueprint PNG on 60m x 36m floor
    cams = np.vstack([
        np.column_stack([np.linspace(2.0, 58.0, 60), np.full(60, 10.0)]),
        np.column_stack([np.linspace(58.0, 2.0, 60), np.full(60, 26.0)]),
    ])
    walls, poly, z_f, _z_c = _snap_walls_orthogonal_manhattan(
        merged.walls, pts_m, theta=0.0, cam_xy_m=cams, raw_doors=merged.doors
    )
    assert poly.area > 1800.0
    assert len(walls) >= 5  # keeps interior partition wall too!

    floor_mesh = _build_floor_slab_mesh(poly, z_f, theta=0.0)
    assert 500 < len(floor_mesh.faces) < 25000

    smap = SceneMap(scene_id="whole_floor_60m", dataset="phone_video")
    bp_path = render_floorplan_blueprint(smap, walls, poly, pts_m, z_f, 0.0, tmp_path / "bp.png")
    with Image.open(bp_path) as im:
        assert max(im.size) <= 4200, f"Blueprint should be bounded on 60m floor, got {im.size}"


def test_unlimited_upload_relative_floor_hints_and_glb_tex_downscale(tmp_path: Path) -> None:
    """Verify max_upload_mb=0 allows multi-GB uploads, floor-relative hints, and GLB max_image_dim."""
    jm = JobManager(
        tmp_path / "jobs",
        tmp_path / "results",
        max_upload_mb=0,
        auto_start_worker=False,
    )
    # 5 GB whole-floor video metadata accepted cleanly
    job = jm.create_job(filename="whole_floor_4k.mp4", file_size=5 * 1024 * 1024 * 1024, title="整层办公楼")
    assert job["file_size"] == 5 * 1024 * 1024 * 1024

    # Stage 3 spatial hints use actual floor Z (0.0 for phone video, not hardcoded -1.22m!)
    chair = ObjectInstance(
        instance_id="obj_001_chair",
        obb=OBB3D(center=(1.0, 2.0, 0.45), extent=(0.6, 0.6, 0.88)),  # z_bot = 0.01m above z_floor=0.0
        profile=ObjectProfile(category="chair", fine_grained_name="chair"),
    )
    smap = SceneMap(scene_id="phone_floor", dataset="phone_video", objects=[chair], metadata={"stage5_floor_z_m": 0.0})
    hints = compute_spatial_neighbors(smap, chair)
    assert any("floor-standing" in h for h in hints), f"Expected floor-standing hint, got {hints}"

    # GLB texture compression with max_image_dim downscales oversized textures cleanly
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    uv = np.zeros((len(box.vertices), 2), dtype=np.float32)
    big_tex = Image.fromarray(np.full((1024, 1024, 3), 180, dtype=np.uint8), mode="RGB")
    box.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=big_tex),
    )
    glb_p = tmp_path / "big_tex.glb"
    box.export(str(glb_p))
    compress_glb_images_to_jpeg(glb_p, quality=85, max_image_dim=256)
    g = GLTF2.load(str(glb_p))
    blob = g.binary_blob()
    bv = g.bufferViews[g.images[0].bufferView]
    with Image.open(trimesh.util.wrap_as_stream(blob[bv.byteOffset : bv.byteOffset + bv.byteLength])) as im:
        assert max(im.size) <= 256
