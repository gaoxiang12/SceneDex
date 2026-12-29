#!/usr/bin/env python3
"""Run unified Stage 5: Architectural Shell (Walls/Floor/Ceiling/Doors/Windows), Built-in Elevations,
Ground Polylines, Portable HD Object Views, Unified HD 3D GLB, 2D CAD Blueprint & 3D Overview.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.pipeline.spatiallm_runner import fuse_dataset_pointcloud
from scenedex.pipeline.stage5_structure import run_stage5_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="SceneDex unified Stage 5 architectural & HD scene export.")
    parser.add_argument("--scene-dir", type=Path, default=Path("data/arkitscenes/Validation/42446540"))
    parser.add_argument("--stage2-map", type=Path, default=Path("result/stage2_42446540_vga/scene_graph.json"))
    parser.add_argument("--stage4-map-dir", type=Path, default=Path("result/stage4_42446540/scene_map"))
    parser.add_argument("--spatiallm-dir", type=Path, default=Path("playground/Pretrained/SpatialLM1.1-Llama-1B"))
    parser.add_argument("--out-dir", type=Path, default=Path("result/stage5_42446540"))
    parser.add_argument("--scene-type", choices=["indoor", "tabletop", "retail"], default="indoor")
    parser.add_argument("--force-spatiallm", action="store_true", help="Re-run SpatialLM even if cached JSON exists.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = ARKitScenesDataset(
        args.scene_dir,
        rgb_stream="vga_wide",
        prefer_highres_depth=False,
        max_pose_time_diff_s=0.15,
    )
    ply_path = args.out_dir / "room_rgbd_fused.ply"
    if ply_path.is_file():
        pc = trimesh.load(str(ply_path), process=False)
        pts = np.asarray(pc.vertices, dtype=np.float32)
        cols = np.asarray(pc.colors, dtype=np.uint8)[:, :3]
        print(f"[stage5] Loaded cached RGB-D point cloud: {len(pts)} pts", flush=True)
    else:
        pts, cols = fuse_dataset_pointcloud(
            ds,
            num_keyframes=180,
            voxel_size_m=0.02,
            depth_min_m=0.25,
            depth_max_m=4.5,
            min_confidence=2,
            pixel_stride=2,
            out_ply=ply_path,
        )
        print(f"[stage5] Fused RGB-D point cloud: {len(pts)} pts", flush=True)

    cam_indices = np.linspace(0, len(ds) - 1, min(180, len(ds)), dtype=int)
    cam_xyz = np.array([ds[int(i)].pose_c2w[:3, 3] for i in cam_indices], dtype=np.float64)
    vid_start = (
        float(ds[0].frame_id)
        if len(ds) > 0 and ds[0].frame_id.replace(".", "", 1).isdigit()
        else None
    )

    run_stage5_pipeline(
        stage2_map_path=args.stage2_map,
        stage4_map_dir=args.stage4_map_dir,
        pts=pts,
        cols=cols,
        cam_xyz=cam_xyz,
        out_dir=args.out_dir,
        spatiallm_dir=args.spatiallm_dir,
        scene_type=args.scene_type,
        stage4_inputs_dir=args.stage4_map_dir.parent / "inputs",
        fused_ply_path=ply_path,
        extra_metadata={"video_start_ts": vid_start} if vid_start is not None else None,
        force_spatiallm=args.force_spatiallm,
    )


if __name__ == "__main__":
    main()
