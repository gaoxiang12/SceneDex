#!/usr/bin/env python3
"""Train a mainstream 3DGS model (from COLMAP BA manifest or RGB-D dataset) and link into SceneMap."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.pipeline.gs_builder import GSConfig, train_3dgs
from scenedex.schema import SceneMap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--colmap-manifest",
        type=Path,
        default=None,
        help="Path to aligned_frames.json produced by scripts/run_colmap_ba.py (preferred)",
    )
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=Path("data/arkitscenes/Validation/42446540"),
        help="Fallback ARKitScenes scene dir if --colmap-manifest is not provided",
    )
    parser.add_argument(
        "--map-dir",
        type=Path,
        default=Path("outputs/preview_42446540"),
        help="SceneMap directory to write geometry/scene_3dgs.ply and update scene_graph.json",
    )
    parser.add_argument("--iterations", type=int, default=30000, help="Optimization steps")
    parser.add_argument("--downscale", type=float, default=1.25, help="Image downscale factor")
    parser.add_argument("--strategy", choices=["mcmc", "default"], default="mcmc")
    parser.add_argument("--cap-max", type=int, default=900000, help="Max Gaussians for MCMC")
    parser.add_argument("--sh-degree", type=int, default=3, help="Spherical harmonics degree")
    parser.add_argument("--no-pose-opt", action="store_true", help="Disable per-camera pose refinement")
    parser.add_argument("--no-app-opt", action="store_true", help="Disable per-camera exposure compensation")
    parser.add_argument("--ply-name", default="scene_3dgs.ply", help="Output filename inside map_dir/geometry/")
    parser.add_argument("--device", default="cuda:0", help="Torch device (e.g. cuda:0)")
    args = parser.parse_args()

    ply_rel = f"geometry/{args.ply_name}"
    out_ply = args.map_dir / ply_rel

    cfg = GSConfig(
        iterations=args.iterations,
        downscale=args.downscale,
        strategy=args.strategy,
        cap_max=args.cap_max,
        sh_degree=args.sh_degree,
        optimize_poses=not args.no_pose_opt,
        optimize_appearance=not args.no_app_opt,
        device=args.device,
    )

    if args.colmap_manifest is not None:
        metrics = train_3dgs(out_ply, cfg=cfg, colmap_manifest=args.colmap_manifest)
    else:
        dataset = ARKitScenesDataset(args.scene_dir)
        metrics = train_3dgs(out_ply, cfg=cfg, dataset=dataset)

    scene_json = args.map_dir / "scene_graph.json"
    if scene_json.exists():
        scene_map = SceneMap.load(args.map_dir)
        scene_map.room_gs_path = ply_rel
        scene_map.metadata["gs_metrics"] = metrics
        scene_map.save(args.map_dir)
        print(f"Updated {scene_json} with room_gs_path={ply_rel}")
    else:
        print(f"Note: {scene_json} not found; PLY saved at {out_ply}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
