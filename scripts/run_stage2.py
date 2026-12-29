#!/usr/bin/env python3
"""Run Stage 2: SAM 3 open-vocab 2D segmentation + DINOv3 multi-view 3D clustering & 3D model export."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.datasets.tum_rgbd import TUMRGBDDataset
from scenedex.pipeline.sam3_segmenter import DEFAULT_INDOOR_PROMPTS
from scenedex.pipeline.stage2_runner import run_stage2_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["arkitscenes", "tum_rgbd"],
        default="arkitscenes",
        help="Input RGB-D dataset format",
    )
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=Path("data/arkitscenes/Validation/42446540"),
        help="Path to the scene directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("result/stage2_42446540"),
        help="Output scene_map directory (under result/ per agent.md)",
    )
    parser.add_argument(
        "--sam3-weights",
        type=Path,
        default=Path("playground/Pretrained/sam3"),
    )
    parser.add_argument(
        "--dinov3-weights",
        type=Path,
        default=Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m"),
    )
    parser.add_argument(
        "--rgb-stream",
        default=None,
        choices=["wide", "vga_wide", "lowres_wide"],
        help="Explicit ARKitScenes RGB stream (e.g. vga_wide for full continuous room coverage)",
    )
    parser.add_argument("--device", default="cuda", help="Torch device (cuda / cpu)")
    parser.add_argument("--min-trans", type=float, default=0.15, help="Keyframe min translation (m)")
    parser.add_argument("--min-rot", type=float, default=10.0, help="Keyframe min rotation (deg)")
    parser.add_argument("--max-keyframes", type=int, default=45, help="Max keyframes to process")
    parser.add_argument("--sharpness-window", type=int, default=5, help="Local window for sharpest keyframe")
    parser.add_argument("--score-thresh", type=float, default=0.30, help="SAM 3 score threshold")
    parser.add_argument("--min-views", type=int, default=2, help="Min distinct views per 3D instance")
    parser.add_argument("--geo-radius", type=float, default=0.065, help="3D overlap radius (m)")
    parser.add_argument(
        "--extra-prompts",
        nargs="*",
        default=None,
        help="Additional custom open-vocabulary prompts to append",
    )
    args = parser.parse_args()

    if args.dataset == "arkitscenes":
        dataset = ARKitScenesDataset(args.scene_dir, rgb_stream=args.rgb_stream)
    else:
        dataset = TUMRGBDDataset(args.scene_dir)

    prompts = list(DEFAULT_INDOOR_PROMPTS)
    if args.extra_prompts:
        for p in args.extra_prompts:
            if p not in prompts:
                prompts.append(p)

    run_stage2_pipeline(
        dataset=dataset,
        out_dir=args.out_dir,
        sam3_weights=args.sam3_weights,
        dinov3_weights=args.dinov3_weights,
        prompts=prompts,
        device=args.device,
        keyframe_min_trans_m=args.min_trans,
        keyframe_min_rot_deg=args.min_rot,
        max_keyframes=args.max_keyframes,
        sharpness_window=args.sharpness_window,
        sam3_score_thresh=args.score_thresh,
        min_views=args.min_views,
        geo_radius=args.geo_radius,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
