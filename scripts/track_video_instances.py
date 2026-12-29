#!/usr/bin/env python3
"""Run full-video open-vocabulary instance segmentation, tracking, and 3D loop closure on an MP4 video."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.pipeline.sam3_segmenter import SHELF_SNACK_PROMPTS
from scenedex.pipeline.video_instance_tracker import (
    VideoTrackerConfig,
    run_video_instance_tracking,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Input MP4/MOV video file",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory under result/ for annotated MP4, instances.json, crops, and grids",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=list(SHELF_SNACK_PROMPTS),
        help="Open-vocabulary SAM 3 text prompts (default: packaged food, snack, bottle)",
    )
    parser.add_argument("--sam3-weights", type=Path, default=Path("playground/Pretrained/sam3"))
    parser.add_argument(
        "--dinov3-weights",
        type=Path,
        default=Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of GPU IDs for multi-GPU parallel SAM 3 detection (e.g. --gpus 0 4 5 6)",
    )
    parser.add_argument("--score-thresh", type=float, default=0.32)
    parser.add_argument("--max-mask-dim", type=int, default=640)
    parser.add_argument("--min-mask-area", type=int, default=40)
    parser.add_argument("--no-split-clumps", action="store_true", help="Disable coarse-to-fine clump splitting")
    parser.add_argument("--split-score-thresh", type=float, default=0.24)
    parser.add_argument("--max-coast", type=int, default=6)
    parser.add_argument("--min-det-frames", type=int, default=5)
    parser.add_argument("--sfm-stride", type=int, default=4)
    parser.add_argument("--no-loop-closure", action="store_true")
    parser.add_argument("--no-crops", action="store_true")
    args = parser.parse_args()

    cfg = VideoTrackerConfig(
        prompts=tuple(args.prompts),
        sam3_weights=args.sam3_weights,
        dinov3_weights=args.dinov3_weights,
        device=args.device,
        gpu_ids=tuple(args.gpus) if args.gpus else None,
        score_threshold=args.score_thresh,
        max_mask_dim=args.max_mask_dim,
        min_mask_area_px=args.min_mask_area,
        split_clumps=not args.no_split_clumps,
        split_score_thresh=args.split_score_thresh,
        max_coast_frames=args.max_coast,
        min_track_det_frames=args.min_det_frames,
        enable_loop_closure=not args.no_loop_closure,
        sfm_keyframe_stride=args.sfm_stride,
        save_crops=not args.no_crops,
    )
    run_video_instance_tracking(args.video, args.out_dir, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
