#!/usr/bin/env python3
"""Run sharp video frame extraction + COLMAP Global Bundle Adjustment aligned to ARKitScenes world."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.pipeline.colmap_ba import ColmapBAConfig, run_colmap_global_ba


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=Path("data/arkitscenes/Validation/42446540"),
        help="ARKitScenes raw scene directory (containing .mov and wide/)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("outputs/colmap_42446540"),
        help="Output workspace for COLMAP database, BA poses, and aligned manifest",
    )
    parser.add_argument("--num-video-frames", type=int, default=400, help="Sharpest frames to pick from .mov")
    parser.add_argument("--max-features", type=int, default=4096, help="Max SIFT features per image")
    parser.add_argument("--num-threads", type=int, default=64, help="CPU threads for COLMAP")
    parser.add_argument("--reuse-db", action="store_true", help="Reuse existing database.db if present")
    args = parser.parse_args()

    cfg = ColmapBAConfig(
        num_video_frames=args.num_video_frames,
        max_num_features=args.max_features,
        num_threads=args.num_threads,
        reuse_db=args.reuse_db,
    )
    run_colmap_global_ba(args.scene_dir, args.work_dir, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

