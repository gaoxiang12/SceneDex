#!/usr/bin/env python3
"""Build a QA-verified Stage 4 SceneMap with per-object HD native-res UV textures.

Delegates directly to `scenedex.pipeline.stage4_pipeline.export_stage4_qa_scene_map`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.pipeline.stage4_pipeline import export_stage4_qa_scene_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Export QA-verified Stage 4 SceneMap with HD UV textures.")
    parser.add_argument("--stage2-map", type=Path, required=True)
    parser.add_argument("--stage4-dir", type=Path, required=True)
    parser.add_argument("--qa-report", type=Path, default=None)
    parser.add_argument("--min-iou", type=float, default=0.35)
    parser.add_argument("--no-hd-uv", action="store_true", help="Keep vertex colors instead of baking HD UV textures.")
    parser.add_argument("--hd-max-views", type=int, default=6)
    parser.add_argument("--hd-tile-size", type=int, default=448)
    args = parser.parse_args()

    smap = export_stage4_qa_scene_map(
        stage2_map_dir=args.stage2_map,
        stage4_dir=args.stage4_dir,
        qa_report_path=args.qa_report,
        min_iou=args.min_iou,
        bake_hd_uv=not args.no_hd_uv,
        hd_max_views=args.hd_max_views,
        hd_tile_size=args.hd_tile_size,
    )
    hd_cnt = (smap.metadata or {}).get("stage4_hd_uv_count", 0)
    print(
        f"[stage4_export_qa_map] Exported {len(smap.objects)} QA-verified objects "
        f"(HD UV={hd_cnt}) to {args.stage4_dir / 'scene_map' / 'scene_graph.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
