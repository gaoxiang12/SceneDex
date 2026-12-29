#!/usr/bin/env python3
"""Export any reconstructed Stage 5 SceneDex scene into a portable `.zip` map bundle.

Users can drag-and-drop the resulting `.zip` directly into the static GitHub Pages
3D viewer (zero installation, 100% local in-browser unpacking) or unzip it to load
`scene_map/scene_graph.json` with Python `SceneMap.load(...)`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scenedex.viz.bundle import export_scene_bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack a Stage 5 scene directory into a portable SceneDex `.zip` map bundle."
    )
    parser.add_argument(
        "--stage5-dir",
        type=Path,
        required=True,
        help="Path to a Stage 5 output directory (e.g. result/stage5_phone_demo_155447).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output `.zip` path (defaults to result/bundles/scenedex_<scene_id>.zip).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Exclude source_video.mp4 to make the bundle smaller.",
    )
    parser.add_argument(
        "--include-ar-video",
        action="store_true",
        help="Also include ar_stage5_structure_elevations.mp4 if present.",
    )
    parser.add_argument(
        "--include-photos",
        action="store_true",
        help="Pre-render and bundle multi-view high-res crop/frame photos for lightbox zoom.",
    )
    parser.add_argument(
        "--max-photos-per-object",
        type=int,
        default=2,
        help="Max multi-view photos per object when --include-photos is set (default: 2).",
    )
    parser.add_argument(
        "--video-max-mb",
        type=float,
        default=None,
        help="Optional cap (MB) above which video files are skipped.",
    )
    parser.add_argument(
        "--wrap-folder",
        action="store_true",
        help="Place files inside a top-level `scenedex_<scene_id>/` folder inside the zip.",
    )
    args = parser.parse_args()

    s5_dir = args.stage5_dir.resolve()
    if not s5_dir.is_dir():
        raise SystemExit(f"Stage 5 directory not found: {s5_dir}")

    if args.out is not None:
        out_zip = args.out
    else:
        slug = s5_dir.name.removeprefix("stage5_")
        out_zip = Path("result/bundles") / f"scenedex_{slug}.zip"

    summary = export_scene_bundle(
        s5_dir,
        out_zip,
        include_video=not args.no_video,
        include_ar_video=args.include_ar_video,
        include_photos=args.include_photos,
        max_photos_per_object=args.max_photos_per_object,
        video_max_mb=args.video_max_mb,
        wrap_folder=args.wrap_folder,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"\n[Done] Portable bundle ready ({summary['size_mb']} MB, {summary['num_objects']} objects): "
        f"{summary['output_zip']}\n"
        "Send this `.zip` to your user — they can drag & drop it directly into the GitHub Pages 3D viewer!"
    )


if __name__ == "__main__":
    main()
