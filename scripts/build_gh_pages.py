#!/usr/bin/env python3
"""Build a static GitHub Pages 3D Studio site for SceneDex (Route B).

Generates a self-contained static directory (default `docs/`) containing:
  - Offline Three.js 3D Studio + zero-dependency in-browser `.zip` map bundle viewer
  - Optional built-in public demo scenes under `demos/<scene_id>/`
  - `demos/manifest.json` with scene catalog and optional video submission button URL
  - `.nojekyll` marker for GitHub Pages
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scenedex.viz.bundle import build_static_site

DEFAULT_SUBMIT_URL = (
    "https://github.com/gaoxiang12/SceneDex/issues/new?template=video_reconstruction_request.yml"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build static GitHub Pages viewer site with optional demo scenes and `.zip` drag-and-drop."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs"),
        help="Target static site output directory (default: docs).",
    )
    parser.add_argument(
        "--scenes",
        type=Path,
        nargs="*",
        default=None,
        help="Stage 5 scene directories to embed as built-in demos (omit with --no-demos for viewer-only site).",
    )
    parser.add_argument(
        "--no-demos",
        action="store_true",
        help="Build an ultra-lightweight (~1 MB) viewer-only site without embedded demo scenes.",
    )
    parser.add_argument(
        "--default-scene",
        type=str,
        default=None,
        help="Default scene_id to load first on GitHub Pages.",
    )
    parser.add_argument(
        "--submit-url",
        type=str,
        default=DEFAULT_SUBMIT_URL,
        help="URL for the topbar '提交视频试建' button (pass '' to hide).",
    )
    parser.add_argument(
        "--submit-label",
        type=str,
        default="提交视频试建",
        help="Label text for the topbar submit button.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Do not copy source_video.mp4 into embedded GitHub Pages demos (keeps repo smaller).",
    )
    parser.add_argument(
        "--include-photos",
        action="store_true",
        help="Pre-render multi-view photos into embedded demos.",
    )
    parser.add_argument(
        "--video-max-mb",
        type=float,
        default=25.0,
        help="Skip embedding videos larger than this MB cap (default: 25 MB; <=0 disables cap).",
    )
    args = parser.parse_args()

    demo_dirs: list[Path] = []
    if not args.no_demos:
        if args.scenes:
            demo_dirs = [p for p in args.scenes if p.is_dir()]
        else:
            # Default to public ARKitScenes showcase scenes if present locally
            for cand in (Path("result/stage5_47895341"), Path("result/stage5_42446540")):
                if cand.is_dir() and (cand / "scene_stage5_complete.glb").is_file():
                    demo_dirs.append(cand)

    summary = build_static_site(
        args.out_dir,
        demo_dirs=demo_dirs,
        default_scene_id=args.default_scene,
        submit_url=args.submit_url,
        submit_label=args.submit_label,
        include_video=not args.no_video,
        include_photos=args.include_photos,
        video_max_mb=args.video_max_mb if args.video_max_mb > 0 else None,
        clean=True,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["large_file_warnings"]:
        print("\n[Warning] Files >= 50 MB (GitHub recommends < 50 MB, rejects >= 100 MB):")
        for w in summary["large_file_warnings"]:
            print(f"  - {w}")
    print(
        f"\n[Done] Static GitHub Pages site built at {summary['out_dir']} "
        f"(total {summary['total_size_mb']} MB, {len(summary['scenes'])} built-in demos)."
    )


if __name__ == "__main__":
    main()
