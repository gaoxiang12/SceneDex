#!/usr/bin/env python3
"""Render clustered 3D OBBs and labels projected onto the native RGB video stream."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.datasets.tum_rgbd import TUMRGBDDataset
from scenedex.viz.ar_video import render_ar_overlay_video


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["arkitscenes", "tum_rgbd"],
        default="arkitscenes",
    )
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=Path("data/arkitscenes/Validation/42446540"),
    )
    parser.add_argument(
        "--map-dir",
        type=Path,
        default=Path("result/stage2_42446540"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output MP4 path (defaults to <map-dir>/ar_overlay_3d_boxes.mp4)",
    )
    parser.add_argument(
        "--style",
        default="contour",
        choices=["contour", "box", "both"],
        help="Overlay style: contour (clean 3D-projected edge highlight, default), box (3D OBB), or both",
    )
    parser.add_argument(
        "--rgb-stream",
        default=None,
        choices=["wide", "vga_wide", "lowres_wide"],
        help="Explicit ARKitScenes RGB stream (e.g., vga_wide for continuous 30 FPS video)",
    )
    parser.add_argument("--fps", type=float, default=None, help="Output video FPS (auto from timestamps if omitted)")
    parser.add_argument("--width", type=int, default=960, help="Output video width (px)")
    parser.add_argument("--max-dist", type=float, default=5.5, help="Max camera distance (m)")
    parser.add_argument("--occ-tol", type=float, default=0.22, help="Depth occlusion tolerance (m)")
    parser.add_argument("--fill-alpha", type=float, default=0.14, help="Interior highlight opacity for contour style")
    parser.add_argument(
        "--min-views",
        type=int,
        default=3,
        help="Only overlay instances observed in at least this many views (reduces clutter)",
    )
    args = parser.parse_args()

    t0 = time.time()
    dataset = (
        ARKitScenesDataset(
            args.scene_dir,
            rgb_stream=args.rgb_stream,
            require_depth=False,
        )
        if args.dataset == "arkitscenes"
        else TUMRGBDDataset(args.scene_dir)
    )
    if args.fps is not None:
        fps = args.fps
    elif len(dataset) >= 2:
        import numpy as np
        dts = np.diff([f.timestamp for f in dataset.frames])
        med_dt = float(np.median(dts[dts > 1e-4])) if np.any(dts > 1e-4) else 1.0 / 30.0
        fps = float(np.clip(round(1.0 / med_dt), 6.0, 60.0))
    else:
        fps = 30.0

    suffix = f"_{args.rgb_stream}" if args.rgb_stream else ""
    style_tag = "edges" if args.style == "contour" else args.style
    out_mp4 = args.output or (args.map_dir / f"ar_overlay_{style_tag}{suffix}.mp4")
    kf_dir = args.map_dir / f"ar_keyframes_{style_tag}{suffix}"

    print(
        f"Rendering {len(dataset)} frames ({dataset.frames[0].intrinsics.width}x{dataset.frames[0].intrinsics.height} -> "
        f"width={args.width}, style={args.style}) at {fps:.1f} FPS -> {out_mp4}"
    )

    render_ar_overlay_video(
        dataset=dataset,
        map_dir=args.map_dir,
        output_mp4=out_mp4,
        style=args.style,
        fps=fps,
        output_width=args.width,
        max_dist_m=args.max_dist,
        occ_tol_m=args.occ_tol,
        min_views_display=args.min_views,
        fill_alpha=args.fill_alpha,
        save_keyframes_dir=kf_dir,
        num_preview_frames=6,
    )
    sz_mb = out_mp4.stat().st_size / 1e6
    print(f"Rendered AR 3D overlay video -> {out_mp4} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s")
    print(f"Sample annotated keyframes saved to -> {kf_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
