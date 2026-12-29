#!/usr/bin/env python3
"""Unified SceneDex High-Quality Pipeline CLI (Phone Video / ARKitScenes / TUM RGB-D).

Runs the single canonical SceneDex pipeline for every input source (NO fast mode, NO TSDF mesh):
  Stage 1 (Adapter) -> Stage 2 (SAM 3 + DINOv3) -> Stage 4 (Hunyuan3D-2.1 + Metric6D +
  SigLIP 2 5-Gate QA + Per-Object HD UV Textures) -> Stage 3 (Qwen-VL) ->
  Stage 5 (SpatialLM 1.1 Architectural Shell + Built-in Fixtures + HD GLB + CAD Blueprint).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from scenedex.pipeline.unified_pipeline import UnifiedPipelineConfig, run_unified_pipeline


def _write_progress(progress_file: Path | None, stage: str, pct: int, message: str) -> None:
    if progress_file is None:
        return
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = progress_file.with_suffix(".tmp.json")
    tmp.write_text(
        json.dumps(
            {
                "stage": stage,
                "progress": int(pct),
                "message": message,
                "updated_at": time.time(),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.replace(tmp, progress_file)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input video file (for phone_video) or scene directory (for arkitscenes / tum_rgbd).",
    )
    parser.add_argument(
        "--input-type",
        choices=["phone_video", "arkitscenes", "tum_rgbd"],
        default=None,
        help="Input source type (auto-detected if omitted: file -> phone_video, dir -> arkitscenes).",
    )
    parser.add_argument("--scene-id", type=str, required=True, help="Unique scene ID (outputs to result/stage5_<scene_id>).")
    parser.add_argument("--title", type=str, default="", help="Human-friendly scene title.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output stage5 dir (default: result/stage5_<scene_id>).")
    parser.add_argument("--work-dir", type=Path, default=None, help="Intermediate working directory.")
    parser.add_argument("--progress-file", type=Path, default=None, help="Optional JSON file for live stage/progress updates.")
    parser.add_argument("--scene-type", choices=["indoor", "tabletop", "retail"], default="indoor")
    parser.add_argument("--extra-prompts", nargs="*", default=None, help="Optional additional open-vocab prompts.")
    parser.add_argument("--max-keyframes", type=int, default=None, help="Default 48 for phone_video, 110 for RGB-D datasets.")
    parser.add_argument("--da3-res", type=int, default=504)
    parser.add_argument("--score-thresh", type=float, default=0.30)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--geo-radius", type=float, default=0.075)
    parser.add_argument("--max-stage4-objects", type=int, default=None, help="Optional cap on Stage 4 objects (default: ALL).")
    parser.add_argument("--qa-min-iou", type=float, default=0.48)
    parser.add_argument("--qa-min-iou-large", type=float, default=0.38)
    parser.add_argument("--hd-uv-max-views", type=int, default=6)
    parser.add_argument("--hd-uv-tile-size", type=int, default=448)
    parser.add_argument("--vlm-model-dir", type=Path, default=Path("playground/Pretrained/Qwen3.5-9B"))
    parser.add_argument("--api-base", type=str, default="", help="Optional local OpenAI-compatible vLLM/SGLang API URL.")
    parser.add_argument("--api-model", type=str, default="")
    parser.add_argument("--threept-python", type=str, default="", help="Optional path to ../3pt Metric6D python interpreter.")
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument("--force-spatiallm", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    input_type = args.input_type or ("phone_video" if args.input.is_file() else "arkitscenes")
    default_kf = 48 if input_type == "phone_video" else 110
    out_dir = args.out_dir or (Path("result") / f"stage5_{args.scene_id}")

    cfg = UnifiedPipelineConfig(
        scene_id=args.scene_id,
        title=args.title or args.scene_id,
        input_type=input_type,
        scene_type=args.scene_type,
        extra_prompts=tuple(args.extra_prompts or ()),
        device=args.device,
        max_keyframes=args.max_keyframes if args.max_keyframes is not None else default_kf,
        da3_process_res=args.da3_res,
        sam3_score_thresh=args.score_thresh,
        min_views=args.min_views,
        geo_radius=args.geo_radius,
        max_stage4_objects=args.max_stage4_objects,
        qa_min_iou=args.qa_min_iou,
        qa_min_iou_large=args.qa_min_iou_large,
        hd_uv_max_views=args.hd_uv_max_views,
        hd_uv_tile_size=args.hd_uv_tile_size,
        vlm_model_dir=args.vlm_model_dir,
        vlm_api_base=args.api_base,
        vlm_api_model=args.api_model,
        threept_python=args.threept_python,
        skip_vlm=args.skip_vlm,
        force_spatiallm=args.force_spatiallm,
    )

    res = run_unified_pipeline(
        input_path=args.input,
        out_stage5_dir=out_dir,
        cfg=cfg,
        work_dir=args.work_dir,
        progress_cb=lambda st, pct, msg: _write_progress(args.progress_file, st, pct, msg),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
