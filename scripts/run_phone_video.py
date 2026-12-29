#!/usr/bin/env python3
"""Run the unified SceneDex high-quality reconstruction pipeline on a smartphone video.

Delegates directly to `scenedex.pipeline.unified_pipeline.run_unified_pipeline` (same Stage 2 ->
Stage 4 Hunyuan3D+Metric6D+5-gate QA+HD UV -> Stage 3 Qwen -> Stage 5 SpatialLM pipeline as ARKitScenes;
no fast mode, no TSDF mesh).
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
    parser.add_argument("--video", type=Path, required=True, help="Input smartphone MP4/MOV/WebM video")
    parser.add_argument("--scene-id", type=str, required=True, help="Unique scene ID (outputs to result/stage5_<scene_id>)")
    parser.add_argument("--title", type=str, default="", help="Human-friendly scene title")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output stage5 dir (default: result/stage5_<scene_id>)")
    parser.add_argument("--work-dir", type=Path, default=None, help="Intermediate working directory")
    parser.add_argument("--progress-file", type=Path, default=None, help="Optional JSON file for live stage/progress updates")
    parser.add_argument("--scene-type", choices=["indoor", "tabletop", "retail"], default="indoor")
    parser.add_argument("--mode", choices=["fast", "quality", "unified"], default="unified", help="Legacy compatibility flag (always runs unified high-quality pipeline)")
    parser.add_argument("--extra-prompts", nargs="*", default=None, help="Optional additional open-vocab prompts")
    parser.add_argument("--max-keyframes", type=int, default=48)
    parser.add_argument("--da3-res", type=int, default=504)
    parser.add_argument("--score-thresh", type=float, default=0.30)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--geo-radius", type=float, default=0.075)
    parser.add_argument("--max-stage4-objects", type=int, default=None, help="Optional cap on Stage 4 objects (default: ALL)")
    parser.add_argument("--qa-min-iou", type=float, default=0.48)
    parser.add_argument("--qa-min-iou-large", type=float, default=0.38)
    parser.add_argument("--hd-uv-max-views", type=int, default=6)
    parser.add_argument("--hd-uv-tile-size", type=int, default=448)
    parser.add_argument("--vlm-model-dir", type=Path, default=Path("playground/Pretrained/Qwen3.5-9B"))
    parser.add_argument("--api-base", type=str, default="", help="Optional local OpenAI-compatible vLLM/SGLang API URL")
    parser.add_argument("--api-model", type=str, default="")
    parser.add_argument("--threept-python", type=str, default="", help="Optional path to ../3pt Metric6D python interpreter")
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument("--force-spatiallm", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = args.out_dir or (Path("result") / f"stage5_{args.scene_id}")
    cfg = UnifiedPipelineConfig(
        scene_id=args.scene_id,
        title=args.title or args.scene_id,
        input_type="phone_video",
        scene_type=args.scene_type,
        extra_prompts=tuple(args.extra_prompts or ()),
        device=args.device,
        max_keyframes=args.max_keyframes,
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
        input_path=args.video,
        out_stage5_dir=out_dir,
        cfg=cfg,
        work_dir=args.work_dir,
        progress_cb=lambda st, pct, msg: _write_progress(args.progress_file, st, pct, msg),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
