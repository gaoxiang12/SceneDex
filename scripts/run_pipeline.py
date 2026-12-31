#!/usr/bin/env python3
"""Unified SceneDex High-Quality Linear Stage 1–6 Pipeline CLI (Phone Video / ARKitScenes / Redwood / TUM / Replica / MuSHRoom).

Runs the single canonical SceneDex pipeline for every input source (NO fast mode, NO TSDF mesh):
  Stage 1 (Geometry & SpatialLM Architectural Shell) ->
  Stage 2 (SAM 3 + DINOv3 Clustering & View Bundles) ->
  Stage 3 (Pre-Stage-4 Qwen4 Authoritative Identification, Support Recall & Spatial Reasoning) ->
  Stage 4 (Hybrid-A 3D Meshes + Metric6D + SigLIP 2 QA + Appearance Baking) ->
  Stage 5 (Scene Assembly, Built-in Fixtures, Blueprint/GLB & Asset Valuation) ->
  Stage 6 (3D Structural Self-Recognition & 3D Overlap QC).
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
        help="Input video file (phone_video), RGB image dir (image_dir / Mip-NeRF 360), or RGB-D scene dir (arkitscenes / mushroom / redwood / replica / tum_rgbd).",
    )
    parser.add_argument(
        "--input-type",
        choices=["phone_video", "image_dir", "arkitscenes", "mushroom", "redwood", "replica", "tum_rgbd"],
        default=None,
        help="Input source type (auto-detected if omitted: file -> phone_video, dir -> replica / redwood / mushroom / tum_rgbd / arkitscenes / image_dir).",
    )
    parser.add_argument("--scene-id", type=str, required=True, help="Unique scene ID (outputs to result/stage5_<scene_id>).")
    parser.add_argument("--title", type=str, default="", help="Human-friendly scene title.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output stage5 dir (default: result/stage5_<scene_id>).")
    parser.add_argument("--work-dir", type=Path, default=None, help="Intermediate working directory.")
    parser.add_argument("--progress-file", type=Path, default=None, help="Optional JSON file for live stage/progress updates.")
    parser.add_argument("--scene-type", choices=["indoor", "tabletop", "retail"], default="indoor")
    parser.add_argument("--rgb-stream", choices=["wide", "vga_wide", "lowres_wide"], default=None, help="ARKitScenes RGB stream (default: auto-detect preferring high-res wide).")
    parser.add_argument("--extra-prompts", nargs="*", default=None, help="Optional additional open-vocab prompts.")
    parser.add_argument("--max-keyframes", type=int, default=None, help="Optional cap on keyframes (default: None / adaptive unlimited for phone_video, None for RGB-D).")
    parser.add_argument("--keyframe-fps", type=float, default=1.2, help="Adaptive keyframe rate (fps) for long phone videos.")
    parser.add_argument("--submap-size", type=int, default=56, help="Frames per overlapping DA3 submap for long videos.")
    parser.add_argument("--submap-overlap", type=int, default=14, help="Overlapping frames between consecutive DA3 submaps.")
    parser.add_argument("--no-loop-closure", action="store_true", help="Disable Sim(3) loop closure on multi-submap videos.")
    parser.add_argument("--da3-res", type=int, default=504)
    parser.add_argument("--score-thresh", type=float, default=0.30)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--geo-radius", type=float, default=0.075)
    parser.add_argument("--max-stage4-objects", type=int, default=None, help="Optional cap on Stage 4 objects (default: ALL).")
    parser.add_argument(
        "--stage4-backend",
        choices=["hybrid_a", "omni_bbox", "triposg", "hunyuan21"],
        default="hybrid_a",
        help="Stage 4 3D mesh generator backend (default: hybrid_a = Hunyuan3D-Omni bbox + TripoSG fallback).",
    )
    parser.add_argument("--qa-min-iou", type=float, default=0.48)
    parser.add_argument("--qa-min-iou-large", type=float, default=0.38)
    parser.add_argument(
        "--object-texture-mode",
        choices=["solid", "hd_uv"],
        default="solid",
        help="Detected object shading mode: 'solid' (clean photo-matched uniform color, default) or 'hd_uv' (photo-projected UV atlas).",
    )
    parser.add_argument("--hd-uv-max-views", type=int, default=6)
    parser.add_argument("--hd-uv-tile-size", type=int, default=448)
    parser.add_argument("--vlm-model-dir", type=Path, default=Path("playground/Pretrained/Qwen4-35B-A3B-FP8"))
    parser.add_argument("--api-base", type=str, default="", help="Optional standing local OpenAI-compatible vLLM/SGLang API URL (auto-launched via .venv-qwen4 if omitted).")
    parser.add_argument("--api-model", type=str, default="Qwen4-35B-A3B-FP8")
    parser.add_argument("--threept-python", type=str, default="", help="Optional path to ../3pt Metric6D python interpreter.")
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument("--no-early-stage3", action="store_true", help="Disable pre-Stage-4 Qwen4 object identification (fallback to post-Stage-4 profiling).")
    parser.add_argument("--no-support-recall", action="store_true", help="Disable Stage 3 relation-guided targeted SAM 3 support recall.")
    parser.add_argument("--no-spatial-reasoning", action="store_true", help="Disable Stage 1 architectural shell + Stage 3 Qwen4 spatial reasoning.")
    parser.add_argument("--no-stage6-qc", action="store_true", help="Disable Stage 6 3D object structural common-sense & self-recognition QC.")
    parser.add_argument("--stage6-min-completeness", type=float, default=0.60, help="Minimum Stage 6 completeness score to pass (default: 0.60).")
    parser.add_argument("--stage6-dry-run", action="store_true", help="Run Stage 6 QC and save reports without filtering rejected objects out of the final scene.")
    parser.add_argument("--stage6-reasoning-effort", choices=["off", "low", "medium", "high"], default="off", help="Qwen4 reasoning effort for Stage 6 QC.")
    parser.add_argument("--no-stage6-overlap-check", action="store_true", help="Disable Stage 6b 3D object overlap/collision detection.")
    parser.add_argument("--force-spatiallm", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.input_type:
        input_type = args.input_type
    elif args.input.is_file():
        input_type = "phone_video"
    elif (args.input / "traj.txt").is_file() and (args.input / "results").is_dir():
        input_type = "replica"
    elif (
        (args.input / "depth").is_dir()
        and (any(args.input.glob("*.log")) or any(args.input.glob("*-traj.txt")))
        and any((args.input / d).is_dir() for d in ("image", "rgb", "color"))
    ):
        input_type = "redwood"
    elif (
        (args.input / "iphone").is_dir()
        or (args.input / "kinect").is_dir()
        or (args.input / "transformations_colmap.json").is_file()
        or (args.input / "transformations.json").is_file()
    ):
        input_type = "mushroom"
    elif (args.input / "rgb.txt").is_file() and (args.input / "depth.txt").is_file():
        input_type = "tum_rgbd"
    elif (
        (args.input / "images_2").is_dir()
        or ((args.input / "images").is_dir() and not (args.input / "depth").is_dir())
        or (
            not any((args.input / d).is_dir() for d in ("wide", "vga_wide", "lowres_wide", "lowres_depth"))
            and any(p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} for p in args.input.iterdir() if p.is_file())
        )
    ):
        input_type = "image_dir"
    else:
        input_type = "arkitscenes"
    max_kf = args.max_keyframes if (args.max_keyframes is not None and args.max_keyframes > 0) else None
    out_dir = args.out_dir or (Path("result") / f"stage5_{args.scene_id}")

    cfg = UnifiedPipelineConfig(
        scene_id=args.scene_id,
        title=args.title or args.scene_id,
        input_type=input_type,
        scene_type=args.scene_type,
        rgb_stream=args.rgb_stream,
        extra_prompts=tuple(args.extra_prompts or ()),
        device=args.device,
        max_keyframes=max_kf,
        keyframe_fps=args.keyframe_fps,
        da3_submap_size=args.submap_size,
        da3_submap_overlap=args.submap_overlap,
        enable_loop_closure=not args.no_loop_closure,
        da3_process_res=args.da3_res,
        sam3_score_thresh=args.score_thresh,
        min_views=args.min_views,
        geo_radius=args.geo_radius,
        max_stage4_objects=args.max_stage4_objects,
        stage4_backend=args.stage4_backend,
        qa_min_iou=args.qa_min_iou,
        qa_min_iou_large=args.qa_min_iou_large,
        object_texture_mode=args.object_texture_mode,
        hd_uv_max_views=args.hd_uv_max_views,
        hd_uv_tile_size=args.hd_uv_tile_size,
        vlm_model_dir=args.vlm_model_dir,
        vlm_api_base=args.api_base,
        vlm_api_model=args.api_model,
        threept_python=args.threept_python,
        skip_vlm=args.skip_vlm,
        enable_early_stage3=not args.no_early_stage3,
        enable_support_recall=not args.no_support_recall,
        enable_spatial_reasoning=not args.no_spatial_reasoning,
        enable_stage6_qc=not args.no_stage6_qc,
        stage6_min_completeness=args.stage6_min_completeness,
        stage6_apply_filter=not args.stage6_dry_run,
        stage6_reasoning_effort=args.stage6_reasoning_effort,
        stage6_enable_overlap_check=not args.no_stage6_overlap_check,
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
