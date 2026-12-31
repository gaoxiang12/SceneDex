#!/usr/bin/env python3
"""Standalone Stage 6 CLI: 3D Object Structural Common-Sense & Model Self-Recognition QC.

Inspects one or more existing Stage 5 scene directories (`result/stage5_<scene_id>`), sharing
a single warm Qwen4-35B-A3B-FP8 vLLM instance across all target scenes.

Examples:
  # Audit-only dry run on 42444866 and 42446527 without modifying outputs
  .venv/bin/python scripts/run_stage6.py result/stage5_42444866 result/stage5_42446527 --dry-run

  # Run full Stage 6 QC, filter incomplete 3D objects, and rebuild GLB / blueprint / overview / valuation
  .venv/bin/python scripts/run_stage6.py result/stage5_42444866 result/stage5_42446527
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from scenedex.pipeline.stage3_profiler import DEFAULT_QWEN4_MODEL_DIR, DEFAULT_QWEN4_MODEL_NAME
from scenedex.pipeline.stage6_qc import Stage6QCConfig, run_stage6_qc_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene_dirs",
        type=Path,
        nargs="+",
        help="One or more Stage 5 scene directories (e.g. result/stage5_42444866 result/stage5_42446527).",
    )
    parser.add_argument("--api-base", type=str, default="", help="Optional standing OpenAI-compatible Qwen4 vLLM API URL.")
    parser.add_argument("--api-model", type=str, default=DEFAULT_QWEN4_MODEL_NAME)
    parser.add_argument("--vlm-model-dir", type=Path, default=DEFAULT_QWEN4_MODEL_DIR)
    parser.add_argument("--skip-vlm", action="store_true", help="Skip Qwen4 VLM and fall back to SigLIP2 + geometric checks.")
    parser.add_argument("--reasoning-effort", choices=["off", "low", "medium", "high"], default="off")
    parser.add_argument("--min-completeness", type=float, default=0.60)
    parser.add_argument("--dry-run", action="store_true", help="Generate Stage 6 QC reports and summary sheets without mutating scene_graph.json or GLB.")
    parser.add_argument("--no-rebuild-outputs", action="store_true", help="Update scene_graph.json without rebuilding GLB/blueprint/overview.")
    parser.add_argument("--skip-fixtures", action="store_true", help="Bypass inspection on Stage 5 parametric architectural fixtures.")
    parser.add_argument("--no-overlap-check", action="store_true", help="Disable Stage 6b 3D object overlap/collision detection.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    valid_dirs: list[Path] = []
    for sd in args.scene_dirs:
        p = sd.resolve()
        if not (p / "scene_map" / "scene_graph.json").is_file():
            print(f"[run_stage6] Skipping {sd}: missing scene_map/scene_graph.json", file=sys.stderr)
            continue
        valid_dirs.append(p)
    if not valid_dirs:
        print("[run_stage6] No valid Stage 5 scene directories provided.", file=sys.stderr)
        return 1

    cfg = Stage6QCConfig(
        vlm_model_dir=args.vlm_model_dir,
        vlm_api_base=args.api_base,
        vlm_api_model=args.api_model,
        skip_vlm=args.skip_vlm,
        reasoning_effort=args.reasoning_effort,
        min_completeness_score=args.min_completeness,
        apply_filter=not args.dry_run,
        rebuild_stage5_outputs=not args.no_rebuild_outputs,
        inspect_fixtures=not args.skip_fixtures,
        enable_overlap_check=not args.no_overlap_check,
        device=args.device,
        max_workers=args.max_workers,
    )
    reports = run_stage6_qc_batch(valid_dirs, cfg)
    summary = [
        {
            "scene_id": r["scene_id"],
            "total_inspected": r["total_inspected"],
            "passed_count": r["passed_count"],
            "rejected_count": r["rejected_count"],
            "overlap_rejected_count": r.get("overlap_rejected_count", 0),
            "rejected_ids": r["rejected_ids"],
            "overlap_rejected_ids": r.get("overlap_rejected_ids", []),
            "rebuilt_stage5_outputs": r["rebuilt_stage5_outputs"],
            "elapsed_s": r["elapsed_s"],
        }
        for r in reports
    ]
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
