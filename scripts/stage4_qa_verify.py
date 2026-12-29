#!/usr/bin/env python3
"""Principled 5-gate automated QA verifier for Stage 4 reconstructed & localized 3D objects.

Delegates directly to `scenedex.pipeline.stage4_pipeline.run_stage4_qa_verify` so ARKitScenes,
TUM RGB-D, and smartphone videos share the exact same QA gates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.pipeline.stage4_pipeline import run_stage4_qa_verify


def main() -> None:
    parser = argparse.ArgumentParser(description="5-gate QA verification for Stage 4 3D objects.")
    parser.add_argument("--stage2-map", type=Path, default=Path("result/stage2_42446540_vga"))
    parser.add_argument("--stage4-dir", type=Path, default=Path("result/stage4_42446540"))
    parser.add_argument("--siglip-dir", type=Path, default=Path("playground/Pretrained/siglip2-so400m-patch16-naflex"))
    parser.add_argument("--min-siglip-margin", type=float, default=1.2)
    parser.add_argument("--min-siglip-pos", type=float, default=0.015)
    parser.add_argument("--min-area-px", type=int, default=2200)
    parser.add_argument("--min-bbox-side-px", type=int, default=36)
    parser.add_argument("--min-iou", type=float, default=0.52)
    parser.add_argument("--min-iou-large", type=float, default=0.40)
    parser.add_argument("--max-drift-m", type=float, default=0.25)
    parser.add_argument("--max-drift-frac", type=float, default=0.24)
    parser.add_argument("--max-height-stretch", type=float, default=2.6)
    args = parser.parse_args()

    report = run_stage4_qa_verify(
        stage2_map_dir=args.stage2_map,
        stage4_dir=args.stage4_dir,
        siglip_dir=args.siglip_dir,
        min_siglip_margin=args.min_siglip_margin,
        min_siglip_pos=args.min_siglip_pos,
        min_area_px=args.min_area_px,
        min_bbox_side_px=args.min_bbox_side_px,
        min_iou=args.min_iou,
        min_iou_large=args.min_iou_large,
        max_drift_m=args.max_drift_m,
        max_drift_frac=args.max_drift_frac,
        max_height_stretch=args.max_height_stretch,
    )

    accepted = report["accepted"]
    rejected = report["rejected"]
    print(f"=== STAGE 4 QA VERIFICATION: {len(accepted)} ACCEPTED / {len(rejected)} REJECTED (of {report['total_candidates']}) ===")
    print("--- ACCEPTED ---")
    for r in accepted:
        print(
            f"  [PASS] {r['instance_id']:24s} IoU={r['mv_iou']:.3f} margin={r['siglip_margin']:+5.1f} "
            f"pos={r['siglip_pos_prob']:.2f} dt={r['dt_from_s2_m']:.2f}m ext={r['extents_m']}"
        )
    print("--- REJECTED ---")
    for r in rejected:
        print(
            f"  [DROP] {r['instance_id']:24s} IoU={r['mv_iou']:.3f} margin={r['siglip_margin']:+5.1f} "
            f"dt={r['dt_from_s2_m']:.2f}m reasons={', '.join(r['reject_reasons'])}"
        )


if __name__ == "__main__":
    main()
