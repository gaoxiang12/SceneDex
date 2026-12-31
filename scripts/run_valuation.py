#!/usr/bin/env python3
"""Stage 3.5 CLI: Offline 3D-grounded indoor asset valuation using local Qwen4 / Qwen-VL."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import time
from pathlib import Path

from scenedex.pipeline.stage3_profiler import DEFAULT_QWEN4_MODEL_DIR, DEFAULT_QWEN4_MODEL_NAME, LocalQwen4Server
from scenedex.pipeline.stage3_5_valuation import (
    OpenAIVLMObjectValuator,
    auto_discover_stage4_dir,
    build_scene_context_line,
    collect_valuation_images,
    derive_retail_size_spec,
    is_architectural_fixture,
    make_fixture_price_estimate,
    render_valuation_html,
    summarize_scene_valuation,
)
from scenedex.schema import PriceEstimate, SceneMap


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.5 offline indoor asset valuation with local VLM.")
    parser.add_argument(
        "--map-dir",
        type=Path,
        required=True,
        help="Path to SceneDex scene_map directory (or scene_graph.json).",
    )
    parser.add_argument(
        "--stage4-dir",
        type=Path,
        default=None,
        help="Optional Stage 4 directory containing inputs/<iid>/views_bundle.json (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for valuation_report.json, HTML dashboard, and per-object JSONs.",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default="",
        help="Optional standing OpenAI-compatible vLLM/SGLang API base URL (auto-launched via .venv-qwen4 if omitted).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_QWEN4_MODEL_DIR,
        help="Local Qwen4 checkpoint directory used when auto-launching local vLLM.",
    )
    parser.add_argument(
        "--api-model",
        type=str,
        default=DEFAULT_QWEN4_MODEL_NAME,
        help="Served model name at --api-base.",
    )
    parser.add_argument(
        "--currency",
        type=str,
        default="CNY",
        help="Target retail currency basis (default: CNY).",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="low",
        choices=["off", "low", "high"],
        help="Qwen4 reasoning effort (default: low for calibrated pricing math).",
    )
    parser.add_argument(
        "--max-crops",
        type=int,
        default=2,
        help="Maximum close-up crops attached per object alongside context view.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent HTTP workers against local vLLM server.",
    )
    parser.add_argument(
        "--only-ids",
        type=str,
        default="",
        help="Optional comma-separated instance IDs to appraise.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run valuation even if cached per-object JSON already exists.",
    )
    parser.add_argument(
        "--update-map",
        action="store_true",
        help="Write price_estimate & valuation_summary back into the source scene_graph.json.",
    )
    args = parser.parse_args()

    map_dir = args.map_dir.parent if args.map_dir.is_file() else args.map_dir
    scene_map = SceneMap.load(map_dir)

    stage4_dir = args.stage4_dir if args.stage4_dir is not None else auto_discover_stage4_dir(map_dir)
    out_dir = args.out_dir if args.out_dir is not None else (map_dir.parent / "valuation")
    per_obj_dir = out_dir / "objects"
    thumbs_dir = out_dir / "thumbs"
    per_obj_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    scene_context = build_scene_context_line(scene_map)
    only_set = {s.strip() for s in args.only_ids.split(",") if s.strip()}
    targets = [o for o in scene_map.objects if not only_set or o.instance_id in only_set]

    thumb_rel_map: dict[str, str] = {}
    t_start = time.perf_counter()

    with LocalQwen4Server(
        api_base=args.api_base,
        api_model=args.api_model,
        model_dir=args.model_dir,
        log_path=out_dir / "qwen4_vllm.log",
    ) as (resolved_api_base, resolved_model):
        valuator = OpenAIVLMObjectValuator(
            resolved_api_base,
            resolved_model,
            reasoning_effort=args.reasoning_effort,
        )
        print(
            f"[valuation] Scene={scene_map.scene_id} | objects={len(targets)}/{len(scene_map.objects)} | "
            f"model={resolved_model} ({args.reasoning_effort}) | currency={args.currency} | "
            f"stage4_dir={stage4_dir}",
            flush=True,
        )

        def _process_one(idx: int, obj) -> tuple[str, PriceEstimate]:
            t0 = time.perf_counter()
            iid = obj.instance_id
            cache_p = per_obj_dir / f"{iid}.json"

            imgs, thumb_src = collect_valuation_images(obj, map_dir, stage4_dir=stage4_dir, max_crops=args.max_crops)
            if thumb_src is not None and thumb_src.is_file():
                dst = thumbs_dir / f"{iid}.jpg"
                if not dst.is_file():
                    shutil.copyfile(thumb_src, dst)
                thumb_rel_map[iid] = f"thumbs/{iid}.jpg"
            elif imgs:
                dst = thumbs_dir / f"{iid}.jpg"
                if not dst.is_file():
                    imgs[-1].convert("RGB").save(dst, quality=90)
                thumb_rel_map[iid] = f"thumbs/{iid}.jpg"

            if not args.force and cache_p.is_file():
                cached = json.loads(cache_p.read_text(encoding="utf-8"))
                pe = PriceEstimate.model_validate(cached["price_estimate"])
                if pe.replacement_median is not None or pe.pricing_tier == "non_retail_fixture":
                    return iid, pe

            if is_architectural_fixture(obj):
                pe = make_fixture_price_estimate(obj, currency=args.currency)
                cache_p.write_text(
                    json.dumps(
                        {
                            "instance_id": iid,
                            "price_estimate": pe.model_dump(mode="json"),
                            "elapsed_s": 0.0,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(f"[valuation] ({idx+1}/{len(targets)}) {iid}: [fixture fast-path]", flush=True)
                return iid, pe

            pe, parsed, raw_out = valuator.estimate_object(
                obj,
                imgs,
                scene_context,
                currency=args.currency,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            cache_p.write_text(
                json.dumps(
                    {
                        "instance_id": iid,
                        "size_spec": derive_retail_size_spec(obj),
                        "num_images": len(imgs),
                        "price_estimate": pe.model_dump(mode="json"),
                        "parsed_raw": parsed,
                        "raw_output": raw_out,
                        "elapsed_s": elapsed,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            zh = str((obj.extra or {}).get("name_zh") or obj.profile.fine_grained_name)
            print(
                f"[valuation] ({idx+1}/{len(targets)}) {iid} ({zh}): "
                f"{pe.currency} {pe.replacement_low}-{pe.replacement_high} (med={pe.replacement_median}) | "
                f"tier={pe.pricing_tier} cls={pe.asset_class} brand={pe.brand_verified} conf={pe.confidence} ({elapsed:.1f}s)",
                flush=True,
            )
            return iid, pe

        results: dict[str, PriceEstimate] = {}
        if args.workers > 1 and len(targets) > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_process_one, k, obj) for k, obj in enumerate(targets)]
                for fut in as_completed(futs):
                    iid, pe = fut.result()
                    results[iid] = pe
        else:
            for k, obj in enumerate(targets):
                iid, pe = _process_one(k, obj)
                results[iid] = pe

        summary_model = resolved_model

    for obj in scene_map.objects:
        if obj.instance_id in results:
            obj.profile.price_estimate = results[obj.instance_id]

    summary = summarize_scene_valuation(
        scene_map,
        currency=args.currency,
        mode="offline_vlm",
        model_name=summary_model,
    )
    scene_map.metadata = dict(scene_map.metadata or {})
    scene_map.metadata["valuation_summary"] = summary

    # Always write standalone report + copy of SceneMap inside out_dir
    report_json = {
        "summary": summary,
        "objects": [
            {
                "instance_id": o.instance_id,
                "category": o.profile.category,
                "fine_grained_name": o.profile.fine_grained_name,
                "name_zh": (o.extra or {}).get("name_zh"),
                "brand_stage3": o.profile.brand,
                "ocr_text": o.profile.ocr_text,
                "mobility": o.mobility,
                "price_estimate": o.profile.price_estimate.model_dump(mode="json") if o.profile.price_estimate else None,
            }
            for o in scene_map.objects
        ],
    }
    report_path = out_dir / "valuation_report.json"
    report_path.write_text(json.dumps(report_json, indent=2, ensure_ascii=False), encoding="utf-8")

    valued_map_copy = out_dir / "valued_scene_graph.json"
    valued_map_copy.write_text(
        json.dumps(scene_map.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    # Round-trip validate copy
    SceneMap.load(valued_map_copy)

    if args.update_map:
        scene_map.save(map_dir)
        SceneMap.load(map_dir)

    html_path = render_valuation_html(scene_map, summary, out_dir, thumb_rel_map)

    rep = summary["movable_replacement_total"]
    res = summary["movable_resale_total"]
    cnt = summary["counts"]
    print(
        f"\n[valuation done in {time.perf_counter() - t_start:.1f}s] Scene {scene_map.scene_id}\n"
        f"  Movable assets: {cnt['valued_movable_assets']} (brand-grounded: {cnt['brand_grounded_assets']}) | "
        f"Fixtures: {cnt['non_retail_fixtures']} | Packaging/Negligible: {cnt['packaging_or_negligible']}\n"
        f"  Replacement total ({args.currency}): {rep['low']:,.0f} – {rep['high']:,.0f} (median {rep['median']:,.0f})\n"
        f"  Resale total ({args.currency}):      {res['low']:,.0f} – {res['high']:,.0f}\n"
        f"  Report JSON: {report_path}\n"
        f"  Report HTML: {html_path}\n"
        f"  Source map updated: {args.update_map}",
        flush=True,
    )


if __name__ == "__main__":
    main()
