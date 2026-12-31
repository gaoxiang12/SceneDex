#!/usr/bin/env python3
"""Run Stage 3 fine-grained multimodal semantic profiling across verified 3D objects (multi-GPU sharded)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import html
import json
import os
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scenedex.pipeline.stage3_profiler import (
    DEFAULT_QWEN4_MODEL_DIR,
    DEFAULT_QWEN4_MODEL_NAME,
    LocalQwen4Server,
    OpenAIVLMObjectProfiler,
    QwenVLObjectProfiler,
    apply_profile_update,
    build_object_visual_prompt_images,
    compute_spatial_neighbors,
    discover_qwen4_vllm_bin,
    obb_world_wdh_cm,
)
from scenedex.schema import SceneMap


def _load_font(size: int):
    candidates: list[Path] = [
        Path.home() / ".local/share/fonts/NotoSansSC-Regular.ttf",
        Path.home() / ".local/share/fonts/NotoSansCJK-Regular.ttc",
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ]
    try:
        out = subprocess.check_output(
            ["fc-list", ":lang=zh", "file"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for line in out.splitlines():
            fp = line.split(":", 1)[0].strip()
            if fp:
                candidates.append(Path(fp))
    except Exception:
        pass
    candidates.append(Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _trim(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _wrap_text(text: str, max_chars: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def render_stage3_catalog_and_sheets(
    scene_map: SceneMap,
    stage4_dir: Path,
    out_dir: Path,
) -> tuple[Path, list[Path]]:
    """Generate a rich interactive HTML object catalog + visual PNG summary cards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    in_root = stage4_dir / "inputs"

    # 1. Interactive dark-mode HTML catalog (self-contained links to local crop images)
    cards_html: list[str] = []
    sheet_items: list[tuple[str, Path, dict]] = []

    for obj in scene_map.objects:
        iid = obj.instance_id
        p = obj.profile
        extra = obj.extra or {}
        name_zh = extra.get("name_zh", "")
        desc_zh = extra.get("description_zh", "")
        iou = extra.get("stage4_mv_mask_iou", 0.0)
        w_cm, d_cm, h_cm = obb_world_wdh_cm(obj)
        size_str = f"{w_cm:.0f} × {d_cm:.0f} × {h_cm:.0f} cm"

        # Save a clean visual thumbnail inside out_dir/thumbs/
        thumb_dir = out_dir / "thumbs"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        thumb_path = thumb_dir / f"{iid}.jpg"
        bundle_p = in_root / iid / "views_bundle.json"
        if bundle_p.is_file() and not thumb_path.is_file():
            imgs = build_object_visual_prompt_images(bundle_p, max_crops=1, crop_target_size=360)
            if len(imgs) >= 2:
                imgs[1].convert("RGB").save(thumb_path, quality=92)
            elif imgs:
                imgs[0].convert("RGB").save(thumb_path, quality=92)

        sheet_items.append((iid, thumb_path, {
            "fg": p.fine_grained_name,
            "zh": name_zh,
            "cat": p.category,
            "brand": p.brand,
            "ocr": p.ocr_text,
            "color": ", ".join(p.color),
            "mat": p.material or "",
            "state": p.state or "",
            "size": size_str,
            "iou": iou,
        }))

        badges = [f'<span class="badge cat">{html.escape(p.category)}</span>']
        badges.append(f'<span class="badge mob">{html.escape(obj.mobility)}</span>')
        if p.brand:
            badges.append(f'<span class="badge brand">Brand: {html.escape(p.brand)}</span>')
        if p.ocr_text:
            badges.append(f'<span class="badge ocr">OCR: {html.escape(" / ".join(p.ocr_text[:3]))}</span>')

        short_id = f"#{iid.split('_')[1]}" if iid.startswith("obj_") and len(iid.split("_")) >= 2 and iid.split("_")[1].isdigit() else iid
        display_id = f"{short_id} · {p.category}" if extra.get("category_overridden_from_sam3") else iid
        cards_html.append(f"""
        <div class="card" data-cat="{html.escape(p.category.lower())}" data-search="{html.escape((short_id + ' ' + p.category + ' ' + p.fine_grained_name + ' ' + name_zh + ' ' + (p.brand or '') + ' ' + ' '.join(p.ocr_text) + ' ' + (p.material or '') + ' ' + (p.description or '')).lower())}">
          <img src="thumbs/{iid}.jpg" alt="{html.escape(display_id)}" />
          <div class="body">
            <div class="id-row"><span class="iid" title="{html.escape(iid)}">{html.escape(display_id)}</span><span class="iou">IoU {iou:.2f} · {size_str}</span></div>
            <h3>{html.escape(p.fine_grained_name)}</h3>
            <div class="zh">{html.escape(name_zh)}</div>
            <div class="badges">{''.join(badges)}</div>
            <div class="kv"><b>Color:</b> {html.escape(', '.join(p.color) or '—')}</div>
            <div class="kv"><b>Material:</b> {html.escape(p.material or '—')}</div>
            <div class="kv"><b>Contents:</b> {html.escape(p.contents or '—')}</div>
            <div class="kv"><b>State:</b> {html.escape(p.state or '—')}</div>
            <div class="kv"><b>Size/Vol:</b> {html.escape(p.volume_estimate or size_str)}</div>
            <div class="kv"><b>Spatial:</b> {html.escape(p.spatial_relation or '—')}</div>
            <p class="desc">{html.escape(p.description or '')}</p>
            {f'<p class="desc zh-desc">{html.escape(desc_zh)}</p>' if desc_zh else ''}
          </div>
        </div>""")

    model_banner = html.escape(str((scene_map.metadata or {}).get("stage3_model", "Qwen-VL")))
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>SceneDex Stage 3+4 Verified 3D Object Catalog ({scene_map.scene_id})</title>
<style>
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0a0e18; color: #e8eef8; }}
  header {{ padding: 20px 28px; background: #101727; border-bottom: 1px solid #1f2b44; display: flex; flex-wrap: wrap; gap: 16px; align-items: center; justify-content: space-between; }}
  h1 {{ margin: 0; font-size: 20px; color: #67e8f9; }}
  input {{ background: #0b1120; border: 1px solid #2a3a5c; color: #fff; padding: 8px 14px; border-radius: 8px; width: 300px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 18px; padding: 24px 28px; }}
  .card {{ background: #121a2c; border: 1px solid #22304d; border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }}
  .card img {{ width: 100%; height: 210px; object-fit: contain; background: #080c14; border-bottom: 1px solid #1c2740; }}
  .body {{ padding: 14px 16px; }}
  .id-row {{ display: flex; justify-content: space-between; font-size: 12px; color: #94a3b8; margin-bottom: 4px; }}
  h3 {{ margin: 2px 0; font-size: 16px; color: #f8fafc; }}
  .zh {{ font-size: 13px; color: #38bdf8; margin-bottom: 8px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 99px; background: #1e293b; color: #cbd5e1; }}
  .badge.brand {{ background: #3b1d5e; color: #e9d5ff; }}
  .badge.ocr {{ background: #164e63; color: #a5f3fc; }}
  .badge.mob {{ background: #14532d; color: #bbf7d0; }}
  .kv {{ font-size: 12.5px; color: #cbd5e1; margin: 3px 0; line-height: 1.4; }}
  .kv b {{ color: #94a3b8; }}
  .desc {{ font-size: 12.5px; color: #94a3b8; margin: 8px 0 4px; line-height: 1.45; }}
  .zh-desc {{ color: #cbd5e1; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>SceneDex Stage 3 + Stage 4 · 细粒度 3D 物体实例地图（Scene {html.escape(scene_map.scene_id)}）</h1>
    <div style="font-size:13px;color:#94a3b8;margin-top:4px;">共 {len(scene_map.objects)} 个 QA 验收通过的完整 3D 物体实例 · {model_banner} 多视角细粒度语义 + Hunyuan3D-2.1 完整网格 + Metric6D 6DoF 位姿</div>
  </div>
  <input id="q" type="text" placeholder="搜索品牌 / OCR / 材质 / 名称..." oninput="filterCards()" />
</header>
<div class="grid" id="grid">{''.join(cards_html)}</div>
<script>
function filterCards() {{
  const v = document.getElementById('q').value.trim().toLowerCase();
  for (const el of document.querySelectorAll('.card')) {{
    el.style.display = (!v || el.dataset.search.includes(v)) ? '' : 'none';
  }}
}}
</script>
</body>
</html>"""
    html_path = out_dir / "stage3_object_catalog.html"
    html_path.write_text(html_doc, encoding="utf-8")

    # 2. Visual summary PNG cards (12 cards per sheet -> crisp inspection!)
    font_h = _load_font(15)
    font_s = _load_font(12)
    sheets: list[Path] = []
    per_sheet = 12
    cols = 3
    cw, ch = 500, 224
    for s_idx in range(0, len(sheet_items), per_sheet):
        chunk = sheet_items[s_idx : s_idx + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cw, rows * ch), (12, 16, 26))
        draw = ImageDraw.Draw(canvas)
        for k, (iid, tpath, info) in enumerate(chunk):
            r, c = divmod(k, cols)
            x0, y0 = c * cw, r * ch
            draw.rectangle([(x0 + 4, y0 + 4), (x0 + cw - 4, y0 + ch - 4)], fill=(18, 25, 40), outline=(42, 60, 92), width=2)
            if tpath.is_file():
                im = Image.open(tpath).convert("RGB")
                im.thumbnail((160, 194), Image.Resampling.LANCZOS)
                ix = x0 + 10 + (160 - im.width) // 2
                iy = y0 + 15 + (194 - im.height) // 2
                canvas.paste(im, (ix, iy))
            tx = x0 + 180
            ty = y0 + 12
            draw.text((tx, ty), f"{iid.replace('obj_', '#')}  ({info['size']})", font=font_s, fill=(130, 175, 220))
            ty += 18
            for line in _wrap_text(info["fg"], 31)[:2]:
                draw.text((tx, ty), line, font=font_h, fill=(245, 250, 255))
                ty += 20
            if info["zh"]:
                draw.text((tx, ty), _trim(info["zh"], 20), font=font_s, fill=(80, 220, 255))
                ty += 19
            if info["brand"]:
                draw.text((tx, ty), f"Brand: {_trim(info['brand'], 26)}", font=font_s, fill=(230, 175, 255))
                ty += 17
            if info["ocr"]:
                draw.text((tx, ty), f"OCR: {_trim(' / '.join(info['ocr']), 28)}", font=font_s, fill=(120, 245, 210))
                ty += 17
            for lbl, val in (("Color", info["color"]), ("Mat", info["mat"]), ("State", info["state"])):
                if val and ty < y0 + ch - 20:
                    draw.text((tx, ty), f"{lbl}: {_trim(val, 32)}", font=font_s, fill=(195, 208, 228))
                    ty += 17
        sp = out_dir / f"stage3_summary_sheet_{s_idx // per_sheet + 1}.jpg"
        canvas.save(sp, quality=93)
        sheets.append(sp)

    return html_path, sheets


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 multimodal fine-grained object profiling.")
    parser.add_argument("--stage4-dir", type=Path, default=Path("result/stage4_42446540"))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_QWEN4_MODEL_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("result/stage4_42446540/stage3_profiles"))
    parser.add_argument("--api-base", type=str, default="", help="Optional standing local OpenAI-compatible vLLM/SGLang API base URL (auto-launched via .venv-qwen4 if omitted).")
    parser.add_argument("--api-model", type=str, default=DEFAULT_QWEN4_MODEL_NAME, help="Model name served by --api-base.")
    parser.add_argument("--reasoning-effort", type=str, default="off", choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP workers against Qwen4 vLLM API.")
    parser.add_argument("--device-map", type=str, default="", help="Optional HF device_map (e.g. 'auto' for large models).")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--only-ids", type=str, default="", help="Optional comma-separated instance IDs to profile.")
    parser.add_argument("--force", action="store_true", help="Re-run even if per-object JSON already exists.")
    parser.add_argument("--merge-only", action="store_true", help="Merge per-object Stage 3 JSONs into SceneMap & HTML catalog.")
    parser.add_argument("--no-update-map", action="store_true", help="With --merge-only, render catalog/sheets without overwriting scene_graph.json.")
    args = parser.parse_args()

    map_dir = args.stage4_dir / "scene_map"
    scene_map = SceneMap.load(map_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_obj_dir = args.out_dir / "objects"
    per_obj_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        n_ok = 0
        models_used: set[str] = set()
        for obj in scene_map.objects:
            jp = per_obj_dir / f"{obj.instance_id}.json"
            if jp.is_file():
                data = json.loads(jp.read_text())
                parsed = data.get("parsed", {})
                if parsed:
                    m_name = data.get("model", args.model_dir.name)
                    apply_profile_update(obj, parsed, m_name)
                    models_used.add(m_name)
                    n_ok += 1
        scene_map.metadata = dict(scene_map.metadata or {})
        scene_map.metadata["stage3_profiled_count"] = n_ok
        scene_map.metadata["stage3_total_count"] = len(scene_map.objects)
        if models_used:
            scene_map.metadata["stage3_model"] = ", ".join(sorted(models_used))
        if not args.no_update_map:
            scene_map.save(map_dir)
            SceneMap.load(map_dir)
        html_p, sheets = render_stage3_catalog_and_sheets(scene_map, args.stage4_dir, args.out_dir)
        print(
            f"[stage3 merge] Updated {n_ok}/{len(scene_map.objects)} objects "
            f"(map_updated={not args.no_update_map}) | HTML={html_p} | sheets={[s.name for s in sheets]}",
            flush=True,
        )
        return

    only_set = {s.strip() for s in args.only_ids.split(",") if s.strip()}
    todo = [
        obj for i, obj in enumerate(scene_map.objects)
        if (not only_set or obj.instance_id in only_set)
        and (only_set or i % args.num_shards == args.shard_idx)
        and (args.force or not (per_obj_dir / f"{obj.instance_id}.json").is_file())
    ]
    print(f"[stage3 shard {args.shard_idx}/{args.num_shards}] {len(todo)} objects to profile.", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    use_vllm_api = bool(
        args.api_base
        or os.environ.get("SCENEDEX_VLM_API_BASE", "").strip()
        or discover_qwen4_vllm_bin() is not None
    )
    server_ctx = (
        LocalQwen4Server(
            api_base=args.api_base,
            api_model=args.api_model,
            model_dir=args.model_dir,
            log_path=args.out_dir / "qwen4_vllm.log",
        )
        if use_vllm_api
        else nullcontext(("", ""))
    )

    with server_ctx as (resolved_api_base, resolved_model_name):
        if use_vllm_api:
            model_tag = resolved_model_name or args.api_model or DEFAULT_QWEN4_MODEL_NAME
            profiler: OpenAIVLMObjectProfiler | QwenVLObjectProfiler = OpenAIVLMObjectProfiler(
                resolved_api_base,
                model_tag,
                reasoning_effort=args.reasoning_effort,
            )
            print(
                f"[stage3 api] Connected to {resolved_api_base} model={model_tag} workers={args.workers}",
                flush=True,
            )
        else:
            profiler = QwenVLObjectProfiler(
                args.model_dir,
                device="cuda",
                device_map=args.device_map or None,
            )
            model_tag = args.model_dir.name
            print(
                f"[stage3 shard {args.shard_idx}] Loaded {model_tag} in {time.perf_counter() - t0:.1f}s.",
                flush=True,
            )

        in_root = args.stage4_dir / "inputs"

        def _run_one(idx: int, obj) -> None:
            t1 = time.perf_counter()
            bundle_p = in_root / obj.instance_id / "views_bundle.json"
            imgs = build_object_visual_prompt_images(bundle_p, max_crops=2)
            hints = compute_spatial_neighbors(scene_map, obj)
            parsed, raw_out = profiler.profile_object(obj, imgs, hints)
            out_p = per_obj_dir / f"{obj.instance_id}.json"
            out_p.write_text(
                json.dumps(
                    {
                        "instance_id": obj.instance_id,
                        "model": model_tag,
                        "spatial_hints": hints,
                        "parsed": parsed,
                        "raw_output": raw_out,
                        "elapsed_s": round(time.perf_counter() - t1, 2),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print(
                f"[stage3 shard {args.shard_idx}] ({idx+1}/{len(todo)}) {obj.instance_id}: "
                f"'{parsed.get('fine_grained_name', '?')}' / '{parsed.get('name_zh', '?')}' | "
                f"brand={parsed.get('brand')} ocr={parsed.get('ocr_text')} ({time.perf_counter() - t1:.1f}s)",
                flush=True,
            )

        if use_vllm_api and args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_run_one, k, obj) for k, obj in enumerate(todo)]
                for fut in as_completed(futs):
                    fut.result()
        else:
            for k, obj in enumerate(todo):
                _run_one(k, obj)


if __name__ == "__main__":
    main()
