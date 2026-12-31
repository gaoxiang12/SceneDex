#!/usr/bin/env python3
"""Stage 3 retail multimodal semantic profiling with Qwen4-35B-A3B-FP8 across reconstructed 3D snack shelves/racks.

Supports both retail scenes:
  - White 4-row wooden compartment shelf + Bay D cup noodles (`result/shelf_6dof_20261228_155447`)
  - 5-tier wire-basket rolling snack rack (`result/shelf_6dof_20261228_155426`)

Pipeline:
  1. Curates 1 shelf-context image (cyan target brackets) + up to 3 sharpest, unclipped, diverse
     high-resolution close-up views per SKU (covering both Hunyuan3D bins and cup noodle SKUs).
  2. Runs Qwen4-35B-A3B-FP8 (auto-managed local vLLM or external OpenAI-compatible API) with strict
     anti-hallucination OCR & retail schema prompting.
  3. Merges verified SKU descriptions onto all posed 3D instances with per-instance 3D spatial context,
     updates `shelf_poses_6dof.json`, exports a schema-validated SceneDex `scene_map/scene_graph.json`,
     and renders an interactive dark-mode HTML retail catalog + visual summary QA sheets.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import io
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from scenedex.pipeline.stage3_profiler import (
    DEFAULT_QWEN4_MODEL_DIR,
    DEFAULT_QWEN4_MODEL_NAME,
    LocalQwen4Server,
    parse_vlm_json,
)
from scenedex.schema import CameraPoseRecord, OBB3D, ObjectInstance, ObjectProfile, SceneMap

RETAIL_STAGE3_SYSTEM_PROMPT = """You are a meticulous retail merchandising, Chinese/English packaging OCR, and 3D product recognition expert for a semantic SLAM system.
You are given multiple real camera images of ONE retail snack/beverage SKU on a shelf or wire-basket rack:
- Image 1 shows the product in shelf/rack context (target instance highlighted by thin cyan corner brackets).
- Images 2-4 are upscaled close-up crops from the clearest, sharpest camera views of instances of this exact SKU.
You are also given its calibrated 3D physical dimensions (mm), shelf/tier location, and 3D inventory count.

Return ONLY a single valid JSON object (no markdown fences, no commentary) with EXACTLY these keys:
{
  "fine_grained_name": "concise specific English retail product name grounded strictly in what is visible in the pixels (3-8 words, e.g. 'Blue-Bag Sea Salt Potato Chips', 'Green Bottled Iced Lemon Tea')",
  "name_zh": "精准自然的中文商品名称（仅使用图像中清晰可读的品名/品牌/口味文字；若文字模糊不可辨，仅按客观品类与包装配色命名，如 '蓝色袋装膨化薯片'、'绿色瓶装茶饮'）",
  "category": "concise English retail subcategory (e.g. 'instant cup noodles', 'puffed chips pouch', 'rice cracker pack', 'cake or pastry pack', 'seasoned gluten snack', 'meat or tofu jerky pouch', 'sausage stick', 'biscuit or wafer pack', 'mini wrapped snack', 'bottled beverage')",
  "category_zh": "简洁中文零售品类（如 '桶装速食面'、'膨化零食袋'、'米饼/米果'、'糕点/蛋糕'、'调味豆制品/面筋'、'肉脯/卤味'、'肉肠/条状零食'、'饼干/威化'、'独立小包装零食'、'瓶装饮料'）",
  "brand": "exact brand name ONLY if EVERY character is clearly legible in the image pixels; otherwise null",
  "flavor": "specific flavor/variant ONLY if clearly readable in the pixels (Chinese / English); otherwise null",
  "packaging_type": "exact packaging format in English (e.g. 'pillow foil pouch', 'stand-up zipper pouch', 'paper cup bucket', 'clear flow-wrap mini pack', 'slim stick pouch', 'small PET bottle')",
  "packaging_type_zh": "中文包装形式（如 '充气铝箔枕式袋'、'立式自封袋'、'纸桶装'、'透明独立小包装'、'细长条状小袋'、'小号PET塑料瓶'）",
  "net_weight_or_volume": "exact printed net weight/volume ONLY if clearly legible (e.g. '66g', '250ml'); otherwise realistic single-unit size spec grounded in the measured 3D mm dimensions (e.g. 'single-serve pouch (~13×6×5 cm)')",
  "ocr_text": ["list of at most 6 exact clearly legible prominent Chinese/English product titles, brand names, or flavor words printed directly on THIS target SKU's packaging (skip tiny nutrition tables/barcodes; never copy text from neighboring bins/rows!); empty list [] if blurry or unreadable"],
  "color": ["1 to 3 concise packaging color descriptors in English matching THIS target SKU's actual dominant colors"],
  "material": "primary packaging material (e.g. 'matte laminated plastic foil', 'transparent plastic wrapper', 'printed paper cup with foil lid', 'PET plastic bottle')",
  "state": "observable retail display state (e.g. 'sealed retail packs neatly lined up in shelf compartment', 'sealed upright cups aligned in front row', 'sealed mini packs piled in wire basket')",
  "spatial_relation": "concise grounded English shelf/rack placement referencing row/column/tier and neighboring SKUs",
  "mobility": "dynamic",
  "description": "1-2 concise factual English retail sentences describing THIS target product, its actual visible packaging color/design/text, physical dimensions, and shelf placement",
  "description_zh": "1-2 句简洁客观的中文商品档案描述（严格基于本品可见包装配色、外观、可读文字、公制尺寸与货架陈列位置，禁止臆测未见品牌或口味）"
}

STRICT ANTI-HALLUCINATION RULES:
- Describe ONLY the target SKU inside the cyan corner brackets (Image 1) and close-up crops (Images 2-4). NEVER read text or copy product names from a DIFFERENT bin/row visible in the background of Image 1!
- Read Chinese characters and English letters ONLY directly from the visible pixels. NEVER guess or invent brand names, flavors, or gram weights from color or packaging shape alone.
- If text is upside-down, rotated, small, glared, or blurry so you cannot read every character confidently, set `brand` to null, `flavor` to null, and leave `ocr_text` as `[]` (or include ONLY genuinely unmistakable words).
- Ignore any wire-mesh basket bars or wooden shelf dividers crossing in front of the packaging; describe the actual food/drink product itself.
- Ground `net_weight_or_volume` and descriptions in the measured 3D physical dimensions provided in the prompt.
- Output strict valid JSON only."""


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
        out = subprocess.check_output(["fc-list", ":lang=zh", "file"], stderr=subprocess.DEVNULL, text=True)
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
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _wrap_text(text: str, max_chars: int) -> list[str]:
    words = str(text or "").split()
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


def _laplacian_sharpness(rgb: np.ndarray, xyxy: list[float]) -> float:
    h, w = rgb.shape[:2]
    x0 = max(0, int(round(xyxy[0])))
    y0 = max(0, int(round(xyxy[1])))
    x1 = min(w, max(x0 + 2, int(round(xyxy[2]))))
    y1 = min(h, max(y0 + 2, int(round(xyxy[3]))))
    patch = rgb[y0:y1, x0:x1]
    if patch.size < 25:
        return 0.0
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _crop_context_with_brackets(rgb: np.ndarray, xyxy: list[float], max_dim: int = 448) -> Image.Image:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in xyxy]
    bw, bh = max(16, x1 - x0), max(16, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    pad_w = int(max(bw * 1.45, 115))
    pad_h = int(max(bh * 1.45, 115))
    rx0, ry0 = max(0, int(cx - pad_w)), max(0, int(cy - pad_h))
    rx1, ry1 = min(w, int(cx + pad_w)), min(h, int(cy + pad_h))
    ctx = rgb[ry0:ry1, rx0:rx1].copy()
    bx0, by0, bx1, by1 = x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0
    L = max(8, min(22, int(0.24 * min(bw, bh))))
    col = (0, 235, 255)
    for px, py, dx, dy in ((bx0, by0, L, L), (bx1, by0, -L, L), (bx0, by1, L, -L), (bx1, by1, -L, -L)):
        cv2.line(ctx, (px, py), (px + dx, py), col, 2, cv2.LINE_AA)
        cv2.line(ctx, (px, py), (px, py + dy), col, 2, cv2.LINE_AA)
    pil = Image.fromarray(ctx)
    pil.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return pil


def _crop_closeup(rgb: np.ndarray, xyxy: list[float], target_size: int = 512) -> Image.Image:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in xyxy]
    bw, bh = max(16, x1 - x0), max(16, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    px, py = int(bw * 0.60), int(bh * 0.60)
    cx0, cy0 = max(0, int(cx - px)), max(0, int(cy - py))
    cx1, cy1 = min(w, int(cx + px)), min(h, int(cy + py))
    crop = Image.fromarray(rgb[cy0:cy1, cx0:cx1])
    longest = max(crop.size)
    if longest < target_size:
        sc = float(target_size) / max(1.0, float(longest))
        crop = crop.resize((max(1, int(round(crop.width * sc))), max(1, int(round(crop.height * sc)))), Image.Resampling.LANCZOS)
    elif longest > target_size:
        crop.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
    return crop


def _sku_location_label(bid: str, scene_kind: str) -> tuple[str, str]:
    """Return `(group_key, human_location_desc)` for filtering and spatial grounding."""
    if bid.startswith("R") and "C" in bid:
        row_n = bid[1]
        col_n = bid.split("C")[1]
        return f"Row {row_n}", f"Row {row_n}, Column {col_n} compartment of the 4-row wooden snack shelf (left-to-right columns 1-8, top-to-bottom rows 1-4)"
    if bid.startswith("DT"):
        col_n = bid[2:]
        return "Bay D Upper", f"Bay D upper vertical column {col_n} (1-5 left-to-right) above the cup noodle section"
    if bid.startswith("NOODLE_"):
        sku = bid.replace("NOODLE_", "")
        row_map = {"1beiban": 1, "haichijia": 2, "suantang": 3, "relamianpi": 4}
        rn = row_map.get(sku, 0)
        return "Cup Noodles", f"Bay D lower cup noodle shelf, Row {rn} (front-facing aligned cup noodles)"
    if bid.startswith("T") and "_C" in bid:
        tier_n = bid[1]
        c_n = bid.split("_C")[1]
        return f"Tier {tier_n}", f"Tier {tier_n} (1=top to 5=bottom) of the 5-tier white wire-basket rolling snack rack (visual SKU group {c_n})"
    return "Other", f"Shelf location {bid} ({scene_kind})"


def _sku_neighbor_hints(bid: str, all_bins: list[str], sku_centers_mm: dict[str, np.ndarray]) -> list[str]:
    hints: list[str] = []
    if bid not in sku_centers_mm:
        return hints
    c = sku_centers_mm[bid]
    dists: list[tuple[float, str, np.ndarray]] = []
    for ob in all_bins:
        if ob == bid or ob not in sku_centers_mm:
            continue
        oc = sku_centers_mm[ob]
        d = float(np.linalg.norm(oc - c))
        dists.append((d, ob, oc - c))
    dists.sort(key=lambda x: x[0])
    for d, ob, dv in dists[:4]:
        dx, dy, dz = float(dv[0]), float(dv[1]), float(dv[2])
        if abs(dz) > max(abs(dx), 110.0):
            rel = "below" if dz > 0 else "above"
        elif dx > 50.0:
            rel = "left of"
        elif dx < -50.0:
            rel = "right of"
        else:
            rel = "adjacent to"
        hints.append(f"{rel} {ob} ({d / 10.0:.0f} cm away)")
    return hints


def collect_sku_specs(
    bundle_dir: Path,
    noodle_dir: Path | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Assemble unified SKU specifications (both Hunyuan3D bins and optional cup noodle SKUs)."""
    bundle = json.loads((bundle_dir / "shelf_bundle.json").read_text(encoding="utf-8"))
    cal_meta = json.loads((bundle_dir / "bin_calibration.json").read_text(encoding="utf-8"))
    poses_report = json.loads((bundle_dir / "shelf_poses_6dof.json").read_text(encoding="utf-8"))

    kept_by_bin: dict[str, list[dict[str, Any]]] = {}
    all_by_bin: dict[str, list[dict[str, Any]]] = {}
    for r in poses_report["instances"]:
        all_by_bin.setdefault(r["bin_id"], []).append(r)
        if r.get("filter_reason") == "kept":
            kept_by_bin.setdefault(r["bin_id"], []).append(r)

    inst_by_bin: dict[str, list[dict[str, Any]]] = {}
    inst_by_id: dict[int, dict[str, Any]] = {}
    for x in bundle["instances"]:
        inst_by_bin.setdefault(x["bin_id"], []).append(x)
        inst_by_id[int(x["instance_id"])] = x

    scene_kind = "5-tier wire-basket snack rack" if any(k.startswith("T1_") for k in bundle["bins"]) else "4-row retail snack shelf"
    sku_specs: list[dict[str, Any]] = []
    sku_centers: dict[str, np.ndarray] = {}

    # 1. All Hunyuan3D bins in shelf_bundle.json
    for bid in sorted(bundle["bins"].keys()):
        binfo = bundle["bins"][bid]
        cinfo = cal_meta.get(bid, {})
        ext_mm = cinfo.get("extents_mm") or [binfo.get("median_w_mm", 70.0), 35.0, binfo.get("median_h_mm", 70.0)]
        kept_recs = kept_by_bin.get(bid, [])
        all_recs = all_by_bin.get(bid, [])
        if kept_recs:
            ctr = np.median(np.array([r["t_shelf_mm"] for r in kept_recs], dtype=np.float64), axis=0)
            mean_iou = float(np.mean([r["mean_mask_iou"] for r in kept_recs]))
        elif all_recs:
            ctr = np.median(np.array([r["t_shelf_mm"] for r in all_recs], dtype=np.float64), axis=0)
            mean_iou = float(np.mean([r["mean_mask_iou"] for r in all_recs]))
        else:
            ctr = np.asarray(cinfo.get("hero_center_shelf_mm", [0.0, 0.0, 0.0]), dtype=np.float64)
            mean_iou = float(cinfo.get("hero_mask_iou", 0.0))
        sku_centers[bid] = ctr

        # Gather candidate observations across hero + best members of this bin
        candidates: list[dict[str, Any]] = []
        hero_nid = int(binfo["hero_instance_id"])
        hero_fi = int(binfo["hero_frame_idx"])
        hx = inst_by_id.get(hero_nid)
        hero_obs = None
        if hx is not None:
            hero_obs = next((o for o in hx["obs"] if int(o["frame_idx"]) == hero_fi), None)
            if hero_obs is None and hx["obs"]:
                hero_obs = max(hx["obs"], key=lambda o: (not o["clipped"], o["score"] * math.sqrt(o["area_px"])))
            if hero_obs is not None:
                candidates.append({"nid": hero_nid, "is_hero": True, **hero_obs})

        # Add top candidate observations from other clean instances in the same bin
        members = inst_by_bin.get(bid, [])
        med_dim = float(binfo.get("median_max_dim_mm", 70.0))
        kept_ids = {int(r["instance_id"]) for r in kept_recs}
        scored_m = sorted(
            members,
            key=lambda x: (int(x["instance_id"]) in kept_ids, x["score_max"] * len(x["obs"])),
            reverse=True,
        )
        for m_inst in scored_m[:12]:
            nid = int(m_inst["instance_id"])
            if len(members) >= 4:
                sr = float(m_inst.get("est_max_dim_mm", med_dim)) / max(med_dim, 1.0)
                if not (0.60 <= sr <= 1.75):
                    continue
            uncl = [o for o in m_inst["obs"] if not o["clipped"]] or m_inst["obs"]
            top_o = sorted(uncl, key=lambda o: o["score"] * math.sqrt(max(o["area_px"], 1)), reverse=True)[:2]
            for o in top_o:
                if nid == hero_nid and hero_obs is not None and int(o["frame_idx"]) == int(hero_obs["frame_idx"]):
                    continue
                candidates.append({"nid": nid, "is_hero": False, **o})

        grp, loc_desc = _sku_location_label(bid, scene_kind)
        sku_specs.append(
            {
                "sku_id": bid,
                "group": grp,
                "location_desc": loc_desc,
                "legacy_hint": binfo.get("description", ""),
                "source": "Hunyuan3D-2.1",
                "mesh_path": cinfo.get("glb_path"),
                "hero_rgba_path": binfo.get("hero_rgba_path"),
                "extents_mm": [round(float(v), 1) for v in ext_mm],
                "num_tracked": int(binfo.get("num_instances", len(members))),
                "num_kept_3d": len(kept_recs),
                "mean_iou": round(mean_iou, 3),
                "center_mm": [round(float(v), 1) for v in ctr.tolist()],
                "candidates": candidates,
            }
        )

    # 2. Optional Bay D Cup Noodle SKUs (for 155447)
    if noodle_dir is not None and (noodle_dir / "noodle_bundle.json").is_file():
        nb = json.loads((noodle_dir / "noodle_bundle.json").read_text(encoding="utf-8"))
        for sku in ("1beiban", "haichijia", "suantang", "relamianpi"):
            bid = f"NOODLE_{sku}"
            dims = nb["sku_dims_mm"][sku]
            ext_mm = [dims["d_top_mm"], dims["d_top_mm"], dims["height_mm"]]
            kept_recs = kept_by_bin.get(bid, [])
            ctr = (
                np.median(np.array([r["t_shelf_mm"] for r in kept_recs], dtype=np.float64), axis=0)
                if kept_recs
                else np.zeros(3, dtype=np.float64)
            )
            mean_iou = float(np.mean([r["mean_mask_iou"] for r in kept_recs])) if kept_recs else 0.76
            sku_centers[bid] = ctr
            cups = [c for c in nb["cups"] if c["sku"] == sku]
            candidates = []
            for idx_c, cup in enumerate(cups):
                uncl = [o for o in cup["obs"] if not o["clipped"]] or cup["obs"]
                top_o = sorted(uncl, key=lambda o: o["score"] * math.sqrt(max(o["area_px"], 1)), reverse=True)[:2]
                for idx_o, o in enumerate(top_o):
                    candidates.append(
                        {
                            "nid": int(cup["instance_id"]),
                            "is_hero": (idx_c == 0 and idx_o == 0),
                            **o,
                        }
                    )
            grp, loc_desc = _sku_location_label(bid, scene_kind)
            sku_specs.append(
                {
                    "sku_id": bid,
                    "group": grp,
                    "location_desc": loc_desc,
                    "legacy_hint": f"Cup noodle SKU ({sku})",
                    "source": "FrustumUV",
                    "mesh_path": str(noodle_dir / "meshes" / f"sku_{sku}.glb"),
                    "hero_rgba_path": None,
                    "extents_mm": [round(float(v), 1) for v in ext_mm],
                    "num_tracked": len(cups),
                    "num_kept_3d": len(kept_recs),
                    "mean_iou": round(mean_iou, 3),
                    "center_mm": [round(float(v), 1) for v in ctr.tolist()],
                    "candidates": candidates,
                }
            )

    all_ids = [s["sku_id"] for s in sku_specs]
    for s in sku_specs:
        s["neighbors"] = _sku_neighbor_hints(s["sku_id"], all_ids, sku_centers)

    return bundle, sku_specs


def prepare_sku_prompt_images(
    bundle: dict[str, Any],
    sku_specs: list[dict[str, Any]],
    out_dir: Path,
    max_crops: int = 3,
) -> dict[str, list[Path]]:
    """Decode needed undistorted video frames ONCE and save crisp context + up to 3 close-up crops per SKU."""
    img_cache_dir = out_dir / "sku_views"
    thumb_dir = out_dir / "thumbs"
    img_cache_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir.mkdir(parents=True, exist_ok=True)

    # Check if already cached
    need_skus: list[dict[str, Any]] = []
    paths_by_sku: dict[str, list[Path]] = {}
    for s in sku_specs:
        sid = s["sku_id"]
        meta_p = img_cache_dir / f"{sid}_views.json"
        if meta_p.is_file():
            saved = [Path(p) for p in json.loads(meta_p.read_text(encoding="utf-8"))]
            if saved and all(p.is_file() for p in saved) and (thumb_dir / f"{sid}.jpg").is_file():
                paths_by_sku[sid] = saved
                continue
        need_skus.append(s)

    if not need_skus:
        return paths_by_sku

    need_frames: set[int] = set()
    for s in need_skus:
        for c in s["candidates"]:
            need_frames.add(int(c["frame_idx"]))

    focal, cx, cy, k1 = float(bundle["focal"]), float(bundle["cx"]), float(bundle["cy"]), float(bundle["k1"])
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)

    cap = cv2.VideoCapture(bundle["video_path"])
    frames_u: dict[int, np.ndarray] = {}
    fi = 0
    max_f = max(need_frames) if need_frames else 0
    while fi <= max_f:
        ok, bgr = cap.read()
        if not ok:
            break
        if fi in need_frames:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames_u[fi] = cv2.undistort(rgb, K, dist, None, K)
        fi += 1
    cap.release()

    for s in need_skus:
        sid = s["sku_id"]
        cands = [c for c in s["candidates"] if int(c["frame_idx"]) in frames_u]
        if not cands:
            paths_by_sku[sid] = []
            continue

        # Score every candidate by sharpness, unclipped flag, confidence, and large readable pixel area
        scored: list[tuple[float, dict[str, Any]]] = []
        for c in cands:
            rgb = frames_u[int(c["frame_idx"])]
            sharp = _laplacian_sharpness(rgb, c["xyxy"])
            clip_w = 1.0 if not c.get("clipped", False) else 0.25
            hero_w = 1.25 if c.get("is_hero", False) else 1.0
            area_px = max(float(c.get("area_px", 500)), 100.0)
            val = clip_w * hero_w * (float(c.get("score", 0.8)) ** 1.5) * math.sqrt(min(area_px, 40000.0)) * math.sqrt(min(sharp + 15.0, 1800.0))
            scored.append((val, c))
        scored.sort(key=lambda x: x[0], reverse=True)

        # Pick hero/best view first, then up to (max_crops - 1) diverse instances/frames
        chosen: list[dict[str, Any]] = [scored[0][1]]
        for _, c in scored[1:]:
            if len(chosen) >= max_crops:
                break
            # Prefer distinct instance IDs or temporally spaced frames (>= 10 frames apart)
            if all(
                (c["nid"] != p["nid"] or abs(int(c["frame_idx"]) - int(p["frame_idx"])) >= 10)
                and abs(int(c["frame_idx"]) - int(p["frame_idx"])) >= 4
                for p in chosen
            ):
                chosen.append(c)
        if len(chosen) < max_crops:
            for _, c in scored[1:]:
                if len(chosen) >= max_crops:
                    break
                if all(int(c["frame_idx"]) != int(p["frame_idx"]) or c["nid"] != p["nid"] for p in chosen):
                    chosen.append(c)

        saved_paths: list[Path] = []
        # Image 1: Shelf/Rack context image with cyan brackets around chosen[0]
        c0 = chosen[0]
        ctx_im = _crop_context_with_brackets(frames_u[int(c0["frame_idx"])], c0["xyxy"], max_dim=448)
        ctx_p = img_cache_dir / f"{sid}_0_ctx.jpg"
        ctx_im.save(ctx_p, quality=93)
        saved_paths.append(ctx_p)

        # Images 2..4: Crisp upscaled tight close-ups (512px) for legible Chinese/English packaging OCR
        for k, ck in enumerate(chosen, start=1):
            crop_im = _crop_closeup(frames_u[int(ck["frame_idx"])], ck["xyxy"], target_size=512)
            cp = img_cache_dir / f"{sid}_{k}_crop.jpg"
            crop_im.save(cp, quality=94)
            saved_paths.append(cp)

        # Save display thumbnail for HTML catalog & summary sheet (best crisp close-up)
        thumb_im = _crop_closeup(frames_u[int(c0["frame_idx"])], c0["xyxy"], target_size=380)
        thumb_im.save(thumb_dir / f"{sid}.jpg", quality=93)
        ctx_im.save(thumb_dir / f"{sid}_ctx.jpg", quality=90)

        (img_cache_dir / f"{sid}_views.json").write_text(
            json.dumps([str(p) for p in saved_paths], indent=2), encoding="utf-8"
        )
        paths_by_sku[sid] = saved_paths

    return paths_by_sku


class RetailQwenProfiler:
    """OpenAI-compatible Qwen4-35B-A3B-FP8 multimodal profiler tuned for retail snack OCR & product cataloging."""

    def __init__(self, api_base: str, model_name: str = DEFAULT_QWEN4_MODEL_NAME, timeout_s: float = 180.0) -> None:
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name
        self.timeout_s = timeout_s

    def profile_sku(
        self,
        spec: dict[str, Any],
        image_paths: list[Path],
        *,
        max_new_tokens: int = 720,
    ) -> tuple[dict[str, Any], str]:
        images = [Image.open(p).convert("RGB") for p in image_paths]
        ext = spec["extents_mm"]
        dims_str = f"{ext[0]:.0f} mm × {ext[1]:.0f} mm × {ext[2]:.0f} mm ({ext[0]/10:.1f} × {ext[1]/10:.1f} × {ext[2]/10:.1f} cm)"
        nb_lines = "\n- ".join(spec.get("neighbors", [])) or "none"
        user_text = (
            f"SKU Bin ID: {spec['sku_id']}\n"
            f"Shelf/Rack Location: {spec['location_desc']}\n"
            f"Calibrated 3D Unit Dimensions (W×D×H): {dims_str}\n"
            f"Detected 3D Inventory Count in this Bin: {spec['num_kept_3d']} verified 6DoF units ({spec['num_tracked']} tracked)\n"
            f"Adjacent 3D Shelf/Rack Neighbors:\n- {nb_lines}\n\n"
            f"Image 1 is the shelf/rack context view (target unit marked by thin cyan corner brackets).\n"
            f"Images 2-{len(images)} are sharp upscaled close-up crops of this exact SKU from different views/units.\n"
            f"Inspect the packaging carefully, read ONLY genuinely legible Chinese/English text, and output ONLY the required JSON object."
        )
        content: list[dict[str, Any]] = []
        for im in images:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=92)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": user_text})
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": RETAIL_STAGE3_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        raw_out = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
        return parse_vlm_json(raw_out), raw_out


def _clean_opt(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if s.lower() in {"", "null", "none", "unknown", "n/a", "无", "未知"}:
        return None
    return s


def _pose_orientation_desc(roll: float, pitch: float, yaw: float) -> str:
    tilt = math.hypot(roll, pitch)
    if tilt < 18.0:
        return "upright/level"
    if tilt < 50.0:
        return "moderately tilted"
    return "angled/lying"


def merge_and_export(
    bundle_dir: Path,
    noodle_dir: Path | None,
    out_dir: Path,
    model_name: str,
) -> None:
    bundle, sku_specs = collect_sku_specs(bundle_dir, noodle_dir)
    poses_path = bundle_dir / "shelf_poses_6dof.json"
    poses_report = json.loads(poses_path.read_text(encoding="utf-8"))
    cal_meta = json.loads((bundle_dir / "bin_calibration.json").read_text(encoding="utf-8"))
    arrays = np.load(bundle_dir / "shelf_bundle_arrays.npz")
    T_shelf_cam_mm = arrays["T_shelf_cam_mm"]

    per_sku_dir = out_dir / "skus"
    sku_profiles: dict[str, dict[str, Any]] = {}
    models_used: set[str] = set()
    for spec in sku_specs:
        sid = spec["sku_id"]
        jp = per_sku_dir / f"{sid}.json"
        parsed: dict[str, Any] = {}
        m_used = model_name
        if jp.is_file():
            raw_d = json.loads(jp.read_text(encoding="utf-8"))
            parsed = raw_d.get("parsed") or {}
            m_used = raw_d.get("model", model_name)
            models_used.add(m_used)

        brand = _clean_opt(parsed.get("brand"))
        flavor = _clean_opt(parsed.get("flavor"))
        ocr_list = [str(s).strip() for s in (parsed.get("ocr_text") or []) if str(s).strip()] if isinstance(parsed.get("ocr_text"), list) else []
        colors = [str(c).strip() for c in (parsed.get("color") or []) if str(c).strip()] if isinstance(parsed.get("color"), list) else []

        sku_profiles[sid] = {
            "sku_id": sid,
            "group": spec["group"],
            "location_desc": spec["location_desc"],
            "source_mesh": spec["source"],
            "mesh_path": spec["mesh_path"],
            "extents_mm": spec["extents_mm"],
            "num_tracked": spec["num_tracked"],
            "num_kept_3d": spec["num_kept_3d"],
            "mean_iou": spec["mean_iou"],
            "center_mm": spec["center_mm"],
            "neighbors": spec["neighbors"],
            "model": m_used,
            "fine_grained_name": str(parsed.get("fine_grained_name") or spec["legacy_hint"] or sid).strip(),
            "name_zh": str(parsed.get("name_zh") or "").strip(),
            "category": str(parsed.get("category") or "packaged snack").strip(),
            "category_zh": str(parsed.get("category_zh") or "袋装零食").strip(),
            "brand": brand,
            "flavor": flavor,
            "packaging_type": str(parsed.get("packaging_type") or "").strip(),
            "packaging_type_zh": str(parsed.get("packaging_type_zh") or "").strip(),
            "net_weight_or_volume": str(parsed.get("net_weight_or_volume") or "").strip(),
            "ocr_text": ocr_list,
            "color": colors,
            "material": str(parsed.get("material") or "").strip(),
            "state": str(parsed.get("state") or "").strip(),
            "spatial_relation": str(parsed.get("spatial_relation") or spec["location_desc"]).strip(),
            "mobility": "dynamic",
            "description": str(parsed.get("description") or "").strip(),
            "description_zh": str(parsed.get("description_zh") or "").strip(),
        }

    # Save standalone structured SKU catalog JSON
    (out_dir / "sku_profiles.json").write_text(
        json.dumps(
            {
                "scene_id": bundle_dir.name,
                "video_path": bundle["video_path"],
                "model": ", ".join(sorted(models_used)) or model_name,
                "num_skus": len(sku_profiles),
                "skus": sku_profiles,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2. Enrich `shelf_poses_6dof.json` with SKU profiles + per-instance grounded semantic profiles
    for bid, pbs in poses_report.get("per_bin_summary", {}).items():
        if bid in sku_profiles:
            sp = sku_profiles[bid]
            pbs["fine_grained_name"] = sp["fine_grained_name"]
            pbs["name_zh"] = sp["name_zh"]
            pbs["brand"] = sp["brand"]
            pbs["flavor"] = sp["flavor"]
            pbs["category"] = sp["category"]
            pbs["category_zh"] = sp["category_zh"]
            pbs["ocr_text"] = sp["ocr_text"]

    kept_recs = [r for r in poses_report["instances"] if r.get("filter_reason") == "kept"]
    for r in poses_report["instances"]:
        bid = r["bin_id"]
        if bid in sku_profiles:
            sp = sku_profiles[bid]
            pose_st = _pose_orientation_desc(float(r.get("roll_deg", 0.0)), float(r.get("pitch_deg", 0.0)), float(r.get("yaw_deg", 0.0)))
            r["semantic_profile"] = {
                "fine_grained_name": sp["fine_grained_name"],
                "name_zh": sp["name_zh"],
                "category": sp["category"],
                "category_zh": sp["category_zh"],
                "brand": sp["brand"],
                "flavor": sp["flavor"],
                "packaging_type": sp["packaging_type"],
                "packaging_type_zh": sp["packaging_type_zh"],
                "net_weight_or_volume": sp["net_weight_or_volume"],
                "ocr_text": sp["ocr_text"],
                "color": sp["color"],
                "material": sp["material"],
                "instance_pose_state": f"{pose_st} (roll={r.get('roll_deg',0):.0f}°, pitch={r.get('pitch_deg',0):.0f}°, yaw={r.get('yaw_deg',0):.0f}°)",
                "description": sp["description"],
                "description_zh": sp["description_zh"],
                "source": f"stage3_{sp['model']}",
            }

    poses_report["sku_profiles"] = sku_profiles
    poses_report["summary"]["stage3_model"] = ", ".join(sorted(models_used)) or model_name
    poses_report["summary"]["stage3_profiled_skus"] = len(sku_profiles)
    poses_path.write_text(json.dumps(poses_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Export schema-validated SceneDex SceneMap (`scene_map/scene_graph.json`) for Viser & downstream queries!
    map_dir = bundle_dir / "scene_map"
    map_dir.mkdir(parents=True, exist_ok=True)
    noodle_dims = (
        json.loads((noodle_dir / "noodle_bundle.json").read_text(encoding="utf-8"))["sku_dims_mm"]
        if (noodle_dir is not None and (noodle_dir / "noodle_bundle.json").is_file())
        else {}
    )

    scene_objects: list[ObjectInstance] = []
    for r in kept_recs:
        bid = r["bin_id"]
        sp = sku_profiles[bid]
        t_m = [float(v) / 1000.0 for v in r["t_shelf_mm"]]
        R_mat = [[float(x) for x in row] for row in r["R_shelf_obj"]]
        if bid.startswith("NOODLE_"):
            sku_k = bid.replace("NOODLE_", "")
            dm = noodle_dims[sku_k]
            ext_m = (dm["d_top_mm"] / 1000.0, dm["d_top_mm"] / 1000.0, dm["height_mm"] / 1000.0)
        else:
            em = cal_meta[bid]["extents_mm"]
            ext_m = (float(em[0]) / 1000.0, float(em[1]) / 1000.0, float(em[2]) / 1000.0)

        pose_st = _pose_orientation_desc(float(r.get("roll_deg", 0.0)), float(r.get("pitch_deg", 0.0)), float(r.get("yaw_deg", 0.0)))
        contents_str = sp["flavor"] or sp["category"]
        vol_str = sp["net_weight_or_volume"] or f"{ext_m[0]*100:.1f}×{ext_m[1]*100:.1f}×{ext_m[2]*100:.1f} cm"
        spatial_str = f"{sp['spatial_relation']} (3D pos: x={t_m[0]:+.2f}m, y={t_m[1]:+.2f}m, z={t_m[2]:+.2f}m)"

        profile = ObjectProfile(
            category=sp["category"],
            fine_grained_name=sp["fine_grained_name"],
            brand=sp["brand"],
            contents=contents_str,
            volume_estimate=vol_str,
            ocr_text=sp["ocr_text"],
            color=sp["color"],
            material=sp["material"] or None,
            state=f"{sp['state']}; instance is {pose_st}" if sp["state"] else pose_st,
            spatial_relation=spatial_str,
            description=sp["description"] or None,
            front_view_image_index=0,
            confidence=float(r.get("score_prob", 0.9)),
            source=f"stage3_{sp['model']}",
        )
        scene_objects.append(
            ObjectInstance(
                instance_id=f"{bid}_{int(r['instance_id']):03d}",
                obb=OBB3D(
                    center=(t_m[0], t_m[1], t_m[2]),
                    extent=ext_m,
                    rotation=R_mat,
                    yaw_rad=math.radians(float(r.get("yaw_deg", 0.0))),
                ),
                profile=profile,
                mobility="dynamic",
                mesh_path=sp["mesh_path"],
                context_image_path=str(out_dir / "thumbs" / f"{bid}_ctx.jpg"),
                crop_image_paths=[str(out_dir / "thumbs" / f"{bid}.jpg")],
                observed_frame_ids=[f"f{int(f):06d}" for f in r.get("views_used", [])],
                extra={
                    "bin_id": bid,
                    "group": sp["group"],
                    "numeric_id": int(r["instance_id"]),
                    "name_zh": sp["name_zh"],
                    "category_zh": sp["category_zh"],
                    "flavor": sp["flavor"],
                    "packaging_type": sp["packaging_type"],
                    "packaging_type_zh": sp["packaging_type_zh"],
                    "description_zh": sp["description_zh"],
                    "stage4_mv_mask_iou": float(r.get("mean_mask_iou", 0.0)),
                    "mv_pnp_inliers": int(r.get("mv_pnp_inliers", 0)),
                    "stage3_profiled": True,
                },
            )
        )

    # Sample camera trajectory (every 5th frame) in meters for Viser visualization
    fps = float(bundle.get("fps", 30.0))
    cameras: list[CameraPoseRecord] = []
    for fi in range(0, len(T_shelf_cam_mm), 5):
        T_m = T_shelf_cam_mm[fi].copy()
        T_m[:3, 3] /= 1000.0
        cameras.append(
            CameraPoseRecord(
                frame_id=f"f{fi:06d}",
                timestamp=round(fi / max(fps, 1.0), 3),
                pose_c2w=T_m.tolist(),
            )
        )

    scene_map = SceneMap(
        scene_id=bundle_dir.name,
        dataset="my_phone_retail",
        coordinate_frame="shelf_z_up_meters",
        room_mesh_path=str(bundle_dir / "full_shelf_scene_6dof.glb"),
        objects=scene_objects,
        cameras=cameras,
        metadata={
            "video_path": bundle["video_path"],
            "num_skus": len(sku_profiles),
            "num_verified_3d_instances": len(scene_objects),
            "stage3_model": ", ".join(sorted(models_used)) or model_name,
            "stage3_catalog_html": str(out_dir / "stage3_object_catalog.html"),
            "stage3_sku_profiles_json": str(out_dir / "sku_profiles.json"),
        },
    )
    scene_map.save(map_dir)
    # Schema validation check
    SceneMap.load(map_dir)

    # 4. Render interactive dark-mode HTML retail SKU + 3D inventory catalog & PNG QA sheets
    html_p, sheets = render_retail_catalog_and_sheets(bundle_dir.name, sku_profiles, out_dir, len(scene_objects))
    print(
        f"[RetailStage3 merge] {bundle_dir.name}: {len(sku_profiles)} SKUs -> {len(scene_objects)} 3D instances | "
        f"SceneMap={map_dir / 'scene_graph.json'} | HTML={html_p} | sheets={[s.name for s in sheets]}",
        flush=True,
    )


def render_retail_catalog_and_sheets(
    scene_id: str,
    sku_profiles: dict[str, dict[str, Any]],
    out_dir: Path,
    total_3d_instances: int,
) -> tuple[Path, list[Path]]:
    groups_ordered: list[str] = []
    for sp in sku_profiles.values():
        if sp["group"] not in groups_ordered:
            groups_ordered.append(sp["group"])

    filter_btns = ['<button class="fbtn active" data-grp="all" onclick="setGrp(\'all\', this)">全部 SKU</button>']
    for g in groups_ordered:
        cnt = sum(1 for sp in sku_profiles.values() if sp["group"] == g)
        filter_btns.append(
            f'<button class="fbtn" data-grp="{html.escape(g)}" onclick="setGrp(\'{html.escape(g)}\', this)">{html.escape(g)} ({cnt})</button>'
        )

    cards_html: list[str] = []
    sheet_items: list[tuple[str, Path, dict[str, Any]]] = []
    thumb_dir = out_dir / "thumbs"

    for sid, sp in sku_profiles.items():
        ext = sp["extents_mm"]
        size_str = f"{ext[0]:.0f}×{ext[1]:.0f}×{ext[2]:.0f} mm"
        badges = [
            f'<span class="badge grp">{html.escape(sp["group"])}</span>',
            f'<span class="badge cat">{html.escape(sp["category_zh"] or sp["category"])}</span>',
            f'<span class="badge cnt">3D 计数: {sp["num_kept_3d"]} / 追踪 {sp["num_tracked"]}</span>',
        ]
        if sp["brand"]:
            badges.append(f'<span class="badge brand">品牌: {html.escape(sp["brand"])}</span>')
        if sp["flavor"]:
            badges.append(f'<span class="badge flavor">口味: {html.escape(sp["flavor"])}</span>')
        if sp["ocr_text"]:
            badges.append(f'<span class="badge ocr">OCR: {html.escape(" / ".join(sp["ocr_text"][:4]))}</span>')

        search_blob = " ".join(
            [
                sid,
                sp["group"],
                sp["fine_grained_name"],
                sp["name_zh"],
                sp["category"],
                sp["category_zh"],
                sp["brand"] or "",
                sp["flavor"] or "",
                " ".join(sp["ocr_text"]),
                " ".join(sp["color"]),
                sp["packaging_type"],
                sp["packaging_type_zh"],
                sp["description"],
                sp["description_zh"],
            ]
        ).lower()

        ctx_rel = f"thumbs/{sid}_ctx.jpg"
        crop_rel = f"thumbs/{sid}.jpg"
        cards_html.append(
            f"""
        <div class="card" data-grp="{html.escape(sp['group'])}" data-search="{html.escape(search_blob)}">
          <div class="img-pair">
            <img src="{crop_rel}" alt="{html.escape(sid)} crop" title="高清特写" />
            <img src="{ctx_rel}" alt="{html.escape(sid)} context" title="货架上下文" />
          </div>
          <div class="body">
            <div class="id-row"><span class="iid">{html.escape(sid)}</span><span class="iou">IoU {sp['mean_iou']:.2f} · {size_str}</span></div>
            <h3>{html.escape(sp['name_zh'] or sp['fine_grained_name'])}</h3>
            <div class="en-sub">{html.escape(sp['fine_grained_name'])}</div>
            <div class="badges">{''.join(badges)}</div>
            <div class="kv"><b>包装/Packaging:</b> {html.escape((sp['packaging_type_zh'] + ' / ' + sp['packaging_type']).strip(' /') or '—')}</div>
            <div class="kv"><b>规格/Spec:</b> {html.escape(sp['net_weight_or_volume'] or size_str)}</div>
            <div class="kv"><b>颜色/Color:</b> {html.escape(', '.join(sp['color']) or '—')}</div>
            <div class="kv"><b>材质/Material:</b> {html.escape(sp['material'] or '—')}</div>
            <div class="kv"><b>状态/State:</b> {html.escape(sp['state'] or '—')}</div>
            <div class="kv"><b>位置/Spatial:</b> {html.escape(sp['spatial_relation'] or sp['location_desc'])}</div>
            <p class="desc zh-desc">{html.escape(sp['description_zh'] or '')}</p>
            <p class="desc">{html.escape(sp['description'] or '')}</p>
          </div>
        </div>"""
        )

        sheet_items.append(
            (
                sid,
                thumb_dir / f"{sid}.jpg",
                {
                    "fg": sp["fine_grained_name"],
                    "zh": sp["name_zh"],
                    "cat_zh": sp["category_zh"],
                    "brand": sp["brand"],
                    "flavor": sp["flavor"],
                    "ocr": sp["ocr_text"],
                    "color": ", ".join(sp["color"]),
                    "pack": sp["packaging_type_zh"] or sp["packaging_type"],
                    "size": size_str,
                    "cnt": sp["num_kept_3d"],
                    "iou": sp["mean_iou"],
                },
            )
        )

    is_rack = "155426" in scene_id
    title_cn = "5 层网篮零食推车" if is_rack else "4 层木质零食货架 + 桶面区"
    model_lbl = next(iter(sku_profiles.values()))["model"] if sku_profiles else DEFAULT_QWEN4_MODEL_NAME

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>SceneDex 零售场景 3D 商品档案 ({html.escape(scene_id)})</title>
<style>
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans SC", sans-serif; background: #0a0e18; color: #e8eef8; }}
  header {{ padding: 20px 28px 16px; background: #101727; border-bottom: 1px solid #1f2b44; }}
  .hdr-top {{ display: flex; flex-wrap: wrap; gap: 16px; align-items: center; justify-content: space-between; }}
  h1 {{ margin: 0; font-size: 20px; color: #67e8f9; }}
  input {{ background: #0b1120; border: 1px solid #2a3a5c; color: #fff; padding: 8px 14px; border-radius: 8px; width: 320px; font-size: 14px; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
  .fbtn {{ background: #162036; border: 1px solid #263656; color: #cbd5e1; padding: 5px 12px; border-radius: 99px; font-size: 12.5px; cursor: pointer; }}
  .fbtn.active {{ background: #0891b2; border-color: #22d3ee; color: #fff; font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(370px, 1fr)); gap: 18px; padding: 24px 28px; }}
  .card {{ background: #121a2c; border: 1px solid #22304d; border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }}
  .img-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2px; background: #080c14; border-bottom: 1px solid #1c2740; }}
  .img-pair img {{ width: 100%; height: 195px; object-fit: contain; background: #080c14; }}
  .body {{ padding: 14px 16px; }}
  .id-row {{ display: flex; justify-content: space-between; font-size: 12px; color: #94a3b8; margin-bottom: 4px; }}
  h3 {{ margin: 2px 0; font-size: 16px; color: #f8fafc; }}
  .en-sub {{ font-size: 12.5px; color: #38bdf8; margin-bottom: 8px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 99px; background: #1e293b; color: #cbd5e1; }}
  .badge.grp {{ background: #1e3a5f; color: #7dd3fc; }}
  .badge.cnt {{ background: #14532d; color: #bbf7d0; }}
  .badge.brand {{ background: #4c1d95; color: #e9d5ff; }}
  .badge.flavor {{ background: #7c2d12; color: #fed7aa; }}
  .badge.ocr {{ background: #164e63; color: #a5f3fc; }}
  .kv {{ font-size: 12.5px; color: #cbd5e1; margin: 3px 0; line-height: 1.4; }}
  .kv b {{ color: #94a3b8; }}
  .desc {{ font-size: 12px; color: #94a3b8; margin: 6px 0 2px; line-height: 1.45; }}
  .zh-desc {{ font-size: 13px; color: #e2e8f0; margin-top: 8px; }}
</style>
</head>
<body>
<header>
  <div class="hdr-top">
    <div>
      <h1>SceneDex 零售场景 3D 商品语义档案 · {title_cn}（{html.escape(scene_id)}）</h1>
      <div style="font-size:13px;color:#94a3b8;margin-top:4px;">共 {len(sku_profiles)} 类视觉 SKU · {total_3d_instances} 个已定位 6DoF 3D 物体实例 · {html.escape(model_lbl)} 多视角细粒度描述 + Hunyuan3D-2.1 网格 + Metric6D-Omni 6DoF</div>
    </div>
    <input id="q" type="text" placeholder="搜索品牌 / 品名 / 口味 / OCR / 颜色..." oninput="filterCards()" />
  </div>
  <div class="filters">{''.join(filter_btns)}</div>
</header>
<div class="grid" id="grid">{''.join(cards_html)}</div>
<script>
let curGrp = 'all';
function setGrp(g, btn) {{
  curGrp = g;
  for (const b of document.querySelectorAll('.fbtn')) b.classList.remove('active');
  btn.classList.add('active');
  filterCards();
}}
function filterCards() {{
  const v = document.getElementById('q').value.trim().toLowerCase();
  for (const el of document.querySelectorAll('.card')) {{
    const okG = (curGrp === 'all') || (el.dataset.grp === curGrp);
    const okQ = (!v) || el.dataset.search.includes(v);
    el.style.display = (okG && okQ) ? '' : 'none';
  }}
}}
</script>
</body>
</html>"""
    html_path = out_dir / "stage3_object_catalog.html"
    html_path.write_text(html_doc, encoding="utf-8")

    # Visual QA summary sheets (12 SKU cards per sheet)
    font_h = _load_font(15)
    font_s = _load_font(12)
    sheets: list[Path] = []
    per_sheet = 12
    cols = 3
    cw, ch = 540, 224
    for s_idx in range(0, len(sheet_items), per_sheet):
        chunk = sheet_items[s_idx : s_idx + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cw, rows * ch), (12, 16, 26))
        draw = ImageDraw.Draw(canvas)
        for k, (sid, tpath, info) in enumerate(chunk):
            r, c = divmod(k, cols)
            x0, y0 = c * cw, r * ch
            draw.rectangle([(x0 + 4, y0 + 4), (x0 + cw - 4, y0 + ch - 4)], fill=(18, 25, 40), outline=(42, 60, 92), width=2)
            if tpath.is_file():
                im = Image.open(tpath).convert("RGB")
                im.thumbnail((165, 194), Image.Resampling.LANCZOS)
                ix = x0 + 10 + (165 - im.width) // 2
                iy = y0 + 15 + (194 - im.height) // 2
                canvas.paste(im, (ix, iy))
            tx = x0 + 186
            ty = y0 + 11
            draw.text((tx, ty), f"{sid}  |  {info['cnt']}件 · {info['size']} · IoU {info['iou']:.2f}", font=font_s, fill=(130, 180, 225))
            ty += 19
            draw.text((tx, ty), _trim(info["zh"] or info["fg"], 22), font=font_h, fill=(245, 250, 255))
            ty += 22
            for line in _wrap_text(info["fg"], 35)[:2]:
                draw.text((tx, ty), line, font=font_s, fill=(85, 220, 255))
                ty += 17
            if info["brand"] or info["flavor"]:
                bf = " · ".join([x for x in (f"品牌:{info['brand']}" if info["brand"] else "", f"口味:{info['flavor']}" if info["flavor"] else "") if x])
                draw.text((tx, ty), _trim(bf, 28), font=font_s, fill=(232, 178, 255))
                ty += 18
            if info["ocr"]:
                draw.text((tx, ty), f"OCR: {_trim(' / '.join(info['ocr']), 28)}", font=font_s, fill=(120, 245, 210))
                ty += 18
            for lbl, val in (("品类", info["cat_zh"]), ("包装", info["pack"]), ("配色", info["color"])):
                if val and ty < y0 + ch - 20:
                    draw.text((tx, ty), f"{lbl}: {_trim(val, 28)}", font=font_s, fill=(198, 210, 228))
                    ty += 17
        sp = out_dir / f"stage3_summary_sheet_{s_idx // per_sheet + 1}.jpg"
        canvas.save(sp, quality=93)
        sheets.append(sp)

    return html_path, sheets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--noodle-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_QWEN4_MODEL_DIR)
    parser.add_argument("--api-base", type=str, default="", help="Optional standing OpenAI-compatible vLLM/SGLang API URL (auto-launched via .venv-qwen4 if omitted).")
    parser.add_argument("--api-model", type=str, default=DEFAULT_QWEN4_MODEL_NAME)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--only-ids", type=str, default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Only extract SKU multi-view images before sharding.")
    parser.add_argument("--merge-only", action="store_true", help="Merge per-SKU JSONs into SceneMap, poses JSON & HTML catalog.")
    args = parser.parse_args()

    out_dir = args.out_dir or (args.bundle_dir / "stage3_profiles")
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sku_dir = out_dir / "skus"
    per_sku_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        merge_and_export(args.bundle_dir, args.noodle_dir, out_dir, args.model_dir.name)
        return 0

    bundle, sku_specs = collect_sku_specs(args.bundle_dir, args.noodle_dir)
    if args.prepare_only:
        t0 = time.perf_counter()
        paths_map = prepare_sku_prompt_images(bundle, sku_specs, out_dir, max_crops=3)
        print(
            f"[RetailStage3 prepare] Prepared multi-view prompt images for {len(paths_map)} SKUs "
            f"in {time.perf_counter() - t0:.1f}s -> {out_dir}",
            flush=True,
        )
        return 0

    paths_map = prepare_sku_prompt_images(bundle, sku_specs, out_dir, max_crops=3)
    only_set = {s.strip() for s in args.only_ids.split(",") if s.strip()}
    todo = [
        spec for i, spec in enumerate(sku_specs)
        if (not only_set or spec["sku_id"] in only_set)
        and (only_set or i % args.num_shards == args.shard_idx)
        and (args.force or not (per_sku_dir / f"{spec['sku_id']}.json").is_file())
    ]
    print(f"[RetailStage3 shard {args.shard_idx}/{args.num_shards}] {len(todo)} SKUs to profile ({args.bundle_dir.name}).", flush=True)
    if not todo:
        return 0

    with LocalQwen4Server(
        api_base=args.api_base,
        api_model=args.api_model,
        model_dir=args.model_dir,
        log_path=out_dir / "qwen4_vllm.log",
    ) as (resolved_api_base, model_tag):
        profiler = RetailQwenProfiler(resolved_api_base, model_name=model_tag)

        def _profile_one(k: int, spec: dict[str, Any]) -> None:
            sid = spec["sku_id"]
            t1 = time.perf_counter()
            img_paths = paths_map.get(sid, [])
            if not img_paths:
                print(f"[RetailStage3 shard {args.shard_idx}] [WARN] No views for {sid}, skipping.", flush=True)
                return
            parsed, raw_out = profiler.profile_sku(spec, img_paths)
            (per_sku_dir / f"{sid}.json").write_text(
                json.dumps(
                    {
                        "sku_id": sid,
                        "model": model_tag,
                        "image_paths": [str(p) for p in img_paths],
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
                f"[RetailStage3 shard {args.shard_idx}] ({k+1}/{len(todo)}) {sid:18s}: "
                f"'{parsed.get('name_zh', '?')}' / '{parsed.get('fine_grained_name', '?')}' | "
                f"brand={parsed.get('brand')} ocr={parsed.get('ocr_text', [])[:3]} ({time.perf_counter() - t1:.1f}s)",
                flush=True,
            )

        if args.workers > 1 and len(todo) > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_profile_one, k, spec) for k, spec in enumerate(todo)]
                for fut in as_completed(futs):
                    fut.result()
        else:
            for k, spec in enumerate(todo):
                _profile_one(k, spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
