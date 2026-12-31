"""Stage 3.5: Offline 3D-grounded indoor asset valuation with local VLM (Qwen4 / Qwen-VL).

Estimates structured retail replacement price ranges and depreciated secondary-market
valuations for indoor 3D object instances by fusing:
  1. Stage 3 semantic profile (fine-grained name, verified brand, OCR text, material, state),
  2. Calibrated 3D OBB physical dimensions translated into retail sizing specs, and
  3. Multi-view scene context + sharp close-up object crops.
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from scenedex.pipeline.stage3_profiler import (
    _pil_to_data_url,
    build_object_visual_prompt_images,
    obb_world_wdh_cm,
    parse_vlm_json,
)
from scenedex.schema import ObjectInstance, PriceEstimate, SceneMap

VALID_PRICING_TIERS = {
    "exact_sku",
    "visual_similar",
    "brand_category_prior",
    "vlm_prior",
    "non_retail_fixture",
    "negligible_or_packaging",
}

VALID_ASSET_CLASSES = {
    "electronics",
    "appliance",
    "furniture",
    "equipment",
    "decor",
    "daily_goods",
    "fixture",
    "packaging_or_waste",
    "other",
}

VALID_CONDITION_GRADES = {"new_like", "good_used", "worn", "unknown"}

ASSET_CLASS_ZH: dict[str, str] = {
    "electronics": "数码电子",
    "appliance": "家用电器",
    "furniture": "家具家居",
    "equipment": "专业设备",
    "decor": "软装装饰",
    "daily_goods": "日用百货",
    "fixture": "固定硬装",
    "packaging_or_waste": "包装/杂物",
    "other": "其他",
}

TIER_ZH: dict[str, str] = {
    "exact_sku": "精确型号",
    "visual_similar": "图搜相似",
    "brand_category_prior": "品牌+品类先验",
    "vlm_prior": "无牌外观先验",
    "non_retail_fixture": "固定硬装(不计动产)",
    "negligible_or_packaging": "包装/海报/低值件",
}

VALUATION_SYSTEM_PROMPT = """You are an experienced indoor asset appraiser and consumer electronics/furniture/appliance pricing specialist.
Your task is to estimate realistic retail replacement price ranges and secondary-market resale ranges for ONE specific 3D object instance observed inside a real indoor scene.

You are given:
- Real camera images of the target object (context image and/or sharp close-up views),
- Its calibrated 3D physical bounding-box dimensions (W×D×H in cm) and derived retail sizing hint,
- Its Stage 3 semantic profile (fine-grained name, brand, OCR text, material, color, state, mobility), and
- Brief room context.

Return ONLY a single valid JSON object (no markdown fences, no commentary outside JSON) with EXACTLY these keys:
{
  "asset_class": "one of: electronics | appliance | furniture | equipment | decor | daily_goods | fixture | packaging_or_waste | other",
  "pricing_tier": "one of: brand_category_prior | vlm_prior | non_retail_fixture | negligible_or_packaging",
  "brand_verified": "exact verified brand name ONLY if visually/OCR confirmed for THIS actual product (not a logo on a shipping box), otherwise null",
  "model_hint": "specific product line or model ONLY if clearly confirmed by visible text/design (e.g. 'X1 Carbon', 'Cuisinart 2-Slice'), otherwise null",
  "condition_grade": "one of: new_like | good_used | worn | unknown",
  "replacement_low": 0,
  "replacement_median": 0,
  "replacement_high": 0,
  "resale_low": 0,
  "resale_high": 0,
  "confidence": 0.5,
  "rationale": "1-2 concise factual Chinese sentences explaining the valuation basis: identified product/brand/model (if any), key size/material spec, and market price range reasoning"
}

STRICT APPRAISAL RULES:
1. Currency & Market Basis:
   - Use the EXACT target currency requested in the user prompt (typically CNY for mainland China mainstream e-commerce retail like JD/Tmall/IKEA, or USD for US retail).
   - `replacement_low / replacement_median / replacement_high` = typical new retail replacement cost in mainstream channels.
   - `resale_low / resale_high` = realistic used/secondary-market value (e.g. Xianyu in China) based on visible condition and category depreciation (usually 30%-70% of replacement for electronics/appliances/furniture, 0 for packaging/consumables/posters).
2. Trust Pixels + Fine-Grained Name + OCR over Coarse Stage-2 Category:
   - Coarse categories can be wrong (e.g. a 3D printer initially tagged 'microwave', or a poster tagged 'book'). Always value what is ACTUALLY shown in the images and fine-grained description!
3. Guard Against Packaging, Empty Boxes, and Company Signage Traps:
   - If the object is a cardboard shipping box, empty carton, printed office/company poster, or award certificate — EVEN IF a high-value brand name (like 'NOETIX', 'Apple', 'Sony') is printed on the box or poster — set `asset_class` to `"packaging_or_waste"` (or `"decor"` for framed commercial art), `pricing_tier` to `"negligible_or_packaging"` (or `"non_retail_fixture"` for internal company wall signage), set `brand_verified` to `null`, and value ONLY the box/poster itself (e.g. 0-30 CNY), explicitly stating in `rationale` that the brand belongs to a shipping box/signage rather than a confirmed product inside.
4. Built-in Architectural Fixtures:
   - If the object is clearly a permanent built-in architectural fixture (built-in wall cabinet, countertop slab, sink, wall radiator, built-in wardrobe) that is not sold as a standalone movable product, set `asset_class` to `"fixture"`, `pricing_tier` to `"non_retail_fixture"`, prices to `0`, and explain briefly in `rationale`.
   - Note: Wall-mounted consumer products like TVs, soundbars, wall mirrors, curtains, and wall-mounted small shelves ARE retail products — DO estimate their retail prices!
5. Calibrated Uncertainty (Offline Mode — No Live Web Lookup):
   - Brand + exact model confirmed (e.g. 'Bambu Lab X1 Carbon'): `pricing_tier="brand_category_prior"`, tighter interval (~1.2x-1.6x spread), `confidence` 0.68-0.85.
   - Brand confirmed, exact model unknown (e.g. 'Dell' laptop, 'Cuisinart' toaster): `pricing_tier="brand_category_prior"`, honest medium interval (~1.5x-2.5x spread), `confidence` 0.45-0.68.
   - Unbranded / generic item: `pricing_tier="vlm_prior"`, honest wider interval (~1.8x-3.0x spread) grounded in 3D size and visible material/craftsmanship, `confidence` 0.25-0.55.
   - NEVER set `confidence` above 0.85 in offline mode.
6. Numerical Consistency:
   - All prices must be non-negative numbers with `replacement_low <= replacement_median <= replacement_high` and `resale_low <= resale_high <= replacement_high`.
   - Output strict valid JSON only."""


def is_architectural_fixture(obj: ObjectInstance) -> bool:
    """Fast-path detector for Stage 5 synthetic architectural fixtures (non-retail)."""
    extra = obj.extra or {}
    if obj.profile.source == "stage5_occluded_furniture_recovery" or extra.get("stage5_role") == "workstation_desk":
        return False
    if obj.profile.source == "stage5_architectural_fixture":
        return True
    if obj.instance_id.startswith("arch_"):
        return True
    if bool(extra.get("stage5_fixture")):
        return True
    return False


def derive_retail_size_spec(obj: ObjectInstance) -> str:
    """Translate calibrated 3D OBB extents into a retail-friendly physical sizing hint."""
    w_cm, d_cm, h_cm = obb_world_wdh_cm(obj)
    ext_sorted = sorted([w_cm, d_cm, h_cm], reverse=True)
    longest, middle, shortest = ext_sorted[0], ext_sorted[1], ext_sorted[2]
    outer_vol_l = (w_cm * d_cm * h_cm) / 1000.0

    text_blob = " ".join(
        [
            obj.profile.category or "",
            obj.profile.fine_grained_name or "",
            str((obj.extra or {}).get("name_zh", "")),
        ]
    ).lower()

    base = f"{w_cm:.0f}×{d_cm:.0f}×{h_cm:.0f} cm (W×D×H)"

    # Laptops / tablets
    if any(k in text_blob for k in ("laptop", "notebook", "macbook", "笔记本", "ipad", "tablet")):
        diag_in = math.hypot(longest, middle) / 2.54
        if 9.0 <= diag_in <= 20.0:
            return f"{base}; ~{diag_in:.0f}-inch outer footprint diagonal"
        return f"{base}; compact portable form factor"

    # TVs / desktop monitors
    if any(k in text_blob for k in ("tv", "television", "monitor", "display", "电视", "显示器")):
        # Screen sits on the two largest axes; third axis is depth/stand/wall-mount noise
        diag_in = math.hypot(longest, middle) / 2.54
        # If depth/height is inflated by mount/perspective, also estimate 16:9 width-based diagonal
        diag_from_w = (longest / 0.8716) / 2.54
        est_in = min(diag_in, diag_from_w * 1.15)
        if 15.0 <= est_in <= 100.0:
            return f"{base}; ~{est_in:.0f}-inch display class (approx. from 3D span)"
        return base

    # 3D printers / boxy kitchen appliances
    if any(
        k in text_blob
        for k in (
            "3d printer",
            "printer",
            "microwave",
            "oven",
            "fridge",
            "refrigerator",
            "dishwasher",
            "washer",
            "toaster",
            "coffee",
            "打印",
            "微波炉",
            "烤箱",
            "冰箱",
            "洗衣机",
            "烤面包",
        )
    ):
        if "3d printer" in text_blob or "3d打印" in text_blob:
            return f"{base}; enclosed desktop 3D printer (~{outer_vol_l:.0f}L outer volume)"
        if any(k in text_blob for k in ("fridge", "refrigerator", "冰箱")):
            est_cap = outer_vol_l * 0.6
            return f"{base}; ~{est_cap:.0f}L approx. capacity ({outer_vol_l:.0f}L outer)"
        if any(k in text_blob for k in ("microwave", "oven", "微波炉", "烤箱")):
            est_cap = max(10.0, outer_vol_l * 0.48)
            return f"{base}; ~{est_cap:.0f}L approx. cavity ({outer_vol_l:.0f}L outer)"
        return f"{base}; ~{outer_vol_l:.1f}L outer volume"

    # Sofas / beds / tables / desks / cabinets / shelves
    if any(
        k in text_blob
        for k in ("sofa", "couch", "bed", "table", "desk", "cabinet", "wardrobe", "bookshelf", "shelf", "沙发", "床", "桌", "柜", "书架")
    ):
        span_m = max(w_cm, d_cm) / 100.0
        if any(k in text_blob for k in ("sofa", "couch", "沙发")):
            seat_hint = "1-seat" if span_m < 1.15 else ("2-seat" if span_m < 1.75 else "3+ seat / sectional")
            return f"{base}; {span_m:.2f} m width ({seat_hint})"
        return f"{base}; {span_m:.2f} m primary span, {h_cm / 100.0:.2f} m height"

    # Robots (quadruped, wheeled-legged, humanoid, service/vacuum robots)
    if any(k in text_blob for k in ("robot", "quadruped", "unitree", "机器狗", "机器人", "轮足", "四足")):
        span_m = max(w_cm, d_cm) / 100.0
        return f"{base}; robotic hardware platform ({span_m:.2f} m body length, {h_cm:.0f} cm standing height)"

    # Soundbars / speakers
    if any(k in text_blob for k in ("soundbar", "speaker", "音箱")):
        return f"{base}; {longest:.0f} cm length"

    # Bottles / tubs / supplements / small containers
    if any(k in text_blob for k in ("bottle", "tub", "jar", "mug", "cup", "kettle", "瓶", "罐", "壶", "杯")):
        vol_ml = outer_vol_l * 1000.0
        return f"{base}; ~{vol_ml:.0f} mL outer bounding volume"

    return base


def auto_discover_stage4_dir(map_dir: Path) -> Path | None:
    """If map_dir is `.../stage5_<id>/scene_map`, check for sibling `stage4_<id>` with `inputs/`."""
    parent = map_dir.parent if map_dir.name == "scene_map" else map_dir
    if (parent / "inputs").is_dir():
        return parent
    name = parent.name
    if name.startswith("stage5_"):
        cand = parent.parent / ("stage4_" + name[len("stage5_") :])
        if (cand / "inputs").is_dir():
            return cand
    return None


def _load_resized_rgb(path: Path, *, min_long: int = 384, max_long: int = 512) -> Image.Image | None:
    if not path.is_file():
        return None
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return None
    long_side = max(im.size)
    if long_side <= 0:
        return None
    if long_side < min_long:
        scale = min_long / float(long_side)
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.Resampling.LANCZOS)
    elif long_side > max_long:
        im.thumbnail((max_long, max_long), Image.Resampling.LANCZOS)
    return im


def collect_valuation_images(
    obj: ObjectInstance,
    map_dir: Path,
    *,
    stage4_dir: Path | None = None,
    max_crops: int = 2,
) -> tuple[list[Image.Image], Path | None]:
    """Gather up to (1 context + max_crops close-ups) for VLM appraisal and a thumbnail path."""
    iid = obj.instance_id
    thumb_path: Path | None = None

    # Candidate thumbnail inside scene_map/assets/
    for cand_thumb in [
        map_dir / "assets" / "thumbs" / f"{iid}.jpg",
        map_dir / "assets" / "crops" / f"{iid}_view0.jpg",
    ]:
        if cand_thumb.is_file():
            thumb_path = cand_thumb
            break

    # 1. Prefer Stage 4 views_bundle.json (context with cyan brackets + sharpest diverse close-ups)
    if stage4_dir is not None:
        bundle_p = stage4_dir / "inputs" / iid / "views_bundle.json"
        if bundle_p.is_file():
            try:
                imgs = build_object_visual_prompt_images(bundle_p, max_crops=max_crops, crop_target_size=512)
                if imgs:
                    return imgs, thumb_path
            except Exception:
                pass

    # 2. Next prefer saved context + crop_image_paths inside scene_map/
    images: list[Image.Image] = []
    seen_paths: set[Path] = set()

    if obj.context_image_path:
        ctx_p = (map_dir / obj.context_image_path).resolve()
        im = _load_resized_rgb(ctx_p, min_long=384, max_long=480)
        if im is not None:
            images.append(im)
            seen_paths.add(ctx_p)

    # Order crop paths putting front_view_image_index first when valid
    crop_paths = list(obj.crop_image_paths or [])
    fvi = obj.profile.front_view_image_index
    if isinstance(fvi, int) and 0 <= fvi < len(crop_paths):
        crop_paths = [crop_paths[fvi]] + [p for idx, p in enumerate(crop_paths) if idx != fvi]

    crops_added = 0
    for rel in crop_paths:
        if crops_added >= max_crops:
            break
        cp = (map_dir / rel).resolve()
        if cp in seen_paths:
            continue
        im = _load_resized_rgb(cp, min_long=400, max_long=512)
        if im is not None:
            images.append(im)
            seen_paths.add(cp)
            if thumb_path is None:
                thumb_path = cp
            crops_added += 1

    # 3. Fallback to assets/thumbs/<iid>.jpg
    if not images and thumb_path is not None:
        im = _load_resized_rgb(thumb_path, min_long=384, max_long=512)
        if im is not None:
            images.append(im)

    return images, thumb_path


def build_scene_context_line(scene_map: SceneMap) -> str:
    """Create a concise one-line summary of the indoor scene for appraisal anchoring."""
    cats: dict[str, int] = {}
    for o in scene_map.objects:
        if is_architectural_fixture(o):
            continue
        c = o.profile.category or "object"
        cats[c] = cats.get(c, 0) + 1
    top_cats = ", ".join(f"{k}×{v}" for k, v in sorted(cats.items(), key=lambda kv: -kv[1])[:8])
    return f"Scene '{scene_map.scene_id}' (dataset={scene_map.dataset}, {len(scene_map.objects)} total 3D instances; top categories: {top_cats})"


def build_valuation_user_prompt(
    obj: ObjectInstance,
    size_spec: str,
    scene_context: str,
    *,
    currency: str = "CNY",
    num_images: int = 0,
    user_verified: bool = False,
) -> str:
    """Format grounded 3D size, Stage 3 profile, brand/OCR, and currency target for appraisal."""
    p = obj.profile
    extra = obj.extra or {}
    name_zh = str(extra.get("name_zh") or "").strip()
    desc_zh = str(extra.get("description_zh") or "").strip()

    market_desc = (
        "CNY (Chinese Yuan, mainland China mainstream e-commerce retail e.g. JD/Tmall/IKEA)"
        if currency.upper() == "CNY"
        else f"{currency.upper()} (mainstream new retail market)"
    )

    lines = [
        f"Target currency & market basis: {market_desc}",
        f"Room/scene context: {scene_context}",
        "",
        f"Instance ID: {obj.instance_id}",
        f"Stage-3 fine-grained name: {p.fine_grained_name}" + (f" ({name_zh})" if name_zh else ""),
        f"Category: {p.category}" + ("" if user_verified else " (initial coarse tag; trust images & fine-grained name)"),
        f"Mobility: {obj.mobility}",
        f"Measured 3D size & derived spec: {size_spec}",
        f"Detected brand: {p.brand or 'None'}",
        f"Detected OCR text: {p.ocr_text if p.ocr_text else '[]'}",
        f"Color: {', '.join(p.color) if p.color else 'unknown'}",
        f"Material: {p.material or 'unknown'}",
        f"Observed state: {p.state or 'unknown'}",
        f"Contents: {p.contents or 'none noted'}",
        f"Spatial relation: {p.spatial_relation or 'unknown'}",
    ]
    if p.description or desc_zh:
        lines.append(f"Description: {p.description or ''} {desc_zh}".strip())
    if user_verified:
        lines.extend(
            [
                "",
                "IMPORTANT USER CORRECTION NOTICE: The object name, category, brand, and description above were "
                "explicitly verified/edited by a human user (for example, correcting a misclassified 'microwave' "
                "into a '3D printer'). Appraise the object strictly according to this user-corrected product identity, "
                "using the 3D size and attached images for sizing, craftsmanship, and condition.",
            ]
        )
    lines.append("")
    if num_images > 1:
        lines.append(
            f"Attached {num_images} real images of this object (context and/or close-up crops). "
            "Inspect the pixels carefully to verify the actual product type, brand/model, build quality, and condition."
        )
    elif num_images == 1:
        lines.append("Attached 1 real crop image of this object. Inspect the pixels carefully.")
    else:
        lines.append("No image crop available; estimate conservatively from the 3D size and metadata with low confidence.")
    lines.append("Return ONLY the required JSON object.")
    return "\n".join(lines)


def _to_nonneg_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return max(0.0, round(f, 2))


def _clean_opt_str(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s or s.lower() in {"null", "none", "n/a", "unknown", "无"}:
        return None
    return s


def sanitize_price_estimate(
    parsed: dict[str, Any],
    *,
    currency: str = "CNY",
    size_spec: str | None = None,
    model_name: str | None = None,
    offline_mode: bool = True,
) -> PriceEstimate:
    """Validate, normalize, and sanity-clamp raw VLM valuation JSON into a PriceEstimate."""
    raw_tier = str(parsed.get("pricing_tier") or "vlm_prior").strip().lower()
    if raw_tier not in VALID_PRICING_TIERS:
        raw_tier = "vlm_prior"
    if offline_mode and raw_tier in {"exact_sku", "visual_similar"}:
        raw_tier = "brand_category_prior"

    raw_class = str(parsed.get("asset_class") or "other").strip().lower()
    if raw_class not in VALID_ASSET_CLASSES:
        raw_class = "other"

    raw_cond = str(parsed.get("condition_grade") or "unknown").strip().lower()
    if raw_cond not in VALID_CONDITION_GRADES:
        raw_cond = "unknown"

    brand_v = _clean_opt_str(parsed.get("brand_verified"))
    model_h = _clean_opt_str(parsed.get("model_hint"))
    rationale = _clean_opt_str(parsed.get("rationale"))

    rep_low = _to_nonneg_float(parsed.get("replacement_low"))
    rep_med = _to_nonneg_float(parsed.get("replacement_median"))
    rep_high = _to_nonneg_float(parsed.get("replacement_high"))
    res_low = _to_nonneg_float(parsed.get("resale_low"))
    res_high = _to_nonneg_float(parsed.get("resale_high"))

    # Reconcile replacement bounds
    if raw_tier == "non_retail_fixture" or raw_class == "fixture":
        raw_tier = "non_retail_fixture"
        raw_class = "fixture"
        rep_low = rep_med = rep_high = 0.0
        res_low = res_high = 0.0
    else:
        present = [x for x in (rep_low, rep_med, rep_high) if x is not None]
        if present:
            lo = min(present)
            hi = max(present)
            if rep_low is None:
                rep_low = lo
            if rep_high is None:
                rep_high = hi
            if rep_low > rep_high:
                rep_low, rep_high = rep_high, rep_low
            if rep_med is None:
                rep_med = round(0.5 * (rep_low + rep_high), 2)
            else:
                rep_med = min(max(rep_med, rep_low), rep_high)

        # Reconcile resale bounds (never exceed replacement_high)
        if res_low is not None or res_high is not None:
            rlo = res_low if res_low is not None else (res_high or 0.0)
            rhi = res_high if res_high is not None else rlo
            if rlo > rhi:
                rlo, rhi = rhi, rlo
            if rep_high is not None:
                rlo = min(rlo, rep_high)
                rhi = min(rhi, rep_high)
            res_low, res_high = round(rlo, 2), round(rhi, 2)
        elif rep_low is not None and rep_high is not None:
            if raw_tier == "negligible_or_packaging":
                res_low, res_high = 0.0, 0.0
            else:
                res_low = round(rep_low * 0.35, 2)
                res_high = round(rep_high * 0.60, 2)

    conf = _to_nonneg_float(parsed.get("confidence"))
    if conf is None:
        conf = 0.35
    conf = min(max(conf, 0.0), 1.0)
    if offline_mode and raw_tier not in {"non_retail_fixture"}:
        conf = min(conf, 0.85)

    return PriceEstimate(
        currency=currency.upper(),
        replacement_low=rep_low,
        replacement_high=rep_high,
        replacement_median=rep_med,
        resale_low=res_low,
        resale_high=res_high,
        pricing_tier=raw_tier,  # type: ignore[arg-type]
        asset_class=raw_class,  # type: ignore[arg-type]
        confidence=round(conf, 2),
        brand_verified=brand_v,
        model_hint=model_h,
        size_spec_used=size_spec,
        condition_grade=raw_cond,  # type: ignore[arg-type]
        matched_candidates=[],
        rationale=rationale,
        model=model_name,
    )


def make_fixture_price_estimate(obj: ObjectInstance, *, currency: str = "CNY", size_spec: str | None = None) -> PriceEstimate:
    """Create a deterministic non-retail fixture estimate for Stage 5 built-ins."""
    return PriceEstimate(
        currency=currency.upper(),
        replacement_low=0.0,
        replacement_high=0.0,
        replacement_median=0.0,
        resale_low=0.0,
        resale_high=0.0,
        pricing_tier="non_retail_fixture",
        asset_class="fixture",
        confidence=0.95,
        brand_verified=None,
        model_hint=None,
        size_spec_used=size_spec or derive_retail_size_spec(obj),
        condition_grade="unknown",
        matched_candidates=[],
        rationale="建筑嵌入式硬装构件（橱柜/操作台面等），不计入独立零售动产估值。",
        model="rule_fixture_gate",
    )


class OpenAIVLMObjectValuator:
    """OpenAI-compatible HTTP VLM valuator (works with local vLLM / SGLang serving Qwen4)."""

    def __init__(
        self,
        api_base: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        reasoning_effort: str = "low",
        timeout_s: float = 180.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s

    def estimate_object(
        self,
        obj: ObjectInstance,
        images: list[Image.Image],
        scene_context: str,
        *,
        currency: str = "CNY",
        max_tokens: int = 1536,
        user_verified: bool = False,
    ) -> tuple[PriceEstimate, dict[str, Any], str]:
        size_spec = derive_retail_size_spec(obj)
        user_text = build_valuation_user_prompt(
            obj,
            size_spec,
            scene_context,
            currency=currency,
            num_images=len(images),
            user_verified=user_verified,
        )
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _pil_to_data_url(im)}} for im in images
        ]
        content.append({"type": "text", "text": user_text})

        def _call_once(effort: str) -> tuple[dict[str, Any], str]:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": VALUATION_SYSTEM_PROMPT},
                    {"role": "user", "content": content},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "chat_template_kwargs": {
                    "reasoning_effort": effort,
                    "enable_thinking": effort != "off",
                },
            }
            req = urllib.request.Request(
                f"{self.api_base}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            raw = str(msg.get("content") or "").strip()
            if not raw and msg.get("reasoning_content"):
                raw = str(msg["reasoning_content"]).strip()
            return parse_vlm_json(raw), raw

        parsed, raw_out = _call_once(self.reasoning_effort)
        # If thinking truncated before emitting valid JSON, retry once directly without thinking.
        if not parsed and self.reasoning_effort != "off":
            parsed, raw_out = _call_once("off")
        estimate = sanitize_price_estimate(
            parsed,
            currency=currency,
            size_spec=size_spec,
            model_name=self.model,
            offline_mode=True,
        )
        return estimate, parsed, raw_out


_BRAND_MODEL_PRIORS: tuple[tuple[tuple[str, ...], tuple[str, ...], str, str, str, float, float, float, float], ...] = (
    # (brand_kws, model_kws, canonical_brand, model_label, asset_class, low, med, high, conf)
    (("bambu", "拓竹"), ("h2d",), "Bambu Lab", "H2D", "equipment", 12000, 14800, 18500, 0.76),
    (("bambu", "拓竹"), ("x1c", "x1 carbon", "x1-carbon"), "Bambu Lab", "X1 Carbon", "equipment", 6800, 8800, 11800, 0.78),
    (("bambu", "拓竹"), ("h2s",), "Bambu Lab", "H2S", "equipment", 6500, 7800, 10500, 0.74),
    (("bambu", "拓竹"), ("p1s",), "Bambu Lab", "P1S", "equipment", 3400, 4400, 5800, 0.74),
    (("bambu", "拓竹"), ("p1p",), "Bambu Lab", "P1P", "equipment", 2600, 3400, 4400, 0.72),
    (("bambu", "拓竹"), ("a1 mini", "a1mini"), "Bambu Lab", "A1 mini", "equipment", 1200, 1650, 2300, 0.74),
    (("bambu", "拓竹"), ("a1",), "Bambu Lab", "A1", "equipment", 1800, 2400, 3400, 0.72),
    (("bambu", "拓竹"), (), "Bambu Lab", "", "equipment", 2600, 5200, 9500, 0.62),
    (("creality", "创想三维"), ("k2", "k1 max", "k1max"), "Creality", "K1/K2", "equipment", 3200, 4600, 6800, 0.68),
    (("creality", "创想三维"), ("k1",), "Creality", "K1", "equipment", 1800, 2500, 3500, 0.68),
    (("creality", "创想三维"), (), "Creality", "", "equipment", 1200, 2400, 4500, 0.58),
    (("prusa",), ("xl",), "Prusa", "XL", "equipment", 14000, 18500, 26000, 0.70),
    (("prusa",), (), "Prusa", "", "equipment", 4500, 6800, 9500, 0.62),
    (("anycubic", "纵维立方", "elegoo", "爱乐酷", "flashforge", "闪铸"), (), "", "", "equipment", 1400, 2600, 4500, 0.58),
    (("apple", "苹果", "macbook"), ("macbook pro",), "Apple", "MacBook Pro", "electronics", 11500, 14999, 21000, 0.72),
    (("apple", "苹果", "macbook"), ("macbook air",), "Apple", "MacBook Air", "electronics", 6500, 8200, 10800, 0.72),
    (("apple", "苹果", "imac"), ("imac",), "Apple", "iMac", "electronics", 9500, 11800, 15500, 0.70),
    (("apple", "苹果", "ipad"), ("ipad pro",), "Apple", "iPad Pro", "electronics", 6500, 8400, 11500, 0.70),
    (("apple", "苹果", "ipad"), ("ipad",), "Apple", "iPad", "electronics", 2600, 3800, 5600, 0.64),
    (("dell", "戴尔"), ("xps",), "Dell", "XPS", "electronics", 7200, 9800, 14000, 0.68),
    (("alienware", "外星人"), (), "Alienware", "", "electronics", 11000, 15500, 22000, 0.65),
    (("thinkpad",), (), "ThinkPad", "", "electronics", 4800, 7500, 12500, 0.62),
    (("dyson", "戴森"), (), "Dyson", "", "appliance", 2200, 3400, 5200, 0.64),
    (("cuisinart", "美膳雅"), ("烤面包", "多士炉", "toaster"), "Cuisinart", "Toaster", "appliance", 320, 520, 880, 0.62),
    (("delonghi", "德龙"), ("咖啡", "coffee", "espresso"), "DeLonghi", "Coffee Machine", "appliance", 1800, 3600, 6800, 0.60),
    (("herman miller", "赫曼米勒"), (), "Herman Miller", "", "furniture", 6500, 9800, 14500, 0.66),
    (("unitree", "宇树"), ("g1", "h1", "go2", "机器", "robot"), "Unitree", "Robot", "equipment", 10000, 35000, 99000, 0.55),
)

_KNOWN_MAINSTREAM_BRANDS = (
    "dell", "戴尔", "lenovo", "联想", "hp", "惠普", "asus", "华硕", "acer", "宏碁", "huawei", "华为",
    "xiaomi", "小米", "sony", "索尼", "samsung", "三星", "lg", "hisense", "海信", "tcl", "philips", "飞利浦",
    "panasonic", "松下", "midea", "美的", "haier", "海尔", "gree", "格力", "bosch", "博世", "siemens", "西门子",
    "ikea", "宜家", "muji", "无印良品", "bose", "jbl", "marshall", "sonos", "logitech", "罗技", "razer", "雷蛇",
    "canon", "佳能", "epson", "爱普生", "brother", "兄弟", "cuisinart", "美膳雅", "smeg", "breville", "nespresso",
)

_RESALE_FACTOR_BY_CLASS: dict[str, tuple[float, float]] = {
    "electronics": (0.35, 0.60),
    "equipment": (0.45, 0.68),
    "appliance": (0.32, 0.55),
    "furniture": (0.30, 0.55),
    "decor": (0.20, 0.42),
    "daily_goods": (0.18, 0.38),
    "packaging_or_waste": (0.0, 0.0),
    "fixture": (0.0, 0.0),
    "other": (0.25, 0.50),
}


def _round_nice_cny(val: float) -> float:
    if val <= 0:
        return 0.0
    if val < 50:
        return float(int(round(val / 5.0) * 5))
    if val < 300:
        return float(int(round(val / 10.0) * 10))
    if val < 2000:
        return float(int(round(val / 50.0) * 50))
    return float(int(round(val / 100.0) * 100))


def estimate_object_offline_heuristic(
    obj: ObjectInstance,
    *,
    currency: str = "CNY",
) -> PriceEstimate:
    """Instant, zero-GPU, 3D-grounded offline price estimator for interactive re-valuation.

    Used automatically when the user edits an object's name/category/brand/description
    and no local VLM server (`--vlm-api-base`) is running, or as a graceful fallback.
    """
    p = obj.profile
    ex = obj.extra or {}
    name_zh = str(ex.get("name_zh") or "").strip()
    desc_zh = str(ex.get("description_zh") or "").strip()
    size_spec = derive_retail_size_spec(obj)
    w_cm, d_cm, h_cm = obb_world_wdh_cm(obj)
    ext_sorted = sorted([w_cm, d_cm, h_cm], reverse=True)
    longest_cm, mid_cm = ext_sorted[0], ext_sorted[1]
    span_m = max(w_cm, d_cm) / 100.0
    outer_vol_l = (w_cm * d_cm * h_cm) / 1000.0

    # Primary text prioritizes user-edited name, fine-grained name, brand, OCR, and descriptions
    # over coarse Stage-2 category so correcting e.g. 'microwave' -> '3D printer' takes effect immediately.
    primary_blob = " ".join(
        [name_zh, p.fine_grained_name or "", p.brand or "", " ".join(p.ocr_text or []), desc_zh, p.description or ""]
    ).lower()
    full_blob = f"{primary_blob} {(p.category or '').lower()}"
    mat_blob = f"{(p.material or '').lower()} {primary_blob}"
    display_label = name_zh or p.fine_grained_name or p.category

    # 1. Architectural built-in fixture check
    if is_architectural_fixture(obj) or (
        obj.mobility == "static"
        and any(k in primary_blob for k in ("嵌入式", "吊柜", "地柜", "操作台面", "墙沿", "踢脚线", "built-in", "countertop", "worktop"))
        and not any(k in primary_blob for k in ("电视", "tv", "音箱", "soundbar", "镜", "mirror", "窗帘", "curtain", "打印", "printer"))
    ):
        return make_fixture_price_estimate(obj, currency=currency, size_spec=size_spec)

    # 2. Packaging / cardboard shipping boxes / company award posters guard
    if (
        any(k in primary_blob for k in ("瓦楞纸箱", "快递纸箱", "快递箱", "纸板储物箱", "shipping box", "shipping carton", "cardboard box"))
        or (any(k in primary_blob for k in ("纸箱", "空纸盒", "外包装盒")) and not any(k in primary_blob for k in ("打印", "电脑", "电视", "微波炉", "音箱")))
    ):
        return PriceEstimate(
            currency=currency.upper(),
            replacement_low=0.0,
            replacement_median=10.0,
            replacement_high=25.0,
            resale_low=0.0,
            resale_high=0.0,
            pricing_tier="negligible_or_packaging",
            asset_class="packaging_or_waste",
            confidence=0.72,
            brand_verified=None,
            model_hint=None,
            size_spec_used=size_spec,
            condition_grade="unknown",
            rationale=f"识别为包装纸箱（{display_label}，{size_spec}），按空纸箱/包装物计价，不计品牌溢价。",
            model="offline_3d_prior",
        )

    if any(k in primary_blob for k in ("奖状海报", "表彰海报", "荣誉证书", "员工表彰", "品牌海报", "award poster", "award certificate")):
        return PriceEstimate(
            currency=currency.upper(),
            replacement_low=0.0,
            replacement_median=15.0,
            replacement_high=30.0,
            resale_low=0.0,
            resale_high=0.0,
            pricing_tier="negligible_or_packaging",
            asset_class="packaging_or_waste",
            confidence=0.62,
            brand_verified=None,
            model_hint=None,
            size_spec_used=size_spec,
            condition_grade="unknown",
            rationale=f"识别为内部宣传/荣誉海报印刷品（{display_label}），仅按打印制作成本估价，不计入零售动产总值。",
            model="offline_3d_prior",
        )

    # 3. Specific brand + model lookup (highest offline precision)
    for brand_kws, model_kws, c_brand, m_label, a_cls, lo, med, hi, conf in _BRAND_MODEL_PRIORS:
        if any(bk in primary_blob for bk in brand_kws):
            if not model_kws or any(mk in primary_blob for mk in model_kws):
                # Extra guard: Bambu/Creality/Prusa only applies when object isn't clearly a non-printer
                if a_cls == "equipment" and c_brand in {"Bambu Lab", "Creality", "Prusa"}:
                    if any(non_p in primary_blob for non_p in ("微波炉", "microwave", "花盆", "纸箱", "海报")) and not any(
                        pr in primary_blob for pr in ("3d", "打印", "printer", "x1", "h2s", "h2d", "p1s", "p1p", "a1")
                    ):
                        continue
                r_lo_f, r_hi_f = _RESALE_FACTOR_BY_CLASS.get(a_cls, (0.35, 0.60))
                b_ver = c_brand or p.brand
                m_hint = m_label or None
                tag_bm = f"{b_ver} {m_hint}".strip() if b_ver else display_label
                return PriceEstimate(
                    currency=currency.upper(),
                    replacement_low=float(lo),
                    replacement_median=float(med),
                    replacement_high=float(hi),
                    resale_low=_round_nice_cny(lo * r_lo_f),
                    resale_high=_round_nice_cny(hi * r_hi_f),
                    pricing_tier="brand_category_prior",
                    asset_class=a_cls,  # type: ignore[arg-type]
                    confidence=conf,
                    brand_verified=b_ver,
                    model_hint=m_hint,
                    size_spec_used=size_spec,
                    condition_grade="good_used",
                    rationale=f"根据更新后的名称/品牌信息（{tag_bm}）与 3D 尺寸（{size_spec}）匹配离线品类先验价；点击「联网搜价」可核对实时电商价格。",
                    model="offline_3d_prior",
                )

    # 4. Category + 3D physical size scaling rules (search primary_blob first, then full_blob)
    def _match_category(blob: str) -> tuple[str, float, float, float, str] | None:
        # 3D printers BEFORE microwaves/printers!
        if any(k in blob for k in ("3d打印", "3d 打印", "3d printer", "fdm", "光固化打印")):
            if longest_cm >= 38 or any(k in blob for k in ("封闭", "enclosed", "多色", "ams", "corexy")):
                return ("equipment", 1800, 3200, 5200, "封闭/中大尺寸桌面 3D 打印机")
            return ("equipment", 1000, 1800, 3000, "紧凑型桌面 3D 打印机")

        if any(k in blob for k in ("笔记本", "laptop", "notebook", "ultrabook")):
            if any(k in blob for k in ("游戏本", "工作站", "gaming", "workstation")):
                return ("electronics", 5500, 8200, 12500, "高性能游戏/工作站笔记本")
            return ("electronics", 3000, 4500, 6800, "主流消费/办公笔记本电脑")

        if any(k in blob for k in ("台式电脑主机", "电脑主机", "工作站主机", "desktop pc", "pc tower")):
            if any(k in blob for k in ("空机箱", "pc case", "chassis")):
                return ("electronics", 200, 380, 680, "台式机箱")
            return ("electronics", 2600, 4600, 8000, "台式电脑主机（不含未知内部高端独显溢价）")

        if any(k in blob for k in ("电视", "television")) or re.search(r"\btv\b", blob):
            diag = min(math.hypot(longest_cm, mid_cm) / 2.54, (longest_cm / 0.8716) / 2.54 * 1.15)
            if diag >= 70:
                return ("electronics", 3600, 5800, 9500, f"大屏电视（约 {diag:.0f} 英寸级）")
            if diag >= 58:
                return ("electronics", 2200, 3600, 6000, f"中大屏电视（约 {diag:.0f} 英寸级）")
            if diag >= 45:
                return ("electronics", 1300, 2300, 3800, f"主流智能电视（约 {diag:.0f} 英寸级）")
            return ("electronics", 850, 1450, 2300, "中小尺寸平板电视")

        if any(k in blob for k in ("显示器", "monitor", "display")):
            diag = min(math.hypot(longest_cm, mid_cm) / 2.54, (longest_cm / 0.8716) / 2.54 * 1.15)
            curved = any(k in blob for k in ("曲面", "curved", "oled", "4k"))
            mult = 1.25 if curved else 1.0
            if diag >= 31:
                return ("electronics", 1100 * mult, 1900 * mult, 3400 * mult, f"大尺寸显示器（约 {diag:.0f} 英寸级）")
            if diag >= 25:
                return ("electronics", 650 * mult, 1100 * mult, 1900 * mult, f"主流 27 英寸级显示器")
            return ("electronics", 450 * mult, 780 * mult, 1300 * mult, "紧凑型办公显示器")

        if any(k in blob for k in ("打印机", "laser printer", "inkjet", "printer")):
            return ("electronics", 500, 950, 1800, "办公/家用桌面打印机")

        if any(k in blob for k in ("投影仪", "projector")):
            return ("electronics", 1200, 2600, 5200, "家用/办公投影仪")

        if any(k in blob for k in ("音箱", "音响", "soundbar", "speaker")):
            if longest_cm >= 75:
                return ("electronics", 350, 750, 1600, "长条形回音壁/大型音箱")
            return ("electronics", 150, 420, 950, "桌面/蓝牙音箱")

        if any(k in blob for k in ("键盘", "keyboard")):
            return ("electronics", 60, 150, 380, "电脑键盘")

        if any(k in blob for k in ("鼠标", "mouse")):
            return ("electronics", 40, 120, 320, "电脑鼠标")

        if any(k in blob for k in ("插排", "插线板", "power strip")):
            return ("electronics", 20, 40, 80, "多孔位电源插排")

        if any(k in blob for k in ("冰箱", "refrigerator", "fridge")):
            if h_cm >= 150:
                return ("appliance", 2000, 3600, 6800, "立式家用冰箱")
            return ("appliance", 550, 950, 1600, "小型/迷你冰箱")

        if any(k in blob for k in ("洗衣机", "washing machine", "washer")) and not any(k in blob for k in ("地垫", "地花", "mat", "medallion")):
            return ("appliance", 1200, 2200, 4200, "家用洗衣机")

        if any(k in blob for k in ("洗碗机", "dishwasher")):
            return ("appliance", 2200, 3800, 6500, "家用洗碗机")

        if any(k in blob for k in ("微波炉", "microwave")):
            return ("appliance", 320, 560, 950, f"台式微波炉（外体积约 {outer_vol_l:.0f}L）")

        if any(k in blob for k in ("烤箱", "空气炸锅", "oven", "air fryer")):
            if outer_vol_l >= 80:
                return ("appliance", 1800, 3400, 6200, "大容量/嵌入式烤箱")
            return ("appliance", 260, 520, 1100, "台式电烤箱/空气炸锅")

        if any(k in blob for k in ("烤面包", "多士炉", "toaster")):
            return ("appliance", 120, 260, 550, "台式烤面包机/多士炉")

        if any(k in blob for k in ("咖啡机", "coffee maker", "espresso")):
            return ("appliance", 350, 900, 2400, "家用咖啡机")

        if any(k in blob for k in ("空气净化", "加湿器", "除湿机", "吸尘器", "扫地机", "purifier", "vacuum")):
            return ("appliance", 450, 1100, 2600, "家用环境/清洁电器")

        if any(k in blob for k in ("水壶", "电热水壶", "kettle")):
            return ("appliance", 80, 180, 380, "家用烧水壶")

        if any(k in blob for k in ("沙发", "sofa", "couch")):
            if span_m >= 2.0:
                return ("furniture", 2200, 4200, 8200, f"三人位/大尺寸沙发（宽约 {span_m:.2f}m）")
            if span_m >= 1.3:
                return ("furniture", 1200, 2300, 4500, f"双人位沙发（宽约 {span_m:.2f}m）")
            return ("furniture", 550, 1100, 2200, "单人休闲沙发")

        if any(k in blob for k in ("单人床", "双人床", "床架", "bed")) and not any(k in blob for k in ("床头柜", "nightstand")):
            if span_m >= 1.5 and min(w_cm, d_cm) >= 135:
                return ("furniture", 1400, 2800, 5500, "双人床")
            return ("furniture", 800, 1500, 2800, "单人床")

        if any(k in blob for k in ("展示柜", "酒柜", "玻璃门柜", "display cabinet")):
            return ("furniture", 550, 1050, 2000, f"玻璃门展示柜（高约 {h_cm:.0f}cm）")

        if any(k in blob for k in ("衣柜", "wardrobe")):
            return ("furniture", 1200, 2400, 4800, "立式衣柜")

        if any(k in blob for k in ("抽屉柜", "斗柜", "床头柜", "玄关柜", "餐边柜", "立柜", "柜", "cabinet", "dresser", "nightstand")):
            if h_cm >= 120 or span_m >= 1.2:
                return ("furniture", 450, 900, 1800, f"中大型储物柜（{w_cm:.0f}×{d_cm:.0f}×{h_cm:.0f}cm）")
            return ("furniture", 220, 480, 950, "小型储物/抽屉柜")

        if any(k in blob for k in ("办公椅", "转椅", "老板椅", "人体工学椅", "office chair", "gaming chair")):
            return ("furniture", 300, 680, 1500, "办公/人体工学转椅")

        if any(k in blob for k in ("椅子", "餐椅", "靠背椅", "椅", "chair", "stool", "凳")):
            return ("furniture", 150, 360, 780, "家用/办公座椅")

        if any(k in blob for k in ("工作台", "办公桌", "电脑桌", "书桌", "餐桌", "茶几", "桌", "table", "desk")):
            if span_m >= 1.6:
                return ("furniture", 350, 750, 1600, f"大尺寸桌/工作台（长约 {span_m:.2f}m）")
            if span_m >= 1.0:
                return ("furniture", 220, 480, 1050, f"标准尺寸桌/书桌（长约 {span_m:.2f}m）")
            return ("furniture", 120, 280, 620, "小型边桌/茶几")

        if any(k in blob for k in ("书架", "置物架", "储物架", "搁板", "货架", "bookshelf", "shelf", "rack")):
            if h_cm >= 110 or span_m >= 1.1:
                return ("furniture", 180, 420, 900, "中大型书架/储物架")
            return ("furniture", 45, 110, 260, "小型壁挂搁板/储物架")

        if any(k in blob for k in ("落地镜", "穿衣镜", "壁挂镜", "镜", "mirror")):
            if max(w_cm, h_cm) >= 120:
                return ("furniture", 180, 380, 750, "落地穿衣镜")
            return ("decor", 90, 200, 420, "壁挂/桌面装饰镜")

        if any(k in blob for k in ("窗帘", "纱帘", "curtain")):
            return ("decor", 80, 200, 450, "家用窗帘/纱帘")

        if any(k in blob for k in ("地毯", "地垫", "rug", "mat")):
            if span_m >= 1.5:
                return ("decor", 150, 380, 850, "中大型室内地毯")
            return ("daily_goods", 30, 80, 180, "入户/办公地垫")

        if any(k in blob for k in ("盆栽", "绿植", "天堂鸟", "potted plant", "plant")):
            if h_cm >= 90:
                return ("decor", 120, 260, 480, "大型落地盆栽/仿真绿植")
            return ("decor", 35, 85, 180, "小型桌面盆栽")

        if any(k in blob for k in ("花盆", "pot")):
            return ("daily_goods", 35, 90, 200, "落地/桌面花盆")

        if any(k in blob for k in ("台灯", "落地灯", "吊灯", "lamp")):
            return ("decor", 80, 220, 550, "室内照明灯具")

        if any(k in blob for k in ("肌酸", "蛋白粉", "补剂", "creatine", "supplement")):
            return ("daily_goods", 60, 115, 220, "运动营养补充剂")

        if any(k in blob for k in ("毛毯", "绒毯", "枕", "抱枕", "blanket", "pillow")):
            return ("daily_goods", 45, 110, 240, "家纺毛毯/枕头")

        if any(k in blob for k in ("晾衣架", "dish rack", "drying rack")):
            return ("daily_goods", 35, 70, 140, "家用晾衣/沥水架")

        if any(k in blob for k in ("储物盒", "收纳盒", "storage box", "organizer")):
            return ("daily_goods", 20, 45, 95, "日用塑料/布艺收纳盒")

        if any(k in blob for k in ("相框", "画框", "装饰画", "海报", "book", "poster", "frame")):
            return ("decor", 20, 55, 150, "相框/印刷品/装饰摆件")

        if any(k in blob for k in ("食品", "零食", "饮料", "瓶", "food", "snack", "bottle", "cup", "mug")):
            return ("daily_goods", 15, 35, 80, "日常食品饮料/饮具")

        return None

    matched = _match_category(primary_blob) or _match_category(full_blob)
    if matched is None:
        a_cls, lo, med, hi, desc_cat = ("other", 50.0, 150.0, 400.0, f"通用室内物品（{display_label}）")
    else:
        a_cls, lo, med, hi, desc_cat = matched

    # Material / craftsmanship multipliers (mainly for furniture & decor)
    mat_note = ""
    if a_cls in {"furniture", "decor"}:
        if any(m in mat_blob for m in ("实木", "胡桃木", "橡木", "柚木", "solid wood", "walnut", "oak")):
            lo, med, hi = lo * 1.25, med * 1.30, hi * 1.35
            mat_note = "（实木材质上浮）"
        elif any(m in mat_blob for m in ("真皮", "牛皮", "genuine leather")):
            lo, med, hi = lo * 1.30, med * 1.35, hi * 1.40
            mat_note = "（皮质材质上浮）"

    # Brand tier boost when user specifies a verified brand
    brand_verified = p.brand.strip() if (p.brand and p.brand.strip()) else None
    is_known_brand = bool(brand_verified and any(b in brand_verified.lower() for b in _KNOWN_MAINSTREAM_BRANDS))
    if brand_verified:
        mult = 1.20 if is_known_brand else 1.10
        lo, med, hi = lo * mult, med * mult, hi * mult
        tier = "brand_category_prior"
        conf = 0.56 if is_known_brand else 0.48
    else:
        tier = "vlm_prior"
        conf = 0.42

    lo = _round_nice_cny(lo)
    med = _round_nice_cny(med)
    hi = max(_round_nice_cny(hi), med)
    lo = min(lo, med)
    r_lo_f, r_hi_f = _RESALE_FACTOR_BY_CLASS.get(a_cls, (0.30, 0.55))

    brand_note = f"、品牌「{brand_verified}」" if brand_verified else ""
    return PriceEstimate(
        currency=currency.upper(),
        replacement_low=lo,
        replacement_median=med,
        replacement_high=hi,
        resale_low=_round_nice_cny(lo * r_lo_f),
        resale_high=_round_nice_cny(hi * r_hi_f),
        pricing_tier=tier,  # type: ignore[arg-type]
        asset_class=a_cls,  # type: ignore[arg-type]
        confidence=conf,
        brand_verified=brand_verified,
        model_hint=None,
        size_spec_used=size_spec,
        condition_grade="good_used",
        rationale=(
            f"已按更新后的物体属性（{display_label}{brand_note}）归类为{desc_cat}{mat_note}，"
            f"结合 3D 尺寸（{size_spec}）重新估算离线参考价；可点击「联网搜价」获取实时电商价。"
        ),
        model="offline_3d_prior",
    )


def revalue_object_offline(
    obj: ObjectInstance,
    scene_map: SceneMap,
    map_dir: Path,
    *,
    stage4_dir: Path | None = None,
    vlm_api_base: str = "",
    vlm_api_model: str = "",
    currency: str = "CNY",
    user_verified: bool = True,
    vlm_timeout_s: float = 25.0,
) -> tuple[PriceEstimate, str]:
    """Re-estimate an object's offline price after semantic edits.

    Prefers the configured local Qwen4 OpenAI-compatible VLM endpoint (`vlm_api_base` or
    `SCENEDEX_VLM_API_BASE`) with `user_verified=True`; falls back seamlessly to the
    instant 3D-grounded offline prior (`estimate_object_offline_heuristic`) when no
    VLM server is running or reachable.
    """
    if is_architectural_fixture(obj):
        return make_fixture_price_estimate(obj, currency=currency), "rule_fixture_gate"

    api_base = (vlm_api_base or os.environ.get("SCENEDEX_VLM_API_BASE") or "").strip()
    api_model = (vlm_api_model or os.environ.get("SCENEDEX_VLM_API_MODEL") or "Qwen4-35B-A3B-FP8").strip()

    if api_base:
        try:
            s4 = stage4_dir if stage4_dir is not None else auto_discover_stage4_dir(map_dir)
            imgs, _ = collect_valuation_images(obj, map_dir, stage4_dir=s4, max_crops=2)
            scene_ctx = build_scene_context_line(scene_map)
            valuator = OpenAIVLMObjectValuator(
                api_base,
                api_model,
                reasoning_effort="off",
                timeout_s=vlm_timeout_s,
            )
            pe, parsed, _ = valuator.estimate_object(
                obj,
                imgs,
                scene_ctx,
                currency=currency,
                max_tokens=768,
                user_verified=user_verified,
            )
            if parsed and (pe.replacement_median is not None or pe.pricing_tier == "non_retail_fixture"):
                return pe, f"qwen4_vlm:{api_model}"
        except Exception:
            pass

    return estimate_object_offline_heuristic(obj, currency=currency), "offline_3d_prior"


def summarize_scene_valuation(
    scene_map: SceneMap,
    *,
    currency: str = "CNY",
    mode: str = "offline_vlm",
    model_name: str = "",
) -> dict[str, Any]:
    """Aggregate per-object PriceEstimate records into a scene-level valuation summary."""
    movable_low = 0.0
    movable_med = 0.0
    movable_high = 0.0
    resale_low = 0.0
    resale_high = 0.0

    valued_movable_count = 0
    fixture_count = 0
    packaging_count = 0
    unvalued_count = 0
    brand_grounded_count = 0
    confs: list[float] = []

    by_class: dict[str, dict[str, Any]] = {}
    by_tier: dict[str, int] = {}
    ranked_items: list[dict[str, Any]] = []

    for obj in scene_map.objects:
        pe = obj.profile.price_estimate
        if pe is None:
            unvalued_count += 1
            continue

        by_tier[pe.pricing_tier] = by_tier.get(pe.pricing_tier, 0) + 1

        if pe.pricing_tier == "non_retail_fixture" or pe.asset_class == "fixture":
            fixture_count += 1
            continue

        if pe.pricing_tier == "negligible_or_packaging" or pe.asset_class == "packaging_or_waste":
            packaging_count += 1
            # Still record under by_class for transparency, but exclude from main retail asset totals
            cls_rec = by_class.setdefault(
                pe.asset_class,
                {
                    "label_zh": ASSET_CLASS_ZH.get(pe.asset_class, pe.asset_class),
                    "count": 0,
                    "replacement_low": 0.0,
                    "replacement_median": 0.0,
                    "replacement_high": 0.0,
                    "included_in_movable_total": False,
                },
            )
            cls_rec["count"] += 1
            cls_rec["replacement_low"] = round(cls_rec["replacement_low"] + (pe.replacement_low or 0.0), 2)
            cls_rec["replacement_median"] = round(cls_rec["replacement_median"] + (pe.replacement_median or 0.0), 2)
            cls_rec["replacement_high"] = round(cls_rec["replacement_high"] + (pe.replacement_high or 0.0), 2)
            continue

        valued_movable_count += 1
        lo = pe.replacement_low or 0.0
        med = pe.replacement_median if pe.replacement_median is not None else 0.5 * (lo + (pe.replacement_high or lo))
        hi = pe.replacement_high or med
        rlo = pe.resale_low or 0.0
        rhi = pe.resale_high or rlo

        movable_low += lo
        movable_med += med
        movable_high += hi
        resale_low += rlo
        resale_high += rhi
        confs.append(pe.confidence)

        if pe.brand_verified or pe.pricing_tier in {"exact_sku", "brand_category_prior"}:
            brand_grounded_count += 1

        cls_rec = by_class.setdefault(
            pe.asset_class,
            {
                "label_zh": ASSET_CLASS_ZH.get(pe.asset_class, pe.asset_class),
                "count": 0,
                "replacement_low": 0.0,
                "replacement_median": 0.0,
                "replacement_high": 0.0,
                "included_in_movable_total": True,
            },
        )
        cls_rec["count"] += 1
        cls_rec["replacement_low"] = round(cls_rec["replacement_low"] + lo, 2)
        cls_rec["replacement_median"] = round(cls_rec["replacement_median"] + med, 2)
        cls_rec["replacement_high"] = round(cls_rec["replacement_high"] + hi, 2)

        ranked_items.append(
            {
                "instance_id": obj.instance_id,
                "fine_grained_name": obj.profile.fine_grained_name,
                "name_zh": str((obj.extra or {}).get("name_zh") or ""),
                "asset_class": pe.asset_class,
                "pricing_tier": pe.pricing_tier,
                "brand_verified": pe.brand_verified,
                "model_hint": pe.model_hint,
                "replacement_low": round(lo, 2),
                "replacement_median": round(med, 2),
                "replacement_high": round(hi, 2),
                "resale_low": round(rlo, 2),
                "resale_high": round(rhi, 2),
                "confidence": pe.confidence,
                "rationale": pe.rationale,
            }
        )

    ranked_items.sort(key=lambda r: r["replacement_median"], reverse=True)
    sorted_by_class = dict(sorted(by_class.items(), key=lambda kv: -kv[1]["replacement_median"]))

    return {
        "scene_id": scene_map.scene_id,
        "dataset": scene_map.dataset,
        "mode": mode,
        "model": model_name,
        "currency": currency.upper(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "total_objects": len(scene_map.objects),
            "valued_movable_assets": valued_movable_count,
            "brand_grounded_assets": brand_grounded_count,
            "non_retail_fixtures": fixture_count,
            "packaging_or_negligible": packaging_count,
            "unvalued": unvalued_count,
        },
        "movable_replacement_total": {
            "low": round(movable_low, 2),
            "median": round(movable_med, 2),
            "high": round(movable_high, 2),
        },
        "movable_resale_total": {
            "low": round(resale_low, 2),
            "high": round(resale_high, 2),
        },
        "avg_confidence": round(sum(confs) / len(confs), 3) if confs else 0.0,
        "by_tier": by_tier,
        "by_asset_class": sorted_by_class,
        "top_value_objects": ranked_items[:12],
    }


def _fmt_money(amount: float | None, currency: str) -> str:
    sym = "¥" if currency.upper() == "CNY" else ("$" if currency.upper() == "USD" else f"{currency.upper()} ")
    if amount is None:
        return "—"
    if amount >= 100:
        return f"{sym}{amount:,.0f}"
    return f"{sym}{amount:,.1f}".rstrip("0").rstrip(".")


def render_valuation_html(
    scene_map: SceneMap,
    summary: dict[str, Any],
    out_dir: Path,
    thumb_rel_map: dict[str, str],
) -> Path:
    """Render an interactive dark-mode HTML indoor asset valuation dashboard."""
    cur = summary.get("currency", "CNY")
    rep = summary["movable_replacement_total"]
    res = summary["movable_resale_total"]
    cnt = summary["counts"]

    # Class breakdown rows
    cls_rows: list[str] = []
    tot_med = max(rep["median"], 1.0)
    for cls_key, rec in summary.get("by_asset_class", {}).items():
        pct = min(100.0, (rec["replacement_median"] / tot_med) * 100.0) if rec.get("included_in_movable_total") else 0.0
        note = "" if rec.get("included_in_movable_total") else ' <span class="muted">(不计入动产总计)</span>'
        cls_rows.append(
            f"<tr>"
            f"<td><b>{html.escape(rec['label_zh'])}</b> <span class='muted'>({html.escape(cls_key)})</span>{note}</td>"
            f"<td>{rec['count']}</td>"
            f"<td>{_fmt_money(rec['replacement_low'], cur)} – {_fmt_money(rec['replacement_high'], cur)}</td>"
            f"<td><b>{_fmt_money(rec['replacement_median'], cur)}</b></td>"
            f"<td><div class='bar-wrap'><div class='bar' style='width:{pct:.1f}%'></div></div> {pct:.1f}%</td>"
            f"</tr>"
        )

    # Sort cards by median value descending (fixtures & packaging at bottom)
    def _sort_key(o: ObjectInstance) -> tuple[int, float]:
        pe = o.profile.price_estimate
        if pe is None:
            return (3, 0.0)
        if pe.pricing_tier == "non_retail_fixture":
            return (2, 0.0)
        if pe.pricing_tier == "negligible_or_packaging":
            return (1, -(pe.replacement_median or 0.0))
        return (0, -(pe.replacement_median or 0.0))

    cards_html: list[str] = []
    for obj in sorted(scene_map.objects, key=_sort_key):
        iid = obj.instance_id
        p = obj.profile
        pe = p.price_estimate
        name_zh = str((obj.extra or {}).get("name_zh") or "")
        thumb_rel = thumb_rel_map.get(iid, "")

        if pe is None:
            price_block = '<div class="price muted">未估值</div>'
            tier_cls = "vlm_prior"
            cls_tag = "other"
            badges = [f'<span class="badge">{html.escape(p.category)}</span>']
            rationale_html = ""
            size_str = derive_retail_size_spec(obj)
            resale_str = "—"
            conf_str = "—"
        else:
            tier_cls = pe.pricing_tier
            cls_tag = pe.asset_class
            size_str = pe.size_spec_used or derive_retail_size_spec(obj)
            conf_str = f"{int(round(pe.confidence * 100))}%"
            if pe.pricing_tier == "non_retail_fixture":
                price_block = '<div class="price fixture">固定硬装 · 不计零售动产</div>'
                resale_str = "—"
            else:
                price_block = (
                    f'<div class="price">{_fmt_money(pe.replacement_low, cur)} – {_fmt_money(pe.replacement_high, cur)} '
                    f'<span class="med">(中位 {_fmt_money(pe.replacement_median, cur)})</span></div>'
                )
                resale_str = f"{_fmt_money(pe.resale_low, cur)} – {_fmt_money(pe.resale_high, cur)}"
            badges = [
                f'<span class="badge cls">{html.escape(ASSET_CLASS_ZH.get(pe.asset_class, pe.asset_class))}</span>',
                f'<span class="badge tier-{html.escape(pe.pricing_tier)}">{html.escape(TIER_ZH.get(pe.pricing_tier, pe.pricing_tier))}</span>',
                f'<span class="badge conf">置信度 {conf_str}</span>',
            ]
            if pe.brand_verified:
                btxt = pe.brand_verified + (f" · {pe.model_hint}" if pe.model_hint else "")
                badges.append(f'<span class="badge brand">品牌: {html.escape(btxt)}</span>')
            elif p.brand:
                badges.append(f'<span class="badge ocr">OCR字样: {html.escape(p.brand)}</span>')
            if p.ocr_text:
                badges.append(f'<span class="badge ocr">OCR: {html.escape(" / ".join(p.ocr_text[:3]))}</span>')
            rationale_html = f'<p class="rationale">{html.escape(pe.rationale or "")}</p>'

        img_html = (
            f'<img src="{html.escape(thumb_rel)}" alt="{html.escape(iid)}" />'
            if thumb_rel
            else '<div class="no-img">无独立裁剪图</div>'
        )
        search_blob = " ".join(
            [
                iid,
                p.category,
                p.fine_grained_name,
                name_zh,
                p.brand or "",
                " ".join(p.ocr_text),
                pe.brand_verified if pe and pe.brand_verified else "",
                pe.model_hint if pe and pe.model_hint else "",
                pe.asset_class if pe else "",
                pe.pricing_tier if pe else "",
                pe.rationale if pe and pe.rationale else "",
            ]
        ).lower()

        cards_html.append(
            f"""
            <div class="card" data-tier="{html.escape(tier_cls)}" data-cls="{html.escape(cls_tag)}" data-search="{html.escape(search_blob)}">
              {img_html}
              <div class="body">
                <div class="id-row"><span class="iid">{html.escape(iid)}</span><span class="mob">{html.escape(obj.mobility)}</span></div>
                <h3>{html.escape(name_zh or p.fine_grained_name)}</h3>
                <div class="en">{html.escape(p.fine_grained_name)}</div>
                {price_block}
                <div class="badges">{''.join(badges)}</div>
                <div class="kv"><b>3D 规格：</b>{html.escape(size_str)}</div>
                <div class="kv"><b>二手参考：</b>{html.escape(resale_str)}</div>
                <div class="kv"><b>材质/状态：</b>{html.escape((p.material or '—') + ' | ' + (p.state or '—'))}</div>
                {rationale_html}
              </div>
            </div>"""
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>SceneDex 离线室内资产估值报告 ({html.escape(scene_map.scene_id)})</title>
<style>
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; background: #0a0e18; color: #e8eef8; }}
  header {{ padding: 22px 28px; background: #101727; border-bottom: 1px solid #1f2b44; }}
  h1 {{ margin: 0 0 6px; font-size: 21px; color: #67e8f9; }}
  .sub {{ font-size: 13px; color: #94a3b8; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; padding: 20px 28px 10px; }}
  .kpi {{ background: #121a2c; border: 1px solid #22304d; border-radius: 12px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 12px; color: #94a3b8; margin-bottom: 6px; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; color: #f8fafc; }}
  .kpi .val.hi {{ color: #34d399; }}
  .kpi .hint {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}
  .panel {{ margin: 12px 28px; background: #121a2c; border: 1px solid #22304d; border-radius: 12px; padding: 14px 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #1c2740; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  .bar-wrap {{ display: inline-block; width: 110px; height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; vertical-align: middle; margin-right: 6px; }}
  .bar {{ height: 100%; background: linear-gradient(90deg, #38bdf8, #34d399); }}
  .toolbar {{ padding: 12px 28px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  input, select {{ background: #0f172a; border: 1px solid #2a3a5c; color: #fff; padding: 8px 12px; border-radius: 8px; font-size: 13px; }}
  input {{ width: 280px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(350px, 1fr)); gap: 16px; padding: 8px 28px 36px; }}
  .card {{ background: #121a2c; border: 1px solid #22304d; border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }}
  .card img {{ width: 100%; height: 195px; object-fit: contain; background: #080c14; border-bottom: 1px solid #1c2740; }}
  .no-img {{ width: 100%; height: 110px; display: flex; align-items: center; justify-content: center; background: #080c14; color: #64748b; font-size: 13px; border-bottom: 1px solid #1c2740; }}
  .body {{ padding: 14px 16px; }}
  .id-row {{ display: flex; justify-content: space-between; font-size: 11.5px; color: #94a3b8; margin-bottom: 4px; }}
  h3 {{ margin: 0; font-size: 16px; color: #f8fafc; }}
  .en {{ font-size: 12px; color: #64748b; margin: 2px 0 8px; }}
  .price {{ font-size: 18px; font-weight: 700; color: #34d399; margin-bottom: 8px; }}
  .price .med {{ font-size: 12.5px; font-weight: 500; color: #a7f3d0; }}
  .price.fixture {{ font-size: 14px; color: #94a3b8; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 99px; background: #1e293b; color: #cbd5e1; }}
  .badge.brand {{ background: #3b1d5e; color: #e9d5ff; }}
  .badge.ocr {{ background: #164e63; color: #a5f3fc; }}
  .badge.tier-brand_category_prior {{ background: #064e3b; color: #6ee7b7; }}
  .badge.tier-vlm_prior {{ background: #1e3a5f; color: #93c5fd; }}
  .badge.tier-negligible_or_packaging {{ background: #451a03; color: #fcd34d; }}
  .badge.tier-non_retail_fixture {{ background: #334155; color: #cbd5e1; }}
  .kv {{ font-size: 12.5px; color: #cbd5e1; margin: 3px 0; line-height: 1.45; }}
  .kv b {{ color: #94a3b8; }}
  .rationale {{ font-size: 12.5px; color: #e2e8f0; background: #0b1220; border-left: 3px solid #38bdf8; padding: 8px 10px; border-radius: 6px; margin: 8px 0 0; line-height: 1.5; }}
  .muted {{ color: #94a3b8; }}
</style>
</head>
<body>
<header>
  <h1>SceneDex 离线室内资产估值报告 · Scene {html.escape(scene_map.scene_id)}</h1>
  <div class="sub">模式：{html.escape(summary.get('mode', 'offline_vlm'))} · 模型：{html.escape(summary.get('model', ''))} · 估值口径：主流电商全新重置参考价 ({html.escape(cur)}) + 二手参考区间</div>
</header>
<div class="kpis">
  <div class="kpi">
    <div class="lbl">可移动零售资产 · 全新重置估值区间</div>
    <div class="val hi">{_fmt_money(rep['low'], cur)} – {_fmt_money(rep['high'], cur)}</div>
    <div class="hint">中位总计：{_fmt_money(rep['median'], cur)}（共 {cnt['valued_movable_assets']} 件动产）</div>
  </div>
  <div class="kpi">
    <div class="lbl">可移动资产 · 二手残值参考区间</div>
    <div class="val">{_fmt_money(res['low'], cur)} – {_fmt_money(res['high'], cur)}</div>
    <div class="hint">综合平均置信度：{int(round(summary['avg_confidence'] * 100))}%</div>
  </div>
  <div class="kpi">
    <div class="lbl">品牌 / 型号强依据命中</div>
    <div class="val">{cnt['brand_grounded_assets']} / {cnt['valued_movable_assets']}</div>
    <div class="hint">其余按 3D 物理尺寸 + 材质外观先验估价</div>
  </div>
  <div class="kpi">
    <div class="lbl">自动分流排除项</div>
    <div class="val">{cnt['non_retail_fixtures']} 硬装 · {cnt['packaging_or_negligible']} 包装/海报</div>
    <div class="hint">总检出 3D 实例：{cnt['total_objects']} 个</div>
  </div>
</div>
<div class="panel">
  <table>
    <thead><tr><th>资产类别</th><th>件数</th><th>全新估值区间</th><th>中位合计</th><th>占动产总值</th></tr></thead>
    <tbody>{''.join(cls_rows)}</tbody>
  </table>
</div>
<div class="toolbar">
  <input id="q" type="text" placeholder="搜索名称 / 品牌 / OCR / 估价依据..." oninput="filterCards()" />
  <select id="tier" onchange="filterCards()">
    <option value="">全部估价层级</option>
    <option value="brand_category_prior">品牌+品类先验</option>
    <option value="vlm_prior">无牌外观先验</option>
    <option value="negligible_or_packaging">包装/海报/低值件</option>
    <option value="non_retail_fixture">固定硬装</option>
  </select>
</div>
<div class="grid" id="grid">{''.join(cards_html)}</div>
<script>
function filterCards() {{
  const q = document.getElementById('q').value.trim().toLowerCase();
  const t = document.getElementById('tier').value;
  for (const el of document.querySelectorAll('.card')) {{
    const okQ = !q || el.dataset.search.includes(q);
    const okT = !t || el.dataset.tier === t;
    el.style.display = (okQ && okT) ? '' : 'none';
  }}
}}
</script>
</body>
</html>"""

    html_path = out_dir / "valuation_report.html"
    html_path.write_text(doc, encoding="utf-8")
    return html_path
