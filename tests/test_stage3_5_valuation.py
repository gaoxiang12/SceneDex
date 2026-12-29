"""Unit tests for Stage 3.5 offline 3D-grounded indoor asset valuation."""

from __future__ import annotations

from pathlib import Path

from scenedex.pipeline.stage3_5_valuation import (
    build_valuation_user_prompt,
    derive_retail_size_spec,
    is_architectural_fixture,
    make_fixture_price_estimate,
    render_valuation_html,
    sanitize_price_estimate,
    summarize_scene_valuation,
)
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, PriceEstimate, SceneMap


def _make_obj(
    iid: str,
    cat: str,
    fg_name: str,
    extent: tuple[float, float, float],
    *,
    brand: str | None = None,
    ocr: list[str] | None = None,
    mobility: str = "semi_static",
    source: str = "stage3_Qwen4-35B-A3B-FP8",
    name_zh: str = "",
) -> ObjectInstance:
    return ObjectInstance(
        instance_id=iid,
        obb=OBB3D(center=(0.0, 0.0, 0.0), extent=extent),
        mobility=mobility,  # type: ignore[arg-type]
        profile=ObjectProfile(
            category=cat,
            fine_grained_name=fg_name,
            brand=brand,
            ocr_text=ocr or [],
            source=source,
        ),
        extra={"name_zh": name_zh} if name_zh else {},
    )


def test_derive_retail_size_spec_categories() -> None:
    tv = _make_obj("obj_013_tv", "tv", "Wall-Mounted Flat Screen TV", (1.16, 0.12, 0.66))
    spec_tv = derive_retail_size_spec(tv)
    assert "inch display class" in spec_tv

    laptop = _make_obj("obj_020_laptop", "laptop", "Black Dell Laptop", (0.35, 0.24, 0.03), brand="Dell")
    spec_lap = derive_retail_size_spec(laptop)
    assert "inch outer footprint diagonal" in spec_lap

    printer = _make_obj("obj_002_mw", "microwave", "Bambu Lab X1 Carbon 3D Printer", (0.39, 0.39, 0.45), brand="Bambu Lab")
    spec_pr = derive_retail_size_spec(printer)
    assert "3D printer" in spec_pr

    sofa = _make_obj("obj_003_sofa", "sofa", "Grey Fabric Sofa", (2.20, 0.95, 0.80))
    spec_sofa = derive_retail_size_spec(sofa)
    assert "3+ seat" in spec_sofa


def test_fixture_detection_and_sanitize_clamping() -> None:
    arch = _make_obj(
        "arch_countertop_01",
        "countertop",
        "Kitchen Countertop Slab",
        (3.2, 0.6, 0.05),
        mobility="static",
        source="stage5_architectural_fixture",
    )
    assert is_architectural_fixture(arch)
    fix_pe = make_fixture_price_estimate(arch, currency="CNY")
    assert fix_pe.pricing_tier == "non_retail_fixture"
    assert fix_pe.replacement_median == 0.0

    # Out-of-order bounds, over-confident offline score, and resale > replacement_high get clamped
    pe = sanitize_price_estimate(
        {
            "asset_class": "equipment",
            "pricing_tier": "exact_sku",  # downgraded to brand_category_prior in offline mode
            "brand_verified": "Bambu Lab",
            "model_hint": "X1 Carbon",
            "condition_grade": "good_used",
            "replacement_low": 9500,
            "replacement_median": 12000,  # out of [7500, 9500]
            "replacement_high": 7500,  # swapped with low
            "resale_low": 5000,
            "resale_high": 11000,  # exceeds replacement_high
            "confidence": 0.99,  # capped at 0.85 offline
            "rationale": "品牌与型号清晰可辨。",
        },
        currency="CNY",
        size_spec="39×39×45 cm",
        model_name="Qwen4-35B-A3B-FP8",
        offline_mode=True,
    )
    assert pe.pricing_tier == "brand_category_prior"
    assert pe.replacement_low == 7500.0
    assert pe.replacement_high == 9500.0
    assert pe.replacement_median == 9500.0
    assert pe.resale_low == 5000.0
    assert pe.resale_high == 9500.0
    assert pe.confidence == 0.85


def test_scene_valuation_summary_and_html_roundtrip(tmp_path: Path) -> None:
    printer = _make_obj(
        "obj_002_microwave",
        "microwave",
        "Bambu Lab X1 Carbon 3D Printer",
        (0.39, 0.39, 0.45),
        brand="Bambu Lab",
        ocr=["Bambu Lab", "X1 Carbon"],
        name_zh="拓竹 X1 Carbon 3D打印机",
    )
    printer.profile.price_estimate = PriceEstimate(
        currency="CNY",
        replacement_low=7500,
        replacement_median=8500,
        replacement_high=9500,
        resale_low=4800,
        resale_high=6200,
        pricing_tier="brand_category_prior",
        asset_class="equipment",
        confidence=0.80,
        brand_verified="Bambu Lab",
        model_hint="X1 Carbon",
        rationale="清晰识别拓竹 X1 Carbon 机型。",
    )

    box = _make_obj(
        "obj_018_box",
        "box",
        "Brown Shipping Carton Box",
        (0.52, 0.37, 0.53),
        brand="NOETIX",
        ocr=["NOETIX"],
        mobility="dynamic",
        name_zh="棕色快递纸箱",
    )
    box.profile.price_estimate = PriceEstimate(
        currency="CNY",
        replacement_low=5,
        replacement_median=10,
        replacement_high=20,
        resale_low=0,
        resale_high=0,
        pricing_tier="negligible_or_packaging",
        asset_class="packaging_or_waste",
        confidence=0.75,
        brand_verified=None,
        rationale="印有 NOETIX 商标的瓦楞快递箱，仅按包装纸箱估值。",
    )

    arch = _make_obj(
        "arch_countertop_01",
        "countertop",
        "Kitchen Countertop",
        (3.0, 0.6, 0.05),
        mobility="static",
        source="stage5_architectural_fixture",
    )
    arch.profile.price_estimate = make_fixture_price_estimate(arch)

    smap = SceneMap(scene_id="test_room", dataset="test", objects=[printer, box, arch])
    prompt_txt = build_valuation_user_prompt(printer, derive_retail_size_spec(printer), "Office room", num_images=2)
    assert "Bambu Lab" in prompt_txt and "X1 Carbon" in prompt_txt

    # Round-trip Pydantic save & load
    saved = smap.save(tmp_path)
    reloaded = SceneMap.load(saved)
    assert reloaded.objects[0].profile.price_estimate is not None
    assert reloaded.objects[0].profile.price_estimate.replacement_median == 8500.0

    summary = summarize_scene_valuation(reloaded, currency="CNY", model_name="Qwen4-35B-A3B-FP8")
    assert summary["counts"]["valued_movable_assets"] == 1
    assert summary["counts"]["brand_grounded_assets"] == 1
    assert summary["counts"]["non_retail_fixtures"] == 1
    assert summary["counts"]["packaging_or_negligible"] == 1
    assert summary["movable_replacement_total"]["median"] == 8500.0

    html_p = render_valuation_html(reloaded, summary, tmp_path, {})
    assert html_p.is_file()
    content = html_p.read_text(encoding="utf-8")
    assert "拓竹 X1 Carbon 3D打印机" in content
    assert "¥8,500" in content
