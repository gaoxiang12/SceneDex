"""Unit tests for Stage 3 multimodal semantic profiling helpers."""

from __future__ import annotations

from scenedex.pipeline.stage3_profiler import (
    apply_profile_update,
    compute_spatial_neighbors,
    infer_category_from_qwen_text,
    obb_world_wdh_cm,
    obb_world_z_extent_m,
    parse_vlm_json,
    reconcile_scene_map_categories,
)
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap


def _make_obj(
    iid: str,
    cat: str,
    center: tuple[float, float, float],
    extent: tuple[float, float, float],
    rotation: list[list[float]] | None = None,
) -> ObjectInstance:
    obb = OBB3D(center=center, extent=extent, **({"rotation": rotation} if rotation is not None else {}))
    return ObjectInstance(
        instance_id=iid,
        obb=obb,
        profile=ObjectProfile(category=cat, fine_grained_name=cat, source="test"),
    )


def test_parse_vlm_json_variants() -> None:
    assert parse_vlm_json('{"fine_grained_name": "Black Microwave", "brand": null}')["fine_grained_name"] == "Black Microwave"
    fenced = '```json\n{"fine_grained_name": "Glass Table", "ocr_text": ["ABC"]}\n```'
    assert parse_vlm_json(fenced)["ocr_text"] == ["ABC"]
    with_think = '<think>hmm checking crop</think>\n{"fine_grained_name": "Red Mug", "brand": "Acme"}'
    assert parse_vlm_json(with_think)["brand"] == "Acme"
    assert parse_vlm_json("not valid json at all") == {}


def test_obb_world_wdh_cm_y_up_canonical() -> None:
    # Canonical Y-up mesh rotated so local +Y maps to world +Z
    R_y_up = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ]
    # Local extents: X=0.46m (width), Y=0.26m (height), Z=0.25m (depth)
    obj = _make_obj("obj_023_microwave", "microwave", (0.0, 0.0, -0.1), (0.46, 0.26, 0.25), rotation=R_y_up)
    w, d, h = obb_world_wdh_cm(obj)
    assert abs(w - 46.0) < 1e-6
    assert abs(d - 25.0) < 1e-6
    assert abs(h - 26.0) < 1e-6
    assert abs(obb_world_z_extent_m(obj) - 0.26) < 1e-6


def test_compute_spatial_neighbors_and_apply_profile() -> None:
    mw = _make_obj("obj_023_microwave", "microwave", (0.0, 0.0, -0.1), (0.46, 0.25, 0.26))
    cab = _make_obj("obj_002_cabinet", "cabinet", (0.0, 0.0, -0.8), (1.2, 0.6, 0.7))
    toaster = _make_obj("obj_040_toaster", "toaster", (0.6, 0.0, -0.12), (0.25, 0.16, 0.19))
    far = _make_obj("obj_099_sofa", "sofa", (5.0, 5.0, -0.8), (2.0, 1.0, 0.8))
    smap = SceneMap(scene_id="test", dataset="test", objects=[mw, cab, toaster, far])

    hints = compute_spatial_neighbors(smap, mw)
    assert any("countertop" in h and "mid-wall" in h for h in hints)
    assert any("obj_040_toaster" in h and "next to" in h for h in hints)
    assert any("obj_002_cabinet" in h and "above" in h for h in hints)
    assert not any("obj_099_sofa" in h for h in hints)

    apply_profile_update(
        mw,
        {
            "fine_grained_name": "Black Retro Countertop Microwave",
            "name_zh": "黑色复古台式微波炉",
            "brand": "null",
            "contents": "empty interior, door closed",
            "volume_estimate": "~20L countertop microwave (46×25×26 cm)",
            "ocr_text": ["12:00"],
            "color": ["matte black", "chrome"],
            "material": "painted steel, glass door",
            "state": "door closed",
            "spatial_relation": "resting on kitchen counter left of toaster",
            "mobility": "movable",
            "description": "A compact matte black countertop microwave.",
            "description_zh": "一台紧凑型黑色复古台式微波炉。",
            "front_view_image_index": 1,
        },
        model_name="Qwen3.5-9B",
    )
    assert mw.profile.fine_grained_name == "Black Retro Countertop Microwave"
    assert mw.profile.brand is None
    assert mw.profile.ocr_text == ["12:00"]
    assert mw.profile.source == "stage3_Qwen3.5-9B"
    assert mw.mobility == "dynamic"
    assert mw.extra["name_zh"] == "黑色复古台式微波炉"
    assert mw.extra["stage3_profiled"] is True
    # Ensure full Pydantic round-trip validation passes
    SceneMap.model_validate(smap.model_dump(mode="json"))


def test_unified_pipeline_defaults_to_qwen4(monkeypatch) -> None:
    from scenedex.pipeline.stage3_profiler import (
        DEFAULT_QWEN4_MODEL_DIR,
        DEFAULT_QWEN4_MODEL_NAME,
        LocalQwen4Server,
    )
    from scenedex.pipeline.unified_pipeline import UnifiedPipelineConfig

    cfg = UnifiedPipelineConfig(scene_id="unit_test")
    assert cfg.vlm_model_dir == DEFAULT_QWEN4_MODEL_DIR
    assert "Qwen4" in str(cfg.vlm_model_dir)
    assert cfg.vlm_api_model == DEFAULT_QWEN4_MODEL_NAME

    # When api_base is explicitly provided, LocalQwen4Server reuses it without spawning vLLM
    monkeypatch.delenv("SCENEDEX_VLM_API_BASE", raising=False)
    monkeypatch.delenv("SCENEDEX_VLM_API_MODEL", raising=False)
    with LocalQwen4Server(api_base="http://127.0.0.1:9999/v1/", api_model="Qwen4-35B-A3B-FP8") as (base, model):
        assert base == "http://127.0.0.1:9999/v1"
        assert model == "Qwen4-35B-A3B-FP8"

    # Environment variable override also works cleanly
    monkeypatch.setenv("SCENEDEX_VLM_API_BASE", "http://127.0.0.1:8123/v1")
    monkeypatch.setenv("SCENEDEX_VLM_API_MODEL", "Qwen4-35B-A3B-FP8")
    with LocalQwen4Server() as (base2, model2):
        assert base2 == "http://127.0.0.1:8123/v1"
        assert model2 == "Qwen4-35B-A3B-FP8"


def test_qwen_category_overrides_sam3_label() -> None:
    # 1. Explicit Qwen `category` overrides SAM 3's coarse guess and preserves `sam3_category`
    printer = _make_obj("obj_002_microwave", "microwave", (0.0, 0.0, 0.0), (0.4, 0.4, 0.45))
    apply_profile_update(
        printer,
        {
            "category": "3D Printer",
            "fine_grained_name": "Bambu Lab X1 Carbon 3D Printer",
            "name_zh": "拓竹 X1C 3D打印机",
            "mobility": "semi_static",
        },
        model_name="Qwen4-35B-A3B-FP8",
    )
    assert printer.profile.category == "3d printer"
    assert printer.extra["sam3_category"] == "microwave"
    assert printer.extra["semantic_group"] == "3d printer"
    assert printer.extra["category_overridden_from_sam3"] is True

    # 2. Legacy Stage 3 output without `category` still reconciles from Qwen `fine_grained_name`/`name_zh`
    dispenser = _make_obj("obj_023_microwave", "microwave", (1.0, 0.0, 0.0), (0.35, 0.35, 0.5))
    apply_profile_update(
        dispenser,
        {
            "fine_grained_name": "Countertop Water Dispenser with Bottle",
            "name_zh": "带水桶的台面饮水机",
        },
        model_name="Qwen4-35B-A3B-FP8",
    )
    assert dispenser.profile.category == "water dispenser"
    assert dispenser.extra["sam3_category"] == "microwave"

    # 3. Synonym-consistent items keep their clean category without false overrides
    assert infer_category_from_qwen_text("Four-Burner Stainless Gas Cooktop", "四眼燃气灶", "stove") == "stove"
    assert infer_category_from_qwen_text("Panoramic Orchid Floral Canvas Print", "兰花横幅无框画布画", "painting") == "painting"
    assert infer_category_from_qwen_text("Black Glass Microwave Shelf", "黑色玻璃微波炉置物架", "shelf") == "shelf"

    # 4. Batch map reconciliation updates stale Stage 3 objects while preserving fixtures
    stale = _make_obj("obj_003_microwave", "microwave", (0.0, 0.0, 0.0), (0.4, 0.4, 0.45))
    stale.profile.fine_grained_name = "Bambu Lab 3D Printer"
    stale.profile.source = "stage3_Qwen4-35B-A3B-FP8"
    stale.extra = {"name_zh": "拓竹3D打印机", "stage3_profiled": True}
    smap = SceneMap(scene_id="office", dataset="phone", objects=[stale])
    changes = reconcile_scene_map_categories(smap)
    assert len(changes) == 1
    assert stale.profile.category == "3d printer"
    assert stale.extra["sam3_category"] == "microwave"


def test_stage3_mask_contour_prompt_and_structured_support_fields(tmp_path) -> None:
    import json
    import cv2
    import numpy as np
    from scenedex.pipeline.stage3_profiler import build_object_visual_prompt_images
    from scenedex.pipeline.unified_pipeline import UnifiedPipelineConfig

    # Verify linear Stage 1-6 default config flags
    cfg = UnifiedPipelineConfig(scene_id="linear_s1_s6")
    assert cfg.enable_early_stage3 is True
    assert cfg.enable_support_recall is True
    assert cfg.enable_stage6_qc is True
    assert cfg.stage6_enable_overlap_check is True

    # Verify mask contour overlay on context image while close-up crop remains unmasked
    rgb_p = tmp_path / "frame.jpg"
    mask_p = tmp_path / "mask.png"
    rgb = np.full((240, 320, 3), 80, dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[80:160, 100:220] = 255
    cv2.imwrite(str(rgb_p), rgb)
    cv2.imwrite(str(mask_p), mask)

    bundle_p = tmp_path / "views_bundle.json"
    bundle_p.write_text(
        json.dumps(
            {
                "views": [
                    {
                        "frame_idx": 0,
                        "frame_id": "f0",
                        "rgb_path": str(rgb_p),
                        "mask_path": str(mask_p),
                        "xyxy": [100, 80, 220, 160],
                        "azim_deg": 0.0,
                        "area": 9600,
                        "sharpness": 100.0,
                        "clipped": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    imgs = build_object_visual_prompt_images(bundle_p, max_crops=1)
    assert len(imgs) == 2
    ctx_arr = np.asarray(imgs[0], dtype=np.int16)
    crop_arr = np.asarray(imgs[1], dtype=np.int16)
    # Context image has bright cyan outline/tint pixels (G & B significantly higher than R)
    cyan_px = int(((ctx_arr[:, :, 1] - ctx_arr[:, :, 0] > 40) & (ctx_arr[:, :, 2] - ctx_arr[:, :, 0] > 40)).sum())
    assert cyan_px > 50
    # Unmasked close-up crop remains pure uniform gray (no cyan overlay)
    crop_cyan_px = int(((crop_arr[:, :, 1] - crop_arr[:, :, 0] > 20) & (crop_arr[:, :, 2] - crop_arr[:, :, 0] > 20)).sum())
    assert crop_cyan_px == 0

    # Verify structured `is_valid_object`, `supported_by_category`, `support_relation` parsing
    pillow = _make_obj("obj_015_pillow", "pillow", (0.0, 0.0, 0.66), (0.4, 0.2, 0.2))
    apply_profile_update(
        pillow,
        {
            "is_valid_object": True,
            "category": "pillow",
            "fine_grained_name": "Damask Throw Pillow",
            "supported_by_category": "armchair",
            "support_relation": "on",
        },
        model_name="Qwen4-35B-A3B-FP8",
    )
    assert pillow.extra["stage3_is_valid_object"] is True
    assert pillow.extra["supported_by_category"] == "armchair"
    assert pillow.extra["support_relation"] == "on"

    wall_junk = _make_obj("obj_099_wall", "cabinet", (0.0, 0.0, 1.0), (1.0, 0.1, 1.0))
    apply_profile_update(
        wall_junk,
        {"is_valid_object": False, "category": "wall", "fine_grained_name": "Blank Wall"},
        model_name="Qwen4-35B-A3B-FP8",
    )
    assert wall_junk.extra["stage3_is_valid_object"] is False


