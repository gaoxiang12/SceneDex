"""Unit tests for Stage 3 multimodal semantic profiling helpers."""

from __future__ import annotations

from scenedex.pipeline.stage3_profiler import (
    apply_profile_update,
    compute_spatial_neighbors,
    obb_world_wdh_cm,
    obb_world_z_extent_m,
    parse_vlm_json,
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
    assert any("countertop/mid-wall" in h for h in hints)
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
