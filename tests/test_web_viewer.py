"""Unit tests for the SceneDex interactive 3D Web Viewer & live semantic editor API."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap
from scenedex.viz.web_viewer import create_viewer_server


def _make_temp_stage5(tmp_path: Path) -> Path:
    s5 = tmp_path / "stage5_test"
    map_dir = s5 / "scene_map"
    (map_dir / "assets" / "thumbs").mkdir(parents=True, exist_ok=True)
    (s5 / "scene_stage5_complete.glb").write_bytes(b"glTF-dummy")
    (s5 / "source_video.mp4").write_bytes(b"0123456789ABCDEFGH")
    (map_dir / "assets" / "thumbs" / "obj_023_microwave.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    smap = SceneMap(
        scene_id="test_scene",
        dataset="arkitscenes",
        objects=[
            ObjectInstance(
                instance_id="obj_023_microwave",
                obb=OBB3D(center=(0.0, 0.0, -0.2), extent=(0.46, 0.25, 0.26)),
                profile=ObjectProfile(
                    category="microwave",
                    fine_grained_name="Black Countertop Microwave Oven",
                    brand=None,
                    ocr_text=[],
                    color=["matte black"],
                    material="metal, glass",
                    state="door closed",
                    description="A black microwave.",
                    source="stage3_Qwen4-35B-A3B-FP8",
                ),
                mobility="semi_static",
                observed_frame_ids=["100.0", "110.0", "120.0"],
                extra={"name_zh": "黑色台式微波炉", "description_zh": "黑色微波炉"},
            )
        ],
    )
    smap.save(map_dir)
    return s5


def test_viewer_api_crud_and_reset(tmp_path: Path) -> None:
    s5 = _make_temp_stage5(tmp_path)
    srv = create_viewer_server(s5, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET static HTML & /api/scene
        html = opener.open(f"{base}/").read().decode("utf-8")
        assert "SceneDex 场景图鉴" in html
        scene = json.loads(opener.open(f"{base}/api/scene").read().decode("utf-8"))
        assert len(scene["objects"]) == 1
        assert scene["objects"][0]["thumb_url"] == "/scene_assets/thumbs/obj_023_microwave.jpg"
        assert scene["objects"][0]["best_video_time_s"] == 11.5
        assert scene["videos"] == [{"id": "source", "label": "原始实拍", "url": "/scene_assets/video/source.mp4"}]

        # 1b. HTTP Range streaming for video (206 Partial Content)
        req_rng = urllib.request.Request(f"{base}/scene_assets/video/source.mp4", headers={"Range": "bytes=4-9"})
        with opener.open(req_rng) as r:
            assert r.status == 206
            assert r.headers.get("Accept-Ranges") == "bytes"
            assert r.headers.get("Content-Range") == "bytes 4-9/18"
            assert r.read() == b"456789"

        # 2. PUT edit -> persists to disk
        patch = {
            "name_zh": "复古黑微波炉（已校准）",
            "fine_grained_name": "Retro Black Microwave",
            "brand": "Russell Hobbs",
            "ocr_text": "RUSSELL HOBBS, 800W",
            "color": "black, chrome",
            "mobility": "static",
            "description_zh": "人工核对后的微波炉详情。",
        }
        req = urllib.request.Request(
            f"{base}/api/objects/obj_023_microwave",
            data=json.dumps(patch).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        res = json.loads(opener.open(req).read().decode("utf-8"))
        assert res["ok"] is True
        assert res["object"]["profile"]["brand"] == "Russell Hobbs"
        assert res["object"]["profile"]["ocr_text"] == ["RUSSELL HOBBS", "800W"]
        assert res["object"]["extra"]["name_zh"] == "复古黑微波炉（已校准）"
        assert res["object"]["extra"]["user_edited"] is True

        # Verify persisted on disk via SceneMap.load
        reloaded = SceneMap.load(s5 / "scene_map")
        assert reloaded.objects[0].profile.brand == "Russell Hobbs"
        assert reloaded.objects[0].mobility == "static"

        # 3. POST reset -> restores original Qwen4 profile
        req_rst = urllib.request.Request(f"{base}/api/objects/obj_023_microwave/reset", method="POST")
        res_rst = json.loads(opener.open(req_rst).read().decode("utf-8"))
        assert res_rst["ok"] is True
        assert res_rst["object"]["profile"]["brand"] is None
        assert res_rst["object"]["profile"]["source"] == "stage3_Qwen4-35B-A3B-FP8"
        assert res_rst["object"]["extra"]["name_zh"] == "黑色台式微波炉"
        assert "user_edited" not in res_rst["object"]["extra"]

        # 4. DELETE removes object and archives backup in metadata
        req_del = urllib.request.Request(f"{base}/api/objects/obj_023_microwave", method="DELETE")
        res_del = json.loads(opener.open(req_del).read().decode("utf-8"))
        assert res_del["remaining"] == 0
        reloaded2 = SceneMap.load(s5 / "scene_map")
        assert len(reloaded2.objects) == 0
        assert len(reloaded2.metadata["user_deleted_objects"]) == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_viewer_multi_scene_switching(tmp_path: Path) -> None:
    for sid, cat in (("42446540", "microwave"), ("47331265", "bed")):
        s5 = tmp_path / f"stage5_{sid}"
        map_dir = s5 / "scene_map"
        (map_dir / "assets" / "thumbs").mkdir(parents=True, exist_ok=True)
        (s5 / "scene_stage5_complete.glb").write_bytes(f"glb-{sid}".encode())
        smap = SceneMap(
            scene_id=sid,
            dataset="arkitscenes",
            objects=[
                ObjectInstance(
                    instance_id=f"obj_001_{cat}",
                    obb=OBB3D(center=(1.0, 2.0, 0.0), extent=(1.0, 1.0, 0.8)),
                    profile=ObjectProfile(
                        category=cat,
                        fine_grained_name=f"Test {cat}",
                        source="stage3_Qwen4-35B-A3B-FP8",
                    ),
                    mobility="semi_static",
                    extra={"name_zh": f"测试{cat}"},
                )
            ],
            metadata={"stage5_room_area_m2": 18.5},
        )
        smap.save(map_dir)

    srv = create_viewer_server(results_dir=tmp_path, default_scene_id="42446540", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        listing = json.loads(opener.open(f"{base}/api/scenes").read().decode("utf-8"))
        assert listing["default_scene_id"] == "42446540"
        assert [s["scene_id"] for s in listing["scenes"]] == ["42446540", "47331265"]

        s2 = json.loads(opener.open(f"{base}/api/scenes/47331265").read().decode("utf-8"))
        assert s2["scene_id"] == "47331265"
        assert s2["room_type_zh"] == "卧室"
        assert s2["glb_url"] == "/scene_assets/by_scene/47331265/scene_stage5_complete.glb"
        assert opener.open(f"{base}{s2['glb_url']}").read() == b"glb-47331265"

        # Scoped PUT edit modifies only scene 47331265
        req = urllib.request.Request(
            f"{base}/api/scenes/47331265/objects/obj_001_bed",
            data=json.dumps({"name_zh": "双人木床"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        res = json.loads(opener.open(req).read().decode("utf-8"))
        assert res["object"]["extra"]["name_zh"] == "双人木床"
        assert SceneMap.load(tmp_path / "stage5_47331265" / "scene_map").objects[0].extra["name_zh"] == "双人木床"
        assert SceneMap.load(tmp_path / "stage5_42446540" / "scene_map").objects[0].extra["name_zh"] == "测试microwave"

        # Object photos API (fallback & views_bundle multi-view crop/frame rendering)
        from PIL import Image
        rgb_src = tmp_path / "frame0.jpg"
        Image.new("RGB", (640, 480), (180, 140, 100)).save(rgb_src)
        b_dir = tmp_path / "stage4_42446540" / "inputs" / "obj_001_microwave"
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / "views_bundle.json").write_text(
            json.dumps({"views": [{"rank": 0, "frame_id": "10.0", "dist_m": 1.4, "azim_deg": 0.0, "rgb_path": str(rgb_src), "xyxy": [100, 100, 300, 260]}]}),
            encoding="utf-8",
        )
        ph = json.loads(opener.open(f"{base}/api/scenes/42446540/objects/obj_001_microwave/photos").read().decode("utf-8"))
        assert len(ph["photos"]) == 1
        crop_bytes = opener.open(f"{base}{ph['photos'][0]['crop_url']}").read()
        frame_bytes = opener.open(f"{base}{ph['photos'][0]['frame_url']}").read()
        assert crop_bytes[:2] == b"\xff\xd8" and frame_bytes[:2] == b"\xff\xd8"
    finally:
        srv.shutdown()
        srv.server_close()


def test_viewer_valuation_and_online_price_search(tmp_path: Path) -> None:
    from scenedex.pipeline.online_price_search import build_price_search_query, extract_cny_price_from_text
    from scenedex.schema import PriceEstimate

    # Price text extractor strips coupon noise and captures final transaction price
    assert extract_cny_price_from_text(
        "【省2000元】Bambu Lab 拓竹 X1-Carbon 3D打印机",
        "京东此款目前活动售价10899元，下单参与满8800元减1000元优惠活动，实付低至9499元",
    ) == 9499.0
    assert extract_cny_price_from_text("【省1903元】Bambu Lab H2S 多色套装", "最终到手价7096元") == 7096.0

    s5 = tmp_path / "stage5_val_demo"
    map_dir = s5 / "scene_map"
    (map_dir / "assets" / "thumbs").mkdir(parents=True, exist_ok=True)
    (s5 / "scene_stage5_complete.glb").write_bytes(b"glTF-val")
    printer = ObjectInstance(
        instance_id="obj_002_printer",
        obb=OBB3D(center=(0.0, 0.0, 0.0), extent=(0.40, 0.40, 0.46)),
        profile=ObjectProfile(
            category="printer",
            fine_grained_name="Bambu Lab X1 Carbon 3D Printer",
            brand="Bambu Lab",
            ocr_text=["Bambu Lab", "X1 Carbon"],
            source="stage3_Qwen4-35B-A3B-FP8",
            price_estimate=PriceEstimate(
                currency="CNY",
                replacement_low=10500,
                replacement_median=12500,
                replacement_high=14500,
                resale_low=5500,
                resale_high=9000,
                pricing_tier="brand_category_prior",
                asset_class="equipment",
                confidence=0.76,
                brand_verified="Bambu Lab",
                model_hint="X1 Carbon",
                rationale="离线 Qwen4 估值",
            ),
        ),
        mobility="semi_static",
        extra={"name_zh": "拓竹 X1 Carbon 3D打印机"},
    )
    assert "Bambu Lab" in build_price_search_query(printer)
    assert "X1 Carbon" in build_price_search_query(printer)
    SceneMap(scene_id="val_demo", dataset="phone_video", objects=[printer]).save(map_dir)

    def _fake_search(query: str, *, asset_class: str = "", category: str = "") -> dict:
        return {
            "ok": True,
            "query": query,
            "currency": "CNY",
            "candidates": [
                {
                    "title": "Bambu Lab 拓竹 X1-Carbon Combo 3D打印机",
                    "price": 9499.0,
                    "currency": "CNY",
                    "url": "https://www.smzdm.com/p/76914763/",
                    "source": "什么值得买",
                    "snippet": "京东到手价 9499 元",
                }
            ],
            "summary": {
                "count": 1,
                "low": 9499.0,
                "median": 9499.0,
                "high": 9499.0,
                "resale_low": 3800.0,
                "resale_high": 6174.0,
                "sources": ["什么值得买"],
            },
            "quick_links": {"jd": "https://search.jd.com/"},
        }

    srv = create_viewer_server(
        results_dir=tmp_path,
        default_scene_id="val_demo",
        host="127.0.0.1",
        port=0,
        price_search_fn=_fake_search,
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Scene payload includes live valuation_summary & suggested query
        sc = json.loads(opener.open(f"{base}/api/scenes/val_demo").read().decode("utf-8"))
        assert sc["valuation_summary"]["movable_replacement_total"]["median"] == 12500.0
        assert "X1 Carbon" in sc["objects"][0]["suggested_price_query"]

        # 2. POST /search_price executes online price search
        req_s = urllib.request.Request(
            f"{base}/api/scenes/val_demo/objects/obj_002_printer/search_price",
            data=json.dumps({"query": ""}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sr = json.loads(opener.open(req_s).read().decode("utf-8"))
        assert sr["ok"] is True
        assert sr["summary"]["median"] == 9499.0
        assert sr["candidates"][0]["source"] == "什么值得买"

        # 3. PUT structured price_estimate adopts online price & updates room total
        adopt_patch = {
            "price_estimate": {
                "currency": "CNY",
                "replacement_low": 8549,
                "replacement_median": 9499,
                "replacement_high": 10449,
                "resale_low": 3800,
                "resale_high": 6174,
                "pricing_tier": "exact_sku",
                "asset_class": "equipment",
                "confidence": 0.9,
                "matched_candidates": sr["candidates"],
                "rationale": "采用联网参考价 9499 元",
            }
        }
        req_u = urllib.request.Request(
            f"{base}/api/scenes/val_demo/objects/obj_002_printer",
            data=json.dumps(adopt_patch).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        ur = json.loads(opener.open(req_u).read().decode("utf-8"))
        assert ur["ok"] is True
        assert ur["valuation_summary"]["movable_replacement_total"]["median"] == 9499.0
        assert ur["object"]["profile"]["price_estimate"]["pricing_tier"] == "exact_sku"
        assert len(ur["object"]["profile"]["price_estimate"]["matched_candidates"]) == 1

        # Persisted on disk
        reloaded = SceneMap.load(map_dir)
        assert reloaded.objects[0].profile.price_estimate is not None
        assert reloaded.objects[0].profile.price_estimate.replacement_median == 9499.0

        # 4. POST reset restores original offline Qwen4 price_estimate & room total
        req_rst = urllib.request.Request(
            f"{base}/api/scenes/val_demo/objects/obj_002_printer/reset",
            method="POST",
        )
        rr = json.loads(opener.open(req_rst).read().decode("utf-8"))
        assert rr["valuation_summary"]["movable_replacement_total"]["median"] == 12500.0
        assert rr["object"]["profile"]["price_estimate"]["replacement_median"] == 12500.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_viewer_auto_revalue_on_semantic_edit(tmp_path: Path) -> None:
    """Editing name/description (e.g. microwave -> 3D printer) automatically updates offline valuation."""
    from scenedex.schema import PriceEstimate

    s5 = tmp_path / "stage5_office_reval"
    map_dir = s5 / "scene_map"
    (map_dir / "assets" / "thumbs").mkdir(parents=True, exist_ok=True)
    (s5 / "scene_stage5_complete.glb").write_bytes(b"glTF-reval")

    misclassified = ObjectInstance(
        instance_id="obj_006_microwave",
        obb=OBB3D(center=(0.0, 0.0, 0.0), extent=(0.39, 0.39, 0.45)),
        profile=ObjectProfile(
            category="microwave",
            fine_grained_name="Black Compact Countertop Microwave Oven",
            brand=None,
            source="stage3_Qwen3.5-9B",
            price_estimate=PriceEstimate(
                currency="CNY",
                replacement_low=350.0,
                replacement_median=550.0,
                replacement_high=850.0,
                resale_low=150.0,
                resale_high=400.0,
                pricing_tier="vlm_prior",
                asset_class="appliance",
                confidence=0.4,
                rationale="按小容量台式微波炉估价。",
            ),
        ),
        mobility="semi_static",
        extra={"name_zh": "黑色紧凑型台式微波炉", "description_zh": "一台黑色台式微波炉。"},
    )
    SceneMap(scene_id="office_reval", dataset="phone_video", objects=[misclassified]).save(map_dir)

    srv = create_viewer_server(results_dir=tmp_path, default_scene_id="office_reval", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. User corrects ONLY name_zh & description_zh (forgets to change coarse category="microwave"
        #    and HTML form still sends unchanged stale price inputs 350/550/850!)
        patch_generic_3dp = {
            "name_zh": "封闭式桌面3D打印机",
            "category": "microwave",
            "fine_grained_name": "Black Compact Countertop Microwave Oven",
            "description_zh": "实际上是一台封闭式FDM 3D打印机，带玻璃前门。",
            "price_low": "350",
            "price_median": "550",
            "price_high": "850",
            "price_resale_low": "150",
            "price_resale_high": "400",
            "price_tier": "vlm_prior",
            "price_asset_class": "appliance",
            "price_rationale": "按小容量台式微波炉估价。",
        }
        req1 = urllib.request.Request(
            f"{base}/api/scenes/office_reval/objects/obj_006_microwave",
            data=json.dumps(patch_generic_3dp).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        r1 = json.loads(opener.open(req1).read().decode("utf-8"))
        assert r1["ok"] is True
        assert r1["revalued"] is True
        pe1 = r1["object"]["profile"]["price_estimate"]
        assert pe1["asset_class"] == "equipment"
        assert pe1["replacement_median"] >= 2000.0
        assert r1["valuation_summary"]["movable_replacement_total"]["median"] == pe1["replacement_median"]

        # 2. User further specifies brand + model (Bambu Lab P1S) -> valuation updates to P1S tier!
        patch_p1s = {
            "name_zh": "拓竹 P1S 3D打印机",
            "fine_grained_name": "Bambu Lab P1S 3D Printer",
            "brand": "Bambu Lab",
            "price_low": str(pe1["replacement_low"]),
            "price_median": str(pe1["replacement_median"]),
            "price_high": str(pe1["replacement_high"]),
        }
        req2 = urllib.request.Request(
            f"{base}/api/scenes/office_reval/objects/obj_006_microwave",
            data=json.dumps(patch_p1s).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        r2 = json.loads(opener.open(req2).read().decode("utf-8"))
        assert r2["revalued"] is True
        pe2 = r2["object"]["profile"]["price_estimate"]
        assert pe2["brand_verified"] == "Bambu Lab"
        assert pe2["model_hint"] == "P1S"
        assert pe2["pricing_tier"] == "brand_category_prior"
        assert 3000.0 <= pe2["replacement_median"] <= 6000.0
        assert "P1S" in r2["object"]["suggested_price_query"]

        # 3. User manually overrides price alongside a description tweak -> manual price is preserved!
        patch_manual = {
            "description_zh": "含 AMS 自动供料系统。",
            "price_low": "4800",
            "price_median": "5200",
            "price_high": "5600",
        }
        req3 = urllib.request.Request(
            f"{base}/api/scenes/office_reval/objects/obj_006_microwave",
            data=json.dumps(patch_manual).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        r3 = json.loads(opener.open(req3).read().decode("utf-8"))
        assert r3["revalued"] is False
        assert r3["object"]["profile"]["price_estimate"]["replacement_median"] == 5200.0

        # 4. Explicit POST /revalue recomputes offline valuation on demand
        req_rv = urllib.request.Request(
            f"{base}/api/scenes/office_reval/objects/obj_006_microwave/revalue",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        rrv = json.loads(opener.open(req_rv).read().decode("utf-8"))
        assert rrv["ok"] is True
        assert rrv["revalued"] is True
        assert rrv["object"]["profile"]["price_estimate"]["model_hint"] == "P1S"

        # 5. Reset restores original microwave profile & ¥550 valuation
        req_rst = urllib.request.Request(
            f"{base}/api/scenes/office_reval/objects/obj_006_microwave/reset",
            method="POST",
        )
        rrst = json.loads(opener.open(req_rst).read().decode("utf-8"))
        assert rrst["object"]["extra"]["name_zh"] == "黑色紧凑型台式微波炉"
        assert rrst["object"]["profile"]["price_estimate"]["replacement_median"] == 550.0
    finally:
        srv.shutdown()
        srv.server_close()
