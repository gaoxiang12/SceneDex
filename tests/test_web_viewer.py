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
