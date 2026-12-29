"""Tests for portable SceneDex `.zip` map bundles, `/bundle.zip` endpoint, and static GitHub Pages builder."""

from __future__ import annotations

import io
import json
import subprocess
import threading
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, PriceEstimate, SceneMap
from scenedex.viz.bundle import build_static_site, export_scene_bundle
from scenedex.viz.web_viewer import create_viewer_server


def _make_sample_stage5(tmp_path: Path, scene_id: str = "demo_room") -> Path:
    s5 = tmp_path / f"stage5_{scene_id}"
    map_dir = s5 / "scene_map"
    (map_dir / "assets" / "thumbs").mkdir(parents=True, exist_ok=True)
    (s5 / "scene_stage5_complete.glb").write_bytes(b"glTF\x02\x00\x00\x00dummy-glb-payload")
    (s5 / "source_video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42dummy-mp4")
    (s5 / "ar_stage5_structure_elevations.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42dummy-ar")
    thumb_path = map_dir / "assets" / "thumbs" / "obj_001_mug.jpg"
    Image.new("RGB", (64, 64), (190, 110, 60)).save(thumb_path, format="JPEG")

    # Optional multi-view bundle for photo rendering test
    rgb_src = tmp_path / f"{scene_id}_frame0.jpg"
    Image.new("RGB", (320, 240), (140, 160, 180)).save(rgb_src, format="JPEG")
    vdir = map_dir / "assets" / "views" / "obj_001_mug"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "views_bundle.json").write_text(
        json.dumps(
            {
                "views": [
                    {
                        "rank": 0,
                        "frame_id": "12.5",
                        "dist_m": 1.1,
                        "azim_deg": 0.0,
                        "rgb_path": str(rgb_src),
                        "xyxy": [60, 40, 200, 180],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    smap = SceneMap(
        scene_id=scene_id,
        dataset="phone_video",
        objects=[
            ObjectInstance(
                instance_id="obj_001_mug",
                obb=OBB3D(center=(0.2, -0.3, 0.4), extent=(0.12, 0.12, 0.14)),
                profile=ObjectProfile(
                    category="mug",
                    fine_grained_name="Ceramic Coffee Mug",
                    brand="Muji",
                    ocr_text=["MUJI"],
                    color=["white"],
                    material="ceramic",
                    description="A white ceramic coffee mug.",
                    source="stage3_Qwen4-35B-A3B-FP8",
                    price_estimate=PriceEstimate(
                        currency="CNY",
                        replacement_low=35,
                        replacement_median=45,
                        replacement_high=55,
                        resale_low=15,
                        resale_high=25,
                        pricing_tier="brand_category_prior",
                        asset_class="daily_goods",
                        confidence=0.8,
                        brand_verified="Muji",
                        rationale="测试估价",
                    ),
                ),
                mobility="dynamic",
                observed_frame_ids=["10.0", "12.5", "15.0"],
                extra={"name_zh": "白色陶瓷马克杯"},
            )
        ],
        metadata={"title": "测试书桌", "source_type": "phone_video", "stage5_room_area_m2": 12.0},
    )
    smap.save(map_dir)
    return s5


def test_export_scene_bundle_roundtrip_and_python_load(tmp_path: Path) -> None:
    s5 = _make_sample_stage5(tmp_path)
    out_zip = tmp_path / "bundles" / "demo_room.zip"
    info = export_scene_bundle(s5, out_zip, include_video=True, include_photos=True, wrap_folder=True)
    assert out_zip.is_file()
    assert info["scene_id"] == "demo_room"
    assert info["num_objects"] == 1
    assert info["videos"] == ["source"]

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "scenedex_demo_room/scene_payload.json" in names
        assert "scenedex_demo_room/scene_stage5_complete.glb" in names
        assert "scenedex_demo_room/scene_map/scene_graph.json" in names
        assert "scenedex_demo_room/assets/thumbs/obj_001_mug.jpg" in names
        assert "scenedex_demo_room/assets/photos/obj_001_mug/0_crop.jpg" in names
        assert "scenedex_demo_room/assets/photos/obj_001_mug/0_frame.jpg" in names
        assert "scenedex_demo_room/videos/source.mp4" in names
        assert "scenedex_demo_room/videos/ar.mp4" not in names

        # Precompressed binaries use ZIP_STORED for fast browser unpacking; JSON uses DEFLATE
        assert zf.getinfo("scenedex_demo_room/scene_stage5_complete.glb").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("scenedex_demo_room/videos/source.mp4").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("scenedex_demo_room/scene_payload.json").compress_type == zipfile.ZIP_DEFLATED

        payload = json.loads(zf.read("scenedex_demo_room/scene_payload.json").decode("utf-8"))
        assert payload["bundle_format"] == "scenedex-bundle-v1"
        assert payload["glb_url"] == "scene_stage5_complete.glb"
        assert payload["videos"] == [{"id": "source", "label": "原始实拍", "url": "videos/source.mp4"}]
        obj = payload["objects"][0]
        assert obj["thumb_url"] == "assets/thumbs/obj_001_mug.jpg"
        assert len(obj["photos"]) == 1
        assert obj["photos"][0]["crop_url"] == "assets/photos/obj_001_mug/0_crop.jpg"

        # Unzipped scene_map/ can be loaded directly with SceneMap.load(...)
        extract_dir = tmp_path / "unzipped"
        zf.extractall(extract_dir)
        reloaded = SceneMap.load(extract_dir / "scenedex_demo_room" / "scene_map")
        assert reloaded.scene_id == "demo_room"
        assert reloaded.objects[0].profile.brand == "Muji"


def test_build_static_site_structure_and_manifest(tmp_path: Path) -> None:
    s5 = _make_sample_stage5(tmp_path, scene_id="pub_demo_1")
    site_dir = tmp_path / "gh_pages"
    res = build_static_site(
        site_dir,
        demo_dirs=[s5],
        submit_url="https://github.com/gaoxiang12/SceneDex/issues/new",
        submit_label="提交视频试建",
        include_video=True,
    )
    assert res["default_scene_id"] == "pub_demo_1"
    assert (site_dir / ".nojekyll").is_file()
    assert (site_dir / "index.html").is_file()
    assert (site_dir / "app.js").is_file()
    assert (site_dir / "style.css").is_file()
    assert (site_dir / "vendor" / "mini_zip.js").is_file()
    assert (site_dir / "vendor" / "three.module.min.js").is_file()

    manifest = json.loads((site_dir / "demos" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "static"
    assert manifest["submit_url"] == "https://github.com/gaoxiang12/SceneDex/issues/new"
    assert len(manifest["scenes"]) == 1
    rec = manifest["scenes"][0]
    assert rec["scene_id"] == "pub_demo_1"
    assert rec["payload_url"] == "demos/pub_demo_1/scene_payload.json"
    assert (site_dir / rec["payload_url"]).is_file()
    assert (site_dir / rec["path"] / "scene_stage5_complete.glb").is_file()
    assert (site_dir / rec["path"] / "videos" / "source.mp4").is_file()


def test_server_bundle_zip_download_endpoint(tmp_path: Path) -> None:
    s5 = _make_sample_stage5(tmp_path, scene_id="srv_demo")
    srv = create_viewer_server(results_dir=tmp_path, default_scene_id="srv_demo", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        with opener.open(f"{base}/api/scenes/srv_demo/bundle.zip") as resp:
            assert resp.status == 200
            assert "application/zip" in (resp.headers.get("Content-Type") or "")
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            names = set(zf.namelist())
            assert "scene_payload.json" in names
            assert "scene_stage5_complete.glb" in names
            assert "videos/source.mp4" in names

        with opener.open(f"{base}/api/bundle.zip?no_video=1") as resp2:
            raw2 = resp2.read()
        with zipfile.ZipFile(io.BytesIO(raw2), "r") as zf2:
            assert "videos/source.mp4" not in set(zf2.namelist())
    finally:
        srv.shutdown()
        srv.server_close()


def test_mini_zip_js_reads_python_exported_bundle(tmp_path: Path) -> None:
    """If Node.js >= 18 is installed, verify `vendor/mini_zip.js` unpacks a real Python bundle."""
    node = subprocess.run(["which", "node"], capture_output=True, text=True)
    if node.returncode != 0:
        return
    s5 = _make_sample_stage5(tmp_path, scene_id="js_compat")
    out_zip = tmp_path / "js_compat.zip"
    export_scene_bundle(s5, out_zip, include_video=True, wrap_folder=True)

    mini_zip_path = (Path(__file__).resolve().parents[1] / "src" / "scenedex" / "viz" / "static" / "vendor" / "mini_zip.js").resolve()
    js_script = f"""
import fs from 'node:fs';
import {{ parseZipArrayBuffer }} from 'file://{mini_zip_path}';
const buf = fs.readFileSync({json.dumps(str(out_zip))});
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const entries = await parseZipArrayBuffer(ab);
if (!entries.has('scene_payload.json')) throw new Error('missing scene_payload.json');
if (!entries.has('scene_stage5_complete.glb')) throw new Error('missing glb');
if (!entries.has('videos/source.mp4')) throw new Error('missing video');
const payload = JSON.parse(await entries.get('scene_payload.json').readText());
if (payload.scene_id !== 'js_compat') throw new Error('bad scene_id: ' + payload.scene_id);
const glb = await entries.get('scene_stage5_complete.glb').readBytes();
if (glb.byteLength < 10) throw new Error('bad glb length');
console.log('OK:' + payload.scene_id + ':' + entries.size);
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js_script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"node failed: stdout={res.stdout} stderr={res.stderr}"
    assert "OK:js_compat:" in res.stdout
