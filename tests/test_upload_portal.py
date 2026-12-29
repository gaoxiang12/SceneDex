"""Unit tests for the SceneDex phone video upload portal, chunked upload API, SQLite job queue,
and geometric alignment helpers in `phone_video_pipeline`.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from scenedex.pipeline.phone_video_pipeline import (
    _ransac_horizontal_floor_plane,
    _rotation_aligning_vec_to_z,
    prompts_for_scene_type,
)
from scenedex.viz.web_viewer import create_viewer_server


def test_phone_pipeline_geometry_and_prompts() -> None:
    # 1. Rotation alignment brings arbitrary tilted up vector to exact +Z
    tilted = np.array([0.25, -0.4, 0.88], dtype=np.float64)
    R = _rotation_aligning_vec_to_z(tilted)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert np.linalg.det(R) > 0.999
    aligned = R @ (tilted / np.linalg.norm(tilted))
    assert np.allclose(aligned, np.array([0.0, 0.0, 1.0]), atol=1e-6)

    # 2. RANSAC floor plane recovers tilted floor normal cleanly
    rng = np.random.default_rng(0)
    true_n = np.array([0.15, -0.1, 0.9836], dtype=np.float64)
    true_n /= np.linalg.norm(true_n)
    # Build orthonormal basis on plane
    u = np.cross(true_n, np.array([1.0, 0.0, 0.0]))
    u /= np.linalg.norm(u)
    v = np.cross(true_n, u)
    floor_pts = (
        rng.uniform(-2.0, 2.0, (600, 1)) * u
        + rng.uniform(-2.0, 2.0, (600, 1)) * v
        + rng.normal(0.0, 0.005, (600, 1)) * true_n
    )
    wall_pts = rng.uniform(-2.0, 2.0, (400, 3))
    wall_pts[:, 2] = rng.uniform(0.5, 2.2, 400)
    pts = np.concatenate([floor_pts, wall_pts], axis=0)

    fit = _ransac_horizontal_floor_plane(pts, z_init=np.array([0.0, 0.0, 1.0]))
    assert fit is not None
    est_n, _d, ratio = fit
    assert ratio > 0.4
    assert float(np.dot(est_n, true_n)) > 0.995

    # 3. Prompt presets & deduplication
    p_table = prompts_for_scene_type("tabletop", ["Coffee Mug", "custom gadget"])
    assert "laptop" in p_table
    assert "custom gadget" in p_table
    assert sum(1 for x in p_table if x.lower() == "coffee mug") == 1


def _write_fake_pipeline_script(path: Path) -> Path:
    path.write_text(
        """#!/usr/bin/env python3
import argparse, json
from pathlib import Path
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap

parser = argparse.ArgumentParser()
parser.add_argument("--video", type=Path, required=True)
parser.add_argument("--scene-id", type=str, required=True)
parser.add_argument("--title", type=str, default="")
parser.add_argument("--out-dir", type=Path, required=True)
parser.add_argument("--work-dir", type=Path, required=True)
parser.add_argument("--progress-file", type=Path, required=True)
parser.add_argument("--scene-type", type=str, default="indoor")
parser.add_argument("--mode", type=str, default="fast")
parser.add_argument("--extra-prompts", nargs="*", default=None)
args, _ = parser.parse_known_args()

assert args.video.is_file() and args.video.stat().st_size > 0
args.progress_file.parent.mkdir(parents=True, exist_ok=True)
args.progress_file.write_text(json.dumps({"stage": "stage2", "progress": 55, "message": "working"}))

map_dir = args.out_dir / "scene_map"
(map_dir / "assets" / "thumbs").mkdir(parents=True, exist_ok=True)
(args.out_dir / "scene_stage5_complete.glb").write_bytes(b"glTF-phone-demo")
(args.out_dir / "source_video.mp4").write_bytes(args.video.read_bytes())
(args.out_dir / "preview_grid.jpg").write_bytes(b"\\xff\\xd8\\xff\\xd9")

smap = SceneMap(
    scene_id=args.scene_id,
    dataset="phone_video",
    objects=[
        ObjectInstance(
            instance_id="obj_001_bottle",
            obb=OBB3D(center=(0.1, 0.2, 0.3), extent=(0.08, 0.08, 0.22)),
            profile=ObjectProfile(
                category="bottle",
                fine_grained_name="Cola Bottle",
                brand="Coca-Cola",
                source="stage3_Qwen3.5-9B",
            ),
            mobility="dynamic",
            observed_frame_ids=["1.200", "2.400"],
            extra={"name_zh": "可乐瓶"},
        )
    ],
    metadata={"title": args.title, "source_type": "phone_video", "video_start_ts": 0.0},
)
smap.save(map_dir)
""",
        encoding="utf-8",
    )
    return path


def test_chunked_upload_queue_worker_and_scene_discovery(tmp_path: Path) -> None:
    results_dir = tmp_path / "result"
    jobs_dir = results_dir / "web_jobs"
    results_dir.mkdir(parents=True, exist_ok=True)
    fake_script = _write_fake_pipeline_script(tmp_path / "fake_phone_pipeline.py")

    srv = create_viewer_server(
        results_dir=results_dir,
        jobs_dir=jobs_dir,
        enable_upload=True,
        access_code="secret123",
        pipeline_script=fake_script,
        host="127.0.0.1",
        port=0,
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET /upload serves upload HTML & /api/config exposes passcode requirement
        upload_html = opener.open(f"{base}/upload").read().decode("utf-8")
        assert "SceneDex 场景图鉴" in upload_html
        cfg = json.loads(opener.open(f"{base}/api/config").read().decode("utf-8"))
        assert cfg["upload_enabled"] is True
        assert cfg["requires_access_code"] is True

        # 2. Missing access code is rejected with 401
        bad_req = urllib.request.Request(
            f"{base}/api/jobs",
            data=json.dumps({"filename": "clip.mp4", "file_size": 100}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            opener.open(bad_req)
            raise AssertionError("Expected 401 without access code")
        except urllib.error.HTTPError as e:
            assert e.code == 401

        # 3. Create job with valid access code, upload 2 chunks, finalize
        auth_hdr = {"X-Access-Code": "secret123"}
        payload = b"FAKE_MP4_HEADER_" + (b"0123456789ABCDEF" * 64)
        create_req = urllib.request.Request(
            f"{base}/api/jobs",
            data=json.dumps(
                {
                    "filename": "living_room.mp4",
                    "file_size": len(payload),
                    "title": "我的客厅测试",
                    "scene_type": "indoor",
                    "mode": "fast",
                    "extra_prompts": "cola bottle, mug",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", **auth_hdr},
            method="POST",
        )
        created = json.loads(opener.open(create_req).read().decode("utf-8"))
        job = created["job"]
        assert job["mode"] == "quality"
        job_id = job["job_id"]
        scene_id = job["scene_id"]

        mid = len(payload) // 2
        for off, part in ((0, payload[:mid]), (mid, payload[mid:])):
            c_req = urllib.request.Request(
                f"{base}/api/jobs/{job_id}/chunk?offset={off}",
                data=part,
                headers={"Content-Type": "application/octet-stream", **auth_hdr},
                method="PUT",
            )
            cres = json.loads(opener.open(c_req).read().decode("utf-8"))
            assert cres["ok"] is True

        fin_req = urllib.request.Request(
            f"{base}/api/jobs/{job_id}/finalize",
            headers=auth_hdr,
            method="POST",
        )
        fin = json.loads(opener.open(fin_req).read().decode("utf-8"))
        assert fin["job"]["status"] in {"queued", "running", "done"}

        # 4. Poll until background worker finishes fake pipeline (<= 15s)
        deadline = time.time() + 15.0
        final_job = None
        while time.time() < deadline:
            cur = json.loads(opener.open(f"{base}/api/jobs/{job_id}").read().decode("utf-8"))
            if cur["status"] in {"done", "failed"}:
                final_job = cur
                break
            time.sleep(0.25)

        assert final_job is not None, "Worker did not finish job in time"
        assert final_job["status"] == "done", f"Job failed: {final_job.get('error')} | {final_job.get('log_tail')}"
        assert final_job["num_objects"] == 1
        assert final_job["viewer_url"] == f"/?scene={scene_id}"
        assert final_job["preview_url"] == f"/job_assets/{job_id}/preview_grid.jpg"
        assert opener.open(f"{base}{final_job['preview_url']}").read() == b"\xff\xd8\xff\xd9"

        # 5. SceneCatalog auto-discovered the new scene and serves it in 3D Studio API
        listing = json.loads(opener.open(f"{base}/api/scenes").read().decode("utf-8"))
        ids = [s["scene_id"] for s in listing["scenes"]]
        assert scene_id in ids
        scene_data = json.loads(opener.open(f"{base}/api/scenes/{scene_id}").read().decode("utf-8"))
        assert scene_data["objects"][0]["extra"]["name_zh"] == "可乐瓶"
        assert opener.open(f"{base}{scene_data['glb_url']}").read() == b"glTF-phone-demo"

        # 6. Deleting job removes both job and scene output cleanly
        del_req = urllib.request.Request(f"{base}/api/jobs/{job_id}", headers=auth_hdr, method="DELETE")
        dres = json.loads(opener.open(del_req).read().decode("utf-8"))
        assert dres["ok"] is True
        listing2 = json.loads(opener.open(f"{base}/api/scenes").read().decode("utf-8"))
        assert scene_id not in [s["scene_id"] for s in listing2["scenes"]]
    finally:
        srv.shutdown()
        srv.server_close()


def test_projective_uv_atlas_orientation_and_jpeg_glb(tmp_path: Path) -> None:
    import cv2
    from PIL import Image
    from pygltflib import GLTF2
    import trimesh

    from scenedex.datasets.base import CameraIntrinsics, RGBDFrame
    from scenedex.pipeline.uv_texturing import (
        bake_projective_uv_mesh,
        build_keyframe_texture_atlas,
        compress_glb_images_to_jpeg,
    )

    # Create a crisp 128x128 synthetic photo: top half RED, bottom half BLUE
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:64, :] = [255, 20, 20]    # top -> red
    img[64:, :] = [20, 40, 255]    # bottom -> blue
    rgb_p = tmp_path / "f0.jpg"
    cv2.imwrite(str(rgb_p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 98])

    depth = np.full((128, 128), 2.0, dtype=np.float32)
    intr = CameraIntrinsics(width=128, height=128, fx=128.0, fy=128.0, cx=64.0, cy=64.0)
    # Camera at origin looking down +Z (OpenCV convention: +X right, +Y down, +Z forward)
    pose_c2w = np.eye(4, dtype=np.float64)
    frame = RGBDFrame(frame_id="0.000", timestamp=0.0, rgb_path=rgb_p, depth_path=None, intrinsics=intr, pose_c2w=pose_c2w)

    atlas = build_keyframe_texture_atlas([frame], [depth], max_views=4, max_atlas_dim=512, pad_px=2)

    # Plane at z = 2.0: top edge y = -0.6 (projects to top of image -> RED), bottom edge y = +0.6 (BLUE)
    verts = np.array(
        [[-0.6, -0.6, 2.0], [0.6, -0.6, 2.0], [0.6, 0.6, 2.0], [-0.6, 0.6, 2.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    plane = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    tex_mesh = bake_projective_uv_mesh(plane, atlas, smooth_iters=2)
    uv = np.asarray(tex_mesh.visual.uv, dtype=np.float64)
    # Find vertices near top (y = -0.6) vs bottom (y = +0.6) and verify sampled atlas color
    top_idx = np.nonzero(tex_mesh.vertices[:, 1] < 0)[0]
    bot_idx = np.nonzero(tex_mesh.vertices[:, 1] > 0)[0]
    atlas_np = np.asarray(atlas.atlas_image)
    for idx_set, expect_r_gt_b in ((top_idx, True), (bot_idx, False)):
        u0, v0 = uv[idx_set[0]]
        px = int(np.clip(round(u0 * atlas.atlas_w), 0, atlas.atlas_w - 1))
        # trimesh v=1 is top (py=0), v=0 is bottom (py=H-1)
        py = int(np.clip(round((1.0 - v0) * atlas.atlas_h), 0, atlas.atlas_h - 1))
        r, g, b = [int(c) for c in atlas_np[py, px]]
        if expect_r_gt_b:
            assert r > 200 and b < 80, f"Expected RED on top vertex, got {(r, g, b)}"
        else:
            assert b > 200 and r < 80, f"Expected BLUE on bottom vertex, got {(r, g, b)}"

    # Export 2 meshes sharing the same atlas -> compress to JPEG -> verify single JPEG image in GLB
    sc = trimesh.Scene()
    sc.add_geometry(tex_mesh, node_name="scene_bg_surface", geom_name="scene_bg_surface")
    sc.add_geometry(tex_mesh.copy(), node_name="obj_001_box", geom_name="obj_001_box")
    glb_p = tmp_path / "textured.glb"
    sc.export(str(glb_p))
    compress_glb_images_to_jpeg(glb_p, quality=92)

    g = GLTF2.load(str(glb_p))
    assert len(g.images) == 1
    assert g.images[0].mimeType == "image/jpeg"
    # Verify reloaded GLB still opens cleanly in trimesh
    reloaded = trimesh.load(str(glb_p))
    assert len(reloaded.geometry) == 2


def test_unified_stage4_bundle_extractor_and_hd_uv_baking(tmp_path: Path) -> None:
    from types import SimpleNamespace
    import cv2
    import trimesh

    from scenedex.datasets.base import CameraIntrinsics, RGBDFrame
    from scenedex.pipeline.phone_video_pipeline import PhoneRGBDDataset
    from scenedex.pipeline.stage4_pipeline import extract_stage4_bundles
    from scenedex.pipeline.uv_texturing import bake_object_hd_uv_mesh, compress_glb_images_to_jpeg
    from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap

    # Bright red foreground box on a pure green background -> verifies SAM 3 mask bleed-fill blocks green!
    rgb_img = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb_img[:, :] = [15, 220, 20]  # green background
    rgb_img[60:180, 100:220] = [235, 35, 35]  # crisp red object
    rgb_p = tmp_path / "f0.jpg"
    depth_p = tmp_path / "d0.png"
    cv2.imwrite(str(rgb_p), cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 98])
    cv2.imwrite(str(depth_p), np.full((240, 320), 1500, dtype=np.uint16))

    intr = CameraIntrinsics(width=320, height=240, fx=280.0, fy=280.0, cx=160.0, cy=120.0)
    frames = [
        RGBDFrame(frame_id="0.000", timestamp=0.0, rgb_path=rgb_p, depth_path=depth_p, intrinsics=intr, pose_c2w=np.eye(4)),
        RGBDFrame(frame_id="1.000", timestamp=1.0, rgb_path=rgb_p, depth_path=depth_p, intrinsics=intr, pose_c2w=np.eye(4)),
    ]
    ds = PhoneRGBDDataset("test_q", tmp_path, frames)
    assert ds.gt_mesh_path is None  # Never attaches a TSDF mesh

    mask = np.zeros((240, 320), dtype=bool)
    mask[60:180, 100:220] = True
    obs_list = [
        SimpleNamespace(frame_id="0.000", label="chair", alt_labels=[], centroid=np.array([0.0, 0.0, 1.5]), score=0.9, sharpness=120.0, mask=mask),
        SimpleNamespace(frame_id="1.000", label="chair", alt_labels=[], centroid=np.array([0.02, 0.0, 1.5]), score=0.88, sharpness=110.0, mask=mask),
    ]
    smap = SceneMap(
        scene_id="test_q",
        dataset="phone_video",
        objects=[
            ObjectInstance(
                instance_id="obj_001_chair",
                obb=OBB3D(center=(0.0, 0.0, 1.5), extent=(0.5, 0.5, 0.8)),
                profile=ObjectProfile(category="chair", fine_grained_name="chair"),
                observed_frame_ids=["0.000", "1.000"],
                extra={"merged_views": 2, "num_points_3d": 500},
            )
        ],
    )
    manifest_p = extract_stage4_bundles(smap, tmp_path, ds, obs_list, tmp_path / "s4", max_objects=None, min_views=2)
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(m["objects"]) == 1
    bundle_p = Path(m["objects"][0]["bundle_path"])
    assert Path(m["objects"][0]["ref_rgba_path"]).is_file()
    assert bundle_p.is_file()

    # Bake per-object HD UV texture onto a 360° watertight cube at z=1.5
    cube = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
    cube.apply_translation([0.0, 0.0, 1.5])
    hd_cube = bake_object_hd_uv_mesh(cube, bundle_p, max_views=2, tile_size=256)
    assert isinstance(hd_cube.visual, trimesh.visual.TextureVisuals)
    assert hd_cube.visual.uv is not None and len(hd_cube.visual.uv) == len(hd_cube.vertices)

    # Verify foreground bleed-fill kept texture cleanly RED (zero green background bleed!)
    tex_np = np.asarray(hd_cube.visual.material.baseColorTexture)
    assert float(tex_np[:, :, 0].mean()) > 170.0
    assert float(tex_np[:, :, 1].mean()) < 120.0

    # Export & JPEG-compress per-object HD GLB
    out_glb = tmp_path / "hd_cube.glb"
    hd_cube.export(str(out_glb))
    compress_glb_images_to_jpeg(out_glb, quality=93)
    assert out_glb.is_file() and out_glb.stat().st_size > 1000



