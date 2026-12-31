"""Unit tests for `--public-mode` anonymous upload security, strict GPU queueing,
per-job `owner_token` privacy isolation, size caps, rate limiting, and read-only public demos.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap
from scenedex.viz.web_viewer import create_viewer_server


def _make_demo_scene(results_dir: Path, scene_id: str = "demo_pub") -> Path:
    s5 = results_dir / f"stage5_{scene_id}"
    map_dir = s5 / "scene_map"
    (map_dir / "assets" / "thumbs").mkdir(parents=True, exist_ok=True)
    (s5 / "scene_stage5_complete.glb").write_bytes(b"glTF-public-demo")
    (map_dir / "assets" / "thumbs" / "obj_001_chair.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    SceneMap(
        scene_id=scene_id,
        dataset="arkitscenes",
        objects=[
            ObjectInstance(
                instance_id="obj_001_chair",
                obb=OBB3D(center=(0.0, 0.0, 0.0), extent=(0.5, 0.5, 0.9)),
                profile=ObjectProfile(
                    category="chair",
                    fine_grained_name="Wooden Chair",
                    source="stage3_Qwen4-35B-A3B-FP8",
                ),
                mobility="semi_static",
                extra={"name_zh": "木椅"},
            )
        ],
    ).save(map_dir)
    return s5


def _write_fast_fake_pipeline(path: Path) -> Path:
    path.write_text(
        """#!/usr/bin/env python3
import argparse, json, os
from pathlib import Path
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile, SceneMap

parser = argparse.ArgumentParser()
parser.add_argument("--video", type=Path, required=True)
parser.add_argument("--scene-id", type=str, required=True)
parser.add_argument("--title", type=str, default="")
parser.add_argument("--out-dir", type=Path, required=True)
parser.add_argument("--work-dir", type=Path, required=True)
parser.add_argument("--progress-file", type=Path, required=True)
args, _ = parser.parse_known_args()

map_dir = args.out_dir / "scene_map"
(map_dir / "assets" / "thumbs").mkdir(parents=True, exist_ok=True)
(args.out_dir / "scene_stage5_complete.glb").write_bytes(b"glTF-private-" + args.scene_id.encode())
(args.out_dir / "source_video.mp4").write_bytes(args.video.read_bytes())
(args.out_dir / "preview_grid.jpg").write_bytes(b"\\xff\\xd8\\xff\\xd9")

SceneMap(
    scene_id=args.scene_id,
    dataset="phone_video",
    objects=[
        ObjectInstance(
            instance_id="obj_001_cup",
            obb=OBB3D(center=(0.1, 0.1, 0.1), extent=(0.1, 0.1, 0.1)),
            profile=ObjectProfile(category="cup", fine_grained_name="Private Cup", source="stage3_Qwen4"),
            mobility="dynamic",
            extra={"name_zh": "私有水杯", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")},
        )
    ],
    metadata={"title": args.title, "source_type": "phone_video"},
).save(map_dir)
""",
        encoding="utf-8",
    )
    return path


def _req(opener, url: str, *, method: str = "GET", body: bytes | dict | None = None, headers: dict | None = None):
    hdrs = dict(headers or {})
    data = None
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, bytes):
        data = body
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with opener.open(req) as resp:
        return resp.status, resp.read()


def test_public_mode_strict_gpu_queue_and_privacy_isolation(tmp_path: Path) -> None:
    results_dir = tmp_path / "result_public"
    jobs_dir = results_dir / "web_jobs"
    results_dir.mkdir(parents=True, exist_ok=True)
    _make_demo_scene(results_dir, "demo_pub")
    fake_script = _write_fast_fake_pipeline(tmp_path / "fake_pipe.py")

    # Simulate GPUs 0-3 ALL busy initially, then free GPU 2 later
    gpu_state = {
        0: {"gpu_id": 0, "memory_used_mib": 42000, "memory_total_mib": 73415, "utilization_gpu": 80},
        1: {"gpu_id": 1, "memory_used_mib": 38000, "memory_total_mib": 73415, "utilization_gpu": 75},
        2: {"gpu_id": 2, "memory_used_mib": 40000, "memory_total_mib": 73415, "utilization_gpu": 60},
        3: {"gpu_id": 3, "memory_used_mib": 35000, "memory_total_mib": 73415, "utilization_gpu": 50},
    }

    def _probe(allowed: list[int] | None):
        return [dict(v) for k, v in gpu_state.items() if allowed is None or k in allowed]

    srv = create_viewer_server(
        results_dir=results_dir,
        jobs_dir=jobs_dir,
        default_scene_id="demo_pub",
        enable_upload=True,
        public_mode=True,
        trust_proxy=True,
        allowed_gpus=[0, 1, 2, 3],
        gpus_per_job=1,
        max_concurrent_jobs=4,
        max_queue_size=2,
        max_upload_mb=1,
        max_active_per_ip=1,
        validate_video=False,
        gpu_probe_fn=_probe,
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
        # 1. Config exposes public_mode=True, NO passcode gate, and hides internal GPU pool hardware details
        _, raw_cfg = _req(opener, f"{base}/api/config")
        cfg = json.loads(raw_cfg)
        assert cfg["public_mode"] is True
        assert cfg["requires_access_code"] is False
        assert cfg["max_upload_mb"] == 1
        assert cfg["max_queue_size"] == 2
        assert "allowed_gpus" not in cfg
        assert "gpu_pool" not in cfg["queue"]
        assert cfg["queue"]["availability"] == "busy"

        # 2. Public Demo is read-only (PUT / DELETE / reset / revalue / search_price all 403)
        for method, path, payload in (
            ("PUT", "/api/scenes/demo_pub/objects/obj_001_chair", {"name_zh": "hacked"}),
            ("POST", "/api/scenes/demo_pub/objects/obj_001_chair/reset", {}),
            ("POST", "/api/scenes/demo_pub/objects/obj_001_chair/revalue", {}),
            ("POST", "/api/scenes/demo_pub/objects/obj_001_chair/search_price", {"query": "chair"}),
            ("DELETE", "/api/scenes/demo_pub/objects/obj_001_chair", None),
        ):
            try:
                _req(opener, f"{base}{path}", method=method, body=payload)
                raise AssertionError(f"Expected 403 on {method} {path}")
            except urllib.error.HTTPError as e:
                assert e.code == 403

        # 3. Oversized video rejected cleanly at create_job (> 1 MB)
        try:
            _req(
                opener,
                f"{base}/api/jobs",
                method="POST",
                body={"filename": "huge.mp4", "file_size": 2 * 1024 * 1024},
                headers={"X-Real-IP": "1.2.3.4"},
            )
            raise AssertionError("Expected 400 for oversized video")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # 4. User A submits anonymous job (no access_code needed), uploads chunks, finalizes
        st, raw_j1 = _req(
            opener,
            f"{base}/api/jobs",
            method="POST",
            body={"filename": "room_a.mp4", "file_size": 100, "title": "User A Room"},
            headers={"X-Real-IP": "10.0.0.1"},
        )
        assert st == 201
        j1 = json.loads(raw_j1)["job"]
        tok_a = j1["owner_token"]
        jid_a = j1["job_id"]
        sid_a = j1["scene_id"]
        assert tok_a and len(tok_a) >= 20

        # Same IP cannot exceed max_active_per_ip=1
        try:
            _req(
                opener,
                f"{base}/api/jobs",
                method="POST",
                body={"filename": "room_a2.mp4", "file_size": 100},
                headers={"X-Real-IP": "10.0.0.1"},
            )
            raise AssertionError("Expected 400 for per-IP active cap")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # Sparse offset jump is rejected!
        try:
            _req(
                opener,
                f"{base}/api/jobs/{jid_a}/chunk?offset=500",
                method="PUT",
                body=b"abc",
                headers={"X-Job-Token": tok_a},
            )
            raise AssertionError("Expected 400 for sparse offset jump")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # Stranger without token cannot write chunk or finalize User A's job
        try:
            _req(opener, f"{base}/api/jobs/{jid_a}/chunk?offset=0", method="PUT", body=b"abc")
            raise AssertionError("Expected 403 for missing token on chunk")
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # User A uploads & finalizes
        _req(opener, f"{base}/api/jobs/{jid_a}/chunk?offset=0", method="PUT", body=b"fake-video-a", headers={"X-Job-Token": tok_a})
        _req(opener, f"{base}/api/jobs/{jid_a}/finalize", method="POST", headers={"X-Job-Token": tok_a})

        # User B from another IP submits job #2 -> fills max_queue_size=2
        _, raw_j2 = _req(
            opener,
            f"{base}/api/jobs",
            method="POST",
            body={"filename": "room_b.mp4", "file_size": 100, "title": "User B Room"},
            headers={"X-Real-IP": "10.0.0.2"},
        )
        j2 = json.loads(raw_j2)["job"]
        tok_b = j2["owner_token"]
        jid_b = j2["job_id"]
        _req(opener, f"{base}/api/jobs/{jid_b}/chunk?offset=0", method="PUT", body=b"fake-video-b", headers={"X-Job-Token": tok_b})
        _req(opener, f"{base}/api/jobs/{jid_b}/finalize", method="POST", headers={"X-Job-Token": tok_b})

        # User C hits max_queue_size=2 immediately
        try:
            _req(
                opener,
                f"{base}/api/jobs",
                method="POST",
                body={"filename": "room_c.mp4", "file_size": 100},
                headers={"X-Real-IP": "10.0.0.3"},
            )
            raise AssertionError("Expected 400 when queue is full")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # 5. Strict GPU queue: since ALL GPUs 0-3 are busy, BOTH jobs MUST remain queued!
        time.sleep(0.8)
        _, raw_a = _req(opener, f"{base}/api/jobs/{jid_a}", headers={"X-Job-Token": tok_a})
        _, raw_b = _req(opener, f"{base}/api/jobs/{jid_b}", headers={"X-Job-Token": tok_b})
        ja_st = json.loads(raw_a)
        jb_st = json.loads(raw_b)
        assert ja_st["status"] == "queued" and ja_st["queue_position"] == 1
        assert jb_st["status"] == "queued" and jb_st["queue_position"] == 2

        # Privacy check: unauthenticated /api/jobs leaks ZERO jobs, only queue stats
        _, raw_anon_jobs = _req(opener, f"{base}/api/jobs")
        anon_jobs = json.loads(raw_anon_jobs)
        assert anon_jobs["jobs"] == []
        assert anon_jobs["queue"]["queued_count"] == 2

        # User B cannot view or delete User A's job
        for method in ("GET", "DELETE"):
            try:
                _req(opener, f"{base}/api/jobs/{jid_a}", method=method, headers={"X-Job-Token": tok_b})
                raise AssertionError(f"Expected 403 for cross-user {method}")
            except urllib.error.HTTPError as e:
                assert e.code == 403

        # 6. Free ONLY GPU 2 -> User A & B run on GPU 2 sequentially and complete!
        gpu_state[2]["memory_used_mib"] = 200
        gpu_state[2]["utilization_gpu"] = 0
        srv.job_manager._wake_event.set()

        deadline = time.time() + 15.0
        while time.time() < deadline:
            _, ra = _req(opener, f"{base}/api/jobs/{jid_a}", headers={"X-Job-Token": tok_a})
            if json.loads(ra)["status"] == "done":
                break
            time.sleep(0.2)
        _, ra = _req(opener, f"{base}/api/jobs/{jid_a}", headers={"X-Job-Token": tok_a})
        ja_done = json.loads(ra)
        assert ja_done["status"] == "done"
        assert "gpu_id" not in ja_done and "gpu_ids" not in ja_done
        assert ja_done.get("log_tail", "") == ""
        assert f"token={tok_a}" in ja_done["viewer_url"]

        # 7. Private scene isolation:
        # Anonymous /api/scenes sees ONLY public demo_pub (NOT User A's private room!)
        _, raw_pub_scenes = _req(opener, f"{base}/api/scenes")
        pub_ids = [s["scene_id"] for s in json.loads(raw_pub_scenes)["scenes"]]
        assert pub_ids == ["demo_pub"]

        # User B (wrong token) gets 403 on User A's scene, GLB, and bundle.zip!
        for sub in (
            f"/api/scenes/{sid_a}",
            f"/api/scenes/{sid_a}/bundle.zip",
            f"/scene_assets/by_scene/{sid_a}/scene_stage5_complete.glb",
        ):
            try:
                _req(opener, f"{base}{sub}?token={tok_b}")
                raise AssertionError(f"Expected 403 for User B accessing {sub}")
            except urllib.error.HTTPError as e:
                assert e.code == 403

        # User A WITH valid token CAN view scene, GLB, and download bundle.zip!
        _, raw_priv = _req(opener, f"{base}/api/scenes/{sid_a}?token={tok_a}")
        priv_payload = json.loads(raw_priv)
        assert priv_payload["scene_id"] == sid_a
        assert f"token={tok_a}" in priv_payload["glb_url"]
        # Internal model names and GPU IDs are scrubbed from public payloads
        assert priv_payload["objects"][0]["profile"]["source"] == "ai_profile"
        assert "cuda_visible_devices" not in priv_payload["objects"][0]["extra"]
        # While on disk, confirm the job actually ran exclusively on GPU 2
        disk_sm = SceneMap.load(results_dir / f"stage5_{sid_a}" / "scene_map")
        assert disk_sm.objects[0].extra["cuda_visible_devices"] == "2"

        st_glb, glb_bytes = _req(opener, f"{base}{priv_payload['glb_url']}")
        assert st_glb == 200 and glb_bytes.startswith(b"glTF-private-")

        st_zip, zip_bytes = _req(opener, f"{base}/api/scenes/{sid_a}/bundle.zip?token={tok_a}")
        assert st_zip == 200 and zip_bytes[:2] == b"PK"
    finally:
        srv.shutdown()
        srv.server_close()
