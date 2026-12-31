#!/usr/bin/env python3
"""Batch download & run N unique-visit ARKitScenes scenes through the unified SceneDex Qwen4 pipeline.

Features:
  - Strictly deduplicates by `visit_id` (excluding all existing `result/stage5_*` and downloaded scenes).
  - Selects upright (`sky_direction == "Up"`), `is_in_upsampling == True`, `is_in_threedod == True` scenes
    and downloads the complete wide + gap-fill RGB-D bundle (`wide` + `wide_intrinsics` + `vga_wide` +
    `vga_wide_intrinsics` + `lowres_depth` + `confidence` + `lowres_wide.traj` + `annotation`) so sparse
    `wide/` temporal blind spots (30–96% missing frames) are completely eliminated.
  - Persists the exact scene list in `--manifest` for 100% resumability across interruptions.
  - Launches ONE shared standing `Qwen4-35B-A3B-FP8` vLLM server on `--vlm-gpu` and runs parallel
    reconstruction workers across `--worker-gpus` (zero per-scene Qwen4 cold starts!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from download_arkitscenes import (  # noqa: E402
    BASE_URL,
    download_file,
    extract_zip,
    resolve_asset_filenames,
)
from scenedex.pipeline.stage3_profiler import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_DIR,
    DEFAULT_QWEN4_MODEL_NAME,
    LocalQwen4Server,
)

WIDE_RGBD_ASSETS = [
    "wide",
    "wide_intrinsics",
    "vga_wide",
    "vga_wide_intrinsics",
    "lowres_depth",
    "confidence",
    "lowres_wide.traj",
    "annotation",
]


def load_raw_metadata(cache_path: Path, no_proxy: bool = True) -> list[dict[str, str]]:
    if cache_path.is_file() and cache_path.stat().st_size > 1000:
        with cache_path.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    url = f"{BASE_URL}/raw/metadata.csv"
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if no_proxy
        else urllib.request.build_opener()
    )
    text = opener.open(url, timeout=30).read().decode("utf-8")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def select_unique_scenes(
    rows: list[dict[str, str]],
    *,
    count: int,
    data_root: Path,
    results_dir: Path,
    manifest_path: Path,
) -> list[dict[str, str]]:
    """Select `count` new unique-`visit_id` scenes (or load existing manifest if already locked)."""
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        scenes = saved.get("scenes", [])
        if len(scenes) >= count:
            return scenes[:count]

    vid_to_visit = {r["video_id"]: r["visit_id"] for r in rows}

    # Exclude every visit_id already built in result/stage5_* or already present in data/arkitscenes/*/*
    existing_vids: set[str] = set()
    if results_dir.is_dir():
        for p in results_dir.glob("stage5_*"):
            if p.is_dir():
                existing_vids.add(p.name.replace("stage5_", ""))
    for split in ("Validation", "Training"):
        sdir = data_root / split
        if sdir.is_dir():
            for p in sdir.iterdir():
                if p.is_dir():
                    existing_vids.add(p.name)

    used_visits: set[str] = {vid_to_visit[v] for v in existing_vids if v in vid_to_visit}
    selected: list[dict[str, str]] = []

    # Prefer Validation first (up to all remaining unique visits), then Training, deterministically sorted
    for fold in ("Validation", "Training"):
        cands = [
            r
            for r in rows
            if r.get("fold") == fold
            and r.get("is_in_upsampling") == "True"
            and r.get("is_in_threedod") == "True"
            and r.get("sky_direction") == "Up"
            and r["video_id"] not in existing_vids
        ]
        cands.sort(key=lambda r: (r["visit_id"], r["video_id"]))
        for r in cands:
            if len(selected) >= count:
                break
            vis = r["visit_id"]
            if vis in used_visits:
                continue
            used_visits.add(vis)
            selected.append(r)

    if len(selected) < count:
        raise RuntimeError(f"Only found {len(selected)} unique-visit candidate scenes (requested {count}).")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "count": len(selected),
                "assets": WIDE_RGBD_ASSETS,
                "excluded_existing_visits": sorted(used_visits - {s["visit_id"] for s in selected}),
                "scenes": selected,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return selected


def is_scene_downloaded(scene_dir: Path, video_id: str) -> bool:
    if not scene_dir.is_dir():
        return False
    # Guard against partially downloaded/extracting scenes when streaming alongside a downloader
    if any(scene_dir.glob("*.part")) or any(scene_dir.glob("*.zip")):
        return False
    req_dirs = (
        "wide",
        "wide_intrinsics",
        "vga_wide",
        "vga_wide_intrinsics",
        "lowres_depth",
        "confidence",
    )
    if not all((scene_dir / d).is_dir() and any((scene_dir / d).iterdir()) for d in req_dirs):
        return False
    if not (scene_dir / "lowres_wide.traj").is_file():
        return False
    if not (scene_dir / f"{video_id}_3dod_annotation.json").is_file():
        return False
    return True


def is_scene_reconstructed(results_dir: Path, video_id: str) -> bool:
    out_dir = results_dir / f"stage5_{video_id}"
    glb = out_dir / "scene_stage5_complete.glb"
    sg = out_dir / "scene_map" / "scene_graph.json"
    return glb.is_file() and glb.stat().st_size > 10_000 and sg.is_file()


def download_one_scene(
    meta: dict[str, str],
    data_root: Path,
    *,
    connections: int = 8,
    no_proxy: bool = True,
) -> Path:
    vid = meta["video_id"]
    split = meta["fold"]
    scene_dir = data_root / split / vid
    scene_dir.mkdir(parents=True, exist_ok=True)

    meta_path = scene_dir / "metadata.csv"
    if not meta_path.is_file():
        with meta_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(meta.keys()))
            w.writeheader()
            w.writerow(meta)

    if is_scene_downloaded(scene_dir, vid):
        return scene_dir

    filenames = resolve_asset_filenames(vid, WIDE_RGBD_ASSETS, meta)
    for fname in filenames:
        url = f"{BASE_URL}/raw/{split}/{vid}/{fname}"
        dst = scene_dir / fname
        if fname.endswith(".zip"):
            extracted_dir = scene_dir / Path(fname).stem
            if extracted_dir.exists() and any(extracted_dir.iterdir()):
                continue
        download_file(url, dst, connections=connections, chunk_mb=2, no_proxy=no_proxy)
        if fname.endswith(".zip"):
            extract_zip(dst, scene_dir, keep_zip=False)
    return scene_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=50, help="Number of unique-visit scenes to run.")
    parser.add_argument("--data-root", type=Path, default=Path("data/arkitscenes"))
    parser.add_argument("--results-dir", type=Path, default=Path("result"))
    parser.add_argument("--manifest", type=Path, default=Path("result/batch_arkit50_manifest.json"))
    parser.add_argument("--status-json", type=Path, default=Path("result/batch_arkit50_status.json"))
    parser.add_argument("--logs-dir", type=Path, default=Path("result/batch_arkit50_logs"))
    parser.add_argument("--dl-workers", type=int, default=4, help="Parallel scene downloads.")
    parser.add_argument("--dl-connections", type=int, default=8, help="HTTP range connections per file.")
    parser.add_argument("--download-only", action="store_true", help="Only select & download scenes.")
    parser.add_argument("--wait-for-downloads", action="store_true", help="Skip Phase 1 downloads and stream scenes as an external downloader completes them.")
    parser.add_argument("--limit", type=int, default=None, help="Optionally process only first K scenes (e.g. 1 for pilot test).")
    parser.add_argument("--vlm-gpu", type=int, default=6, help="Dedicated GPU ID for standing Qwen4-35B-A3B-FP8 vLLM server.")
    parser.add_argument("--worker-gpus", type=int, nargs="+", default=[0, 1, 3, 4, 5], help="Parallel worker GPU IDs.")
    parser.add_argument("--api-base", type=str, default="", help="Optional already-running Qwen4 OpenAI API URL.")
    parser.add_argument("--api-model", type=str, default=DEFAULT_QWEN4_MODEL_NAME)
    parser.add_argument("--keep-work-dir", action="store_true", help="Keep intermediate result/_work_arkit_<id> directories.")
    parser.add_argument("--no-proxy", action="store_true", default=True)
    args = parser.parse_args()

    rows = load_raw_metadata(args.data_root / "metadata_raw.csv", no_proxy=args.no_proxy)
    scenes = select_unique_scenes(
        rows,
        count=args.count,
        data_root=args.data_root,
        results_dir=args.results_dir,
        manifest_path=args.manifest,
    )
    if args.limit is not None:
        scenes = scenes[: args.limit]

    n_val = sum(1 for s in scenes if s["fold"] == "Validation")
    n_trn = sum(1 for s in scenes if s["fold"] == "Training")
    unique_v = len({s["visit_id"] for s in scenes})
    print(
        f"[batch_arkit] Locked {len(scenes)} scenes (Validation={n_val}, Training={n_trn}, "
        f"unique visit_ids={unique_v}) | manifest={args.manifest}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 1: Parallel Download (resumable, compact wide RGB-D bundle)
    # ------------------------------------------------------------------
    dl_failed: list[str] = []
    if not args.wait_for_downloads:
        dl_todo = [
            s for s in scenes if not is_scene_downloaded(args.data_root / s["fold"] / s["video_id"], s["video_id"])
        ]
        print(
            f"[batch_arkit] Phase 1 Download: {len(scenes) - len(dl_todo)}/{len(scenes)} cached, "
            f"{len(dl_todo)} to download (dl_workers={args.dl_workers}).",
            flush=True,
        )
        t_dl = time.perf_counter()
        if dl_todo:
            done_dl = 0
            with ThreadPoolExecutor(max_workers=args.dl_workers) as pool:
                futs = {
                    pool.submit(
                        download_one_scene,
                        s,
                        args.data_root,
                        connections=args.dl_connections,
                        no_proxy=args.no_proxy,
                    ): s
                    for s in dl_todo
                }
                for fut in as_completed(futs):
                    s = futs[fut]
                    vid = s["video_id"]
                    done_dl += 1
                    try:
                        sdir = fut.result()
                        print(
                            f"[dl {done_dl:2d}/{len(dl_todo)}] OK {vid} ({s['fold']}, visit={s['visit_id']}) -> {sdir}",
                            flush=True,
                        )
                    except Exception as exc:
                        dl_failed.append(vid)
                        print(f"[dl {done_dl:2d}/{len(dl_todo)}] FAIL {vid}: {exc}", flush=True)
            print(
                f"[batch_arkit] Download finished in {time.perf_counter() - t_dl:.1f}s "
                f"(failed={len(dl_failed)}).",
                flush=True,
            )

    if args.download_only:
        return 0 if not dl_failed else 1

    # ------------------------------------------------------------------
    # Phase 2: Standing Qwen4 Server + Multi-GPU Parallel Reconstruction
    # ------------------------------------------------------------------
    already_done = [s["video_id"] for s in scenes if is_scene_reconstructed(args.results_dir, s["video_id"])]
    pending_all = [s for s in scenes if not is_scene_reconstructed(args.results_dir, s["video_id"])]
    rec_ready = [
        s for s in pending_all if is_scene_downloaded(args.data_root / s["fold"] / s["video_id"], s["video_id"])
    ]
    total_to_run = len(pending_all) if args.wait_for_downloads else len(rec_ready)
    print(
        f"[batch_arkit] Phase 2 Reconstruct: {len(already_done)}/{len(scenes)} already complete, "
        f"{len(rec_ready)} ready now / {total_to_run} target across worker GPUs={args.worker_gpus} "
        f"(Qwen4 GPU={args.vlm_gpu}, wait_for_downloads={args.wait_for_downloads}).",
        flush=True,
    )
    if total_to_run == 0:
        return 0

    args.logs_dir.mkdir(parents=True, exist_ok=True)
    status_lock = threading.Lock()
    status_map: dict[str, dict[str, Any]] = {}
    if args.status_json.is_file():
        try:
            status_map = json.loads(args.status_json.read_text(encoding="utf-8")).get("scenes", {})
        except Exception:
            status_map = {}

    for vid in already_done:
        status_map.setdefault(vid, {"status": "done", "skipped_cached": True})

    def _flush_status() -> None:
        with status_lock:
            n_ok = sum(1 for v in status_map.values() if v.get("status") == "done")
            n_fail = sum(1 for v in status_map.values() if v.get("status") == "failed")
            n_run = sum(1 for v in status_map.values() if v.get("status") == "running")
            tmp = args.status_json.with_suffix(".tmp.json")
            tmp.write_text(
                json.dumps(
                    {
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "total_target": len(scenes),
                        "done": n_ok,
                        "failed": n_fail,
                        "running": n_run,
                        "scenes": status_map,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(tmp, args.status_json)

    # Start ONE shared standing Qwen4-35B-A3B-FP8 server on `--vlm-gpu`
    prev_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.vlm_gpu)
    t_batch = time.perf_counter()
    try:
        with LocalQwen4Server(
            api_base=args.api_base,
            api_model=args.api_model,
            model_dir=DEFAULT_QWEN4_MODEL_DIR,
            max_model_len=16384,
            max_images_per_prompt=10,
            log_path=args.logs_dir / "qwen4_standing_vllm.log",
        ) as (api_base, api_model):
            # Restore env for worker subprocesses (each worker gets its own CUDA_VISIBLE_DEVICES)
            if prev_cuda_vis is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_vis

            job_q: queue.Queue[dict[str, str] | None] = queue.Queue()
            enqueued_ids: set[str] = set()
            for s in rec_ready:
                job_q.put(s)
                enqueued_ids.add(s["video_id"])

            num_workers = len(args.worker_gpus[: max(1, total_to_run)])

            def _feeder_loop() -> None:
                if args.wait_for_downloads:
                    last_new_ts = time.perf_counter()
                    while len(enqueued_ids) < len(pending_all):
                        added = 0
                        for s in pending_all:
                            vid = s["video_id"]
                            if vid in enqueued_ids:
                                continue
                            if is_scene_downloaded(args.data_root / s["fold"] / vid, vid):
                                job_q.put(s)
                                enqueued_ids.add(vid)
                                added += 1
                                last_new_ts = time.perf_counter()
                        if len(enqueued_ids) >= len(pending_all):
                            break
                        if added == 0:
                            if time.perf_counter() - last_new_ts > 1500.0:
                                print("[batch_arkit] Feeder timed out waiting for remaining downloads.", flush=True)
                                break
                            time.sleep(5.0)
                for _ in range(num_workers):
                    job_q.put(None)

            feeder = threading.Thread(target=_feeder_loop, daemon=True)
            feeder.start()

            completed_counter = [0]

            def _worker_loop(gpu_id: int) -> None:
                while True:
                    s = job_q.get()
                    if s is None:
                        job_q.task_done()
                        return
                    vid = s["video_id"]
                    split = s["fold"]
                    vis = s["visit_id"]
                    scene_dir = (args.data_root / split / vid).resolve()
                    out_dir = (args.results_dir / f"stage5_{vid}").resolve()
                    work_dir = (args.results_dir / f"_work_arkit_{vid}").resolve()
                    log_file = args.logs_dir / f"{vid}.log"

                    with status_lock:
                        status_map[vid] = {
                            "status": "running",
                            "gpu": gpu_id,
                            "fold": split,
                            "visit_id": vis,
                            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        }
                    _flush_status()

                    cmd = [
                        sys.executable,
                        str((REPO_ROOT / "scripts" / "run_pipeline.py").resolve()),
                        "--input",
                        str(scene_dir),
                        "--input-type",
                        "arkitscenes",
                        "--scene-id",
                        vid,
                        "--title",
                        f"ARKit {vid}",
                        "--out-dir",
                        str(out_dir),
                        "--work-dir",
                        str(work_dir),
                        "--api-base",
                        api_base,
                        "--api-model",
                        api_model,
                    ]
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                    env["PYTHONUNBUFFERED"] = "1"

                    t0 = time.perf_counter()
                    try:
                        with log_file.open("w", encoding="utf-8") as lf:
                            proc = subprocess.run(
                                cmd,
                                cwd=str(REPO_ROOT),
                                env=env,
                                stdout=lf,
                                stderr=subprocess.STDOUT,
                                text=True,
                            )
                        dt = round(time.perf_counter() - t0, 1)
                        if proc.returncode == 0 and is_scene_reconstructed(args.results_dir, vid):
                            sg_data = json.loads((out_dir / "scene_map" / "scene_graph.json").read_text(encoding="utf-8"))
                            n_obj = len(sg_data.get("objects", []))
                            n_walls = sum(1 for st in sg_data.get("structures", []) if st.get("label") == "wall")
                            glb_mb = round((out_dir / "scene_stage5_complete.glb").stat().st_size / 1048576, 2)
                            if not args.keep_work_dir and work_dir.is_dir():
                                shutil.rmtree(work_dir, ignore_errors=True)
                            with status_lock:
                                completed_counter[0] += 1
                                idx_done = completed_counter[0]
                                status_map[vid] = {
                                    "status": "done",
                                    "gpu": gpu_id,
                                    "fold": split,
                                    "visit_id": vis,
                                    "objects": n_obj,
                                    "walls": n_walls,
                                    "glb_mb": glb_mb,
                                    "elapsed_s": dt,
                                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                }
                            print(
                                f"[gpu{gpu_id}] ({idx_done:2d}/{total_to_run}) DONE {vid} (visit={vis}): "
                                f"objs={n_obj} walls={n_walls} glb={glb_mb}MB ({dt:.1f}s)",
                                flush=True,
                            )
                        else:
                            tail = "\n".join(log_file.read_text(errors="ignore").splitlines()[-12:])
                            with status_lock:
                                completed_counter[0] += 1
                                idx_done = completed_counter[0]
                                status_map[vid] = {
                                    "status": "failed",
                                    "gpu": gpu_id,
                                    "fold": split,
                                    "visit_id": vis,
                                    "returncode": proc.returncode,
                                    "elapsed_s": dt,
                                    "error_tail": tail,
                                }
                            print(
                                f"[gpu{gpu_id}] ({idx_done:2d}/{total_to_run}) FAIL {vid} rc={proc.returncode} ({dt:.1f}s)",
                                flush=True,
                            )
                    except Exception as exc:
                        with status_lock:
                            completed_counter[0] += 1
                            status_map[vid] = {
                                "status": "failed",
                                "gpu": gpu_id,
                                "fold": split,
                                "visit_id": vis,
                                "error_tail": str(exc),
                            }
                        print(f"[gpu{gpu_id}] EXCEPTION on {vid}: {exc}", flush=True)
                    finally:
                        _flush_status()
                        job_q.task_done()

            threads = [
                threading.Thread(target=_worker_loop, args=(gid,), daemon=False)
                for gid in args.worker_gpus[:num_workers]
            ]
            for t in threads:
                t.start()
            feeder.join()
            for t in threads:
                t.join()
    finally:
        if prev_cuda_vis is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_vis

    total_dt = round(time.perf_counter() - t_batch, 1)
    n_done = sum(1 for s in scenes if is_scene_reconstructed(args.results_dir, s["video_id"]))
    n_fail = len(scenes) - n_done
    print(
        f"\n[batch_arkit COMPLETE] {n_done}/{len(scenes)} reconstructed (failed={n_fail}) "
        f"in {total_dt:.1f}s ({total_dt/60:.1f} min) | status={args.status_json}",
        flush=True,
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
