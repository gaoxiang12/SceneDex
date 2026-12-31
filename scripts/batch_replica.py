#!/usr/bin/env python3
"""Streaming download + dynamic multi-GPU batch runner for Replica RGB-D scenes (unified Qwen4 pipeline).

Pipeline design:
  - Producer thread downloads remaining Replica rooms (`room1`, `room2`, `office0`..`office4`)
    using pooled Keep-Alive HTTP connections (`scripts/download_replica.py`).
  - As soon as each room completes downloading (or is already cached on disk), it enters the
    reconstruction queue immediately — zero waiting for all rooms to finish downloading first!
  - Dynamic GPU scheduler monitors `--candidate-gpus` (default: 0 1 3 4 5 7) via `nvidia-smi`
    and dispatches each ready room to any GPU currently using < 12 GiB VRAM (excluding busy GPUs
    and the Qwen4 serving GPU).
  - Reuses a standing `Qwen4-35B-A3B-FP8` vLLM endpoint (`--api-base`, e.g. `http://127.0.0.1:38611/v1`)
    whenever healthy; if unavailable, automatically launches an ephemeral `LocalQwen4Server` on `--vlm-gpu`.
"""

from __future__ import annotations

import argparse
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

from download_replica import download_room  # noqa: E402
from scenedex.datasets.replica import REPLICA_ROOMS  # noqa: E402
from scenedex.pipeline.stage3_5_valuation import summarize_scene_valuation  # noqa: E402
from scenedex.pipeline.stage3_profiler import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_DIR,
    DEFAULT_QWEN4_MODEL_NAME,
    LocalQwen4Server,
)
from scenedex.schema import SceneMap  # noqa: E402

ROOM_TITLES_ZH: dict[str, str] = {
    "room0": "Replica · Room 0（客厅精装）",
    "room1": "Replica · Room 1（卧室精装）",
    "room2": "Replica · Room 2（餐厅客卧）",
    "office0": "Replica · Office 0（小型办公室）",
    "office1": "Replica · Office 1（紧凑工位室）",
    "office2": "Replica · Office 2（会客办公区）",
    "office3": "Replica · Office 3（多媒体会议室）",
    "office4": "Replica · Office 4（宽敞会议室）",
}


def _is_room_downloaded(data_root: Path, room: str) -> bool:
    rdir = data_root / room
    res = rdir / "results"
    if not (rdir / "traj.txt").is_file() or not res.is_dir():
        return False
    n_rgb = len(list(res.glob("frame*.jpg")))
    n_dep = len(list(res.glob("depth*.png")))
    return n_rgb >= 1990 and n_dep >= 1990


def _is_room_reconstructed(results_dir: Path, room: str) -> bool:
    out_dir = results_dir / f"stage5_replica_{room}"
    glb = out_dir / "scene_stage5_complete.glb"
    sg = out_dir / "scene_map" / "scene_graph.json"
    ov = out_dir / "stage5_3d_overview.jpg"
    return glb.is_file() and glb.stat().st_size > 10_000 and sg.is_file() and ov.is_file()


def _check_vlm_healthy(api_base: str) -> bool:
    if not api_base:
        return False
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{api_base.rstrip('/')}/models", timeout=3.0) as r:
            return r.status == 200
    except Exception:
        return False


def _query_gpu_stats() -> dict[int, tuple[int, int]]:
    """Return `{gpu_id: (memory_used_mib, gpu_util_pct)}`."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        res: dict[int, tuple[int, int]] = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit():
                res[int(parts[0])] = (int(parts[1]), int(parts[2]))
        return res
    except Exception:
        return {}


def _is_gpu_idle_for_dispatch(gpu_id: int, mem_mib: int, util_pct: int, max_busy_vram_mib: int) -> bool:
    """Avoid colliding with active workloads on shared GPUs while allowing idle GPUs (incl. GPU 7's 8GB idle baseline)."""
    if util_pct > 15:
        return False
    if gpu_id == 7:
        return mem_mib <= max(max_busy_vram_mib, 10000)
    return mem_mib <= 1800


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rooms",
        nargs="+",
        choices=list(REPLICA_ROOMS),
        default=["room1", "room2", "office0", "office1", "office2", "office3", "office4"],
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/replica"))
    parser.add_argument("--results-dir", type=Path, default=Path("result"))
    parser.add_argument("--logs-dir", type=Path, default=Path("result/batch_replica_logs"))
    parser.add_argument("--status-json", type=Path, default=Path("result/batch_replica_status.json"))
    parser.add_argument("--dl-workers", type=int, default=12)
    parser.add_argument("--hf-mirror", action="store_true")
    parser.add_argument("--candidate-gpus", type=int, nargs="+", default=[7, 0, 1, 3, 4, 5])
    parser.add_argument("--vlm-gpu", type=int, default=6)
    parser.add_argument("--api-base", type=str, default="http://127.0.0.1:38611/v1")
    parser.add_argument("--api-model", type=str, default=DEFAULT_QWEN4_MODEL_NAME)
    parser.add_argument("--max-busy-vram-mib", type=int, default=12000, help="Treat GPU as available if used VRAM <= this MiB.")
    parser.add_argument("--keep-work-dir", action="store_true")
    args = parser.parse_args()

    args.logs_dir.mkdir(parents=True, exist_ok=True)
    rooms = [r for r in args.rooms if not _is_room_reconstructed(args.results_dir, r)]
    already = [r for r in args.rooms if _is_room_reconstructed(args.results_dir, r)]
    print(
        f"[batch_replica] Target={len(args.rooms)} rooms | already_done={already} | todo={rooms}",
        flush=True,
    )
    if not rooms:
        return 0

    status_lock = threading.Lock()
    status_map: dict[str, dict[str, Any]] = {r: {"status": "done", "cached": True} for r in already}
    for r in rooms:
        status_map[r] = {"status": "queued_download"}

    def _flush_status() -> None:
        with status_lock:
            tmp = args.status_json.with_suffix(".tmp.json")
            tmp.write_text(
                json.dumps(
                    {
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "total_target": len(args.rooms),
                        "done": sum(1 for v in status_map.values() if v.get("status") == "done"),
                        "failed": sum(1 for v in status_map.values() if v.get("status") == "failed"),
                        "running": sum(1 for v in status_map.values() if v.get("status") == "running"),
                        "scenes": status_map,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(tmp, args.status_json)

    _flush_status()

    # Check standing Qwen4 server; if not running, spin up LocalQwen4Server on --vlm-gpu
    standing_ok = _check_vlm_healthy(args.api_base)
    if standing_ok:
        print(f"[batch_replica] Reusing standing Qwen4 server at {args.api_base}", flush=True)
        qwen_ctx = LocalQwen4Server(api_base=args.api_base, api_model=args.api_model)
    else:
        print(f"[batch_replica] Standing Qwen4 not reachable; launching LocalQwen4Server on GPU {args.vlm_gpu}...", flush=True)
        qwen_ctx = LocalQwen4Server(
            api_base="",
            api_model=args.api_model,
            model_dir=DEFAULT_QWEN4_MODEL_DIR,
            log_path=args.logs_dir / "qwen4_replica_vllm.log",
        )

    ready_q: queue.Queue[str | None] = queue.Queue()
    dl_done_event = threading.Event()

    def _downloader() -> None:
        try:
            for room in rooms:
                if _is_room_downloaded(args.data_root, room):
                    print(f"[dl] {room}: already downloaded (2000 RGB+Depth), enqueueing immediately.", flush=True)
                    with status_lock:
                        status_map[room] = {"status": "queued_reconstruct"}
                    _flush_status()
                    ready_q.put(room)
                    continue
                with status_lock:
                    status_map[room] = {"status": "downloading", "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
                _flush_status()
                t_d = time.perf_counter()
                ok_n, fail_n = download_room(
                    room,
                    args.data_root,
                    stride=1,
                    workers=args.dl_workers,
                    include_mesh=True,
                    hf_mirror=args.hf_mirror,
                )
                if fail_n > 0:
                    # One quick retry pass via hf-mirror
                    print(f"[dl] {room}: retrying {fail_n} failed files via hf-mirror...", flush=True)
                    _, fail_n = download_room(
                        room,
                        args.data_root,
                        stride=1,
                        workers=8,
                        include_mesh=True,
                        hf_mirror=True,
                    )
                if _is_room_downloaded(args.data_root, room):
                    print(
                        f"[dl] {room}: READY in {time.perf_counter()-t_d:.1f}s (dl={ok_n}, fail={fail_n}) -> enqueueing!",
                        flush=True,
                    )
                    with status_lock:
                        status_map[room] = {"status": "queued_reconstruct"}
                    _flush_status()
                    ready_q.put(room)
                else:
                    print(f"[dl] {room}: FAILED download (fail_n={fail_n})", flush=True)
                    with status_lock:
                        status_map[room] = {"status": "failed", "stage": "download", "failed_files": fail_n}
                    _flush_status()
        finally:
            dl_done_event.set()

    dl_thread = threading.Thread(target=_downloader, daemon=True)
    dl_thread.start()

    prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not standing_ok:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.vlm_gpu)

    t_batch = time.perf_counter()
    active_gpus: set[int] = set()
    active_lock = threading.Lock()
    worker_threads: list[threading.Thread] = []

    try:
        with qwen_ctx as (resolved_api_base, resolved_api_model):
            if prev_vis is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_vis

            def _run_room_on_gpu(room: str, gpu_id: int) -> None:
                t0 = time.perf_counter()
                scene_dir = (args.data_root / room).resolve()
                out_dir = (args.results_dir / f"stage5_replica_{room}").resolve()
                work_dir = (args.results_dir / f"_work_replica_{room}").resolve()
                log_file = args.logs_dir / f"{room}.log"
                title = ROOM_TITLES_ZH.get(room, f"Replica · {room}")

                with status_lock:
                    status_map[room] = {
                        "status": "running",
                        "gpu": gpu_id,
                        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                _flush_status()

                # Verify standing Qwen4 is still alive right before launch; if it stopped, let run_pipeline auto-start
                use_api = resolved_api_base if _check_vlm_healthy(resolved_api_base) else ""
                cmd = [
                    sys.executable,
                    str((REPO_ROOT / "scripts" / "run_pipeline.py").resolve()),
                    "--input", str(scene_dir),
                    "--input-type", "replica",
                    "--scene-id", f"replica_{room}",
                    "--title", title,
                    "--out-dir", str(out_dir),
                    "--work-dir", str(work_dir),
                    "--api-model", resolved_api_model,
                ]
                if use_api:
                    cmd.extend(["--api-base", use_api])

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env["PYTHONUNBUFFERED"] = "1"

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
                    if proc.returncode == 0 and _is_room_reconstructed(args.results_dir, room):
                        # Ensure valuation_summary is populated in final stage5 scene_graph.json
                        map_dir = out_dir / "scene_map"
                        sm = SceneMap.load(map_dir)
                        if not (sm.metadata or {}).get("valuation_summary"):
                            if any(o.profile.price_estimate is not None for o in sm.objects):
                                sm.metadata = dict(sm.metadata or {})
                                sm.metadata["valuation_summary"] = summarize_scene_valuation(
                                    sm, currency="CNY", mode="offline_vlm", model_name=resolved_api_model
                                )
                                sm.save(map_dir)
                        n_obj = len(sm.objects)
                        n_walls = sum(1 for st in sm.structures if st.label == "wall")
                        glb_mb = round((out_dir / "scene_stage5_complete.glb").stat().st_size / 1048576, 2)
                        val_med = ((sm.metadata or {}).get("valuation_summary") or {}).get("movable_replacement_total", {}).get("median")
                        if not args.keep_work_dir and work_dir.is_dir():
                            shutil.rmtree(work_dir, ignore_errors=True)
                        with status_lock:
                            status_map[room] = {
                                "status": "done",
                                "gpu": gpu_id,
                                "objects": n_obj,
                                "walls": n_walls,
                                "glb_mb": glb_mb,
                                "valuation_median_cny": val_med,
                                "elapsed_s": dt,
                                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            }
                        print(
                            f"[gpu{gpu_id}] DONE replica_{room}: objs={n_obj} walls={n_walls} "
                            f"glb={glb_mb}MB val_med={val_med} ({dt:.1f}s)",
                            flush=True,
                        )
                    else:
                        tail = "\n".join(log_file.read_text(errors="ignore").splitlines()[-15:])
                        with status_lock:
                            status_map[room] = {
                                "status": "failed",
                                "gpu": gpu_id,
                                "returncode": proc.returncode,
                                "elapsed_s": dt,
                                "error_tail": tail,
                            }
                        print(f"[gpu{gpu_id}] FAIL replica_{room} rc={proc.returncode} ({dt:.1f}s)", flush=True)
                except Exception as exc:
                    with status_lock:
                        status_map[room] = {"status": "failed", "gpu": gpu_id, "error_tail": str(exc)}
                    print(f"[gpu{gpu_id}] EXCEPTION replica_{room}: {exc}", flush=True)
                finally:
                    with active_lock:
                        active_gpus.discard(gpu_id)
                    _flush_status()

            # Dynamic GPU dispatch loop: assign ready rooms to any candidate GPU with <= max_busy_vram_mib
            pending_rooms: list[str] = []
            while True:
                # Drain any newly downloaded rooms from queue
                while True:
                    try:
                        r_item = ready_q.get_nowait()
                        if r_item is not None:
                            pending_rooms.append(r_item)
                    except queue.Empty:
                        break

                if pending_rooms:
                    gpu_stats = _query_gpu_stats()
                    with active_lock:
                        for gid in args.candidate_gpus:
                            if not pending_rooms:
                                break
                            if gid in active_gpus or gid == args.vlm_gpu:
                                continue
                            mem, util = gpu_stats.get(gid, (999999, 100))
                            if _is_gpu_idle_for_dispatch(gid, mem, util, args.max_busy_vram_mib):
                                room_next = pending_rooms.pop(0)
                                active_gpus.add(gid)
                                print(
                                    f"[scheduler] Dispatching replica_{room_next} -> GPU {gid} "
                                    f"(used={mem} MiB, util={util}%, remaining_queued={len(pending_rooms)})",
                                    flush=True,
                                )
                                wt = threading.Thread(target=_run_room_on_gpu, args=(room_next, gid), daemon=False)
                                wt.start()
                                worker_threads.append(wt)

                # Exit condition: downloads finished, no pending rooms, no active workers
                with active_lock:
                    n_act = len(active_gpus)
                if dl_done_event.is_set() and ready_q.empty() and not pending_rooms and n_act == 0:
                    break
                time.sleep(5.0)

            for wt in worker_threads:
                wt.join()
    finally:
        if prev_vis is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_vis

    dl_thread.join(timeout=10)
    total_dt = round(time.perf_counter() - t_batch, 1)
    n_ok = sum(1 for r in args.rooms if _is_room_reconstructed(args.results_dir, r))
    print(
        f"\n[batch_replica COMPLETE] {n_ok}/{len(args.rooms)} new rooms done in {total_dt/60:.1f} min | "
        f"status={args.status_json}",
        flush=True,
    )
    return 0 if n_ok == len(args.rooms) else 1


if __name__ == "__main__":
    raise SystemExit(main())
