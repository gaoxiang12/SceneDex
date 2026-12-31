#!/usr/bin/env python3
"""Multi-GPU batch runner for Redwood RGB-D scenes using the unified Qwen4 pipeline.

Monitors `--candidate-gpus` (default: 1 3 4 5) via `nvidia-smi` and dispatches ready Redwood
scenes in parallel while sharing a single standing `Qwen4-35B-A3B-FP8` vLLM endpoint on `--vlm-gpu`
(default: GPU 6, cleanly shut down on exit).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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

from download_redwood import ALL_SCENES, _scene_ready  # noqa: E402
from scenedex.pipeline.stage3_5_valuation import summarize_scene_valuation  # noqa: E402
from scenedex.pipeline.stage3_profiler import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_DIR,
    DEFAULT_QWEN4_MODEL_NAME,
    LocalQwen4Server,
)
from scenedex.schema import SceneMap  # noqa: E402

REDWOOD_TITLES_ZH: dict[str, str] = {
    "bedroom": "Redwood · Bedroom（实景卧室）",
    "lounge": "Redwood · Lounge（实景休息区）",
    "loft": "Redwood · Loft（实景复式公寓）",
    "boardroom": "Redwood · Boardroom（实景会议室）",
    "apartment": "Redwood · Apartment（实景整套公寓）",
    "lobby": "Redwood · Lobby（实景大堂）",
    "livingroom1": "Redwood · Living Room 1（客厅基准1）",
    "livingroom2": "Redwood · Living Room 2（客厅基准2）",
    "office1": "Redwood · Office 1（办公室基准1）",
    "office2": "Redwood · Office 2（办公室基准2）",
}


def _is_reconstructed(results_dir: Path, scene: str) -> bool:
    out_dir = results_dir / f"stage5_redwood_{scene}"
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenes",
        nargs="+",
        choices=ALL_SCENES,
        default=["bedroom", "lounge", "livingroom1", "livingroom2", "office1", "office2"],
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/redwood"))
    parser.add_argument("--results-dir", type=Path, default=Path("result"))
    parser.add_argument("--logs-dir", type=Path, default=Path("result/batch_redwood_logs"))
    parser.add_argument("--status-json", type=Path, default=Path("result/batch_redwood_status.json"))
    parser.add_argument("--candidate-gpus", type=int, nargs="+", default=[1, 3, 4, 5])
    parser.add_argument("--vlm-gpu", type=int, default=6)
    parser.add_argument("--api-base", type=str, default="")
    parser.add_argument("--api-model", type=str, default=DEFAULT_QWEN4_MODEL_NAME)
    parser.add_argument("--keep-work-dir", action="store_true")
    args = parser.parse_args()

    args.logs_dir.mkdir(parents=True, exist_ok=True)
    ready_scenes = [s for s in args.scenes if _scene_ready(args.data_root / s)]
    missing = [s for s in args.scenes if s not in ready_scenes]
    todo = [s for s in ready_scenes if not _is_reconstructed(args.results_dir, s)]
    already = [s for s in ready_scenes if _is_reconstructed(args.results_dir, s)]
    print(
        f"[batch_redwood] Target={args.scenes} | ready={ready_scenes} | missing={missing} | already={already} | todo={todo}",
        flush=True,
    )
    if not todo:
        return 0

    status_lock = threading.Lock()
    status_map: dict[str, dict[str, Any]] = {s: {"status": "done", "cached": True} for s in already}
    for s in todo:
        status_map[s] = {"status": "queued"}

    def _flush_status() -> None:
        with status_lock:
            tmp = args.status_json.with_suffix(".tmp.json")
            tmp.write_text(
                json.dumps(
                    {
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "total_target": len(ready_scenes),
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

    standing_ok = _check_vlm_healthy(args.api_base)
    if standing_ok:
        print(f"[batch_redwood] Reusing standing Qwen4 server at {args.api_base}", flush=True)
        qwen_ctx = LocalQwen4Server(api_base=args.api_base, api_model=args.api_model)
    else:
        print(f"[batch_redwood] Launching shared LocalQwen4Server on GPU {args.vlm_gpu}...", flush=True)
        qwen_ctx = LocalQwen4Server(
            api_base="",
            api_model=args.api_model,
            model_dir=DEFAULT_QWEN4_MODEL_DIR,
            log_path=args.logs_dir / "qwen4_redwood_vllm.log",
        )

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

            def _run_scene(scene: str, gpu_id: int) -> None:
                t0 = time.perf_counter()
                scene_dir = (args.data_root / scene).resolve()
                out_dir = (args.results_dir / f"stage5_redwood_{scene}").resolve()
                work_dir = (args.results_dir / f"_work_redwood_{scene}").resolve()
                log_file = args.logs_dir / f"{scene}.log"
                title = REDWOOD_TITLES_ZH.get(scene, f"Redwood · {scene}")

                with status_lock:
                    status_map[scene] = {
                        "status": "running",
                        "gpu": gpu_id,
                        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                _flush_status()

                use_api = resolved_api_base if _check_vlm_healthy(resolved_api_base) else ""
                cmd = [
                    sys.executable,
                    str((REPO_ROOT / "scripts" / "run_pipeline.py").resolve()),
                    "--input", str(scene_dir),
                    "--input-type", "redwood",
                    "--scene-id", f"redwood_{scene}",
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
                    if proc.returncode == 0 and _is_reconstructed(args.results_dir, scene):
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
                            status_map[scene] = {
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
                            f"[gpu{gpu_id}] DONE redwood_{scene}: objs={n_obj} walls={n_walls} "
                            f"glb={glb_mb}MB val_med={val_med} ({dt:.1f}s)",
                            flush=True,
                        )
                    else:
                        tail = "\n".join(log_file.read_text(errors="ignore").splitlines()[-15:])
                        with status_lock:
                            status_map[scene] = {
                                "status": "failed",
                                "gpu": gpu_id,
                                "returncode": proc.returncode,
                                "elapsed_s": dt,
                                "error_tail": tail,
                            }
                        print(f"[gpu{gpu_id}] FAIL redwood_{scene} rc={proc.returncode} ({dt:.1f}s)", flush=True)
                except Exception as exc:
                    with status_lock:
                        status_map[scene] = {"status": "failed", "gpu": gpu_id, "error_tail": str(exc)}
                    print(f"[gpu{gpu_id}] EXCEPTION redwood_{scene}: {exc}", flush=True)
                finally:
                    with active_lock:
                        active_gpus.discard(gpu_id)
                    _flush_status()

            pending = list(todo)
            while pending or active_gpus:
                if pending:
                    gpu_stats = _query_gpu_stats()
                    with active_lock:
                        for gid in args.candidate_gpus:
                            if not pending:
                                break
                            if gid in active_gpus or gid == args.vlm_gpu:
                                continue
                            mem, util = gpu_stats.get(gid, (999999, 100))
                            if mem <= 1800 and util <= 15:
                                sc_next = pending.pop(0)
                                active_gpus.add(gid)
                                print(
                                    f"[scheduler] Dispatching redwood_{sc_next} -> GPU {gid} "
                                    f"(used={mem} MiB, util={util}%, remaining={len(pending)})",
                                    flush=True,
                                )
                                wt = threading.Thread(target=_run_scene, args=(sc_next, gid), daemon=False)
                                wt.start()
                                worker_threads.append(wt)
                time.sleep(4.0)

            for wt in worker_threads:
                wt.join()
    finally:
        if prev_vis is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_vis

    total_dt = round(time.perf_counter() - t_batch, 1)
    n_ok = sum(1 for s in ready_scenes if _is_reconstructed(args.results_dir, s))
    print(
        f"\n[batch_redwood COMPLETE] {n_ok}/{len(ready_scenes)} ready scenes done in {total_dt/60:.1f} min | "
        f"status={args.status_json}",
        flush=True,
    )
    return 0 if n_ok == len(ready_scenes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
