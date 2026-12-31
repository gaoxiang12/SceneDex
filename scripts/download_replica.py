#!/usr/bin/env python3
"""Download NICE-SLAM Replica RGB-D rooms from HuggingFace `voviktyl/Replica-SLAM` (pooled HTTP Keep-Alive)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
import time
import urllib.request

import requests
from requests.adapters import HTTPAdapter

from scenedex.datasets.replica import REPLICA_ROOMS

DEFAULT_HF_REPO = "voviktyl/Replica-SLAM"

_thread_local = threading.local()


def _get_session(no_proxy: bool) -> requests.Session:
    key = "sess_direct" if no_proxy else "sess_proxy"
    sess = getattr(_thread_local, key, None)
    if sess is None:
        sess = requests.Session()
        if no_proxy:
            sess.trust_env = False
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=0)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": "SceneDex-ReplicaDownloader/2.0"})
        setattr(_thread_local, key, sess)
    return sess


def _download_one(
    rel_path: str,
    dst: Path,
    *,
    primary_endpoint: str,
    primary_no_proxy: bool,
    repo: str = DEFAULT_HF_REPO,
) -> int:
    if dst.is_file() and dst.stat().st_size > 0:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")

    # Try primary endpoint (Keep-Alive), and on final retries also allow domestic hf-mirror fallback
    endpoints = [(primary_endpoint, primary_no_proxy)]
    if "hf-mirror.com" not in primary_endpoint:
        endpoints.append(("https://hf-mirror.com", True))

    last_exc: Exception | None = None
    for attempt in range(1, 7):
        ep, np_flag = endpoints[0] if attempt <= 4 else endpoints[-1]
        url = f"{ep.rstrip('/')}/datasets/{repo}/resolve/main/{rel_path}"
        sess = _get_session(np_flag)
        try:
            with sess.get(url, stream=True, timeout=(15, 45)) as resp:
                resp.raise_for_status()
                n = 0
                with tmp.open("wb") as out:
                    for chunk in resp.iter_content(chunk_size=262144):
                        if chunk:
                            out.write(chunk)
                            n += len(chunk)
            if n <= 0:
                raise IOError(f"Empty download for {rel_path}")
            tmp.rename(dst)
            return n
        except Exception as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            time.sleep(min(1.5 * attempt, 6.0))
    assert last_exc is not None
    raise last_exc


def list_room_files(
    room: str,
    *,
    stride: int = 1,
    include_mesh: bool = True,
    hf_endpoint: str = "https://huggingface.co",
    repo: str = DEFAULT_HF_REPO,
    no_proxy: bool = False,
) -> list[str]:
    """Fetch remote file list for one Replica room from HF API and optionally apply frame stride."""
    sess = _get_session(no_proxy)
    api_url = f"{hf_endpoint.rstrip('/')}/api/datasets/{repo}"
    resp = sess.get(api_url, timeout=25)
    resp.raise_for_status()
    data = resp.json()
    sibs = [s["rfilename"] for s in data.get("siblings", [])]

    selected: list[str] = []
    traj_rel = f"{room}/traj.txt"
    if traj_rel in sibs:
        selected.append(traj_rel)

    prefix = f"{room}/results/"
    for fn in sibs:
        if not fn.startswith(prefix):
            continue
        name = Path(fn).name
        if stride <= 1:
            selected.append(fn)
        else:
            digits = "".join(ch for ch in Path(name).stem if ch.isdigit())
            if digits and (int(digits) % stride == 0):
                selected.append(fn)

    if include_mesh:
        mesh_rel = f"cull_replica_mesh/{room}.ply"
        if mesh_rel in sibs:
            selected.append(mesh_rel)
    return sorted(selected)


def download_room(
    room: str,
    output_dir: Path,
    *,
    stride: int = 1,
    workers: int = 12,
    include_mesh: bool = True,
    hf_mirror: bool = False,
    no_proxy: bool = False,
) -> tuple[int, int]:
    """Download one Replica room completely. Returns `(downloaded_count, failed_count)`."""
    hf_endpoint = "https://hf-mirror.com" if hf_mirror else "https://huggingface.co"
    eff_no_proxy = True if hf_mirror else no_proxy
    files = list_room_files(
        room,
        stride=max(1, stride),
        include_mesh=include_mesh,
        hf_endpoint=hf_endpoint,
        no_proxy=eff_no_proxy,
    )
    todo = [fn for fn in files if not (output_dir / fn).is_file() or (output_dir / fn).stat().st_size == 0]
    print(
        f"[replica] {room}: {len(files) - len(todo)}/{len(files)} cached, "
        f"{len(todo)} to download (stride={stride}, workers={workers}, endpoint={hf_endpoint})",
        flush=True,
    )
    if not todo:
        return 0, 0

    t0 = time.perf_counter()
    done_cnt = 0
    total_bytes = 0
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                _download_one,
                fn,
                output_dir / fn,
                primary_endpoint=hf_endpoint,
                primary_no_proxy=eff_no_proxy,
            ): fn
            for fn in todo
        }
        for fut in as_completed(futs):
            fn = futs[fut]
            done_cnt += 1
            try:
                total_bytes += fut.result()
            except Exception as exc:
                failed.append(fn)
                print(f"  [FAIL] {fn}: {exc}", flush=True)
            if done_cnt % 400 == 0 or done_cnt == len(todo):
                dt = max(time.perf_counter() - t0, 1e-3)
                print(
                    f"  [{room}] {done_cnt}/{len(todo)} ({100.0*done_cnt/len(todo):5.1f}%) | "
                    f"{total_bytes/1048576:.1f} MB | {total_bytes/dt/1048576:.2f} MB/s",
                    flush=True,
                )
    return done_cnt - len(failed), len(failed)


def print_status(output_dir: Path) -> None:
    print(f"Replica directory: {output_dir.resolve()}")
    print(f"{'Room':10s} {'RGB':8s} {'Depth':8s} {'Traj':8s} {'GT Mesh':10s}")
    print("-" * 48)
    for room in REPLICA_ROOMS:
        rdir = output_dir / room
        res_dir = rdir / "results"
        n_rgb = len(list(res_dir.glob("frame*.jpg"))) if res_dir.is_dir() else 0
        n_dep = len(list(res_dir.glob("depth*.png"))) if res_dir.is_dir() else 0
        has_traj = (rdir / "traj.txt").is_file()
        has_mesh = (output_dir / "cull_replica_mesh" / f"{room}.ply").is_file() or (rdir / f"{room}_mesh.ply").is_file()
        print(
            f"{room:10s} {n_rgb:<8d} {n_dep:<8d} "
            f"{'OK' if has_traj else '-':8s} {'OK' if has_mesh else '-':10s}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rooms", nargs="+", choices=list(REPLICA_ROOMS), default=["room0"])
    parser.add_argument("--all", action="store_true", help="Download all 8 Replica rooms.")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride (1 = ALL 2,000 frames).")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent HTTP Keep-Alive file downloads.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/replica"))
    parser.add_argument("--hf-mirror", action="store_true", help="Use domestic hf-mirror.com (with --no-proxy).")
    parser.add_argument("--no-proxy", action="store_true", help="Bypass HTTP/HTTPS proxy env vars.")
    parser.add_argument("--no-mesh", action="store_true", help="Skip cull_replica_mesh/<room>.ply.")
    parser.add_argument("--status", action="store_true", help="Show local Replica readiness status.")
    args = parser.parse_args()

    if args.status:
        print_status(args.output_dir)
        return 0

    rooms = list(REPLICA_ROOMS) if args.all else list(args.rooms)
    total_fail = 0
    for room in rooms:
        _, n_fail = download_room(
            room,
            args.output_dir,
            stride=args.stride,
            workers=args.workers,
            include_mesh=not args.no_mesh,
            hf_mirror=args.hf_mirror,
            no_proxy=args.no_proxy,
        )
        total_fail += n_fail

    print_status(args.output_dir)
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
