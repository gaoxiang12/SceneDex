#!/usr/bin/env python3
"""Download official TUM RGB-D indoor sequences with resumable HTTP streaming."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import tarfile
import time

import requests
from requests.adapters import HTTPAdapter

TUM_SCENES: dict[str, dict[str, str]] = {
    "fr1_room": {
        "dir_name": "rgbd_dataset_freiburg1_room",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz",
        "desc": "Freiburg 1 · 办公房间环拍（746 MB）",
    },
    "fr3_long_office_household": {
        "dir_name": "rgbd_dataset_freiburg3_long_office_household",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz",
        "desc": "Freiburg 3 · 长轨迹办公/家居桌面环拍（1.38 GB）",
    },
    "fr2_desk": {
        "dir_name": "rgbd_dataset_freiburg2_desk",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk.tgz",
        "desc": "Freiburg 2 · 办公桌面与多物体场景（1.76 GB）",
    },
    "fr2_large_with_loop": {
        "dir_name": "rgbd_dataset_freiburg2_large_with_loop",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_large_with_loop.tgz",
        "desc": "Freiburg 2 · 大空间闭环扫描（2.66 GB）",
    },
    "fr1_desk": {
        "dir_name": "rgbd_dataset_freiburg1_desk",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
        "desc": "Freiburg 1 · 经典办公桌（~420 MB）",
    },
    "fr1_desk2": {
        "dir_name": "rgbd_dataset_freiburg1_desk2",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk2.tgz",
        "desc": "Freiburg 1 · 办公桌 2（~460 MB）",
    },
}

DEFAULT_INDOOR_SCENES: list[str] = [
    "fr1_room",
    "fr3_long_office_household",
    "fr2_desk",
    "fr2_large_with_loop",
]


def _make_session(no_proxy: bool = False) -> requests.Session:
    sess = requests.Session()
    if no_proxy:
        sess.trust_env = False
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "SceneDex-TUMDownloader/1.0"})
    return sess


def _scene_ready(sdir: Path) -> bool:
    return (
        (sdir / "rgb.txt").is_file()
        and (sdir / "depth.txt").is_file()
        and (sdir / "groundtruth.txt").is_file()
        and (sdir / "rgb").is_dir()
        and (sdir / "depth").is_dir()
        and any((sdir / "rgb").iterdir())
    )


def download_file(url: str, dst: Path, *, no_proxy: bool = False) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1024 and tarfile.is_tarfile(dst):
        print(f"[cached] {dst}", flush=True)
        return dst

    sess = _make_session(no_proxy)
    part_path = dst.with_suffix(dst.suffix + ".part")
    existing = part_path.stat().st_size if part_path.is_file() else 0
    done = existing
    total_size = 0
    t0 = time.perf_counter()
    last_rep = t0

    for attempt in range(1, 7):
        try:
            headers = {"Range": f"bytes={done}-"} if done > 0 else {}
            with sess.get(url, headers=headers, stream=True, timeout=(25, 120), allow_redirects=True) as r:
                r.raise_for_status()
                ctype = (r.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    raise IOError(f"Unexpected HTML response for {dst.name}: {r.text[:200]!r}")
                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr and cr.rsplit("/", 1)[-1].isdigit():
                        total_size = int(cr.rsplit("/", 1)[-1])
                    mode = "ab"
                else:
                    cl = int(r.headers.get("Content-Length", "0") or "0")
                    if cl > 0:
                        total_size = cl
                    done = 0
                    existing = 0
                    mode = "wb"

                if attempt == 1:
                    print(
                        f"[download] {dst.name} ({total_size / 1048576:.1f} MB, resume={done / 1048576:.1f} MB)",
                        flush=True,
                    )

                with part_path.open(mode) as out:
                    for buf in r.iter_content(chunk_size=1024 * 1024):
                        if not buf:
                            continue
                        out.write(buf)
                        done += len(buf)
                        now = time.perf_counter()
                        if now - last_rep >= 15.0:
                            dt = max(now - t0, 1e-3)
                            pct = (100.0 * done / total_size) if total_size > 0 else 0.0
                            print(
                                f"  [{dst.name}] {pct:5.1f}% "
                                f"({done / 1048576:.1f}/{total_size / 1048576:.1f} MB, "
                                f"{(done - existing) / dt / 1048576:.2f} MB/s)",
                                flush=True,
                            )
                            last_rep = now
            if total_size > 0 and done < total_size:
                raise IOError(f"Short stream {done}/{total_size}")
            break
        except Exception as exc:
            if attempt == 6:
                raise
            print(f"  [retry {attempt}/6] {dst.name} at {done / 1048576:.1f} MB: {exc}", flush=True)
            time.sleep(min(3 * attempt, 15))

    if not tarfile.is_tarfile(part_path):
        raise IOError(f"Downloaded archive {part_path} is not a valid tar.gz file")
    part_path.rename(dst)
    dt = max(time.perf_counter() - t0, 1e-3)
    print(
        f"  [{dst.name}] 100.0% ({done / 1048576:.1f} MB in {dt:.1f}s, {done / dt / 1048576:.2f} MB/s)",
        flush=True,
    )
    return dst


def download_scene(
    scene: str,
    output_dir: Path,
    *,
    keep_tgz: bool = False,
    no_proxy: bool = False,
) -> Path:
    meta = TUM_SCENES[scene]
    sdir = output_dir / meta["dir_name"]
    if _scene_ready(sdir):
        print(f"[ready] {scene} already extracted at {sdir}", flush=True)
        return sdir

    tgz_path = output_dir / "_downloads" / f"{meta['dir_name']}.tgz"
    download_file(meta["url"], tgz_path, no_proxy=no_proxy)

    print(f"[untar] {tgz_path.name} -> {output_dir}", flush=True)
    with tarfile.open(tgz_path, "r:gz") as tf:
        tf.extractall(output_dir)
    if not keep_tgz and tgz_path.is_file():
        tgz_path.unlink()
    return sdir


def print_status(output_dir: Path) -> None:
    print(f"TUM RGB-D directory: {output_dir.resolve()}")
    print(f"{'Key':28s} {'RGB':8s} {'Depth':8s} {'GT':6s}  {'Dir'}")
    print("-" * 76)
    for key, meta in TUM_SCENES.items():
        sdir = output_dir / meta["dir_name"]
        n_rgb = len(list((sdir / "rgb").glob("*.png"))) if (sdir / "rgb").is_dir() else 0
        n_dep = len(list((sdir / "depth").glob("*.png"))) if (sdir / "depth").is_dir() else 0
        has_gt = (sdir / "groundtruth.txt").is_file()
        print(f"{key:28s} {n_rgb:<8d} {n_dep:<8d} {'OK' if has_gt else '-':6s}  {meta['dir_name']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=list(TUM_SCENES.keys()), default=DEFAULT_INDOOR_SCENES)
    parser.add_argument("--output-dir", type=Path, default=Path("data/tum_rgbd"))
    parser.add_argument("--parallel", type=int, default=2, help="Number of scenes to download concurrently.")
    parser.add_argument("--keep-tgz", action="store_true")
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    if args.status:
        print_status(args.output_dir)
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.parallel <= 1 or len(args.scenes) <= 1:
        for sc in args.scenes:
            download_scene(sc, args.output_dir, keep_tgz=args.keep_tgz, no_proxy=args.no_proxy)
    else:
        with ThreadPoolExecutor(max_workers=min(args.parallel, len(args.scenes))) as pool:
            futs = {
                pool.submit(download_scene, sc, args.output_dir, keep_tgz=args.keep_tgz, no_proxy=args.no_proxy): sc
                for sc in args.scenes
            }
            for fut in as_completed(futs):
                fut.result()

    print_status(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
