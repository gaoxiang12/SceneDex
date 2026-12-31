#!/usr/bin/env python3
"""Download and inspect MuSHRoom (Multi-Sensor Hybrid Room Dataset) indoor room captures from Zenodo.

Official Zenodo records (TUTvision/MuSHRoom, WACV 2024):
  - iPhone RGB-D captures (10 rooms):     https://zenodo.org/records/10230733
  - Azure Kinect RGB-D captures (10 rooms): https://zenodo.org/records/10209072
  - Faro laser GT meshes & point clouds:  https://zenodo.org/records/10222321
  - Updated iPhone COLMAP poses & PCDs:   https://zenodo.org/records/13986996
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile
import urllib.error
import urllib.request

from scenedex.datasets.mushroom import MUSHROOM_ROOMS

ZENODO_RECORDS = {
    "iphone": "10230733",
    "kinect": "10209072",
    "faro": "10222321",
    "iphone_colmap_update": "13986996",
}


def build_mushroom_urls(room: str, sequences: list[str]) -> list[tuple[str, str]]:
    """Return `(filename, url)` pairs for a given MuSHRoom room and sensor list."""
    if room not in MUSHROOM_ROOMS:
        raise ValueError(f"Unknown MuSHRoom room {room!r}; valid rooms: {', '.join(MUSHROOM_ROOMS)}")
    pairs: list[tuple[str, str]] = []
    if "iphone" in sequences:
        fn = f"{room}_iphone.tar.gz"
        pairs.append((fn, f"https://zenodo.org/records/{ZENODO_RECORDS['iphone']}/files/{fn}?download=1"))
    if "kinect" in sequences:
        fn = f"{room}_kinect.tar.gz"
        pairs.append((fn, f"https://zenodo.org/records/{ZENODO_RECORDS['kinect']}/files/{fn}?download=1"))
    if "faro" in sequences:
        fn = f"{room}_mesh_pd.tar.gz"
        pairs.append((fn, f"https://zenodo.org/records/{ZENODO_RECORDS['faro']}/files/{fn}?download=1"))
    return pairs


def print_status(output_dir: Path) -> None:
    print(f"MuSHRoom directory: {output_dir.resolve()}")
    print(f"{'Room':14s} {'iPhone':10s} {'Kinect':10s} {'Faro GT':10s}")
    print("-" * 48)
    for room in MUSHROOM_ROOMS:
        rdir = output_dir / room
        has_ip = (rdir / "iphone" / "long_capture").is_dir()
        has_kn = (rdir / "kinect" / "long_capture").is_dir()
        has_gt = (rdir / "gt_mesh.ply").is_file() or (rdir / "gt_pd.ply").is_file()
        print(
            f"{room:14s} "
            f"{'READY' if has_ip else '-':10s} "
            f"{'READY' if has_kn else '-':10s} "
            f"{'READY' if has_gt else '-':10s}"
        )


def _download_archive(url: str, dst: Path, *, no_proxy: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1024:
        print(f"[cached] {dst}", flush=True)
        return

    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if no_proxy
        else urllib.request.build_opener()
    )
    req = urllib.request.Request(url, headers={"User-Agent": "SceneDex-DatasetDownloader/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[download] {dst.name} <- {url}", flush=True)
    try:
        with opener.open(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", "0"))
            done = 0
            with tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if total > 0 and done % (32 * 1024 * 1024) < len(chunk):
                        print(f"  {dst.name}: {100.0 * done / total:5.1f}% ({done/1048576:.1f}/{total/1048576:.1f} MB)", flush=True)
        tmp.rename(dst)
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="ignore")[:400]
        except Exception:
            pass
        tmp.unlink(missing_ok=True)
        if exc.code == 403 and ("unblock" in body.lower() or "unusual traffic" in body.lower()):
            raise RuntimeError(
                "Zenodo returned HTTP 403 anti-bot IP verification (/unblock) for this host network.\n"
                "Please download the archive in a browser (or from another host/IP) and place/extract it under "
                f"{dst.parent}:\n  {url}\n"
                "Official Zenodo records:\n"
                "  - iPhone:  https://zenodo.org/records/10230733\n"
                "  - Kinect:  https://zenodo.org/records/10209072\n"
                "  - Faro GT: https://zenodo.org/records/10222321\n"
                "  - COLMAP:  https://zenodo.org/records/13986996"
            ) from exc
        raise


def _extract_tar_gz(archive: Path, dst_dir: Path, *, keep_archive: bool = False) -> None:
    print(f"[extract] {archive.name} -> {dst_dir}", flush=True)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(dst_dir)
    if not keep_archive and archive.is_file():
        archive.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rooms",
        nargs="+",
        choices=list(MUSHROOM_ROOMS),
        default=["coffee_room", "computer", "koivu"],
        help="MuSHRoom room names to download (default: coffee_room computer koivu).",
    )
    parser.add_argument("--all", action="store_true", help="Download all 10 MuSHRoom rooms.")
    parser.add_argument(
        "--sensors",
        nargs="+",
        choices=["iphone", "kinect", "faro"],
        default=["iphone"],
        help="Sensor bundles to fetch (default: iphone).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/mushroom"))
    parser.add_argument("--status", action="store_true", help="Show local MuSHRoom readiness status.")
    parser.add_argument("--print-urls", action="store_true", help="Print official Zenodo download URLs and exit.")
    parser.add_argument("--no-proxy", action="store_true", help="Bypass HTTP/HTTPS proxy env vars.")
    parser.add_argument("--keep-archive", action="store_true", help="Keep .tar.gz archives after extraction.")
    args = parser.parse_args()

    if args.status:
        print_status(args.output_dir)
        return 0

    rooms = list(MUSHROOM_ROOMS) if args.all else list(args.rooms)
    if args.print_urls:
        for room in rooms:
            for fn, url in build_mushroom_urls(room, args.sensors):
                print(f"{room:14s} {fn:28s} {url}")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for room in rooms:
        for fn, url in build_mushroom_urls(room, args.sensors):
            dst = args.output_dir / fn
            _download_archive(url, dst, no_proxy=args.no_proxy)
            _extract_tar_gz(dst, args.output_dir, keep_archive=args.keep_archive)
    print_status(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
