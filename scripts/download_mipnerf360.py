#!/usr/bin/env python3
"""Download Mip-NeRF 360 indoor scenes (`room`, `kitchen`, `counter`, `bonsai`) selectively via HTTP Range.

Instead of downloading the full 11.95 GB `360_v2.zip` (mostly outdoor scenes & duplicate pyramids),
this script reads the ZIP Central Directory via RFC 7233 HTTP Range and fetches only the exact byte
ranges for the requested scenes (`images_2/` ~1558x1038 DSLR + `sparse/` + `poses_bounds.npy`,
total ~1.26 GB for all 4 indoor scenes — 9.5x smaller and faster!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
from pathlib import Path
import struct
import time
import zipfile
import zlib

import requests
from requests.adapters import HTTPAdapter

MIPNERF360_URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
INDOOR_SCENES: tuple[str, ...] = ("room", "kitchen", "counter", "bonsai")
ALL_SCENES: tuple[str, ...] = ("room", "kitchen", "counter", "bonsai", "bicycle", "garden", "stump", "flowers", "treehill")


def _make_session(no_proxy: bool = False) -> requests.Session:
    sess = requests.Session()
    if no_proxy:
        sess.trust_env = False
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "SceneDex-MipNeRF360Downloader/2.0"})
    return sess


class _HTTPRangeFile(io.IOBase):
    """Minimal seekable read-only file backed by HTTP Range requests (for ZIP Central Directory)."""

    def __init__(self, sess: requests.Session, url: str, size: int) -> None:
        self._sess = sess
        self._url = url
        self._size = size
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        end = (self._size - 1) if (n is None or n < 0) else min(self._size - 1, self._pos + n - 1)
        r = self._sess.get(self._url, headers={"Range": f"bytes={self._pos}-{end}"}, timeout=45)
        r.raise_for_status()
        data = r.content
        self._pos += len(data)
        return data


def _extract_member_from_local_bytes(info: zipfile.ZipInfo, raw: bytes, dst: Path) -> None:
    """Parse ZIP local file header + decompress payload directly to `dst`."""
    if len(raw) < 30 or raw[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(f"Invalid local header for {info.filename}")
    fname_len, extra_len = struct.unpack("<HH", raw[26:30])
    data_off = 30 + fname_len + extra_len
    comp = raw[data_off : data_off + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        payload = comp
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(comp, -zlib.MAX_WBITS)
    else:
        raise NotImplementedError(f"Unsupported ZIP compression {info.compress_type} for {info.filename}")
    if (zlib.crc32(payload) & 0xFFFFFFFF) != info.CRC:
        raise zipfile.BadZipFile(f"CRC mismatch for {info.filename}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(dst)


def _fetch_member_group(
    url: str,
    group: list[zipfile.ZipInfo],
    output_dir: Path,
    *,
    no_proxy: bool = False,
) -> tuple[int, int]:
    """Fetch a contiguous group of ZIP members in one HTTP Range GET and extract them."""
    lo = group[0].header_offset
    # Add generous 256B margin on the last entry for local header + extra field
    last = group[-1]
    hi = last.header_offset + 30 + len(last.filename.encode("utf-8")) + 256 + last.compress_size
    sess = _make_session(no_proxy)
    for attempt in range(1, 7):
        try:
            with sess.get(url, headers={"Range": f"bytes={lo}-{hi}"}, stream=True, timeout=(25, 180)) as r:
                r.raise_for_status()
                buf = bytearray()
                for blk in r.iter_content(chunk_size=512 * 1024):
                    if blk:
                        buf.extend(blk)
            raw_all = bytes(buf)
            n_ok = 0
            for info in group:
                rel = info.header_offset - lo
                _extract_member_from_local_bytes(info, raw_all[rel:], output_dir / info.filename)
                n_ok += 1
            return n_ok, len(raw_all)
        except Exception as exc:
            if attempt == 6:
                raise
            print(f"  [retry {attempt}/6] {group[0].filename}.. ({len(group)} files): {exc}", flush=True)
            time.sleep(min(2 * attempt, 12))
    raise RuntimeError("unreachable")


def download_selective(
    scenes: list[str],
    output_dir: Path,
    *,
    image_scale: str = "images_2",
    include_sparse: bool = True,
    workers: int = 6,
    batch_mb: int = 12,
    no_proxy: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sess = _make_session(no_proxy)
    total_zip_size = int(sess.head(MIPNERF360_URL, timeout=30).headers["Content-Length"])
    zf = zipfile.ZipFile(_HTTPRangeFile(sess, MIPNERF360_URL, total_zip_size), "r")

    want_prefixes: list[str] = []
    for sc in scenes:
        want_prefixes.append(f"{sc}/{image_scale}/")
        if include_sparse:
            want_prefixes.append(f"{sc}/sparse/")
            want_prefixes.append(f"{sc}/poses_bounds.npy")

    targets: list[zipfile.ZipInfo] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        if not any(info.filename.startswith(p) for p in want_prefixes):
            continue
        dst = output_dir / info.filename
        if dst.is_file() and dst.stat().st_size == info.file_size:
            continue
        targets.append(info)

    if not targets:
        print(f"[ready] All requested files already extracted for {scenes}", flush=True)
        return

    targets.sort(key=lambda i: i.header_offset)
    tot_bytes = sum(i.compress_size for i in targets)
    print(
        f"[mipnerf360] Selective Range fetch: {len(targets)} files ({tot_bytes / 1048576:.1f} MB) "
        f"for {scenes} ({image_scale}, workers={workers})",
        flush=True,
    )

    # Group contiguous entries into ~batch_mb chunks so we make few HTTP requests with high parallelism
    max_batch_bytes = max(2 * 1024 * 1024, batch_mb * 1024 * 1024)
    groups: list[list[zipfile.ZipInfo]] = []
    cur: list[zipfile.ZipInfo] = []
    cur_start = 0
    for info in targets:
        if not cur:
            cur = [info]
            cur_start = info.header_offset
            continue
        prev = cur[-1]
        prev_end = prev.header_offset + prev.compress_size + 512
        gap = info.header_offset - prev_end
        span = (info.header_offset + info.compress_size) - cur_start
        if gap > 512 * 1024 or span > max_batch_bytes:
            groups.append(cur)
            cur = [info]
            cur_start = info.header_offset
        else:
            cur.append(info)
    if cur:
        groups.append(cur)

    t0 = time.perf_counter()
    done_files = 0
    done_bytes = 0
    last_rep = t0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch_member_group, MIPNERF360_URL, g, output_dir, no_proxy=no_proxy) for g in groups]
        for fut in as_completed(futs):
            nf, nb = fut.result()
            done_files += nf
            done_bytes += nb
            now = time.perf_counter()
            if now - last_rep >= 10.0 or done_files == len(targets):
                dt = max(now - t0, 1e-3)
                print(
                    f"  [mipnerf360] {100.0 * done_files / len(targets):5.1f}% "
                    f"({done_files}/{len(targets)} files, {done_bytes / 1048576:.1f}/{tot_bytes / 1048576:.1f} MB, "
                    f"{done_bytes / dt / 1048576:.2f} MB/s)",
                    flush=True,
                )
                last_rep = now
    print(f"[mipnerf360] Done in {time.perf_counter() - t0:.1f}s!", flush=True)


def print_status(output_dir: Path) -> None:
    print(f"Mip-NeRF 360 directory: {output_dir.resolve()}")
    print(f"{'Scene':12s} {'images':8s} {'images_2':10s} {'images_4':10s} {'COLMAP':8s}")
    print("-" * 52)
    for sc in ALL_SCENES:
        sdir = output_dir / sc
        n1 = len(list((sdir / "images").glob("*"))) if (sdir / "images").is_dir() else 0
        n2 = len(list((sdir / "images_2").glob("*"))) if (sdir / "images_2").is_dir() else 0
        n4 = len(list((sdir / "images_4").glob("*"))) if (sdir / "images_4").is_dir() else 0
        has_col = (sdir / "sparse" / "0").is_dir() or (sdir / "poses_bounds.npy").is_file()
        print(f"{sc:12s} {n1:<8d} {n2:<10d} {n4:<10d} {'OK' if has_col else '-':8s}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=list(ALL_SCENES), default=list(INDOOR_SCENES))
    parser.add_argument("--all", action="store_true", help="Download all 9 scenes (indoor + outdoor).")
    parser.add_argument("--image-scale", choices=["images", "images_2", "images_4"], default="images_2")
    parser.add_argument("--output-dir", type=Path, default=Path("data/mipnerf360"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    if args.status:
        print_status(args.output_dir)
        return 0

    scenes = list(ALL_SCENES) if args.all else list(args.scenes)
    download_selective(
        scenes,
        args.output_dir,
        image_scale=args.image_scale,
        include_sparse=True,
        workers=args.workers,
        no_proxy=args.no_proxy,
    )
    print_status(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
