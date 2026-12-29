#!/usr/bin/env python3
"""Download an ARKitScenes raw scene with high-res RGB, VGA RGB, depth, poses, mesh, and 3D OBB annotations."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"

# Recommended assets for high-resolution indoor RGB-D semantic/instance mapping:
# - wide (1920x1440 RGB) + wide_intrinsics
# - vga_wide (640x480 continuous 30 FPS RGB) + vga_wide_intrinsics (used by Stage 2/3/4)
# - highres_depth (1920x1440 laser-projected depth, available for upsampling scenes)
# - lowres_depth (256x192 AppleDepth LiDAR for all timestamps) + confidence
# - lowres_wide.traj (camera trajectory)
# - mesh + annotation (ARKit 3D mesh & official 3D OBB ground truth)
# Optional: "mov" (raw 1920x1440 video for COLMAP BA / 3DGS)
DEFAULT_ASSETS = [
    "wide",
    "wide_intrinsics",
    "vga_wide",
    "vga_wide_intrinsics",
    "highres_depth",
    "lowres_depth",
    "confidence",
    "lowres_wide.traj",
    "mesh",
    "annotation",
]


def _make_opener(no_proxy: bool) -> urllib.request.OpenerDirector:
    if no_proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def fetch_scene_metadata(
    video_id: str, split: str | None, no_proxy: bool = False
) -> dict[str, str]:
    """Fetch ARKitScenes raw metadata.csv and locate the requested video_id."""
    url = f"{BASE_URL}/raw/metadata.csv"
    opener = _make_opener(no_proxy)
    with opener.open(url, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    for row in csv.DictReader(io.StringIO(text)):
        if row["video_id"] == str(video_id):
            if split is not None and row["fold"] != split:
                raise ValueError(
                    f"video_id={video_id} belongs to split={row['fold']}, not {split}"
                )
            return row
    raise ValueError(f"video_id={video_id} not found in ARKitScenes metadata.csv")


def resolve_asset_filenames(
    video_id: str, assets: list[str], meta: dict[str, str]
) -> list[str]:
    in_upsampling = meta.get("is_in_upsampling", "False") == "True"
    files: list[str] = []
    for asset in assets:
        if asset == "highres_depth" and not in_upsampling:
            print(f"[skip] {asset}: video {video_id} is not in the upsampling subset")
            continue
        if asset in {
            "wide",
            "wide_intrinsics",
            "highres_depth",
            "lowres_depth",
            "lowres_wide",
            "lowres_wide_intrinsics",
            "vga_wide",
            "vga_wide_intrinsics",
            "confidence",
        }:
            files.append(f"{asset}.zip")
        elif asset == "lowres_wide.traj":
            files.append("lowres_wide.traj")
        elif asset == "mesh":
            files.append(f"{video_id}_3dod_mesh.ply")
        elif asset == "annotation":
            files.append(f"{video_id}_3dod_annotation.json")
        elif asset == "mov":
            files.append(f"{video_id}.mov")
        else:
            raise ValueError(f"Unsupported asset: {asset}")
    return files


def _head_info(
    url: str, opener: urllib.request.OpenerDirector
) -> tuple[int, bool]:
    req = urllib.request.Request(url, method="HEAD")
    with opener.open(req, timeout=20) as resp:
        length = int(resp.headers.get("Content-Length", "0"))
        accept_ranges = "bytes" in resp.headers.get("Accept-Ranges", "").lower()
    return length, accept_ranges


def _download_single(
    url: str, dst: Path, opener: urllib.request.OpenerDirector
) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 6):
        try:
            with opener.open(url, timeout=30) as resp, tmp.open("wb") as out:
                while True:
                    buf = resp.read(262144)
                    if not buf:
                        break
                    out.write(buf)
            tmp.rename(dst)
            return
        except Exception as exc:
            if attempt == 5:
                raise
            print(f"[retry {attempt}/5] {dst.name}: {exc}", flush=True)
            time.sleep(min(2 * attempt, 8))


def download_file(
    url: str,
    dst: Path,
    connections: int = 16,
    chunk_mb: int = 1,
    no_proxy: bool = False,
) -> None:
    """Download a file with resumable multi-connection HTTP Range requests."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[cached] {dst}", flush=True)
        return

    opener = _make_opener(no_proxy)
    total_size, accept_ranges = _head_info(url, opener)
    chunk_size = max(256 * 1024, chunk_mb * 1024 * 1024)

    print(
        f"[download] {dst.name} ({total_size / 1048576:.1f} MB) <- {url}",
        flush=True,
    )
    if connections <= 1 or not accept_ranges or total_size < chunk_size * 2:
        _download_single(url, dst, opener)
        return

    part_path = dst.with_suffix(dst.suffix + ".part")
    state_path = dst.with_suffix(dst.suffix + ".part.state.json")

    num_chunks = (total_size + chunk_size - 1) // chunk_size
    done_chunks: set[int] = set()

    if state_path.exists() and part_path.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if st.get("total_size") == total_size and st.get("chunk_size") == chunk_size:
                done_chunks = set(st.get("done", []))
        except Exception:
            done_chunks = set()
    elif part_path.exists():
        # Preserve sequential prefix from an earlier curl -C - partial download
        existing_size = part_path.stat().st_size
        if 0 < existing_size <= total_size:
            full_prefix_chunks = existing_size // chunk_size
            done_chunks = set(range(full_prefix_chunks))
            if full_prefix_chunks > 0:
                print(
                    f"[resume] {dst.name}: reusing {full_prefix_chunks}/{num_chunks} "
                    f"chunks ({full_prefix_chunks * chunk_size / 1048576:.1f} MB)",
                    flush=True,
                )

    fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        if os.fstat(fd).st_size != total_size:
            os.ftruncate(fd, total_size)

        pending = [i for i in range(num_chunks) if i not in done_chunks]
        if pending:
            lock = threading.Lock()
            bytes_done = sum(
                min(chunk_size, total_size - i * chunk_size) for i in done_chunks
            )
            t_start = time.time()
            last_report = t_start
            session_bytes = 0

            def fetch_chunk(idx: int) -> tuple[int, int]:
                start = idx * chunk_size
                end = min(total_size - 1, start + chunk_size - 1)
                expected = end - start + 1
                local_opener = _make_opener(no_proxy)
                for attempt in range(1, 16):
                    try:
                        req = urllib.request.Request(
                            url, headers={"Range": f"bytes={start}-{end}"}
                        )
                        chunks_buf: list[bytes] = []
                        got = 0
                        chunk_t0 = time.monotonic()
                        with local_opener.open(req, timeout=20) as resp:
                            while got < expected:
                                if time.monotonic() - chunk_t0 > 180.0:
                                    raise TimeoutError(
                                        f"chunk {idx} stalled ({got}/{expected} bytes in >180s)"
                                    )
                                block = resp.read(65536)
                                if not block:
                                    break
                                chunks_buf.append(block)
                                got += len(block)
                        if got != expected:
                            raise IOError(
                                f"short read on chunk {idx}: got {got}/{expected}"
                            )
                        payload = b"".join(chunks_buf)
                        written = 0
                        while written < expected:
                            n = os.pwrite(fd, payload[written:], start + written)
                            if n <= 0:
                                raise IOError("pwrite returned 0")
                            written += n
                        return idx, expected
                    except Exception:
                        if attempt == 15:
                            raise
                        time.sleep(min(0.5 * attempt, 5.0))
                raise RuntimeError("unreachable")

            def _save_state() -> None:
                tmp_st = state_path.with_suffix(".tmp")
                tmp_st.write_text(
                    json.dumps(
                        {
                            "total_size": total_size,
                            "chunk_size": chunk_size,
                            "done": sorted(done_chunks),
                        }
                    ),
                    encoding="utf-8",
                )
                tmp_st.replace(state_path)

            with ThreadPoolExecutor(max_workers=connections) as ex:
                futs = [ex.submit(fetch_chunk, i) for i in pending]
                completed_since_save = 0
                for fut in as_completed(futs):
                    idx, nbytes = fut.result()
                    with lock:
                        done_chunks.add(idx)
                        bytes_done += nbytes
                        session_bytes += nbytes
                        completed_since_save += 1
                        now = time.time()
                        if completed_since_save >= 16 or now - last_report >= 10.0:
                            _save_state()
                            completed_since_save = 0
                        if now - last_report >= 10.0 or len(done_chunks) == num_chunks:
                            dt = max(now - t_start, 1e-3)
                            speed_mb = session_bytes / dt / 1048576
                            pct = 100.0 * bytes_done / total_size
                            print(
                                f"  [{dst.name}] {pct:5.1f}% "
                                f"({bytes_done / 1048576:.1f}/{total_size / 1048576:.1f} MB, "
                                f"{speed_mb:.2f} MB/s)",
                                flush=True,
                            )
                            last_report = now
                _save_state()
    finally:
        os.close(fd)

    if len(done_chunks) != num_chunks:
        raise RuntimeError(
            f"Incomplete download for {dst.name}: {len(done_chunks)}/{num_chunks}"
        )
    part_path.rename(dst)
    if state_path.exists():
        state_path.unlink()


def extract_zip(zip_path: Path, dst_dir: Path, keep_zip: bool) -> None:
    folder_name = zip_path.stem
    target_dir = dst_dir / folder_name
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[extracted] {target_dir}", flush=True)
    else:
        print(f"[unzip] {zip_path.name} -> {dst_dir}", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dst_dir)
    if not keep_zip and zip_path.exists():
        zip_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-id", default="42446540", help="ARKitScenes video_id")
    parser.add_argument(
        "--split",
        default=None,
        choices=["Training", "Validation"],
        help="Dataset split (auto-detected from metadata.csv if omitted)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/arkitscenes"),
        help="Destination root directory",
    )
    parser.add_argument(
        "--assets",
        nargs="+",
        default=DEFAULT_ASSETS,
        help="Assets to download",
    )
    parser.add_argument(
        "--connections",
        type=int,
        default=16,
        help="Parallel HTTP Range connections per file (default: 16)",
    )
    parser.add_argument(
        "--chunk-mb",
        type=int,
        default=1,
        help="Chunk size in MB for parallel HTTP Range downloads (default: 1)",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="Bypass HTTP/HTTPS proxy environment variables",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep downloaded .zip archives after extraction",
    )
    args = parser.parse_args()

    meta = fetch_scene_metadata(args.video_id, args.split, no_proxy=args.no_proxy)
    split = meta["fold"]
    scene_dir = args.output_dir / split / str(args.video_id)
    scene_dir.mkdir(parents=True, exist_ok=True)

    # Save single-scene metadata for the loader (including sky_direction)
    meta_path = scene_dir / "metadata.csv"
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta.keys()))
        writer.writeheader()
        writer.writerow(meta)

    print(
        f"Scene {args.video_id} ({split}): sky_direction={meta['sky_direction']}, "
        f"upsampling={meta['is_in_upsampling']}, 3dod={meta['is_in_threedod']}, "
        f"laser_pc={meta['has_laser_scanner_point_clouds']}",
        flush=True,
    )

    filenames = resolve_asset_filenames(args.video_id, args.assets, meta)
    for fname in filenames:
        url = f"{BASE_URL}/raw/{split}/{args.video_id}/{fname}"
        dst = scene_dir / fname
        if fname.endswith(".zip"):
            extracted_dir = scene_dir / Path(fname).stem
            if extracted_dir.exists() and any(extracted_dir.iterdir()):
                print(f"[cached-dir] {extracted_dir}", flush=True)
                continue
        download_file(
            url,
            dst,
            connections=args.connections,
            chunk_mb=args.chunk_mb,
            no_proxy=args.no_proxy,
        )
        if fname.endswith(".zip"):
            extract_zip(dst, scene_dir, keep_zip=args.keep_zip)

    print(f"\nDone! Scene saved to: {scene_dir.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
