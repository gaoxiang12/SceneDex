#!/usr/bin/env python3
"""Download Redwood indoor RGB-D scenes via official Open3D GitHub Releases mirror (no quota) or Google Drive."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import zipfile

import requests
from requests.adapters import HTTPAdapter

O3D_BASE = "https://github.com/isl-org/open3d_downloads/releases/download"

# Official Intel ISL / Open3D GitHub Releases mirror (zero quota, fast CDN):
# - bedroom: full 21,931-frame real-world Redwood Indoor LiDAR-RGBD bedroom scan + bedroom.log + bedroom.ply
# - lounge:  3,000-frame real-world Stanford/Redwood indoor lounge scan + lounge_trajectory.log + lounge.ply
# - livingroom1/2, office1/2: Redwood Indoor RGB-D benchmark (Augmented ICL-NUIM)
OPEN3D_MIRROR_SCENES: dict[str, dict[str, object]] = {
    "bedroom": {
        "kind": "real_lidar_rgbd",
        "area_m2": 21.01,
        "files": [
            (f"{O3D_BASE}/20220301-data/bedroom01.zip", ""),
            (f"{O3D_BASE}/20220301-data/bedroom02.zip", ""),
            (f"{O3D_BASE}/20220301-data/bedroom03.zip", ""),
            (f"{O3D_BASE}/20220301-data/bedroom04.zip", ""),
            (f"{O3D_BASE}/20220301-data/bedroom05.zip", ""),
        ],
    },
    "lounge": {
        "kind": "real_rgbd",
        "area_m2": 28.0,
        "files": [
            (f"{O3D_BASE}/20220301-data/LoungeRGBDImages.zip", ""),
        ],
    },
    "livingroom1": {
        "kind": "redwood_benchmark",
        "area_m2": 24.0,
        "files": [
            (f"{O3D_BASE}/augmented-icl-nuim/livingroom1-color.zip", "color"),
            (f"{O3D_BASE}/augmented-icl-nuim/livingroom1-depth-clean.zip", "depth"),
            (f"{O3D_BASE}/augmented-icl-nuim/livingroom1-traj.txt", "livingroom1-traj.txt"),
        ],
    },
    "livingroom2": {
        "kind": "redwood_benchmark",
        "area_m2": 24.0,
        "files": [
            (f"{O3D_BASE}/augmented-icl-nuim/livingroom2-color.zip", "color"),
            (f"{O3D_BASE}/augmented-icl-nuim/livingroom2-depth-clean.zip", "depth"),
            (f"{O3D_BASE}/augmented-icl-nuim/livingroom2-traj.txt", "livingroom2-traj.txt"),
        ],
    },
    "office1": {
        "kind": "redwood_benchmark",
        "area_m2": 26.0,
        "files": [
            (f"{O3D_BASE}/augmented-icl-nuim/office1-color.zip", "color"),
            (f"{O3D_BASE}/augmented-icl-nuim/office1-depth-clean.zip", "depth"),
            (f"{O3D_BASE}/augmented-icl-nuim/office1-traj.txt", "office1-traj.txt"),
        ],
    },
    "office2": {
        "kind": "redwood_benchmark",
        "area_m2": 26.0,
        "files": [
            (f"{O3D_BASE}/augmented-icl-nuim/office2-color.zip", "color"),
            (f"{O3D_BASE}/augmented-icl-nuim/office2-depth-clean.zip", "depth"),
            (f"{O3D_BASE}/augmented-icl-nuim/office2-traj.txt", "office2-traj.txt"),
        ],
    },
}

# Official Google Drive file IDs from http://redwood-data.org/indoor_lidar_rgbd/download.html
# (Note: GDrive enforces per-file/IP 24h anonymous download quotas.)
GDRIVE_SCENES: dict[str, dict[str, str | float]] = {
    "bedroom": {
        "area_m2": 21.01,
        "rgbd_id": "1SN318pHOQn7ioSABJLY6SQ1O7gVMDvB2",
        "pose_id": "14hdnAxJ_KZ5TK3Xv_LtMUcJlcMPY2uFW",
    },
    "loft": {
        "area_m2": 34.74,
        "rgbd_id": "1OOmymidV5nhmGSdk1Y7yI_9fXxLHNPjX",
        "pose_id": "1H3oiGBZ8Q8yG7bEdVBjs8d3E1fjC9sel",
    },
    "boardroom": {
        "area_m2": 60.90,
        "rgbd_id": "1gRDVGgPR--cKKHkrlaXVzc1Zj9VhC3Dr",
        "pose_id": "18IbEnmGZkvE6OqFvVUUbvpZOnbQkLZ3V",
    },
    "apartment": {
        "area_m2": 69.17,
        "rgbd_id": "1TqoIE1Q1M30q8FBQ_dMcZj9JR6G0ztI5",
        "pose_id": "1gS0vZNmlkDDS48EcqvSnltikqwkw7lOw",
    },
    "lobby": {
        "area_m2": 86.46,
        "rgbd_id": "1MhjCJuznp3pG6zxHrIbmcjPjXhvlBStu",
        "pose_id": "1Jrw913Fi2PFd4YVTjVHiHfPLznxU0FS0",
    },
}

ALL_SCENES: list[str] = [
    "bedroom",
    "lounge",
    "livingroom1",
    "livingroom2",
    "office1",
    "office2",
    "loft",
    "boardroom",
    "apartment",
    "lobby",
]


class GDriveQuotaError(RuntimeError):
    """Raised when Google Drive returns its 24h per-file download quota HTML page."""


def _gdrive_url(file_id: str, resource_key: str = "") -> str:
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    if resource_key:
        url += f"&resourcekey={resource_key}"
    return url


def _make_session(no_proxy: bool = False) -> requests.Session:
    sess = requests.Session()
    if no_proxy:
        sess.trust_env = False
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "SceneDex-RedwoodDownloader/2.0"})
    return sess


def download_url_stream(
    url: str,
    dst: Path,
    *,
    expect_zip: bool = True,
    no_proxy: bool = False,
) -> Path:
    """Download a file via resumable single HTTP stream with HTML/quota validation."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 128:
        if not expect_zip or zipfile.is_zipfile(dst):
            print(f"[cached] {dst}", flush=True)
            return dst

    sess = _make_session(no_proxy)
    part_path = dst.with_suffix(dst.suffix + ".part")

    if part_path.is_file():
        sz = part_path.stat().st_size
        head = part_path.read_bytes()[:64] if sz > 0 else b""
        if sz < 1024 or head.lstrip().startswith((b"<!DOCTYPE", b"<html", b"<HTML")):
            part_path.unlink(missing_ok=True)

    t0 = time.perf_counter()
    existing = part_path.stat().st_size if part_path.is_file() else 0
    done = existing
    total_size = 0
    last_rep = t0

    for attempt in range(1, 7):
        try:
            cur_headers = {"Range": f"bytes={done}-"} if done > 0 else {}
            with sess.get(url, headers=cur_headers, stream=True, timeout=(25, 120)) as r:
                r.raise_for_status()
                ctype = (r.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    snippet = r.text[:4000]
                    if "quota exceeded" in snippet.lower() or "too many users" in snippet.lower():
                        raise GDriveQuotaError(f"Google Drive 24h download quota exceeded for {dst.name}")
                    raise IOError(f"Unexpected HTML response for {dst.name}: {snippet[:200]!r}")

                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr and cr.rsplit("/", 1)[-1].isdigit():
                        total_size = int(cr.rsplit("/", 1)[-1])
                    cur_mode = "ab"
                else:
                    cl = int(r.headers.get("Content-Length", "0") or "0")
                    if cl > 0:
                        total_size = cl
                    done = 0
                    existing = 0
                    cur_mode = "wb"

                if attempt == 1:
                    print(
                        f"[download] {dst.name} ({total_size / 1048576:.1f} MB, resume={done / 1048576:.1f} MB)",
                        flush=True,
                    )

                with part_path.open(cur_mode) as out:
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
        except GDriveQuotaError:
            raise
        except Exception as exc:
            if attempt == 6:
                raise
            print(f"  [retry {attempt}/6] {dst.name} at {done / 1048576:.1f} MB: {exc}", flush=True)
            time.sleep(min(3 * attempt, 15))

    if expect_zip and not zipfile.is_zipfile(part_path):
        raise IOError(f"Downloaded file {part_path} is not a valid ZIP archive")
    part_path.rename(dst)
    dt = max(time.perf_counter() - t0, 1e-3)
    print(
        f"  [{dst.name}] 100.0% ({done / 1048576:.1f} MB in {dt:.1f}s, {done / dt / 1048576:.2f} MB/s)",
        flush=True,
    )
    return dst


def _extract_zip_smart(zip_path: Path, target_dir: Path, *, expected_subdir: str = "", keep_zip: bool = False) -> None:
    """Extract zip safely avoiding duplicate nested subdirs (e.g. color/color/)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        first = names[0] if names else ""
        if expected_subdir:
            if first.startswith(f"{expected_subdir}/"):
                dst = target_dir
            else:
                dst = target_dir / expected_subdir
        else:
            # Handle archives with a top-level `<scene>/` prefix
            scene_prefix = f"{target_dir.name}/"
            dst = target_dir.parent if first.startswith(scene_prefix) else target_dir
        dst.mkdir(parents=True, exist_ok=True)
        print(f"[unzip] {zip_path.name} ({len(names)} files) -> {dst}", flush=True)
        zf.extractall(dst)
    if not keep_zip and zip_path.is_file():
        zip_path.unlink()


def _scene_ready(sdir: Path) -> bool:
    img_dir = next((sdir / d for d in ("image", "rgb", "color") if (sdir / d).is_dir()), None)
    has_imgs = img_dir is not None and any(img_dir.iterdir())
    has_deps = (sdir / "depth").is_dir() and any((sdir / "depth").iterdir())
    has_pose = any(sdir.glob("*.log")) or any(sdir.glob("*-traj.txt"))
    return has_imgs and has_deps and has_pose


def print_status(output_dir: Path) -> None:
    print(f"Redwood directory: {output_dir.resolve()}")
    print(f"{'Scene':14s} {'Source':12s} {'RGB':8s} {'Depth':8s} {'Poses':8s}")
    print("-" * 56)
    for name in ALL_SCENES:
        sdir = output_dir / name
        src = "open3d-gh" if name in OPEN3D_MIRROR_SCENES else "gdrive"
        img_dir = next((sdir / d for d in ("image", "rgb", "color") if (sdir / d).is_dir()), None)
        n_rgb = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png"))) if img_dir else 0
        n_dep = len(list((sdir / "depth").glob("*.png"))) if (sdir / "depth").is_dir() else 0
        has_log = any(sdir.glob("*.log")) or any(sdir.glob("*-traj.txt"))
        print(f"{name:14s} {src:12s} {n_rgb:<8d} {n_dep:<8d} {'OK' if has_log else '-':8s}")


def download_scene(
    scene: str,
    output_dir: Path,
    *,
    source: str = "auto",
    keep_zip: bool = False,
    no_proxy: bool = False,
) -> Path:
    sdir = output_dir / scene
    sdir.mkdir(parents=True, exist_ok=True)
    if _scene_ready(sdir):
        print(f"[ready] {scene} already extracted at {sdir}", flush=True)
        return sdir

    use_o3d = (source == "open3d") or (source == "auto" and scene in OPEN3D_MIRROR_SCENES)
    if use_o3d:
        if scene not in OPEN3D_MIRROR_SCENES:
            raise ValueError(f"Scene '{scene}' is not hosted on Open3D GitHub mirror; use --source gdrive.")
        meta = OPEN3D_MIRROR_SCENES[scene]
        files: list[tuple[str, str]] = meta["files"]  # type: ignore[assignment]
        dl_dir = output_dir / "_downloads" / scene
        for url, target_sub in files:
            fname = url.rsplit("/", 1)[-1]
            if fname.endswith(".zip"):
                zpath = download_url_stream(url, dl_dir / fname, expect_zip=True, no_proxy=no_proxy)
                _extract_zip_smart(zpath, sdir, expected_subdir=target_sub, keep_zip=keep_zip)
            else:
                dst_file = sdir / (target_sub or fname)
                download_url_stream(url, dst_file, expect_zip=False, no_proxy=no_proxy)
        return sdir

    if scene not in GDRIVE_SCENES:
        raise ValueError(f"Scene '{scene}' is not hosted on Google Drive; use --source open3d.")
    meta_g = GDRIVE_SCENES[scene]
    if not any(sdir.glob("*.log")):
        pzip = download_url_stream(
            _gdrive_url(str(meta_g["pose_id"])),
            sdir / f"{scene}_poses.zip",
            expect_zip=True,
            no_proxy=no_proxy,
        )
        _extract_zip_smart(pzip, sdir, keep_zip=keep_zip)

    if not _scene_ready(sdir):
        rzip = download_url_stream(
            _gdrive_url(str(meta_g["rgbd_id"])),
            output_dir / f"{scene}_rgbd.zip",
            expect_zip=True,
            no_proxy=no_proxy,
        )
        _extract_zip_smart(rzip, sdir, keep_zip=keep_zip)
    return sdir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=ALL_SCENES, default=["lounge"])
    parser.add_argument(
        "--all-open3d",
        action="store_true",
        help="Download all 6 Redwood scenes available on the zero-quota Open3D GitHub Releases mirror.",
    )
    parser.add_argument("--source", choices=["auto", "open3d", "gdrive"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("data/redwood"))
    parser.add_argument("--keep-zip", action="store_true")
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--skip-quota-exceeded", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    if args.status:
        print_status(args.output_dir)
        return 0

    scenes = list(OPEN3D_MIRROR_SCENES.keys()) if args.all_open3d else list(args.scenes)
    failed: list[str] = []
    for sc in scenes:
        try:
            download_scene(
                sc,
                args.output_dir,
                source=args.source,
                keep_zip=args.keep_zip,
                no_proxy=args.no_proxy,
            )
        except GDriveQuotaError as exc:
            print(f"[warn] {exc}", flush=True)
            failed.append(sc)
            if not args.skip_quota_exceeded:
                return 1
    print_status(args.output_dir)
    if failed:
        print(f"[warn] Quota-limited scenes skipped: {failed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
