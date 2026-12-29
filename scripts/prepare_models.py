#!/usr/bin/env python3
"""Prepare SceneDex pretrained models:
- Symlink existing ../3pt pretrained models (SAM 3, DINOv3) into playground/Pretrained/
- Download missing candidate models via hf-mirror.com (no proxy) using huggingface_hub.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

# Force hf-mirror and disable proxy for HuggingFace downloads per agent.md
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
for _proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_proxy_var, None)

from huggingface_hub import HfApi, hf_hub_url, snapshot_download

HF_MIRROR = "https://hf-mirror.com"
PRETRAINED_DIR = Path("playground/Pretrained")
THREEPT_PRETRAINED = Path("../3pt/playground/Pretrained")
THREEPT_RESULT = Path("../3pt/result")

LOCAL_SYMLINKS = [
    "sam3",
    "dinov3-vits16-pretrain-lvd1689m",
    "dinov3-vitb16-pretrain-lvd1689m",
    "dinov3-vitl16-pretrain-lvd1689m",
    "dinov3-vith16plus-pretrain-lvd1689m",
]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    local_name: str
    group: str  # light | vlm | shape3d | gated
    approx_gb: float
    stage: str
    gated: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "da3": ModelSpec(
        key="da3",
        repo_id="depth-anything/DA3-LARGE-1.1",
        local_name="DA3-LARGE-1.1",
        group="light",
        approx_gb=1.6,
        stage="Stage 1 (Depth-Ray Geometry)",
    ),
    "siglip2": ModelSpec(
        key="siglip2",
        repo_id="google/siglip2-so400m-patch16-naflex",
        local_name="siglip2-so400m-patch16-naflex",
        group="light",
        approx_gb=4.6,
        stage="Stage 2c (Semantic Retrieval)",
    ),
    "spatiallm": ModelSpec(
        key="spatiallm",
        repo_id="manycore-research/SpatialLM1.1-Llama-1B",
        local_name="SpatialLM1.1-Llama-1B",
        group="light",
        approx_gb=5.4,
        stage="Stage 5a (Building Layout)",
    ),
    "mapanything": ModelSpec(
        key="mapanything",
        repo_id="facebook/map-anything-apache",
        local_name="map-anything-apache",
        group="light",
        approx_gb=4.9,
        stage="Stage 1 (Pure-RGB 3D Geometry)",
    ),
    "qwen4": ModelSpec(
        key="qwen4",
        repo_id="Qwen/Qwen4-35B-A3B-FP8",
        local_name="Qwen4-35B-A3B-FP8",
        group="vlm",
        approx_gb=60.2,
        stage="Stage 2b+3 (VLM Discovery & Profiling)",
    ),
    "trellis2": ModelSpec(
        key="trellis2",
        repo_id="microsoft/TRELLIS.2-4B",
        local_name="TRELLIS.2-4B",
        group="shape3d",
        approx_gb=16.2,
        stage="Stage 4 (Single-View 3D Mesh)",
    ),
    "sam3.1": ModelSpec(
        key="sam3.1",
        repo_id="facebook/sam3.1",
        local_name="sam3.1",
        group="gated",
        approx_gb=3.5,
        stage="Stage 2a (Upgraded SAM 3.1)",
        gated=True,
    ),
    "sam3d": ModelSpec(
        key="sam3d",
        repo_id="facebook/sam-3d-objects",
        local_name="sam-3d-objects",
        group="gated",
        approx_gb=13.2,
        stage="Stage 4 (SAM 3D Objects)",
        gated=True,
    ),
    "loopmap": ModelSpec(
        key="loopmap",
        repo_id="facebook/loopmap",
        local_name="loopmap",
        group="gated",
        approx_gb=4.6,
        stage="Stage 1 (Looped VGGT-Omega SLAM)",
        gated=True,
    ),
}

GROUPS: dict[str, list[str]] = {
    "light": ["da3", "siglip2", "spatiallm", "mapanything"],
    "core": ["da3", "siglip2", "spatiallm", "mapanything", "qwen4", "trellis2"],
    "vlm": ["qwen4"],
    "shape3d": ["trellis2"],
    "gated": ["sam3.1", "sam3d", "loopmap"],
}


def ensure_local_symlinks() -> None:
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    for name in LOCAL_SYMLINKS:
        src = THREEPT_PRETRAINED / name
        dst = PRETRAINED_DIR / name
        if dst.exists() or dst.is_symlink():
            continue
        if src.exists():
            rel_target = Path("../../../3pt/playground/Pretrained") / name
            dst.symlink_to(rel_target)
            print(f"[linked] {dst} -> {rel_target}")


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for root, _, files in os.walk(path, followlinks=True):
        if "/.cache/" in root or root.endswith("/.cache"):
            continue
        for fn in files:
            fp = Path(root) / fn
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total / 1e9


def is_local_weights_present(local_dir: Path) -> bool:
    if not local_dir.exists():
        return False
    return any(
        local_dir.rglob(pat)
        for pat in ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt")
    )


def print_status() -> None:
    ensure_local_symlinks()
    print("\n=== SceneDex Model Assets Status (playground/Pretrained) ===")
    print(f"{'Key / Name':38s} | {'Stage':38s} | {'Status':24s} | {'Size':>9s}")
    print("-" * 118)

    for name in LOCAL_SYMLINKS:
        p = PRETRAINED_DIR / name
        ok = is_local_weights_present(p)
        sz = f"{dir_size_gb(p):.2f} GB" if ok else "-"
        stage = "Stage 2a (Seg+Track)" if name == "sam3" else "Stage 2c (Visual Feat)"
        status = "READY (linked ../3pt)" if ok else "MISSING"
        print(f"{name:38s} | {stage:38s} | {status:24s} | {sz:>9s}")

    m6d = THREEPT_RESULT / "metric6d_omni_hplus_export" / "Metric6D-Omni-HPlus-Soup.pt"
    m6d_sz = f"{m6d.stat().st_size / 1e9:.2f} GB" if m6d.exists() else "-"
    print(
        f"{'Metric6D (../3pt)':38s} | {'Stage 4 (6DoF Pose & Tracking)':38s} | "
        f"{('READY (local ../3pt)' if m6d.exists() else 'CHECK ../3pt'):24s} | {m6d_sz:>9s}"
    )

    for spec in MODEL_REGISTRY.values():
        p = PRETRAINED_DIR / spec.local_name
        done_marker = (p / ".download_complete").exists()
        partial = p.exists() and not done_marker and dir_size_gb(p) > 0.01
        if done_marker:
            status = "READY (verified)"
            sz = f"{dir_size_gb(p):.2f} GB"
        elif partial:
            status = "IN PROGRESS / PARTIAL"
            sz = f"{dir_size_gb(p):.2f} GB"
        elif spec.gated:
            status = "GATED (needs HF access)"
            sz = f"~{spec.approx_gb:.1f} GB"
        else:
            status = "NOT DOWNLOADED"
            sz = f"~{spec.approx_gb:.1f} GB"
        print(f"{spec.key:38s} | {spec.stage:38s} | {status:24s} | {sz:>9s}")


def download_model(spec: ModelSpec, max_workers: int = 8) -> bool:
    local_dir = PRETRAINED_DIR / spec.local_name
    local_dir.mkdir(parents=True, exist_ok=True)
    if (local_dir / ".download_complete").exists():
        print(f"[cached] {spec.repo_id} already verified at {local_dir}")
        return True

    print(
        f"\n[start] {spec.repo_id} (~{spec.approx_gb:.1f} GB) via {HF_MIRROR} (no proxy) -> {local_dir}",
        flush=True,
    )
    try:
        # Quick preflight for gated repos so we fail fast with a clear message
        if spec.gated:
            api = HfApi(endpoint=HF_MIRROR)
            info = api.model_info(spec.repo_id)
            sibs = [s.rfilename for s in (info.siblings or [])]
            probe_file = next(
                (f for f in sibs if f.endswith((".safetensors", ".ckpt", ".pt", "config.json", ".yaml"))),
                "config.json",
            )
            api.get_hf_file_metadata(url=hf_hub_url(spec.repo_id, probe_file, endpoint=HF_MIRROR))

        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(local_dir),
            endpoint=HF_MIRROR,
            max_workers=max_workers,
        )
        size_gb = dir_size_gb(local_dir)
        (local_dir / ".download_complete").write_text(
            json.dumps({"repo_id": spec.repo_id, "size_gb": round(size_gb, 3)}, indent=2),
            encoding="utf-8",
        )
        print(f"[done] {spec.repo_id} ({size_gb:.2f} GB)", flush=True)
        return True
    except Exception as exc:
        print(f"[failed] {spec.repo_id}: {exc}", flush=True)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="Print status of all models and exit")
    parser.add_argument(
        "--group",
        choices=list(GROUPS.keys()),
        default=None,
        help="Model group to download (light, core, vlm, shape3d, gated)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_REGISTRY.keys()),
        default=None,
        help="Specific model keys to download",
    )
    parser.add_argument("--max-workers", type=int, default=8, help="Parallel file downloads")
    args = parser.parse_args()

    ensure_local_symlinks()
    if args.status or (args.group is None and args.models is None):
        print_status()
        return 0

    keys: list[str] = []
    if args.group:
        keys.extend(GROUPS[args.group])
    if args.models:
        for k in args.models:
            if k not in keys:
                keys.append(k)

    all_ok = True
    for key in keys:
        if not download_model(MODEL_REGISTRY[key], max_workers=args.max_workers):
            all_ok = False

    print_status()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
