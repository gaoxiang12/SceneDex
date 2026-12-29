#!/usr/bin/env python3
"""Sharded multi-GPU Hunyuan3D-2.1 3D mesh generator (1 model per shelf compartment)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
HY3D_SHAPE_ROOT = REPO_ROOT / "playground" / "repos" / "Hunyuan3D-2.1" / "hy3dshape"


def _has_ground_slab_artifact(mesh: trimesh.Trimesh) -> bool:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) < 100:
        return True
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ext = hi - lo
    if ext[1] < 1e-4:
        return True
    y_cut = lo[1] + 0.08 * ext[1]
    bottom_frac = float(np.mean(verts[:, 1] <= y_cut))
    aspect_flat = max(ext[0], ext[2]) / max(ext[1], 1e-6)
    return (bottom_frac > 0.45 and aspect_flat > 3.2) or (bottom_frac > 0.65)


def _clean_and_simplify(mesh: trimesh.Trimesh, target_faces: int = 16000) -> trimesh.Trimesh:
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        parts.sort(key=lambda m: len(m.faces), reverse=True)
        mesh = parts[0]
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        except Exception:
            pass
    bounds = mesh.bounds
    center = 0.5 * (bounds[0] + bounds[1])
    max_ext = float(np.max(bounds[1] - bounds[0]))
    if max_ext > 1e-6:
        mesh.apply_translation(-center)
        mesh.apply_scale(1.0 / max_ext)
    _ = mesh.vertex_normals
    return mesh


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=Path("result/shelf_6dof_20261228_155447"))
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "playground" / "Pretrained" / "Hunyuan3D-2.1")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--octree-res", type=int, default=256)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--target-faces", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bundle = json.loads((args.bundle_dir / "shelf_bundle.json").read_text(encoding="utf-8"))
    out_dir = args.bundle_dir / "raw_meshes"
    out_dir.mkdir(parents=True, exist_ok=True)

    bin_ids = sorted(bundle["bins"].keys())
    todo = [
        bid for i, bid in enumerate(bin_ids)
        if (i % args.num_shards == args.shard_idx) and not (out_dir / f"{bid}.glb").is_file()
    ]
    print(f"[Hunyuan3D shard {args.shard_idx}/{args.num_shards}] {len(todo)} bin meshes to generate.", flush=True)
    if not todo:
        return 0

    sys.path.insert(0, str(HY3D_SHAPE_ROOT))
    for mod_name in ("pymeshlab", "rembg"):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ImportError:
                stub = types.ModuleType(mod_name)

                def _stub_getattr(attr_name: str):
                    if attr_name.startswith("__"):
                        raise AttributeError(attr_name)
                    return object

                stub.__getattr__ = _stub_getattr  # type: ignore[method-assign]
                sys.modules[mod_name] = stub

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model_dir_abs = args.model_dir.resolve()
    os.environ["HY3DGEN_MODELS"] = str(model_dir_abs.parent)

    from hy3dshape.models.conditioner import SingleImageEncoder
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    _orig_load_sd = SingleImageEncoder.load_state_dict

    def _compat_load_sd(self, state_dict, strict=True, assign=False):
        remapped = {
            k.replace(".attention.attention.query.", ".attention.q_proj.")
            .replace(".attention.attention.key.", ".attention.k_proj.")
            .replace(".attention.attention.value.", ".attention.v_proj.")
            .replace(".attention.output.dense.", ".attention.o_proj."): v
            for k, v in state_dict.items()
        }
        return _orig_load_sd(self, remapped, strict=strict, assign=assign)

    SingleImageEncoder.load_state_dict = _compat_load_sd  # type: ignore[method-assign]

    t0 = time.perf_counter()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_dir_abs.name)
    print(f"[Hunyuan3D shard {args.shard_idx}] Loaded Hunyuan3D-2.1 in {time.perf_counter() - t0:.1f}s", flush=True)

    for k, bid in enumerate(todo):
        binfo = bundle["bins"][bid]
        rgba_path = Path(binfo["hero_rgba_path"])
        out_glb = out_dir / f"{bid}.glb"
        t1 = time.perf_counter()
        img = Image.open(rgba_path).convert("RGBA")

        best_mesh = None
        for attempt in range(3):
            seed = args.seed + attempt * 81
            gen = torch.Generator(device="cuda").manual_seed(seed)
            raw = pipe(
                image=img,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance + 0.3 * attempt,
                octree_resolution=args.octree_res,
                generator=gen,
            )[0]
            cleaned = _clean_and_simplify(raw, target_faces=args.target_faces)
            best_mesh = cleaned
            if not _has_ground_slab_artifact(cleaned):
                break
            print(f"[Hunyuan3D shard {args.shard_idx}] {bid}: ground-slab artifact on seed={seed}, retrying...", flush=True)

        assert best_mesh is not None
        best_mesh.export(str(out_glb))
        print(
            f"[Hunyuan3D shard {args.shard_idx}] ({k + 1}/{len(todo)}) {bid} ({binfo['description']}): "
            f"{len(best_mesh.faces)} faces, ext={np.round(best_mesh.extents, 3).tolist()} ({time.perf_counter() - t1:.1f}s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

