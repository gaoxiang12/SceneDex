#!/usr/bin/env python3
"""Generate complete canonical 3D meshes from clean RGBA object crops using Hunyuan3D-2.1."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
HY3D_SHAPE_ROOT = REPO_ROOT / "playground" / "repos" / "Hunyuan3D-2.1" / "hy3dshape"


def _clean_mesh(mesh: trimesh.Trimesh, max_faces: int = 50000) -> trimesh.Trimesh:
    """Keep the largest connected component, center at origin, normalize max extent to 1.0."""
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        parts.sort(key=lambda m: len(m.faces), reverse=True)
        mesh = parts[0]
    mesh.remove_unreferenced_vertices()
    # Center by AABB midpoint and normalize largest AABB extent to 1.0
    bounds = mesh.bounds
    center = 0.5 * (bounds[0] + bounds[1])
    extents = bounds[1] - bounds[0]
    max_ext = float(np.max(extents))
    if max_ext > 1e-6:
        mesh.apply_translation(-center)
        mesh.apply_scale(1.0 / max_ext)
    # Recompute clean normals
    _ = mesh.vertex_normals
    return mesh


def render_turntable_grid(
    mesh: trimesh.Trimesh,
    output_png: Path,
    *,
    tile_size: int = 384,
) -> None:
    """Render a 4-view shaded turntable (front, left, back, top-3/4) with pure OpenCV/NumPy."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(faces) > 60000:
        step = max(1, len(faces) // 60000)
        faces = faces[::step]

    # Compute face centroids and normals once
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fnorm = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fnorm, axis=1, keepdims=True)
    fnorm = fnorm / np.maximum(fl, 1e-8)

    views = [
        ("View 0 (az=0, el=15)", 0.0, 15.0),
        ("View 1 (az=90, el=15)", 90.0, 15.0),
        ("View 2 (az=180, el=15)", 180.0, 15.0),
        ("View 3 (az=270, el=25)", 270.0, 25.0),
    ]
    tiles = []
    f_px = tile_size * 1.45
    cx = cy = tile_size * 0.5
    dist = 2.0

    for title, az_deg, el_deg in views:
        az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
        cam_pos = np.array(
            [dist * np.cos(el) * np.sin(az), dist * np.sin(el), dist * np.cos(el) * np.cos(az)]
        )
        fwd = -cam_pos / np.linalg.norm(cam_pos)
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, world_up)
        if np.linalg.norm(right) < 1e-5:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        # Camera frame: +X right, +Y down, +Z forward
        R_cw = np.stack([right, -up, fwd], axis=0)
        t_cw = -R_cw @ cam_pos

        vc = verts @ R_cw.T + t_cw[None, :]
        nc = fnorm @ R_cw.T

        # Painter's algorithm sorted back-to-front by triangle mean Z
        z_tri = (vc[faces[:, 0], 2] + vc[faces[:, 1], 2] + vc[faces[:, 2], 2]) / 3.0
        # Backface cull (facing camera means nc[:, 2] < 0)
        vis = (z_tri > 0.2) & (nc[:, 2] < 0.05)
        idx = np.nonzero(vis)[0]
        order = idx[np.argsort(-z_tri[idx])]

        u = vc[:, 0] / np.maximum(vc[:, 2], 1e-4) * f_px + cx
        v = vc[:, 1] / np.maximum(vc[:, 2], 1e-4) * f_px + cy
        uv = np.stack([u, v], axis=1)

        img = np.full((tile_size, tile_size, 3), 242, dtype=np.uint8)
        light1 = np.array([-0.4, -0.6, -0.7])
        light1 /= np.linalg.norm(light1)
        light2 = np.array([0.5, 0.2, -0.8])
        light2 /= np.linalg.norm(light2)

        for fi in order:
            pts = np.rint(uv[faces[fi]]).astype(np.int32)
            n = nc[fi]
            diff = max(0.0, float(np.dot(n, light1))) * 0.72 + max(0.0, float(np.dot(n, light2))) * 0.28
            shade = int(np.clip(45 + 195 * diff, 35, 245))
            # Subtle cool-gray studio clay tint
            col = (int(shade * 0.96), int(shade * 0.98), min(255, int(shade * 1.02)))
            cv2.fillConvexPoly(img, pts, col, lineType=cv2.LINE_AA)

        cv2.putText(
            img,
            title,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 40, 60),
            2,
            cv2.LINE_AA,
        )
        tiles.append(img)

    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot = np.concatenate([tiles[2], tiles[3]], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate complete 3D meshes with Hunyuan3D-2.1.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "playground" / "Pretrained" / "Hunyuan3D-2.1",
    )
    parser.add_argument("--rgba", type=Path, nargs="+", required=True, help="Input RGBA PNG paths.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .glb + turntables.")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--octree-res", type=int, default=320)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not HY3D_SHAPE_ROOT.is_dir():
        raise FileNotFoundError(f"Hunyuan3D-2.1 hy3dshape repo not found at {HY3D_SHAPE_ROOT}")
    sys.path.insert(0, str(HY3D_SHAPE_ROOT))

    # Provide lightweight stubs for unused optional modules (pymeshlab/rembg) imported eagerly by hy3dshape.__init__
    import types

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

    # Avoid any accidental online Hub calls; load strictly from local playground/Pretrained
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model_dir_abs = args.model_dir.resolve()
    os.environ["HY3DGEN_MODELS"] = str(model_dir_abs.parent)
    from hy3dshape.models.conditioner import SingleImageEncoder
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    # Compatibility shim for transformers>=5.x Dinov2Attention key rename
    _orig_load_sd = SingleImageEncoder.load_state_dict

    def _compat_load_sd(self, state_dict, strict=True, assign=False):
        remapped = {}
        for k, v in state_dict.items():
            nk = (
                k.replace(".attention.attention.query.", ".attention.q_proj.")
                .replace(".attention.attention.key.", ".attention.k_proj.")
                .replace(".attention.attention.value.", ".attention.v_proj.")
                .replace(".attention.output.dense.", ".attention.o_proj.")
            )
            remapped[nk] = v
        return _orig_load_sd(self, remapped, strict=strict, assign=assign)

    SingleImageEncoder.load_state_dict = _compat_load_sd  # type: ignore[method-assign]

    t0 = time.perf_counter()
    print(f"[stage4_gen_mesh] Loading Hunyuan3D-2.1 from {model_dir_abs} ...", flush=True)
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_dir_abs.name)
    print(f"[stage4_gen_mesh] Loaded in {time.perf_counter() - t0:.1f}s.", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for rgba_path in args.rgba:
        t1 = time.perf_counter()
        img = Image.open(rgba_path).convert("RGBA")
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        print(
            f"[stage4_gen_mesh] Generating 3D mesh from {rgba_path.name} "
            f"(steps={args.steps}, octree={args.octree_res}) ...",
            flush=True,
        )
        mesh = pipe(
            image=img,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            octree_resolution=args.octree_res,
            generator=gen,
        )[0]
        mesh = _clean_mesh(mesh)
        stem = rgba_path.stem.replace("_rgba", "")
        glb_path = args.out_dir / f"{stem}.glb"
        mesh.export(str(glb_path))
        turntable_path = args.out_dir / f"{stem}_turntable.png"
        render_turntable_grid(mesh, turntable_path)
        print(
            f"[stage4_gen_mesh] Saved {glb_path.name}: {len(mesh.vertices)} verts, "
            f"{len(mesh.faces)} faces, extents={np.round(mesh.extents, 3).tolist()} "
            f"({time.perf_counter() - t1:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
