#!/usr/bin/env python3
"""Sharded multi-GPU Hunyuan3D-2.1 complete 3D mesh generator with PCA flat-plane retry & decimation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
HY3D_SHAPE_ROOT = REPO_ROOT / "playground" / "repos" / "Hunyuan3D-2.1" / "hy3dshape"

FLAT_ALLOWED_GEN_CATS: set[str] = {
    "tv",
    "painting",
    "poster",
    "picture",
    "picture frame",
    "sign",
    "clock",
    "mirror",
    "whiteboard",
    "board",
    "rug",
    "mat",
    "keyboard",
    "book",
    "stove",
    "radiator",
}


def _top2_plane_area_fraction(mesh: trimesh.Trimesh) -> float:
    """Return fraction of total mesh surface area concentrated in its top-2 dominant normal planes.

    Single flat sheets score ~0.98; Objaverse crossed-card billboards (X-planes) score ~0.72-0.98;
    true organic 3D shapes (potted plants, foliage, curved furniture) score ~0.10-0.35.
    """
    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    fa = np.asarray(mesh.area_faces, dtype=np.float64)
    tot = float(fa.sum())
    if len(fn) == 0 or tot <= 1e-9:
        return 1.0
    rem = np.ones(len(fn), dtype=bool)
    frac_sum = 0.0
    for _ in range(2):
        idx = np.nonzero(rem)[0]
        if len(idx) == 0:
            break
        sub_n = fn[idx]
        sub_a = fa[idx]
        flip = (sub_n[:, 0] < 0) | ((sub_n[:, 0] == 0) & (sub_n[:, 1] < 0))
        sub_n = np.where(flip[:, None], -sub_n, sub_n)
        q = np.round(sub_n * 12.0).astype(int)
        uniq, inv = np.unique(q, axis=0, return_inverse=True)
        sums = np.bincount(inv, weights=sub_a)
        best_u = uniq[int(np.argmax(sums))].astype(np.float64)
        best_u /= max(float(np.linalg.norm(best_u)), 1e-8)
        hit = np.abs(fn @ best_u) > 0.96
        frac_sum += float(fa[hit & rem].sum()) / tot
        rem &= ~hit
    return frac_sum


def _has_flat_or_slab_artifact(mesh: trimesh.Trimesh, category: str = "") -> tuple[bool, str]:
    """Detect Hunyuan3D flat-plane (tilted sheets), crossed-card billboards, or ground-slab hallucinations."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) < 100:
        return True, "too_few_verts"
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ext = hi - lo
    if ext[1] < 1e-4:
        return True, "zero_height"

    # 1. Ground-slab check (>45% vertices concentrated in bottom 8% of Y)
    y_cut = lo[1] + 0.08 * ext[1]
    bottom_frac = float(np.mean(verts[:, 1] <= y_cut))
    aspect_flat = max(ext[0], ext[2]) / max(ext[1], 1e-6)
    if (bottom_frac > 0.45 and aspect_flat > 3.2) or (bottom_frac > 0.65):
        return True, f"ground_slab(bot={bottom_frac:.2f})"

    cat_l = (category or "").strip().lower()
    if cat_l not in FLAT_ALLOWED_GEN_CATS:
        # 2. Rotation-invariant PCA flat-sheet check (catches 45°-tilted flat cardboard planes!)
        centered = verts - verts.mean(axis=0, keepdims=True)
        if len(centered) > 6000:
            centered = centered[np.linspace(0, len(centered) - 1, 6000, dtype=int)]
        svals = np.linalg.svd(centered, compute_uv=False)
        flat_ratio = float(svals[2] / max(svals[0], 1e-8))
        if flat_ratio < 0.085:
            return True, f"flat_plane(pca_s2/s0={flat_ratio:.3f})"

        # 3. Crossed-billboard (X-card) hallucination check (common on Objaverse plants/foliage!):
        #    >64% of total surface area lies in just 2 flat planes AND mesh is hollow/low-fill.
        p2_frac = _top2_plane_area_fraction(mesh)
        vol = abs(float(mesh.volume)) if mesh.is_watertight else 0.0
        try:
            hull_vol = max(1e-6, abs(float(mesh.convex_hull.volume)))
        except Exception:
            hull_vol = 1.0
        fill = vol / hull_vol
        if p2_frac > 0.64 and fill < 0.18:
            return True, f"crossed_billboard(top2_plane={p2_frac:.2f},fill={fill:.2f})"

    return False, ""


def _clean_and_simplify(mesh: trimesh.Trimesh, target_faces: int = 25000) -> trimesh.Trimesh:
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


def _load_candidate_rgba_images(item: dict, max_alt: int = 3) -> list[tuple[str, Image.Image]]:
    """Return rank-0 RGBA plus alternative high-area views from `views_bundle.json` for flat-plane retries."""
    from scenedex.pipeline.stage4_pipeline import extract_leveled_rgba

    imgs: list[tuple[str, Image.Image]] = []
    ref_p = Path(item["ref_rgba_path"])
    if ref_p.is_file():
        imgs.append(("rank0", Image.open(ref_p).convert("RGBA")))

    bundle_p = Path(item.get("bundle_path") or "")
    if bundle_p.is_file():
        try:
            bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
            views = bundle.get("views") or []
            # Rank alt views by largest mask area (better full-body silhouette on tall objects like plants!)
            alt_views = sorted(views[1:], key=lambda v: -int(v.get("area", 0)))[:max_alt]
            alt_dir = ref_p.parent / "_alt_rgba"
            for idx, v in enumerate(alt_views):
                rp = Path(str(v.get("rgb_path", "")))
                mp = Path(str(v.get("mask_path", "")))
                if not rp.is_file() or not mp.is_file():
                    continue
                bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                msk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if bgr is None or msk is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                out_p = alt_dir / f"alt_{idx}_f{v.get('frame_idx', 0)}.png"
                extract_leveled_rgba(rgb, msk > 127, np.asarray(v["T_cw"], dtype=np.float64), out_p)
                imgs.append((f"alt{idx}_area{v.get('area', 0)}", Image.open(out_p).convert("RGBA")))
        except Exception:
            pass
    return imgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch generate complete 3D meshes with Hunyuan3D-2.1.")
    parser.add_argument("--manifest", type=Path, default=Path("result/stage4_42446540/manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("result/stage4_42446540/generated_meshes"))
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "playground" / "Pretrained" / "Hunyuan3D-2.1")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--octree-res", type=int, default=256)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--target-faces", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())["objects"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        m for i, m in enumerate(manifest)
        if (i % args.num_shards == args.shard_idx)
        and not m.get("planar_wall_art", False)
        and not (args.out_dir / f"{m['instance_id']}.glb").is_file()
    ]
    print(
        f"[gen shard {args.shard_idx}/{args.num_shards}] {len(todo)} volumetric objects to generate.",
        flush=True,
    )
    if not todo:
        return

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
    print(f"[gen shard {args.shard_idx}] Loaded Hunyuan3D-2.1 in {time.perf_counter() - t0:.1f}s.", flush=True)

    for k, item in enumerate(todo):
        inst_id = item["instance_id"]
        category = str(item.get("category") or "")
        out_glb = args.out_dir / f"{inst_id}.glb"
        t1 = time.perf_counter()

        cand_imgs = _load_candidate_rgba_images(item, max_alt=4)
        if not cand_imgs:
            print(f"[gen shard {args.shard_idx}] Skipping {inst_id}: no valid RGBA reference image.", flush=True)
            continue

        best_mesh: trimesh.Trimesh | None = None
        best_quality_score = -1e9
        best_pca_ratio = 0.0
        for attempt in range(6):
            img_tag, img = cand_imgs[attempt % len(cand_imgs)]
            seed = args.seed + attempt * 97
            try:
                gen = torch.Generator(device="cuda").manual_seed(seed)
                raw = pipe(
                    image=img,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance + 0.35 * attempt,
                    octree_resolution=args.octree_res,
                    generator=gen,
                )[0]
                if raw is None or not hasattr(raw, "faces") or len(raw.faces) < 20:
                    print(f"[gen shard {args.shard_idx}] {inst_id}: empty mesh on attempt={attempt} ({img_tag}), retrying...", flush=True)
                    continue
                cleaned = _clean_and_simplify(raw, target_faces=args.target_faces)
            except Exception as exc:
                print(f"[gen shard {args.shard_idx}] {inst_id}: attempt={attempt} ({img_tag}) failed ({exc}), retrying...", flush=True)
                continue

            vc = np.asarray(cleaned.vertices, dtype=np.float64)
            vc = vc - vc.mean(axis=0, keepdims=True)
            if len(vc) > 4000:
                vc = vc[np.linspace(0, len(vc) - 1, 4000, dtype=int)]
            sv = np.linalg.svd(vc, compute_uv=False)
            ratio = float(sv[2] / max(sv[0], 1e-8))
            p2 = _top2_plane_area_fraction(cleaned)
            q_score = ratio - 0.8 * p2
            if q_score > best_quality_score:
                best_quality_score = q_score
                best_pca_ratio = ratio
                best_mesh = cleaned

            bad, reason = _has_flat_or_slab_artifact(cleaned, category=category)
            if not bad:
                best_mesh = cleaned
                best_pca_ratio = ratio
                break
            print(
                f"[gen shard {args.shard_idx}] {inst_id}: {reason} on attempt={attempt} ({img_tag}, seed={seed}), retrying...",
                flush=True,
            )

        if best_mesh is None:
            print(f"[gen shard {args.shard_idx}] ({k+1}/{len(todo)}) {inst_id}: SKIPPED (all attempts failed).", flush=True)
            continue

        best_mesh.export(str(out_glb))
        print(
            f"[gen shard {args.shard_idx}] ({k+1}/{len(todo)}) {inst_id}: "
            f"{len(best_mesh.faces)} faces, ext={np.round(best_mesh.extents, 3).tolist()}, "
            f"pca_s2/s0={best_pca_ratio:.3f} ({time.perf_counter() - t1:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
