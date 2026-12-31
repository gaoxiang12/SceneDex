"""Unified Stage 4 Pipeline: Multi-View Bundle Extraction, Hybrid-A 360° Generation
(Hunyuan3D-Omni bbox + TripoSG fallback), Metric6D 6DoF Localization, SigLIP 2 5-Gate
Automated QA, and Per-Object HD UV Texture Baking.

Works identically on ANY `BaseRGBDDataset` (ARKitScenes, TUM RGB-D, MuSHRoom, Replica, or DA3 PhoneRGBDDataset).
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
import torch
import trimesh

from scenedex.datasets.base import BaseRGBDDataset
from scenedex.pipeline.furniture_completion import (
    align_all_scaffold_furniture,
    bake_scaffold_furniture_hd_uv,
    detect_furniture_scaffold_plan,
    estimate_room_floor_z,
    fit_room_floor_plane,
    prepare_unmasked_shelf_crop,
)
from scenedex.pipeline.prototype_instancing import apply_shared_prototype_instancing
from scenedex.pipeline.stage2_runner import resolve_visible_gpu_tokens
from scenedex.pipeline.uv_texturing import (
    bake_object_hd_uv_mesh,
    bake_object_solid_color_mesh,
    compress_glb_images_to_jpeg,
)
from scenedex.schema import OBB3D, SceneMap

ProgressCallback = Callable[[str, int, str], None]

NEG_QA_PROMPTS: tuple[str, ...] = (
    "a blank empty wall",
    "a plain white wall or plaster surface",
    "a doorway or wooden door frame",
    "an empty floor or wooden floorboards",
    "a blurry glass reflection or shadow",
    "empty kitchen backsplash tiles",
)

FLAT_ALLOWED_CATEGORIES: set[str] = {
    "tv",
    "painting",
    "clock",
    "stove",
    "mirror",
    "book",
    "radiator",
    "oven",
    "cabinet",
    "poster",
    "picture",
    "picture frame",
    "monitor",
    "screen",
    "whiteboard",
    "board",
    "sign",
    "rug",
    "mat",
    "keyboard",
    "laptop",
    "shelf",
    "tray",
    "tablet",
    "cutting board",
}

WALL_PLANAR_CATEGORIES: set[str] = {
    "poster",
    "painting",
    "picture",
    "picture frame",
    "sign",
    "whiteboard",
    "board",
    "mirror",
}

MAJOR_FURNITURE_CATEGORIES: set[str] = {
    "bed",
    "desk",
    "table",
    "dining table",
    "coffee table",
    "sofa",
    "armchair",
    "chair",
    "office chair",
    "wardrobe",
    "dresser",
    "cabinet",
    "bathroom vanity",
    "vanity",
    "bookshelf",
    "shelf",
    "nightstand",
    "bench",
    "ottoman",
    "rug",
    "potted plant",
    "plant",
    "robot",
    "robot dog",
    "quadruped robot",
    "bathtub",
    "sink",
    "toilet",
    "washer",
    "washing machine",
    "refrigerator",
    "stove",
    "oven",
    "countertop",
}


def discover_threept_python(
    explicit_python: str | Path | None = None,
    repo_root: Path | None = None,
) -> Path | None:
    """Locate the sibling `../3pt` Metric6D Python interpreter without hardcoded user paths."""
    root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
    threept = root.parent / "3pt"
    candidates: list[Path] = []

    if explicit_python:
        candidates.append(Path(explicit_python))
    env_override = os.environ.get("SCENEDEX_THREEPT_PYTHON", "").strip()
    if env_override:
        candidates.append(Path(env_override))

    candidates.extend(
        [
            threept / "env" / "threept" / "bin" / "python",
            threept / ".venv" / "bin" / "python",
        ]
    )

    pt_link = threept / "playground" / "Pretrained"
    if pt_link.is_symlink():
        try:
            base = pt_link.resolve().parent
            candidates.append(base / "env" / "threept" / "bin" / "python")
        except OSError:
            pass

    paths_json = threept / ".local" / "paths.json"
    if paths_json.is_file():
        try:
            pj = json.loads(paths_json.read_text(encoding="utf-8"))
            for val in pj.values():
                if not isinstance(val, str):
                    continue
                p = Path(val)
                if p.name.startswith("python") and p.is_file():
                    candidates.append(p)
                else:
                    candidates.append(p / "env" / "threept" / "bin" / "python")
        except Exception:
            pass

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def extract_leveled_rgba(
    rgb: np.ndarray,
    mask: np.ndarray,
    T_cw: np.ndarray,
    out_path: Path,
    *,
    K: np.ndarray | None = None,
    obj_center_w: np.ndarray | None = None,
    size: int = 512,
    pad_ratio: float = 1.22,
) -> float:
    """Gravity-level (remove camera roll AND local wide-angle vertical convergence) and crop a square RGBA PNG."""
    roll_deg: float | None = None
    if K is not None and obj_center_w is not None:
        try:
            K_arr = np.asarray(K, dtype=np.float64)
            pw = np.asarray(obj_center_w, dtype=np.float64).reshape(3)
            pc0 = T_cw[:3, :3] @ pw + T_cw[:3, 3]
            pc1 = T_cw[:3, :3] @ (pw + np.array([0.0, 0.0, 0.20], dtype=np.float64)) + T_cw[:3, 3]
            if pc0[2] > 0.10 and pc1[2] > 0.10:
                uv0 = (K_arr @ pc0)[:2] / pc0[2]
                uv1 = (K_arr @ pc1)[:2] / pc1[2]
                du, dv = float(uv1[0] - uv0[0]), float(uv1[1] - uv0[1])
                if float(np.hypot(du, dv)) > 3.0 and dv < -1.0:
                    roll_deg = float(np.clip(np.degrees(np.arctan2(du, -dv)), -42.0, 42.0))
        except Exception:
            roll_deg = None
    if roll_deg is None:
        up_cam = T_cw[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        roll_deg = float(np.degrees(np.arctan2(up_cam[0], -up_cam[1])))

    mask_u8 = (mask > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask_u8 > 0)
    cx, cy = float(xs.mean()), float(ys.mean())
    # Positive OpenCV rotation angle rotates vector (sin r, -cos r) back to straight up (0, -1)
    M = cv2.getRotationMatrix2D((cx, cy), roll_deg, 1.0)
    rgb_rot = cv2.warpAffine(
        rgb,
        M,
        (rgb.shape[1], rgb.shape[0]),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    mask_rot = cv2.warpAffine(
        mask_u8,
        M,
        (mask_u8.shape[1], mask_u8.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mask_bin = (mask_rot > 127).astype(np.uint8) * 255
    rys, rxs = np.nonzero(mask_bin > 0)
    if len(rxs) < 16:
        mask_bin = mask_u8
        rgb_rot = rgb
        rys, rxs = ys, xs

    x0, y0, x1, y1 = int(rxs.min()), int(rys.min()), int(rxs.max()), int(rys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    side = max(16, int(round(max(w, h) * pad_ratio)))
    rcx, rcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    canvas = np.zeros((side, side, 4), dtype=np.uint8)
    sx0, sy0 = int(round(rcx - side / 2.0)), int(round(rcy - side / 2.0))
    src_x0, src_y0 = max(0, sx0), max(0, sy0)
    src_x1, src_y1 = min(rgb.shape[1], sx0 + side), min(rgb.shape[0], sy0 + side)
    dst_x0, dst_y0 = src_x0 - sx0, src_y0 - sy0
    dst_x1, dst_y1 = dst_x0 + (src_x1 - src_x0), dst_y0 + (src_y1 - src_y0)
    canvas[dst_y0:dst_y1, dst_x0:dst_x1, :3] = rgb_rot[src_y0:src_y1, src_x0:src_x1]
    canvas[dst_y0:dst_y1, dst_x0:dst_x1, 3] = mask_bin[src_y0:src_y1, src_x0:src_x1]

    rgba = Image.fromarray(canvas, mode="RGBA").resize((size, size), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(out_path)
    return roll_deg


def rank_stage4_bundle_views(
    bundle_views: list[dict[str, Any]],
    *,
    is_large_object: bool = False,
) -> list[dict[str, Any]]:
    """Rank multi-view observations for Stage 4 reference selection without sliver hijacking.

    For large furniture that rarely fits inside a single frame (desks, tables, sofas, beds),
    a tiny unclipped fragment peeking behind an occluder must NOT outrank a high-coverage
    clear view simply because the clear view touches the image border.
    """
    if len(bundle_views) <= 1:
        return list(bundle_views)

    max_area_frac = max(float(v.get("area_frac", 0.0)) for v in bundle_views)
    min_unclipped_frac = max(0.015, 0.30 * max_area_frac)

    adjusted: list[dict[str, Any]] = []
    for v in bundle_views:
        vv = dict(v)
        af = float(vv.get("area_frac", 0.0))
        occ_r = float(vv.get("occ_boundary_ratio", 0.0))
        tier = int(vv.get("completeness_tier", 0))
        if tier > 0 and (af < min_unclipped_frac or occ_r >= 0.22):
            tier = 0
        vv["completeness_tier"] = tier
        if is_large_object and bool(vv.get("clipped", False)) and af >= 0.08:
            # Recover part of the harsh border-clip penalty for large clear close-up furniture views
            vv["ref_quality"] = float(vv.get("ref_quality", 0.0)) * 2.2
        adjusted.append(vv)

    adjusted.sort(key=lambda v: (-int(v["completeness_tier"]), -float(v["ref_quality"])))
    return adjusted


def extract_stage4_bundles(
    stage2_map: SceneMap,
    stage2_dir: Path,
    dataset: BaseRGBDDataset,
    observations: list[Any],
    stage4_dir: Path,
    *,
    min_views: int | None = None,
    min_area_px: int = 1200,
    max_objects: int | None = None,
    floor_z_m: float | None = None,
    floor_plane: tuple[float, float, float] | None = None,
    scene_type: str = "indoor",
    enable_furniture_scaffold: bool = True,
    target_instance_ids: set[str] | None = None,
    lightweight_bundles_only: bool = False,
    inputs_subdir: str = "inputs",
) -> Path:
    """Extract gravity-leveled RGBA crops and Metric6D multi-view bundles from ANY `BaseRGBDDataset`.

    When `lightweight_bundles_only=True` (used by Stage 2/3 pre-Stage-4 Qwen4 identification),
    writes `views_bundle.json` and 2D mask PNGs into `stage4_dir / inputs_subdir` without running
    RGBA gravity leveling, scaffold planning, or writing `manifest.json`.
    """
    is_phone = str(getattr(dataset, "dataset_name", "")).strip().lower() == "phone_video"
    req_views = min_views if min_views is not None else (2 if is_phone else (3 if len(dataset) >= 80 else 2))
    frames_by_id = {f.frame_id: (i, f) for i, f in enumerate(dataset.frames)}
    obs_by_frame: dict[str, list[Any]] = {}
    for ob in observations:
        obs_by_frame.setdefault(str(ob.frame_id), []).append(ob)

    inputs_root = stage4_dir / inputs_subdir
    inputs_root.mkdir(parents=True, exist_ok=True)
    # Bounded LRU cache so 1000+ whole-floor HD keyframes never exhaust RAM
    from scenedex.pipeline.spatial_reasoner import compute_view_occlusion_metrics

    max_rgb_cache = 64
    rgb_cache: OrderedDict[str, np.ndarray] = OrderedDict()
    depth_cache: OrderedDict[str, np.ndarray | None] = OrderedDict()

    def _get_rgb(path_key: str) -> np.ndarray | None:
        cached = rgb_cache.get(path_key)
        if cached is not None:
            rgb_cache.move_to_end(path_key)
            return cached
        bgr = cv2.imread(path_key, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_cache[path_key] = arr
        if len(rgb_cache) > max_rgb_cache:
            rgb_cache.popitem(last=False)
        return arr

    def _get_depth(fid_key: str, frame_obj: Any) -> np.ndarray | None:
        if fid_key in depth_cache:
            depth_cache.move_to_end(fid_key)
            return depth_cache[fid_key]
        try:
            d_arr = frame_obj.load_depth_m(match_rgb_size=False, min_confidence=1)
        except Exception:
            d_arr = None
        depth_cache[fid_key] = d_arr
        if len(depth_cache) > max_rgb_cache:
            depth_cache.popitem(last=False)
        return d_arr

    ranked_objs = sorted(
        stage2_map.objects,
        key=lambda o: (
            int((o.extra or {}).get("merged_views", len(o.observed_frame_ids or []))),
            int((o.extra or {}).get("num_points_3d", 0)),
        ),
        reverse=True,
    )

    manifest: list[dict[str, Any]] = []
    skipped: list[str] = []

    for obj in ranked_objs:
        if target_instance_ids is not None and obj.instance_id not in target_instance_ids:
            continue
        if max_objects is not None and len(manifest) >= max_objects:
            break
        inst_id = obj.instance_id
        n_views = int((obj.extra or {}).get("merged_views", len(obj.observed_frame_ids or [])))
        if n_views < req_views:
            skipped.append(inst_id)
            continue

        cat = obj.profile.category
        extra = obj.extra or {}
        match_labels = {str(cat).strip().lower()}
        sam3_cat_raw = extra.get("sam3_category")
        if sam3_cat_raw:
            match_labels.add(str(sam3_cat_raw).strip().lower())
        if isinstance(extra.get("label_votes"), dict):
            match_labels.update(str(k).strip().lower() for k in extra["label_votes"].keys())
        center = obj.obb.center_array()
        ext = obj.obb.extent_array()
        max_match_dist = max(0.45, float(np.linalg.norm(ext)) * 0.78)
        fids = list(dict.fromkeys(obj.observed_frame_ids or []))

        matched_by_frame: dict[str, Any] = {}
        for fid in fids:
            cands = obs_by_frame.get(str(fid), [])
            if not cands:
                continue
            scored = []
            for ob in cands:
                dist = float(np.linalg.norm(np.asarray(ob.centroid, dtype=np.float64) - center))
                if dist > max_match_dist:
                    continue
                ob_lbl = str(getattr(ob, "label", "")).strip().lower()
                ob_alts = {
                    str(a[0] if isinstance(a, tuple) else a).strip().lower()
                    for a in (getattr(ob, "alt_labels", None) or [])
                }
                label_ok = (ob_lbl in match_labels) or bool(ob_alts & match_labels)
                key = (1 if label_ok else 0, -dist, float(ob.score))
                scored.append((key, dist, ob))
            if scored:
                scored.sort(key=lambda x: x[0], reverse=True)
                matched_by_frame[str(fid)] = scored[0][2]

        matched = list(matched_by_frame.values())
        if len(matched) < min(req_views, 2):
            skipped.append(inst_id)
            continue

        bundle_views: list[dict[str, Any]] = []
        for ob in matched:
            fid_str = str(ob.frame_id)
            if fid_str not in frames_by_id:
                continue
            idx, f = frames_by_id[fid_str]
            rgb_key = str(f.rgb_path.resolve())
            rgb = _get_rgb(rgb_key)
            if rgb is None:
                continue
            H, W = rgb.shape[:2]
            mask = np.asarray(ob.mask, dtype=bool)
            if mask.shape != (H, W):
                mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            area = int(mask.sum())
            if area < 60:
                continue
            ys, xs = np.nonzero(mask)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            d_m = _get_depth(fid_str, f)
            occ_m = compute_view_occlusion_metrics(mask, d_m)
            clipped = bool(occ_m["clipped"])
            occ_ratio = float(occ_m["occ_boundary_ratio"])
            vdir = f.pose_c2w[:3, 3] - center
            dist = float(np.linalg.norm(vdir))
            az = float(np.degrees(np.arctan2(vdir[1], vdir[0])))
            el = float(np.degrees(np.arctan2(vdir[2], np.hypot(vdir[0], vdir[1]))))
            T_cw = np.linalg.inv(f.pose_c2w)

            bw, bh = int(x1 - x0 + 1), int(y1 - y0 + 1)
            res_scale = min(1.0, max(float(W), 320.0) / 1280.0)
            usable_area = max(550, int(round(min_area_px * (res_scale ** 2))))
            usable_side = max(24, int(round(34.0 * res_scale)))
            is_usable = (area >= usable_area) and (min(bw, bh) >= usable_side)

            # Resolution-invariant quality score with gentle HD tie-breaker so complete unclipped views
            # (even from VGA gap-fill frames) ALWAYS beat border-clipped close-up corner crops!
            area_frac = float(area) / max(float(H * W), 1.0)
            res_bonus = (min(float(W), 1920.0) / 640.0) ** 0.18
            ref_quality = (
                area_frac * 100000.0 * res_bonus * (float(max(ob.sharpness, 10.0)) ** 0.20) * float(ob.score)
            )
            if not clipped and is_usable:
                completeness_tier = 2 if occ_ratio <= 0.14 else 1
            else:
                completeness_tier = 0
                if clipped:
                    n_clip = int(x0 <= 2) + int(y0 <= 2) + int(x1 >= W - 3) + int(y1 >= H - 3)
                    ref_quality *= 0.24 if n_clip == 1 else (0.16 if n_clip == 2 else 0.12)
            # Penalize views whose boundaries are cut off by a closer foreground occluder (door/cabinet)
            if occ_ratio > 0.08:
                ref_quality *= max(0.25, 1.0 - 1.35 * occ_ratio)

            bundle_views.append(
                {
                    "frame_idx": idx,
                    "frame_id": fid_str,
                    "rgb_path": rgb_key,
                    "img_wh": [W, H],
                    "depth_path": str(f.depth_path.resolve()) if f.depth_path else None,
                    "depth_scale": float(f.depth_scale),
                    "K": f.intrinsics.matrix().tolist(),
                    "T_c2w": f.pose_c2w.tolist(),
                    "T_cw": T_cw.tolist(),
                    "xyxy": [x0, y0, x1, y1],
                    "area": area,
                    "area_frac": round(area_frac, 5),
                    "completeness_tier": completeness_tier,
                    "clipped": clipped,
                    "clipped_sides": occ_m["clipped_sides"],
                    "occ_boundary_ratio": occ_ratio,
                    "occ_sides": occ_m["occ_sides"],
                    "is_partial_view": bool(occ_m["is_partial_view"]),
                    "dist_m": dist,
                    "azim_deg": az,
                    "elev_deg": el,
                    "sharpness": float(ob.sharpness),
                    "score": float(ob.score),
                    "ref_quality": ref_quality,
                    "_mask": mask,
                }
            )

        if not bundle_views:
            skipped.append(inst_id)
            continue

        is_large_obj = (float(np.max(ext)) >= 0.85) or (cat.strip().lower() in MAJOR_FURNITURE_CATEGORIES)
        bundle_views = rank_stage4_bundle_views(bundle_views, is_large_object=is_large_obj)
        v0_w = float((bundle_views[0].get("img_wh") or [1920, 1440])[0])
        v0_res_scale = min(1.0, max(v0_w, 320.0) / 1280.0)
        eff_extract_min_area = max(550, int(round(min_area_px * (v0_res_scale ** 2))))
        max_view_area = max(int(v["area"]) for v in bundle_views)
        if max(int(bundle_views[0]["area"]), max_view_area if is_large_obj else 0) < eff_extract_min_area:
            skipped.append(inst_id)
            continue

        obj_dir = inputs_root / inst_id
        obj_dir.mkdir(parents=True, exist_ok=True)
        clean_views: list[dict[str, Any]] = []
        for rank, v in enumerate(bundle_views):
            mask = v.pop("_mask")
            mask_path = obj_dir / f"view_{rank:02d}_f{v['frame_idx']:04d}_mask.png"
            cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
            v["rank"] = rank
            v["mask_path"] = str(mask_path.resolve())
            if rank == 0 and not lightweight_bundles_only:
                rgba_path = obj_dir / "ref_leveled_rgba.png"
                rgb_ref = _get_rgb(v["rgb_path"])
                if rgb_ref is not None:
                    roll_deg = extract_leveled_rgba(
                        rgb_ref,
                        mask,
                        np.asarray(v["T_cw"], dtype=np.float64),
                        rgba_path,
                        K=np.asarray(v["K"], dtype=np.float64),
                        obj_center_w=center,
                    )
                    v["leveled_rgba_path"] = str(rgba_path.resolve())
                    v["camera_roll_deg"] = round(roll_deg, 2)
            clean_views.append(v)

        amodal_prior = (obj.extra or {}).get("amodal_prior")
        stage3a_relations = (obj.extra or {}).get("stage3a_relations") or []
        bundle_payload: dict[str, Any] = {
            "instance_id": inst_id,
            "category": cat,
            "obb": obj.obb.model_dump(mode="json"),
            "ref_rgba_path": str((obj_dir / "ref_leveled_rgba.png").resolve()),
            "views": clean_views,
        }
        if isinstance(amodal_prior, dict) and amodal_prior.get("active"):
            bundle_payload["amodal_prior"] = amodal_prior
        if stage3a_relations:
            bundle_payload["stage3a_relations"] = stage3a_relations

        bundle_path = obj_dir / "views_bundle.json"
        bundle_path.write_text(json.dumps(bundle_payload, indent=2), encoding="utf-8")
        if lightweight_bundles_only:
            manifest.append({"instance_id": inst_id, "category": cat, "bundle_path": str(bundle_path.resolve())})
            continue
        is_planar_wall_art = (cat.strip().lower() in WALL_PLANAR_CATEGORIES) and (float(np.min(ext)) <= 0.18)
        manifest_entry: dict[str, Any] = {
            "instance_id": inst_id,
            "category": cat,
            "planar_wall_art": is_planar_wall_art,
            "num_views": len(clean_views),
            "unclipped_views": sum(1 for v in clean_views if not v["clipped"]),
            "unoccluded_views": sum(1 for v in clean_views if not v.get("is_partial_view", False)),
            "ref_rgba_path": str((obj_dir / "ref_leveled_rgba.png").resolve()),
            "bundle_path": str(bundle_path.resolve()),
            "stage2_ply": str((stage2_dir / obj.pointcloud_path).resolve()) if obj.pointcloud_path else None,
        }
        has_amodal_prior = isinstance(amodal_prior, dict) and bool(amodal_prior.get("active"))
        if has_amodal_prior:
            manifest_entry["amodal_prior"] = amodal_prior
        if (
            enable_furniture_scaffold
            and not is_planar_wall_art
            and floor_z_m is not None
            and manifest_entry.get("stage2_ply")
        ):
            ply_p = Path(str(manifest_entry["stage2_ply"]))
            if ply_p.is_file():
                try:
                    pts_s2 = np.asarray(trimesh.load(str(ply_p), process=False).vertices, dtype=np.float64)
                    plan = detect_furniture_scaffold_plan(
                        cat,
                        pts_s2,
                        floor_z_m=floor_z_m,
                        floor_plane=floor_plane,
                        ref_rgba_path=obj_dir / "ref_leveled_rgba.png",
                        scene_type=scene_type,
                        amodal_prior=amodal_prior if has_amodal_prior else None,
                    )
                    if plan is not None:
                        manifest_entry["scaffold_plan"] = plan.to_dict()
                        if plan.use_raw_crop_image:
                            raw_crop = prepare_unmasked_shelf_crop(bundle_path, obj_dir / "ref_raw_crop.jpg")
                            if raw_crop is not None:
                                manifest_entry["raw_crop_path"] = str(raw_crop.resolve())
                        print(
                            f"[stage4_extract] {inst_id}: scaffold_plan={plan.role} ({plan.reason})",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[stage4_extract] Warning: scaffold check skipped for {inst_id}: {exc}", flush=True)
        manifest.append(manifest_entry)

    if lightweight_bundles_only:
        return inputs_root
    manifest_path = stage4_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"objects": manifest, "skipped": skipped}, indent=2), encoding="utf-8")
    return manifest_path


def _build_subdivided_plaque_mesh(width_m: float, thickness_m: float, height_m: float) -> trimesh.Trimesh:
    """Create a crisp subdivided rectangular wall plaque box centered at origin (+Y = front normal)."""
    box = trimesh.creation.box(extents=[max(0.04, width_m), max(0.008, thickness_m), max(0.04, height_m)])
    v = np.asarray(box.vertices, dtype=np.float64)
    f = np.asarray(box.faces, dtype=np.int64)
    # 2 uniform midpoint subdivisions -> 192 evenly spaced triangles with crisp front/back quads
    for _ in range(2):
        v, f = trimesh.remesh.subdivide(v, f)
    rgba = np.tile(np.array([235, 232, 226, 255], dtype=np.uint8), (len(v), 1))
    return trimesh.Trimesh(vertices=v, faces=f, vertex_colors=rgba, process=False)


def reconstruct_planar_wall_objects(
    manifest_path: Path,
    stage4_dir: Path,
    *,
    thickness_m: float = 0.014,
    overwrite: bool = False,
) -> int:
    """Directly reconstruct flat wall-mounted art/posters/signs as exact wall-pinned 3D plaques.

    Avoids Hunyuan3D clay distortion and Metric6D ray-depth drift by locking normal depth onto the
    measured 3D wall plane while refining in-plane (u, z, width, height) against multi-view SAM 3 masks.
    """
    from scipy.optimize import minimize

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get("objects", [])
    loc_root = stage4_dir / "localized"
    loc_root.mkdir(parents=True, exist_ok=True)
    built = 0

    for item in manifest:
        iid = str(item["instance_id"])
        cat = str(item.get("category") or "").strip()
        is_planar = bool(item.get("planar_wall_art", False)) or (cat.lower() in WALL_PLANAR_CATEGORIES)
        if not is_planar:
            continue

        obj_loc_dir = loc_root / iid
        pose_json = obj_loc_dir / "pose_result.json"
        if pose_json.is_file() and not overwrite:
            try:
                prev = json.loads(pose_json.read_text(encoding="utf-8"))
                if prev.get("method") == "planar_wall_plaque":
                    built += 1
                    continue
            except Exception:
                pass

        bundle_p = Path(item["bundle_path"])
        s2_ply = Path(item["stage2_ply"]) if item.get("stage2_ply") else None
        if not bundle_p.is_file() or s2_ply is None or not s2_ply.is_file():
            continue

        bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
        pc = trimesh.load(str(s2_ply), process=False)
        pts = np.asarray(pc.vertices, dtype=np.float64)
        if len(pts) < 25:
            continue

        # Ensure Stage 2 cluster really is planar/thin (not a deep volumetric object mislabeled)
        obb_ext = np.asarray((bundle.get("obb") or {}).get("extent", [0.2, 0.2, 0.2]), dtype=np.float64)
        if float(np.min(obb_ext)) > 0.22:
            continue

        # 1. Fit vertical plane normal & horizontal tangent directly from Stage 2 3D point cloud
        ctr = np.median(pts, axis=0)
        xy_rel = pts[:, :2] - ctr[:2][None, :]
        cov = np.cov(xy_rel.T) if len(xy_rel) > 3 else np.eye(2)
        eigvals, eigvecs = np.linalg.eigh(cov)
        u_2d = eigvecs[:, 1]
        u_2d /= max(float(np.linalg.norm(u_2d)), 1e-8)
        n_2d = np.array([-u_2d[1], u_2d[0]], dtype=np.float64)

        # Load up to 6 views with SAM 3 masks & camera positions to orient front normal toward cameras
        views_eval: list[dict[str, Any]] = []
        cam_positions: list[np.ndarray] = []
        for vm in (bundle.get("views") or [])[:6]:
            mp = Path(str(vm.get("mask_path", "")))
            if not mp.is_file():
                continue
            msk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if msk is None:
                continue
            T_cw = np.asarray(vm["T_cw"], dtype=np.float64)
            K = np.asarray(vm["K"], dtype=np.float64)
            cam_pos = -T_cw[:3, :3].T @ T_cw[:3, 3]
            cam_positions.append(cam_pos)
            # Downscale mask for blazing-fast silhouette IoU evaluation
            H, W = msk.shape[:2]
            sc = min(1.0, 240.0 / max(H, W))
            dw, dh = max(32, int(round(W * sc))), max(32, int(round(H * sc)))
            m_small = cv2.resize(msk, (dw, dh), interpolation=cv2.INTER_NEAREST) > 127
            K_s = K.copy()
            K_s[0, :] *= dw / float(W)
            K_s[1, :] *= dh / float(H)
            views_eval.append(
                {
                    "frame_idx": int(vm.get("frame_idx", 0)),
                    "T_cw": T_cw,
                    "K": K_s,
                    "mask": m_small,
                    "w": dw,
                    "h": dh,
                    "weight": 1.0 if not vm.get("clipped", False) else 0.5,
                }
            )
        if not views_eval:
            continue

        mean_cam = np.mean(np.asarray(cam_positions, dtype=np.float64), axis=0)
        if float(np.dot(n_2d, mean_cam[:2] - ctr[:2])) < 0.0:
            n_2d = -n_2d

        # Right-handed orthonormal basis: X = u_h (right along wall), Y = n_h (outward toward room), Z = up
        n_3d = np.array([n_2d[0], n_2d[1], 0.0], dtype=np.float64)
        z_3d = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_3d = np.cross(n_3d, z_3d)
        u_3d /= max(float(np.linalg.norm(u_3d)), 1e-8)
        R_wo = np.stack([u_3d, n_3d, z_3d], axis=1)  # det = +1

        u_proj = (pts - ctr[None, :]) @ u_3d
        z_proj = pts[:, 2] - ctr[2]
        u0, u1 = [float(x) for x in np.percentile(u_proj, [2.0, 98.0])]
        z0, z1 = [float(x) for x in np.percentile(z_proj, [2.0, 98.0])]
        w_init = max(0.06, u1 - u0)
        h_init = max(0.06, z1 - z0)
        ctr_init = ctr + 0.5 * (u0 + u1) * u_3d + 0.5 * (z0 + z1) * z_3d

        # Ray-plane intersect the cleanest view's 2D mask bbox onto the 3D vertical wall plane
        # to eliminate stray Stage 2 depth outliers above/below narrow wall plaques!
        v0_meta = (bundle.get("views") or [None])[0]
        if v0_meta is not None and v0_meta.get("xyxy"):
            bx0, by0, bx1, by1 = [float(x) for x in v0_meta["xyxy"]]
            T_cw0 = np.asarray(v0_meta["T_cw"], dtype=np.float64)
            K0 = np.asarray(v0_meta["K"], dtype=np.float64)
            R_wc0 = T_cw0[:3, :3]
            cam0 = -R_wc0.T @ T_cw0[:3, 3]
            hits_u: list[float] = []
            hits_z: list[float] = []
            for px_u, px_v in ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)):
                ray_c = np.array([(px_u - K0[0, 2]) / K0[0, 0], (px_v - K0[1, 2]) / K0[1, 1], 1.0], dtype=np.float64)
                ray_w = R_wc0.T @ ray_c
                denom = float(np.dot(ray_w, n_3d))
                if abs(denom) > 1e-5:
                    lam = float(np.dot(ctr - cam0, n_3d)) / denom
                    if 0.15 < lam < 12.0:
                        pw = cam0 + lam * ray_w
                        hits_u.append(float(np.dot(pw - ctr, u_3d)))
                        hits_z.append(float(pw[2] - ctr[2]))
            if len(hits_u) == 4:
                ru0, ru1 = min(hits_u), max(hits_u)
                rz0, rz1 = min(hits_z), max(hits_z)
                rw, rh = ru1 - ru0, rz1 - rz0
                if 0.04 <= rw <= 4.0 and 0.04 <= rh <= 3.5:
                    w_init, h_init = rw, rh
                    ctr_init = ctr + 0.5 * (ru0 + ru1) * u_3d + 0.5 * (rz0 + rz1) * z_3d

        def _eval_rect_iou(params: np.ndarray) -> tuple[float, dict[int, float]]:
            du, dz, log_sw, log_sh = [float(x) for x in params]
            if abs(du) > 0.35 or abs(dz) > 0.35 or abs(log_sw) > 0.90 or abs(log_sh) > 0.90:
                return 0.0, {}
            hw = 0.5 * w_init * float(np.exp(log_sw))
            hh = 0.5 * h_init * float(np.exp(log_sh))
            c_cur = ctr_init + du * u_3d + dz * z_3d
            corners_w = np.array(
                [
                    c_cur - hw * u_3d - hh * z_3d,
                    c_cur + hw * u_3d - hh * z_3d,
                    c_cur + hw * u_3d + hh * z_3d,
                    c_cur - hw * u_3d + hh * z_3d,
                ],
                dtype=np.float64,
            )
            w_sum = 0.0
            iou_acc = 0.0
            per_v: dict[int, float] = {}
            for ve in views_eval:
                pc_v = corners_w @ ve["T_cw"][:3, :3].T + ve["T_cw"][:3, 3][None, :]
                if float(pc_v[:, 2].min()) <= 0.08:
                    per_v[ve["frame_idx"]] = 0.0
                    w_sum += ve["weight"]
                    continue
                K_s = ve["K"]
                u_px = pc_v[:, 0] * K_s[0, 0] / pc_v[:, 2] + K_s[0, 2]
                v_px = pc_v[:, 1] * K_s[1, 1] / pc_v[:, 2] + K_s[1, 2]
                poly = np.round(np.stack([u_px, v_px], axis=1)).astype(np.int32)
                pred = np.zeros((ve["h"], ve["w"]), dtype=np.uint8)
                cv2.fillConvexPoly(pred, poly, 1)
                pm = pred > 0
                gt = ve["mask"]
                inter = int(np.logical_and(pm, gt).sum())
                union = int(np.logical_or(pm, gt).sum())
                viou = inter / float(max(union, 1))
                per_v[ve["frame_idx"]] = round(viou, 4)
                iou_acc += ve["weight"] * viou
                w_sum += ve["weight"]
            return iou_acc / max(w_sum, 1e-6), per_v

        res_opt = minimize(
            lambda p: -_eval_rect_iou(p)[0] + 0.02 * float(np.sum(p * p)),
            np.zeros(4, dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 140, "xatol": 1e-3, "fatol": 1e-3},
        )
        best_p = res_opt.x if _eval_rect_iou(res_opt.x)[0] >= _eval_rect_iou(np.zeros(4))[0] else np.zeros(4)
        final_iou, per_view_iou = _eval_rect_iou(best_p)

        du, dz, log_sw, log_sh = [float(x) for x in best_p]
        w_fin = max(0.05, w_init * float(np.exp(log_sw)))
        h_fin = max(0.05, h_init * float(np.exp(log_sh)))
        c_fin = ctr_init + du * u_3d + dz * z_3d

        canon_mesh = _build_subdivided_plaque_mesh(w_fin, thickness_m, h_fin)
        T_wo = np.eye(4, dtype=np.float64)
        T_wo[:3, :3] = R_wo
        T_wo[:3, 3] = c_fin
        world_mesh = canon_mesh.copy()
        world_mesh.apply_transform(T_wo)

        obj_loc_dir.mkdir(parents=True, exist_ok=True)
        canon_glb = obj_loc_dir / "canonical_mesh.glb"
        world_glb = obj_loc_dir / "world_mesh.glb"
        canon_mesh.export(str(canon_glb))
        world_mesh.export(str(world_glb))

        pose_json.write_text(
            json.dumps(
                {
                    "instance_id": iid,
                    "category": cat,
                    "method": "planar_wall_plaque",
                    "final_multiview_mask_iou": round(float(final_iou), 4),
                    "per_view_iou": per_view_iou,
                    "metric6d_pass2_score": 0.0,
                    "extents_m": [round(w_fin, 4), round(h_fin, 4), round(thickness_m, 4)],
                    "T_world_obj_m": T_wo.tolist(),
                    "canonical_mesh_glb": str(canon_glb.resolve()),
                    "world_mesh_glb": str(world_glb.resolve()),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[planar_wall] {iid:24s} IoU={final_iou:.3f} size={w_fin:.2f}x{h_fin:.2f}x{thickness_m:.3f}m",
            flush=True,
        )
        built += 1

    return built


def _obb_from_world_mesh(mesh_world: trimesh.Trimesh, T_world_obj: np.ndarray) -> OBB3D:
    R = np.asarray(T_world_obj[:3, :3], dtype=np.float64)
    t = np.asarray(T_world_obj[:3, 3], dtype=np.float64)
    verts_w = np.asarray(mesh_world.vertices, dtype=np.float64)
    local = (verts_w - t[None, :]) @ R
    lo = local.min(axis=0)
    hi = local.max(axis=0)
    center_w = t + R @ (0.5 * (lo + hi))
    extent = np.maximum(hi - lo, 0.02)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return OBB3D(
        center=tuple(float(x) for x in center_w),
        extent=tuple(float(x) for x in extent),
        rotation=R.tolist(),
        yaw_rad=yaw,
    )


def _aabb_overlap_ratio(c1: np.ndarray, e1: np.ndarray, c2: np.ndarray, e2: np.ndarray) -> float:
    lo1, hi1 = c1 - 0.5 * e1, c1 + 0.5 * e1
    lo2, hi2 = c2 - 0.5 * e2, c2 + 0.5 * e2
    inter = np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2))
    v_inter = float(np.prod(inter))
    if v_inter <= 1e-9:
        return 0.0
    v_min = float(min(np.prod(np.maximum(e1, 1e-4)), np.prod(np.maximum(e2, 1e-4))))
    return v_inter / max(v_min, 1e-9)


def run_stage4_qa_verify(
    stage2_map_dir: Path,
    stage4_dir: Path,
    *,
    siglip_dir: Path = Path("playground/Pretrained/siglip2-so400m-patch16-naflex"),
    device: str = "cuda",
    min_siglip_margin: float = 1.2,
    min_siglip_pos: float = 0.015,
    min_area_px: int = 2200,
    min_bbox_side_px: int = 36,
    min_iou: float = 0.50,
    min_iou_large: float = 0.40,
    max_drift_m: float = 0.28,
    max_drift_frac: float = 0.26,
    max_height_stretch: float = 2.6,
) -> dict[str, Any]:
    """Principled 5-gate automated QA verifier (SigLIP 2 + Res + MV IoU + 3D Anchoring + 3D NMS)."""
    from transformers import AutoModel, AutoProcessor

    repo_root = Path(__file__).resolve().parents[3]
    sig_path = siglip_dir if siglip_dir.is_absolute() else (repo_root / siglip_dir)
    use_siglip = sig_path.is_dir()

    torch_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    proc = None
    model = None
    if use_siglip:
        proc = AutoProcessor.from_pretrained(str(sig_path), local_files_only=True)
        model = (
            AutoModel.from_pretrained(str(sig_path), local_files_only=True, dtype=torch.bfloat16)
            .to(torch_dev)
            .eval()
        )

    sg = {
        o["instance_id"]: o
        for o in json.loads((stage2_map_dir / "scene_graph.json").read_text(encoding="utf-8"))["objects"]
    }
    loc_root = stage4_dir / "localized"
    in_root = stage4_dir / "inputs"

    evaluated: list[dict[str, Any]] = []
    try:
        for p in sorted(loc_root.glob("*/pose_result.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            iid = d["instance_id"]
            if iid not in sg:
                continue
            s2 = sg[iid]
            cat = (d.get("category") or s2["profile"]["category"]).strip()
            cat_l = cat.lower()
            iou = float(d.get("final_multiview_mask_iou", 0.0))
            exts = [float(x) for x in d.get("extents_m", [0.0, 0.0, 0.0])]
            exts_sorted = sorted(exts)
            s2_ext = np.asarray(s2["obb"]["extent"], dtype=np.float64)
            s2_max = float(np.max(s2_ext))
            t_s4 = np.asarray(d["T_world_obj_m"], dtype=np.float64)[:3, 3]
            t_s2 = np.asarray(s2["obb"]["center"], dtype=np.float64)
            dt = float(np.linalg.norm(t_s4 - t_s2))

            bundle = json.loads((in_root / iid / "views_bundle.json").read_text(encoding="utf-8"))
            all_views = bundle.get("views") or []
            v0 = all_views[0]
            x0, y0, x1, y1 = v0["xyxy"]
            bw, bh = int(x1 - x0), int(y1 - y0)
            area = int(v0["area"])
            is_scaffold_cand = d.get("method") == "scaffold_3d_grounded"
            is_major_cand = (cat_l in MAJOR_FURNITURE_CATEGORIES) or (s2_max >= 0.85) or is_scaffold_cand

            pos_prob, neg_prob, margin = 1.0, 0.0, 5.0
            is_planar_plaque = d.get("method") == "planar_wall_plaque"
            plaque_has_rich_visual = False
            if use_siglip and proc is not None and model is not None:
                # For large/clipped furniture, evaluate up to 3 diverse high-area views and take the
                # strongest semantic evidence so one occluded/cropped view cannot reject a real desk/sofa.
                siglip_views = [v0]
                if (is_major_cand or bool(v0.get("clipped", False))) and len(all_views) > 1:
                    by_area = sorted(all_views[1:], key=lambda vv: float(vv.get("area", 0)), reverse=True)
                    seen_fids = {str(v0.get("frame_id", ""))}
                    for vv in by_area:
                        fid_v = str(vv.get("frame_id", ""))
                        if fid_v in seen_fids:
                            continue
                        seen_fids.add(fid_v)
                        siglip_views.append(vv)
                        if len(siglip_views) >= 3:
                            break

                if cat_l in WALL_PLANAR_CATEGORIES:
                    pos_texts = [
                        f"a photo of a {cat}",
                        "a printed sign, logo, portrait, badge, or graphic on a wall",
                        "a framed picture or wall decoration with text or image",
                    ]
                else:
                    pos_texts = [f"a photo of a {cat}", f"an indoor {cat}"]
                    if cat_l in {"desk", "table", "dining table", "coffee table", "side table"}:
                        pos_texts.extend(["a photo of a table", "a photo of a desk", "a work desk or tabletop"])
                    # When Stage 3a refined a base noun into a compound phrase (e.g. "entertainment cabinet",
                    # "kitchen base cabinet"), also include its canonical head noun so SigLIP doesn't penalize jargon.
                    for base_noun in ("cabinet", "tv stand", "chair", "table", "desk", "sofa", "shelf", "washer", "refrigerator", "oven"):
                        if base_noun in cat_l and cat_l != base_noun:
                            pos_texts.append(f"a photo of a {base_noun}")
                            pos_texts.append(f"an indoor {base_noun}")
                            break
                pos_texts = list(dict.fromkeys(pos_texts))
                n_pos = len(pos_texts)
                texts = pos_texts + list(NEG_QA_PROMPTS)

                ctx_imgs: list[Image.Image] = []
                for sv_idx, sv in enumerate(siglip_views):
                    rp = Path(str(sv["rgb_path"]))
                    if not rp.is_absolute():
                        rp = (repo_root / rp).resolve()
                    bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    H, W = rgb.shape[:2]
                    sx0, sy0, sx1, sy1 = [int(round(float(c))) for c in sv["xyxy"]]
                    sbw, sbh = max(1, sx1 - sx0), max(1, sy1 - sy0)
                    if sv_idx == 0:
                        tight_crop = rgb[max(0, sy0) : min(H, sy1), max(0, sx0) : min(W, sx1)]
                        if tight_crop.size > 0:
                            gray_c = cv2.cvtColor(tight_crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
                            gx = cv2.Sobel(gray_c, cv2.CV_32F, 1, 0, ksize=3)
                            gy = cv2.Sobel(gray_c, cv2.CV_32F, 0, 1, ksize=3)
                            edge_mean = float(np.mean(np.hypot(gx, gy)))
                            rgb_std = float(np.std(tight_crop.astype(np.float32)))
                            plaque_has_rich_visual = (rgb_std >= 18.0) and (edge_mean >= 12.0)

                    cx, cy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
                    if cat_l in WALL_PLANAR_CATEGORIES:
                        pad_frac = 0.20
                    elif cat_l in {"desk", "table", "dining table", "coffee table", "side table"}:
                        pad_frac = 1.05
                    else:
                        pad_frac = 0.72
                    pad_w, pad_h = int(max(16, sbw) * pad_frac), int(max(16, sbh) * pad_frac)
                    rx0, ry0 = max(0, int(cx - pad_w)), max(0, int(cy - pad_h))
                    rx1, ry1 = min(W, int(cx + pad_w)), min(H, int(cy + pad_h))
                    if rx1 > rx0 + 8 and ry1 > ry0 + 8:
                        ctx_imgs.append(Image.fromarray(rgb[ry0:ry1, rx0:rx1]))

                if ctx_imgs:
                    with torch.inference_mode():
                        inp = proc(
                            text=texts,
                            images=ctx_imgs,
                            padding="max_length",
                            max_length=64,
                            return_tensors="pt",
                        ).to(torch_dev)
                        logits_all = model(**inp).logits_per_image.float()
                        probs_all = torch.sigmoid(logits_all).cpu().numpy()
                        logits_np = logits_all.cpu().numpy()
                    best_m = -1e9
                    for vi in range(len(ctx_imgs)):
                        p_p = float(probs_all[vi, :n_pos].max())
                        n_p = float(probs_all[vi, n_pos:].max())
                        m_v = float(logits_np[vi, :n_pos].max() - logits_np[vi, n_pos:].max())
                        if m_v > best_m:
                            best_m = m_v
                            margin = m_v
                            pos_prob = p_p
                            neg_prob = n_p

            reasons: list[str] = []
            per_v_ious = sorted([float(x) for x in (d.get("per_view_iou") or {}).values()], reverse=True)
            best2_iou = float(np.mean(per_v_ious[:2])) if per_v_ious else iou

            # Gate 1: SigLIP 2 Semantic Reality
            # Note: white-background printed wall plaques (employee avatar badges, company logo signs)
            # are geometrically pinned to the wall (dt<=0.14m, strong multi-view IoU) with high printed
            # ink/edge contrast; verify non-blank graphic detail so white card borders aren't mis-rejected.
            plaque_visual_verified = (
                is_planar_plaque
                and plaque_has_rich_visual
                and dt <= 0.14
                and float(v0.get("score", 0.0)) >= 0.40
                and (iou >= 0.50 or (best2_iou >= 0.58 and iou >= 0.46))
            )
            amodal_used = bool(d.get("amodal_prior_used", False))
            raw_am_dt = d.get("amodal_center_drift_m")
            amodal_dt = float(raw_am_dt) if raw_am_dt is not None else dt
            s2_inlier_10cm = d.get("stage2_inlier_ratio_10cm")
            amodal_wall_verified = (
                amodal_used
                and iou >= 0.65
                and (s2_inlier_10cm is not None and float(s2_inlier_10cm) >= 0.60)
                and margin >= -0.8
            )
            if use_siglip and not plaque_visual_verified and not amodal_wall_verified:
                if margin < min_siglip_margin:
                    reasons.append(f"semantic_margin({margin:+.2f}<{min_siglip_margin})")
                if pos_prob < min_siglip_pos and margin < 2.8 and iou < 0.85:
                    reasons.append(f"low_semantic_prob({pos_prob:.3f})")

            # Gate 2: Minimum Observation Resolution (normalized when rank-0 view is VGA 640x480)
            v0_wh = v0.get("img_wh")
            if isinstance(v0_wh, (list, tuple)) and len(v0_wh) >= 2:
                v0_w_px = float(v0_wh[0])
            elif isinstance(v0.get("K"), list) and len(v0["K"]) >= 1:
                v0_w_px = max(320.0, 2.0 * float(v0["K"][0][2]))
            else:
                v0_w_px = 1920.0
            res_scale_qa = min(1.0, max(v0_w_px, 320.0) / 1280.0)
            base_min_area = 1600 if is_planar_plaque else min_area_px
            base_min_side = 32 if is_planar_plaque else min_bbox_side_px
            eff_min_area = max(550, int(round(base_min_area * (res_scale_qa ** 2))))
            eff_min_side = max(24, int(round(base_min_side * res_scale_qa)))
            best_area_q = area
            best_side_q = min(bw, bh)
            if is_major_cand and len(all_views) > 1:
                best_v = max(all_views, key=lambda vv: int(vv.get("area", 0)))
                best_area_q = max(best_area_q, int(best_v.get("area", 0)))
                bx0, by0, bx1, by1 = best_v["xyxy"]
                best_side_q = max(best_side_q, min(int(bx1 - bx0), int(by1 - by0)))
            if best_area_q < eff_min_area or best_side_q < eff_min_side:
                reasons.append(f"low_res(area={best_area_q},box={bw}x{bh})")

            # Gate 3: Multi-View 2D Reprojection Quality (or 3D Stage 2 Chamfer for scaffold-completed furniture)
            is_scaffold = d.get("method") == "scaffold_3d_grounded"
            s2_chamf_mm = d.get("stage2_chamfer_med_mm")
            is_major_furn = (cat_l in MAJOR_FURNITURE_CATEGORIES) or any(
                k in cat_l for k in ("cabinet", "vanity", "wardrobe", "washer", "refrigerator", "bathtub")
            )
            iou_req = min_iou_large if (s2_max >= 0.90 or is_major_furn) else min_iou
            if is_scaffold:
                if s2_chamf_mm is not None and float(s2_chamf_mm) > 65.0:
                    reasons.append(f"scaffold_3d_chamfer({float(s2_chamf_mm):.1f}mm>65.0mm)")
            elif (
                iou < iou_req
                and not plaque_visual_verified
                and not (is_major_furn and margin >= 5.0 and dt <= 0.15 and best2_iou >= 0.44 and iou >= 0.34)
            ):
                reasons.append(f"low_mv_iou({iou:.3f}<{iou_req:.2f})")

            # Gate 4: 3D Spatial Anchoring & Geometry Sanity
            dt_xy = float(np.linalg.norm((t_s4 - t_s2)[:2]))
            eff_max_ext = max(s2_max, float(max(exts)) if exts else 0.0)
            if is_major_furn and margin >= 4.0 and iou >= 0.45:
                max_dt_allowed = max(0.40, 0.45 * eff_max_ext)
            elif is_major_furn and margin >= 3.5:
                max_dt_allowed = max(max_drift_m, 0.42 * eff_max_ext)
            else:
                max_dt_allowed = max(max_drift_m, max_drift_frac * eff_max_ext)
            if is_scaffold:
                # Scaffold completion extends unseen legs down to the floor, so check horizontal XY alignment
                max_xy_allowed = max(0.45, 0.50 * eff_max_ext)
                if dt_xy > max_xy_allowed:
                    reasons.append(f"scaffold_xy_drift({dt_xy:.2f}m>{max_xy_allowed:.2f}m)")
            elif amodal_used:
                # For amodal-completed objects (e.g. full bathtub reasoned from a visible corner),
                # verify anchoring to the Stage 3a+5a reasoned amodal center AND real Stage 2 surface contact!
                if amodal_dt > max(0.35, 0.30 * eff_max_ext):
                    reasons.append(f"amodal_3d_drift({amodal_dt:.2f}m)")
                if s2_inlier_10cm is not None and float(s2_inlier_10cm) < 0.40:
                    reasons.append(f"amodal_low_s2_inlier({float(s2_inlier_10cm):.2f}<0.40)")
            elif dt > max_dt_allowed:
                reasons.append(f"3d_drift({dt:.2f}m>{max_dt_allowed:.2f}m)")
            if (
                cat_l not in FLAT_ALLOWED_CATEGORIES
                and exts_sorted[0] < 0.035
                and (exts_sorted[2] / max(exts_sorted[0], 1e-4)) > 12.0
            ):
                reasons.append(f"thin_strip({exts_sorted[0]:.3f}m)")
            # Load world mesh once for exact world-space AABB (Gate 5 NMS) & rotation-invariant flat-plane gate
            world_aabb_c = t_s4.copy()
            world_aabb_e = np.maximum(np.asarray(exts, dtype=np.float64), 0.02)
            w_glb_p = Path(str(d.get("world_mesh_glb") or ""))
            if w_glb_p.is_file():
                try:
                    wm_chk = trimesh.load(str(w_glb_p), force="mesh", process=False)
                    if isinstance(wm_chk, trimesh.Trimesh) and len(wm_chk.vertices) >= 8:
                        b_lo, b_hi = wm_chk.bounds
                        world_aabb_c = 0.5 * (b_lo + b_hi)
                        world_aabb_e = np.maximum(b_hi - b_lo, 0.02)
                        if not wm_chk.is_watertight and 0 < len(wm_chk.faces) <= 50000:
                            parts_chk = wm_chk.split(only_watertight=False)
                            n_c_chk = len(parts_chk)
                            max_f_chk = max((len(pt.faces) for pt in parts_chk), default=0)
                            main_r_chk = float(max_f_chk) / max(float(len(wm_chk.faces)), 1.0)
                            if (n_c_chk > 45) or (n_c_chk >= 8 and main_r_chk < 0.50):
                                reasons.append(f"fragmented_mesh(comps={n_c_chk},main={main_r_chk:.2f})")
                        if cat_l in {"tv", "television"}:
                            w_horiz = float(max(world_aabb_e[0], world_aabb_e[1]))
                            w_h = float(world_aabb_e[2])
                            if w_h > 1.35 * max(w_horiz, 1e-4):
                                reasons.append(f"tv_inverted_aspect(W={w_horiz:.2f}m,H={w_h:.2f}m)")
                        if cat_l not in FLAT_ALLOWED_CATEGORIES and len(wm_chk.vertices) >= 30:
                            vc_chk = np.asarray(wm_chk.vertices, dtype=np.float64)
                            vc_chk = vc_chk - vc_chk.mean(axis=0, keepdims=True)
                            if len(vc_chk) > 4000:
                                vc_chk = vc_chk[np.linspace(0, len(vc_chk) - 1, 4000, dtype=int)]
                            sv_chk = np.linalg.svd(vc_chk, compute_uv=False)
                            pca_flat = float(sv_chk[2] / max(sv_chk[0], 1e-8))
                            if pca_flat < 0.075 and not (iou >= 0.75 and dt <= 0.08):
                                reasons.append(f"flat_plane_hallucination(pca={pca_flat:.3f})")
                except Exception:
                    pass
            if (
                not amodal_used
                and not is_scaffold
                and cat_l not in {"desk", "dining table", "coffee table", "table", "glass table"}
                and exts[1] > max_height_stretch * max(float(s2_ext[2]), 0.12)
            ):
                reasons.append(f"height_stretch({exts[1]:.2f}m vs s2_z={s2_ext[2]:.2f}m)")

            eff_dt_score = dt_xy if is_scaffold else (amodal_dt if amodal_used else dt)
            evaluated.append(
                {
                    "instance_id": iid,
                    "category": cat,
                    "passed": len(reasons) == 0,
                    "reject_reasons": reasons,
                    "mv_iou": round(iou, 4),
                    "raw_mv_iou": round(float(d.get("raw_multiview_mask_iou", iou)), 4),
                    "amodal_prior_used": amodal_used,
                    "scaffold_completed": is_scaffold,
                    "stage2_chamfer_med_mm": round(float(s2_chamf_mm), 2) if s2_chamf_mm is not None else None,
                    "stage2_inlier_ratio_10cm": round(float(s2_inlier_10cm), 3) if s2_inlier_10cm is not None else None,
                    "siglip_margin": round(margin, 2),
                    "siglip_pos_prob": round(pos_prob, 3),
                    "siglip_neg_prob": round(neg_prob, 3),
                    "area_px": area,
                    "box_wh": [bw, bh],
                    "dt_from_s2_m": round(dt, 3),
                    "amodal_center_drift_m": round(amodal_dt, 3) if amodal_used else None,
                    "extents_m": [round(x, 3) for x in exts],
                    "center_w_m": t_s4.tolist(),
                    "world_aabb_center_m": [round(float(x), 4) for x in world_aabb_c],
                    "world_aabb_extent_m": [round(float(x), 4) for x in world_aabb_e],
                    "s2_extents_m": [round(float(x), 3) for x in s2_ext],
                    "quality_score": round(
                        iou + 0.03 * min(margin, 12.0) - 0.5 * eff_dt_score + (0.15 if (amodal_used or is_scaffold) else 0.0),
                        4,
                    ),
                }
            )
    finally:
        del model, proc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # Gate 5: 3D Cross-Object Duplicate / Containment NMS among passed objects (true world-space AABBs)
    support_hosts = {
        "sofa", "couch", "bed", "chair", "dining chair", "armchair", "office chair",
        "cabinet", "countertop", "table", "dining table", "desk", "coffee table",
        "shelf", "bookshelf", "tv stand",
    }
    support_items = {
        "pillow", "cushion", "blanket", "throw", "towel", "ottoman", "footstool",
        "bag", "backpack", "jacket", "coat",
        "sink", "stove", "cooktop", "microwave", "toaster", "dish rack", "kettle",
        "bottle", "cup", "mug", "lamp", "tv", "television", "monitor", "computer monitor",
        "laptop", "keyboard", "book", "vase", "clock", "tray", "box", "food box",
        "storage box", "speaker", "power strip", "tissue box", "printer", "potted plant",
        "network switch",
    }
    passed_list = [r for r in evaluated if r["passed"]]
    passed_list.sort(key=lambda r: -r["quality_score"])
    kept_boxes: list[dict[str, Any]] = []
    for r in passed_list:
        c1 = np.asarray(r.get("world_aabb_center_m", r["center_w_m"]), dtype=np.float64)
        e1 = np.asarray(r.get("world_aabb_extent_m", r["extents_m"]), dtype=np.float64)
        v1 = float(np.prod(e1))
        cat1 = r["category"].strip().lower()
        dup_of = None
        for prev in kept_boxes:
            c2 = np.asarray(prev.get("world_aabb_center_m", prev["center_w_m"]), dtype=np.float64)
            e2 = np.asarray(prev.get("world_aabb_extent_m", prev["extents_m"]), dtype=np.float64)
            v2 = float(np.prod(e2))
            cat2 = prev["category"].strip().lower()
            ov = _aabb_overlap_ratio(c1, e1, c2, e2)
            same_cat = cat1 == cat2
            is_support_pair = (cat1 in support_items and cat2 in support_hosts) or (cat2 in support_items and cat1 in support_hosts)
            similar_vol = (v1 <= 1.8 * max(v2, 1e-6)) and (v2 <= 1.8 * max(v1, 1e-6))
            if (
                (same_cat and ov > 0.45)
                or (ov > 0.72 and v1 < 0.5 * v2 and not is_support_pair)
                or (ov > 0.85 and similar_vol and not is_support_pair)
            ):
                dup_of = f"{prev['instance_id']}(ov={ov:.2f})"
                break
        if dup_of is not None:
            r["passed"] = False
            r["reject_reasons"].append(f"3d_duplicate_of_{dup_of}")
        else:
            kept_boxes.append(r)

    accepted = sorted([r for r in evaluated if r["passed"]], key=lambda r: r["instance_id"])
    rejected = sorted([r for r in evaluated if not r["passed"]], key=lambda r: r["instance_id"])

    report = {
        "total_candidates": len(evaluated),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted_ids": [r["instance_id"] for r in accepted],
        "accepted": accepted,
        "rejected": rejected,
    }
    out_json = stage4_dir / "qa_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _merge_gen_metadata(meshes_dir: Path) -> dict[str, dict[str, Any]]:
    """Merge per-shard mesh generator provenance files into `meshes_dir/gen_metadata.json`."""
    merged_p = meshes_dir / "gen_metadata.json"
    merged: dict[str, dict[str, Any]] = {}
    shard_files = sorted(meshes_dir.glob("_gen_metadata_shard_*.json"))
    for sp in shard_files:
        try:
            merged.update(json.loads(sp.read_text(encoding="utf-8")))
        except Exception:
            pass
    # Overlay existing gen_metadata.json on top so promoted fallback records are never clobbered
    if merged_p.is_file():
        try:
            existing = json.loads(merged_p.read_text(encoding="utf-8"))
            for k, v in existing.items():
                if k not in merged or bool((v or {}).get("fallback_promoted", False)):
                    merged[k] = v
        except Exception:
            pass
    if merged:
        merged_p.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        for sp in shard_files:
            try:
                sp.unlink()
            except OSError:
                pass
    return merged


def select_hybrid_a_fallback_ids(
    qa_report: dict[str, Any],
    gen_metadata: dict[str, dict[str, Any]],
    manifest: list[dict[str, Any]],
) -> list[str]:
    """Select QA-rejected objects eligible for Hybrid A automatic TripoSG fallback.

    Only retries objects that:
      - are volumetric (not `planar_wall_art`),
      - passed Gate 1 (SigLIP semantic reality) & Gate 2 (resolution),
      - failed at least one geometric gate (`low_mv_iou`, `3d_drift`, `flat_plane_hallucination`,
        `thin_strip`, `height_stretch`), and
      - were NOT already generated by `TripoSG`.
    """
    planar_ids = {str(m["instance_id"]) for m in manifest if m.get("planar_wall_art", False)}
    geom_prefixes = (
        "low_mv_iou",
        "3d_drift",
        "flat_plane_hallucination",
        "fragmented_mesh",
        "tv_inverted_aspect",
        "thin_strip",
        "height_stretch",
    )
    non_geom_blockers = ("semantic_margin", "low_semantic_prob", "low_res")

    selected: list[str] = []
    for rec in qa_report.get("rejected") or []:
        iid = str(rec.get("instance_id") or "")
        if not iid or iid in planar_ids:
            continue
        reasons = [str(r) for r in (rec.get("reject_reasons") or [])]
        if not reasons:
            continue
        if any(r.startswith(non_geom_blockers) for r in reasons):
            continue
        if not any(r.startswith(geom_prefixes) for r in reasons):
            continue
        gen_name = str((gen_metadata.get(iid) or {}).get("generator") or "").lower()
        if "triposg" in gen_name or "amodal" in gen_name or "scaffold" in gen_name:
            continue
        selected.append(iid)
    return selected


def _evaluate_pose_geometric_gates(
    pose_meta: dict[str, Any],
    s2_obj: dict[str, Any],
    *,
    min_iou: float,
    min_iou_large: float,
    siglip_margin: float = 5.0,
    max_drift_m: float = 0.28,
    max_drift_frac: float = 0.26,
    max_height_stretch: float = 2.6,
) -> tuple[bool, list[str], float]:
    """Evaluate Stage 4 geometric gates (Gates 3 & 4) on a single `pose_result.json` dict."""
    cat = str(pose_meta.get("category") or (s2_obj.get("profile") or {}).get("category") or "").strip()
    cat_l = cat.lower()
    iou = float(pose_meta.get("final_multiview_mask_iou", 0.0))
    per_v = sorted([float(x) for x in (pose_meta.get("per_view_iou") or {}).values()], reverse=True)
    best2_iou = float(np.mean(per_v[:2])) if per_v else iou
    exts = [float(x) for x in pose_meta.get("extents_m", [0.0, 0.0, 0.0])]
    exts_sorted = sorted(exts)
    s2_ext = np.asarray(s2_obj["obb"]["extent"], dtype=np.float64)
    s2_max = float(np.max(s2_ext))
    t_s4 = np.asarray(pose_meta["T_world_obj_m"], dtype=np.float64)[:3, 3]
    t_s2 = np.asarray(s2_obj["obb"]["center"], dtype=np.float64)
    dt = float(np.linalg.norm(t_s4 - t_s2))

    reasons: list[str] = []
    is_scaffold = pose_meta.get("method") == "scaffold_3d_grounded"
    s2_chamf_mm = pose_meta.get("stage2_chamfer_med_mm")
    is_major_furn = cat_l in MAJOR_FURNITURE_CATEGORIES
    iou_req = min_iou_large if (s2_max >= 0.90 or is_major_furn) else min_iou
    if is_scaffold:
        if s2_chamf_mm is not None and float(s2_chamf_mm) > 65.0:
            reasons.append(f"scaffold_3d_chamfer({float(s2_chamf_mm):.1f}mm>65.0mm)")
    elif iou < iou_req and not (
        is_major_furn and siglip_margin >= 5.0 and dt <= 0.15 and best2_iou >= 0.44 and iou >= 0.34
    ):
        reasons.append(f"low_mv_iou({iou:.3f}<{iou_req:.2f})")

    amodal_used = bool(pose_meta.get("amodal_prior_used", False))
    raw_am_dt = pose_meta.get("amodal_center_drift_m")
    amodal_dt = float(raw_am_dt) if raw_am_dt is not None else dt
    s2_inlier_10cm = pose_meta.get("stage2_inlier_ratio_10cm")
    dt_xy = float(np.linalg.norm((t_s4 - t_s2)[:2]))

    eff_max_ext = max(s2_max, float(max(exts)) if exts else 0.0)
    if is_major_furn and siglip_margin >= 4.0 and iou >= 0.45:
        max_dt_allowed = max(0.40, 0.45 * eff_max_ext)
    elif is_major_furn and siglip_margin >= 3.5:
        max_dt_allowed = max(max_drift_m, 0.42 * eff_max_ext)
    else:
        max_dt_allowed = max(max_drift_m, max_drift_frac * eff_max_ext)
    if is_scaffold:
        max_xy_allowed = max(0.45, 0.50 * eff_max_ext)
        if dt_xy > max_xy_allowed:
            reasons.append(f"scaffold_xy_drift({dt_xy:.2f}m>{max_xy_allowed:.2f}m)")
    elif amodal_used:
        if amodal_dt > max(0.35, 0.30 * eff_max_ext):
            reasons.append(f"amodal_3d_drift({amodal_dt:.2f}m)")
        if s2_inlier_10cm is not None and float(s2_inlier_10cm) < 0.40:
            reasons.append(f"amodal_low_s2_inlier({float(s2_inlier_10cm):.2f}<0.40)")
    elif dt > max_dt_allowed:
        reasons.append(f"3d_drift({dt:.2f}m>{max_dt_allowed:.2f}m)")

    if (
        cat_l not in FLAT_ALLOWED_CATEGORIES
        and exts_sorted[0] < 0.035
        and (exts_sorted[2] / max(exts_sorted[0], 1e-4)) > 12.0
    ):
        reasons.append(f"thin_strip({exts_sorted[0]:.3f}m)")

    w_glb_p = Path(str(pose_meta.get("world_mesh_glb") or ""))
    if w_glb_p.is_file():
        try:
            wm = trimesh.load(str(w_glb_p), force="mesh", process=False)
            if isinstance(wm, trimesh.Trimesh) and len(wm.vertices) >= 8:
                if not wm.is_watertight and 0 < len(wm.faces) <= 50000:
                    parts = wm.split(only_watertight=False)
                    n_c = len(parts)
                    max_f = max((len(pt.faces) for pt in parts), default=0)
                    main_r = float(max_f) / max(float(len(wm.faces)), 1.0)
                    if (n_c > 45) or (n_c >= 8 and main_r < 0.50):
                        reasons.append(f"fragmented_mesh(comps={n_c},main={main_r:.2f})")
                if cat_l in {"tv", "television"}:
                    b0, b1 = wm.bounds
                    we = np.maximum(b1 - b0, 0.02)
                    if float(we[2]) > 1.35 * max(float(we[0]), float(we[1]), 1e-4):
                        reasons.append(f"tv_inverted_aspect(W={max(float(we[0]), float(we[1])):.2f}m,H={float(we[2]):.2f}m)")
                if cat_l not in FLAT_ALLOWED_CATEGORIES and len(wm.vertices) >= 30:
                    vc = np.asarray(wm.vertices, dtype=np.float64)
                    vc = vc - vc.mean(axis=0, keepdims=True)
                    if len(vc) > 4000:
                        vc = vc[np.linspace(0, len(vc) - 1, 4000, dtype=int)]
                    sv = np.linalg.svd(vc, compute_uv=False)
                    pca_flat = float(sv[2] / max(sv[0], 1e-8))
                    if pca_flat < 0.075 and not (iou >= 0.75 and dt <= 0.08):
                        reasons.append(f"flat_plane_hallucination(pca={pca_flat:.3f})")
        except Exception:
            pass

    if (
        not amodal_used
        and not is_scaffold
        and cat_l not in {"desk", "dining table", "coffee table", "table", "glass table"}
        and exts[1] > max_height_stretch * max(float(s2_ext[2]), 0.12)
    ):
        reasons.append(f"height_stretch({exts[1]:.2f}m)")

    return (len(reasons) == 0), reasons, iou


def _promote_triposg_fallback(
    iid: str,
    fb_meshes_dir: Path,
    fb_loc_dir: Path,
    meshes_dir: Path,
    loc_dir: Path,
    gen_meta: dict[str, dict[str, Any]],
    fb_gen_meta: dict[str, dict[str, Any]],
    *,
    pass1_iou: float,
    fb_iou: float,
) -> None:
    """Promote a winning TripoSG fallback mesh & localization into the primary Stage 4 directories."""
    src_glb = fb_meshes_dir / f"{iid}.glb"
    dst_glb = meshes_dir / f"{iid}.glb"
    if src_glb.is_file():
        shutil.copy2(src_glb, dst_glb)

    src_loc = fb_loc_dir / iid
    dst_loc = loc_dir / iid
    if dst_loc.exists():
        shutil.rmtree(dst_loc)
    shutil.copytree(src_loc, dst_loc)

    # Rewrite file paths inside promoted pose_result.json to point at primary `loc_dir/iid`
    pose_p = dst_loc / "pose_result.json"
    if pose_p.is_file():
        pm = json.loads(pose_p.read_text(encoding="utf-8"))
        pm["input_mesh"] = str(dst_glb.resolve())
        for key in ("canonical_mesh_glb", "world_mesh_glb", "verify_sheet_jpg"):
            old_v = pm.get(key)
            if old_v:
                cand = dst_loc / Path(str(old_v)).name
                if cand.is_file():
                    pm[key] = str(cand.resolve())
        pm["fallback_promoted"] = True
        pm["pass1_mv_iou"] = round(float(pass1_iou), 4)
        pose_p.write_text(json.dumps(pm, indent=2), encoding="utf-8")

    rec = dict(fb_gen_meta.get(iid) or {})
    rec["instance_id"] = iid
    rec["generator"] = "TripoSG(fallback)"
    rec["fallback_promoted"] = True
    rec["pass1_generator"] = str((gen_meta.get(iid) or {}).get("generator") or "Hunyuan3D-Omni(bbox)")
    rec["pass1_mv_iou"] = round(float(pass1_iou), 4)
    rec["fallback_mv_iou"] = round(float(fb_iou), 4)
    gen_meta[iid] = rec


def export_stage4_qa_scene_map(
    stage2_map_dir: Path,
    stage4_dir: Path,
    *,
    qa_report_path: Path | None = None,
    min_iou: float = 0.35,
    bake_hd_uv: bool = True,
    object_texture_mode: str = "solid",
    hd_max_views: int = 6,
    hd_tile_size: int = 448,
    jpeg_quality: int = 93,
    default_generator_name: str = "Hunyuan3D-Omni(bbox)",
    enable_prototype_instancing: bool = False,
    dinov3_dir: Path | None = None,
    device: str = "cuda",
    floor_z_m: float | None = None,
    vlm_api_base: str = "",
    vlm_api_model: str = "",
) -> SceneMap:
    """Export QA-verified complete 360° objects with crisp per-object HD UV textures into `stage4_dir/scene_map`."""
    repo_root = Path(__file__).resolve().parents[3]
    qa_p = qa_report_path or (stage4_dir / "qa_report.json")
    qa_allowed_ids: set[str] | None = None
    if qa_p.is_file():
        qa_allowed_ids = set(json.loads(qa_p.read_text(encoding="utf-8")).get("accepted_ids", []))

    gen_meta = _merge_gen_metadata(stage4_dir / "generated_meshes")

    out_map = stage4_dir / "scene_map"
    out_map.mkdir(parents=True, exist_ok=True)
    dst_assets = out_map / "assets"
    if not dst_assets.exists() and (stage2_map_dir / "assets").exists():
        shutil.copytree(stage2_map_dir / "assets", dst_assets, symlinks=True)
    (out_map / "assets" / "objects").mkdir(parents=True, exist_ok=True)
    # Sync any pre-Stage-4 Stage 3 thumbnails from Stage 2 assets into Stage 4 assets
    src_thumbs = stage2_map_dir / "assets" / "thumbs"
    if src_thumbs.is_dir():
        dst_thumbs = out_map / "assets" / "thumbs"
        dst_thumbs.mkdir(parents=True, exist_ok=True)
        for tp in src_thumbs.glob("*.jpg"):
            shutil.copy2(tp, dst_thumbs / tp.name)

    scene_map = SceneMap.load(stage2_map_dir)
    loc_root = stage4_dir / "localized"
    in_root = stage4_dir / "inputs"

    # Pre-filter eligible objects so we can adapt HD tile budget cleanly for huge whole-floor scenes
    export_candidates: list[tuple[Any, dict[str, Any], Path, Path]] = []
    for obj in scene_map.objects:
        if qa_allowed_ids is not None and obj.instance_id not in qa_allowed_ids:
            continue
        pose_json = loc_root / obj.instance_id / "pose_result.json"
        if not pose_json.is_file():
            continue
        meta = json.loads(pose_json.read_text(encoding="utf-8"))
        iou = float(meta.get("final_multiview_mask_iou", 0.0))
        is_scaffold = meta.get("method") == "scaffold_3d_grounded"
        scaffold_ok = is_scaffold and float(meta.get("stage2_chamfer_med_mm", 999.0)) <= 65.0
        canon_glb = Path(meta["canonical_mesh_glb"])
        world_glb = Path(meta["world_mesh_glb"])
        if (iou < min_iou and not scaffold_ok) or not canon_glb.is_file() or not world_glb.is_file():
            continue
        export_candidates.append((obj, meta, canon_glb, world_glb))

    n_exp = len(export_candidates)
    # Keep full 448px native UV tiles up to 80 objects; scale gently on 100-500 object floors so WebGL stays smooth
    if n_exp > 180:
        eff_tile = min(int(hd_tile_size), 288)
        eff_views = min(int(hd_max_views), 4)
        eff_jpg_q = min(int(jpeg_quality), 86)
    elif n_exp > 80:
        eff_tile = min(int(hd_tile_size), 352)
        eff_views = min(int(hd_max_views), 5)
        eff_jpg_q = min(int(jpeg_quality), 89)
    else:
        eff_tile = int(hd_tile_size)
        eff_views = int(hd_max_views)
        eff_jpg_q = int(jpeg_quality)

    def _export_one(item: tuple[Any, dict[str, Any], Path, Path]) -> tuple[Any, bool]:
        obj, meta, canon_glb, world_glb = item
        iou = float(meta.get("final_multiview_mask_iou", 0.0))
        rel_world = f"assets/objects/{obj.instance_id}_stage4_world.glb"
        rel_canon = f"assets/objects/{obj.instance_id}_stage4_canonical.glb"
        dst_world = out_map / rel_world
        shutil.copy2(canon_glb, out_map / rel_canon)

        T_wo_m = np.asarray(meta["T_world_obj_m"], dtype=np.float64)
        mesh_w = trimesh.load(str(world_glb), force="mesh", process=False)

        uv_baked = False
        solid_rgb: tuple[int, int, int] | None = None
        is_scaffold = meta.get("method") == "scaffold_3d_grounded"
        bundle_p = in_root / obj.instance_id / "views_bundle.json"
        tex_mode = str(object_texture_mode or ("hd_uv" if bake_hd_uv else "solid")).strip().lower()
        if tex_mode == "solid" and isinstance(mesh_w, trimesh.Trimesh) and len(mesh_w.faces) > 0:
            try:
                solid_mesh, solid_rgb = bake_object_solid_color_mesh(
                    mesh_w,
                    bundle_p if bundle_p.is_file() else None,
                    max_views=eff_views,
                    repo_root=repo_root,
                )
                solid_mesh.export(str(dst_world))
            except Exception as exc:
                print(
                    f"[stage4_export] Warning: solid-color bake failed for {obj.instance_id}, copying raw mesh: {exc}",
                    flush=True,
                )
                shutil.copy2(world_glb, dst_world)
        elif bake_hd_uv and bundle_p.is_file() and isinstance(mesh_w, trimesh.Trimesh) and len(mesh_w.faces) > 0:
            try:
                if is_scaffold:
                    y_frac_f = None
                    metal_mask_f = None
                    parts_npz = meta.get("scaffold_parts_npz")
                    if parts_npz and Path(str(parts_npz)).is_file():
                        npz = np.load(str(parts_npz))
                        if "local_y_frac_face" in npz and len(npz["local_y_frac_face"]) == len(mesh_w.faces):
                            y_frac_f = npz["local_y_frac_face"]
                        if "extra_metal_face_mask" in npz and len(npz["extra_metal_face_mask"]) == len(mesh_w.faces):
                            metal_mask_f = npz["extra_metal_face_mask"].astype(bool)
                    hd_mesh = bake_scaffold_furniture_hd_uv(
                        mesh_w,
                        bundle_p,
                        role=str(meta.get("scaffold_role") or "dining_chair"),
                        local_y_frac_face=y_frac_f,
                        extra_metal_face_mask=metal_mask_f,
                        max_views=eff_views,
                        tile_size=eff_tile,
                        material_name=f"hd_{obj.instance_id}",
                        repo_root=repo_root,
                    )
                else:
                    hd_mesh = bake_object_hd_uv_mesh(
                        mesh_w,
                        bundle_p,
                        max_views=eff_views,
                        tile_size=eff_tile,
                        material_name=f"hd_{obj.instance_id}",
                        repo_root=repo_root,
                    )
                hd_mesh.export(str(dst_world))
                compress_glb_images_to_jpeg(dst_world, quality=eff_jpg_q)
                uv_baked = True
            except Exception as exc:
                print(
                    f"[stage4_export] Warning: HD UV bake failed for {obj.instance_id}, keeping vertex colors: {exc}",
                    flush=True,
                )
                shutil.copy2(world_glb, dst_world)
        else:
            shutil.copy2(world_glb, dst_world)

        if meta.get("method") == "planar_wall_plaque":
            gen_tag = "planar_wall_plaque"
        else:
            gen_tag = str((gen_meta.get(obj.instance_id) or {}).get("generator") or default_generator_name)

        obj.mesh_path = rel_world
        obj.obb = _obb_from_world_mesh(mesh_w, T_wo_m)
        obj.extra = dict(obj.extra or {})
        obj.extra.update(
            {
                "is_complete_mesh": True,
                "hd_uv_textured": uv_baked,
                "solid_color_shaded": solid_rgb is not None,
                "solid_color_rgb": list(solid_rgb) if solid_rgb is not None else None,
                "canonical_mesh_path": rel_canon,
                "T_world_obj_m": meta["T_world_obj_m"],
                "stage4_mv_mask_iou": round(iou, 4),
                "stage4_raw_mv_mask_iou": round(float(meta.get("raw_multiview_mask_iou", iou)), 4),
                "stage4_metric6d_score": round(float(meta.get("metric6d_pass2_score", 0.0)), 3),
                "stage4_generator": gen_tag,
                "stage4_localizer": "Stage2-3D-Grounded" if is_scaffold else "Metric6D-Omni-HPlus-Soup",
                "amodal_completed": bool(meta.get("amodal_prior_used", False) or is_scaffold),
                "scaffold_completed": is_scaffold,
                "scaffold_role": meta.get("scaffold_role"),
                "stage2_chamfer_med_mm": meta.get("stage2_chamfer_med_mm"),
                "stage2_inlier_ratio_10cm": meta.get("stage2_inlier_ratio_10cm"),
                "num_mesh_faces": int(len(mesh_w.faces)),
            }
        )
        exts = meta.get("extents_m", [0.0, 0.0, 0.0])
        if not bool(obj.extra.get("stage3_profiled")):
            if is_scaffold:
                chamf = float(meta.get("stage2_chamfer_med_mm", 0.0))
                obj.profile.description = (
                    f"Stage 4 scaffold-completed 3D mesh ({gen_tag} + 3D Grounded Align, "
                    f"S2 Chamfer={chamf:.1f}mm, size={exts[0]:.2f}x{exts[1]:.2f}x{exts[2]:.2f}m)."
                )
            else:
                obj.profile.description = (
                    f"Stage 4 complete 3D mesh ({gen_tag} + Metric6D, MV IoU={iou:.3f}, "
                    f"size={exts[0]:.2f}x{exts[1]:.2f}x{exts[2]:.2f}m)."
                )
        return obj, uv_baked

    kept_objects = []
    hd_baked_count = 0
    if n_exp <= 4:
        for cand in export_candidates:
            o_out, baked = _export_one(cand)
            kept_objects.append(o_out)
            if baked:
                hd_baked_count += 1
    else:
        max_w = min(8, max(2, (os.cpu_count() or 4) // 2), n_exp)
        results_by_idx: dict[int, tuple[Any, bool]] = {}
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = {pool.submit(_export_one, cand): idx for idx, cand in enumerate(export_candidates)}
            for fut in as_completed(futs):
                idx = futs[fut]
                results_by_idx[idx] = fut.result()
        for idx in range(n_exp):
            o_out, baked = results_by_idx[idx]
            kept_objects.append(o_out)
            if baked:
                hd_baked_count += 1

    gen_counts: dict[str, int] = {}
    for o in kept_objects:
        g = str((o.extra or {}).get("stage4_generator") or default_generator_name)
        gen_counts[g] = gen_counts.get(g, 0) + 1

    scene_map.objects = kept_objects
    scene_map.metadata = dict(scene_map.metadata or {})
    scene_map.metadata["stage"] = "stage4_qa_verified_complete_meshes"
    scene_map.metadata["stage4_verified_count"] = len(kept_objects)
    scene_map.metadata["stage4_hd_uv_count"] = hd_baked_count
    scene_map.metadata["stage4_generator_counts"] = gen_counts

    # Optional same-model furniture prototype discovery & shared canonical HD UV instancing
    n_proto_clusters = 0
    if enable_prototype_instancing and dinov3_dir is not None and len(scene_map.objects) >= 2:
        d_path = dinov3_dir if dinov3_dir.is_absolute() else (repo_root / dinov3_dir)
        if d_path.is_dir():
            try:
                clusters = apply_shared_prototype_instancing(
                    scene_map,
                    out_map,
                    in_root,
                    dinov3_dir=d_path,
                    device=device,
                    floor_z_m=floor_z_m,
                    vlm_api_base=vlm_api_base,
                    vlm_api_model=vlm_api_model,
                    jpeg_quality=eff_jpg_q,
                    tile_size=eff_tile,
                    object_texture_mode=object_texture_mode,
                    repo_root=repo_root,
                )
                n_proto_clusters = len(clusters)
            except Exception as exc:
                print(f"[stage4_export] Warning: shared prototype instancing skipped: {exc}", flush=True)
    scene_map.metadata["stage4_shared_prototype_clusters"] = n_proto_clusters
    scene_map.save(out_map)
    return SceneMap.load(out_map)


def _run_subprocess_streaming(
    cmd: list[str],
    *,
    cwd: Path,
    log_prefix: str,
    env: dict[str, str] | None = None,
    idle_timeout_s: int | None = 1800,
) -> int:
    """Stream subprocess output with an idle-hang watchdog (no hard wall-clock cap on healthy large scenes)."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    last_activity = time.perf_counter()

    while True:
        if idle_timeout_s is not None and idle_timeout_s > 0:
            ready, _, _ = select.select([fd], [], [], 5.0)
            if not ready:
                if proc.poll() is not None:
                    break
                if time.perf_counter() - last_activity > idle_timeout_s:
                    print(
                        f"[{log_prefix}] Terminating stalled subprocess (no output for {idle_timeout_s}s).",
                        flush=True,
                    )
                    proc.terminate()
                    break
                continue
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            continue
        last_activity = time.perf_counter()
        print(f"[{log_prefix}] {line.rstrip()}", flush=True)
    return proc.wait()


def _run_sharded_subprocesses(
    base_cmd: list[str],
    *,
    cwd: Path,
    log_prefix: str,
    gpu_tokens: list[str],
    n_items: int,
    idle_timeout_s: int | None = 1800,
) -> list[int]:
    """Run `--shard-idx i --num-shards K` workers in parallel across all visible GPUs."""
    num_shards = min(len(gpu_tokens), max(1, int(n_items))) if gpu_tokens else 1
    if num_shards <= 1:
        rc = _run_subprocess_streaming(
            [*base_cmd, "--shard-idx", "0", "--num-shards", "1"],
            cwd=cwd,
            log_prefix=log_prefix,
            idle_timeout_s=idle_timeout_s,
        )
        return [rc]

    results = [0] * num_shards
    threads: list[threading.Thread] = []

    def _run_one(s_idx: int) -> None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_tokens[s_idx]
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [*base_cmd, "--shard-idx", str(s_idx), "--num-shards", str(num_shards)]
        results[s_idx] = _run_subprocess_streaming(
            cmd,
            cwd=cwd,
            log_prefix=f"{log_prefix}:gpu{gpu_tokens[s_idx]}",
            env=env,
            idle_timeout_s=idle_timeout_s,
        )

    for s_idx in range(num_shards):
        t = threading.Thread(target=_run_one, args=(s_idx,), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    return results


def run_stage4_from_manifest(
    stage2_dir: Path,
    stage4_dir: Path,
    manifest_path: Path,
    *,
    stage4_backend: str = "hybrid_a",
    omni_model_dir: Path = Path("playground/Pretrained/Hunyuan3D-Omni"),
    triposg_model_dir: Path = Path("playground/Pretrained/TripoSG"),
    hunyuan_model_dir: Path = Path("playground/Pretrained/Hunyuan3D-2.1"),
    siglip_dir: Path = Path("playground/Pretrained/siglip2-so400m-patch16-naflex"),
    dinov3_dir: Path = Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m"),
    threept_python: str | Path | None = None,
    device: str = "cuda",
    min_area_px: int = 1200,
    hunyuan_steps: int = 30,
    hunyuan_octree_res: int = 256,
    hunyuan_target_faces: int = 25000,
    triposg_steps: int = 50,
    enable_triposg_fallback: bool = True,
    enable_furniture_scaffold: bool = True,
    enable_prototype_instancing: bool = True,
    floor_z_m: float | None = None,
    vlm_api_base: str = "",
    vlm_api_model: str = "",
    metric6d_max_views: int = 7,
    qa_min_iou: float = 0.48,
    qa_min_iou_large: float = 0.38,
    qa_min_siglip_margin: float = 1.2,
    bake_hd_uv: bool = True,
    object_texture_mode: str = "solid",
    hd_max_views: int = 6,
    hd_tile_size: int = 448,
    allow_multigpu: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> tuple[SceneMap, dict[str, Any]]:
    """Run Stage 4b-4e starting from an existing `manifest.json`:
    Planar plaques -> Hybrid A (Hunyuan3D-Omni bbox + TripoSG) -> Metric6D ->
    SigLIP 2 5-Gate QA -> Hybrid A Automatic TripoSG Fallback -> Final QA -> HD UV Export.
    """
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[3]
    stage4_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = stage4_dir / "generated_meshes"
    loc_dir = stage4_dir / "localized"

    omni_dir = omni_model_dir if omni_model_dir.is_absolute() else (repo_root / omni_model_dir)
    tripo_dir = triposg_model_dir if triposg_model_dir.is_absolute() else (repo_root / triposg_model_dir)
    hy3d_dir = hunyuan_model_dir if hunyuan_model_dir.is_absolute() else (repo_root / hunyuan_model_dir)

    if stage4_backend == "hybrid_a":
        if not omni_dir.is_dir() and not tripo_dir.is_dir() and not hy3d_dir.is_dir():
            raise FileNotFoundError(
                f"No Stage 4 generator weights found (omni={omni_dir}, triposg={tripo_dir}, hy21={hy3d_dir})"
            )
    elif stage4_backend == "omni_bbox" and not omni_dir.is_dir():
        raise FileNotFoundError(f"Hunyuan3D-Omni weights not found at {omni_dir}")
    elif stage4_backend == "triposg" and not tripo_dir.is_dir():
        raise FileNotFoundError(f"TripoSG weights not found at {tripo_dir}")
    elif stage4_backend == "hunyuan21" and not hy3d_dir.is_dir():
        raise FileNotFoundError(f"Hunyuan3D-2.1 weights not found at {hy3d_dir}")

    m6d_python = discover_threept_python(threept_python, repo_root=repo_root)
    m6d_ckpt = repo_root.parent / "3pt" / "result" / "metric6d_omni_hplus_export" / "Metric6D-Omni-HPlus-Soup.pt"
    if m6d_python is None or not m6d_ckpt.is_file():
        raise FileNotFoundError(
            f"Metric6D environment or checkpoint unavailable (python={m6d_python}, ckpt={m6d_ckpt})"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get("objects", [])
    if not manifest:
        empty_map = export_stage4_qa_scene_map(stage2_map_dir=stage2_dir, stage4_dir=stage4_dir, bake_hd_uv=False)
        return empty_map, {
            "backend": stage4_backend,
            "attempted": 0,
            "generated": 0,
            "localized": 0,
            "fallback_attempted": 0,
            "fallback_promoted": 0,
            "qa_accepted": 0,
            "qa_rejected": 0,
            "exported_objects": 0,
            "hd_uv_baked": 0,
            "mean_iou": 0.0,
            "generator_counts": {},
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    # 4a-planar. Direct wall-pinned planar plaque reconstruction for flat wall art/posters/signs
    n_planar = reconstruct_planar_wall_objects(manifest_path, stage4_dir)
    if n_planar > 0:
        print(
            f"[stage4_pipeline] Reconstructed {n_planar} planar wall-mounted plaques directly (no 3D gen drift).",
            flush=True,
        )

    # 4b. Pass-1 360° watertight mesh generation (default: Hybrid A = Hunyuan3D-Omni bbox + TripoSG)
    n_vol = sum(1 for m in manifest if not m.get("planar_wall_art", False))
    gpu_tokens = resolve_visible_gpu_tokens(device) if allow_multigpu else []
    n_shards_gen = min(len(gpu_tokens), max(1, n_vol)) if gpu_tokens else 1
    backend_disp = (
        "Hybrid-A (Hunyuan3D-Omni bbox + TripoSG)"
        if stage4_backend == "hybrid_a"
        else stage4_backend
    )
    if progress_cb:
        gpu_note = f"（{n_shards_gen} 卡并行分片）" if n_shards_gen > 1 else ""
        progress_cb(
            "stage4_gen3d",
            40,
            f"Stage 4b：{backend_disp} 正在为 {n_vol} 个立体物体生成 360° 完整水密 3D 精模{gpu_note}（另有 {n_planar} 个墙面平面标识直接拟合）...",
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    gen_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "stage4_batch_gen_meshes.py"),
        "--manifest", str(manifest_path),
        "--out-dir", str(meshes_dir),
        "--backend", str(stage4_backend),
        "--omni-model-dir", str(omni_dir),
        "--triposg-model-dir", str(tripo_dir),
        "--model-dir", str(hy3d_dir),
        "--steps", str(hunyuan_steps),
        "--octree-res", str(hunyuan_octree_res),
        "--triposg-steps", str(triposg_steps),
        "--target-faces", str(hunyuan_target_faces),
    ]
    gen_rcs = _run_sharded_subprocesses(
        gen_cmd,
        cwd=repo_root,
        log_prefix=f"gen3d:{stage4_backend}",
        gpu_tokens=gpu_tokens,
        n_items=n_vol,
    )
    gen_meta = _merge_gen_metadata(meshes_dir)
    generated_glbs = list(meshes_dir.glob("*.glb"))
    if any(rc != 0 for rc in gen_rcs) and not generated_glbs and n_planar == 0:
        raise RuntimeError(f"Stage 4 mesh generation failed (backend={stage4_backend}, rcs={gen_rcs})")

    # 4c-scaffold. Metric6D-free 3D grounded alignment for scaffold-completed furniture
    n_scaffold_aligned = 0
    if enable_furniture_scaffold:
        n_scaffold_aligned = align_all_scaffold_furniture(manifest_path, stage4_dir)
        if n_scaffold_aligned > 0:
            print(
                f"[stage4_pipeline] Ground-aligned {n_scaffold_aligned} scaffold-completed furniture objects "
                f"directly to Stage 2 3D geometry (Metric6D-free).",
                flush=True,
            )

    # 4c. Metric6D-Omni-HPlus-Soup 6DoF pose + metric scale localization (auto multi-GPU sharded)
    pending_m6d_glbs = [g for g in generated_glbs if not (loc_dir / g.stem / "pose_result.json").is_file()]
    if pending_m6d_glbs:
        n_shards_loc = min(len(gpu_tokens), max(1, len(pending_m6d_glbs))) if gpu_tokens else 1
        if progress_cb:
            gpu_note_l = f"（{n_shards_loc} 卡并行分片）" if n_shards_loc > 1 else ""
            progress_cb(
                "stage4_metric6d",
                52,
                f"Stage 4c：Metric6D 正在对 {len(pending_m6d_glbs)} 个精模执行多视角 6DoF 位姿与公制尺度校准{gpu_note_l}...",
            )
        loc_cmd = [
            str(m6d_python),
            str(repo_root / "scripts" / "stage4_batch_localize_metric6d.py"),
            "--manifest", str(manifest_path),
            "--meshes-dir", str(meshes_dir),
            "--out-root", str(loc_dir),
            "--ckpt", str(m6d_ckpt),
            "--max-views", str(metric6d_max_views),
        ]
        _run_sharded_subprocesses(
            loc_cmd,
            cwd=repo_root,
            log_prefix="metric6d",
            gpu_tokens=gpu_tokens,
            n_items=len(pending_m6d_glbs),
        )

    # 4d. SigLIP 2 5-Gate Automated QA Verification (Pass 1)
    if progress_cb:
        progress_cb("stage4_qa", 60, "Stage 4d：正在运行 SigLIP 2 五门控自动 QA 质检与 3D 去重...")
    qa_report = run_stage4_qa_verify(
        stage2_map_dir=stage2_dir,
        stage4_dir=stage4_dir,
        siglip_dir=siglip_dir,
        device=device,
        min_siglip_margin=qa_min_siglip_margin,
        min_area_px=max(min_area_px, 1800),
        min_bbox_side_px=34,
        min_iou=qa_min_iou,
        min_iou_large=qa_min_iou_large,
    )

    # 4d-fallback. Hybrid A Automatic TripoSG Fallback for Omni-BBox geometric QA failures
    fallback_attempted = 0
    fallback_promoted = 0
    if stage4_backend == "hybrid_a" and enable_triposg_fallback and tripo_dir.is_dir():
        fb_ids = select_hybrid_a_fallback_ids(qa_report, gen_meta, manifest)
        fallback_attempted = len(fb_ids)
        if fb_ids:
            print(
                f"[stage4_pipeline] Hybrid A fallback: {len(fb_ids)} Omni-BBox geometric QA failures -> TripoSG: {fb_ids}",
                flush=True,
            )
            if progress_cb:
                progress_cb(
                    "stage4_fallback",
                    63,
                    f"Stage 4d-回退：对 {len(fb_ids)} 个未过几何门控的物体自动切换 TripoSG 精修与重定位...",
                )
            fb_root = stage4_dir / "fallback_triposg"
            fb_meshes_dir = fb_root / "generated_meshes"
            fb_loc_dir = fb_root / "localized"
            fb_root.mkdir(parents=True, exist_ok=True)

            fb_id_set = set(fb_ids)
            fb_manifest_objs = [m for m in manifest if str(m["instance_id"]) in fb_id_set]
            fb_manifest_p = fb_root / "manifest.json"
            fb_manifest_p.write_text(json.dumps({"objects": fb_manifest_objs}, indent=2), encoding="utf-8")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

            fb_gen_cmd = [
                sys.executable,
                str(repo_root / "scripts" / "stage4_batch_gen_meshes.py"),
                "--manifest", str(fb_manifest_p),
                "--out-dir", str(fb_meshes_dir),
                "--backend", "triposg",
                "--triposg-model-dir", str(tripo_dir),
                "--triposg-steps", str(triposg_steps),
                "--target-faces", str(hunyuan_target_faces),
                "--generator-label", "TripoSG(fallback)",
            ]
            _run_sharded_subprocesses(
                fb_gen_cmd,
                cwd=repo_root,
                log_prefix="gen3d:triposg_fallback",
                gpu_tokens=gpu_tokens,
                n_items=len(fb_manifest_objs),
            )
            fb_gen_meta = _merge_gen_metadata(fb_meshes_dir)

            fb_glbs = list(fb_meshes_dir.glob("*.glb"))
            if fb_glbs:
                fb_loc_cmd = [
                    str(m6d_python),
                    str(repo_root / "scripts" / "stage4_batch_localize_metric6d.py"),
                    "--manifest", str(fb_manifest_p),
                    "--meshes-dir", str(fb_meshes_dir),
                    "--out-root", str(fb_loc_dir),
                    "--ckpt", str(m6d_ckpt),
                    "--max-views", str(metric6d_max_views),
                ]
                _run_sharded_subprocesses(
                    fb_loc_cmd,
                    cwd=repo_root,
                    log_prefix="metric6d:fallback",
                    gpu_tokens=gpu_tokens,
                    n_items=len(fb_glbs),
                )

                # Compare Pass 1 vs TripoSG fallback on geometric gates + MV IoU
                sg_map = {
                    o["instance_id"]: o
                    for o in json.loads((stage2_dir / "scene_graph.json").read_text(encoding="utf-8"))["objects"]
                }
                rej_by_id = {str(r["instance_id"]): r for r in (qa_report.get("rejected") or [])}
                for iid in fb_ids:
                    fb_pose_p = fb_loc_dir / iid / "pose_result.json"
                    p1_pose_p = loc_dir / iid / "pose_result.json"
                    if not fb_pose_p.is_file() or not p1_pose_p.is_file() or iid not in sg_map:
                        continue
                    p1_meta = json.loads(p1_pose_p.read_text(encoding="utf-8"))
                    fb_meta = json.loads(fb_pose_p.read_text(encoding="utf-8"))
                    margin_i = float((rej_by_id.get(iid) or {}).get("siglip_margin", 5.0))
                    p1_ok, p1_reasons, p1_iou = _evaluate_pose_geometric_gates(
                        p1_meta, sg_map[iid], min_iou=qa_min_iou, min_iou_large=qa_min_iou_large, siglip_margin=margin_i
                    )
                    fb_ok, fb_reasons, fb_iou = _evaluate_pose_geometric_gates(
                        fb_meta, sg_map[iid], min_iou=qa_min_iou, min_iou_large=qa_min_iou_large, siglip_margin=margin_i
                    )
                    promote = (fb_ok and not p1_ok) or (fb_ok == p1_ok and fb_iou > p1_iou + 0.005)
                    print(
                        f"[stage4_fallback] {iid:28s} Omni(ok={p1_ok}, IoU={p1_iou:.3f}) -> "
                        f"TripoSG(ok={fb_ok}, IoU={fb_iou:.3f}) | {'PROMOTED' if promote else 'kept_omni'}",
                        flush=True,
                    )
                    if promote:
                        _promote_triposg_fallback(
                            iid,
                            fb_meshes_dir,
                            fb_loc_dir,
                            meshes_dir,
                            loc_dir,
                            gen_meta,
                            fb_gen_meta,
                            pass1_iou=p1_iou,
                            fb_iou=fb_iou,
                        )
                        fallback_promoted += 1

                if fallback_promoted > 0:
                    (meshes_dir / "gen_metadata.json").write_text(
                        json.dumps(gen_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    qa_report = run_stage4_qa_verify(
                        stage2_map_dir=stage2_dir,
                        stage4_dir=stage4_dir,
                        siglip_dir=siglip_dir,
                        device=device,
                        min_siglip_margin=qa_min_siglip_margin,
                        min_area_px=max(min_area_px, 1800),
                        min_bbox_side_px=34,
                        min_iou=qa_min_iou,
                        min_iou_large=qa_min_iou_large,
                    )

    localized_cnt = len(list(loc_dir.glob("*/pose_result.json")))

    # 4e. Export QA-verified SceneMap + Bake Per-Object HD Native-Res UV Textures
    if progress_cb:
        progress_cb(
            "stage4_hd_uv",
            68,
            f"Stage 4e：为 {qa_report['accepted_count']} 个 QA 通过物体烘焙原生分辨率高清 UV 纹理...",
        )
    default_gen_lbl = {
        "hybrid_a": "Hunyuan3D-Omni(bbox)",
        "omni_bbox": "Hunyuan3D-Omni(bbox)",
        "triposg": "TripoSG",
        "hunyuan21": "Hunyuan3D-2.1",
    }.get(stage4_backend, stage4_backend)

    stage4_map = export_stage4_qa_scene_map(
        stage2_map_dir=stage2_dir,
        stage4_dir=stage4_dir,
        qa_report_path=stage4_dir / "qa_report.json",
        min_iou=min(0.35, qa_min_iou_large),
        bake_hd_uv=bake_hd_uv,
        object_texture_mode=object_texture_mode,
        hd_max_views=hd_max_views,
        hd_tile_size=hd_tile_size,
        default_generator_name=default_gen_lbl,
        enable_prototype_instancing=enable_prototype_instancing,
        dinov3_dir=dinov3_dir,
        device=device,
        floor_z_m=floor_z_m,
        vlm_api_base=vlm_api_base,
        vlm_api_model=vlm_api_model,
    )

    ious = [float((o.extra or {}).get("stage4_mv_mask_iou", 0.0)) for o in stage4_map.objects]
    gen_counts = dict((stage4_map.metadata or {}).get("stage4_generator_counts") or {})
    summary = {
        "backend": stage4_backend,
        "attempted": len(manifest),
        "generated": len(list(meshes_dir.glob("*.glb"))),
        "localized": localized_cnt,
        "scaffold_aligned": n_scaffold_aligned,
        "shared_prototype_clusters": int((stage4_map.metadata or {}).get("stage4_shared_prototype_clusters", 0)),
        "fallback_attempted": fallback_attempted,
        "fallback_promoted": fallback_promoted,
        "qa_accepted": qa_report["accepted_count"],
        "qa_rejected": qa_report["rejected_count"],
        "exported_objects": len(stage4_map.objects),
        "hd_uv_baked": int((stage4_map.metadata or {}).get("stage4_hd_uv_count", 0)),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "generator_counts": gen_counts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[stage4_pipeline] Done ({stage4_backend}): {summary['exported_objects']}/{summary['attempted']} QA-verified "
        f"(fallback {fallback_promoted}/{fallback_attempted}, HD UV={summary['hd_uv_baked']}, "
        f"mean IoU={summary['mean_iou']:.3f}, gens={gen_counts}, {summary['elapsed_s']:.1f}s)",
        flush=True,
    )
    return stage4_map, summary


def run_stage4_pipeline(
    stage2_map: SceneMap,
    stage2_dir: Path,
    dataset: BaseRGBDDataset,
    observations: list[Any],
    stage4_dir: Path,
    *,
    stage4_backend: str = "hybrid_a",
    omni_model_dir: Path = Path("playground/Pretrained/Hunyuan3D-Omni"),
    triposg_model_dir: Path = Path("playground/Pretrained/TripoSG"),
    hunyuan_model_dir: Path = Path("playground/Pretrained/Hunyuan3D-2.1"),
    siglip_dir: Path = Path("playground/Pretrained/siglip2-so400m-patch16-naflex"),
    dinov3_dir: Path = Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m"),
    threept_python: str | Path | None = None,
    device: str = "cuda",
    min_views: int | None = None,
    min_area_px: int = 1200,
    max_objects: int | None = None,
    hunyuan_steps: int = 30,
    hunyuan_octree_res: int = 256,
    hunyuan_target_faces: int = 25000,
    triposg_steps: int = 50,
    enable_triposg_fallback: bool = True,
    enable_furniture_scaffold: bool = True,
    enable_prototype_instancing: bool = True,
    floor_z_m: float | None = None,
    room_pts: np.ndarray | None = None,
    scene_type: str = "indoor",
    vlm_api_base: str = "",
    vlm_api_model: str = "",
    metric6d_max_views: int = 7,
    qa_min_iou: float = 0.48,
    qa_min_iou_large: float = 0.38,
    qa_min_siglip_margin: float = 1.2,
    bake_hd_uv: bool = True,
    object_texture_mode: str = "solid",
    hd_max_views: int = 6,
    hd_tile_size: int = 448,
    allow_multigpu: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> tuple[SceneMap, dict[str, Any]]:
    """Run the full unified Stage 4 pipeline: Extract -> Hybrid A (Omni bbox/scaffold + TripoSG) -> Metric6D -> 5-Gate QA -> HD UV & Prototype Instancing."""
    stage4_dir.mkdir(parents=True, exist_ok=True)
    eff_floor_z = floor_z_m if floor_z_m is not None else estimate_room_floor_z(room_pts)
    eff_floor_plane = fit_room_floor_plane(room_pts, eff_floor_z) if room_pts is not None else None
    if progress_cb:
        progress_cb("stage4_extract", 36, "Stage 4a：提取所有候选物体的重力对齐 RGBA 抠图与多视角数据包...")
    manifest_path = extract_stage4_bundles(
        stage2_map,
        stage2_dir,
        dataset,
        observations,
        stage4_dir,
        min_views=min_views,
        min_area_px=min_area_px,
        max_objects=max_objects,
        floor_z_m=eff_floor_z,
        floor_plane=eff_floor_plane,
        scene_type=scene_type,
        enable_furniture_scaffold=enable_furniture_scaffold,
    )
    return run_stage4_from_manifest(
        stage2_dir=stage2_dir,
        stage4_dir=stage4_dir,
        manifest_path=manifest_path,
        stage4_backend=stage4_backend,
        omni_model_dir=omni_model_dir,
        triposg_model_dir=triposg_model_dir,
        hunyuan_model_dir=hunyuan_model_dir,
        siglip_dir=siglip_dir,
        dinov3_dir=dinov3_dir,
        threept_python=threept_python,
        device=device,
        min_area_px=min_area_px,
        hunyuan_steps=hunyuan_steps,
        hunyuan_octree_res=hunyuan_octree_res,
        hunyuan_target_faces=hunyuan_target_faces,
        triposg_steps=triposg_steps,
        enable_triposg_fallback=enable_triposg_fallback,
        enable_furniture_scaffold=enable_furniture_scaffold,
        enable_prototype_instancing=enable_prototype_instancing,
        floor_z_m=eff_floor_z,
        vlm_api_base=vlm_api_base,
        vlm_api_model=vlm_api_model,
        metric6d_max_views=metric6d_max_views,
        qa_min_iou=qa_min_iou,
        qa_min_iou_large=qa_min_iou_large,
        qa_min_siglip_margin=qa_min_siglip_margin,
        bake_hd_uv=bake_hd_uv,
        object_texture_mode=object_texture_mode,
        hd_max_views=hd_max_views,
        hd_tile_size=hd_tile_size,
        allow_multigpu=allow_multigpu,
        progress_cb=progress_cb,
    )
