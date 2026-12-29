"""Unified Stage 4 Pipeline: Multi-View Bundle Extraction, Hunyuan3D-2.1 360° Generation,
Metric6D 6DoF Localization, SigLIP 2 5-Gate Automated QA, and Per-Object HD UV Texture Baking.

Works identically on ANY `BaseRGBDDataset` (ARKitScenes, TUM RGB-D, or DA3 PhoneRGBDDataset).
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
import torch
import trimesh

from scenedex.datasets.base import BaseRGBDDataset
from scenedex.pipeline.uv_texturing import bake_object_hd_uv_mesh, compress_glb_images_to_jpeg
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
    "bookshelf",
    "shelf",
    "nightstand",
    "bench",
    "ottoman",
    "rug",
    "potted plant",
    "plant",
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
    size: int = 512,
    pad_ratio: float = 1.22,
) -> float:
    """Gravity-level (remove camera roll using world +Z) and crop a clean square RGBA PNG."""
    up_cam = T_cw[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    roll_rad = float(np.arctan2(up_cam[0], -up_cam[1]))
    roll_deg = float(np.degrees(roll_rad))

    mask_u8 = (mask > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask_u8 > 0)
    cx, cy = float(xs.mean()), float(ys.mean())
    M = cv2.getRotationMatrix2D((cx, cy), -roll_deg, 1.0)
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
) -> Path:
    """Extract gravity-leveled RGBA crops and Metric6D multi-view bundles from ANY `BaseRGBDDataset`."""
    req_views = min_views if min_views is not None else (3 if len(dataset) >= 80 else 2)
    frames_by_id = {f.frame_id: (i, f) for i, f in enumerate(dataset.frames)}
    obs_by_frame: dict[str, list[Any]] = {}
    for ob in observations:
        obs_by_frame.setdefault(str(ob.frame_id), []).append(ob)

    inputs_root = stage4_dir / "inputs"
    inputs_root.mkdir(parents=True, exist_ok=True)
    rgb_cache: dict[str, np.ndarray] = {}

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
        if max_objects is not None and len(manifest) >= max_objects:
            break
        inst_id = obj.instance_id
        n_views = int((obj.extra or {}).get("merged_views", len(obj.observed_frame_ids or [])))
        if n_views < req_views:
            skipped.append(inst_id)
            continue

        cat = obj.profile.category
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
                label_ok = (ob.label == cat) or (cat in getattr(ob, "alt_labels", []))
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
            if rgb_key not in rgb_cache:
                bgr = cv2.imread(rgb_key, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb_cache[rgb_key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = rgb_cache[rgb_key]
            H, W = rgb.shape[:2]
            mask = np.asarray(ob.mask, dtype=bool)
            if mask.shape != (H, W):
                mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            area = int(mask.sum())
            if area < 60:
                continue
            ys, xs = np.nonzero(mask)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            clipped = bool(x0 <= 2 or y0 <= 2 or x1 >= W - 3 or y1 >= H - 3)
            vdir = f.pose_c2w[:3, 3] - center
            dist = float(np.linalg.norm(vdir))
            az = float(np.degrees(np.arctan2(vdir[1], vdir[0])))
            el = float(np.degrees(np.arctan2(vdir[2], np.hypot(vdir[0], vdir[1]))))
            T_cw = np.linalg.inv(f.pose_c2w)

            ref_quality = float(area) * (float(max(ob.sharpness, 10.0)) ** 0.25) * float(ob.score)
            if clipped:
                n_clip = int(x0 <= 2) + int(y0 <= 2) + int(x1 >= W - 3) + int(y1 >= H - 3)
                # Keep unclipped views massively preferred (1.0x), while allowing full-body tall
                # views (e.g. tall potted plant touching top+sides) to beat half-chopped slices.
                ref_quality *= 0.24 if n_clip == 1 else (0.16 if n_clip == 2 else 0.12)

            bundle_views.append(
                {
                    "frame_idx": idx,
                    "frame_id": fid_str,
                    "rgb_path": rgb_key,
                    "depth_path": str(f.depth_path.resolve()) if f.depth_path else None,
                    "depth_scale": float(f.depth_scale),
                    "K": f.intrinsics.matrix().tolist(),
                    "T_c2w": f.pose_c2w.tolist(),
                    "T_cw": T_cw.tolist(),
                    "xyxy": [x0, y0, x1, y1],
                    "area": area,
                    "clipped": clipped,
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

        bundle_views.sort(key=lambda v: -v["ref_quality"])
        if bundle_views[0]["area"] < min_area_px:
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
            if rank == 0:
                rgba_path = obj_dir / "ref_leveled_rgba.png"
                roll_deg = extract_leveled_rgba(
                    rgb_cache[v["rgb_path"]], mask, np.asarray(v["T_cw"], dtype=np.float64), rgba_path
                )
                v["leveled_rgba_path"] = str(rgba_path.resolve())
                v["camera_roll_deg"] = round(roll_deg, 2)
            clean_views.append(v)

        bundle_path = obj_dir / "views_bundle.json"
        bundle_path.write_text(
            json.dumps(
                {
                    "instance_id": inst_id,
                    "category": cat,
                    "obb": obj.obb.model_dump(mode="json"),
                    "ref_rgba_path": str((obj_dir / "ref_leveled_rgba.png").resolve()),
                    "views": clean_views,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        is_planar_wall_art = (cat.strip().lower() in WALL_PLANAR_CATEGORIES) and (float(np.min(ext)) <= 0.18)
        manifest.append(
            {
                "instance_id": inst_id,
                "category": cat,
                "planar_wall_art": is_planar_wall_art,
                "num_views": len(clean_views),
                "unclipped_views": sum(1 for v in clean_views if not v["clipped"]),
                "ref_rgba_path": str((obj_dir / "ref_leveled_rgba.png").resolve()),
                "bundle_path": str(bundle_path.resolve()),
                "stage2_ply": str((stage2_dir / obj.pointcloud_path).resolve()) if obj.pointcloud_path else None,
            }
        )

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
            v0 = bundle["views"][0]
            x0, y0, x1, y1 = v0["xyxy"]
            bw, bh = int(x1 - x0), int(y1 - y0)
            area = int(v0["area"])

            pos_prob, neg_prob, margin = 1.0, 0.0, 5.0
            is_planar_plaque = d.get("method") == "planar_wall_plaque"
            plaque_has_rich_visual = False
            if use_siglip and proc is not None and model is not None:
                rp = Path(str(v0["rgb_path"]))
                if not rp.is_absolute():
                    rp = (repo_root / rp).resolve()
                bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    H, W = rgb.shape[:2]
                    # Check printed graphic/edge content inside exact bbox for planar wall plaques
                    tight_crop = rgb[max(0, y0) : min(H, y1), max(0, x0) : min(W, x1)]
                    if tight_crop.size > 0:
                        gray_c = cv2.cvtColor(tight_crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
                        gx = cv2.Sobel(gray_c, cv2.CV_32F, 1, 0, ksize=3)
                        gy = cv2.Sobel(gray_c, cv2.CV_32F, 0, 1, ksize=3)
                        edge_mean = float(np.mean(np.hypot(gx, gy)))
                        rgb_std = float(np.std(tight_crop.astype(np.float32)))
                        plaque_has_rich_visual = (rgb_std >= 18.0) and (edge_mean >= 12.0)

                    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    pad_frac = 0.20 if cat_l in WALL_PLANAR_CATEGORIES else 0.72
                    pad_w, pad_h = int(max(16, bw) * pad_frac), int(max(16, bh) * pad_frac)
                    rx0, ry0 = max(0, int(cx - pad_w)), max(0, int(cy - pad_h))
                    rx1, ry1 = min(W, int(cx + pad_w)), min(H, int(cy + pad_h))
                    ctx_img = Image.fromarray(rgb[ry0:ry1, rx0:rx1])

                    if cat_l in WALL_PLANAR_CATEGORIES:
                        pos_texts = [
                            f"a photo of a {cat}",
                            "a printed sign, logo, portrait, badge, or graphic on a wall",
                            "a framed picture or wall decoration with text or image",
                        ]
                    else:
                        pos_texts = [f"a photo of a {cat}", f"an indoor {cat}"]
                    n_pos = len(pos_texts)
                    texts = pos_texts + list(NEG_QA_PROMPTS)
                    with torch.inference_mode():
                        inp = proc(
                            text=texts,
                            images=[ctx_img],
                            padding="max_length",
                            max_length=64,
                            return_tensors="pt",
                        ).to(torch_dev)
                        logits = model(**inp).logits_per_image[0].float()
                        probs = torch.sigmoid(logits).cpu().numpy()
                    pos_prob = float(probs[:n_pos].max())
                    neg_prob = float(probs[n_pos:].max())
                    margin = float(logits[:n_pos].max().item() - logits[n_pos:].max().item())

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
            if use_siglip and not plaque_visual_verified:
                if margin < min_siglip_margin:
                    reasons.append(f"semantic_margin({margin:+.2f}<{min_siglip_margin})")
                if pos_prob < min_siglip_pos and margin < 2.8 and iou < 0.85:
                    reasons.append(f"low_semantic_prob({pos_prob:.3f})")

            # Gate 2: Minimum Observation Resolution
            eff_min_area = 1600 if is_planar_plaque else min_area_px
            eff_min_side = 32 if is_planar_plaque else min_bbox_side_px
            if area < eff_min_area or min(bw, bh) < eff_min_side:
                reasons.append(f"low_res(area={area},box={bw}x{bh})")

            # Gate 3: Multi-View 2D Reprojection Quality
            is_major_furn = cat_l in MAJOR_FURNITURE_CATEGORIES
            iou_req = min_iou_large if (s2_max >= 0.90 or is_major_furn) else min_iou
            # For major furniture/plants with strong SigLIP confirmation & tight 3D anchor, allow
            # slightly lower mean IoU when severely clipped views pull down strong full-view IoUs
            if (
                iou < iou_req
                and not plaque_visual_verified
                and not (is_major_furn and margin >= 5.0 and dt <= 0.15 and best2_iou >= 0.50 and iou >= 0.34)
            ):
                reasons.append(f"low_mv_iou({iou:.3f}<{iou_req:.2f})")

            # Gate 4: 3D Spatial Anchoring & Geometry Sanity
            eff_max_ext = max(s2_max, float(max(exts)) if exts else 0.0)
            if is_major_furn and margin >= 4.0 and iou >= 0.45:
                max_dt_allowed = max(0.40, 0.45 * eff_max_ext)
            elif is_major_furn and margin >= 3.5:
                max_dt_allowed = max(max_drift_m, 0.42 * eff_max_ext)
            else:
                max_dt_allowed = max(max_drift_m, max_drift_frac * eff_max_ext)
            if dt > max_dt_allowed:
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
                        if cat_l not in FLAT_ALLOWED_CATEGORIES and len(wm_chk.vertices) >= 30:
                            vc_chk = np.asarray(wm_chk.vertices, dtype=np.float64)
                            vc_chk = vc_chk - vc_chk.mean(axis=0, keepdims=True)
                            if len(vc_chk) > 4000:
                                vc_chk = vc_chk[np.linspace(0, len(vc_chk) - 1, 4000, dtype=int)]
                            sv_chk = np.linalg.svd(vc_chk, compute_uv=False)
                            pca_flat = float(sv_chk[2] / max(sv_chk[0], 1e-8))
                            if pca_flat < 0.075:
                                reasons.append(f"flat_plane_hallucination(pca={pca_flat:.3f})")
                except Exception:
                    pass
            if cat_l not in {"coffee table", "table", "glass table"} and exts[1] > max_height_stretch * max(
                float(s2_ext[2]), 0.12
            ):
                reasons.append(f"height_stretch({exts[1]:.2f}m vs s2_z={s2_ext[2]:.2f}m)")

            evaluated.append(
                {
                    "instance_id": iid,
                    "category": cat,
                    "passed": len(reasons) == 0,
                    "reject_reasons": reasons,
                    "mv_iou": round(iou, 4),
                    "siglip_margin": round(margin, 2),
                    "siglip_pos_prob": round(pos_prob, 3),
                    "siglip_neg_prob": round(neg_prob, 3),
                    "area_px": area,
                    "box_wh": [bw, bh],
                    "dt_from_s2_m": round(dt, 3),
                    "extents_m": [round(x, 3) for x in exts],
                    "center_w_m": t_s4.tolist(),
                    "world_aabb_center_m": [round(float(x), 4) for x in world_aabb_c],
                    "world_aabb_extent_m": [round(float(x), 4) for x in world_aabb_e],
                    "s2_extents_m": [round(float(x), 3) for x in s2_ext],
                    "quality_score": round(iou + 0.03 * min(margin, 12.0) - 0.5 * dt, 4),
                }
            )
    finally:
        del model, proc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # Gate 5: 3D Cross-Object Duplicate / Containment NMS among passed objects (true world-space AABBs)
    passed_list = [r for r in evaluated if r["passed"]]
    passed_list.sort(key=lambda r: -r["quality_score"])
    kept_boxes: list[dict[str, Any]] = []
    for r in passed_list:
        c1 = np.asarray(r.get("world_aabb_center_m", r["center_w_m"]), dtype=np.float64)
        e1 = np.asarray(r.get("world_aabb_extent_m", r["extents_m"]), dtype=np.float64)
        dup_of = None
        for prev in kept_boxes:
            c2 = np.asarray(prev.get("world_aabb_center_m", prev["center_w_m"]), dtype=np.float64)
            e2 = np.asarray(prev.get("world_aabb_extent_m", prev["extents_m"]), dtype=np.float64)
            ov = _aabb_overlap_ratio(c1, e1, c2, e2)
            same_cat = r["category"].lower() == prev["category"].lower()
            if (same_cat and ov > 0.45) or (ov > 0.72 and np.prod(e1) < 0.5 * np.prod(e2)):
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


def export_stage4_qa_scene_map(
    stage2_map_dir: Path,
    stage4_dir: Path,
    *,
    qa_report_path: Path | None = None,
    min_iou: float = 0.35,
    bake_hd_uv: bool = True,
    hd_max_views: int = 6,
    hd_tile_size: int = 448,
    jpeg_quality: int = 93,
) -> SceneMap:
    """Export QA-verified complete 360° objects with crisp per-object HD UV textures into `stage4_dir/scene_map`."""
    repo_root = Path(__file__).resolve().parents[3]
    qa_p = qa_report_path or (stage4_dir / "qa_report.json")
    qa_allowed_ids: set[str] | None = None
    if qa_p.is_file():
        qa_allowed_ids = set(json.loads(qa_p.read_text(encoding="utf-8")).get("accepted_ids", []))

    out_map = stage4_dir / "scene_map"
    out_map.mkdir(parents=True, exist_ok=True)
    dst_assets = out_map / "assets"
    if not dst_assets.exists() and (stage2_map_dir / "assets").exists():
        shutil.copytree(stage2_map_dir / "assets", dst_assets, symlinks=True)
    (out_map / "assets" / "objects").mkdir(parents=True, exist_ok=True)

    scene_map = SceneMap.load(stage2_map_dir)
    loc_root = stage4_dir / "localized"
    in_root = stage4_dir / "inputs"
    kept_objects = []
    hd_baked_count = 0

    for obj in scene_map.objects:
        if qa_allowed_ids is not None and obj.instance_id not in qa_allowed_ids:
            continue
        pose_json = loc_root / obj.instance_id / "pose_result.json"
        if not pose_json.is_file():
            continue
        meta = json.loads(pose_json.read_text(encoding="utf-8"))
        iou = float(meta.get("final_multiview_mask_iou", 0.0))
        canon_glb = Path(meta["canonical_mesh_glb"])
        world_glb = Path(meta["world_mesh_glb"])
        if iou < min_iou or not canon_glb.is_file() or not world_glb.is_file():
            continue

        rel_world = f"assets/objects/{obj.instance_id}_stage4_world.glb"
        rel_canon = f"assets/objects/{obj.instance_id}_stage4_canonical.glb"
        dst_world = out_map / rel_world
        shutil.copy2(canon_glb, out_map / rel_canon)

        T_wo_m = np.asarray(meta["T_world_obj_m"], dtype=np.float64)
        mesh_w = trimesh.load(str(world_glb), force="mesh", process=False)

        uv_baked = False
        bundle_p = in_root / obj.instance_id / "views_bundle.json"
        if bake_hd_uv and bundle_p.is_file() and isinstance(mesh_w, trimesh.Trimesh) and len(mesh_w.faces) > 0:
            try:
                hd_mesh = bake_object_hd_uv_mesh(
                    mesh_w,
                    bundle_p,
                    max_views=hd_max_views,
                    tile_size=hd_tile_size,
                    material_name=f"hd_{obj.instance_id}",
                    repo_root=repo_root,
                )
                hd_mesh.export(str(dst_world))
                compress_glb_images_to_jpeg(dst_world, quality=jpeg_quality)
                uv_baked = True
                hd_baked_count += 1
            except Exception as exc:
                print(f"[stage4_export] Warning: HD UV bake failed for {obj.instance_id}, keeping vertex colors: {exc}", flush=True)
                shutil.copy2(world_glb, dst_world)
        else:
            shutil.copy2(world_glb, dst_world)

        obj.mesh_path = rel_world
        obj.obb = _obb_from_world_mesh(mesh_w, T_wo_m)
        obj.extra = dict(obj.extra or {})
        obj.extra.update(
            {
                "is_complete_mesh": True,
                "hd_uv_textured": uv_baked,
                "canonical_mesh_path": rel_canon,
                "T_world_obj_m": meta["T_world_obj_m"],
                "stage4_mv_mask_iou": round(iou, 4),
                "stage4_metric6d_score": round(float(meta.get("metric6d_pass2_score", 0.0)), 3),
                "stage4_generator": "Hunyuan3D-2.1",
                "stage4_localizer": "Metric6D-Omni-HPlus-Soup",
                "num_mesh_faces": int(len(mesh_w.faces)),
            }
        )
        exts = meta.get("extents_m", [0.0, 0.0, 0.0])
        obj.profile.description = (
            f"Stage 4 complete 3D mesh (Hunyuan3D-2.1 + Metric6D, MV IoU={iou:.3f}, "
            f"size={exts[0]:.2f}x{exts[1]:.2f}x{exts[2]:.2f}m)."
        )
        kept_objects.append(obj)

    scene_map.objects = kept_objects
    scene_map.metadata = dict(scene_map.metadata or {})
    scene_map.metadata["stage"] = "stage4_qa_verified_complete_meshes"
    scene_map.metadata["stage4_verified_count"] = len(kept_objects)
    scene_map.metadata["stage4_hd_uv_count"] = hd_baked_count
    scene_map.save(out_map)
    return SceneMap.load(out_map)


def _run_subprocess_streaming(
    cmd: list[str],
    *,
    cwd: Path,
    log_prefix: str,
    timeout_s: int = 3600,
) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    t0 = time.perf_counter()
    for line in proc.stdout:
        print(f"[{log_prefix}] {line.rstrip()}", flush=True)
        if time.perf_counter() - t0 > timeout_s:
            proc.terminate()
            break
    return proc.wait()


def run_stage4_pipeline(
    stage2_map: SceneMap,
    stage2_dir: Path,
    dataset: BaseRGBDDataset,
    observations: list[Any],
    stage4_dir: Path,
    *,
    hunyuan_model_dir: Path = Path("playground/Pretrained/Hunyuan3D-2.1"),
    siglip_dir: Path = Path("playground/Pretrained/siglip2-so400m-patch16-naflex"),
    threept_python: str | Path | None = None,
    device: str = "cuda",
    min_views: int | None = None,
    min_area_px: int = 1200,
    max_objects: int | None = None,
    hunyuan_steps: int = 28,
    hunyuan_octree_res: int = 256,
    hunyuan_target_faces: int = 25000,
    metric6d_max_views: int = 7,
    qa_min_iou: float = 0.48,
    qa_min_iou_large: float = 0.38,
    qa_min_siglip_margin: float = 1.2,
    bake_hd_uv: bool = True,
    hd_max_views: int = 6,
    hd_tile_size: int = 448,
    progress_cb: ProgressCallback | None = None,
) -> tuple[SceneMap, dict[str, Any]]:
    """Run the full unified Stage 4 pipeline: Extract -> Hunyuan3D-2.1 -> Metric6D -> 5-Gate QA -> HD UV Export."""
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[3]
    stage4_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = stage4_dir / "generated_meshes"
    loc_dir = stage4_dir / "localized"

    hy3d_dir = hunyuan_model_dir if hunyuan_model_dir.is_absolute() else (repo_root / hunyuan_model_dir)
    if not hy3d_dir.is_dir():
        raise FileNotFoundError(f"Hunyuan3D-2.1 weights not found at {hy3d_dir}")

    m6d_python = discover_threept_python(threept_python, repo_root=repo_root)
    m6d_ckpt = repo_root.parent / "3pt" / "result" / "metric6d_omni_hplus_export" / "Metric6D-Omni-HPlus-Soup.pt"
    if m6d_python is None or not m6d_ckpt.is_file():
        raise FileNotFoundError(
            f"Metric6D environment or checkpoint unavailable (python={m6d_python}, ckpt={m6d_ckpt})"
        )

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
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get("objects", [])

    if not manifest:
        empty_map = export_stage4_qa_scene_map(stage2_map_dir=stage2_dir, stage4_dir=stage4_dir, bake_hd_uv=False)
        return empty_map, {
            "attempted": 0,
            "generated": 0,
            "localized": 0,
            "qa_accepted": 0,
            "qa_rejected": 0,
            "hd_uv_baked": 0,
            "mean_iou": 0.0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    # 4a-planar. Direct wall-pinned planar plaque reconstruction for flat wall art/posters/signs
    n_planar = reconstruct_planar_wall_objects(manifest_path, stage4_dir)
    if n_planar > 0:
        print(f"[stage4_pipeline] Reconstructed {n_planar} planar wall-mounted plaques directly (no Hunyuan3D drift).", flush=True)

    # 4b. Hunyuan3D-2.1 360° watertight mesh generation (volumetric objects only)
    n_vol = sum(1 for m in manifest if not m.get("planar_wall_art", False))
    if progress_cb:
        progress_cb(
            "stage4_hunyuan3d",
            40,
            f"Stage 4b：Hunyuan3D-2.1 正在为 {n_vol} 个立体物体生成 360° 完整水密 3D 精模（另有 {n_planar} 个墙面平面标识直接拟合）...",
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    gen_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "stage4_batch_gen_meshes.py"),
        "--manifest", str(manifest_path),
        "--out-dir", str(meshes_dir),
        "--model-dir", str(hy3d_dir),
        "--steps", str(hunyuan_steps),
        "--octree-res", str(hunyuan_octree_res),
        "--target-faces", str(hunyuan_target_faces),
    ]
    gen_rc = _run_subprocess_streaming(gen_cmd, cwd=repo_root, log_prefix="hunyuan3d")
    generated_glbs = list(meshes_dir.glob("*.glb"))
    if gen_rc != 0 and not generated_glbs and n_planar == 0:
        raise RuntimeError(f"Hunyuan3D-2.1 mesh generation failed (rc={gen_rc})")

    # 4c. Metric6D-Omni-HPlus-Soup 6DoF pose + metric scale localization
    if progress_cb:
        progress_cb(
            "stage4_metric6d",
            54,
            f"Stage 4c：Metric6D 正在对 {len(generated_glbs)} 个精模执行多视角 6DoF 位姿与公制尺度校准...",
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
    _run_subprocess_streaming(loc_cmd, cwd=repo_root, log_prefix="metric6d")
    localized_cnt = len(list(loc_dir.glob("*/pose_result.json")))

    # 4d. SigLIP 2 5-Gate Automated QA Verification
    if progress_cb:
        progress_cb("stage4_qa", 64, "Stage 4d：正在运行 SigLIP 2 五门控自动 QA 质检与 3D 去重...")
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

    # 4e. Export QA-verified SceneMap + Bake Per-Object HD Native-Res UV Textures
    if progress_cb:
        progress_cb(
            "stage4_hd_uv",
            68,
            f"Stage 4e：为 {qa_report['accepted_count']} 个 QA 通过物体烘焙原生分辨率高清 UV 纹理...",
        )
    stage4_map = export_stage4_qa_scene_map(
        stage2_map_dir=stage2_dir,
        stage4_dir=stage4_dir,
        qa_report_path=stage4_dir / "qa_report.json",
        min_iou=min(0.35, qa_min_iou_large),
        bake_hd_uv=bake_hd_uv,
        hd_max_views=hd_max_views,
        hd_tile_size=hd_tile_size,
    )

    ious = [float((o.extra or {}).get("stage4_mv_mask_iou", 0.0)) for o in stage4_map.objects]
    summary = {
        "attempted": len(manifest),
        "generated": len(generated_glbs),
        "localized": localized_cnt,
        "qa_accepted": qa_report["accepted_count"],
        "qa_rejected": qa_report["rejected_count"],
        "exported_objects": len(stage4_map.objects),
        "hd_uv_baked": int((stage4_map.metadata or {}).get("stage4_hd_uv_count", 0)),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[stage4_pipeline] Done: {summary['exported_objects']}/{summary['attempted']} QA-verified "
        f"(HD UV={summary['hd_uv_baked']}, mean IoU={summary['mean_iou']:.3f}, {summary['elapsed_s']:.1f}s)",
        flush=True,
    )
    return stage4_map, summary
