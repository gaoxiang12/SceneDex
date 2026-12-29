#!/usr/bin/env python3
"""Batch-extract gravity-leveled RGBA crops and multi-view Metric6D bundles for all Stage 2 objects."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scenedex.datasets.arkitscenes import ARKitScenesDataset


def _extract_leveled_rgba(
    rgb: np.ndarray,
    mask: np.ndarray,
    T_cw: np.ndarray,
    out_path: Path,
    *,
    size: int = 512,
    pad_ratio: float = 1.20,
) -> float:
    """Gravity-level (remove camera roll using world +Z) and crop clean square RGBA PNG."""
    up_cam = T_cw[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    roll_rad = float(np.arctan2(up_cam[0], -up_cam[1]))
    roll_deg = float(np.degrees(roll_rad))

    mask_u8 = (mask > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask_u8 > 0)
    cx, cy = float(xs.mean()), float(ys.mean())
    M = cv2.getRotationMatrix2D((cx, cy), -roll_deg, 1.0)
    rgb_rot = cv2.warpAffine(
        rgb, M, (rgb.shape[1], rgb.shape[0]),
        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    mask_rot = cv2.warpAffine(
        mask_u8, M, (mask_u8.shape[1], mask_u8.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Stage 4 RGBA crops & Metric6D bundles for all objects.")
    parser.add_argument("--stage2-map", type=Path, default=Path("result/stage2_42446540_vga"))
    parser.add_argument("--obs-cache", type=Path, default=Path(".cache/stage2_obs/42446540_vga_wide_110kf_t0.34_c6455970.pkl"))
    parser.add_argument("--scene-dir", type=Path, default=Path("data/arkitscenes/Validation/42446540"))
    parser.add_argument("--out-dir", type=Path, default=Path("result/stage4_42446540"))
    parser.add_argument("--min-views", type=int, default=3)
    parser.add_argument("--reuse-poc-dir", type=Path, default=Path("result/stage4_poc_42446540"))
    args = parser.parse_args()

    sg = json.loads((args.stage2_map / "scene_graph.json").read_text())
    ds = ARKitScenesDataset(str(args.scene_dir), rgb_stream="vga_wide")
    vga_by_id = {f.frame_id: (i, f) for i, f in enumerate(ds.frames)}

    with open(args.obs_cache, "rb") as fp:
        obs_list = pickle.load(fp)["observations"]

    # Index observations by frame_id for O(1) lookup
    obs_by_frame: dict[str, list] = {}
    for ob in obs_list:
        obs_by_frame.setdefault(ob.frame_id, []).append(ob)

    inputs_root = args.out_dir / "inputs"
    inputs_root.mkdir(parents=True, exist_ok=True)
    rgb_cache: dict[str, np.ndarray] = {}

    manifest: list[dict] = []
    skipped: list[str] = []

    for obj in sg["objects"]:
        inst_id = obj["instance_id"]
        n_views = int((obj.get("extra") or {}).get("merged_views", len(obj.get("observed_frame_ids", []))))
        if n_views < args.min_views:
            continue

        cat = obj["profile"]["category"]
        center = np.asarray(obj["obb"]["center"], dtype=np.float64)
        ext = np.asarray(obj["obb"]["extent"], dtype=np.float64)
        max_match_dist = max(0.45, float(np.linalg.norm(ext)) * 0.75)
        fids = list(dict.fromkeys(obj.get("observed_frame_ids", [])))

        matched_by_frame: dict[str, object] = {}
        for fid in fids:
            cands = obs_by_frame.get(fid, [])
            if not cands:
                continue
            # Prefer exact category / alt_label match within cluster radius, else nearest centroid
            scored = []
            for ob in cands:
                dist = float(np.linalg.norm(np.asarray(ob.centroid, dtype=np.float64) - center))
                if dist > max_match_dist:
                    continue
                label_ok = (ob.label == cat) or (cat in getattr(ob, "alt_labels", []))
                # Rank: label match first, then closer centroid & higher score
                key = (1 if label_ok else 0, -dist, float(ob.score))
                scored.append((key, dist, ob))
            if scored:
                scored.sort(key=lambda x: x[0], reverse=True)
                matched_by_frame[fid] = scored[0][2]

        matched = list(matched_by_frame.values())
        if not matched:
            skipped.append(inst_id)
            continue

        obj_dir = inputs_root / inst_id
        obj_dir.mkdir(parents=True, exist_ok=True)

        bundle_views = []
        for ob in matched:
            if ob.frame_id not in vga_by_id:
                continue
            idx, f = vga_by_id[ob.frame_id]
            rgb_key = str(f.rgb_path)
            if rgb_key not in rgb_cache:
                bgr = cv2.imread(rgb_key, cv2.IMREAD_COLOR)
                rgb_cache[rgb_key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = rgb_cache[rgb_key]
            mask = ob.mask.astype(bool)
            area = int(mask.sum())
            if area < 40:
                continue
            ys, xs = np.nonzero(mask)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            H, W = rgb.shape[:2]
            clipped = bool(x0 <= 2 or y0 <= 2 or x1 >= W - 3 or y1 >= H - 3)
            vdir = f.pose_c2w[:3, 3] - center
            dist = float(np.linalg.norm(vdir))
            az = float(np.degrees(np.arctan2(vdir[1], vdir[0])))
            el = float(np.degrees(np.arctan2(vdir[2], np.hypot(vdir[0], vdir[1]))))
            T_cw = np.linalg.inv(f.pose_c2w)

            # Quality score for choosing the best single-view reference for Hunyuan3D-2.1:
            # strongly prefer unclipped, sharp, large, high-confidence views!
            ref_quality = float(area) * (float(max(ob.sharpness, 10.0)) ** 0.25) * float(ob.score)
            if clipped:
                # Penalize heavily if clipped on >=2 edges or small fraction
                n_clip_edges = int(x0 <= 2) + int(y0 <= 2) + int(x1 >= W - 3) + int(y1 >= H - 3)
                ref_quality *= 0.18 if n_clip_edges == 1 else 0.05

            bundle_views.append(
                {
                    "frame_idx": idx,
                    "frame_id": ob.frame_id,
                    "rgb_path": str(f.rgb_path),
                    "depth_path": str(f.depth_path) if f.depth_path else None,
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

        # Sort by ref_quality descending so rank 0 is the cleanest unclipped view
        bundle_views.sort(key=lambda v: -v["ref_quality"])
        clean_views = []
        for rank, v in enumerate(bundle_views):
            mask = v.pop("_mask")
            mask_path = obj_dir / f"view_{rank:02d}_f{v['frame_idx']:04d}_mask.png"
            cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
            v["rank"] = rank
            v["mask_path"] = str(mask_path)
            if rank == 0:
                rgba_path = obj_dir / "ref_leveled_rgba.png"
                roll_deg = _extract_leveled_rgba(
                    rgb_cache[v["rgb_path"]], mask, np.asarray(v["T_cw"], dtype=np.float64), rgba_path
                )
                v["leveled_rgba_path"] = str(rgba_path)
                v["camera_roll_deg"] = round(roll_deg, 2)
            clean_views.append(v)

        bundle_path = obj_dir / "views_bundle.json"
        bundle_path.write_text(
            json.dumps(
                {
                    "instance_id": inst_id,
                    "category": cat,
                    "obb": obj["obb"],
                    "ref_rgba_path": str(obj_dir / "ref_leveled_rgba.png"),
                    "views": clean_views,
                },
                indent=2,
            )
        )
        manifest.append(
            {
                "instance_id": inst_id,
                "category": cat,
                "num_views": len(clean_views),
                "unclipped_views": sum(1 for v in clean_views if not v["clipped"]),
                "ref_rgba_path": str(obj_dir / "ref_leveled_rgba.png"),
                "bundle_path": str(bundle_path),
                "stage2_ply": str(args.stage2_map / obj["pointcloud_path"]) if obj.get("pointcloud_path") else None,
            }
        )

    # Reuse already-verified PoC assets for obj_023_microwave & obj_040_toaster if available
    reused = []
    if args.reuse_poc_dir.is_dir():
        (args.out_dir / "generated_meshes").mkdir(parents=True, exist_ok=True)
        (args.out_dir / "localized").mkdir(parents=True, exist_ok=True)
        poc_mesh_map = {
            "obj_023_microwave": args.reuse_poc_dir / "generated_meshes" / "obj_023_microwave_clean.glb",
            "obj_040_toaster": args.reuse_poc_dir / "generated_meshes" / "toaster_retry" / "leveled_rank00_f2448.glb",
        }
        for inst_id, src_glb in poc_mesh_map.items():
            if src_glb.is_file():
                dst_glb = args.out_dir / "generated_meshes" / f"{inst_id}.glb"
                shutil.copy2(src_glb, dst_glb)
            src_loc = args.reuse_poc_dir / "localized" / inst_id
            if (src_loc / "pose_result.json").is_file():
                dst_loc = args.out_dir / "localized" / inst_id
                if dst_loc.exists():
                    shutil.rmtree(dst_loc)
                shutil.copytree(src_loc, dst_loc)
                # Fix paths inside copied pose_result.json to point to new directory
                pr = json.loads((dst_loc / "pose_result.json").read_text())
                pr["canonical_mesh_glb"] = str(dst_loc / f"{inst_id}_canonical.glb")
                pr["world_mesh_glb"] = str(dst_loc / f"{inst_id}_world.glb")
                pr["verify_sheet_jpg"] = str(dst_loc / f"{inst_id}_reproj_verify.jpg")
                (dst_loc / "pose_result.json").write_text(json.dumps(pr, indent=2))
                reused.append(inst_id)

    (args.out_dir / "manifest.json").write_text(json.dumps({"objects": manifest, "skipped": skipped}, indent=2))
    print(
        f"[stage4_extract_all] Extracted {len(manifest)} objects (min_views={args.min_views}), "
        f"skipped={len(skipped)}, reused_poc={reused}",
        flush=True,
    )


if __name__ == "__main__":
    main()

