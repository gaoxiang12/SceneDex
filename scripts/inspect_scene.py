#!/usr/bin/env python3
"""Inspect an ARKitScenes scene, verify pose/depth/mesh alignment, and optionally export a preview SceneMap."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil

import cv2
import numpy as np
from rich.console import Console
from rich.table import Table
from scipy.spatial import cKDTree
import trimesh

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.datasets.base import RGBDFrame
from scenedex.geometry.transforms import (
    backproject_depth,
    compute_sharpness,
    project_points_to_image,
)
from scenedex.schema import CameraPoseRecord, ObjectInstance, SceneMap

console = Console()


def verify_depth_to_mesh_alignment(
    dataset: ARKitScenesDataset,
    num_sample_frames: int = 8,
    stride: int = 16,
) -> dict[str, float]:
    """Quantitatively check backprojected RGB-D points against the ARKit GT mesh."""
    if dataset.gt_mesh_path is None or not dataset.gt_mesh_path.exists():
        return {}
    mesh = trimesh.load(str(dataset.gt_mesh_path), process=False)
    mesh_verts = np.asarray(mesh.vertices, dtype=np.float64)
    tree = cKDTree(mesh_verts)

    indices = np.linspace(0, len(dataset) - 1, min(num_sample_frames, len(dataset)), dtype=int)
    all_dists: list[np.ndarray] = []
    hi_dists: list[np.ndarray] = []
    lo_dists: list[np.ndarray] = []

    for idx in indices:
        frame = dataset[int(idx)]
        rgb = frame.load_rgb()
        depth_m = frame.load_depth_m(match_rgb_size=True, min_confidence=1)
        if depth_m is None:
            continue
        pts_w, _ = backproject_depth(
            rgb,
            depth_m,
            frame.intrinsics.matrix(),
            frame.pose_c2w,
            min_depth=0.2,
            max_depth=6.0,
            stride=stride,
        )
        if len(pts_w) == 0:
            continue
        dists, _ = tree.query(pts_w, k=1)
        all_dists.append(dists)
        if frame.is_highres_depth:
            hi_dists.append(dists)
        else:
            lo_dists.append(dists)

    if not all_dists:
        return {}
    merged = np.concatenate(all_dists)
    stats = {
        "median_err_m": float(np.median(merged)),
        "p90_err_m": float(np.percentile(merged, 90)),
        "inlier_5cm_ratio": float(np.mean(merged < 0.05)),
        "inlier_10cm_ratio": float(np.mean(merged < 0.10)),
        "sampled_points": float(merged.size),
    }
    if hi_dists:
        stats["highres_depth_median_err_m"] = float(np.median(np.concatenate(hi_dists)))
    if lo_dists:
        stats["lowres_depth_median_err_m"] = float(np.median(np.concatenate(lo_dists)))
    return stats


def _extract_gt_preview_views(
    obj: ObjectInstance,
    keyframes: list[RGBDFrame],
    crops_dir: Path,
    max_crops: int = 3,
) -> tuple[str | None, list[str], list[str]]:
    """Project an object's 3D OBB onto keyframes and save top context + crop previews."""
    corners = obj.obb.corners()
    center = obj.obb.center_array()

    scored_views: list[tuple[float, float, RGBDFrame, tuple[int, int, int, int]]] = []
    for frame in keyframes:
        w, h = frame.intrinsics.width, frame.intrinsics.height
        uv, depths, in_bounds = project_points_to_image(
            corners, frame.intrinsics.matrix(), frame.pose_c2w, w, h
        )
        n_vis = int(np.sum(in_bounds))
        if n_vis < 4 or np.min(depths) <= 0.15:
            continue

        x1 = int(np.clip(np.floor(np.min(uv[:, 0])), 0, w - 1))
        y1 = int(np.clip(np.floor(np.min(uv[:, 1])), 0, h - 1))
        x2 = int(np.clip(np.ceil(np.max(uv[:, 0])), 0, w - 1))
        y2 = int(np.clip(np.ceil(np.max(uv[:, 1])), 0, h - 1))
        bw, bh = x2 - x1, y2 - y1
        if bw < 32 or bh < 32:
            continue

        area_frac = (bw * bh) / float(w * h)
        # Prefer moderate-to-large visible boxes that aren't clipped to the entire screen
        if area_frac > 0.85:
            continue
        dist = float(np.linalg.norm(frame.pose_c2w[:3, 3] - center))
        cam_vec = frame.pose_c2w[:3, 3] - center
        azimuth = float(np.arctan2(cam_vec[1], cam_vec[0]))
        score = (n_vis / 8.0) * 2.0 + min(area_frac * 5.0, 1.5) - 0.15 * dist
        scored_views.append((score, azimuth, frame, (x1, y1, x2, y2)))

    if not scored_views:
        return None, [], []

    scored_views.sort(key=lambda x: x[0], reverse=True)

    # Pick diverse azimuth views from top candidates
    chosen: list[tuple[float, float, RGBDFrame, tuple[int, int, int, int]]] = []
    for cand in scored_views[:25]:
        if len(chosen) >= max_crops:
            break
        if all(abs(np.arctan2(np.sin(cand[1] - c[1]), np.cos(cand[1] - c[1]))) > 0.45 for c in chosen):
            chosen.append(cand)
    if len(chosen) < max_crops:
        for cand in scored_views:
            if len(chosen) >= max_crops:
                break
            if cand not in chosen:
                chosen.append(cand)

    crops_dir.mkdir(parents=True, exist_ok=True)
    context_rel: str | None = None
    crop_rels: list[str] = []
    obs_ids = [c[2].frame_id for c in scored_views[:10]]

    for k, (_, _, frame, (x1, y1, x2, y2)) in enumerate(chosen):
        rgb = frame.load_rgb()
        h, w = rgb.shape[:2]

        if k == 0:
            ctx = rgb.copy()
            cv2.rectangle(ctx, (x1, y1), (x2, y2), (255, 60, 60), thickness=max(3, w // 320))
            ctx_small = cv2.resize(ctx, (640, int(640 * h / w)), interpolation=cv2.INTER_AREA)
            ctx_name = f"{obj.instance_id}_context.jpg"
            cv2.imwrite(
                str(crops_dir / ctx_name),
                cv2.cvtColor(ctx_small, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 88],
            )
            context_rel = f"assets/crops/{ctx_name}"

        pad_x = int((x2 - x1) * 0.12)
        pad_y = int((y2 - y1) * 0.12)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = rgb[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        max_side = 512
        ch, cw = crop.shape[:2]
        if max(ch, cw) > max_side:
            scale = max_side / float(max(ch, cw))
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA)
        crop_name = f"{obj.instance_id}_view{k}.jpg"
        cv2.imwrite(
            str(crops_dir / crop_name),
            cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        )
        crop_rels.append(f"assets/crops/{crop_name}")

    return context_rel, crop_rels, obs_ids


def export_preview_map(dataset: ARKitScenesDataset, out_dir: Path) -> Path:
    """Export a preview SceneMap containing GT mesh, camera keyframes, and GT 3D OBBs with crops."""
    out_dir.mkdir(parents=True, exist_ok=True)
    geom_dir = out_dir / "geometry"
    crops_dir = out_dir / "assets" / "crops"
    geom_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    room_gs_rel: str | None = None
    if (geom_dir / "scene_3dgs.ply").exists():
        room_gs_rel = "geometry/scene_3dgs.ply"

    room_mesh_rel: str | None = None
    if dataset.gt_mesh_path and dataset.gt_mesh_path.exists():
        dst_mesh = geom_dir / "room_mesh.ply"
        if not dst_mesh.exists():
            shutil.copy2(dataset.gt_mesh_path, dst_mesh)
        room_mesh_rel = "geometry/room_mesh.ply"

    kf_indices = dataset.select_keyframe_indices(min_translation_m=0.20, min_rotation_deg=12.0)
    keyframes = [dataset[i] for i in kf_indices]
    console.print(f"[cyan]Selected {len(keyframes)} / {len(dataset)} keyframes for preview projection[/cyan]")

    objects: list[ObjectInstance] = []
    for obj in dataset.gt_objects:
        ctx_rel, crop_rels, obs_ids = _extract_gt_preview_views(obj, keyframes, crops_dir)
        objects.append(
            obj.model_copy(
                update={
                    "context_image_path": ctx_rel,
                    "crop_image_paths": crop_rels,
                    "observed_frame_ids": obs_ids,
                }
            )
        )

    cameras = [
        CameraPoseRecord(
            frame_id=f.frame_id,
            timestamp=f.timestamp,
            pose_c2w=f.pose_c2w.tolist(),
            rgb_path=str(f.rgb_path),
        )
        for f in keyframes
    ]

    scene_map = SceneMap(
        scene_id=dataset.scene_id,
        dataset=dataset.dataset_name,
        room_gs_path=room_gs_rel,
        room_mesh_path=room_mesh_rel,
        objects=objects,
        cameras=cameras,
        metadata=dataset.summary(),
    )
    out_json = scene_map.save(out_dir)
    console.print(f"[green]Preview SceneMap exported to {out_json}[/green]")
    return out_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=Path("data/arkitscenes/Validation/42446540"),
        help="Path to an ARKitScenes raw scene directory",
    )
    parser.add_argument(
        "--export-preview",
        type=Path,
        default=None,
        help="Optional directory to export a preview SceneMap (for Viser viewer)",
    )
    args = parser.parse_args()

    dataset = ARKitScenesDataset(args.scene_dir)
    summary = dataset.summary()

    table = Table(title=f"ARKitScenes Scene Summary: {dataset.scene_id}")
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    for k, v in summary.items():
        table.add_row(str(k), str(v))
    console.print(table)

    if dataset.gt_objects:
        counts = Counter(o.profile.category for o in dataset.gt_objects)
        cat_str = ", ".join(f"{k}({v})" for k, v in counts.most_common())
        console.print(f"[bold]GT 3D OBB categories ({len(dataset.gt_objects)} total):[/bold] {cat_str}")

    if len(dataset) > 0:
        sample_rgb = dataset[0].load_rgb()
        sharp = compute_sharpness(sample_rgb)
        console.print(f"Sample frame 0 shape={sample_rgb.shape}, Laplacian sharpness={sharp:.1f}")

    align = verify_depth_to_mesh_alignment(dataset)
    if align:
        atable = Table(title="RGB-D Backprojection vs GT Mesh Alignment Sanity Check")
        atable.add_column("Metric", style="bold green")
        atable.add_column("Value")
        for k, v in align.items():
            atable.add_row(k, f"{v:.4f}")
        console.print(atable)

    if args.export_preview is not None:
        export_preview_map(dataset, args.export_preview)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
