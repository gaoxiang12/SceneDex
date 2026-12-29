#!/usr/bin/env python3
"""Merge Stage 4 localized complete 3D meshes into a SceneMap and render crisp AR comparison clips."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import trimesh

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.schema import OBB3D, SceneMap
from scenedex.viz.ar_video import render_ar_overlay_video


def _obb_from_mesh(mesh_world: trimesh.Trimesh, T_world_obj: np.ndarray) -> OBB3D:
    """Compute tight gravity-friendly OBB from the localized complete 3D mesh."""
    R = np.asarray(T_world_obj[:3, :3], dtype=np.float64)
    # Project world mesh vertices into object local frame to get exact tight local extents
    verts_w = np.asarray(mesh_world.vertices, dtype=np.float64)
    t = np.asarray(T_world_obj[:3, 3], dtype=np.float64)
    local = (verts_w - t[None, :]) @ R
    lo = local.min(axis=0)
    hi = local.max(axis=0)
    local_mid = 0.5 * (lo + hi)
    center_w = t + R @ local_mid
    extent = np.maximum(hi - lo, 0.02)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return OBB3D(
        center=center_w.tolist(),
        extent=extent.tolist(),
        rotation=R.tolist(),
        yaw_rad=yaw,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 4 SceneMap and render AR comparison video.")
    parser.add_argument("--stage2-map", type=Path, default=Path("result/stage2_42446540_vga"))
    parser.add_argument("--stage4-dir", type=Path, default=Path("result/stage4_poc_42446540"))
    parser.add_argument("--scene-dir", type=Path, default=Path("data/arkitscenes/Validation/42446540"))
    parser.add_argument("--start-frame", type=int, default=2280)
    parser.add_argument("--end-frame", type=int, default=2520)
    parser.add_argument("--compare-frame", type=int, default=2438)
    args = parser.parse_args()

    out_map = args.stage4_dir / "scene_map"
    out_map.mkdir(parents=True, exist_ok=True)
    # Copy assets/ directory symlink or structure so all untouched Stage 2 objects remain loadable
    dst_assets = out_map / "assets"
    if not dst_assets.exists():
        shutil.copytree(args.stage2_map / "assets", dst_assets, symlinks=True)

    scene_map = SceneMap.load(args.stage2_map)
    loc_root = args.stage4_dir / "localized"
    upgraded_ids: list[str] = []

    for obj in scene_map.objects:
        pose_json = loc_root / obj.instance_id / "pose_result.json"
        if not pose_json.is_file():
            continue
        meta = json.loads(pose_json.read_text())
        world_glb = Path(meta["world_mesh_glb"])
        canon_glb = Path(meta["canonical_mesh_glb"])
        if not world_glb.is_file():
            continue

        rel_world = f"assets/objects/{obj.instance_id}_stage4_world.glb"
        rel_canon = f"assets/objects/{obj.instance_id}_stage4_canonical.glb"
        shutil.copy2(world_glb, out_map / rel_world)
        if canon_glb.is_file():
            shutil.copy2(canon_glb, out_map / rel_canon)

        mesh_w = trimesh.load(str(out_map / rel_world), force="mesh", process=False)
        T_wo = np.asarray(meta["T_world_obj_m"], dtype=np.float64)
        obj.mesh_path = rel_world
        obj.obb = _obb_from_mesh(mesh_w, T_wo)
        obj.extra = dict(obj.extra or {})
        obj.extra.update(
            {
                "is_complete_mesh": True,
                "canonical_mesh_path": rel_canon,
                "T_world_obj_m": meta["T_world_obj_m"],
                "stage4_mv_mask_iou": meta["final_multiview_mask_iou"],
                "stage4_metric6d_score": meta["metric6d_pass2_score"],
                "stage4_generator": "Hunyuan3D-2.1",
                "stage4_localizer": "Metric6D-Omni-HPlus-Soup",
            }
        )
        obj.profile.description = (
            f"Stage 4 complete 3D mesh (Hunyuan3D-2.1 + Metric6D 6DoF, "
            f"MV mask IoU={meta['final_multiview_mask_iou']:.3f}, "
            f"size={meta['extents_m'][0]:.2f}x{meta['extents_m'][1]:.2f}x{meta['extents_m'][2]:.2f}m)."
        )
        upgraded_ids.append(obj.instance_id)
        print(f"[stage4_build] Upgraded {obj.instance_id} -> {rel_world} (IoU={meta['final_multiview_mask_iou']:.3f})")

    scene_map.save(out_map)
    print(f"[stage4_build] Saved updated Stage 4 SceneMap to {out_map / 'scene_graph.json'}")

    ds = ARKitScenesDataset(str(args.scene_dir), rgb_stream="vga_wide")

    # 1. Focused Stage 4 clip highlighting ONLY the upgraded complete-mesh instances
    focused_mp4 = args.stage4_dir / "ar_stage4_focused_objects.mp4"
    focused_kf = args.stage4_dir / "preview_focused"
    render_ar_overlay_video(
        ds,
        out_map,
        focused_mp4,
        style="contour",
        fps=30.0,
        output_width=960,
        fill_alpha=0.14,
        save_keyframes_dir=focused_kf,
        num_preview_frames=6,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        only_instance_ids=set(upgraded_ids),
        hud_title="SceneDex Stage 4 (Hunyuan3D + Metric6D)",
    )
    print(f"[stage4_build] Rendered focused Stage 4 clip: {focused_mp4}")

    # 2. Full-scene clip (Stage 4 objects rendered as exact triangle meshes alongside other scene objects)
    full_mp4 = args.stage4_dir / "ar_stage4_kitchen_clip.mp4"
    full_kf = args.stage4_dir / "preview_kitchen"
    render_ar_overlay_video(
        ds,
        out_map,
        full_mp4,
        style="contour",
        fps=30.0,
        output_width=960,
        fill_alpha=0.14,
        save_keyframes_dir=full_kf,
        num_preview_frames=6,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        hud_title="SceneDex Stage 4 (Hunyuan3D + Metric6D)",
    )
    print(f"[stage4_build] Rendered full kitchen Stage 4 clip: {full_mp4}")

    # 3. Render exact Stage 2 vs Stage 4 side-by-side comparison at Frame 2438 (user's 1:21 screenshot!)
    s2_tmp = args.stage4_dir / "_tmp_s2_f2438.mp4"
    s4_tmp = args.stage4_dir / "_tmp_s4_f2438.mp4"
    s2_kf = args.stage4_dir / "_tmp_s2_kf"
    s4_kf = args.stage4_dir / "_tmp_s4_kf"
    render_ar_overlay_video(
        ds, args.stage2_map, s2_tmp, style="contour", fps=30.0, output_width=960,
        save_keyframes_dir=s2_kf, num_preview_frames=1,
        start_frame=args.compare_frame, end_frame=args.compare_frame + 1,
        only_instance_ids=set(upgraded_ids), hud_title="BEFORE: Stage 2 RGB-D Point Cloud Projection",
    )
    render_ar_overlay_video(
        ds, out_map, s4_tmp, style="contour", fps=30.0, output_width=960,
        save_keyframes_dir=s4_kf, num_preview_frames=1,
        start_frame=args.compare_frame, end_frame=args.compare_frame + 1,
        only_instance_ids=set(upgraded_ids), hud_title="AFTER: Stage 4 Complete 3D Mesh + Metric6D 6DoF",
    )
    img_s2 = cv2.imread(str(next(s2_kf.glob("*.jpg"))))
    img_s4 = cv2.imread(str(next(s4_kf.glob("*.jpg"))))
    if img_s2 is not None and img_s4 is not None:
        comp = np.concatenate([img_s2, img_s4], axis=1)
        comp_path = args.stage4_dir / f"before_after_frame_{args.compare_frame}.jpg"
        cv2.imwrite(str(comp_path), comp, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"[stage4_build] Saved before/after comparison: {comp_path}")
    # Cleanup temporary single-frame videos
    for p in (s2_tmp, s4_tmp):
        if p.exists():
            p.unlink()


if __name__ == "__main__":
    main()

