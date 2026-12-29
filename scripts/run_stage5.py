#!/usr/bin/env python3
"""Run Stage 5: Architectural Shell (Walls/Floor/Ceiling/Doors/Windows), Built-in Elevations &
Large Furniture Consolidation, Ground Polylines, Unified 3D GLB, CAD Blueprint & 3D Overview.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import trimesh

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.pipeline.spatiallm_runner import (
    estimate_manhattan_yaw,
    fuse_rgbd_room_pointcloud,
    run_spatiallm_inference,
)
from scenedex.pipeline.stage5_structure import (
    _snap_walls_orthogonal_manhattan,
    build_structure_planes,
    export_complete_scene_glb,
    extract_builtin_elevations_and_fixtures,
    extract_ground_polylines,
    render_floorplan_blueprint,
    render_stage5_3d_overview,
    world_to_manhattan,
)
from scenedex.schema import SceneMap


def main() -> None:
    parser = argparse.ArgumentParser(description="SceneDex Stage 5 architectural & large-furniture mapping.")
    parser.add_argument("--scene-dir", type=Path, default=Path("data/arkitscenes/Validation/42446540"))
    parser.add_argument("--stage2-map", type=Path, default=Path("result/stage2_42446540_vga/scene_graph.json"))
    parser.add_argument("--stage4-map-dir", type=Path, default=Path("result/stage4_42446540/scene_map"))
    parser.add_argument("--spatiallm-dir", type=Path, default=Path("playground/Pretrained/SpatialLM1.1-Llama-1B"))
    parser.add_argument("--out-dir", type=Path, default=Path("result/stage5_42446540"))
    parser.add_argument("--force-spatiallm", action="store_true", help="Re-run SpatialLM even if cached JSON exists.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    map_out_dir = args.out_dir / "scene_map"
    map_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fuse or load dense RGB-D room point cloud
    ply_path = args.out_dir / "room_rgbd_fused.ply"
    if ply_path.is_file():
        pc = trimesh.load(str(ply_path), process=False)
        pts = np.asarray(pc.vertices, dtype=np.float32)
        cols = np.asarray(pc.colors, dtype=np.uint8)[:, :3]
        print(f"[stage5] Loaded cached RGB-D point cloud: {len(pts)} pts", flush=True)
    else:
        pts, cols = fuse_rgbd_room_pointcloud(
            args.scene_dir,
            num_keyframes=180,
            voxel_size_m=0.02,
            out_ply=ply_path,
        )
        print(f"[stage5] Fused RGB-D point cloud: {len(pts)} pts", flush=True)

    # Load camera positions (used for interior room verification & walkable path)
    ds = ARKitScenesDataset(args.scene_dir, rgb_stream="vga_wide", prefer_highres_depth=False, max_pose_time_diff_s=0.15)
    cam_indices = np.linspace(0, len(ds) - 1, min(180, len(ds)), dtype=int)
    cam_xyz = np.array([ds[int(i)].pose_c2w[:3, 3] for i in cam_indices], dtype=np.float64)

    # 2. SpatialLM1.1 layout inference (arch + targeted large furniture)
    arch_cache = args.out_dir / "spatiallm_arch.json"
    obj_cache = args.out_dir / "spatiallm_obj.json"
    if not args.force_spatiallm and arch_cache.is_file() and obj_cache.is_file():
        arch_data = json.loads(arch_cache.read_text())
        obj_data = json.loads(obj_cache.read_text())
        theta = float(arch_data["manhattan_yaw_rad"])
        print(f"[stage5] Loaded cached SpatialLM arch ({len(arch_data['walls'])} walls) & obj ({len(obj_data['bboxes'])} boxes)", flush=True)
    else:
        theta = estimate_manhattan_yaw(pts)
        res_arch = run_spatiallm_inference(
            pts, cols, model_dir=args.spatiallm_dir, manhattan_yaw_rad=theta, detect_type="arch", seed=42, temperature=0.3
        )
        cats = [
            "sofa", "coffee_table", "dining_table", "tv_cabinet", "wall_cabinet",
            "cupboard", "sideboard", "wardrobe", "washing_machine", "gas_stove",
            "sink", "range_hood", "curtain", "chair", "stool",
        ]
        res_obj = run_spatiallm_inference(
            pts, cols, model_dir=args.spatiallm_dir, manhattan_yaw_rad=theta, detect_type="object", categories=cats, seed=42, temperature=0.3
        )
        arch_data = {
            "manhattan_yaw_rad": theta,
            "walls": res_arch.walls,
            "doors": res_arch.doors,
            "windows": res_arch.windows,
            "world_language": res_arch.world_language,
        }
        obj_data = {
            "manhattan_yaw_rad": theta,
            "bboxes": res_obj.bboxes,
            "world_language": res_obj.world_language,
        }
        arch_cache.write_text(json.dumps(arch_data, indent=2), encoding="utf-8")
        obj_cache.write_text(json.dumps(obj_data, indent=2), encoding="utf-8")
        print(f"[stage5] SpatialLM done: {len(arch_data['walls'])} walls, {len(obj_data['bboxes'])} large-furniture boxes", flush=True)

    # 3. Geometric wall verification, LiDAR snapping, and door/window opening extraction
    pts_m = world_to_manhattan(pts.astype(np.float64), theta)
    cam_m = world_to_manhattan(cam_xyz, theta)[:, :2]
    walls, interior_poly, z_floor, z_ceil = _snap_walls_orthogonal_manhattan(
        arch_data["walls"], pts_m, theta, cam_xy_m=cam_m
    )
    structures = build_structure_planes(walls, interior_poly, z_floor, z_ceil, theta)
    print(
        f"[stage5] Verified interior shell: area={interior_poly.area:.2f} m², "
        f"floor={z_floor:.3f}m, ceil={z_ceil:.3f}m (H={z_ceil-z_floor:.2f}m), "
        f"structures={len(structures)} ({[s.label for s in structures]})",
        flush=True,
    )

    # 4. Copy Stage 4+3 verified SceneMap assets cleanly (symlink/copy objects dir) & add Stage 5 fixtures
    stage4_map = SceneMap.load(args.stage4_map_dir)
    out_assets_dir = map_out_dir / "assets"
    out_assets_dir.mkdir(parents=True, exist_ok=True)
    src_obj_assets = args.stage4_map_dir / "assets" / "objects"
    dst_obj_assets = out_assets_dir / "objects"
    if not dst_obj_assets.exists() and src_obj_assets.exists():
        dst_obj_assets.symlink_to(src_obj_assets.resolve())

    struct_assets_dir = out_assets_dir / "structures"
    recovered_fixtures, _ = extract_builtin_elevations_and_fixtures(
        args.stage2_map,
        stage4_map,
        pts_m,
        cols,
        walls,
        interior_poly,
        z_floor,
        theta,
        struct_assets_dir,
    )
    print(f"[stage5] Recovered {len(recovered_fixtures)} architectural elevations/fixtures:", flush=True)
    for fx in recovered_fixtures:
        print(f"   + {fx.instance_id:24s} | {fx.profile.fine_grained_name} | {(fx.extra or {}).get('name_zh', '')}", flush=True)

    # Assemble unified Stage 5 SceneMap
    unified_map = stage4_map.model_copy(deep=True)
    unified_map.objects = list(stage4_map.objects) + recovered_fixtures
    unified_map.structures = structures
    unified_map.ground_lines = extract_ground_polylines(
        walls, interior_poly, unified_map.objects, z_floor, theta, cam_xyz=cam_xyz
    )
    # Link fused RGB-D point cloud inside scene_map/geometry/
    geom_dir = map_out_dir / "geometry"
    geom_dir.mkdir(parents=True, exist_ok=True)
    pcd_link = geom_dir / "room_rgbd_fused.ply"
    if not pcd_link.exists():
        pcd_link.symlink_to(ply_path.resolve())
    unified_map.room_pointcloud_path = "geometry/room_rgbd_fused.ply"
    unified_map.metadata = dict(unified_map.metadata or {})
    unified_map.metadata.update(
        {
            "stage": "stage5_complete_structured_map",
            "stage5_manhattan_yaw_deg": round(math.degrees(theta), 2),
            "stage5_floor_z_m": round(z_floor, 3),
            "stage5_ceiling_z_m": round(z_ceil, 3),
            "stage5_room_area_m2": round(float(interior_poly.area), 2),
            "stage5_num_walls": sum(1 for s in structures if s.label == "wall"),
            "stage5_num_doors": sum(1 for s in structures if s.label == "door"),
            "stage5_num_windows": sum(1 for s in structures if s.label == "window"),
            "stage5_num_builtin_fixtures": len(recovered_fixtures),
            "stage5_total_objects": len(unified_map.objects),
            "stage5_num_ground_lines": len(unified_map.ground_lines),
        }
    )

    sg_path = unified_map.save(map_out_dir)
    # Re-validate via Pydantic round-trip
    SceneMap.load(map_out_dir)

    # 5. Export unified 3D GLB, 2D CAD Blueprint, and 4-View 3D Overview
    glb_path = export_complete_scene_glb(
        unified_map, map_out_dir, walls, interior_poly, z_floor, theta, args.out_dir / "scene_stage5_complete.glb"
    )
    bp_path = render_floorplan_blueprint(
        unified_map, walls, interior_poly, pts_m, z_floor, theta, args.out_dir / "stage5_floorplan_blueprint.png"
    )
    ov_path = render_stage5_3d_overview(
        unified_map, map_out_dir, walls, interior_poly, z_floor, z_ceil, theta, args.out_dir / "stage5_3d_overview.jpg"
    )

    # Save structured summary report JSON
    report = {
        "scene_id": unified_map.scene_id,
        "room_area_m2": round(float(interior_poly.area), 2),
        "floor_z_m": round(z_floor, 3),
        "ceiling_z_m": round(z_ceil, 3),
        "ceiling_height_m": round(z_ceil - z_floor, 3),
        "manhattan_yaw_deg": round(math.degrees(theta), 2),
        "walls": [
            {
                "wall_id": w.wall_id,
                "length_m": round(float(np.linalg.norm(w.b_m - w.a_m)), 2),
                "support_pts": w.support_pts,
                "coverage": round(w.coverage, 3),
                "opening_type": w.opening_type,
                "opening_width_m": round(w.opening_t1 - w.opening_t0, 2) if w.opening_type else 0.0,
            }
            for w in walls
        ],
        "recovered_builtin_fixtures": [
            {
                "instance_id": f.instance_id,
                "fine_grained_name": f.profile.fine_grained_name,
                "name_zh": (f.extra or {}).get("name_zh", ""),
                "role": (f.extra or {}).get("stage5_role", ""),
                "size_m": [round(v, 2) for v in f.obb.extent],
                "mesh_path": f.mesh_path,
            }
            for f in recovered_fixtures
        ],
        "spatiallm_large_furniture_boxes": obj_data["bboxes"],
        "stage4_verified_objects": len(stage4_map.objects),
        "total_unified_objects": len(unified_map.objects),
        "ground_polylines": len(unified_map.ground_lines),
        "outputs": {
            "scene_graph": str(sg_path),
            "complete_glb": str(glb_path),
            "blueprint_png": str(bp_path),
            "overview_3d_jpg": str(ov_path),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "stage5_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[stage5 DONE in {time.perf_counter()-t0:.1f}s] "
        f"SG={sg_path} | GLB={glb_path} ({glb_path.stat().st_size/1e6:.1f} MB) | "
        f"BP={bp_path} | 3D={ov_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
