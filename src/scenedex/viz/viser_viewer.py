"""Interactive 3D semantic instance map viewer powered by Viser."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import viser

from scenedex.schema import OBB_EDGE_INDICES, ObjectInstance, SceneMap

# Distinct visually pleasant RGB colors for object categories
PALETTE: list[tuple[int, int, int]] = [
    (230, 85, 13),
    (49, 130, 189),
    (49, 163, 84),
    (117, 107, 177),
    (222, 45, 38),
    (253, 174, 107),
    (107, 174, 214),
    (116, 196, 118),
    (158, 154, 200),
    (231, 41, 138),
    (217, 95, 2),
    (27, 158, 119),
    (102, 166, 30),
    (230, 171, 2),
    (166, 118, 29),
]


def _category_color(category: str) -> tuple[int, int, int]:
    digest = hashlib.md5(category.encode("utf-8")).digest()
    return PALETTE[digest[0] % len(PALETTE)]


def _rotmat_to_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    xyzw = Rotation.from_matrix(rot).as_quat()
    return (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))


def _obb_wireframe_segments(obj: ObjectInstance) -> np.ndarray:
    corners = obj.obb.corners()
    segs = np.zeros((len(OBB_EDGE_INDICES), 2, 3), dtype=np.float32)
    for k, (i, j) in enumerate(OBB_EDGE_INDICES):
        segs[k, 0] = corners[i]
        segs[k, 1] = corners[j]
    return segs


def _format_object_markdown(obj: ObjectInstance, rank_idx: int) -> str:
    p = obj.profile
    c = obj.obb.center
    e = obj.obb.extent
    ex = obj.extra or {}
    yaw_deg = float(np.degrees(obj.obb.yaw_rad)) if obj.obb.yaw_rad is not None else None

    lines = [
        f"### #{rank_idx + 1} {p.fine_grained_name}",
        f"- **Instance ID**: `{obj.instance_id}`",
        f"- **Category**: `{p.category}` ({obj.mobility})",
        f"- **Source / Confidence**: `{p.source}` / `{p.confidence:.2f}`",
    ]
    if p.brand:
        lines.append(f"- **Brand**: {p.brand}")
    if p.contents:
        lines.append(f"- **Contents**: {p.contents}")
    if p.volume_estimate:
        lines.append(f"- **Volume**: {p.volume_estimate}")
    if p.ocr_text:
        ocr_joined = ", ".join(f"`{t}`" for t in p.ocr_text)
        lines.append(f"- **OCR Text**: {ocr_joined}")
    if p.color:
        lines.append(f"- **Color**: {', '.join(p.color)}")
    if p.material:
        lines.append(f"- **Material**: {p.material}")
    if p.state:
        lines.append(f"- **State**: {p.state}")
    if p.spatial_relation:
        lines.append(f"- **Spatial Relation**: {p.spatial_relation}")
    if p.description:
        lines.append(f"- **Description**: {p.description}")

    merged_views = ex.get("merged_views", len(obj.observed_frame_ids))
    n_pts = ex.get("num_points_3d")
    n_faces = ex.get("num_mesh_faces")
    votes = ex.get("label_votes")

    lines.extend(
        [
            "",
            "**Multi-View Clustering & 3D Model**",
            f"- **Merged Camera Views**: `{merged_views}` frames",
        ]
    )
    if votes and isinstance(votes, dict):
        vote_str = ", ".join(f"`{k}`×{v}" for k, v in list(votes.items())[:5])
        lines.append(f"- **Label Votes**: {vote_str}")
    if n_pts is not None:
        lines.append(f"- **3D Points / Mesh Faces**: `{n_pts}` pts / `{n_faces or 0}` faces")
    if obj.mesh_path:
        lines.append(f"- **3D Mesh**: `{obj.mesh_path}`")
    if obj.pointcloud_path:
        lines.append(f"- **3D Point Cloud**: `{obj.pointcloud_path}`")

    lines.extend(
        [
            "",
            "**3D Bounding Box (World Frame, meters)**",
            f"- **Center**: `({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})`",
            f"- **Size (L × W × H)**: `({e[0]:.2f} × {e[1]:.2f} × {e[2]:.2f}) m`",
            f"- **Yaw**: `{yaw_deg:.1f}°`" if yaw_deg is not None else "- **Yaw**: `N/A`",
        ]
    )
    return "\n".join(lines)


def _matches_filter(obj: ObjectInstance, query: str, category_filter: str) -> bool:
    if category_filter and category_filter != "(all)":
        if obj.profile.category.strip().lower() != category_filter.strip().lower():
            return False
    q = query.strip().lower()
    if not q:
        return True
    p = obj.profile
    haystack = " ".join(
        filter(
            None,
            [
                obj.instance_id,
                p.category,
                p.fine_grained_name,
                p.brand,
                p.contents,
                p.material,
                p.state,
                p.spatial_relation,
                p.description,
                " ".join(p.ocr_text),
                " ".join(p.color),
            ],
        )
    ).lower()
    return all(tok in haystack for tok in q.split())


def _load_rgb_image(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_trimesh_as_mesh(path: Path) -> trimesh.Trimesh | None:
    if not path.exists():
        return None
    loaded = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices) > 0:
        return loaded
    return None


def _load_pointcloud_arrays(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    pc = trimesh.load(str(path), process=False)
    pts = np.asarray(getattr(pc, "vertices", []), dtype=np.float32)
    if len(pts) == 0:
        return None
    raw_c = getattr(pc, "colors", None)
    if raw_c is not None and len(raw_c) == len(pts):
        cols = np.asarray(raw_c[:, :3], dtype=np.uint8)
    else:
        cols = np.full((len(pts), 3), 180, dtype=np.uint8)
    return pts, cols


def build_viewer_server(
    map_dir: str | Path,
    host: str = "0.0.0.0",
    port: int = 8080,
    cuda_device: str | None = None,
) -> viser.ViserServer:
    """Create and populate a Viser 3D web server displaying a SceneDex SceneMap."""
    map_path = Path(map_dir)
    scene_map = SceneMap.load(map_path)

    server = viser.ViserServer(host=host, port=port)
    server.scene.set_up_direction("+z")

    # Compute tight interior room bounds from object OBBs + cameras for clean Dollhouse cropping
    room_pts_ref: list[np.ndarray] = []
    for obj in scene_map.objects:
        room_pts_ref.append(obj.obb.corners())
    for cam in scene_map.cameras:
        room_pts_ref.append(np.asarray(cam.pose_c2w, dtype=np.float64)[:3, 3][None, :])
    if room_pts_ref:
        ref_arr = np.concatenate(room_pts_ref, axis=0)
        room_bbox_min = ref_arr.min(axis=0) - np.array([0.45, 0.45, 0.35])
        room_bbox_max = ref_arr.max(axis=0) + np.array([0.45, 0.45, 1.35])
    else:
        room_bbox_min = None
        room_bbox_max = None

    # 1. Room geometry (3DGS photorealistic layer + optional server-side CUDA Full-SH3 renderer + mesh fallback)
    gs_handle: Any = None
    gs_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    cuda_renderer: Any = None
    has_gs = False
    has_cuda_gs = False
    z_min_scene, z_max_scene = (
        (float(room_bbox_min[2]), float(room_bbox_max[2]))
        if room_bbox_min is not None and room_bbox_max is not None
        else (-1.5, 2.0)
    )
    if scene_map.room_gs_path:
        gs_file = map_path / scene_map.room_gs_path
        if gs_file.exists():
            from scenedex.pipeline.gs_builder import load_gaussians_for_viser

            gs_data = load_gaussians_for_viser(gs_file)
            centers, covs, rgbs, opacities = gs_data
            if room_bbox_min is None:
                z_min_scene = float(np.percentile(centers[:, 2], 1))
                z_max_scene = float(np.percentile(centers[:, 2], 99.5))

            try:
                import torch

                if torch.cuda.is_available():
                    from scenedex.pipeline.gs_builder import CudaGSplatRenderer

                    chosen_dev = cuda_device
                    if chosen_dev is None:
                        best_gpu = max(
                            range(torch.cuda.device_count()),
                            key=lambda i: torch.cuda.mem_get_info(i)[0],
                        )
                        chosen_dev = f"cuda:{best_gpu}"
                    cuda_renderer = CudaGSplatRenderer(gs_file, device=chosen_dev)
                    has_cuda_gs = True
                    print(
                        f"[Viser] Enabled server-side HD CUDA 3DGS renderer on {chosen_dev} "
                        f"(SH={cuda_renderer.sh_degree}, N={len(cuda_renderer.means):,})"
                    )
            except Exception as exc:
                print(f"[Viser] Server CUDA 3DGS renderer unavailable, falling back to WebGL: {exc}")

            gs_handle = server.scene.add_gaussian_splats(
                name="/room/gaussian_splats",
                centers=centers,
                covariances=covs,
                rgbs=rgbs,
                opacities=opacities,
                visible=not has_cuda_gs,
            )
            has_gs = True

    room_handle: Any = None
    if scene_map.room_mesh_path:
        mesh = _load_trimesh_as_mesh(map_path / scene_map.room_mesh_path)
        if mesh is not None:
            room_handle = server.scene.add_mesh_trimesh(
                name="/room/mesh",
                mesh=mesh,
                visible=not has_gs,
            )
    elif scene_map.room_pointcloud_path:
        arrs = _load_pointcloud_arrays(map_path / scene_map.room_pointcloud_path)
        if arrs is not None:
            pts, cols = arrs
            room_handle = server.scene.add_point_cloud(
                name="/room/pointcloud",
                points=pts,
                colors=cols,
                point_size=0.015,
                visible=not has_gs,
            )

    # 2. Architectural structures (walls/floor/doors/windows)
    struct_handles: list[Any] = []
    for st in scene_map.structures:
        if len(st.polygon_3d) >= 3:
            pts = np.asarray(st.polygon_3d, dtype=np.float32)
            faces = np.array([[0, i, i + 1] for i in range(1, len(pts) - 1)], dtype=np.int32)
            h = server.scene.add_mesh_simple(
                name=f"/structures/{st.plane_id}",
                vertices=pts,
                faces=faces,
                color=_category_color(st.label),
                opacity=0.28,
                side="double",
            )
            struct_handles.append(h)

    # 3. Ground polylines
    ground_handles: list[Any] = []
    for gl in scene_map.ground_lines:
        if len(gl.points_3d) >= 2:
            pts = np.asarray(gl.points_3d, dtype=np.float32)
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            if gl.closed and len(pts) >= 3:
                segs = np.concatenate(
                    [segs, np.array([[pts[-1], pts[0]]], dtype=np.float32)], axis=0
                )
            h = server.scene.add_line_segments(
                name=f"/ground_lines/{gl.line_id}",
                points=segs,
                colors=gl.color_rgb or (255, 220, 0),
                thickness=0.02,
                thickness_units="world",
            )
            ground_handles.append(h)

    # 4. Camera trajectory
    traj_handles: list[Any] = []
    if len(scene_map.cameras) >= 2:
        cam_pts = np.array(
            [np.asarray(c.pose_c2w, dtype=np.float32)[:3, 3] for c in scene_map.cameras],
            dtype=np.float32,
        )
        cam_segs = np.stack([cam_pts[:-1], cam_pts[1:]], axis=1)
        traj_handles.append(
            server.scene.add_line_segments(
                name="/cameras/trajectory",
                points=cam_segs,
                colors=(50, 220, 255),
                thickness=0.015,
                thickness_units="world",
                visible=False,
            )
        )

    # 5. Object instances (3D OBB wireframe + clickable box + label + per-object 3D mesh & pointcloud)
    obj_by_id: dict[str, ObjectInstance] = {}
    obj_rank: dict[str, int] = {}
    wire_handles: dict[str, Any] = {}
    box_handles: dict[str, Any] = {}
    label_handles: dict[str, Any] = {}
    obj_mesh_handles: dict[str, Any] = {}
    obj_pcd_handles: dict[str, Any] = {}
    base_colors: dict[str, tuple[int, int, int]] = {}

    has_any_obj_mesh = False
    has_any_obj_pcd = False

    for idx, obj in enumerate(scene_map.objects):
        oid = obj.instance_id
        obj_by_id[oid] = obj
        obj_rank[oid] = idx
        color = _category_color(obj.profile.category)
        base_colors[oid] = color

        segs = _obb_wireframe_segments(obj)
        wire_handles[oid] = server.scene.add_line_segments(
            name=f"/objects/{oid}/wireframe",
            points=segs,
            colors=color,
            thickness=0.012,
            thickness_units="world",
        )

        rot = obj.obb.rotation_matrix()
        wxyz = _rotmat_to_wxyz(rot)
        box_h = server.scene.add_box(
            name=f"/objects/{oid}/box",
            color=color,
            dimensions=obj.obb.extent,
            wxyz=wxyz,
            position=obj.obb.center,
            opacity=0.14,
            cast_shadow=False,
            receive_shadow=False,
        )
        box_handles[oid] = box_h

        if obj.mesh_path:
            omesh = _load_trimesh_as_mesh(map_path / obj.mesh_path)
            if omesh is not None:
                has_any_obj_mesh = True
                obj_mesh_handles[oid] = server.scene.add_mesh_trimesh(
                    name=f"/objects/{oid}/mesh",
                    mesh=omesh,
                    visible=True,
                )

        if obj.pointcloud_path:
            arrs = _load_pointcloud_arrays(map_path / obj.pointcloud_path)
            if arrs is not None:
                has_any_obj_pcd = True
                op_pts, op_cols = arrs
                obj_pcd_handles[oid] = server.scene.add_point_cloud(
                    name=f"/objects/{oid}/pcd",
                    points=op_pts,
                    colors=op_cols,
                    point_size=0.016,
                    visible=False,
                )

        corners = obj.obb.corners()
        top_pos = (
            float(obj.obb.center[0]),
            float(obj.obb.center[1]),
            float(np.max(corners[:, 2]) + 0.08),
        )
        n_views = (obj.extra or {}).get("merged_views", len(obj.observed_frame_ids))
        short_text = f"#{idx + 1} {obj.profile.fine_grained_name} ({n_views}v)"
        if len(short_text) > 32:
            short_text = short_text[:31] + "…"
        label_handles[oid] = server.scene.add_label(
            name=f"/objects/{oid}/label",
            text=short_text,
            position=top_pos,
            font_screen_scale=0.82,
            anchor="bottom-center",
        )

    # --- Sidebar GUI ---
    category_counts = Counter(obj.profile.category for obj in scene_map.objects)
    cat_summary = ", ".join(f"`{k}`×{v}" for k, v in category_counts.most_common(12))

    server.gui.add_markdown(
        "\n".join(
            [
                f"## SceneDex 3D Map: `{scene_map.scene_id}`",
                f"- **Dataset**: `{scene_map.dataset}` | **Stage**: `{scene_map.metadata.get('stage', 'preview')}`",
                f"- **Clustered Object Instances**: **{len(scene_map.objects)}** ({len(category_counts)} categories)",
                f"- **Structures**: **{len(scene_map.structures)}** | **Ground Lines**: **{len(scene_map.ground_lines)}**",
                f"- **Categories**: {cat_summary}" if cat_summary else "",
            ]
        )
    )

    with server.gui.add_folder("Layers & 3D Models", expand_by_default=True):
        cb_cuda_gs = server.gui.add_checkbox(
            "HD CUDA 3DGS (Full SH3)",
            initial_value=has_cuda_gs,
            disabled=not has_cuda_gs,
        )
        cb_gs = server.gui.add_checkbox(
            "WebGL 3DGS (Client Splat)",
            initial_value=has_gs and not has_cuda_gs,
            disabled=not has_gs,
        )
        cb_dollhouse = server.gui.add_checkbox(
            "Clip Ceiling (Dollhouse)", initial_value=False, disabled=not has_gs
        )
        slider_z_clip = server.gui.add_slider(
            "Ceiling Z Cut (m)",
            min=round(z_min_scene + 0.3, 2),
            max=round(z_max_scene + 0.1, 2),
            step=0.05,
            initial_value=round(z_max_scene - 0.55, 2),
            disabled=not has_gs,
        )
        cb_room = server.gui.add_checkbox("Coarse Room Mesh", initial_value=not has_gs)
        cb_obj_mesh = server.gui.add_checkbox(
            "Object 3D Meshes (.glb)", initial_value=has_any_obj_mesh
        )
        cb_obj_pcd = server.gui.add_checkbox(
            "Object 3D Point Clouds (.ply)", initial_value=False
        )
        cb_isolate = server.gui.add_checkbox(
            "Isolate Selected Object 3D Model", initial_value=False
        )
        cb_wire = server.gui.add_checkbox("3D OBB Wireframes", initial_value=True)
        cb_fill = server.gui.add_checkbox("Clickable Box Fill", initial_value=True)
        cb_labels = server.gui.add_checkbox("3D Labels", initial_value=True)
        cb_struct = server.gui.add_checkbox("Building Structures", initial_value=True)
        cb_ground = server.gui.add_checkbox("Ground Lines", initial_value=True)
        cb_traj = server.gui.add_checkbox("Camera Trajectory", initial_value=False)

    btn_interior = server.gui.add_button(
        "Step Inside Room (Next Keyframe View)",
        disabled=len(scene_map.cameras) == 0,
    )

    cat_options = ["(all)"] + [f"{k} ({v})" for k, v in category_counts.most_common()]
    cat_opt_to_name = {"(all)": "(all)"}
    for k, v in category_counts.most_common():
        cat_opt_to_name[f"{k} ({v})"] = k

    cat_dropdown = server.gui.add_dropdown(
        "Filter by Category (Same Class 3D)",
        options=cat_options,
        initial_value="(all)",
    )
    search_box = server.gui.add_text("Search Objects", initial_value="")
    match_count_md = server.gui.add_markdown(
        f"Showing **{len(scene_map.objects)} / {len(scene_map.objects)}** instances"
    )

    option_to_id: dict[str, str] = {}
    id_to_option: dict[str, str] = {}
    all_options: list[str] = []
    for idx, obj in enumerate(scene_map.objects):
        n_views = (obj.extra or {}).get("merged_views", len(obj.observed_frame_ids))
        opt = f"#{idx + 1:02d} {obj.profile.fine_grained_name} ({n_views}v) [{obj.instance_id}]"
        option_to_id[opt] = obj.instance_id
        id_to_option[obj.instance_id] = opt
        all_options.append(opt)

    dropdown = server.gui.add_dropdown(
        "Select Instance",
        options=all_options if all_options else ["(none)"],
        initial_value=all_options[0] if all_options else "(none)",
    )
    btn_focus = server.gui.add_button("Focus Camera on Selected")

    with server.gui.add_folder("Selected Instance Details & Multi-View Crops", expand_by_default=True):
        detail_md = server.gui.add_markdown("_Click any 3D box or pick an instance above._")
        placeholder = np.full((180, 240, 3), 30, dtype=np.uint8)
        img_context = server.gui.add_image(placeholder, label="Context View (SAM 3 Contour)")
        img_crops = [
            server.gui.add_image(placeholder, label=f"Clustered View #{k + 1}")
            for k in range(3)
        ]

    selected_id: dict[str, str | None] = {
        "value": scene_map.objects[0].instance_id if scene_map.objects else None
    }
    syncing_dropdown = {"flag": False}
    gs_handle_box: dict[str, Any] = {"handle": gs_handle}
    cam_cycle = {"idx": 0}
    cuda_render_lock = threading.Lock()
    client_dirty_ts: dict[int, float] = {}
    client_hd_done: dict[int, bool] = {}

    def _render_cuda_for_client(client: Any, max_width: int = 1280, jpeg_quality: int = 92) -> None:
        if cuda_renderer is None:
            return
        isolate = cb_isolate.value and (selected_id["value"] is not None)
        if not cb_cuda_gs.value or isolate:
            client.scene.set_background_image(None)
            return
        cam = client.camera
        aspect = float(cam.aspect) if cam.aspect > 0.1 else 16.0 / 9.0
        fov = float(cam.fov) if cam.fov > 0.05 else float(np.radians(60.0))
        w = max(320, int(max_width))
        h = max(240, int(round(w / aspect)))
        fy = (h * 0.5) / np.tan(fov * 0.5)
        K = np.array([[fy, 0.0, w * 0.5], [0.0, fy, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        wxyz = np.asarray(cam.wxyz, dtype=np.float64)
        rot = Rotation.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()
        pose_c2w = np.eye(4, dtype=np.float64)
        pose_c2w[:3, :3] = rot
        pose_c2w[:3, 3] = np.asarray(cam.position, dtype=np.float64)

        z_clip = float(slider_z_clip.value) if cb_dollhouse.value else None
        bmin = room_bbox_min if cb_dollhouse.value else None
        bmax = room_bbox_max if cb_dollhouse.value else None
        max_sc = 0.08 if cb_dollhouse.value else None
        with cuda_render_lock:
            rgb, depth = cuda_renderer.render(
                pose_c2w,
                K,
                w,
                h,
                z_clip_max=z_clip,
                bbox_min=bmin,
                bbox_max=bmax,
                max_scale_clip=max_sc,
            )
        depth_clipped = np.clip(depth, 0.0, 160.0)
        client.scene.set_background_image(
            rgb, format="jpeg", jpeg_quality=jpeg_quality, depth=depth_clipped
        )

    def _mark_all_clients_dirty() -> None:
        now = time.monotonic()
        for cid in list(server.get_clients().keys()):
            client_dirty_ts[cid] = now
            client_hd_done[cid] = False

    if has_cuda_gs:
        def _cuda_render_loop() -> None:
            while True:
                time.sleep(0.03)
                try:
                    clients = dict(server.get_clients())
                except Exception:
                    break
                now = time.monotonic()
                for cid, client in clients.items():
                    last_t = client_dirty_ts.get(cid)
                    if last_t is None:
                        continue
                    dt = now - last_t
                    try:
                        if dt < 0.12:
                            # Fast interactive drag preview
                            _render_cuda_for_client(client, max_width=864, jpeg_quality=82)
                            client_hd_done[cid] = False
                        elif not client_hd_done.get(cid, False):
                            # Crisp HD render once camera settles
                            _render_cuda_for_client(client, max_width=1440, jpeg_quality=93)
                            client_hd_done[cid] = True
                    except Exception:
                        client_dirty_ts.pop(cid, None)

        threading.Thread(target=_cuda_render_loop, daemon=True).start()

    def rebuild_gs_clip() -> None:
        if gs_data is None:
            return
        centers, covs, rgbs, opacities = gs_data
        if cb_dollhouse.value:
            mask = centers[:, 2] <= float(slider_z_clip.value)
            if room_bbox_min is not None and room_bbox_max is not None:
                mask = mask & ((centers >= room_bbox_min) & (centers <= room_bbox_max)).all(axis=-1)
            if np.any(mask):
                centers, covs, rgbs, opacities = (
                    centers[mask],
                    covs[mask],
                    rgbs[mask],
                    opacities[mask],
                )
        gs_handle_box["handle"] = server.scene.add_gaussian_splats(
            name="/room/gaussian_splats",
            centers=centers,
            covariances=covs,
            rgbs=rgbs,
            opacities=opacities,
            visible=cb_gs.value and not (cb_isolate.value and selected_id["value"] is not None),
        )
        _mark_all_clients_dirty()

    def _set_client_to_keyframe(client: Any, kf_idx: int) -> None:
        if not scene_map.cameras:
            return
        pose = np.asarray(
            scene_map.cameras[kf_idx % len(scene_map.cameras)].pose_c2w, dtype=np.float64
        )
        pos = pose[:3, 3]
        forward = pose[:3, 2]  # OpenCV +Z forward
        look_at = pos + forward * 2.0
        client.camera.position = tuple(float(v) for v in pos)
        client.camera.look_at = tuple(float(v) for v in look_at)
        client_dirty_ts[client.client_id] = time.monotonic()
        client_hd_done[client.client_id] = False

    @server.on_client_connect
    def _on_connect(client: Any) -> None:
        if scene_map.cameras:
            _set_client_to_keyframe(client, 0)
        client_dirty_ts[client.client_id] = time.monotonic()
        client_hd_done[client.client_id] = False

        @client.camera.on_update
        def _on_cam_update(_cam: Any) -> None:
            client_dirty_ts[client.client_id] = time.monotonic()
            client_hd_done[client.client_id] = False

    @server.on_client_disconnect
    def _on_disconnect(client: Any) -> None:
        client_dirty_ts.pop(client.client_id, None)
        client_hd_done.pop(client.client_id, None)

    def refresh_visibility_and_highlights() -> None:
        query = search_box.value
        cat_filter = cat_opt_to_name.get(cat_dropdown.value, "(all)")
        matched_ids = {
            obj.instance_id
            for obj in scene_map.objects
            if _matches_filter(obj, query, cat_filter)
        }
        match_count_md.content = (
            f"Showing **{len(matched_ids)} / {len(scene_map.objects)}** instances"
        )
        cur_sel = selected_id["value"]
        isolate = cb_isolate.value and (cur_sel is not None)

        if gs_handle_box["handle"] is not None:
            gs_handle_box["handle"].visible = cb_gs.value and not isolate
        if room_handle is not None:
            room_handle.visible = cb_room.value and not isolate
        if has_cuda_gs:
            _mark_all_clients_dirty()
        for h in struct_handles:
            h.visible = cb_struct.value and not isolate
        for h in ground_handles:
            h.visible = cb_ground.value and not isolate
        for h in traj_handles:
            h.visible = cb_traj.value and not isolate

        for oid in obj_by_id:
            is_match = oid in matched_ids
            is_sel = oid == cur_sel
            show_this = is_sel if isolate else is_match

            wire_handles[oid].visible = cb_wire.value and show_this
            box_handles[oid].visible = cb_fill.value and show_this and not isolate
            label_handles[oid].visible = cb_labels.value and show_this

            if oid in obj_mesh_handles:
                obj_mesh_handles[oid].visible = (cb_obj_mesh.value or isolate) and show_this
            if oid in obj_pcd_handles:
                obj_pcd_handles[oid].visible = cb_obj_pcd.value and show_this

            if is_sel:
                box_handles[oid].color = (255, 235, 59)
                box_handles[oid].opacity = 0.35
            else:
                box_handles[oid].color = base_colors[oid]
                box_handles[oid].opacity = 0.10 if cur_sel else 0.14

    def select_instance(oid: str, update_dropdown: bool = True) -> None:
        if oid not in obj_by_id:
            return
        selected_id["value"] = oid
        obj = obj_by_id[oid]
        detail_md.content = _format_object_markdown(obj, obj_rank[oid])

        if update_dropdown and oid in id_to_option:
            syncing_dropdown["flag"] = True
            try:
                dropdown.value = id_to_option[oid]
            finally:
                syncing_dropdown["flag"] = False

        ctx_img = (
            _load_rgb_image(map_path / obj.context_image_path)
            if obj.context_image_path
            else None
        )
        img_context.image = ctx_img if ctx_img is not None else placeholder
        img_context.visible = ctx_img is not None

        for k, widget in enumerate(img_crops):
            if k < len(obj.crop_image_paths):
                c_img = _load_rgb_image(map_path / obj.crop_image_paths[k])
                if c_img is not None:
                    widget.image = c_img
                    widget.visible = True
                    continue
            widget.visible = False

        refresh_visibility_and_highlights()

    # Wire up 3D box click callbacks
    for oid, box_h in box_handles.items():
        def _make_click_cb(target_oid: str):
            def _on_click(_event: Any) -> None:
                select_instance(target_oid, update_dropdown=True)
            return _on_click
        box_h.on_click(_make_click_cb(oid))

    @dropdown.on_update
    def _on_dropdown(_event: Any) -> None:
        if syncing_dropdown["flag"]:
            return
        oid = option_to_id.get(dropdown.value)
        if oid is not None:
            select_instance(oid, update_dropdown=False)

    @btn_focus.on_click
    def _on_focus(_event: Any) -> None:
        oid = selected_id["value"]
        if oid is None or oid not in obj_by_id:
            return
        obj = obj_by_id[oid]
        center = obj.obb.center_array()
        radius = float(np.linalg.norm(obj.obb.extent_array()))
        cam_pos = center + np.array(
            [radius * 1.4 + 0.8, radius * 1.4 + 0.8, max(0.8, radius * 0.8)]
        )
        for client in server.get_clients().values():
            client.camera.position = tuple(float(v) for v in cam_pos)
            client.camera.look_at = tuple(float(v) for v in center)

    @btn_interior.on_click
    def _on_interior(_event: Any) -> None:
        if not scene_map.cameras:
            return
        idx = cam_cycle["idx"] % len(scene_map.cameras)
        cam_cycle["idx"] += 1
        for client in server.get_clients().values():
            _set_client_to_keyframe(client, idx)

    cb_dollhouse.on_update(lambda _e: rebuild_gs_clip())
    slider_z_clip.on_update(lambda _e: rebuild_gs_clip() if cb_dollhouse.value else None)

    for ctrl in (
        cb_cuda_gs,
        cb_gs,
        cb_room,
        cb_obj_mesh,
        cb_obj_pcd,
        cb_isolate,
        cb_wire,
        cb_fill,
        cb_labels,
        cb_struct,
        cb_ground,
        cb_traj,
        cat_dropdown,
        search_box,
    ):
        ctrl.on_update(lambda _e: refresh_visibility_and_highlights())

    if scene_map.objects:
        select_instance(scene_map.objects[0].instance_id, update_dropdown=True)
    else:
        refresh_visibility_and_highlights()

    return server


def run_viewer(
    map_dir: str | Path,
    host: str = "0.0.0.0",
    port: int = 8080,
    cuda_device: str | None = None,
) -> None:
    """Start an interactive Viser 3D web server displaying a SceneDex SceneMap."""
    server = build_viewer_server(
        map_dir=map_dir, host=host, port=port, cuda_device=cuda_device
    )
    print(f"Viser 3D Map Viewer running at http://{host}:{port} (Ctrl+C to stop)")
    server.sleep_forever()
