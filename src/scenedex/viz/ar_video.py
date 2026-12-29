"""Render detected 3D object instances onto native RGB video frames.

Supports:
- `contour` (default): Clean AR edge/silhouette highlighting projected from each object's
  purified 3D surface model with depth-aware Z-buffering and crisp anti-overlap pill labels
  (no cluttered 3D wireframe boxes).
- `box`: Near-plane clipped 3D oriented bounding box wireframes + labels.
- `both`: Highlighted edges plus subtle 3D OBB wireframes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from scenedex.datasets.base import BaseRGBDDataset
from scenedex.schema import OBB_EDGE_INDICES, ObjectInstance, SceneMap

# Distinct high-contrast RGB palette matching viser_viewer.py
PALETTE: list[tuple[int, int, int]] = [
    (255, 102, 26),
    (56, 152, 236),
    (54, 194, 98),
    (154, 128, 224),
    (242, 66, 54),
    (255, 193, 7),
    (0, 188, 212),
    (139, 195, 74),
    (233, 30, 99),
    (255, 138, 101),
    (38, 198, 218),
    (171, 71, 188),
    (255, 213, 79),
    (77, 182, 172),
    (121, 134, 203),
]


def _category_color_rgb(category: str) -> tuple[int, int, int]:
    digest = hashlib.md5(category.encode("utf-8")).digest()
    return PALETTE[digest[0] % len(PALETTE)]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _clip_segment_near_plane(
    p0: np.ndarray, p1: np.ndarray, z_near: float = 0.08
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip a 3D line segment in camera coordinates against z >= z_near."""
    z0, z1 = float(p0[2]), float(p1[2])
    if z0 < z_near and z1 < z_near:
        return None
    q0, q1 = p0.copy(), p1.copy()
    if z0 < z_near:
        t = (z_near - z0) / max(z1 - z0, 1e-8)
        q0 = p0 + t * (p1 - p0)
    elif z1 < z_near:
        t = (z_near - z1) / max(z0 - z1, 1e-8)
        q1 = p1 + t * (p0 - p1)
    return q0, q1


def _project_cam_pt(p_cam: np.ndarray, intr: np.ndarray) -> tuple[float, float]:
    z = max(float(p_cam[2]), 1e-6)
    u = float(intr[0, 0]) * float(p_cam[0]) / z + float(intr[0, 2])
    v = float(intr[1, 1]) * float(p_cam[1]) / z + float(intr[1, 2])
    return u, v


def _load_object_triangle_mesh(
    obj: ObjectInstance, map_path: Path, max_faces: int = 45000
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load a complete Stage 4 watertight triangle mesh (vertices_w, faces) if flagged on the instance."""
    if not (obj.extra or {}).get("is_complete_mesh", False):
        return None
    if not obj.mesh_path:
        return None
    m_path = map_path / obj.mesh_path
    if not m_path.exists():
        return None
    mesh = trimesh.load(str(m_path), force="mesh", process=False)
    verts = np.asarray(getattr(mesh, "vertices", []), dtype=np.float64)
    faces = np.asarray(getattr(mesh, "faces", []), dtype=np.int32)
    if len(verts) < 12 or len(faces) < 12:
        return None
    # Subsample faces only if extremely dense (silhouette contour is unchanged)
    if len(faces) > max_faces:
        # Keep every k-th face ONLY when uniform decimation is safe; better: render all faces up to 80k
        pass
    return verts, faces


def _rasterize_triangle_mesh_mask(
    verts_w: np.ndarray,
    faces: np.ndarray,
    pose_w2c: np.ndarray,
    intr_out: np.ndarray,
    depth_out: np.ndarray | None,
    out_w: int,
    out_h: int,
    occ_tol_m: float = 0.22,
) -> tuple[np.ndarray | None, float]:
    """Rasterize a complete 3D triangle mesh directly at native output resolution for razor-sharp edges."""
    vc = verts_w @ pose_w2c[:3, :3].T + pose_w2c[:3, 3][None, :]
    z_v = vc[:, 2]
    f_ok = (z_v[faces[:, 0]] > 0.12) & (z_v[faces[:, 1]] > 0.12) & (z_v[faces[:, 2]] > 0.12)
    if int(f_ok.sum()) < 4:
        return None, 999.0

    f_vis = faces[f_ok]
    u = intr_out[0, 0] * (vc[:, 0] / np.maximum(z_v, 1e-6)) + intr_out[0, 2]
    v = intr_out[1, 1] * (vc[:, 1] / np.maximum(z_v, 1e-6)) + intr_out[1, 2]

    # Quick screen-space bounding cull per triangle
    u_tri = u[f_vis]
    v_tri = v[f_vis]
    in_screen = (
        (u_tri.max(axis=1) >= 0.0)
        & (u_tri.min(axis=1) < out_w)
        & (v_tri.max(axis=1) >= 0.0)
        & (v_tri.min(axis=1) < out_h)
    )
    if int(in_screen.sum()) < 4:
        return None, 999.0

    f_vis = f_vis[in_screen]
    # Backface cull via 2D signed triangle area (or keep both sides if winding varies)
    u_tri = u_tri[in_screen]
    v_tri = v_tri[in_screen]
    polys = np.rint(np.stack([u_tri, v_tri], axis=-1)).astype(np.int32)  # (F, 3, 2)

    mask = np.zeros((out_h, out_w), dtype=np.uint8)
    # cv2.fillPoly on all triangles at once is C++-vectorized and takes < 2 ms for 30k faces!
    cv2.fillPoly(mask, list(polys), 255)

    # Optional gentle depth-occlusion gating against foreground objects (e.g. bowls/cups in front!)
    z_tri = (z_v[f_vis[:, 0]] + z_v[f_vis[:, 1]] + z_v[f_vis[:, 2]]) / 3.0
    med_z = float(np.median(z_tri))
    if depth_out is not None:
        # Only occlude pixels where observed LiDAR depth is clearly closer than the mesh's front surface
        z_front = float(np.percentile(z_v[f_vis.ravel()], 5))
        fg_occluder = (depth_out > 0.05) & (depth_out < z_front - occ_tol_m)
        mask[fg_occluder] = 0

    if int(np.count_nonzero(mask)) < 80:
        return None, med_z
    return mask > 0, med_z


def _load_object_surface_points(
    obj: ObjectInstance, map_path: Path, max_pts: int = 3200
) -> np.ndarray:
    """Load purified 3D surface points from the object's .ply point cloud (or mesh/OBB fallback)."""
    if obj.pointcloud_path:
        p = map_path / obj.pointcloud_path
        if p.exists():
            pc = trimesh.load(str(p), process=False)
            verts = np.asarray(getattr(pc, "vertices", []), dtype=np.float64)
            if len(verts) >= 10:
                if len(verts) > max_pts:
                    idx = np.linspace(0, len(verts) - 1, max_pts, dtype=int)
                    verts = verts[idx]
                return verts
    if obj.mesh_path:
        m = map_path / obj.mesh_path
        if m.exists():
            mesh = trimesh.load(str(m), force="mesh", process=False)
            verts = np.asarray(getattr(mesh, "vertices", []), dtype=np.float64)
            if len(verts) >= 10:
                if len(verts) > max_pts:
                    idx = np.linspace(0, len(verts) - 1, max_pts, dtype=int)
                    verts = verts[idx]
                return verts
    corners = obj.obb.corners()
    center = obj.obb.center_array()[None, :]
    return np.concatenate([corners, center], axis=0)


def _check_object_visibility(
    sample_pts_w: np.ndarray,
    pose_w2c: np.ndarray,
    intr_depth: np.ndarray,
    depth_m: np.ndarray | None,
    width_rgb: int,
    height_rgb: int,
    intr_rgb: np.ndarray,
    max_dist_m: float = 5.5,
    occ_tol_m: float = 0.22,
) -> tuple[bool, float, tuple[float, float, float, float] | None]:
    """Check if an object is in front of the camera and unoccluded in the current frame."""
    pts_cam = sample_pts_w @ pose_w2c[:3, :3].T + pose_w2c[:3, 3][None, :]
    zs = pts_cam[:, 2]
    in_front = zs > 0.12
    if int(in_front.sum()) < 4:
        return False, 999.0, None

    pts_f = pts_cam[in_front]
    zf = pts_f[:, 2]
    med_z = float(np.median(zf))
    if med_z > max_dist_m:
        return False, med_z, None

    u_rgb = intr_rgb[0, 0] * (pts_f[:, 0] / zf) + intr_rgb[0, 2]
    v_rgb = intr_rgb[1, 1] * (pts_f[:, 1] / zf) + intr_rgb[1, 2]
    in_img = (u_rgb >= 0.0) & (u_rgb < width_rgb) & (v_rgb >= 0.0) & (v_rgb < height_rgb)
    n_in = int(in_img.sum())
    if n_in < 4:
        return False, med_z, None

    in_frac = n_in / float(len(sample_pts_w))
    if in_frac < 0.08 and n_in < 10:
        return False, med_z, None

    vis_mask = in_img.copy()
    if depth_m is not None:
        hd, wd = depth_m.shape[:2]
        u_d = np.rint(
            intr_depth[0, 0] * (pts_f[in_img, 0] / zf[in_img]) + intr_depth[0, 2]
        ).astype(int)
        v_d = np.rint(
            intr_depth[1, 1] * (pts_f[in_img, 1] / zf[in_img]) + intr_depth[1, 2]
        ).astype(int)
        u_d = np.clip(u_d, 0, wd - 1)
        v_d = np.clip(v_d, 0, hd - 1)
        d_obs = depth_m[v_d, u_d]
        unocc = (d_obs <= 0.05) | (zf[in_img] <= d_obs + occ_tol_m)
        if float(np.mean(unocc)) < 0.22:
            return False, med_z, None
        idx_in = np.nonzero(in_img)[0]
        vis_mask = np.zeros(len(pts_f), dtype=bool)
        vis_mask[idx_in[unocc]] = True
        if int(vis_mask.sum()) < 4:
            return False, med_z, None

    u_vis = u_rgb[vis_mask]
    v_vis = v_rgb[vis_mask]
    bbox = (float(u_vis.min()), float(v_vis.min()), float(u_vis.max()), float(v_vis.max()))
    if (bbox[2] - bbox[0]) < 12.0 or (bbox[3] - bbox[1]) < 12.0:
        return False, med_z, None

    return True, float(np.median(zf[vis_mask])), bbox


def _rasterize_object_mask(
    dense_pts_w: np.ndarray,
    pose_w2c: np.ndarray,
    intr_mask: np.ndarray,
    depth_mask: np.ndarray | None,
    mask_w: int,
    mask_h: int,
    occ_tol_m: float = 0.20,
) -> tuple[np.ndarray | None, float]:
    """Project an object's purified 3D surface points into a clean, solid 2D silhouette mask."""
    pts_cam = dense_pts_w @ pose_w2c[:3, :3].T + pose_w2c[:3, 3][None, :]
    zs = pts_cam[:, 2]
    in_front = zs > 0.12
    if int(in_front.sum()) < 8:
        return None, 999.0

    pts_f = pts_cam[in_front]
    zf = pts_f[:, 2]
    u = np.rint(intr_mask[0, 0] * (pts_f[:, 0] / zf) + intr_mask[0, 2]).astype(np.int32)
    v = np.rint(intr_mask[1, 1] * (pts_f[:, 1] / zf) + intr_mask[1, 2]).astype(np.int32)
    in_img = (u >= 0) & (u < mask_w) & (v >= 0) & (v < mask_h)
    if int(in_img.sum()) < 8:
        return None, 999.0

    u_in, v_in, z_in = u[in_img], v[in_img], zf[in_img]
    if depth_mask is not None:
        d_obs = depth_mask[v_in, u_in]
        unocc = (d_obs <= 0.05) | (z_in <= d_obs + occ_tol_m)
        if int(unocc.sum()) < 8:
            return None, 999.0
        u_in, v_in, z_in = u_in[unocc], v_in[unocc], z_in[unocc]

    med_z = float(np.median(z_in))
    mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
    mask[v_in, u_in] = 255

    # Adaptive morphological closing bridges 2-3px point spacing into a smooth silhouette
    dil_r = 5 if med_z < 2.2 else 3
    close_r = 11 if med_z < 2.5 else 7
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r, dil_r))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r, close_r))
    mask = cv2.dilate(mask, k_dil, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    if int(np.count_nonzero(mask)) < 45:
        return None, med_z
    return mask > 0, med_z


def _resolve_label_rect(
    desired_x: int,
    desired_y: int,
    box_w: int,
    box_h: int,
    placed: list[tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    top_margin: int = 56,
) -> tuple[int, int, int, int]:
    """Greedily place a label rectangle near `(desired_x, desired_y)` without colliding."""
    x1 = int(np.clip(desired_x - box_w // 2, 8, max(8, img_w - box_w - 8)))
    y1 = int(np.clip(desired_y - box_h // 2, top_margin, max(top_margin, img_h - box_h - 8)))

    def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        return not (a[2] + 5 <= b[0] or a[0] >= b[2] + 5 or a[3] + 5 <= b[1] or a[1] >= b[3] + 5)

    cand = (x1, y1, x1 + box_w, y1 + box_h)
    if not any(_overlaps(cand, p) for p in placed):
        return cand

    step_y = box_h + 6
    for k in range(1, 14):
        for dy in (-k * step_y, k * step_y):
            ny1 = y1 + dy
            if ny1 < top_margin or ny1 + box_h > img_h - 8:
                continue
            c = (x1, ny1, x1 + box_w, ny1 + box_h)
            if not any(_overlaps(c, p) for p in placed):
                return c

    for dx in (-box_w - 10, box_w + 10):
        nx1 = int(np.clip(x1 + dx, 8, max(8, img_w - box_w - 8)))
        c = (nx1, y1, nx1 + box_w, y1 + box_h)
        if not any(_overlaps(c, p) for p in placed):
            return c

    return cand


def render_ar_overlay_video(
    dataset: BaseRGBDDataset,
    map_dir: str | Path,
    output_mp4: str | Path,
    *,
    style: str = "contour",  # "contour" (clean edge highlight) | "box" | "both"
    fps: float = 30.0,
    output_width: int = 960,
    max_dist_m: float = 5.5,
    occ_tol_m: float = 0.22,
    min_views_display: int = 2,
    fill_alpha: float = 0.14,
    save_keyframes_dir: str | Path | None = None,
    num_preview_frames: int = 6,
    start_frame: int = 0,
    end_frame: int | None = None,
    only_instance_ids: set[str] | None = None,
    hud_title: str | None = None,
) -> Path:
    """Project clustered 3D instances onto native RGB frames and encode an H.264 MP4."""
    if style not in {"contour", "box", "both"}:
        raise ValueError(f"Unsupported style '{style}'; choose from contour, box, both.")

    map_path = Path(map_dir)
    scene_map = SceneMap.load(map_path)
    out_mp4 = Path(output_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Preload per-object 3D surface clouds (dense for contour + optional complete Stage 4 triangle mesh)
    objects: list[
        tuple[
            int,
            ObjectInstance,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[np.ndarray, np.ndarray] | None,
            tuple[int, int, int],
        ]
    ] = []
    for idx, obj in enumerate(scene_map.objects):
        if only_instance_ids is not None and obj.instance_id not in only_instance_ids:
            continue
        n_views = int((obj.extra or {}).get("merged_views", len(obj.observed_frame_ids)))
        if only_instance_ids is None and n_views < min_views_display:
            continue
        corners_w = obj.obb.corners()
        tri_mesh = _load_object_triangle_mesh(obj, map_path)
        if tri_mesh is not None:
            verts_m = tri_mesh[0]
            dense_pts = (
                verts_m
                if len(verts_m) <= 3200
                else verts_m[np.linspace(0, len(verts_m) - 1, 3200, dtype=int)]
            )
        else:
            dense_pts = _load_object_surface_points(obj, map_path, max_pts=3200)
        vis_pts = (
            dense_pts
            if len(dense_pts) <= 220
            else dense_pts[np.linspace(0, len(dense_pts) - 1, 220, dtype=int)]
        )
        color_rgb = _category_color_rgb(obj.profile.category)
        objects.append((idx, obj, corners_w, vis_pts, dense_pts, tri_mesh, color_rgb))

    if len(dataset) == 0:
        raise ValueError("Dataset has zero frames to render.")

    f0 = dataset[0]
    src_w, src_h = f0.intrinsics.width, f0.intrinsics.height
    scale = float(output_width) / float(src_w) if output_width > 0 else 1.0
    out_w = int(round(src_w * scale))
    out_h = int(round(src_h * scale))
    out_w -= out_w % 2
    out_h -= out_h % 2

    # Fast silhouette rasterization grid (~1/3 output size) for Stage 2 point-cloud objects;
    # Stage 4 complete triangle meshes are rasterized natively at full (out_w, out_h)!
    mask_w = 320
    mask_h = max(120, int(round(mask_w * out_h / float(out_w))))

    total_cats = len({obj.profile.category for _, obj, _, _, _, _, _ in objects})
    stage_label = hud_title or "SceneDex Stage 2"
    font_label = _load_font(max(13, int(round(16 * (out_w / 1280.0)))))
    hud_size = max(14, int(round(18 * (out_w / 1280.0))))
    font_hud = _load_font(hud_size)
    sample_hud = (
        f"{stage_label}  |  Scene {scene_map.scene_id}  |  "
        f"Frame {len(dataset):04d}/{len(dataset):04d}  |  "
        f"Visible: 99 / Map: {len(objects)} Objects ({total_cats} Classes)"
    )
    probe_draw = ImageDraw.Draw(Image.new("RGBA", (out_w, 64)))
    while hud_size > 11:
        hb = probe_draw.textbbox((0, 0), sample_hud, font=font_hud)
        if (hb[2] - hb[0]) <= out_w - 32:
            break
        hud_size -= 1
        font_hud = _load_font(hud_size)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg not found in PATH; required for H.264 MP4 encoding.")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    kf_dir = Path(save_keyframes_dir) if save_keyframes_dir is not None else None
    if kf_dir is not None:
        kf_dir.mkdir(parents=True, exist_ok=True)
    f_start = max(0, int(start_frame))
    f_end = len(dataset) if end_frame is None else min(len(dataset), int(end_frame))
    frame_range = list(range(f_start, f_end))
    preview_indices = set(
        np.linspace(f_start, max(f_start, f_end - 1), min(num_preview_frames, max(1, len(frame_range))), dtype=int).tolist()
    )

    line_thick = max(2, int(round(2.4 * (out_w / 1280.0))))
    last_visible_fi: dict[str, int] = {}

    try:
        for fi in frame_range:
            frame = dataset.frames[fi]
            rgb = frame.load_rgb()
            if (rgb.shape[1], rgb.shape[0]) != (out_w, out_h):
                rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
            canvas_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            depth_m = frame.load_depth_m(match_rgb_size=False, min_confidence=1)
            intr_rgb = frame.intrinsics.scale_to(out_w, out_h).matrix()
            intr_depth = (
                frame.intrinsics.scale_to(depth_m.shape[1], depth_m.shape[0]).matrix()
                if depth_m is not None
                else intr_rgb
            )
            intr_mask = frame.intrinsics.scale_to(mask_w, mask_h).matrix()
            depth_mask = (
                cv2.resize(depth_m, (mask_w, mask_h), interpolation=cv2.INTER_NEAREST)
                if depth_m is not None
                else None
            )
            depth_out = (
                cv2.resize(depth_m, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                if depth_m is not None
                else None
            )
            pose_w2c = np.linalg.inv(frame.pose_c2w)

            # 1. Visibility filter + far-to-near ordering
            visible_items: list[
                tuple[
                    float,
                    int,
                    ObjectInstance,
                    np.ndarray,
                    np.ndarray,
                    tuple[np.ndarray, np.ndarray] | None,
                    tuple[int, int, int],
                    tuple[float, float, float, float],
                ]
            ] = []
            for rank_idx, obj, corners_w, vis_pts, dense_pts, tri_mesh, color_rgb in objects:
                recently_seen = (fi - last_visible_fi.get(obj.instance_id, -999)) <= 3
                ok, med_z, vis_bbox = _check_object_visibility(
                    vis_pts,
                    pose_w2c,
                    intr_depth,
                    depth_m,
                    out_w,
                    out_h,
                    intr_rgb,
                    max_dist_m=max_dist_m,
                    occ_tol_m=occ_tol_m + (0.10 if recently_seen else 0.0),
                )
                if ok and vis_bbox is not None:
                    last_visible_fi[obj.instance_id] = fi
                    visible_items.append(
                        (med_z, rank_idx, obj, corners_w, dense_pts, tri_mesh, color_rgb, vis_bbox)
                    )

            visible_items.sort(key=lambda x: x[0], reverse=True)
            label_requests: list[tuple[int, int, str, tuple[int, int, int]]] = []

            # 2A. Clean 3D-projected object edge/silhouette highlighting (NO 3D wireframe boxes!)
            if style in {"contour", "both"} and visible_items:
                id_map_full = np.full((out_h, out_w), -1, dtype=np.int32)
                item_by_rank: dict[int, tuple[ObjectInstance, tuple[int, int, int], bool]] = {}
                for med_z, rank_idx, obj, _, dense_pts, tri_mesh, color_rgb, _ in visible_items:
                    if tri_mesh is not None:
                        m_full, _ = _rasterize_triangle_mesh_mask(
                            tri_mesh[0],
                            tri_mesh[1],
                            pose_w2c,
                            intr_rgb,
                            depth_out,
                            out_w,
                            out_h,
                            occ_tol_m=occ_tol_m,
                        )
                        if m_full is None:
                            continue
                        id_map_full[m_full] = rank_idx
                        item_by_rank[rank_idx] = (obj, color_rgb, True)
                    else:
                        m_obj, _ = _rasterize_object_mask(
                            dense_pts,
                            pose_w2c,
                            intr_mask,
                            depth_mask,
                            mask_w,
                            mask_h,
                            occ_tol_m=occ_tol_m,
                        )
                        if m_obj is None:
                            continue
                        up = cv2.resize(m_obj.astype(np.uint8) * 255, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                        up = cv2.GaussianBlur(up, (7, 7), 0)
                        id_map_full[up >= 115] = rank_idx
                        item_by_rank[rank_idx] = (obj, color_rgb, False)

                # Render subtle tinted interior + glowing crisp colored edge contours
                canvas_f = canvas_bgr.astype(np.float32)
                contour_draw_queue: list[tuple[list[np.ndarray], tuple[int, int, int]]] = []

                for _, rank_idx, obj, _, _, _, color_rgb, _ in visible_items:
                    if rank_idx not in item_by_rank:
                        continue
                    bin_m = (id_map_full == rank_idx).astype(np.uint8)
                    nz = int(np.count_nonzero(bin_m))
                    if nz < 220:
                        continue

                    color_bgr = np.array([color_rgb[2], color_rgb[1], color_rgb[0]], dtype=np.float32)
                    if fill_alpha > 0.0:
                        m_bool = bin_m > 0
                        canvas_f[m_bool] = (1.0 - fill_alpha) * canvas_f[m_bool] + fill_alpha * color_bgr

                    contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    good_c = [c for c in contours if cv2.contourArea(c) >= 160.0]
                    if not good_c:
                        continue
                    contour_draw_queue.append((good_c, (color_rgb[2], color_rgb[1], color_rgb[0])))

                    main_c = max(good_c, key=cv2.contourArea)
                    bx, by, bw, bh = cv2.boundingRect(main_c)
                    M = cv2.moments(main_c)
                    if M["m00"] > 1e-3:
                        cx = int(round(M["m10"] / M["m00"]))
                        cy = int(round(0.35 * (by + bh * 0.15) + 0.65 * (M["m01"] / M["m00"])))
                    else:
                        cx, cy = bx + bw // 2, by + bh // 3

                    name = obj.profile.fine_grained_name
                    if len(name) > 22:
                        name = name[:21] + "…"
                    tag = f"#{rank_idx + 1:02d} {name}"
                    label_requests.append((cx, cy, tag, color_rgb))

                canvas_bgr = np.clip(canvas_f, 0, 255).astype(np.uint8)
                for good_c, color_bgr_t in contour_draw_queue:
                    cv2.drawContours(
                        canvas_bgr, good_c, -1, (14, 16, 20), thickness=line_thick + 3, lineType=cv2.LINE_AA
                    )
                    cv2.drawContours(
                        canvas_bgr, good_c, -1, color_bgr_t, thickness=line_thick, lineType=cv2.LINE_AA
                    )

            # 2B. Optional 3D OBB wireframe overlay (only if style == "box" or "both")
            if style in {"box", "both"}:
                for med_z, rank_idx, obj, corners_w, _, _, color_rgb, vis_bbox in visible_items:
                    corners_cam = corners_w @ pose_w2c[:3, :3].T + pose_w2c[:3, 3][None, :]
                    color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
                    drew_any = False
                    for i, j in OBB_EDGE_INDICES:
                        clipped = _clip_segment_near_plane(corners_cam[i], corners_cam[j], z_near=0.08)
                        if clipped is None:
                            continue
                        q0, q1 = clipped
                        u0, v0 = _project_cam_pt(q0, intr_rgb)
                        u1, v1 = _project_cam_pt(q1, intr_rgb)
                        if max(abs(u0), abs(v0), abs(u1), abs(v1)) > 20000:
                            continue
                        ok_line, pt0, pt1 = cv2.clipLine(
                            (0, 0, out_w, out_h),
                            (int(round(u0)), int(round(v0))),
                            (int(round(u1)), int(round(v1))),
                        )
                        if not ok_line:
                            continue
                        cv2.line(
                            canvas_bgr, pt0, pt1, (15, 15, 15), thickness=line_thick + 2, lineType=cv2.LINE_AA
                        )
                        cv2.line(canvas_bgr, pt0, pt1, color_bgr, thickness=line_thick, lineType=cv2.LINE_AA)
                        drew_any = True

                    if style == "box" and drew_any:
                        anchor_x = int(round(0.5 * (vis_bbox[0] + vis_bbox[2])))
                        anchor_y = int(round(vis_bbox[1]))
                        n_views = int((obj.extra or {}).get("merged_views", len(obj.observed_frame_ids)))
                        name = obj.profile.fine_grained_name
                        if len(name) > 22:
                            name = name[:21] + "…"
                        label_requests.append(
                            (anchor_x, anchor_y, f"#{rank_idx + 1:02d} {name} ({n_views}v)", color_rgb)
                        )

            # 3. Crisp anti-overlap pill labels & top HUD via Pillow RGBA overlay
            pil_base = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
            overlay = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            hud_text = (
                f"{stage_label}  |  Scene {scene_map.scene_id}  |  "
                f"Frame {fi + 1:04d}/{len(dataset):04d}  |  "
                f"Visible: {len(label_requests):2d} / Map: {len(objects)} Objects ({total_cats} Classes)"
            )
            hb = draw.textbbox((0, 0), hud_text, font=font_hud)
            hud_h = (hb[3] - hb[1]) + 16
            draw.rectangle([(0, 0), (out_w, hud_h)], fill=(14, 18, 26, 195))
            draw.text((14, 8), hud_text, font=font_hud, fill=(245, 248, 252, 255))

            placed_rects: list[tuple[int, int, int, int]] = []
            for anchor_x, anchor_y, tag, color_rgb in reversed(label_requests):
                tb = draw.textbbox((0, 0), tag, font=font_label)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                pad_x, pad_y = 9, 4
                bw = tw + 2 * pad_x + 6
                bh = th + 2 * pad_y
                rect = _resolve_label_rect(
                    anchor_x, anchor_y, bw, bh, placed_rects, out_w, out_h, top_margin=hud_h + 6
                )
                placed_rects.append(rect)
                rx1, ry1, rx2, ry2 = rect

                lbl_cx = (rx1 + rx2) // 2
                lbl_cy = ry2 if ry2 < anchor_y else (ry1 if ry1 > anchor_y else (ry1 + ry2) // 2)
                if abs(lbl_cx - anchor_x) + abs(lbl_cy - anchor_y) > 22:
                    draw.line(
                        [(lbl_cx, lbl_cy), (anchor_x, anchor_y)],
                        fill=(color_rgb[0], color_rgb[1], color_rgb[2], 215),
                        width=2,
                    )
                    draw.ellipse(
                        [(anchor_x - 3, anchor_y - 3), (anchor_x + 3, anchor_y + 3)],
                        fill=(color_rgb[0], color_rgb[1], color_rgb[2], 255),
                    )

                draw.rounded_rectangle(
                    [(rx1, ry1), (rx2, ry2)],
                    radius=5,
                    fill=(18, 22, 30, 200),
                    outline=(color_rgb[0], color_rgb[1], color_rgb[2], 235),
                    width=2,
                )
                draw.rectangle(
                    [(rx1 + 2, ry1 + 2), (rx1 + 7, ry2 - 2)],
                    fill=(color_rgb[0], color_rgb[1], color_rgb[2], 255),
                )
                draw.text(
                    (rx1 + 12, ry1 + pad_y - tb[1]),
                    tag,
                    font=font_label,
                    fill=(250, 250, 252, 255),
                )

            composed_rgb = np.asarray(Image.alpha_composite(pil_base, overlay).convert("RGB"))
            composed_bgr = cv2.cvtColor(composed_rgb, cv2.COLOR_RGB2BGR)

            if kf_dir is not None and fi in preview_indices:
                cv2.imwrite(
                    str(kf_dir / f"frame_{fi:04d}_{frame.frame_id}.jpg"),
                    composed_bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                )

            assert proc.stdin is not None
            proc.stdin.write(composed_bgr.tobytes())
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (exit={ret}):\n{stderr[-1000:]}")

    return out_mp4
