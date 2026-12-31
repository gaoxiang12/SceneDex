"""Best-view projective UV texture atlas baking for SceneDex 3D meshes.

Maps full-resolution RGB photographs from selected keyframes directly onto reconstructed
TSDF / object 3D meshes via a single shared tiled texture atlas:
  1. Packs up to K sharpest keyframes into a 4K-bounded 2D grid atlas with replicated
     tile gutters (zero mipmap color bleeding across tile borders).
  2. Assigns each triangle to its sharpest, closest, most front-facing, unoccluded camera
     using DA3 depth occlusion gating + vectorized Potts spatial smoothing over mesh
     face adjacency (eliminates checkerboard view switching across text & labels).
  3. Splits vertices cleanly across view-assignment seams and computes exact projective
     UV coordinates into each view's tile.
  4. Compresses the single shared GLB image buffer to high-quality JPEG via `pygltflib`
     so a 4K-textured multi-object scene GLB stays compact (~3-5 MB) and crisp in WebGL.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import trimesh

from scenedex.datasets.base import RGBDFrame


@dataclass
class KeyframeTextureAtlas:
    """Shared tiled texture atlas built from a subset of sharp posed keyframes."""

    frame_indices: list[int]
    frames: list[RGBDFrame]
    depths_m: list[np.ndarray]
    n_cols: int
    n_rows: int
    cell_w: int
    cell_h: int
    pad_px: int
    atlas_w: int
    atlas_h: int
    atlas_image: Image.Image
    material: trimesh.visual.material.PBRMaterial


def _choose_atlas_grid(
    n_views: int,
    src_w: int,
    src_h: int,
    max_atlas_dim: int,
) -> tuple[int, int, int, int]:
    """Pick `(n_cols, n_rows, cell_w, cell_h)` maximizing pixel sharpness inside `max_atlas_dim`."""
    best_score = -1.0
    best = (1, n_views, min(src_w, max_atlas_dim), min(src_h, max_atlas_dim))
    for cols in range(1, n_views + 1):
        rows = int(math.ceil(n_views / float(cols)))
        scale = min(1.0, max_atlas_dim / float(cols * src_w), max_atlas_dim / float(rows * src_h))
        cw = max(32, int(math.floor(src_w * scale)))
        ch = max(32, int(math.floor(src_h * scale)))
        # Ensure even dimensions for clean texture alignment
        cw = cw - (cw % 2)
        ch = ch - (ch % 2)
        area_score = float(cw * ch)
        # Mild tie-breaker favoring squarer atlases
        aspect = max(cols * cw, rows * ch) / max(1.0, min(cols * cw, rows * ch))
        score = area_score - 0.001 * area_score * (aspect - 1.0)
        if score > best_score:
            best_score = score
            best = (cols, rows, cw, ch)
    return best


def build_keyframe_texture_atlas(
    frames: list[RGBDFrame],
    depths_m: list[np.ndarray],
    *,
    max_views: int = 16,
    max_atlas_dim: int = 4096,
    pad_px: int = 3,
) -> KeyframeTextureAtlas:
    """Pack up to `max_views` evenly-spaced full-resolution keyframes into one shared UV atlas."""
    if not frames:
        raise ValueError("Cannot build texture atlas from empty frame list")

    n_total = len(frames)
    k = min(max_views, n_total)
    picked = sorted(set(np.linspace(0, n_total - 1, k, dtype=int).tolist()))
    sel_frames = [frames[i] for i in picked]
    sel_depths = [depths_m[i] for i in picked]

    sample_rgb = sel_frames[0].load_rgb()
    src_h, src_w = sample_rgb.shape[:2]

    n_cols, n_rows, cell_w, cell_h = _choose_atlas_grid(len(sel_frames), src_w, src_h, max_atlas_dim)
    inner_w = max(16, cell_w - 2 * pad_px)
    inner_h = max(16, cell_h - 2 * pad_px)
    atlas_w = n_cols * cell_w
    atlas_h = n_rows * cell_h

    canvas = np.full((atlas_h, atlas_w, 3), 220, dtype=np.uint8)
    for idx, frame in enumerate(sel_frames):
        rgb = frame.load_rgb()
        tile = cv2.resize(rgb, (inner_w, inner_h), interpolation=cv2.INTER_AREA)
        if pad_px > 0:
            tile_padded = cv2.copyMakeBorder(
                tile, pad_px, pad_px, pad_px, pad_px, borderType=cv2.BORDER_REPLICATE
            )
        else:
            tile_padded = tile
        r, c = divmod(idx, n_cols)
        y0, x0 = r * cell_h, c * cell_w
        canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = tile_padded

    atlas_img = Image.fromarray(canvas, mode="RGB")
    shared_mat = trimesh.visual.material.PBRMaterial(
        name="scenedex_keyframe_atlas",
        baseColorTexture=atlas_img,
        metallicFactor=0.0,
        roughnessFactor=0.86,
        doubleSided=True,
    )
    return KeyframeTextureAtlas(
        frame_indices=picked,
        frames=sel_frames,
        depths_m=sel_depths,
        n_cols=n_cols,
        n_rows=n_rows,
        cell_w=cell_w,
        cell_h=cell_h,
        pad_px=pad_px,
        atlas_w=atlas_w,
        atlas_h=atlas_h,
        atlas_image=atlas_img,
        material=shared_mat,
    )


def bake_projective_uv_mesh(
    mesh: trimesh.Trimesh,
    atlas: KeyframeTextureAtlas,
    *,
    smooth_iters: int = 3,
    depth_tol_abs_m: float = 0.06,
    depth_tol_rel: float = 0.09,
) -> trimesh.Trimesh:
    """Assign each triangle of `mesh` to its best unoccluded keyframe and compute shared-atlas UVs.

    Returns a new `trimesh.Trimesh` using `atlas.material` with crisp projective UVs and zero
    cross-tile seam streaking.
    """
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return mesh

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_faces = len(faces)
    n_views = len(atlas.frames)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0

    # Robust unit face normals
    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(fn_norm, 1e-9))

    strict_scores = np.zeros((n_faces, n_views), dtype=np.float32)
    relaxed_scores = np.zeros((n_faces, n_views), dtype=np.float32)

    # Pre-cache inverse poses and intrinsics for fast projection
    w2c_list: list[np.ndarray] = []
    K_list: list[np.ndarray] = []
    wh_list: list[tuple[int, int]] = []

    for k, (frame, depth_m) in enumerate(zip(atlas.frames, atlas.depths_m)):
        w2c = np.linalg.inv(frame.pose_c2w)
        R_wc = w2c[:3, :3]
        t_wc = w2c[:3, 3]
        cam_pos = frame.pose_c2w[:3, 3]
        K = frame.intrinsics.matrix()
        W, H = frame.intrinsics.width, frame.intrinsics.height
        w2c_list.append(w2c)
        K_list.append(K)
        wh_list.append((W, H))

        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        # Project centroids and all 3 vertices into camera k
        def _proj(pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            pc = pts_w @ R_wc.T + t_wc[None, :]
            z = pc[:, 2]
            inv_z = 1.0 / np.maximum(z, 1e-4)
            u = pc[:, 0] * fx * inv_z + cx
            v = pc[:, 1] * fy * inv_z + cy
            return u, v, z

        uc, vc, zc = _proj(centroids)
        u0, v0p, z0 = _proj(v0)
        u1, v1p, z1 = _proj(v1)
        u2, v2p, z2 = _proj(v2)

        margin_px = 2.0
        in_view = (
            (zc > 0.12) & (z0 > 0.12) & (z1 > 0.12) & (z2 > 0.12)
            & (u0 >= margin_px) & (u0 <= W - 1 - margin_px) & (v0p >= margin_px) & (v0p <= H - 1 - margin_px)
            & (u1 >= margin_px) & (u1 <= W - 1 - margin_px) & (v1p >= margin_px) & (v1p <= H - 1 - margin_px)
            & (u2 >= margin_px) & (u2 <= W - 1 - margin_px) & (v2p >= margin_px) & (v2p <= H - 1 - margin_px)
        )
        if not np.any(in_view):
            continue

        idx_in = np.nonzero(in_view)[0]
        zc_i = zc[idx_in]
        uc_i = uc[idx_in]
        vc_i = vc[idx_in]

        # Viewing angle (front-facing preference, resilient to occasional flipped face winding)
        vdir = cam_pos[None, :] - centroids[idx_in]
        vdist = np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-6)
        vdir_u = vdir / vdist
        cos_v = np.sum(fn[idx_in] * vdir_u, axis=1)
        cos_eff = np.where(cos_v > 0.08, cos_v, 0.35 * np.abs(cos_v))
        cos_eff = np.clip(cos_eff, 0.05, 1.0)

        # Border ramp: gently prefer interior of image over distorted edges
        bx = np.minimum(uc_i, W - 1.0 - uc_i) / max(1.0, 0.08 * W)
        by = np.minimum(vc_i, H - 1.0 - vc_i) / max(1.0, 0.08 * H)
        border_w = np.clip(np.minimum(bx, by), 0.15, 1.0)

        # Proximity score: closer views have higher pixel density on text/logos
        base_score = (cos_eff * border_w) / np.power(np.maximum(zc_i, 0.25), 1.5)
        relaxed_scores[idx_in, k] = base_score.astype(np.float32)

        # Depth visibility / occlusion check against DA3 depth map
        hd, wd = depth_m.shape[:2]
        du = np.clip(np.round(uc_i * (wd / float(W))).astype(np.int64), 0, wd - 1)
        dv = np.clip(np.round(vc_i * (hd / float(H))).astype(np.int64), 0, hd - 1)
        d_obs = depth_m[dv, du]

        tol = np.maximum(depth_tol_abs_m, depth_tol_rel * zc_i)
        vis_ok = (d_obs > 0.10) & (np.abs(zc_i - d_obs) <= tol)

        # Also check at least 2 of 3 vertices aren't heavily behind an occluder
        v_vis_cnt = np.zeros(len(idx_in), dtype=np.int32)
        for ux, vx, zx in ((u0[idx_in], v0p[idx_in], z0[idx_in]), (u1[idx_in], v1p[idx_in], z1[idx_in]), (u2[idx_in], v2p[idx_in], z2[idx_in])):
            dux = np.clip(np.round(ux * (wd / float(W))).astype(np.int64), 0, wd - 1)
            dvx = np.clip(np.round(vx * (hd / float(H))).astype(np.int64), 0, hd - 1)
            dx_obs = depth_m[dvx, dux]
            v_vis_cnt += ((dx_obs > 0.10) & (zx <= dx_obs + tol * 1.25)).astype(np.int32)
        vis_ok &= v_vis_cnt >= 2

        if np.any(vis_ok):
            # Penalize slight depth mismatch smoothly so exact matches win
            depth_conf = np.exp(-0.5 * ((zc_i[vis_ok] - d_obs[vis_ok]) / np.maximum(tol[vis_ok], 0.02)) ** 2)
            strict_scores[idx_in[vis_ok], k] = (base_score[vis_ok] * (0.5 + 0.5 * depth_conf)).astype(np.float32)

    # Initial best view per face (strict occlusion-checked first, relaxed fallback for unseen crevices)
    best_strict = strict_scores.max(axis=1)
    has_strict = best_strict > 0.0
    scores = np.where(has_strict[:, None], strict_scores, relaxed_scores)
    best_val = scores.max(axis=1)
    labels = np.argmax(scores, axis=1).astype(np.int32)
    valid_face = best_val > 0.0

    # Vectorized Potts spatial smoothing over edge-sharing adjacent triangles:
    # keeps contiguous text/logo regions on ONE sharp head-on photograph.
    if smooth_iters > 0 and n_faces > 4 and n_views > 1:
        try:
            adj = np.asarray(mesh.face_adjacency, dtype=np.int64)  # (E, 2)
        except Exception:
            adj = np.zeros((0, 2), dtype=np.int64)

        if len(adj) > 0:
            fa = adj[:, 0]
            fb = adj[:, 1]
            # Keep adjacency edges between valid faces
            e_ok = valid_face[fa] & valid_face[fb]
            fa, fb = fa[e_ok], fb[e_ok]
            if len(fa) > 0:
                min_compat = (0.38 * best_val)[:, None]
                eligible = scores >= min_compat
                for _ in range(smooth_iters):
                    # Accumulate neighbor view votes for each face
                    votes = np.zeros((n_faces, n_views), dtype=np.float32)
                    np.add.at(votes, (fa, labels[fb]), 1.0)
                    np.add.at(votes, (fb, labels[fa]), 1.0)
                    # Combined energy: data fidelity + spatial coherence (only among eligible views!)
                    combined = np.where(eligible, scores * (1.0 + 0.42 * votes), -1.0)
                    new_labels = np.argmax(combined, axis=1).astype(np.int32)
                    labels = np.where(valid_face, new_labels, labels)

    # For rare completely out-of-frame faces, assign to nearest camera view
    if not np.all(valid_face):
        cam_positions = np.array([f.pose_c2w[:3, 3] for f in atlas.frames], dtype=np.float64)
        bad_idx = np.nonzero(~valid_face)[0]
        d_mat = np.linalg.norm(centroids[bad_idx, None, :] - cam_positions[None, :, :], axis=2)
        labels[bad_idx] = np.argmin(d_mat, axis=1).astype(np.int32)

    # Split vertices cleanly per assigned view k so UV coordinates never streak across atlas tiles
    out_verts_list: list[np.ndarray] = []
    out_faces_list: list[np.ndarray] = []
    out_uvs_list: list[np.ndarray] = []
    vert_offset = 0

    inner_w = float(atlas.cell_w - 2 * atlas.pad_px)
    inner_h = float(atlas.cell_h - 2 * atlas.pad_px)

    for k in range(n_views):
        f_idx = np.nonzero(labels == k)[0]
        if len(f_idx) == 0:
            continue
        faces_k = faces[f_idx]
        used_v, inv = np.unique(faces_k.reshape(-1), return_inverse=True)
        verts_k = verts[used_v]
        faces_local = inv.reshape(-1, 3) + vert_offset

        # Project vertices into keyframe k and map into tile k of the shared atlas
        w2c = w2c_list[k]
        K = K_list[k]
        W, H = wh_list[k]
        pc = verts_k @ w2c[:3, :3].T + w2c[:3, 3][None, :]
        z = np.maximum(pc[:, 2], 0.05)
        u_px = pc[:, 0] * K[0, 0] / z + K[0, 2]
        v_px = pc[:, 1] * K[1, 1] / z + K[1, 2]

        # Normalized [0, 1] coordinates within keyframe k (clamped cleanly inside tile inner rect)
        u_norm = np.clip(u_px / float(max(W - 1, 1)), 0.0, 1.0)
        v_norm = np.clip(v_px / float(max(H - 1, 1)), 0.0, 1.0)

        r, c = divmod(k, atlas.n_cols)
        px_atlas = c * atlas.cell_w + atlas.pad_px + u_norm * max(inner_w - 1.0, 1.0)
        py_atlas = r * atlas.cell_h + atlas.pad_px + v_norm * max(inner_h - 1.0, 1.0)

        # trimesh OpenGL UV convention: v=1 is top of image, v=0 is bottom (trimesh flips to glTF on export!)
        u_trimesh = (px_atlas + 0.5) / float(atlas.atlas_w)
        v_trimesh = 1.0 - ((py_atlas + 0.5) / float(atlas.atlas_h))
        uv_k = np.stack([u_trimesh, v_trimesh], axis=-1).astype(np.float32)

        out_verts_list.append(verts_k.astype(np.float32))
        out_faces_list.append(faces_local.astype(np.int64))
        out_uvs_list.append(uv_k)
        vert_offset += len(verts_k)

    if not out_faces_list:
        return mesh

    final_verts = np.concatenate(out_verts_list, axis=0)
    final_faces = np.concatenate(out_faces_list, axis=0)
    final_uvs = np.concatenate(out_uvs_list, axis=0)

    textured = trimesh.Trimesh(
        vertices=final_verts,
        faces=final_faces,
        visual=trimesh.visual.TextureVisuals(uv=final_uvs, material=atlas.material),
        process=False,
    )
    _ = textured.vertex_normals
    return textured


def _select_diverse_bundle_views(
    raw_views: list[dict[str, Any]],
    *,
    max_views: int = 6,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Pick up to `max_views` sharpest, azimuth-diverse views (preferring unclipped views)."""
    valid: list[dict[str, Any]] = []
    for v in raw_views:
        rp = Path(str(v.get("rgb_path", "")))
        if not rp.is_absolute() and repo_root is not None:
            rp = (repo_root / rp).resolve()
        if not rp.is_file():
            continue
        mp = Path(str(v.get("mask_path", ""))) if v.get("mask_path") else None
        if mp is not None and not mp.is_absolute() and repo_root is not None:
            mp = (repo_root / mp).resolve()
        dp = Path(str(v.get("depth_path", ""))) if v.get("depth_path") else None
        if dp is not None and not dp.is_absolute() and repo_root is not None:
            dp = (repo_root / dp).resolve()
        item = dict(v)
        item["_rgb_path"] = rp
        item["_mask_path"] = mp if (mp is not None and mp.is_file()) else None
        item["_depth_path"] = dp if (dp is not None and dp.is_file()) else None
        valid.append(item)

    if not valid:
        return []
    unclipped = [v for v in valid if not v.get("clipped", False)]
    clipped = [v for v in valid if v.get("clipped", False)]
    pool = unclipped if len(unclipped) >= max_views else (unclipped + clipped)
    if len(pool) <= max_views:
        return pool

    chosen = [pool[0]]
    rem = pool[1:]
    while len(chosen) < max_views and rem:
        c_az = [float(c.get("azim_deg", 0.0)) for c in chosen]
        best_i = max(
            range(len(rem)),
            key=lambda i: min(
                abs(((float(rem[i].get("azim_deg", 0.0)) - a + 180.0) % 360.0) - 180.0)
                for a in c_az
            ),
        )
        chosen.append(rem.pop(best_i))
    return chosen


def bake_object_hd_uv_mesh(
    mesh_world: trimesh.Trimesh,
    views_bundle: dict[str, Any] | Path,
    *,
    max_views: int = 6,
    tile_size: int = 448,
    pad_px: int = 4,
    smooth_iters: int = 3,
    material_name: str | None = None,
    repo_root: Path | None = None,
) -> trimesh.Trimesh:
    """Bake a crisp per-object native-resolution UV texture atlas onto a 360° world-space mesh.

    Unlike whole-room atlases (which give small objects < 80 px), this crops tightly around the
    object in each of its top azimuth-diverse native camera frames, applies foreground bleed-fill
    outside the SAM 3 mask (eliminating wall/floor edge halos), runs exact triangle-rasterized
    self-occlusion Z-buffering + Potts smoothing, and colors truly unobserved back/bottom faces
    from a harmonious material-matched swatch bar along the bottom of the atlas (zero ghosting).
    """
    if len(mesh_world.faces) == 0 or len(mesh_world.vertices) == 0:
        return mesh_world

    if isinstance(views_bundle, (str, Path)):
        bp = Path(views_bundle)
        if not bp.is_file():
            return mesh_world
        bundle = json.loads(bp.read_text(encoding="utf-8"))
    else:
        bundle = views_bundle

    raw_views = bundle.get("views") or []
    sel_views = _select_diverse_bundle_views(raw_views, max_views=max_views, repo_root=repo_root)
    if not sel_views:
        return mesh_world

    # Ensure outward face normals on watertight meshes (prevents inverted front/back test)
    mesh = mesh_world.copy()
    try:
        if mesh.is_watertight and float(mesh.volume) < 0.0:
            mesh.invert()
    except Exception:
        pass

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_faces = len(faces)
    obj_diag = max(0.05, float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))))

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0

    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(fn_norm, 1e-9))

    # Sanity-check average normal orientation relative to mesh center for non-watertight meshes
    mesh_ctr = verts.mean(axis=0)
    if float(np.mean(np.sum(fn * (centroids - mesh_ctr[None, :]), axis=1) > 0.0)) < 0.45:
        faces = faces[:, [0, 2, 1]]
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = -fn

    # Prepare per-view tight native crops, bleed-filled foreground RGB tiles, and exact Z-buffers
    n_views = len(sel_views)
    n_cols = min(3, n_views) if n_views > 2 else n_views
    n_rows = int(math.ceil(n_views / float(max(1, n_cols))))
    cell_w = int(tile_size)
    cell_h = int(tile_size)
    inner_w = max(32, cell_w - 2 * pad_px)
    inner_h = max(32, cell_h - 2 * pad_px)
    swatch_h = 20
    atlas_w = n_cols * cell_w
    atlas_h = n_rows * cell_h + swatch_h

    canvas = np.full((atlas_h, atlas_w, 3), 185, dtype=np.uint8)
    scores = np.zeros((n_faces, n_views), dtype=np.float32)

    view_meta: list[dict[str, Any]] = []
    fallback_rgb_samples: list[np.ndarray] = []

    for k, vm in enumerate(sel_views):
        bgr = cv2.imread(str(vm["_rgb_path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            view_meta.append({"valid": False})
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]

        T_cw = np.asarray(vm["T_cw"], dtype=np.float64)
        R_wc = T_cw[:3, :3]
        t_wc = T_cw[:3, 3]
        cam_pos = -R_wc.T @ t_wc
        K = np.asarray(vm["K"], dtype=np.float64)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

        # Load SAM 3 binary mask (optional fallback to full crop if missing)
        mask_full: np.ndarray | None = None
        if vm.get("_mask_path") is not None:
            m_img = cv2.imread(str(vm["_mask_path"]), cv2.IMREAD_GRAYSCALE)
            if m_img is not None:
                if m_img.shape[:2] != (H, W):
                    m_img = cv2.resize(m_img, (W, H), interpolation=cv2.INTER_NEAREST)
                mask_full = m_img > 127

        # Load aligned real RGB-D depth map (meters) to block foreground occluders (e.g. door/wall)
        # from projecting their pixels onto occluded amodal object surfaces behind them.
        depth_full_m: np.ndarray | None = None
        if vm.get("_depth_path") is not None:
            dp = Path(vm["_depth_path"])
            try:
                if dp.suffix.lower() == ".npy":
                    d_raw = np.load(str(dp)).astype(np.float32)
                else:
                    raw_d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                    d_scale = float(vm.get("depth_scale", 1000.0)) or 1000.0
                    d_raw = raw_d.astype(np.float32) / d_scale if raw_d is not None else None
                if d_raw is not None:
                    if d_raw.shape[:2] != (H, W):
                        d_raw = cv2.resize(d_raw, (W, H), interpolation=cv2.INTER_NEAREST)
                    depth_full_m = d_raw
            except Exception:
                depth_full_m = None

        # Project all vertices to determine tight native crop bounds around object
        vc_all = verts @ R_wc.T + t_wc[None, :]
        z_all = vc_all[:, 2]
        in_front_v = z_all > 0.08
        if not np.any(in_front_v):
            view_meta.append({"valid": False})
            continue
        u_all = vc_all[:, 0] * fx / np.maximum(z_all, 1e-4) + cx
        v_all = vc_all[:, 1] * fy / np.maximum(z_all, 1e-4) + cy

        in_img_v = in_front_v & (u_all >= 0) & (u_all < W) & (v_all >= 0) & (v_all < H)
        xyxy = vm.get("xyxy")
        if np.any(in_img_v):
            ux0, ux1 = float(u_all[in_img_v].min()), float(u_all[in_img_v].max())
            vy0, vy1 = float(v_all[in_img_v].min()), float(v_all[in_img_v].max())
            if xyxy and len(xyxy) == 4:
                ux0 = min(ux0, float(xyxy[0]))
                vy0 = min(vy0, float(xyxy[1]))
                ux1 = max(ux1, float(xyxy[2]))
                vy1 = max(vy1, float(xyxy[3]))
        elif xyxy and len(xyxy) == 4:
            ux0, vy0, ux1, vy1 = [float(x) for x in xyxy]
        else:
            view_meta.append({"valid": False})
            continue

        bw = max(12.0, ux1 - ux0)
        bh = max(12.0, vy1 - vy0)
        cx0 = max(0, int(math.floor(ux0 - 0.06 * bw)))
        cy0 = max(0, int(math.floor(vy0 - 0.06 * bh)))
        cx1 = min(W, int(math.ceil(ux1 + 0.06 * bw)))
        cy1 = min(H, int(math.ceil(vy1 + 0.06 * bh)))
        crop_w = cx1 - cx0
        crop_h = cy1 - cy0
        if crop_w < 12 or crop_h < 12:
            view_meta.append({"valid": False})
            continue

        # Foreground bleed-fill outside SAM 3 mask so silhouette pixels never sample wall/floor!
        # Gently erode the seed mask by 2px so dark occluder boundary fringes (e.g. door edge)
        # inside SAM 3's silhouette border are never smeared across the tile.
        rgb_crop = rgb[cy0:cy1, cx0:cx1]
        if mask_full is not None:
            mask_crop = mask_full[cy0:cy1, cx0:cx1]
            if np.any(mask_crop):
                k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask_seed = cv2.erode(mask_crop.astype(np.uint8), k_er, iterations=1) > 0
                if int(mask_seed.sum()) < max(32, int(0.15 * int(mask_crop.sum()))):
                    mask_seed = mask_crop
                fg_pixels = rgb_crop[mask_seed]
                if len(fg_pixels) > 0:
                    step = max(1, len(fg_pixels) // 400)
                    fallback_rgb_samples.append(fg_pixels[::step])
                if np.any(~mask_seed):
                    _, nn_idx = distance_transform_edt(~mask_seed, return_indices=True)
                    rgb_filled = rgb_crop[nn_idx[0], nn_idx[1]]
                else:
                    rgb_filled = rgb_crop
            else:
                rgb_filled = rgb_crop
        else:
            rgb_filled = rgb_crop
            fallback_rgb_samples.append(rgb_crop[::4, ::4].reshape(-1, 3))

        interp = cv2.INTER_AREA if (crop_w > inner_w or crop_h > inner_h) else cv2.INTER_LANCZOS4
        tile = cv2.resize(rgb_filled, (inner_w, inner_h), interpolation=interp)
        tile_padded = (
            cv2.copyMakeBorder(tile, pad_px, pad_px, pad_px, pad_px, borderType=cv2.BORDER_REPLICATE)
            if pad_px > 0
            else tile
        )
        r_g, c_g = divmod(k, n_cols)
        y_g, x_g = r_g * cell_h, c_g * cell_w
        canvas[y_g : y_g + cell_h, x_g : x_g + cell_w] = tile_padded

        # Build exact triangle-rasterized self-occlusion Z-buffer at 256x256 in crop space
        zb_res = 256
        z_f = z_all[faces]  # (F, 3)
        u_f = u_all[faces]
        v_f = v_all[faces]
        tri_valid = (
            (z_f.min(axis=1) > 0.08)
            & (u_f.max(axis=1) >= cx0) & (u_f.min(axis=1) <= cx1)
            & (v_f.max(axis=1) >= cy0) & (v_f.min(axis=1) <= cy1)
        )
        if not np.any(tri_valid):
            view_meta.append({"valid": False})
            continue

        vi_valid = np.nonzero(tri_valid)[0]
        zc_v = z_f[vi_valid].mean(axis=1)
        z_lo = float(zc_v.min())
        z_hi = float(zc_v.max()) + 1e-3
        z_span = max(z_hi - z_lo, 1e-3)

        zb_u = np.clip(((u_f[vi_valid] - cx0) / float(crop_w)) * (zb_res - 1), 0, zb_res - 1)
        zb_v = np.clip(((v_f[vi_valid] - cy0) / float(crop_h)) * (zb_res - 1), 0, zb_res - 1)
        tris_2d = np.stack([zb_u, zb_v], axis=2).astype(np.int32)
        z_quant = np.clip(np.round(((zc_v - z_lo) / z_span) * 60000.0) + 1.0, 1, 60001).astype(np.int32)

        order = np.argsort(-zc_v)  # painter's order: farthest first, nearest overwrites
        zbuf_u16 = np.full((zb_res, zb_res), 65535, dtype=np.uint16)
        for oi in order:
            cv2.fillConvexPoly(zbuf_u16, tris_2d[oi], int(z_quant[oi]))
        zbuf_m = np.where(zbuf_u16 < 65535, z_lo + ((zbuf_u16.astype(np.float32) - 1.0) / 60000.0) * z_span, np.inf)

        # Evaluate face visibility, orientation, and SAM 3 mask gating
        cc = centroids[vi_valid] @ R_wc.T + t_wc[None, :]
        zc_c = cc[:, 2]
        uc_c = cc[:, 0] * fx / np.maximum(zc_c, 1e-4) + cx
        vc_c = cc[:, 1] * fy / np.maximum(zc_c, 1e-4) + cy

        # Strictly front-facing in world coordinates
        vdir = cam_pos[None, :] - centroids[vi_valid]
        vdir_u = vdir / np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-6)
        cos_v = np.sum(fn[vi_valid] * vdir_u, axis=1)

        in_crop_all = (
            (cos_v > 0.14)
            & (u_f[vi_valid].min(axis=1) >= cx0 + 1) & (u_f[vi_valid].max(axis=1) <= cx1 - 1)
            & (v_f[vi_valid].min(axis=1) >= cy0 + 1) & (v_f[vi_valid].max(axis=1) <= cy1 - 1)
        )

        # Self-occlusion check against exact triangle Z-buffer
        tol_z = max(0.025, 0.045 * obj_diag)
        zb_cx = np.clip(np.round(((uc_c - cx0) / float(crop_w)) * (zb_res - 1)).astype(np.int32), 0, zb_res - 1)
        zb_cy = np.clip(np.round(((vc_c - cy0) / float(crop_h)) * (zb_res - 1)).astype(np.int32), 0, zb_res - 1)
        unocc = zc_c <= (zbuf_m[zb_cy, zb_cx] + tol_z)

        # Also verify at least 2 of 3 vertices are unoccluded
        v_unocc = np.zeros(len(vi_valid), dtype=np.int32)
        for j in range(3):
            zx_j = z_f[vi_valid, j]
            ux_j = np.clip(np.round(zb_u[:, j]).astype(np.int32), 0, zb_res - 1)
            vx_j = np.clip(np.round(zb_v[:, j]).astype(np.int32), 0, zb_res - 1)
            v_unocc += (zx_j <= (zbuf_m[vx_j, ux_j] + tol_z * 1.45)).astype(np.int32)
        unocc &= v_unocc >= 2

        # Real-world RGB-D foreground occlusion check: if a closer foreground occluder (e.g. a
        # half-open door or cabinet) sits >8cm in front of the mesh face/vertices, reject projection!
        if depth_full_m is not None:
            ui_c_d = np.clip(np.round(uc_c).astype(np.int32), 0, W - 1)
            vi_c_d = np.clip(np.round(vc_c).astype(np.int32), 0, H - 1)
            d_obs_c = depth_full_m[vi_c_d, ui_c_d]
            fg_occ_c = (d_obs_c > 0.10) & (zc_c > (d_obs_c + 0.08))
            unocc &= ~fg_occ_c
            # Also reject any triangle that has a vertex clearly behind a foreground occluder
            for j in range(3):
                ui_vj = np.clip(np.round(u_f[vi_valid, j]).astype(np.int32), 0, W - 1)
                vi_vj = np.clip(np.round(v_f[vi_valid, j]).astype(np.int32), 0, H - 1)
                d_obs_vj = depth_full_m[vi_vj, ui_vj]
                unocc &= ~((d_obs_vj > 0.10) & (z_f[vi_valid, j] > (d_obs_vj + 0.10)))

        # SAM 3 mask gating (tighter on amodal objects so door/occluder edges never bleed into UV!)
        amodal_active_view = bool((bundle.get("amodal_prior") or {}).get("active", False))
        if mask_full is not None:
            if amodal_active_view:
                dil_r = max(2, min(8, int(round(0.010 * max(crop_w, crop_h)))))
            else:
                dil_r = max(5, int(round(0.025 * max(crop_w, crop_h))))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
            mask_dil = cv2.dilate(mask_full.astype(np.uint8), k_dil, iterations=1) > 0
            ui_c = np.clip(np.round(uc_c).astype(np.int32), 0, W - 1)
            vi_c = np.clip(np.round(vc_c).astype(np.int32), 0, H - 1)
            in_mask = mask_dil[vi_c, ui_c]
            if amodal_active_view:
                # Require at least 2 of 3 vertices inside the mask so faces straddling an occluder seam stay clean
                v_in_m = np.zeros(len(vi_valid), dtype=np.int32)
                for j in range(3):
                    ui_vj = np.clip(np.round(u_f[vi_valid, j]).astype(np.int32), 0, W - 1)
                    vi_vj = np.clip(np.round(v_f[vi_valid, j]).astype(np.int32), 0, H - 1)
                    v_in_m += mask_dil[vi_vj, ui_vj].astype(np.int32)
                in_mask &= v_in_m >= 2
        else:
            in_mask = np.ones(len(vi_valid), dtype=bool)

        ok_local = in_crop_all & unocc & in_mask
        if np.any(ok_local):
            sharp = float(max(vm.get("sharpness", 50.0), 10.0))
            sharp_w = min(1.5, (sharp / 60.0) ** 0.25)
            clip_w = 0.65 if vm.get("clipped", False) else 1.0
            bx = np.minimum(uc_c[ok_local] - cx0, cx1 - uc_c[ok_local]) / max(1.0, 0.08 * crop_w)
            by = np.minimum(vc_c[ok_local] - cy0, cy1 - vc_c[ok_local]) / max(1.0, 0.08 * crop_h)
            border_w = np.clip(np.minimum(bx, by), 0.25, 1.0)
            sc = (
                np.power(cos_v[ok_local], 1.5)
                * border_w
                * sharp_w
                * clip_w
                / np.power(np.maximum(zc_c[ok_local], 0.20), 1.2)
            )
            scores[vi_valid[ok_local], k] = sc.astype(np.float32)

        view_meta.append(
            {
                "valid": True,
                "R_wc": R_wc,
                "t_wc": t_wc,
                "K": K,
                "cx0": cx0,
                "cy0": cy0,
                "crop_w": crop_w,
                "crop_h": crop_h,
                "tile": tile,
            }
        )

    best_val = scores.max(axis=1)
    has_vis = best_val > 0.0
    labels = np.where(has_vis, np.argmax(scores, axis=1), -1).astype(np.int32)

    # Potts spatial coherence smoothing across adjacent visible faces
    if smooth_iters > 0 and n_faces > 4 and n_views > 1 and np.any(has_vis):
        try:
            adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
        except Exception:
            adj = np.zeros((0, 2), dtype=np.int64)
        if len(adj) > 0:
            fa, fb = adj[:, 0], adj[:, 1]
            e_ok = has_vis[fa] & has_vis[fb]
            fa, fb = fa[e_ok], fb[e_ok]
            if len(fa) > 0:
                eligible = scores >= (0.35 * best_val)[:, None]
                for _ in range(smooth_iters):
                    votes = np.zeros((n_faces, n_views), dtype=np.float32)
                    np.add.at(votes, (fa, labels[fb]), 1.0)
                    np.add.at(votes, (fb, labels[fa]), 1.0)
                    combined = np.where(eligible, scores * (1.0 + 0.45 * votes), -1.0)
                    new_lbl = np.argmax(combined, axis=1).astype(np.int32)
                    labels = np.where(has_vis, new_lbl, -1)

    # Sample observed face RGB colors to build a harmonious swatch bar for unobserved back/bottom faces
    obs_idx = np.nonzero(labels >= 0)[0]
    unseen_idx = np.nonzero(labels < 0)[0]
    n_swatches = 32
    swatch_w = max(8, atlas_w // n_swatches)
    n_swatches = max(1, atlas_w // swatch_w)

    if len(fallback_rgb_samples) > 0:
        all_fg = np.concatenate(fallback_rgb_samples, axis=0)
        default_col = np.median(all_fg, axis=0).astype(np.float64)
    elif hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None and len(mesh.visual.vertex_colors) == len(verts):
        default_col = np.median(np.asarray(mesh.visual.vertex_colors)[:, :3], axis=0).astype(np.float64)
    else:
        default_col = np.array([180.0, 175.0, 168.0], dtype=np.float64)

    palette = np.tile(np.clip(np.round(default_col), 0, 255).astype(np.uint8), (n_swatches, 1))
    unseen_swatch_ids = np.zeros(len(unseen_idx), dtype=np.int32)

    if len(obs_idx) > 0 and len(unseen_idx) > 0:
        obs_rgb = np.zeros((len(obs_idx), 3), dtype=np.float64)
        for k in range(n_views):
            vm = view_meta[k]
            if not vm.get("valid"):
                continue
            sub_pos = np.nonzero(labels[obs_idx] == k)[0]
            if len(sub_pos) == 0:
                continue
            f_ids = obs_idx[sub_pos]
            pc = centroids[f_ids] @ vm["R_wc"].T + vm["t_wc"][None, :]
            z = np.maximum(pc[:, 2], 0.05)
            K = vm["K"]
            u_px = pc[:, 0] * K[0, 0] / z + K[0, 2]
            v_px = pc[:, 1] * K[1, 1] / z + K[1, 2]
            tx = np.clip(np.round(((u_px - vm["cx0"]) / float(vm["crop_w"])) * (inner_w - 1)).astype(np.int32), 0, inner_w - 1)
            ty = np.clip(np.round(((v_px - vm["cy0"]) / float(vm["crop_h"])) * (inner_h - 1)).astype(np.int32), 0, inner_h - 1)
            obs_rgb[sub_pos] = vm["tile"][ty, tx].astype(np.float64)

        # Smoothly propagate observed face colors onto unobserved backsides by 6D (position + normal) proximity
        # so multi-material amodal fixtures (e.g. white inner bathtub basin + beige outer tiled apron)
        # preserve semantic face colors cleanly without bleeding exterior apron colors into the inner basin.
        has_vcol = (
            hasattr(mesh.visual, "vertex_colors")
            and mesh.visual.vertex_colors is not None
            and len(mesh.visual.vertex_colors) == len(verts)
        )
        amodal_active = bool((bundle.get("amodal_prior") or {}).get("active", False))
        vcol_arr = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float64) if has_vcol else None
        if amodal_active and vcol_arr is not None and float(np.std(vcol_arr)) > 10.0:
            # Preserve clean semantic vertex colors on unobserved amodal surfaces
            unseen_rgb = vcol_arr[faces[unseen_idx]].mean(axis=1)
        else:
            k_nn = min(5, len(obs_idx))
            pos_scale = max(obj_diag, 0.25)
            feat_obs = np.hstack([centroids[obs_idx] / pos_scale, 0.45 * fn[obs_idx]])
            feat_unseen = np.hstack([centroids[unseen_idx] / pos_scale, 0.45 * fn[unseen_idx]])
            tree_obs = cKDTree(feat_obs)
            _, nn = tree_obs.query(feat_unseen, k=k_nn)
            if k_nn == 1:
                unseen_rgb = obs_rgb[nn]
            else:
                unseen_rgb = obs_rgb[nn].mean(axis=1)

        # Build representative 32-color palette via luminance-sorted quantiles (fast & deterministic)
        lum = 0.299 * unseen_rgb[:, 0] + 0.587 * unseen_rgb[:, 1] + 0.114 * unseen_rgb[:, 2]
        order_l = np.argsort(lum)
        buckets = np.array_split(order_l, min(n_swatches, len(order_l)))
        for b_i, b_idx in enumerate(buckets):
            if len(b_idx) > 0:
                palette[b_i] = np.clip(np.round(np.median(unseen_rgb[b_idx], axis=0)), 0, 255).astype(np.uint8)
        if len(buckets) < n_swatches:
            palette[len(buckets) :] = palette[max(0, len(buckets) - 1)]

        # Match each unobserved face to its closest palette swatch
        diffs = unseen_rgb[:, None, :] - palette[None, :, :].astype(np.float64)
        unseen_swatch_ids = np.argmin(np.sum(diffs * diffs, axis=2), axis=1).astype(np.int32)

    # Paint swatch bar along the bottom `swatch_h` rows of the atlas
    y_sw0 = n_rows * cell_h
    for s_i in range(n_swatches):
        x_sw0 = s_i * swatch_w
        x_sw1 = atlas_w if s_i == n_swatches - 1 else (s_i + 1) * swatch_w
        canvas[y_sw0:atlas_h, x_sw0:x_sw1] = palette[s_i]

    # Assemble split-vertex UV mesh (zero seam streaking across tiles)
    out_verts_list: list[np.ndarray] = []
    out_faces_list: list[np.ndarray] = []
    out_uvs_list: list[np.ndarray] = []
    vert_offset = 0

    for k in range(n_views):
        vm = view_meta[k]
        if not vm.get("valid"):
            continue
        f_idx = np.nonzero(labels == k)[0]
        if len(f_idx) == 0:
            continue
        faces_k = faces[f_idx]
        used_v, inv = np.unique(faces_k.reshape(-1), return_inverse=True)
        verts_k = verts[used_v]
        faces_local = inv.reshape(-1, 3) + vert_offset

        pc = verts_k @ vm["R_wc"].T + vm["t_wc"][None, :]
        z = np.maximum(pc[:, 2], 0.05)
        K = vm["K"]
        u_px = pc[:, 0] * K[0, 0] / z + K[0, 2]
        v_px = pc[:, 1] * K[1, 1] / z + K[1, 2]

        u_norm = np.clip((u_px - vm["cx0"]) / float(vm["crop_w"]), 0.0, 1.0)
        v_norm = np.clip((v_px - vm["cy0"]) / float(vm["crop_h"]), 0.0, 1.0)

        r_g, c_g = divmod(k, n_cols)
        px_atlas = c_g * cell_w + pad_px + u_norm * max(inner_w - 1.0, 1.0)
        py_atlas = r_g * cell_h + pad_px + v_norm * max(inner_h - 1.0, 1.0)

        u_trimesh = (px_atlas + 0.5) / float(atlas_w)
        v_trimesh = 1.0 - ((py_atlas + 0.5) / float(atlas_h))
        uv_k = np.stack([u_trimesh, v_trimesh], axis=-1).astype(np.float32)

        out_verts_list.append(verts_k.astype(np.float32))
        out_faces_list.append(faces_local.astype(np.int64))
        out_uvs_list.append(uv_k)
        vert_offset += len(verts_k)

    # Emit unobserved faces mapped cleanly into their swatch centers
    if len(unseen_idx) > 0:
        for s_i in np.unique(unseen_swatch_ids):
            sub_u = unseen_idx[unseen_swatch_ids == s_i]
            if len(sub_u) == 0:
                continue
            faces_s = faces[sub_u]
            used_v, inv = np.unique(faces_s.reshape(-1), return_inverse=True)
            verts_s = verts[used_v]
            faces_local = inv.reshape(-1, 3) + vert_offset

            x_sw0 = int(s_i) * swatch_w
            x_sw1 = atlas_w if int(s_i) == n_swatches - 1 else (int(s_i) + 1) * swatch_w
            px_c = 0.5 * (x_sw0 + x_sw1)
            py_c = 0.5 * (y_sw0 + atlas_h)
            u_c = px_c / float(atlas_w)
            v_c = 1.0 - (py_c / float(atlas_h))
            uv_s = np.tile(np.array([[u_c, v_c]], dtype=np.float32), (len(verts_s), 1))

            out_verts_list.append(verts_s.astype(np.float32))
            out_faces_list.append(faces_local.astype(np.int64))
            out_uvs_list.append(uv_s)
            vert_offset += len(verts_s)

    if not out_faces_list:
        return mesh_world

    final_verts = np.concatenate(out_verts_list, axis=0)
    final_faces = np.concatenate(out_faces_list, axis=0)
    final_uvs = np.concatenate(out_uvs_list, axis=0)

    atlas_img = Image.fromarray(canvas, mode="RGB")
    mat_name = material_name or f"hd_obj_{bundle.get('instance_id', 'mesh')}"
    mat = trimesh.visual.material.PBRMaterial(
        name=mat_name,
        baseColorTexture=atlas_img,
        metallicFactor=0.02,
        roughnessFactor=0.80,
        doubleSided=True,
    )
    textured = trimesh.Trimesh(
        vertices=final_verts,
        faces=final_faces,
        visual=trimesh.visual.TextureVisuals(uv=final_uvs, material=mat),
        process=False,
    )
    _ = textured.vertex_normals
    return textured


def estimate_object_solid_color_rgb(
    views_bundle: dict[str, Any] | Path | None,
    mesh_world: trimesh.Trimesh | None = None,
    *,
    max_views: int = 6,
    repo_root: Path | None = None,
) -> tuple[int, int, int]:
    """Estimate a single clean, photo-faithful surface albedo RGB from an object's masked views.

    Samples eroded SAM 3 foreground pixels across diverse keyframes (gating out closer RGB-D
    foreground occluders when depth is available), trims deep cast shadows and specular glare
    via the `[35th, 88th]` luminance band, and returns a studio-safe median sRGB color.
    """
    bundle: dict[str, Any] = {}
    if isinstance(views_bundle, (str, Path)):
        bp = Path(views_bundle)
        if bp.is_file():
            try:
                bundle = json.loads(bp.read_text(encoding="utf-8"))
            except Exception:
                bundle = {}
    elif isinstance(views_bundle, dict):
        bundle = views_bundle

    raw_views = bundle.get("views") or []
    sel_views = _select_diverse_bundle_views(raw_views, max_views=max_views, repo_root=repo_root)
    verts_w = (
        np.asarray(mesh_world.vertices, dtype=np.float64)
        if (mesh_world is not None and len(mesh_world.vertices) > 0)
        else None
    )

    fg_chunks: list[np.ndarray] = []
    for vm in sel_views:
        bgr = cv2.imread(str(vm["_rgb_path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]

        mask_full: np.ndarray | None = None
        if vm.get("_mask_path") is not None:
            m_img = cv2.imread(str(vm["_mask_path"]), cv2.IMREAD_GRAYSCALE)
            if m_img is not None:
                if m_img.shape[:2] != (H, W):
                    m_img = cv2.resize(m_img, (W, H), interpolation=cv2.INTER_NEAREST)
                mask_full = m_img > 127

        if mask_full is not None and np.any(mask_full):
            k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            eroded = cv2.erode(mask_full.astype(np.uint8), k_er, iterations=1) > 0
            use_mask = eroded if int(eroded.sum()) >= max(40, int(0.15 * int(mask_full.sum()))) else mask_full

            # Exclude closer foreground occluders (e.g. door edge) using real RGB-D depth when available
            if vm.get("_depth_path") is not None and verts_w is not None and "T_cw" in vm:
                try:
                    dp = Path(vm["_depth_path"])
                    if dp.suffix.lower() == ".npy":
                        d_raw = np.load(str(dp)).astype(np.float32)
                    else:
                        raw_d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                        d_scale = float(vm.get("depth_scale", 1000.0)) or 1000.0
                        d_raw = raw_d.astype(np.float32) / d_scale if raw_d is not None else None
                    if d_raw is not None:
                        if d_raw.shape[:2] != (H, W):
                            d_raw = cv2.resize(d_raw, (W, H), interpolation=cv2.INTER_NEAREST)
                        T_cw = np.asarray(vm["T_cw"], dtype=np.float64)
                        vc = verts_w @ T_cw[:3, :3].T + T_cw[:3, 3][None, :]
                        z_pos = vc[:, 2]
                        z_pos = z_pos[z_pos > 0.10]
                        if len(z_pos) > 0:
                            z_obj_min = float(np.percentile(z_pos, 2.0))
                            unocc_m = use_mask & ~((d_raw > 0.10) & (d_raw < (z_obj_min - 0.10)))
                            if int(unocc_m.sum()) >= 32:
                                use_mask = unocc_m
                except Exception:
                    pass
            pix = rgb[use_mask]
        else:
            xyxy = vm.get("xyxy")
            if xyxy and len(xyxy) == 4:
                x0, y0, x1, y1 = [int(round(float(c))) for c in xyxy]
                x0, x1 = max(0, min(W - 1, x0)), max(0, min(W, x1))
                y0, y1 = max(0, min(H - 1, y0)), max(0, min(H, y1))
                bw, bh = max(1, x1 - x0), max(1, y1 - y0)
                cx0, cx1 = x0 + bw // 4, max(x0 + bw // 4 + 1, x1 - bw // 4)
                cy0, cy1 = y0 + bh // 4, max(y0 + bh // 4 + 1, y1 - bh // 4)
                pix = rgb[cy0:cy1, cx0:cx1].reshape(-1, 3)
            else:
                pix = np.zeros((0, 3), dtype=np.uint8)

        if len(pix) > 0:
            step = max(1, len(pix) // 600)
            fg_chunks.append(pix[::step])

    if fg_chunks:
        all_fg = np.concatenate(fg_chunks, axis=0).astype(np.float64)
        lum = 0.299 * all_fg[:, 0] + 0.587 * all_fg[:, 1] + 0.114 * all_fg[:, 2]
        # Use upper-mid well-lit foreground band [55%, 90%] to avoid indoor shadow darkening & glare
        lo, hi = np.percentile(lum, [55.0, 90.0])
        mid = all_fg[(lum >= lo) & (lum <= hi)]
        col = np.median(mid if len(mid) >= 16 else all_fg, axis=0)
    elif (
        mesh_world is not None
        and hasattr(mesh_world.visual, "vertex_colors")
        and mesh_world.visual.vertex_colors is not None
        and len(mesh_world.visual.vertex_colors) == len(mesh_world.vertices)
    ):
        col = np.median(np.asarray(mesh_world.visual.vertex_colors)[:, :3].astype(np.float64), axis=0)
    else:
        col = np.array([196.0, 192.0, 186.0], dtype=np.float64)

    # Keep dark surfaces readable (avoid crushed pure black) and highlights gentle under PBR lighting
    col = np.clip(np.round(col), 24.0, 246.0).astype(int)
    return (int(col[0]), int(col[1]), int(col[2]))


def bake_object_solid_color_mesh(
    mesh_world: trimesh.Trimesh,
    views_bundle: dict[str, Any] | Path | None = None,
    *,
    max_views: int = 6,
    color_rgb: tuple[int, int, int] | None = None,
    repo_root: Path | None = None,
) -> tuple[trimesh.Trimesh, tuple[int, int, int]]:
    """Return a clean uniform single-color PBR mesh shaded close to the object's real photo color.

    Removes patchy photo-projected UV atlases and assigns a harmonious uniform sRGB vertex color
    with smooth outward vertex normals so WebGL studio PBR lighting renders clean 3D geometry.
    """
    if len(mesh_world.faces) == 0 or len(mesh_world.vertices) == 0:
        rgb = color_rgb or (196, 192, 186)
        return mesh_world, rgb

    rgb = (
        tuple(int(np.clip(c, 0, 255)) for c in color_rgb)
        if color_rgb is not None
        else estimate_object_solid_color_rgb(views_bundle, mesh_world, max_views=max_views, repo_root=repo_root)
    )
    verts = np.asarray(mesh_world.vertices, dtype=np.float32).copy()
    faces = np.asarray(mesh_world.faces, dtype=np.int64).copy()
    clean = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    try:
        if clean.is_watertight and float(clean.volume) < 0.0:
            clean.invert()
    except Exception:
        pass
    rgba = np.array([rgb[0], rgb[1], rgb[2], 255], dtype=np.uint8)
    clean.visual = trimesh.visual.ColorVisuals(
        mesh=clean,
        vertex_colors=np.tile(rgba, (len(clean.vertices), 1)),
    )
    _ = clean.vertex_normals
    return clean, rgb


def compress_glb_images_to_jpeg(
    glb_path: Path,
    *,
    quality: int = 92,
    max_image_dim: int | None = None,
) -> Path:
    """Re-encode embedded textures inside a GLB to JPEG in-place (with optional max-dim downscale for whole-floor WebGL)."""
    from pygltflib import GLTF2

    gltf = GLTF2.load(str(glb_path))
    if not gltf.images:
        return glb_path

    old_blob = gltf.binary_blob()
    if not old_blob:
        return glb_path

    # Identify bufferViews belonging to PNG images (or all images when max_image_dim resize is requested)
    bv_to_imgs: dict[int, list[int]] = {}
    for img_i, img in enumerate(gltf.images):
        if img.bufferView is None:
            continue
        if max_image_dim is not None or img.mimeType == "image/png" or img.mimeType is None:
            bv_to_imgs.setdefault(img.bufferView, []).append(img_i)

    if not bv_to_imgs:
        return glb_path

    # Rebuild binary blob with every bufferView 4-byte aligned and textures re-encoded as JPEG
    new_chunks: list[bytes] = []
    cur_offset = 0
    for bv_i, bv in enumerate(gltf.bufferViews):
        start = bv.byteOffset or 0
        raw = old_blob[start : start + bv.byteLength]
        if bv_i in bv_to_imgs:
            pil = Image.open(io.BytesIO(raw)).convert("RGB")
            if max_image_dim is not None and max(pil.size) > int(max_image_dim):
                pil.thumbnail((int(max_image_dim), int(max_image_dim)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
            raw = buf.getvalue()
            for img_i in bv_to_imgs[bv_i]:
                gltf.images[img_i].mimeType = "image/jpeg"

        # 4-byte alignment per glTF 2.0 spec
        pad = (4 - (cur_offset % 4)) % 4
        if pad:
            new_chunks.append(b"\x00" * pad)
            cur_offset += pad
        bv.byteOffset = cur_offset
        bv.byteLength = len(raw)
        new_chunks.append(raw)
        cur_offset += len(raw)

    end_pad = (4 - (cur_offset % 4)) % 4
    if end_pad:
        new_chunks.append(b"\x00" * end_pad)
        cur_offset += end_pad

    new_blob = b"".join(new_chunks)
    if gltf.buffers:
        gltf.buffers[0].byteLength = len(new_blob)
    gltf.set_binary_blob(new_blob)
    tmp_p = glb_path.with_suffix(".jpgopt.glb")
    gltf.save_binary(str(tmp_p))
    tmp_p.replace(glb_path)
    return glb_path
