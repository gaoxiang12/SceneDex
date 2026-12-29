#!/usr/bin/env python3
"""Render full 30 FPS AR video of all Stage 4 complete 3D meshes in exact Metric6D highlight style.

Uses `../3pt` `threept.demo.renderer.render_scene_composite` + `compose_pose_overlay` directly:
  - Per-pixel GPU Z-buffered multi-object rasterization (nvdiffrast)
  - Real LiDAR depth-occlusion gating (hides objects behind walls / closer foreground objects)
  - Cinema 3-point studio shading + Blinn-Phong specular + Fresnel rim glow (DEMO_PALETTE)
  - Glowing anti-aliased silhouette + internal CAD geometric crease edges (NO 3D wireframe boxes!)
  - Compact anti-overlap glass pill instance labels + Metric6D-style HUD
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
THREEPT_ROOT = REPO_ROOT.parent / "3pt"
if str(THREEPT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(THREEPT_ROOT / "src"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.schema import OBB3D, SceneMap
from threept.demo.renderer import (
    DEMO_PALETTE,
    CompositeFrame,
    SceneObject,
    _obsidian_studio_bg,
    compose_pose_overlay,
    compose_split_wipe,
    compose_studio_3d,
    render_cad_turntable_card,
    render_scene_composite,
    smoothstep,
)
from threept.renderer import BatchMeshRenderer, MeshAsset, load_mesh_asset


def _category_color_demo(category: str, rank_idx: int) -> tuple[int, int, int]:
    """Stable vibrant Metric6D DEMO_PALETTE color per object/category."""
    digest = hashlib.md5(f"{category}_{rank_idx}".encode("utf-8")).digest()
    return DEMO_PALETTE[digest[0] % len(DEMO_PALETTE)]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _resolve_label_rect(
    desired_x: int,
    desired_y: int,
    box_w: int,
    box_h: int,
    placed: list[tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    top_margin: int = 48,
) -> tuple[int, int, int, int]:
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


def _apply_depth_occlusion(
    comp: CompositeFrame,
    depth_mm: np.ndarray | None,
    occ_tol_mm: float = 280.0,
) -> CompositeFrame:
    """Mask out rendered 3D mesh pixels occluded behind real walls/closer foreground objects (flicker-free)."""
    if depth_mm is None:
        return comp
    fg = comp.instance_id >= 0
    if not np.any(fg):
        return comp
    raw_occ = fg & (depth_mm > 150.0) & (comp.depth > depth_mm + occ_tol_mm)
    if not np.any(raw_occ):
        return comp
    # Morphological open+close removes noisy LiDAR depth edge speckles that cause frame-to-frame flicker
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    occ_u8 = cv2.morphologyEx(raw_occ.astype(np.uint8) * 255, cv2.MORPH_OPEN, k5)
    occ_u8 = cv2.morphologyEx(occ_u8, cv2.MORPH_CLOSE, k5)
    occluded = (occ_u8 > 127) & fg
    if not np.any(occluded):
        return comp

    inst = comp.instance_id.copy()
    inst[occluded] = -1
    depth = comp.depth.copy()
    depth[occluded] = 0.0
    normal = comp.normal_cam.copy()
    normal[occluded] = 0.0
    albedo = comp.albedo.copy()
    albedo[occluded] = 0.0

    # Recompute outer & inter-instance boundary after occlusion masking
    fg2 = inst >= 0
    pad = np.pad(inst, 1, mode="edge")
    diff = (
        (inst != pad[:-2, 1:-1])
        | (inst != pad[2:, 1:-1])
        | (inst != pad[1:-1, :-2])
        | (inst != pad[1:-1, 2:])
    )
    outer = fg2 & diff
    edge = outer | (comp.edge_mask & fg2)
    return CompositeFrame(
        depth=depth,
        normal_cam=normal,
        albedo=albedo,
        instance_id=inst,
        edge_mask=edge,
        outer_edge=outer,
    )


def _obb_from_world_mesh(mesh_w: trimesh.Trimesh, T_wo: np.ndarray) -> OBB3D:
    R = np.asarray(T_wo[:3, :3], dtype=np.float64)
    t = np.asarray(T_wo[:3, 3], dtype=np.float64)
    verts_w = np.asarray(mesh_w.vertices, dtype=np.float64)
    local = (verts_w - t[None, :]) @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    center_w = t + R @ (0.5 * (lo + hi))
    extent = np.maximum(hi - lo, 0.02)
    return OBB3D(
        center=center_w.tolist(),
        extent=extent.tolist(),
        rotation=R.tolist(),
        yaw_rad=float(np.arctan2(R[1, 0], R[0, 0])),
    )


def _draw_world_floor_grid(
    canvas: np.ndarray,
    R_cw: np.ndarray,
    t_cw_mm: np.ndarray,
    K: np.ndarray,
    center_xy_mm: np.ndarray,
    z_floor_mm: float,
    half_span_mm: float = 3600.0,
    step_mm: float = 500.0,
) -> None:
    """Draw a sleek architectural 3D perspective floor grid on world z = z_floor_mm."""
    overlay = canvas.copy()
    cx, cy = float(center_xy_mm[0]), float(center_xy_mm[1])
    xs = np.arange(cx - half_span_mm, cx + half_span_mm + 1.0, step_mm)
    ys = np.arange(cy - half_span_mm, cy + half_span_mm + 1.0, step_mm)

    def _draw_seg(p0_w: np.ndarray, p1_w: np.ndarray, col: tuple[int, int, int], thick: int = 1) -> None:
        p0 = R_cw @ p0_w + t_cw_mm
        p1 = R_cw @ p1_w + t_cw_mm
        z_near = 150.0
        if p0[2] < z_near and p1[2] < z_near:
            return
        if p0[2] < z_near:
            alpha = (z_near - p0[2]) / max(p1[2] - p0[2], 1e-6)
            p0 = p0 + alpha * (p1 - p0)
        elif p1[2] < z_near:
            alpha = (z_near - p1[2]) / max(p0[2] - p1[2], 1e-6)
            p1 = p1 + alpha * (p0 - p1)
        uv0 = K @ p0
        uv1 = K @ p1
        q0 = (int(round(uv0[0] / uv0[2])), int(round(uv0[1] / uv0[2])))
        q1 = (int(round(uv1[0] / uv1[2])), int(round(uv1[1] / uv1[2])))
        if max(abs(q0[0]), abs(q0[1]), abs(q1[0]), abs(q1[1])) > 16000:
            return
        cv2.line(overlay, q0, q1, col, thick, cv2.LINE_AA)

    for i, x in enumerate(xs):
        major = (i % 2 == 0)
        col = (44, 62, 92) if major else (24, 34, 52)
        _draw_seg(
            np.array([x, cy - half_span_mm, z_floor_mm]),
            np.array([x, cy + half_span_mm, z_floor_mm]),
            col,
        )
    for j, y in enumerate(ys):
        major = (j % 2 == 0)
        col = (44, 62, 92) if major else (24, 34, 52)
        _draw_seg(
            np.array([cx - half_span_mm, y, z_floor_mm]),
            np.array([cx + half_span_mm, y, z_floor_mm]),
            col,
        )
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, dst=canvas)


def _look_at_world_camera(cam_pos_mm: np.ndarray, target_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build OpenCV (R_cw, t_cw_mm) looking from cam_pos_mm toward target_mm with world +Z up."""
    fwd = target_mm - cam_pos_mm
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R_cw = np.stack([right, down, fwd], axis=0)
    t_cw = -R_cw @ cam_pos_mm
    return R_cw, t_cw


def _render_orbit_finale_frames(
    renderer: BatchMeshRenderer,
    meshes_gpu: dict[int, MeshAsset],
    obj_records: list[dict],
    last_ar_rgb: np.ndarray,
    out_w: int,
    out_h: int,
    font_hud,
    font_label,
    kf_dir: Path,
    *,
    orbit_frames: int = 300,
    gallery_frames: int = 165,
) -> list[np.ndarray]:
    """Generate Act 2 (Full-Scene 360° 3D Orbit Reveal) + Act 3 (8-Asset Synchronized Turntable Gallery)."""
    frames_out: list[np.ndarray] = []
    if not obj_records:
        return frames_out

    # Compute scene 3D centroid, floor height, and horizontal radius from verified objects
    centers_mm = np.stack([r["center_w_m"] * 1000.0 for r in obj_records], axis=0)
    # Robust median-ish center so single distant objects don't pull the camera off-center
    c_min = np.percentile(centers_mm, 5, axis=0)
    c_max = np.percentile(centers_mm, 95, axis=0)
    target_mm = 0.5 * (c_min + c_max)
    span_xy = float(np.hypot(c_max[0] - c_min[0], c_max[1] - c_min[1]))
    orbit_radius_mm = float(np.clip(span_xy * 1.06, 3200.0, 6600.0))
    z_floor_mm = float(np.percentile(centers_mm[:, 2] - np.array([r["extents_m"][1] * 500.0 for r in obj_records]), 10))
    z_floor_mm = float(np.clip(z_floor_mm, -1450.0, -900.0))

    fov_x_deg = 54.0
    f_px = 0.5 * float(out_w) / np.tan(0.5 * np.deg2rad(fov_x_deg))
    K_orb = np.array([[f_px, 0.0, 0.5 * out_w], [0.0, f_px, 0.5 * out_h], [0.0, 0.0, 1.0]], dtype=np.float64)
    bg_studio = _obsidian_studio_bg((out_h, out_w))

    # Helper to render one full-scene orbit frame
    def _render_scene_view(az_deg: float, el_deg: float, wipe_p: float, show_labels: bool) -> np.ndarray:
        az = np.deg2rad(az_deg)
        el = np.deg2rad(el_deg)
        cam_off = np.array(
            [
                orbit_radius_mm * np.cos(el) * np.cos(az),
                orbit_radius_mm * np.cos(el) * np.sin(az),
                orbit_radius_mm * np.sin(el),
            ],
            dtype=np.float64,
        )
        cam_pos = target_mm + cam_off
        R_cw, t_cw = _look_at_world_camera(cam_pos, target_mm)

        s_objs: list[SceneObject] = []
        for rec in obj_records:
            s_objs.append(
                SceneObject(
                    obj_id=rec["obj_id"],
                    R=R_cw @ rec["R_wo"],
                    t=R_cw @ rec["t_wo_mm"] + t_cw,
                    score=rec["iou"],
                    color=rec["color"],
                    label=rec["tag"],
                )
            )
        comp = render_scene_composite(
            renderer, meshes_gpu, s_objs, K_orb, (out_h, out_w),
            normal_edge_thresh=0.28, depth_edge_ratio=0.015,
        )

        # Render obsidian studio background + 3D architectural floor grid once
        base_canvas = bg_studio.copy()
        _draw_world_floor_grid(
            base_canvas, R_cw, t_cw, K_orb, target_mm[:2], z_floor_mm,
            half_span_mm=max(3200.0, span_xy * 0.65), step_mm=500.0,
        )
        fg = comp.instance_id >= 0

        def _shade_onto_grid(s_mode: str, e_alpha: float) -> np.ndarray:
            from threept.demo.renderer import shade_studio

            out = base_canvas.astype(np.float32)
            if np.any(fg):
                shaded = shade_studio(comp, s_objs, mode=s_mode).astype(np.float32)
                out[fg] = shaded[fg]
                e_soft = cv2.GaussianBlur(comp.edge_mask.astype(np.float32), (3, 3), sigmaX=0.65)
                e_soft = np.clip(e_soft * 1.4, 0.0, 1.0)[..., None] * e_alpha
                if s_mode == "per_instance":
                    lut = np.array([r["color"] for r in obj_records], dtype=np.float32)
                    ecol = np.clip(lut[np.maximum(comp.instance_id, 0)] * 1.15 + 55.0, 0.0, 255.0)
                else:
                    ecol = np.array([150.0, 220.0, 255.0], dtype=np.float32)
                out = out * (1.0 - e_soft) + ecol * e_soft
            return np.clip(np.rint(out), 0, 255).astype(np.uint8)

        if wipe_p <= 0.0:
            frame_rgb = _shade_onto_grid("cad_color", e_alpha=0.28)
            mode_txt = "Real-Texture 3D Object Map"
        elif wipe_p >= 1.0:
            frame_rgb = _shade_onto_grid("per_instance", e_alpha=0.88)
            mode_txt = "Metric6D Highlighted 3D Instances"
        else:
            left_img = _shade_onto_grid("cad_color", e_alpha=0.28)
            right_img = _shade_onto_grid("per_instance", e_alpha=0.88)
            frame_rgb = compose_split_wipe(left_img, right_img, wipe_p)
            mode_txt = "Textured 3D  ->  Instance 3D"

        # Draw sleek HUD + floating hero labels in second half
        pil_base = Image.fromarray(frame_rgb).convert("RGBA")
        overlay = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        hud_text = (
            f"SceneDex 360° 3D Orbit Reveal  |  {mode_txt}  |  "
            f"{len(obj_records)} QA-Verified 3D Objects  |  Azimuth {az_deg % 360:5.1f}°"
        )
        hb = draw.textbbox((0, 0), hud_text, font=font_hud)
        hud_h = (hb[3] - hb[1]) + 16
        draw.rectangle([(0, 0), (out_w, hud_h)], fill=(10, 14, 22, 200))
        draw.text((14, 8), hud_text, font=font_hud, fill=(242, 248, 255, 255))

        if show_labels and np.any(fg):
            inst_map = comp.instance_id
            reqs = []
            for s_idx, rec in enumerate(obj_records):
                ys, xs = np.nonzero(inst_map == s_idx)
                if len(xs) < 420:
                    continue
                cx = int(round(float(xs.mean())))
                cy = int(round(float(np.percentile(ys, 28))))
                reqs.append((cx, cy, rec["tag"], rec["color"], -len(xs)))
            reqs.sort(key=lambda x: x[4])
            placed: list[tuple[int, int, int, int]] = []
            for ax, ay, tag, col, _ in reqs[:10]:
                tb = draw.textbbox((0, 0), tag, font=font_label)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                bw, bh = tw + 20, th + 8
                rect = _resolve_label_rect(ax, ay, bw, bh, placed, out_w, out_h, top_margin=hud_h + 8)
                placed.append(rect)
                rx1, ry1, rx2, ry2 = rect
                draw.rounded_rectangle([(rx1, ry1), (rx2, ry2)], radius=5, fill=(12, 16, 24, 195), outline=(*col, 235), width=2)
                draw.rectangle([(rx1 + 2, ry1 + 2), (rx1 + 6, ry2 - 2)], fill=(*col, 255))
                draw.text((rx1 + 11, ry1 + 4 - tb[1]), tag, font=font_label, fill=(248, 250, 255, 255))

        return np.asarray(Image.alpha_composite(pil_base, overlay).convert("RGB"))

    # 1. Cross-fade (0.7s = 21 frames) from last AR frame into start of 360° 3D Orbit
    start_az = -125.0
    first_orb = _render_scene_view(start_az, 32.0, 0.0, False)
    for k in range(21):
        a = smoothstep(k / 20.0)
        blend = np.clip(np.rint((1.0 - a) * last_ar_rgb.astype(np.float32) + a * first_orb.astype(np.float32)), 0, 255).astype(np.uint8)
        frames_out.append(blend)

    # 2. Full-Scene 360° 3D Orbit (textured -> laser split-wipe at 45-58% -> per-instance highlighted!)
    for k in range(orbit_frames):
        u = k / float(max(1, orbit_frames - 1))
        eased = 0.25 * u + 0.75 * smoothstep(u)
        az_deg = start_az + 360.0 * eased
        el_deg = 32.0 - 7.0 * np.sin(2.0 * np.pi * u) + 4.0 * np.sin(np.pi * u)
        if u < 0.44:
            wipe_p = 0.0
        elif u > 0.56:
            wipe_p = 1.0
        else:
            wipe_p = smoothstep((u - 0.44) / 0.12)
        show_lbl = u >= 0.58
        fr = _render_scene_view(az_deg, el_deg, wipe_p, show_lbl)
        frames_out.append(fr)
        if k in (45, 150, 240):
            cv2.imwrite(
                str(kf_dir / f"orbit_scene_{k:03d}.jpg"),
                cv2.cvtColor(fr, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 93],
            )

    # 3. Act 3: Synchronized 360° Turntable Showcase Gallery of top 8 hero reconstructed 3D assets!
    # Pick 8 diverse hero categories prioritizing highest MV IoU & recognizable everyday objects
    hero_priority = ["microwave", "toaster", "coffee table", "speaker", "stove", "stool", "printer", "jacket", "tv", "sofa", "book"]
    heroes: list[dict] = []
    used_ids: set[str] = set()
    for pref_cat in hero_priority:
        cands = [r for r in obj_records if r["category"].lower() == pref_cat and r["instance_id"] not in used_ids]
        if cands:
            cands.sort(key=lambda r: -r["iou"])
            heroes.append(cands[0])
            used_ids.add(cands[0]["instance_id"])
        if len(heroes) >= 8:
            break
    if len(heroes) < 8:
        for r in sorted(obj_records, key=lambda x: -x["iou"]):
            if r["instance_id"] not in used_ids:
                heroes.append(r)
                used_ids.add(r["instance_id"])
            if len(heroes) >= 8:
                break

    if heroes and gallery_frames > 0:
        cols, rows = 4, 2
        hud_top = 42
        pad = 10
        cell_w = (out_w - pad * (cols + 1)) // cols
        cell_h = (out_h - hud_top - pad * (rows + 1)) // rows
        card_sz = min(cell_w, cell_h - 32)
        last_orb_rgb = frames_out[-1]

        for k in range(gallery_frames):
            u = k / float(max(1, gallery_frames - 1))
            yaw = 360.0 * (0.2 * u + 0.8 * smoothstep(u))
            canvas = bg_studio.copy()
            pil_g = Image.fromarray(canvas).convert("RGBA")
            ov_g = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            draw_g = ImageDraw.Draw(ov_g)
            title = f"SceneDex Stage 4  |  Reconstructed 3D Object Gallery (360° Turntable)  |  Top {len(heroes)} Verified Assets"
            draw_g.rectangle([(0, 0), (out_w, hud_top)], fill=(10, 14, 22, 210))
            draw_g.text((14, 10), title, font=font_hud, fill=(242, 248, 255, 255))

            for idx_h, rec in enumerate(heroes[:8]):
                rr, cc = divmod(idx_h, cols)
                x0 = pad + cc * (cell_w + pad)
                y0 = hud_top + pad + rr * (cell_h + pad)
                # Build upright OpenCV camera rotation: canonical +Y_up -> OpenCV -Y_up (right-side up!)
                # Apply the object's true world upright alignment (R_wo's roll/pitch) then orbit horizontally!
                az_r = np.deg2rad(yaw + idx_h * 22.0)
                el_r = np.deg2rad(22.0)
                cam_dir_w = np.array(
                    [np.cos(el_r) * np.cos(az_r), np.cos(el_r) * np.sin(az_r), np.sin(el_r)],
                    dtype=np.float64,
                )
                R_cw_card, _ = _look_at_world_camera(cam_dir_w * 1000.0, np.zeros(3, dtype=np.float64))
                R_pose_card = R_cw_card @ rec["R_wo"]
                card = render_cad_turntable_card(
                    renderer,
                    meshes_gpu[rec["obj_id"]],
                    size=card_sz,
                    R_pose=R_pose_card,
                    shade_mode="cad_color",
                    tint_color=rec["color"],
                )
                cx0 = x0 + (cell_w - card_sz) // 2
                cy0 = y0 + 2
                # Paste turntable card directly onto pil_g
                pil_g.paste(Image.fromarray(card).convert("RGBA"), (cx0, cy0))
                draw_g.rounded_rectangle(
                    [(x0, y0), (x0 + cell_w, y0 + cell_h)],
                    radius=8,
                    outline=(*rec["color"], 210),
                    width=2,
                )
                ext_s = rec["extents_m"]
                cap = f"{rec['tag']}  ({ext_s[0]*100:.0f}×{ext_s[2]*100:.0f}×{ext_s[1]*100:.0f}cm)"
                if len(cap) > 28:
                    cap = f"{rec['tag']}  IoU={rec['iou']:.2f}"
                draw_g.rectangle([(x0 + 2, y0 + cell_h - 28), (x0 + cell_w - 2, y0 + cell_h - 2)], fill=(10, 14, 22, 210))
                draw_g.text((x0 + 8, y0 + cell_h - 23), cap, font=font_label, fill=(244, 248, 255, 255))

            gal_rgb = np.asarray(Image.alpha_composite(pil_g, ov_g).convert("RGB"))
            if k < 15:
                a = smoothstep(k / 14.0)
                gal_rgb = np.clip(np.rint((1.0 - a) * last_orb_rgb.astype(np.float32) + a * gal_rgb.astype(np.float32)), 0, 255).astype(np.uint8)
            frames_out.append(gal_rgb)
            if k == gallery_frames // 2:
                cv2.imwrite(
                    str(kf_dir / "orbit_hero_gallery.jpg"),
                    cv2.cvtColor(gal_rgb, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 93],
                )

    return frames_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage 4 complete 3D meshes in Metric6D highlight style.")
    parser.add_argument("--stage2-map", type=Path, default=Path("result/stage2_42446540_vga"))
    parser.add_argument("--stage4-dir", type=Path, default=Path("result/stage4_42446540"))
    parser.add_argument("--scene-dir", type=Path, default=Path("data/arkitscenes/Validation/42446540"))
    parser.add_argument("--output-mp4", type=Path, default=Path("result/stage4_42446540/ar_stage4_metric6d_full.mp4"))
    parser.add_argument("--output-width", type=int, default=960)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fill-alpha", type=float, default=0.18)
    parser.add_argument("--edge-thickness", type=int, default=2)
    parser.add_argument("--shade-mode", type=str, default="per_instance", choices=["per_instance", "studio_indigo", "cad_color"])
    parser.add_argument("--min-iou", type=float, default=0.35)
    parser.add_argument("--max-dist-m", type=float, default=5.8)
    parser.add_argument("--occ-tol-mm", type=float, default=280.0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--num-preview-frames", type=int, default=12)
    parser.add_argument("--qa-report", type=Path, default=None, help="Optional qa_report.json to keep only QA-verified objects.")
    parser.add_argument("--append-orbit", action="store_true", help="Append 360-deg 3D Orbit Reveal + Hero Turntable Gallery.")
    parser.add_argument("--orbit-frames", type=int, default=300)
    parser.add_argument("--gallery-frames", type=int, default=165)
    args = parser.parse_args()

    qa_allowed_ids: set[str] | None = None
    if args.qa_report is not None and args.qa_report.is_file():
        qa_data = json.loads(args.qa_report.read_text())
        qa_allowed_ids = set(qa_data.get("accepted_ids", []))
        print(f"[stage4_render] Applying QA verification filter: {len(qa_allowed_ids)} accepted objects.", flush=True)

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Build unified Stage 4 SceneMap & preload all complete 3D meshes in mm onto GPU!
    out_map = args.stage4_dir / "scene_map"
    out_map.mkdir(parents=True, exist_ok=True)
    dst_assets = out_map / "assets"
    if not dst_assets.exists():
        shutil.copytree(args.stage2_map / "assets", dst_assets, symlinks=True)

    scene_map = SceneMap.load(args.stage2_map)
    loc_root = args.stage4_dir / "localized"

    meshes_gpu: dict[int, MeshAsset] = {}
    obj_records: list[dict] = []

    for rank_idx, obj in enumerate(scene_map.objects):
        if qa_allowed_ids is not None and obj.instance_id not in qa_allowed_ids:
            continue
        pose_json = loc_root / obj.instance_id / "pose_result.json"
        if not pose_json.is_file():
            continue
        meta = json.loads(pose_json.read_text())
        iou = float(meta.get("final_multiview_mask_iou", 0.0))
        canon_glb = Path(meta["canonical_mesh_glb"])
        world_glb = Path(meta["world_mesh_glb"])
        if iou < args.min_iou or not canon_glb.is_file() or not world_glb.is_file():
            continue
        # Reject degenerate paper-thin doorframe strips (not valid wall/flat objects like tv/painting/clock/stove)
        exts = sorted(float(x) for x in meta.get("extents_m", [0.1, 0.1, 0.1]))
        cat_l = obj.profile.category.lower()
        if (
            cat_l not in {"tv", "painting", "clock", "stove", "mirror", "book", "radiator", "oven"}
            and exts[0] < 0.028
            and (exts[2] / max(exts[0], 1e-4)) > 18.0
        ):
            continue

        rel_world = f"assets/objects/{obj.instance_id}_stage4_world.glb"
        rel_canon = f"assets/objects/{obj.instance_id}_stage4_canonical.glb"
        shutil.copy2(world_glb, out_map / rel_world)
        shutil.copy2(canon_glb, out_map / rel_canon)

        T_wo_m = np.asarray(meta["T_world_obj_m"], dtype=np.float64)
        mesh_w = trimesh.load(str(out_map / rel_world), force="mesh", process=False)
        obj.mesh_path = rel_world
        obj.obb = _obb_from_world_mesh(mesh_w, T_wo_m)
        obj.extra = dict(obj.extra or {})
        obj.extra.update(
            {
                "is_complete_mesh": True,
                "canonical_mesh_path": rel_canon,
                "T_world_obj_m": meta["T_world_obj_m"],
                "stage4_mv_mask_iou": iou,
                "stage4_metric6d_score": float(meta.get("metric6d_pass2_score", 0.0)),
                "stage4_generator": "Hunyuan3D-2.1",
                "stage4_localizer": "Metric6D-Omni-HPlus-Soup",
            }
        )
        obj.profile.description = (
            f"Stage 4 complete 3D mesh (Hunyuan3D-2.1 + Metric6D, MV IoU={iou:.3f}, "
            f"size={meta['extents_m'][0]:.2f}x{meta['extents_m'][1]:.2f}x{meta['extents_m'][2]:.2f}m)."
        )

        # Load canonical mesh in mm for nvdiffrast BatchMeshRenderer
        canon_m = trimesh.load(str(canon_glb), force="mesh", process=False)
        canon_mm = canon_m.copy()
        canon_mm.apply_scale(1000.0)
        meshes_gpu[rank_idx] = load_mesh_asset(canon_mm, device)

        T_wo_mm = T_wo_m.copy()
        T_wo_mm[:3, 3] *= 1000.0
        center_w_m = np.asarray(obj.obb.center, dtype=np.float64)
        radius_m = 0.5 * float(np.linalg.norm(obj.obb.extent))
        color_rgb = _category_color_demo(obj.profile.category, rank_idx)
        name = obj.profile.fine_grained_name
        if len(name) > 20:
            name = name[:19] + "…"
        obj_records.append(
            {
                "obj_id": rank_idx,
                "instance_id": obj.instance_id,
                "category": obj.profile.category,
                "tag": f"#{rank_idx + 1:02d} {name}",
                "R_wo": T_wo_mm[:3, :3],
                "t_wo_mm": T_wo_mm[:3, 3],
                "center_w_m": center_w_m,
                "radius_m": radius_m,
                "extents_m": [float(x) for x in meta.get("extents_m", obj.obb.extent)],
                "color": color_rgb,
                "iou": iou,
            }
        )

    # When QA filtering is active, prune rejected objects from the saved verified SceneMap as well!
    if qa_allowed_ids is not None:
        scene_map.objects = [o for o in scene_map.objects if o.instance_id in qa_allowed_ids]
    scene_map.save(out_map)
    total_cats = len({r["category"] for r in obj_records})
    print(
        f"[stage4_render] Loaded {len(obj_records)} complete 3D meshes ({total_cats} classes) onto GPU "
        f"(median MV IoU={np.median([r['iou'] for r in obj_records]):.3f})",
        flush=True,
    )

    ds = ARKitScenesDataset(str(args.scene_dir), rgb_stream="vga_wide")
    f0 = ds.frames[0]
    src_w, src_h = f0.intrinsics.width, f0.intrinsics.height
    scale = float(args.output_width) / float(src_w) if args.output_width > 0 else 1.0
    out_w = int(round(src_w * scale))
    out_h = int(round(src_h * scale))
    out_w -= out_w % 2
    out_h -= out_h % 2

    renderer = BatchMeshRenderer(device=device)

    font_label = _load_font(max(12, int(round(14 * (out_w / 1280.0)))))
    font_hud = _load_font(max(13, int(round(16 * (out_w / 1280.0)))))

    f_start = max(0, int(args.start_frame))
    f_end = len(ds.frames) if args.end_frame is None else min(len(ds.frames), int(args.end_frame))
    frame_indices = list(range(f_start, f_end))

    kf_dir = args.stage4_dir / "video_previews"
    kf_dir.mkdir(parents=True, exist_ok=True)
    preview_set = set(
        np.linspace(f_start, max(f_start, f_end - 1), min(args.num_preview_frames, len(frame_indices)), dtype=int).tolist()
    )
    # Always include Frame 2438 (user's kitchen reference frame!) if in range
    if f_start <= 2438 < f_end:
        preview_set.add(2438)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg not found in PATH.")
    args.output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", f"{args.fps:.3f}", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(args.output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        for step_i, fi in enumerate(frame_indices):
            frame = ds.frames[fi]
            rgb = frame.load_rgb()
            if (rgb.shape[1], rgb.shape[0]) != (out_w, out_h):
                rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)

            K_out = frame.intrinsics.scale_to(out_w, out_h).matrix()
            T_cw_m = np.linalg.inv(frame.pose_c2w)
            R_cw = T_cw_m[:3, :3]
            t_cw_mm = T_cw_m[:3, 3] * 1000.0

            depth_m = frame.load_depth_m(match_rgb_size=False, min_confidence=1)
            depth_mm = (
                cv2.resize(depth_m * 1000.0, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                if depth_m is not None
                else None
            )

            # Fast frustum culling before GPU Z-buffered compositing
            scene_objs: list[SceneObject] = []
            rec_by_scene_idx: list[dict] = []
            for rec in obj_records:
                c_cam = R_cw @ rec["center_w_m"] + T_cw_m[:3, 3]
                z_m = float(c_cam[2])
                if z_m + rec["radius_m"] < 0.15 or z_m - rec["radius_m"] > args.max_dist_m:
                    continue
                # Loose frustum check
                z_eff = max(z_m, 0.25)
                u_c = K_out[0, 0] * (c_cam[0] / z_eff) + K_out[0, 2]
                v_c = K_out[1, 1] * (c_cam[1] / z_eff) + K_out[1, 2]
                pad_px = K_out[0, 0] * (rec["radius_m"] / z_eff) + 80.0
                if u_c + pad_px < 0 or u_c - pad_px >= out_w or v_c + pad_px < 0 or v_c - pad_px >= out_h:
                    continue
                R_co = R_cw @ rec["R_wo"]
                t_co_mm = R_cw @ rec["t_wo_mm"] + t_cw_mm
                scene_objs.append(
                    SceneObject(
                        obj_id=rec["obj_id"],
                        R=R_co,
                        t=t_co_mm,
                        score=rec["iou"],
                        color=rec["color"],
                        label=rec["tag"],
                    )
                )
                rec_by_scene_idx.append(rec)

            label_requests: list[tuple[int, int, str, tuple[int, int, int], float]] = []
            if scene_objs:
                comp = render_scene_composite(
                    renderer,
                    meshes_gpu,
                    scene_objs,
                    K_out,
                    (out_h, out_w),
                    normal_edge_thresh=0.30,
                    depth_edge_ratio=0.015,
                )
                comp = _apply_depth_occlusion(comp, depth_mm, occ_tol_mm=args.occ_tol_mm)
                composed_rgb = compose_pose_overlay(
                    rgb,
                    scene_objs,
                    comp,
                    fill_alpha=args.fill_alpha,
                    edge_alpha=0.96,
                    edge_glow=True,
                    edge_thickness=args.edge_thickness,
                    shade_mode=args.shade_mode,
                    draw_axes=False,
                )
                # Extract visible instance centroids for clean glass-pill labels
                inst_map = comp.instance_id
                for s_idx, rec in enumerate(rec_by_scene_idx):
                    ys, xs = np.nonzero(inst_map == s_idx)
                    if len(xs) < 260:
                        continue
                    cx = int(round(float(xs.mean())))
                    cy = int(round(float(np.percentile(ys, 35))))
                    med_d = float(np.median(comp.depth[ys, xs]))
                    label_requests.append((cx, cy, rec["tag"], rec["color"], med_d))
            else:
                composed_rgb = rgb

            # Draw sleek glass-pill labels + Metric6D-style top HUD
            pil_base = Image.fromarray(composed_rgb).convert("RGBA")
            overlay = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            hud_text = (
                f"SceneDex Stage 4 (Hunyuan3D-2.1 + Metric6D)  |  Scene {scene_map.scene_id}  |  "
                f"Frame {fi + 1:04d}/{len(ds.frames):04d}  |  "
                f"Visible: {len(label_requests):2d} / Map: {len(obj_records)} 3D Meshes"
            )
            hb = draw.textbbox((0, 0), hud_text, font=font_hud)
            hud_h = (hb[3] - hb[1]) + 16
            draw.rectangle([(0, 0), (out_w, hud_h)], fill=(10, 14, 22, 195))
            draw.text((14, 8), hud_text, font=font_hud, fill=(242, 248, 255, 255))

            # Sort closest objects first for label placement priority
            label_requests.sort(key=lambda x: x[4])
            placed_rects: list[tuple[int, int, int, int]] = []
            for anchor_x, anchor_y, tag, color_rgb, _ in label_requests[:14]:
                tb = draw.textbbox((0, 0), tag, font=font_label)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                pad_x, pad_y = 8, 4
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
                        fill=(color_rgb[0], color_rgb[1], color_rgb[2], 210),
                        width=2,
                    )
                    draw.ellipse(
                        [(anchor_x - 3, anchor_y - 3), (anchor_x + 3, anchor_y + 3)],
                        fill=(color_rgb[0], color_rgb[1], color_rgb[2], 255),
                    )
                draw.rounded_rectangle(
                    [(rx1, ry1), (rx2, ry2)],
                    radius=5,
                    fill=(12, 16, 24, 195),
                    outline=(color_rgb[0], color_rgb[1], color_rgb[2], 235),
                    width=2,
                )
                draw.rectangle(
                    [(rx1 + 2, ry1 + 2), (rx1 + 6, ry2 - 2)],
                    fill=(color_rgb[0], color_rgb[1], color_rgb[2], 255),
                )
                draw.text((rx1 + 11, ry1 + pad_y - tb[1]), tag, font=font_label, fill=(248, 250, 255, 255))

            final_rgb = np.asarray(Image.alpha_composite(pil_base, overlay).convert("RGB"))
            final_bgr = cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR)
            last_ar_rgb = final_rgb

            if fi in preview_set:
                cv2.imwrite(
                    str(kf_dir / f"frame_{fi:04d}_{frame.frame_id}.jpg"),
                    final_bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 93],
                )

            assert proc.stdin is not None
            proc.stdin.write(final_bgr.tobytes())
            if (step_i + 1) % 300 == 0 or (step_i + 1) == len(frame_indices):
                elapsed = time.perf_counter() - t_start
                fps_eff = (step_i + 1) / max(elapsed, 1e-3)
                print(
                    f"[stage4_render] {step_i + 1}/{len(frame_indices)} frames "
                    f"({fps_eff:.1f} fps, elapsed={elapsed:.1f}s)",
                    flush=True,
                )

        if args.append_orbit and obj_records:
            print(
                f"[stage4_render] Rendering 360° 3D Orbit Reveal ({args.orbit_frames}f) + "
                f"Hero Turntable Gallery ({args.gallery_frames}f) ...",
                flush=True,
            )
            finale_frames = _render_orbit_finale_frames(
                renderer,
                meshes_gpu,
                obj_records,
                last_ar_rgb,
                out_w,
                out_h,
                font_hud,
                font_label,
                kf_dir,
                orbit_frames=args.orbit_frames,
                gallery_frames=args.gallery_frames,
            )
            assert proc.stdin is not None
            for fr_rgb in finale_frames:
                proc.stdin.write(cv2.cvtColor(fr_rgb, cv2.COLOR_RGB2BGR).tobytes())
            print(f"[stage4_render] Appended {len(finale_frames)} finale frames!", flush=True)
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (exit={ret}):\n{stderr[-1000:]}")

    print(
        f"[stage4_render] DONE -> {args.output_mp4} ({args.output_mp4.stat().st_size / 1e6:.1f} MB, "
        f"{time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

