#!/usr/bin/env python3
"""Render Stage 5 full-scene 30 FPS AR video (Architectural Walls/Floor Lines + Built-in Elevations +
Stage 3+4 Verified Objects in Metric6D highlight style) + 360° Dollhouse Architectural Orbit Finale.

Runs inside `../3pt/env/threept/bin/python` (GPU nvdiffrast + threept Metric6D renderer).
"""

from __future__ import annotations

import argparse
import hashlib
import math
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
from scenedex.schema import ObjectInstance, SceneMap
from threept.demo.renderer import (
    DEMO_PALETTE,
    CompositeFrame,
    SceneObject,
    _obsidian_studio_bg,
    compose_pose_overlay,
    render_scene_composite,
    shade_studio,
)
from threept.renderer import BatchMeshRenderer, MeshAsset, load_mesh_asset


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ):
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _object_color(obj: ObjectInstance, idx: int) -> tuple[int, int, int]:
    extra = obj.extra or {}
    if extra.get("stage5_fixture"):
        role = str(extra.get("stage5_role", ""))
        if role == "upper_wall_cabinet":
            return (255, 210, 75)   # bright architectural gold for upper L-cabinets
        if role == "countertop":
            return (110, 220, 245)  # crisp cyan-silver for worktop
        if role in {"tv_console", "tall_display_cabinet", "hallway_cabinet"}:
            return (255, 165, 70)   # warm wood-amber for built-in cabinetry
        return (80, 235, 255)       # crisp architectural cyan for lower base cabinet
    digest = hashlib.md5(f"{obj.profile.category}_{idx}".encode("utf-8")).digest()
    return DEMO_PALETTE[digest[0] % len(DEMO_PALETTE)]


def _short_label(obj: ObjectInstance) -> str:
    iid = obj.instance_id
    extra = obj.extra or {}
    if extra.get("stage5_fixture"):
        role = str(extra.get("stage5_role", ""))
        tag_map = {
            "upper_wall_cabinet": "Upper Cabinet",
            "lower_base_cabinet": "Base Cabinet",
            "tv_console": "TV Console",
            "tall_display_cabinet": "Tall Cabinet",
            "hallway_cabinet": "Hall Cabinet",
            "countertop": "Countertop",
        }
        num = iid.split("_")[1] if iid.startswith("obj_") and len(iid.split("_")) > 1 else "S5"
        return f"#{num} {tag_map.get(role, obj.profile.category)}"
    num = iid.split("_")[1] if iid.startswith("obj_") and len(iid.split("_")) > 1 else iid
    fg = obj.profile.fine_grained_name
    words = fg.split()
    out = ""
    for w in words:
        cand = f"{out} {w}".strip()
        if len(cand) <= 22:
            out = cand
        else:
            break
    return f"#{num} {out or fg[:20]}"


def _apply_depth_occlusion(
    comp: CompositeFrame,
    depth_mm: np.ndarray | None,
    occ_tol_mm: float = 290.0,
) -> CompositeFrame:
    if depth_mm is None:
        return comp
    fg = comp.instance_id >= 0
    if not np.any(fg):
        return comp
    raw_occ = fg & (depth_mm > 150.0) & (comp.depth > depth_mm + occ_tol_mm)
    if not np.any(raw_occ):
        return comp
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


def _draw_arch_lines_depth_tested(
    rgb: np.ndarray,
    segments_w: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], int]],
    R_cw: np.ndarray,
    t_cw_m: np.ndarray,
    K: np.ndarray,
    depth_mm: np.ndarray | None,
) -> np.ndarray:
    """Project 3D architectural wall/floor/window/countertop lines with LiDAR depth gating."""
    H, W = rgb.shape[:2]
    out = rgb.copy()
    overlay = rgb.copy()
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    for p0_w, p1_w, col_rgb, thickness in segments_w:
        dist = float(np.linalg.norm(p1_w - p0_w))
        n_sub = max(4, int(math.ceil(dist / 0.14)))
        ts = np.linspace(0.0, 1.0, n_sub + 1)
        pts_w = p0_w[None, :] * (1.0 - ts[:, None]) + p1_w[None, :] * ts[:, None]
        pts_c = pts_w @ R_cw.T + t_cw_m[None, :]

        for k in range(n_sub):
            a, b = pts_c[k], pts_c[k + 1]
            if a[2] < 0.18 or b[2] < 0.18:
                continue
            ua, va = fx * a[0] / a[2] + cx, fy * a[1] / a[2] + cy
            ub, vb = fx * b[0] / b[2] + cx, fy * b[1] / b[2] + cy
            if max(ua, ub) < 0 or min(ua, ub) >= W or max(va, vb) < 0 or min(va, vb) >= H:
                continue
            if depth_mm is not None:
                mu = int(np.clip(round(0.5 * (ua + ub)), 0, W - 1))
                mv = int(np.clip(round(0.5 * (va + vb)), 0, H - 1))
                dm = float(depth_mm[mv, mu])
                z_mid_mm = 500.0 * float(a[2] + b[2])
                if dm > 150.0 and z_mid_mm > dm + 320.0:
                    continue
            cv2.line(
                overlay,
                (int(round(ua)), int(round(va))),
                (int(round(ub)), int(round(vb))),
                (int(col_rgb[0]), int(col_rgb[1]), int(col_rgb[2])),
                thickness,
                cv2.LINE_AA,
            )

    cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0, out)
    return out


def _resolve_label_rect(
    dx: int, dy: int, bw: int, bh: int, placed: list[tuple[int, int, int, int]], W: int, H: int
) -> tuple[int, int, int, int]:
    x1 = int(np.clip(dx - bw // 2, 8, max(8, W - bw - 8)))
    y1 = int(np.clip(dy - bh // 2, 46, max(46, H - bh - 8)))

    def _hit(a, b):
        return not (a[2] + 4 <= b[0] or a[0] >= b[2] + 4 or a[3] + 4 <= b[1] or a[1] >= b[3] + 4)

    cand = (x1, y1, x1 + bw, y1 + bh)
    if not any(_hit(cand, p) for p in placed):
        return cand
    step = bh + 5
    for k in range(1, 12):
        for off in (-k * step, k * step):
            ny = y1 + off
            if ny < 46 or ny + bh > H - 8:
                continue
            c = (x1, ny, x1 + bw, ny + bh)
            if not any(_hit(c, p) for p in placed):
                return c
    return cand


def _look_at_world(cam_pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fwd = target - cam_pos
    fwd /= max(1e-8, float(np.linalg.norm(fwd)))
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(1e-8, float(np.linalg.norm(right)))
    down = np.cross(fwd, right)
    R_cw = np.stack([right, down, fwd], axis=0)
    t_cw = -R_cw @ cam_pos
    return R_cw, t_cw


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage 5 complete AR video + 360 dollhouse orbit.")
    parser.add_argument("--scene-dir", type=Path, default=Path("data/arkitscenes/Validation/42446540"))
    parser.add_argument("--stage5-dir", type=Path, default=Path("result/stage5_42446540"))
    parser.add_argument("--out-video", type=Path, default=Path("result/stage5_42446540/ar_stage5_structure_elevations.mp4"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--orbit-frames", type=int, default=300)
    parser.add_argument("--orbit-only", action="store_true", help="Render only the 360° Dollhouse Orbit video.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    map_dir = args.stage5_dir / "scene_map"
    scene_map = SceneMap.load(map_dir)
    ds = ARKitScenesDataset(args.scene_dir, rgb_stream="vga_wide", prefer_highres_depth=False, max_pose_time_diff_s=0.15)
    W, H = args.width, args.height

    # 1. Load all Stage 4 + Stage 5 object meshes into GPU MeshAsset dict (mm, world frame)
    meshes_gpu: dict[int, MeshAsset] = {}
    obj_assets: list[dict] = []
    for idx, obj in enumerate(scene_map.objects):
        if not obj.mesh_path:
            continue
        mp = map_dir / obj.mesh_path
        if not mp.is_file():
            continue
        m = trimesh.load(str(mp), force="mesh", process=False)
        if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
            continue
        is_ct = obj.profile.category == "countertop"
        m_mm = m.copy()
        m_mm.apply_scale(1000.0)
        meshes_gpu[idx] = load_mesh_asset(m_mm, device)
        obj_assets.append(
            {
                "obj_id": idx,
                "obj": obj,
                "color": _object_color(obj, idx),
                "label": _short_label(obj),
                "is_fixture": bool((obj.extra or {}).get("stage5_fixture")),
                "is_countertop": is_ct,
                "center_w": obj.obb.center_array(),
                "radius_m": 0.5 * float(np.linalg.norm(obj.obb.extent_array())),
                "score": float((obj.extra or {}).get("stage4_mv_mask_iou", 0.90)),
            }
        )
    print(f"[stage5 video] Loaded {len(obj_assets)} 3D object/fixture meshes onto GPU.", flush=True)

    # 2. Extract 3D architectural line segments (floor perimeter, vertical wall corners, window/door/countertop frames)
    arch_segments: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int], int]] = []
    seen_corners: list[np.ndarray] = []
    for sp in scene_map.structures:
        pts = [np.asarray(p, dtype=np.float64) for p in sp.polygon_3d]
        if len(pts) < 4:
            continue
        if sp.label == "wall":
            arch_segments.append((pts[0], pts[1], (0, 235, 255), 2))
            arch_segments.append((pts[3], pts[2], (70, 175, 210), 1))
            for b_pt, t_pt in ((pts[0], pts[3]), (pts[1], pts[2])):
                if not any(np.linalg.norm(b_pt[:2] - sc[:2]) < 0.08 for sc in seen_corners):
                    seen_corners.append(b_pt)
                    arch_segments.append((b_pt, t_pt, (0, 210, 240), 2))
        elif sp.label == "window":
            for i in range(4):
                arch_segments.append((pts[i], pts[(i + 1) % 4], (255, 230, 80), 3))
        elif sp.label == "door":
            for i in range(4):
                arch_segments.append((pts[i], pts[(i + 1) % 4], (80, 255, 150), 3))
    for rec in obj_assets:
        if rec["is_countertop"]:
            c8 = rec["obj"].obb.corners()
            top4 = c8[np.argsort(c8[:, 2])[-4:]]
            ctr = top4.mean(axis=0)
            ang = np.arctan2(top4[:, 1] - ctr[1], top4[:, 0] - ctr[0])
            top4 = top4[np.argsort(ang)]
            for i in range(4):
                arch_segments.append((top4[i], top4[(i + 1) % 4], (140, 235, 255), 2))

    # 3. Load complete architectural dollhouse shell (floor + walls + all objects) for 360° orbit finale
    shell_scene = trimesh.load(str(args.stage5_dir / "scene_stage5_complete.glb"))
    dollhouse_meshes_gpu: dict[int, MeshAsset] = {}
    dollhouse_meta: list[tuple[int, tuple[int, int, int]]] = []
    all_v_list: list[np.ndarray] = []
    for k_idx, (name, geom) in enumerate(shell_scene.geometry.items()):
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        all_v_list.append(np.asarray(geom.vertices, dtype=np.float64))
        g_mm = geom.copy()
        g_mm.apply_scale(1000.0)
        dollhouse_meshes_gpu[k_idx] = load_mesh_asset(g_mm, device)
        if name == "arch_floor":
            col = (168, 136, 102)
        elif name.startswith("wall_") and "glass" in name:
            col = (105, 205, 245)
        elif name.startswith("wall_"):
            col = (210, 218, 228)
        else:
            col = next((r["color"] for r in obj_assets if r["obj"].instance_id == name), (210, 215, 225))
        dollhouse_meta.append((k_idx, col))

    renderer = BatchMeshRenderer(device=device)
    font_lbl = _load_font(13)
    font_hud = _load_font(15)

    args.out_video.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        shutil.which("ffmpeg") or "ffmpeg",
        "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(args.fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast", "-movflags", "+faststart",
        str(args.out_video),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    preview_dir = args.stage5_dir / "video_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    ar_assets = [r for r in obj_assets if not r["is_countertop"]]
    n_frames = len(ds)
    save_frames = {n_frames // 4, n_frames // 2, (3 * n_frames) // 4}
    n_walls = sum(1 for s in scene_map.structures if s.label == "wall")
    n_fix = sum(1 for o in scene_map.objects if (o.extra or {}).get("stage5_fixture"))
    n_obj = len(scene_map.objects) - n_fix

    if not args.orbit_only:
        print(f"[stage5 video] Rendering {n_frames} AR frames + {args.orbit_frames} Dollhouse orbit frames...", flush=True)
    else:
        print(f"[stage5 video] Rendering {args.orbit_frames} Dollhouse orbit frames only...", flush=True)
    for fidx in ([] if args.orbit_only else range(n_frames)):
        frame = ds[fidx]
        bgr = cv2.imread(str(frame.rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        sx = W / float(frame.intrinsics.width)
        sy = H / float(frame.intrinsics.height)
        K = np.array(
            [
                [frame.intrinsics.fx * sx, 0.0, frame.intrinsics.cx * sx],
                [0.0, frame.intrinsics.fy * sy, frame.intrinsics.cy * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        T_cw = np.linalg.inv(frame.pose_c2w)
        R_cw = T_cw[:3, :3]
        t_cw_m = T_cw[:3, 3]
        t_cw_mm = t_cw_m * 1000.0

        depth_mm = None
        if frame.depth_path is not None and frame.depth_path.is_file():
            d_raw = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
            if d_raw is not None:
                depth_mm = cv2.resize(d_raw.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)

        # Frustum-cull roughly in front of camera
        scene_objs: list[SceneObject] = []
        vis_recs: list[dict] = []
        for rec in ar_assets:
            c_cam = R_cw @ rec["center_w"] + t_cw_m
            z_m = float(c_cam[2])
            if z_m + rec["radius_m"] < 0.15 or z_m - rec["radius_m"] > 8.5:
                continue
            scene_objs.append(
                SceneObject(
                    obj_id=rec["obj_id"],
                    R=R_cw,
                    t=t_cw_mm,
                    score=rec["score"],
                    color=rec["color"],
                    label=rec["label"],
                )
            )
            vis_recs.append(rec)

        frame_out = _draw_arch_lines_depth_tested(rgb, arch_segments, R_cw, t_cw_m, K, depth_mm)

        vis_count = 0
        if scene_objs:
            comp = render_scene_composite(
                renderer, meshes_gpu, scene_objs, K, (H, W),
                normal_edge_thresh=0.30, depth_edge_ratio=0.015,
            )
            comp = _apply_depth_occlusion(comp, depth_mm, occ_tol_mm=290.0)
            frame_out = compose_pose_overlay(
                frame_out,
                scene_objs,
                comp,
                fill_alpha=0.22,
                edge_alpha=0.95,
                edge_glow=True,
                edge_thickness=2,
                shade_mode="per_instance",
                draw_axes=False,
            )

            pil_im = Image.fromarray(frame_out).convert("RGBA")
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)
            placed: list[tuple[int, int, int, int]] = []
            inst_areas = []
            for local_i, rec in enumerate(vis_recs):
                m = comp.instance_id == local_i
                area = int(m.sum())
                if area >= 650:
                    inst_areas.append((area, local_i, rec, m))
            inst_areas.sort(key=lambda x: -x[0])
            vis_count = len(inst_areas)
            for _, _, rec, m in inst_areas[:14]:
                ys, xs = np.nonzero(m)
                cx_p, cy_p = int(np.median(xs)), int(np.percentile(ys, 40))
                lbl = rec["label"]
                bbox = draw.textbbox((0, 0), lbl, font=font_lbl)
                bw, bh = (bbox[2] - bbox[0]) + 14, (bbox[3] - bbox[1]) + 8
                rect = _resolve_label_rect(cx_p, cy_p, bw, bh, placed, W, H)
                placed.append(rect)
                c = rec["color"]
                draw.rounded_rectangle(rect, radius=5, fill=(10, 14, 24, 210), outline=(c[0], c[1], c[2], 245), width=2)
                draw.text((rect[0] + 7, rect[1] + 3), lbl, font=font_lbl, fill=(245, 250, 255, 255))
            frame_out = np.asarray(Image.alpha_composite(pil_im, ov).convert("RGB"))

        pil_hud = Image.fromarray(frame_out).convert("RGBA")
        ov_h = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dh = ImageDraw.Draw(ov_h)
        dh.rectangle([(0, 0), (W, 38)], fill=(8, 12, 22, 205))
        dh.text(
            (14, 10),
            f"SceneDex Stage 5 | Scene {scene_map.scene_id} | {n_walls} Walls + {n_fix} Built-Ins + {n_obj} Qwen4 Objects | Visible: {vis_count} | Frame {fidx+1}/{n_frames}",
            font=font_hud,
            fill=(110, 240, 255, 255),
        )
        final_rgb = np.asarray(Image.alpha_composite(pil_hud, ov_h).convert("RGB"))
        if fidx in save_frames:
            Image.fromarray(final_rgb).save(preview_dir / f"stage5_frame_{fidx:04d}.jpg", quality=93)
        assert proc.stdin is not None
        proc.stdin.write(final_rgb.tobytes())
        if (fidx + 1) % 600 == 0:
            print(f"  [stage5 video] {fidx+1}/{n_frames} frames ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4. 360° Complete Stage 5 Architectural Dollhouse Orbit Finale!
    all_v = np.vstack(all_v_list)
    center_w = 0.5 * (all_v.min(axis=0) + all_v.max(axis=0))
    radius = float(np.linalg.norm((all_v.max(axis=0) - all_v.min(axis=0))[:2])) * 0.86
    K_orb = np.array([[W * 0.92, 0.0, W * 0.5], [0.0, W * 0.92, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    bg_studio = _obsidian_studio_bg((H, W))

    for oi in range(args.orbit_frames):
        ang = 2.0 * math.pi * (oi / max(1, args.orbit_frames)) + math.radians(25.0)
        elev = math.radians(38.0 + 7.0 * math.sin(2.0 * math.pi * oi / max(1, args.orbit_frames)))
        cam_pos = center_w + np.array(
            [
                radius * math.cos(elev) * math.cos(ang),
                radius * math.cos(elev) * math.sin(ang),
                radius * math.sin(elev) + 0.6,
            ],
            dtype=np.float64,
        )
        R_cw, t_cw_m = _look_at_world(cam_pos, center_w - np.array([0.0, 0.0, 0.25]))
        t_cw_mm = t_cw_m * 1000.0
        orb_objs = [
            SceneObject(obj_id=k_id, R=R_cw, t=t_cw_mm, score=1.0, color=col, label="")
            for k_id, col in dollhouse_meta
        ]
        comp_o = render_scene_composite(
            renderer, dollhouse_meshes_gpu, orb_objs, K_orb, (H, W),
            normal_edge_thresh=0.28, depth_edge_ratio=0.015,
        )
        fg = comp_o.instance_id >= 0
        out_f = bg_studio.astype(np.float32)
        if np.any(fg):
            shaded = shade_studio(comp_o, orb_objs, mode="cad_color").astype(np.float32)
            out_f[fg] = shaded[fg]
            e_soft = cv2.GaussianBlur(comp_o.edge_mask.astype(np.float32), (3, 3), sigmaX=0.65)
            e_soft = np.clip(e_soft * 1.35, 0.0, 1.0)[..., None] * 0.35
            ecol = np.array([130.0, 220.0, 255.0], dtype=np.float32)
            out_f = out_f * (1.0 - e_soft) + ecol * e_soft
        rgb_o = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)

        pil_o = Image.fromarray(rgb_o).convert("RGBA")
        ov_o = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        do = ImageDraw.Draw(ov_o)
        do.rectangle([(0, 0), (W, 42)], fill=(8, 12, 22, 210))
        do.text(
            (14, 12),
            f"SceneDex Stage 5 | 360° Complete Architectural + Furniture Map ({n_walls} Walls · {n_fix} Built-Ins · {n_obj} Objects)",
            font=font_hud,
            fill=(110, 240, 255, 255),
        )
        final_o = np.asarray(Image.alpha_composite(pil_o, ov_o).convert("RGB"))
        if oi in (0, args.orbit_frames // 3, (2 * args.orbit_frames) // 3):
            Image.fromarray(final_o).save(preview_dir / f"stage5_orbit_{oi:03d}.jpg", quality=93)
        assert proc.stdin is not None
        proc.stdin.write(final_o.tobytes())

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()
    print(
        f"[stage5 video DONE in {time.perf_counter()-t0:.1f}s] {args.out_video} "
        f"({args.out_video.stat().st_size / 1e6:.1f} MB, {n_frames + args.orbit_frames} frames)",
        flush=True,
    )


if __name__ == "__main__":
    main()
