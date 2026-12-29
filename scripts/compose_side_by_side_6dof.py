#!/usr/bin/env python3
"""Compose a synchronized 30 FPS side-by-side 6DoF showcase video (Left: AR video, Right: Live 3D Shelf + Camera Frustum)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

sys.path.insert(0, str((Path(__file__).resolve().parents[1].parent / "3pt" / "src").resolve()))


def _look_at_shelf(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - cam_pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    down = np.cross(fwd, right)
    R_cw = np.stack([right, down, fwd], axis=0)
    t_cw = -R_cw @ cam_pos
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_cw
    T[:3, 3] = t_cw
    return T


def _draw_phone_frustum_and_trail(
    canvas: np.ndarray,
    T_virt_shelf: np.ndarray,
    K_virt: np.ndarray,
    T_shelf_cam_all: np.ndarray,
    fi: int,
) -> None:
    """Draw the phone's 3D trajectory trail and live glowing cyan camera frustum in the 3D studio view."""
    h, w = canvas.shape[:2]
    R_vs, t_vs = T_virt_shelf[:3, :3], T_virt_shelf[:3, 3]

    def proj(pts_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pc = pts_s @ R_vs.T + t_vs[None, :]
        ok = pc[:, 2] > 60.0
        uv = (pc @ K_virt.T)
        uv_xy = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-4)
        return uv_xy, ok

    # 1. Trajectory trail up to current frame fi
    trail_pts = T_shelf_cam_all[: fi + 1 : 2, :3, 3]
    if len(trail_pts) >= 2:
        uv_t, ok_t = proj(trail_pts)
        for k in range(len(trail_pts) - 1):
            if ok_t[k] and ok_t[k + 1]:
                p0 = (int(round(uv_t[k, 0])), int(round(uv_t[k, 1])))
                p1 = (int(round(uv_t[k + 1, 0])), int(round(uv_t[k + 1, 1])))
                alpha = 0.25 + 0.75 * (k / max(len(trail_pts) - 1, 1))
                col = (int(40 * alpha), int(215 * alpha), int(255 * alpha))  # RGB cyan trail
                cv2.line(canvas, p0, p1, col, 2, cv2.LINE_AA)

    # 2. Live 3D camera frustum pyramid at current frame fi
    T_sc = T_shelf_cam_all[fi]
    R_sc, cam_c = T_sc[:3, :3], T_sc[:3, 3]
    # Portrait phone pyramid (depth 220mm, width 110mm, height 195mm) in OpenCV camera frame (+Z forward)
    d, hx, hy = 220.0, 58.0, 102.0
    frust_c = np.array(
        [
            [0.0, 0.0, 0.0],
            [-hx, -hy, d],
            [hx, -hy, d],
            [hx, hy, d],
            [-hx, hy, d],
            [0.0, -hy * 1.35, d],  # small top-up indicator triangle
        ],
        dtype=np.float64,
    )
    frust_s = frust_c @ R_sc.T + cam_c[None, :]
    uv_f, ok_f = proj(frust_s)
    if not ok_f[:5].all():
        return
    pts = [(int(round(uv_f[i, 0])), int(round(uv_f[i, 1]))) for i in range(6)]
    # Semi-transparent frustum lens face
    overlay = canvas.copy()
    cv2.fillConvexPoly(overlay, np.array([pts[1], pts[2], pts[3], pts[4]], dtype=np.int32), (0, 180, 230))
    cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0.0, dst=canvas)
    # Crisp pyramid edges
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    for a, b in edges:
        cv2.line(canvas, pts[a], pts[b], (10, 18, 28), 4, cv2.LINE_AA)
        cv2.line(canvas, pts[a], pts[b], (65, 238, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, pts[0], 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, pts[0], 7, (65, 238, 255), 2, cv2.LINE_AA)


def main() -> int:
    t0 = time.time()
    from threept.demo.renderer import SceneObject, compose_studio_3d, render_scene_composite, smoothstep
    from threept.renderer import BatchMeshRenderer, load_mesh_asset

    bdir = Path("result/shelf_6dof_20261228_155447")
    ndir = Path("result/noodle_6dof_20261228_155447")
    report = json.loads((bdir / "shelf_poses_6dof.json").read_text(encoding="utf-8"))
    cal_meta = json.loads((bdir / "bin_calibration.json").read_text(encoding="utf-8"))
    arr = np.load(bdir / "shelf_bundle_arrays.npz")
    T_shelf_cam_mm = arr["T_shelf_cam_mm"]

    kept = [r for r in report["instances"] if r.get("filter_reason") == "kept"]
    print(f"[SideBySide] Loaded {len(kept)} kept 6DoF instances across 41 bins.")

    renderer = BatchMeshRenderer(device="cuda")
    oid_map: dict[str, int] = {}
    assets_by_oid: dict[int, object] = {}
    next_oid = 1
    for bid in sorted(cal_meta.keys()):
        m = trimesh.load(cal_meta[bid]["glb_path"], force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = m.dump(concatenate=True)
        oid_map[bid] = next_oid
        assets_by_oid[next_oid] = load_mesh_asset(m, device="cuda")
        next_oid += 1
    for sku in ("1beiban", "haichijia", "suantang", "relamianpi"):
        key = f"NOODLE_{sku}"
        m = trimesh.load(str(ndir / "meshes" / f"sku_{sku}.glb"), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = m.dump(concatenate=True)
        oid_map[key] = next_oid
        assets_by_oid[next_oid] = load_mesh_asset(m, device="cuda", max_texture_size=512)
        next_oid += 1

    rec_R = [np.asarray(r["R_shelf_obj"], dtype=np.float64) for r in kept]
    rec_t = [np.asarray(r["t_shelf_mm"], dtype=np.float64) for r in kept]
    rec_oid = [oid_map[r["mesh_key"]] for r in kept]

    ar_mp4 = bdir / "full_shelf_6dof_ar_video.mp4"
    cap = cv2.VideoCapture(str(ar_mp4))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    # Layout: Left 406x720 (AR phone video) + 4px divider + Right 1278x720 (Live 3D Studio + Camera Frustum) = 1688x720
    lw, lh = 406, 720
    div_w = 4
    rw, rh = 1278, 720
    out_w, out_h = lw + div_w + rw, lh
    K_st = np.array([[960.0, 0.0, rw * 0.5], [0.0, 960.0, rh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    out_mp4 = bdir / "full_shelf_6dof_side_by_side.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    cmd = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", f"{fps:.3f}", "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    snaps = []

    # Smooth the phone X position slightly so the 3D observer camera glides cinematically alongside the phone
    phone_xs = T_shelf_cam_mm[:n_frames, 0, 3]
    kernel = np.ones(25, dtype=np.float64) / 25.0
    phone_xs_smooth = np.convolve(np.pad(phone_xs, 12, mode="edge"), kernel, mode="valid")[:n_frames]

    try:
        for fi in range(n_frames):
            ok, bgr_ar = cap.read()
            if not ok:
                break
            rgb_ar = cv2.cvtColor(cv2.resize(bgr_ar, (lw, lh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            u = fi / max(float(n_frames - 1), 1.0)

            # Cinematic 3D Studio camera synchronized with the phone's sweep:
            # First 12% pulls in from wide full-shelf overview -> middle 76% tracks live behind/above the phone ->
            # final 12% pulls back to dramatic 3/4 wide view of all 430 posed snacks!
            x_follow = float(np.clip(phone_xs_smooth[fi], -2650.0, 320.0))
            cam_track = np.array(
                [
                    x_follow + 420.0 * math.sin(u * 2.0 * math.pi),
                    -2450.0 - 200.0 * math.cos(u * 2.0 * math.pi),
                    780.0 + 180.0 * math.sin(u * math.pi),
                ],
                dtype=np.float64,
            )
            tgt_track = np.array([x_follow * 0.72 + (-1250.0) * 0.28, 30.0, 240.0], dtype=np.float64)
            cam_wide = np.array([-1150.0, -3750.0, 560.0], dtype=np.float64)
            tgt_wide = np.array([-1250.0, 30.0, 260.0], dtype=np.float64)
            cam_end = np.array([-350.0, -3650.0, 920.0], dtype=np.float64)
            tgt_end = np.array([-1280.0, 30.0, 250.0], dtype=np.float64)

            if u < 0.12:
                p = smoothstep(u / 0.12)
                cam = cam_wide * (1 - p) + cam_track * p
                tgt = tgt_wide * (1 - p) + tgt_track * p
            elif u > 0.86:
                p = smoothstep((u - 0.86) / 0.14)
                cam = cam_track * (1 - p) + cam_end * p
                tgt = tgt_track * (1 - p) + tgt_end * p
            else:
                cam, tgt = cam_track, tgt_track

            T_cw = _look_at_shelf(cam, tgt)
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
            objs_s = []
            for j in range(len(kept)):
                t_co = R_cw @ rec_t[j] + t_cw
                if t_co[2] <= 100.0:
                    continue
                objs_s.append(SceneObject(obj_id=rec_oid[j], R=R_cw @ rec_R[j], t=t_co, score=1.0))

            comp_s = render_scene_composite(renderer, assets_by_oid, objs_s, K_st, (rh, rw), batch_chunk=48)
            fr_r = compose_studio_3d(objs_s, comp_s, K_st, shade_mode="cad_color", edge_alpha=0.25, draw_grid=False)
            _draw_phone_frustum_and_trail(fr_r, T_cw, K_st, T_shelf_cam_mm, fi)

            # Crisp HUD title on right 3D studio pane
            cv2.putText(
                fr_r,
                f"Live 3D Metric Shelf (430 Snacks / 41 Bins) + Phone Camera Pose | {fi / fps:4.1f}s",
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 242, 255), 2, cv2.LINE_AA,
            )

            canvas = np.full((out_h, out_w, 3), (42, 54, 72), dtype=np.uint8)
            canvas[:, :lw] = rgb_ar
            canvas[:, lw + div_w :] = fr_r
            if fi in (15, 98, 247, 505):
                snaps.append(cv2.resize(canvas, (844, 360), interpolation=cv2.INTER_AREA))
            assert proc.stdin is not None
            proc.stdin.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR).tobytes())
    finally:
        cap.release()
        if proc.stdin is not None:
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg side-by-side failed: {err[-600:]}")

    if len(snaps) == 4:
        grid = np.vstack([np.hstack(snaps[:2]), np.hstack(snaps[2:4])])
        cv2.imwrite(str(bdir / "verify_side_by_side.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    print(f"[SideBySide] DONE {n_frames} frames ({out_w}x{out_h}) in {time.time() - t0:.1f}s -> {out_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
