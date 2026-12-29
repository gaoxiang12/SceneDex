#!/usr/bin/env python3
"""Repair degenerate thin-needle Hunyuan3D bins (R1C2, R1C5, R2C7) and oversized hero bin (R2C5)
with clean metric 3D rounded cylinder/pillow meshes + real multi-view RGB baking, then re-run Metric6D-Omni."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit
import torch
import trimesh

sys.path.insert(0, str((Path(__file__).resolve().parents[1].parent / "3pt" / "src").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate_shelf_bin_meshes import _bake_vertex_colors_sym, _select_hero_views
from estimate_shelf_6dof import (
    build_bin_so3_hypotheses,
    eval_crop_mask_iou,
    refine_center_bbox_fast,
    select_instance_views,
)


def build_rounded_pillow_mesh(w_x: float, d_y: float, h_z: float, n_u: int = 36, n_v: int = 24) -> trimesh.Trimesh:
    """Build a realistic puffed 3D snack pillow pouch centered at origin in Shelf coords (+X right, +Y depth, +Z up)."""
    # Superellipsoid (puffed pillow bag: flatter front/back, pinched edges, soft curved corners)
    us = np.linspace(-math.pi, math.pi, n_u, endpoint=False)
    vs = np.linspace(-0.5 * math.pi + 1e-3, 0.5 * math.pi - 1e-3, n_v)
    verts = []
    # Top/bottom poles
    verts.append([0.0, 0.0, -0.5 * h_z])
    for v in vs:
        cv_v = math.cos(v)
        sv_v = math.sin(v)
        # Superellipsoid exponents: e1=0.65 (soft flat top/bot), e2=0.55 (rectangular rounded cross-section)
        sz = math.copysign(abs(sv_v) ** 0.60, sv_v)
        rc = abs(cv_v) ** 0.60
        for u in us:
            cu, su = math.cos(u), math.sin(u)
            x = 0.5 * w_x * rc * math.copysign(abs(cu) ** 0.55, cu)
            y = 0.5 * d_y * rc * math.copysign(abs(su) ** 0.85, su)
            z = 0.5 * h_z * sz
            verts.append([x, y, z])
    verts.append([0.0, 0.0, 0.5 * h_z])

    faces = []
    # Bottom cap fan
    for iu in range(n_u):
        i1 = 1 + iu
        i2 = 1 + ((iu + 1) % n_u)
        faces.append([0, i2, i1])
    # Middle rings
    for iv in range(n_v - 1):
        r0 = 1 + iv * n_u
        r1 = 1 + (iv + 1) * n_u
        for iu in range(n_u):
            iu_n = (iu + 1) % n_u
            faces.append([r0 + iu, r0 + iu_n, r1 + iu_n])
            faces.append([r0 + iu, r1 + iu_n, r1 + iu])
    # Top cap fan
    top_idx = len(verts) - 1
    r_last = 1 + (n_v - 1) * n_u
    for iu in range(n_u):
        i1 = r_last + iu
        i2 = r_last + ((iu + 1) % n_u)
        faces.append([top_idx, i1, i2])

    m = trimesh.Trimesh(vertices=np.asarray(verts, float), faces=np.asarray(faces, int), process=True)
    trimesh.repair.fix_normals(m)
    return m


def build_cylinder_roll_mesh(diam_mm: float, length_mm: float, tilt_x_deg: float = -30.0) -> trimesh.Trimesh:
    """Build a rounded mini egg-roll cylinder mesh (upright/tilted cleanly in Shelf frame)."""
    m = trimesh.creation.capsule(height=max(length_mm - diam_mm, 10.0), radius=0.5 * diam_mm, count=[16, 28])
    # Capsule is along +Z; tilt slightly forward into bin like stacked egg rolls
    R = Rotation.from_euler("x", tilt_x_deg, degrees=True).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    m.apply_transform(T)
    return m


def main() -> int:
    t0 = time.time()
    from threept.demo.tracker import load_refiner_checkpoint
    from threept.refiner.matching import refine_object_multiview
    from threept.renderer import BatchMeshRenderer, compute_crop_intrinsics, load_mesh_asset

    bdir = Path("result/shelf_6dof_20261228_155447")
    bundle = json.loads((bdir / "shelf_bundle.json").read_text(encoding="utf-8"))
    cal_meta = json.loads((bdir / "bin_calibration.json").read_text(encoding="utf-8"))
    arrays = np.load(bdir / "shelf_bundle_arrays.npz")
    T_cam_shelf_mm = arrays["T_cam_shelf_mm"]
    packed_masks = arrays["packed_masks"]
    mh, mw = tuple(int(v) for v in bundle["mask_hw"])
    n_bits = mh * mw
    w_img, h_img = int(bundle["width"]), int(bundle["height"])
    focal, cx, cy, k1 = float(bundle["focal"]), float(bundle["cx"]), float(bundle["cy"]), float(bundle["k1"])
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_t = torch.as_tensor(K, dtype=torch.float32, device="cuda")
    dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)

    # 4 bins whose Hunyuan3D single-view mesh collapsed into a 10:1 needle or had an oversized outlier hero
    repair_specs = {
        "R1C2": ("roll", (32.0, 62.0)),          # Yellow-purple mini egg rolls (same physical size as R3C1!)
        "R1C5": ("pillow", (68.0, 34.0, 96.0)),  # Standing golden-yellow snack pouches
        "R2C5": ("pillow", (54.0, 26.0, 42.0)),  # Small mixed snack packs (bin median 51x30mm)
        "R2C7": ("pillow", (84.0, 32.0, 56.0)),  # White silver pillow pouches (bin median 81x52mm)
    }

    target_insts = [x for x in bundle["instances"] if x["bin_id"] in repair_specs]
    inst_by_id = {int(x["instance_id"]): x for x in bundle["instances"]}

    # Pick typical-size hero for R2C5 as well (avoid oversized #267)
    r2c5_items = [x for x in target_insts if x["bin_id"] == "R2C5" and 35.0 <= x["est_max_dim_mm"] <= 72.0]
    if r2c5_items:
        best_r2c5 = max(r2c5_items, key=lambda x: x["score_max"] * len(x["obs"]))
        best_o = max([o for o in best_r2c5["obs"] if not o["clipped"]] or best_r2c5["obs"], key=lambda o: o["score"] * math.sqrt(o["area_px"]))
        bundle["bins"]["R2C5"]["hero_instance_id"] = int(best_r2c5["instance_id"])
        bundle["bins"]["R2C5"]["hero_frame_idx"] = int(best_o["frame_idx"])

    # Gather all frames needed for baking + Metric6D across the 4 bins
    bin_med_area = {}
    for bid in repair_specs:
        bi = [x for x in target_insts if x["bin_id"] == bid]
        ar = [o["area_px"] for x in bi for o in x["obs"] if not o["clipped"]]
        bin_med_area[bid] = float(np.median(ar)) if ar else 1000.0

    need_frames: set[int] = set()
    inst_mv: dict[int, list[dict]] = {}
    inst_ev: dict[int, list[dict]] = {}
    for x in target_insts:
        nid = int(x["instance_id"])
        mv = select_instance_views(x["obs"], bin_med_area[x["bin_id"]], max_views=3)
        ev = select_instance_views(x["obs"], bin_med_area[x["bin_id"]], max_views=5)
        inst_mv[nid] = mv
        inst_ev[nid] = ev
        for o in mv:
            need_frames.add(int(o["frame_idx"]))
    for bid in repair_specs:
        hx = inst_by_id[int(bundle["bins"][bid]["hero_instance_id"])]
        for o in _select_hero_views(hx, int(bundle["bins"][bid]["hero_frame_idx"]), max_views=4):
            need_frames.add(int(o["frame_idx"]))

    cap = cv2.VideoCapture(bundle["video_path"])
    frames_rgb: dict[int, np.ndarray] = {}
    fi = 0
    while fi <= max(need_frames):
        ok, bgr = cap.read()
        if not ok:
            break
        if fi in need_frames:
            frames_rgb[fi] = cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, dist, None, K)
        fi += 1
    cap.release()

    renderer = BatchMeshRenderer(device="cuda")
    refiner, ref_cfg = load_refiner_checkpoint(
        Path("../3pt/result/metric6d_omni_hplus_export/Metric6D-Omni-HPlus-Soup.pt"),
        device="cuda",
        dtype=torch.bfloat16,
    )
    crop_size = int(ref_cfg.get("crop_size", 320))

    # 1. Build clean metric 3D meshes & bake real multi-view RGB colors for the 4 repaired bins
    repaired_assets = {}
    repaired_verts_sub = {}
    for bid, (kind, dims) in repair_specs.items():
        raw_m = build_cylinder_roll_mesh(*dims) if kind == "roll" else build_rounded_pillow_mesh(*dims)
        hx = inst_by_id[int(bundle["bins"][bid]["hero_instance_id"])]
        hviews = _select_hero_views(hx, int(bundle["bins"][bid]["hero_frame_idx"]), max_views=4)
        init_c = np.asarray(hx["init_center_shelf_mm"], dtype=np.float64)
        box_v = [(np.asarray(o["xyxy"], float), K, T_cam_shelf_mm[o["frame_idx"]]) for o in hviews]
        vs = np.asarray(raw_m.vertices, dtype=np.float64)
        t_hero = refine_center_bbox_fast(vs[:: max(1, len(vs) // 220)], np.eye(3), init_c, box_v)

        full_views = []
        for o in hviews:
            m_s = np.unpackbits(packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_f = cv2.resize(m_s, (w_img, h_img), interpolation=cv2.INTER_NEAREST) > 0
            full_views.append((frames_rgb[o["frame_idx"]], m_f, K, T_cam_shelf_mm[o["frame_idx"]]))

        tex_m = _bake_vertex_colors_sym(raw_m, np.eye(3, dtype=np.float64), t_hero, full_views)
        out_glb = bdir / "calibrated_meshes" / f"{bid}.glb"
        tex_m.export(str(out_glb))
        asset = load_mesh_asset(tex_m, device="cuda")
        repaired_assets[bid] = asset
        repaired_verts_sub[bid] = vs[:: max(1, len(vs) // 220)]
        ext = np.asarray(tex_m.extents, dtype=np.float64)
        cal_meta[bid].update({
            "diameter_mm": round(float(asset.diameter), 2),
            "extents_mm": [round(float(v), 1) for v in ext.tolist()],
            "max_extent_mm": round(float(np.max(ext)), 1),
            "hero_center_shelf_mm": [round(float(v), 2) for v in t_hero.tolist()],
            "repaired_shape": kind,
        })
        print(f"[Repair] Rebuilt {bid} ({kind}): ext={np.round(ext,1).tolist()}mm diam={asset.diameter:.1f}mm", flush=True)

    (bdir / "bin_calibration.json").write_text(json.dumps(cal_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Re-run Metric6D-Omni 6DoF on all instances in the 4 repaired bins (82 instances, ~95s on 1 GPU)
    repaired_results: dict[int, dict] = {}
    crop_eval_sz = 96
    print(f"[Repair] Re-running Metric6D-Omni on {len(target_insts)} instances across {list(repair_specs.keys())}...")
    for idx_i, x in enumerate(target_insts):
        nid = int(x["instance_id"])
        bid = x["bin_id"]
        asset = repaired_assets[bid]
        v_sub = repaired_verts_sub[bid]
        mv_obs = inst_mv[nid]
        ev_obs = inst_ev[nid]
        if not mv_obs:
            continue

        views_rgb = [frames_rgb[o["frame_idx"]] for o in mv_obs]
        views_K = [K for _ in mv_obs]
        views_T = [T_cam_shelf_mm[o["frame_idx"]] for o in mv_obs]
        views_b = [np.asarray(o["xyxy"], dtype=np.float32) for o in mv_obs]

        init_c = np.asarray(x["init_center_shelf_mm"], dtype=np.float64)
        box_v = [(np.asarray(o["xyxy"], float), K, T_cam_shelf_mm[o["frame_idx"]]) for o in mv_obs]
        sil_c = refine_center_bbox_fast(v_sub, np.eye(3, dtype=np.float64), init_c, box_v)
        hyps = build_bin_so3_hypotheses(sil_c)

        res = refine_object_multiview(
            refiner, renderer, asset, views_rgb, views_K, views_T, hyps,
            views_bboxes=views_b, num_iters=3, prune_ratio=0.5, crop_size=crop_size, pad_scale=1.45,
            sim_thresh=0.42, ransac_thresh_px=4.0, ransac_thresh_crop_px=6.0,
            screen_to_k=6, post_pnp_rescore=True, batch_views=True, dedup_pnp=True,
            ref_mode=1, use_hybrid_match=True, edge_fraction=0.5, conf_thresh=0.18,
        )
        R_wo = np.asarray(res.best_R, dtype=np.float64).reshape(3, 3)
        t_wo = np.asarray(res.best_t, dtype=np.float64).reshape(3)
        logit = float(res.best_score)
        prob = float(expit(logit))
        last_h = res.history[-1] if res.history else {}
        inliers_best = int(max(last_h.get("inliers", [0]))) if last_h else 0

        pre_ev = []
        for o in ev_obs:
            m_s = np.unpackbits(packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_f = cv2.resize(m_s, (w_img, h_img), interpolation=cv2.INTER_NEAREST) > 0
            box_t = torch.as_tensor(o["xyxy"], dtype=torch.float32, device="cuda")
            K_c, cbox = compute_crop_intrinsics(K_t, box_t, crop_eval_sz, pad_scale=1.55)
            cx0, cy0, cx1, cy1 = [float(v) for v in cbox.cpu().tolist()]
            xs = cx0 + (np.arange(crop_eval_sz) + 0.5) * ((cx1 - cx0) / crop_eval_sz)
            ys = cy0 + (np.arange(crop_eval_sz) + 0.5) * ((cy1 - cy0) / crop_eval_sz)
            gx, gy = np.meshgrid(xs, ys)
            gt_c = cv2.remap(
                m_f.astype(np.float32), gx.astype(np.float32), gy.astype(np.float32),
                interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
            ) > 0.5
            pre_ev.append({
                "T_cw": torch.as_tensor(T_cam_shelf_mm[o["frame_idx"]], dtype=torch.float32, device="cuda"),
                "K_crop": K_c,
                "gt": torch.from_numpy(gt_c).to(device="cuda"),
            })

        mean_iou = eval_crop_mask_iou(renderer, asset, R_wo, t_wo, pre_ev, "cuda", crop_eval_sz)
        sil_shift = float(np.linalg.norm(t_wo - sil_c))
        depth_locked = False
        if mean_iou < 0.60 or sil_shift > 40.0:
            def _neg_iou(delta: np.ndarray) -> float:
                return -eval_crop_mask_iou(renderer, asset, R_wo, sil_c + delta, pre_ev[:3], "cuda", crop_eval_sz)
            simp = np.array([[0, 0, 0], [15, 0, 0], [0, 22, 0], [0, 0, 15]], dtype=np.float64)
            opt_t = minimize(_neg_iou, np.zeros(3), method="Nelder-Mead", options={"maxiter": 32, "initial_simplex": simp})
            t_cand = sil_c + np.clip(opt_t.x, -45.0, 45.0)
            cand_iou = eval_crop_mask_iou(renderer, asset, R_wo, t_cand, pre_ev, "cuda", crop_eval_sz)
            if cand_iou > mean_iou + 0.03 or (sil_shift > 40.0 and cand_iou >= mean_iou - 0.02):
                t_wo = t_cand
                mean_iou = cand_iou
                depth_locked = True

        yaw_d, pitch_d, roll_d = Rotation.from_matrix(R_wo).as_euler("ZYX", degrees=True)
        repaired_results[nid] = {
            "instance_id": nid,
            "bin_id": bid,
            "description": cal_meta[bid]["description"],
            "bin_max_extent_mm": cal_meta[bid]["max_extent_mm"],
            "bin_diameter_mm": cal_meta[bid]["diameter_mm"],
            "views_used": [int(o["frame_idx"]) for o in mv_obs],
            "R_shelf_obj": R_wo.tolist(),
            "t_shelf_mm": [round(float(v), 2) for v in t_wo.tolist()],
            "roll_deg": round(float(roll_d), 1),
            "pitch_deg": round(float(pitch_d), 1),
            "yaw_deg": round(float(yaw_d), 1),
            "score_logit": round(logit, 3),
            "score_prob": round(prob, 4),
            "mv_pnp_inliers": inliers_best,
            "mean_mask_iou": round(float(mean_iou), 4),
            "depth_locked": depth_locked,
            "shift_from_init_mm": round(float(np.linalg.norm(t_wo - init_c)), 1),
        }

    # 3. Patch the pose shard JSONs in-place so render_full_shelf_6dof.py picks up all 4 repaired bins cleanly!
    for sp in sorted((bdir / "pose_shards").glob("poses_shard_*.json")):
        rows = json.loads(sp.read_text(encoding="utf-8"))
        changed = 0
        for i, r in enumerate(rows):
            if r["instance_id"] in repaired_results:
                rows[i] = repaired_results[r["instance_id"]]
                changed += 1
        if changed:
            sp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    for bid in repair_specs:
        sub = [r for r in repaired_results.values() if r["bin_id"] == bid]
        print(
            f"[Repair] {bid}: N={len(sub)}, new mean mIoU={np.mean([r['mean_mask_iou'] for r in sub]):.3f}, "
            f"IoU>=0.40: {sum(r['mean_mask_iou']>=0.40 for r in sub)}/{len(sub)}"
        )
    print(f"[Repair] DONE in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
