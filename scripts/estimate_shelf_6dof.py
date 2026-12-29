#!/usr/bin/env python3
"""Sharded multi-GPU Metric6D-Omni 6DoF pose estimation across all 37 non-noodle snack bins (813 instances).

Run in the ../3pt Python environment (provides nvdiffrast, poselib, threept):
  CUDA_VISIBLE_DEVICES=3 /path/to/3pt/env/python scripts/estimate_shelf_6dof.py --shard-idx 0 --num-shards 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit
import torch
import trimesh


def _rot_axis(axis: str, deg: float) -> np.ndarray:
    return Rotation.from_euler(axis, deg, degrees=True).as_matrix()


def build_bin_so3_hypotheses(center_mm: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build 16 diverse SO(3) seeds centered on canonical bin orientation R=I (shelf-aligned hero).

    First 4 seeds (kept by screen_to_k's keep_prior) cover:
      1. Identity (canonical bin pose)
      2. 180-deg flip around +Z_shelf (backwards / facing into shelf)
      3. 180-deg flip around +Y_shelf (upside down / rotated 180 in shelf plane)
      4. 90-deg in-plane rotation around +Y_shelf (sideways lying vs standing)
    Remaining 12 seeds cover yaw sweeps around +Z_shelf, in-plane tilts around +Y_shelf, and X flips.
    """
    rots = [
        np.eye(3, dtype=np.float64),
        _rot_axis("z", 180.0),
        _rot_axis("y", 180.0),
        _rot_axis("y", 90.0),
        # Remaining 12 diverse orientations covering 360 deg yaw & shelf-plane rolls
        _rot_axis("z", 45.0),
        _rot_axis("z", -45.0),
        _rot_axis("z", 90.0),
        _rot_axis("z", -90.0),
        _rot_axis("z", 135.0),
        _rot_axis("z", -135.0),
        _rot_axis("y", -90.0),
        _rot_axis("y", 35.0),
        _rot_axis("y", -35.0),
        _rot_axis("x", 180.0),
        _rot_axis("x", 35.0),
        _rot_axis("x", -35.0),
    ]
    return [(R, center_mm.copy()) for R in rots]


def select_instance_views(
    obs: list[dict[str, Any]],
    bin_med_area_px: float,
    max_views: int = 3,
) -> list[dict[str, Any]]:
    """Select sharpest, unclipped, single-item, temporally spaced views for an instance."""
    unclipped = [o for o in obs if not o["clipped"]]
    pool = unclipped if len(unclipped) >= 2 else obs
    # Filter out frames where SAM 3 momentarily merged two neighbors (>2.4x bin typical area)
    single_pool = [o for o in pool if o["area_px"] <= max(2.4 * bin_med_area_px, 1200.0)]
    if len(single_pool) >= 2:
        pool = single_pool
    high_sc = [o for o in pool if o["score"] >= 0.65]
    if len(high_sc) >= 2:
        pool = high_sc
    pool = sorted(pool, key=lambda o: (o["score"] ** 1.5) * math.sqrt(max(o["area_px"], 1)), reverse=True)

    chosen: list[dict[str, Any]] = []
    for min_gap in (14, 7, 3, 1):
        for o in pool:
            if len(chosen) >= max_views:
                break
            if o not in chosen and all(abs(o["frame_idx"] - c["frame_idx"]) >= min_gap for c in chosen):
                chosen.append(o)
        if len(chosen) >= max_views:
            break
    chosen.sort(key=lambda o: o["frame_idx"])
    return chosen


def refine_center_bbox_fast(
    verts_sub: np.ndarray,
    R_wo: np.ndarray,
    init_center_mm: np.ndarray,
    views_box_K_T: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Fast 3-DoF 3D center pre-alignment to multi-view SAM 3 2D bounding boxes (<5 ms)."""
    pts_rot = verts_sub @ R_wo.T

    def _loss(delta: np.ndarray) -> float:
        c = init_center_mm + delta
        tot = 0.0
        for tbox, K, T_cw in views_box_K_T:
            pw = pts_rot + c[None, :]
            pc = pw @ T_cw[:3, :3].T + T_cw[:3, 3][None, :]
            if (pc[:, 2] <= 40.0).any():
                return 1e6
            uv = pc @ K.T
            uv = uv[:, :2] / uv[:, 2:3]
            pbox = np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])
            tot += float(np.sum((pbox - tbox) ** 2))
        return tot / max(len(views_box_K_T), 1)

    res = minimize(_loss, np.zeros(3), method="Nelder-Mead", options={"maxiter": 45, "xatol": 0.6})
    return init_center_mm + np.clip(res.x, -45.0, 45.0)


def eval_crop_mask_iou(
    renderer,
    asset,
    R_wo: np.ndarray,
    t_wo: np.ndarray,
    pre_views: list[dict[str, Any]],
    device: str,
    crop_sz: int = 96,
) -> float:
    """Fast cropped GPU binary mask IoU across views (~1 ms)."""
    R_wt = torch.as_tensor(R_wo, dtype=torch.float32, device=device)[None]
    t_wt = torch.as_tensor(t_wo, dtype=torch.float32, device=device)[None]
    ious = []
    for pv in pre_views:
        R_c = pv["T_cw"][:3, :3][None] @ R_wt
        t_c = t_wt @ pv["T_cw"][:3, :3].T + pv["T_cw"][:3, 3][None]
        if float(t_c[0, 2].item()) <= 40.0:
            continue
        buf = renderer.render_batch(asset, R_c, t_c, pv["K_crop"][None], crop_sz)
        pm = buf["mask"][0, 0] > 0.5
        inter = float((pm & pv["gt"]).sum().item())
        union = float((pm | pv["gt"]).sum().item())
        if union > 5.0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=Path("result/shelf_6dof_20261228_155447"))
    parser.add_argument("--threept-dir", type=Path, default=Path("../3pt"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("../3pt/result/metric6d_omni_hplus_export/Metric6D-Omni-HPlus-Soup.pt"),
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-views", type=int, default=3)
    parser.add_argument("--num-iters", type=int, default=3)
    args = parser.parse_args()

    t0 = time.time()
    threept_src = (args.threept_dir / "src").resolve()
    if str(threept_src) not in sys.path:
        sys.path.insert(0, str(threept_src))

    from threept.demo.tracker import load_refiner_checkpoint
    from threept.refiner.matching import refine_object_multiview
    from threept.renderer import BatchMeshRenderer, compute_crop_intrinsics, load_mesh_asset

    bundle = json.loads((args.bundle_dir / "shelf_bundle.json").read_text(encoding="utf-8"))
    cal_meta = json.loads((args.bundle_dir / "bin_calibration.json").read_text(encoding="utf-8"))
    arrays = np.load(args.bundle_dir / "shelf_bundle_arrays.npz")
    T_cam_shelf_mm = arrays["T_cam_shelf_mm"]
    packed_masks = arrays["packed_masks"]
    mh, mw = tuple(int(v) for v in bundle["mask_hw"])
    n_bits = mh * mw
    w_img, h_img = int(bundle["width"]), int(bundle["height"])
    focal, cx, cy, k1 = float(bundle["focal"]), float(bundle["cx"]), float(bundle["cy"]), float(bundle["k1"])
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_t = torch.as_tensor(K, dtype=torch.float32, device=args.device)
    dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)

    # Shard by bin (keeps identical bin mesh hot in GPU cache & balances load by instance count)
    all_bins = sorted([b for b in bundle["bins"].keys() if b in cal_meta])
    # Greedy load-balanced bin assignment across shards
    bin_counts = sorted([(bundle["bins"][b]["num_instances"], b) for b in all_bins], reverse=True)
    shard_loads = [0] * args.num_shards
    shard_bins: list[list[str]] = [[] for _ in range(args.num_shards)]
    for cnt, b in bin_counts:
        s_min = int(np.argmin(shard_loads))
        shard_bins[s_min].append(b)
        shard_loads[s_min] += cnt
    my_bins = set(shard_bins[args.shard_idx])
    my_insts = [x for x in bundle["instances"] if x["bin_id"] in my_bins]
    my_insts.sort(key=lambda x: (x["bin_id"], x["instance_id"]))
    print(
        f"[Shelf6DoF shard {args.shard_idx}/{args.num_shards}] Assigned {len(my_bins)} bins, "
        f"{len(my_insts)} instances: {sorted(my_bins)}",
        flush=True,
    )

    # Pre-select views for all assigned instances & decode ONLY needed undistorted frames
    bin_med_area: dict[str, float] = {}
    for b in my_bins:
        b_insts = [x for x in my_insts if x["bin_id"] == b]
        ar = [o["area_px"] for x in b_insts for o in x["obs"] if not o["clipped"]]
        if not ar:
            ar = [o["area_px"] for x in b_insts for o in x["obs"]]
        bin_med_area[b] = float(np.median(ar)) if ar else 1000.0

    inst_mv_obs: dict[int, list[dict[str, Any]]] = {}
    inst_eval_obs: dict[int, list[dict[str, Any]]] = {}
    need_frames: set[int] = set()
    for x in my_insts:
        nid = int(x["instance_id"])
        mv = select_instance_views(x["obs"], bin_med_area[x["bin_id"]], max_views=args.num_views)
        ev = select_instance_views(x["obs"], bin_med_area[x["bin_id"]], max_views=5)
        inst_mv_obs[nid] = mv
        inst_eval_obs[nid] = ev
        for o in mv:
            need_frames.add(int(o["frame_idx"]))

    cap = cv2.VideoCapture(bundle["video_path"])
    frames_rgb: dict[int, np.ndarray] = {}
    fi = 0
    max_f = max(need_frames) if need_frames else 0
    while fi <= max_f:
        ok, bgr = cap.read()
        if not ok:
            break
        if fi in need_frames:
            frames_rgb[fi] = cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, dist, None, K)
        fi += 1
    cap.release()
    print(f"[Shelf6DoF shard {args.shard_idx}] Loaded {len(frames_rgb)} undistorted frames.", flush=True)

    renderer = BatchMeshRenderer(device=args.device)
    refiner, ref_cfg = load_refiner_checkpoint(args.checkpoint, device=args.device, dtype=torch.bfloat16)
    crop_size = int(ref_cfg.get("crop_size", 320))
    print(
        f"[Shelf6DoF shard {args.shard_idx}] Loaded {ref_cfg.get('model_name', args.checkpoint.name)} "
        f"(crop={crop_size}) in {time.time() - t0:.1f}s",
        flush=True,
    )

    # Load calibrated metric textured Hunyuan3D meshes for my assigned bins
    bin_assets: dict[str, Any] = {}
    bin_verts_sub: dict[str, np.ndarray] = {}
    for b in sorted(my_bins):
        m = trimesh.load(cal_meta[b]["glb_path"], force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = m.dump(concatenate=True)
        bin_assets[b] = load_mesh_asset(m, device=args.device)
        vs = np.asarray(m.vertices, dtype=np.float64)
        bin_verts_sub[b] = vs[:: max(1, len(vs) // 220)]

    results: list[dict[str, Any]] = []
    crop_eval_sz = 96
    t_est = time.time()

    for idx_i, x in enumerate(my_insts):
        nid = int(x["instance_id"])
        bid = x["bin_id"]
        asset = bin_assets[bid]
        v_sub = bin_verts_sub[bid]
        mv_obs = inst_mv_obs[nid]
        ev_obs = inst_eval_obs[nid]
        if not mv_obs:
            continue

        views_rgb = [frames_rgb[o["frame_idx"]] for o in mv_obs]
        views_K = [K for _ in mv_obs]
        views_T = [T_cam_shelf_mm[o["frame_idx"]] for o in mv_obs]
        views_b = [np.asarray(o["xyxy"], dtype=np.float32) for o in mv_obs]

        init_c = np.asarray(x["init_center_shelf_mm"], dtype=np.float64)
        box_views = [(np.asarray(o["xyxy"], dtype=np.float64), K, T_cam_shelf_mm[o["frame_idx"]]) for o in mv_obs]
        sil_c = refine_center_bbox_fast(v_sub, np.eye(3, dtype=np.float64), init_c, box_views)
        hyps = build_bin_so3_hypotheses(sil_c)

        res = refine_object_multiview(
            refiner,
            renderer,
            asset,
            views_rgb,
            views_K,
            views_T,
            hyps,
            views_bboxes=views_b,
            num_iters=args.num_iters,
            prune_ratio=0.5,
            crop_size=crop_size,
            pad_scale=1.45,
            sim_thresh=0.42,
            ransac_thresh_px=4.0,
            ransac_thresh_crop_px=6.0,  # Scale-invariant crop RANSAC -> sub-pixel accuracy on tiny snacks!
            screen_to_k=6,
            post_pnp_rescore=True,
            batch_views=True,
            dedup_pnp=True,
            ref_mode=1,
            use_hybrid_match=True,
            edge_fraction=0.5,
            conf_thresh=0.18,
        )

        R_wo = np.asarray(res.best_R, dtype=np.float64).reshape(3, 3)
        t_wo = np.asarray(res.best_t, dtype=np.float64).reshape(3)
        logit = float(res.best_score)
        prob = float(expit(logit))
        last_h = res.history[-1] if res.history else {}
        inliers_best = int(max(last_h.get("inliers", [0]))) if last_h else 0

        # Precompute fast cropped GT masks on up to 5 views for IoU evaluation & depth-drift safeguard
        pre_ev = []
        for o in ev_obs:
            m_s = np.unpackbits(packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_f = cv2.resize(m_s, (w_img, h_img), interpolation=cv2.INTER_NEAREST) > 0
            box_t = torch.as_tensor(o["xyxy"], dtype=torch.float32, device=args.device)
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
                "T_cw": torch.as_tensor(T_cam_shelf_mm[o["frame_idx"]], dtype=torch.float32, device=args.device),
                "K_crop": K_c,
                "gt": torch.from_numpy(gt_c).to(device=args.device),
            })

        mean_iou = eval_crop_mask_iou(renderer, asset, R_wo, t_wo, pre_ev, args.device, crop_eval_sz)
        sil_shift = float(np.linalg.norm(t_wo - sil_c))

        # Monocular ray-depth drift safeguard: preserve Metric6D rotation R_wo, lock 3-DoF translation via mask IoU
        depth_locked = False
        if mean_iou < 0.58 or sil_shift > 42.0:
            def _neg_iou(delta: np.ndarray) -> float:
                return -eval_crop_mask_iou(renderer, asset, R_wo, sil_c + delta, pre_ev[:3], args.device, crop_eval_sz)

            simp = np.array([[0, 0, 0], [15, 0, 0], [0, 22, 0], [0, 0, 15]], dtype=np.float64)
            opt_t = minimize(_neg_iou, np.zeros(3), method="Nelder-Mead", options={"maxiter": 32, "initial_simplex": simp})
            t_cand = sil_c + np.clip(opt_t.x, -45.0, 45.0)
            cand_iou = eval_crop_mask_iou(renderer, asset, R_wo, t_cand, pre_ev, args.device, crop_eval_sz)
            if cand_iou > mean_iou + 0.04 or (sil_shift > 42.0 and cand_iou >= mean_iou - 0.01):
                t_wo = t_cand
                mean_iou = cand_iou
                depth_locked = True

        yaw_d, pitch_d, roll_d = Rotation.from_matrix(R_wo).as_euler("ZYX", degrees=True)
        results.append(
            {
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
        )

        if (idx_i + 1) % 25 == 0 or (idx_i + 1) == len(my_insts):
            elapsed = time.time() - t_est
            avg_iou = float(np.mean([r["mean_mask_iou"] for r in results]))
            print(
                f"[Shelf6DoF shard {args.shard_idx}] {idx_i + 1:3d}/{len(my_insts)} ({bid} #{nid}) | "
                f"running mIoU={avg_iou:.3f} | {elapsed / (idx_i + 1):.2f}s/inst | elapsed={elapsed:.1f}s",
                flush=True,
            )

    shards_dir = args.bundle_dir / "pose_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    out_path = shards_dir / f"poses_shard_{args.shard_idx}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Shelf6DoF shard {args.shard_idx}] DONE {len(results)} instances in {time.time() - t_est:.1f}s -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

