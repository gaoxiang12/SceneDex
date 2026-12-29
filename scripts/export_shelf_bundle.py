#!/usr/bin/env python3
"""Export full-shelf 37-compartment snack bundle + clean per-bin RGBA hero cutouts for Hunyuan3D-2.1 & Metric6D."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from scenedex.pipeline.video_instance_tracker import _project_simple_radial

# Exact physical compartment X dividers (mm in Shelf World Frame) verified from 3D anchor density valleys
X_COLS_ABC = [-3120.0, -2760.0, -2440.0, -2120.0, -1830.0, -1500.0, -1160.0, -860.0, -520.0]
# Detrended Z shelf rows: Z_det = Z + 0.050 * (X + 1800)
Z_ROWS_ABC = [930.0, 650.0, 330.0, 35.0, -260.0]  # Row 1 (top) -> Row 4 (bottom)
# Bay D Upper 5 vertical stacked pillow-bag columns (Z > 330mm, X in [-500, +520])
X_COLS_DT = [-500.0, -300.0, -100.0, 90.0, 300.0, 520.0]

# Human-readable Chinese/English tags per bin (for reporting & visualization)
BIN_DESCRIPTIONS: dict[str, str] = {
    "R1C1": "Orange crispy sticks",
    "R1C2": "Yellow-purple mini rolls",
    "R1C3": "Dark flat packs",
    "R1C4": "Red snack pouches",
    "R1C5": "Yellow standing pouches",
    "R1C6": "Gold-brown pouches",
    "R1C7": "Yellow-green pouches",
    "R1C8": "White-red mini packs",
    "R2C1": "Red pillow packs",
    "R2C2": "Golden snack bags",
    "R2C3": "Pink-beige mini packs",
    "R2C4": "White-red meat pouches",
    "R2C5": "Assorted mini packs",
    "R2C6": "Orange spicy strips",
    "R2C7": "White silver pouches",
    "R2C8": "Slim red spicy sticks",
    "R3C1": "Yellow-purple egg rolls",
    "R3C2": "Pale green wafer bars",
    "R3C3": "Blue-red kimchi packs",
    "R3C4": "Yellow corn pouches",
    "R3C5": "Dark red jerky pouches",
    "R3C6": "Red chili pouches",
    "R3C7": "Slim green sausages",
    "R3C8": "Slim red sausages",
    "R4C1": "Golden pork jerky packs",
    "R4C2": "Purple biscuit packs",
    "R4C3": "Cyan-orange biscuit packs",
    "R4C4": "Brown mini jerky packs",
    "R4C5": "Orange-red slim strips",
    "R4C6": "Green-orange konjac packs",
    "R4C7": "Green-white bamboo sticks",
    "R4C8": "Small green tea bottles",
    "DT1": "Yellow stacked bags",
    "DT2": "Brown-red stacked bags",
    "DT3": "Green stacked bags",
    "DT4": "Purple stacked bags",
    "DT5": "Pink-orange stacked bags",
}


def assign_bin(p_shelf_mm: np.ndarray) -> str | None:
    x, y, z = float(p_shelf_mm[0]), float(p_shelf_mm[1]), float(p_shelf_mm[2])
    if not (-450.0 <= y <= 550.0):
        return None
    if X_COLS_ABC[0] <= x < X_COLS_ABC[-1]:
        z_det = z + 0.050 * (x + 1800.0)
        ci = next((i for i in range(8) if X_COLS_ABC[i] <= x < X_COLS_ABC[i + 1]), None)
        ri = next((i for i in range(4) if Z_ROWS_ABC[i + 1] <= z_det < Z_ROWS_ABC[i]), None)
        if ci is not None and ri is not None:
            return f"R{ri + 1}C{ci + 1}"
    elif X_COLS_DT[0] <= x <= X_COLS_DT[-1] and z > 330.0:
        di = next((i for i in range(5) if X_COLS_DT[i] <= x < X_COLS_DT[i + 1]), None)
        if di is not None:
            return f"DT{di + 1}"
    return None


def make_clean_rgba_cutout(
    rgb_undist: np.ndarray,
    mask_bool: np.ndarray,
    out_size: int = 512,
    fill_ratio: float = 0.80,
) -> np.ndarray:
    """Create a crisp centered RGBA PNG cutout (uint8 HxWx4) suitable for Hunyuan3D-2.1."""
    ys, xs = np.nonzero(mask_bool)
    if len(xs) < 20:
        return np.zeros((out_size, out_size, 4), dtype=np.uint8)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop_rgb = rgb_undist[y0:y1, x0:x1]
    crop_m = mask_bool[y0:y1, x0:x1].astype(np.uint8) * 255
    # Gently smooth alpha edge by 1px to avoid jagged binary staircasing in Hunyuan3D
    crop_a = cv2.GaussianBlur(crop_m, (3, 3), sigmaX=0.6)
    crop_a = np.where(crop_m > 0, np.maximum(crop_a, 200), 0).astype(np.uint8)

    ch, cw = crop_rgb.shape[:2]
    target = int(round(out_size * fill_ratio))
    scale = target / float(max(ch, cw))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    interp = cv2.INTER_LANCZOS4 if scale > 1.0 else cv2.INTER_AREA
    rsz_rgb = cv2.resize(crop_rgb, (nw, nh), interpolation=interp)
    rsz_a = cv2.resize(crop_a, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rsz_a = np.where(rsz_a >= 96, rsz_a, 0).astype(np.uint8)

    rgba = np.zeros((out_size, out_size, 4), dtype=np.uint8)
    ox = (out_size - nw) // 2
    oy = (out_size - nh) // 2
    rgba[oy : oy + nh, ox : ox + nw, :3] = rsz_rgb
    rgba[oy : oy + nh, ox : ox + nw, 3] = rsz_a
    return rgba


def _laplacian_sharpness(rgb: np.ndarray, mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(xs) < 25:
        return 0.0
    patch = rgb[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=Path("result/snack_video_20261228_155447"))
    parser.add_argument("--noodle-dir", type=Path, default=Path("result/noodle_6dof_20261228_155447"))
    parser.add_argument("--out-dir", type=Path, default=Path("result/shelf_6dof_20261228_155447"))
    parser.add_argument("--min-obs", type=int, default=2)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rgba_dir = args.out_dir / "hero_rgba"
    rgba_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reuse exact calibrated metric shelf frame & 539-frame smooth COLMAP poses from noodle bundle
    nb = json.loads((args.noodle_dir / "noodle_bundle.json").read_text(encoding="utf-8"))
    nb_arr = np.load(args.noodle_dir / "noodle_bundle_arrays.npz")
    T_cam_shelf_mm = nb_arr["T_cam_shelf_mm"]  # (539, 4, 4)
    T_shelf_cam_mm = nb_arr["T_shelf_cam_mm"]  # (539, 4, 4)
    r_shelf_from_col = np.asarray(nb["r_shelf_from_col"], dtype=np.float64)
    origin_col = np.asarray(nb["origin_col"], dtype=np.float64)
    mm_per_col = float(nb["mm_per_colmap_unit"])

    w_orig, h_orig = int(nb["width"]), int(nb["height"])
    n_frames = int(nb["n_frames"])
    fps = float(nb["fps"])
    focal, cx, cy, k1 = float(nb["focal"]), float(nb["cx"]), float(nb["cy"]), float(nb["k1"])
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)

    # 2. Load tracked instances & cached SAM 3 masks across ALL 539 frames
    inst_data = json.loads((args.track_dir / "instances.json").read_text(encoding="utf-8"))
    cache = np.load(args.track_dir / "sam3_dets_cache.npz", allow_pickle=False)
    mh, mw = int(cache["mask_hw"][0]), int(cache["mask_hw"][1])
    n_bits = mh * mw
    packed_masks_all = cache["packed_masks"]
    meta_rows = json.loads(str(cache["meta_json"]))
    sx_to_mask, sy_to_mask = mw / float(w_orig), mh / float(h_orig)
    sx_to_orig, sy_to_orig = w_orig / float(mw), h_orig / float(mh)

    dets_by_frame: dict[int, list[tuple[int, float, tuple[float, float, float, float]]]] = {}
    for row_idx, row in enumerate(meta_rows):
        fi = int(row[0])
        dets_by_frame.setdefault(fi, []).append(
            (row_idx, float(row[2]), tuple(float(v) for v in row[3]))
        )

    # Build camera poses in raw COLMAP units for exact radial projection (matches sam3_dets_cache masks)
    T_col_from_shelf = np.eye(4, dtype=np.float64)
    T_col_from_shelf[:3, :3] = r_shelf_from_col.T
    T_col_from_shelf[:3, 3] = origin_col

    w2c_col_all = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for fi in range(n_frames):
        # T_cam_shelf_mm has t in mm; convert to COLMAP units
        T_cs_u = T_cam_shelf_mm[fi].copy()
        T_cs_u[:3, 3] /= mm_per_col
        w2c_col_all[fi] = T_cs_u @ np.linalg.inv(T_col_from_shelf)

    # 3. Assign every tracked instance to its physical shelf compartment & collect its multi-view SAM 3 masks
    print(f"[ShelfExport] Assigning {len(inst_data['instances'])} tracked instances across 37 bins...")
    bin_instances_raw: dict[str, list[dict[str, Any]]] = {k: [] for k in BIN_DESCRIPTIONS}
    used_packed_masks: list[np.ndarray] = []
    mask_row_to_local: dict[int, int] = {}

    def _intern_mask(row_idx: int) -> int:
        if row_idx not in mask_row_to_local:
            mask_row_to_local[row_idx] = len(used_packed_masks)
            used_packed_masks.append(packed_masks_all[row_idx])
        return mask_row_to_local[row_idx]

    # Pre-unpack per-frame masks lazily with small cache to stay fast (<5s for all 814 instances)
    unpacked_cache: dict[int, np.ndarray] = {}

    def _get_mask_small(row_idx: int) -> np.ndarray:
        m = unpacked_cache.get(row_idx)
        if m is None:
            m = np.unpackbits(packed_masks_all[row_idx])[:n_bits].reshape(mh, mw)
            unpacked_cache[row_idx] = m
        return m

    for it in inst_data["instances"]:
        a = it.get("anchor_3d") or it.get("position_3d")
        if a is None:
            continue
        anchor_col = np.asarray(a, dtype=np.float64)
        p_shelf_mm = (r_shelf_from_col @ (anchor_col - origin_col)) * mm_per_col
        bname = assign_bin(p_shelf_mm)
        if bname is None:
            continue

        nid = int(it["numeric_id"])
        frame_set: set[int] = set()
        for s, e in it["frame_spans"]:
            for fi in range(max(0, s - 2), min(n_frames - 1, e + 2) + 1):
                frame_set.add(fi)

        obs_list: list[dict[str, Any]] = []
        est_w_mm_list: list[float] = []
        est_h_mm_list: list[float] = []
        for fi in sorted(frame_set):
            cands = dets_by_frame.get(fi, [])
            if not cands:
                continue
            u_p, v_p, z_p = _project_simple_radial(anchor_col[None, :], w2c_col_all[fi], focal, cx, cy, k1)
            if z_p[0] <= 0.05:
                continue
            u0, v0 = float(u_p[0]), float(v_p[0])
            if not (0 <= u0 < w_orig and 0 <= v0 < h_orig):
                continue
            mx = int(np.clip(round(u0 * sx_to_mask), 0, mw - 1))
            my = int(np.clip(round(v0 * sy_to_mask), 0, mh - 1))

            # Pick tightest/highest-score SAM 3 mask containing projected 3D anchor
            best_cand = None
            best_rank = -1.0
            for row_idx, sc, box in cands:
                bx0, by0, bx1, by1 = box
                if not (bx0 - 6 <= u0 <= bx1 + 6 and by0 - 6 <= v0 <= by1 + 6):
                    continue
                m_small = _get_mask_small(row_idx)
                hit = bool(m_small[my, mx])
                if not hit:
                    # Allow 2px neighborhood tolerance
                    y_lo, y_hi = max(0, my - 2), min(mh, my + 3)
                    x_lo, x_hi = max(0, mx - 2), min(mw, mx + 3)
                    hit = bool(m_small[y_lo:y_hi, x_lo:x_hi].any())
                if not hit:
                    continue
                # Prefer tighter single-item masks over any accidentally wide mask
                area_box = max((bx1 - bx0) * (by1 - by0), 1.0)
                rank = sc / math.sqrt(area_box)
                if rank > best_rank:
                    best_rank = rank
                    best_cand = (row_idx, sc, box, m_small)

            if best_cand is None:
                continue
            row_idx, sc, box, m_small = best_cand
            ys, xs = np.nonzero(m_small)
            if len(xs) < 12:
                continue
            x0_o, x1_o = float(xs.min()) * sx_to_orig, float(xs.max() + 1) * sx_to_orig
            y0_o, y1_o = float(ys.min()) * sy_to_orig, float(ys.max() + 1) * sy_to_orig
            clipped = (x0_o <= 5.0) or (x1_o >= w_orig - 6.0) or (y0_o <= 5.0) or (y1_o >= h_orig - 6.0)
            area_px = int(round(len(xs) * sx_to_orig * sy_to_orig))
            # Estimate projected physical width/height in mm at camera depth z_mm
            z_mm = float(z_p[0]) * mm_per_col
            if not clipped and z_mm > 120.0:
                est_w_mm_list.append((x1_o - x0_o) * z_mm / focal)
                est_h_mm_list.append((y1_o - y0_o) * z_mm / focal)

            obs_list.append(
                {
                    "frame_idx": int(fi),
                    "mask_idx": _intern_mask(row_idx),
                    "score": round(float(sc), 4),
                    "xyxy": [round(x0_o, 1), round(y0_o, 1), round(x1_o, 1), round(y1_o, 1)],
                    "area_px": area_px,
                    "clipped": bool(clipped),
                    "depth_mm": round(z_mm, 1),
                }
            )

        if len(obs_list) < args.min_obs:
            continue

        est_w = float(np.median(est_w_mm_list)) if est_w_mm_list else 60.0
        est_h = float(np.median(est_h_mm_list)) if est_h_mm_list else 60.0
        bin_instances_raw[bname].append(
            {
                "instance_id": nid,
                "bin_id": bname,
                "score_max": round(float(it["score_max"]), 4),
                "init_center_shelf_mm": [round(float(v), 2) for v in p_shelf_mm.tolist()],
                "est_w_mm": round(est_w, 1),
                "est_h_mm": round(est_h, 1),
                "est_max_dim_mm": round(max(est_w, est_h), 1),
                "obs": obs_list,
            }
        )

    # 4. Decode all video frames needed for hero selection & sharpness scoring
    print(f"[ShelfExport] Decoding & undistorting all {n_frames} video frames for hero sharpness & RGBA cutout...")
    cap = cv2.VideoCapture(nb["video_path"])
    frames_undist: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames_undist.append(cv2.undistort(rgb, K, dist_coeffs, None, K))
    cap.release()
    assert len(frames_undist) == n_frames

    # 5. For each of the 37 bins, filter out accidental clump outliers & select the cleanest hero RGBA
    bins_meta: dict[str, Any] = {}
    all_kept_instances: list[dict[str, Any]] = []
    hero_grid_cards: list[tuple[str, np.ndarray]] = []

    for bname, items in bin_instances_raw.items():
        if not items:
            continue
        dims_arr = np.array([x["est_max_dim_mm"] for x in items], dtype=np.float64)
        med_dim = float(np.median(dims_arr))
        w_med = float(np.median([x["est_w_mm"] for x in items]))
        h_med = float(np.median([x["est_h_mm"] for x in items]))

        # Compute dominant median RGB of instances in this bin to reject border-bleed hero candidates
        inst_rgbs: list[np.ndarray] = []
        for x in items:
            best_o = max(x["obs"], key=lambda o: (not o["clipped"], o["score"] * math.sqrt(o["area_px"])))
            m_s = np.unpackbits(used_packed_masks[best_o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_f = cv2.resize(m_s, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            pix = frames_undist[best_o["frame_idx"]][m_f]
            col_med = np.median(pix, axis=0) if len(pix) >= 10 else np.array([128.0, 128.0, 128.0])
            x["_med_rgb"] = col_med
            inst_rgbs.append(col_med)
        bin_med_rgb = np.median(np.stack(inst_rgbs, axis=0), axis=0)

        # Rank hero (instance, observation) pairs by sharpness, mask confidence, color consistency, & typical size
        best_hero = None
        best_hero_val = -1.0
        for x in items:
            size_ratio = x["est_max_dim_mm"] / max(med_dim, 1.0)
            if not (0.60 <= size_ratio <= 1.65) and len(items) >= 4:
                continue
            col_dist = float(np.linalg.norm(x["_med_rgb"] - bin_med_rgb))
            col_bonus = math.exp(-col_dist / 85.0)
            unclipped = [o for o in x["obs"] if not o["clipped"]]
            cand_obs = unclipped if unclipped else x["obs"]
            # Check top-3 highest-area/score views for Laplacian sharpness
            cand_obs = sorted(cand_obs, key=lambda o: o["score"] * math.sqrt(o["area_px"]), reverse=True)[:3]
            for o in cand_obs:
                if o["area_px"] < 250:
                    continue
                m_s = np.unpackbits(used_packed_masks[o["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
                m_f = cv2.resize(m_s, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
                sharp = _laplacian_sharpness(frames_undist[o["frame_idx"]], m_f)
                clip_pen = 1.0 if not o["clipped"] else 0.25
                # Prefer clean close-up views with moderate-to-large pixel area + sharp details + bin-typical color
                val = (
                    clip_pen
                    * (o["score"] ** 2)
                    * math.sqrt(min(o["area_px"], 9000))
                    * math.sqrt(min(sharp + 10.0, 1200.0))
                    * (0.55 + 0.45 * col_bonus)
                )
                if val > best_hero_val:
                    best_hero_val = val
                    best_hero = (x, o, m_f)

        if best_hero is None:
            # Fallback to highest-score observation
            x0 = max(items, key=lambda x: x["score_max"])
            o0 = max(x0["obs"], key=lambda o: o["score"] * math.sqrt(o["area_px"]))
            m_s = np.unpackbits(used_packed_masks[o0["mask_idx"]])[:n_bits].reshape(mh, mw).astype(np.uint8)
            m_f = cv2.resize(m_s, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            best_hero = (x0, o0, m_f)

        hx, ho, hm_full = best_hero
        rgba = make_clean_rgba_cutout(frames_undist[ho["frame_idx"]], hm_full, out_size=512, fill_ratio=0.80)
        rgba_path = rgba_dir / f"{bname}.png"
        Image.fromarray(rgba, mode="RGBA").save(str(rgba_path))

        # Remove private temp key and keep all valid instances in bin
        for x in items:
            x.pop("_med_rgb", None)
            all_kept_instances.append(x)

        bins_meta[bname] = {
            "bin_id": bname,
            "description": BIN_DESCRIPTIONS[bname],
            "num_instances": len(items),
            "hero_instance_id": int(hx["instance_id"]),
            "hero_frame_idx": int(ho["frame_idx"]),
            "hero_mask_idx": int(ho["mask_idx"]),
            "hero_area_px": int(ho["area_px"]),
            "hero_rgba_path": str(rgba_path),
            "median_w_mm": round(w_med, 1),
            "median_h_mm": round(h_med, 1),
            "median_max_dim_mm": round(med_dim, 1),
            "dominant_rgb": [int(round(v)) for v in bin_med_rgb.tolist()],
        }

        # Build preview tile (composite RGBA over dark checker-slate background)
        tile = np.full((150, 150, 3), (30, 36, 48), dtype=np.uint8)
        rsz = cv2.resize(rgba, (124, 124), interpolation=cv2.INTER_AREA)
        a_f = (rsz[..., 3:4].astype(np.float32) / 255.0)
        tile[22:146, 13:137] = np.clip(
            rsz[..., :3].astype(np.float32) * a_f + tile[22:146, 13:137].astype(np.float32) * (1.0 - a_f),
            0, 255,
        ).astype(np.uint8)
        cv2.rectangle(tile, (0, 0), (149, 149), (75, 86, 108), 1)
        cv2.putText(
            tile, f"{bname} n={len(items)}", (5, 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (115, 240, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            tile, f"#{hx['instance_id']} ~{med_dim:.0f}mm", (5, 145),
            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (235, 245, 255), 1, cv2.LINE_AA,
        )
        hero_grid_cards.append((bname, tile))

    # Arrange 37 hero RGBA cards in 5x8 layout (Rows 1..4 x 8 cols + DT1..DT5)
    card_map = dict(hero_grid_cards)
    blank = np.full((150, 150, 3), (18, 22, 30), dtype=np.uint8)
    grid_rows = []
    for ri in range(4):
        grid_rows.append(np.hstack([card_map.get(f"R{ri + 1}C{ci + 1}", blank) for ci in range(8)]))
    grid_rows.append(np.hstack([card_map.get(f"DT{di + 1}", blank) for di in range(5)] + [blank] * 3))
    cv2.imwrite(
        str(args.out_dir / "hero_rgba_grid.jpg"),
        cv2.cvtColor(np.vstack(grid_rows), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 93],
    )

    # Save bundle JSON + NPZ
    bundle = {
        "video_path": nb["video_path"],
        "width": w_orig,
        "height": h_orig,
        "mask_hw": [mh, mw],
        "n_frames": n_frames,
        "fps": fps,
        "focal": focal,
        "cx": cx,
        "cy": cy,
        "k1": k1,
        "mm_per_colmap_unit": mm_per_col,
        "r_shelf_from_col": r_shelf_from_col.tolist(),
        "origin_col": origin_col.tolist(),
        "num_bins": len(bins_meta),
        "num_instances": len(all_kept_instances),
        "bins": bins_meta,
        "instances": all_kept_instances,
    }
    (args.out_dir / "shelf_bundle.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "shelf_bundle_arrays.npz",
        T_cam_shelf_mm=T_cam_shelf_mm,
        T_shelf_cam_mm=T_shelf_cam_mm,
        packed_masks=np.stack(used_packed_masks, axis=0) if used_packed_masks else np.zeros((0, 0), dtype=np.uint8),
    )

    # Print clean summary by size bucket
    small_n = sum(1 for x in all_kept_instances if bins_meta[x["bin_id"]]["median_max_dim_mm"] < 90.0)
    med_n = sum(1 for x in all_kept_instances if 90.0 <= bins_meta[x["bin_id"]]["median_max_dim_mm"] < 140.0)
    large_n = sum(1 for x in all_kept_instances if bins_meta[x["bin_id"]]["median_max_dim_mm"] >= 140.0)
    print(
        f"[ShelfExport] DONE: {len(bins_meta)} bins, {len(all_kept_instances)} tracked snack instances "
        f"(Small <90mm: {small_n}, Medium 90-140mm: {med_n}, Large >=140mm: {large_n}), "
        f"{len(used_packed_masks)} unique SAM 3 masks -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

