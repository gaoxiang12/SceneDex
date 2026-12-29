#!/usr/bin/env python3
"""Principled 5-gate automated QA verifier for Stage 4 reconstructed & localized 3D objects.

Gates (no hardcoded IDs — purely geometric, visual-semantic, and multi-view consistency):
  1. SigLIP 2 Visual-Semantic Reality Gate (rejects blank walls, doorways, reflections, shadows)
  2. Observation Resolution Gate (rejects tiny/pixelated far-away blobs unsuited for 3D gen)
  3. Multi-View Reprojection IoU Gate (rejects poorly aligned 3D poses/shapes)
  4. 3D Spatial Anchoring & Geometry Sanity Gate (rejects through-wall drift & thin strips/stretched artifacts)
  5. 3D Cross-Object Duplicate / Containment NMS Gate (removes redundant overlapping fragments)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoModel, AutoProcessor

NEG_PROMPTS = [
    "a blank empty wall",
    "a plain white wall or plaster surface",
    "a doorway or wooden door frame",
    "an empty floor or wooden floorboards",
    "a blurry glass reflection or shadow",
    "empty kitchen backsplash tiles",
]

FLAT_ALLOWED_CATEGORIES = {
    "tv", "painting", "clock", "stove", "mirror", "book", "radiator", "oven", "cabinet",
}


def _aabb_overlap_ratio(c1: np.ndarray, e1: np.ndarray, c2: np.ndarray, e2: np.ndarray) -> float:
    lo1, hi1 = c1 - 0.5 * e1, c1 + 0.5 * e1
    lo2, hi2 = c2 - 0.5 * e2, c2 + 0.5 * e2
    inter = np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2))
    v_inter = float(np.prod(inter))
    if v_inter <= 1e-9:
        return 0.0
    v_min = float(min(np.prod(np.maximum(e1, 1e-4)), np.prod(np.maximum(e2, 1e-4))))
    return v_inter / max(v_min, 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-gate QA verification for Stage 4 3D objects.")
    parser.add_argument("--stage2-map", type=Path, default=Path("result/stage2_42446540_vga"))
    parser.add_argument("--stage4-dir", type=Path, default=Path("result/stage4_42446540"))
    parser.add_argument("--siglip-dir", type=Path, default=Path("playground/Pretrained/siglip2-so400m-patch16-naflex"))
    parser.add_argument("--min-siglip-margin", type=float, default=1.2)
    parser.add_argument("--min-siglip-pos", type=float, default=0.015)
    parser.add_argument("--min-area-px", type=int, default=2200)
    parser.add_argument("--min-bbox-side-px", type=int, default=36)
    parser.add_argument("--min-iou", type=float, default=0.52)
    parser.add_argument("--min-iou-large", type=float, default=0.40)
    parser.add_argument("--max-drift-m", type=float, default=0.25)
    parser.add_argument("--max-drift-frac", type=float, default=0.24)
    parser.add_argument("--max-height-stretch", type=float, default=2.6)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(str(args.siglip_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(args.siglip_dir), local_files_only=True, dtype=torch.bfloat16).to(device).eval()

    sg = {
        o["instance_id"]: o
        for o in json.loads((args.stage2_map / "scene_graph.json").read_text())["objects"]
    }
    loc_root = args.stage4_dir / "localized"
    in_root = args.stage4_dir / "inputs"

    evaluated: list[dict] = []
    for p in sorted(loc_root.glob("*/pose_result.json")):
        d = json.loads(p.read_text())
        iid = d["instance_id"]
        if iid not in sg:
            continue
        s2 = sg[iid]
        cat = (d.get("category") or s2["profile"]["category"]).strip()
        cat_l = cat.lower()
        iou = float(d.get("final_multiview_mask_iou", 0.0))
        exts = [float(x) for x in d.get("extents_m", [0.0, 0.0, 0.0])]
        exts_sorted = sorted(exts)
        s2_ext = np.asarray(s2["obb"]["extent"], dtype=np.float64)
        s2_max = float(np.max(s2_ext))
        t_s4 = np.asarray(d["T_world_obj_m"], dtype=np.float64)[:3, 3]
        t_s2 = np.asarray(s2["obb"]["center"], dtype=np.float64)
        dt = float(np.linalg.norm(t_s4 - t_s2))

        bundle = json.loads((in_root / iid / "views_bundle.json").read_text())
        v0 = bundle["views"][0]
        x0, y0, x1, y1 = v0["xyxy"]
        bw, bh = int(x1 - x0), int(y1 - y0)
        area = int(v0["area"])
        rgb = cv2.cvtColor(cv2.imread(v0["rgb_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        pad_w, pad_h = int(max(16, bw) * 0.72), int(max(16, bh) * 0.72)
        rx0, ry0 = max(0, int(cx - pad_w)), max(0, int(cy - pad_h))
        rx1, ry1 = min(W, int(cx + pad_w)), min(H, int(cy + pad_h))
        ctx_img = Image.fromarray(rgb[ry0:ry1, rx0:rx1])

        texts = [f"a photo of a {cat}", f"an indoor {cat}"] + NEG_PROMPTS
        with torch.inference_mode():
            inp = proc(text=texts, images=[ctx_img], padding="max_length", max_length=64, return_tensors="pt").to(device)
            logits = model(**inp).logits_per_image[0].float()
            probs = torch.sigmoid(logits).cpu().numpy()
        pos_prob = float(max(probs[0], probs[1]))
        neg_prob = float(probs[2:].max())
        margin = float(max(logits[0].item(), logits[1].item()) - logits[2:].max().item())

        reasons: list[str] = []

        # Gate 1: SigLIP 2 Semantic Reality
        if margin < args.min_siglip_margin:
            reasons.append(f"semantic_margin({margin:+.2f}<{args.min_siglip_margin})")
        if pos_prob < args.min_siglip_pos and iou < 0.85:
            reasons.append(f"low_semantic_prob({pos_prob:.3f})")

        # Gate 2: Minimum Observation Resolution
        if area < args.min_area_px or min(bw, bh) < args.min_bbox_side_px:
            reasons.append(f"low_res(area={area},box={bw}x{bh})")

        # Gate 3: Multi-View 2D Reprojection Quality
        iou_req = args.min_iou_large if s2_max >= 1.5 else args.min_iou
        if iou < iou_req:
            reasons.append(f"low_mv_iou({iou:.3f}<{iou_req:.2f})")

        # Gate 4: 3D Spatial Anchoring & Geometry Sanity
        max_dt_allowed = max(args.max_drift_m, args.max_drift_frac * s2_max)
        if dt > max_dt_allowed:
            reasons.append(f"3d_drift({dt:.2f}m>{max_dt_allowed:.2f}m)")
        if (
            cat_l not in FLAT_ALLOWED_CATEGORIES
            and exts_sorted[0] < 0.035
            and (exts_sorted[2] / max(exts_sorted[0], 1e-4)) > 12.0
        ):
            reasons.append(f"thin_strip({exts_sorted[0]:.3f}m)")
        # Reject absurd height stretch relative to Stage 2 OBB (except transparent glass tables where LiDAR pierces top!)
        if cat_l not in {"coffee table", "table", "glass table"} and exts[1] > args.max_height_stretch * max(float(s2_ext[2]), 0.12):
            reasons.append(f"height_stretch({exts[1]:.2f}m vs s2_z={s2_ext[2]:.2f}m)")

        evaluated.append(
            {
                "instance_id": iid,
                "category": cat,
                "passed": len(reasons) == 0,
                "reject_reasons": reasons,
                "mv_iou": round(iou, 4),
                "siglip_margin": round(margin, 2),
                "siglip_pos_prob": round(pos_prob, 3),
                "siglip_neg_prob": round(neg_prob, 3),
                "area_px": area,
                "box_wh": [bw, bh],
                "dt_from_s2_m": round(dt, 3),
                "extents_m": [round(x, 3) for x in exts],
                "center_w_m": t_s4.tolist(),
                "s2_extents_m": [round(float(x), 3) for x in s2_ext],
                "quality_score": round(iou + 0.03 * min(margin, 12.0) - 0.5 * dt, 4),
            }
        )

    # Gate 5: 3D Cross-Object Duplicate / Containment NMS among passed objects
    passed_list = [r for r in evaluated if r["passed"]]
    passed_list.sort(key=lambda r: -r["quality_score"])
    kept_boxes: list[dict] = []
    for r in passed_list:
        c1 = np.asarray(r["center_w_m"], dtype=np.float64)
        e1 = np.asarray(r["extents_m"], dtype=np.float64)
        dup_of = None
        for prev in kept_boxes:
            c2 = np.asarray(prev["center_w_m"], dtype=np.float64)
            e2 = np.asarray(prev["extents_m"], dtype=np.float64)
            ov = _aabb_overlap_ratio(c1, e1, c2, e2)
            same_cat = r["category"].lower() == prev["category"].lower()
            # Reject same-category heavy overlap OR small noisy object swallowed >=70% inside a bigger object
            if (same_cat and ov > 0.45) or (ov > 0.72 and np.prod(e1) < 0.5 * np.prod(e2)):
                dup_of = f"{prev['instance_id']}(ov={ov:.2f})"
                break
        if dup_of is not None:
            r["passed"] = False
            r["reject_reasons"].append(f"3d_duplicate_of_{dup_of}")
        else:
            kept_boxes.append(r)

    accepted = [r for r in evaluated if r["passed"]]
    rejected = [r for r in evaluated if not r["passed"]]
    accepted.sort(key=lambda r: r["instance_id"])
    rejected.sort(key=lambda r: r["instance_id"])

    report = {
        "total_candidates": len(evaluated),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted_ids": [r["instance_id"] for r in accepted],
        "accepted": accepted,
        "rejected": rejected,
    }
    out_json = args.stage4_dir / "qa_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"=== STAGE 4 QA VERIFICATION: {len(accepted)} ACCEPTED / {len(rejected)} REJECTED (of {len(evaluated)}) ===")
    print("--- ACCEPTED ---")
    for r in accepted:
        print(
            f"  [PASS] {r['instance_id']:24s} IoU={r['mv_iou']:.3f} margin={r['siglip_margin']:+5.1f} "
            f"pos={r['siglip_pos_prob']:.2f} dt={r['dt_from_s2_m']:.2f}m ext={r['extents_m']}"
        )
    print("--- REJECTED ---")
    for r in rejected:
        print(
            f"  [DROP] {r['instance_id']:24s} IoU={r['mv_iou']:.3f} margin={r['siglip_margin']:+5.1f} "
            f"dt={r['dt_from_s2_m']:.2f}m reasons={', '.join(r['reject_reasons'])}"
        )


if __name__ == "__main__":
    main()
