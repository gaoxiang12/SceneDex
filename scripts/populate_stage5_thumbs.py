#!/usr/bin/env python3
"""Populate crisp RGB thumbnails in `stage5_dir/scene_map/assets/thumbs/` for every object & fixture."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.schema import SceneMap


def main() -> None:
    parser = argparse.ArgumentParser(description="Populate thumbnails for all Stage 5 SceneMap objects.")
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--stage4-dir", type=Path, required=True)
    parser.add_argument("--stage5-dir", type=Path, required=True)
    parser.add_argument("--stage3-thumbs", type=Path, default=None)
    args = parser.parse_args()

    map_dir = args.stage5_dir / "scene_map"
    thumbs_dir = map_dir / "assets" / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    smap = SceneMap.load(map_dir)

    s3_thumbs = args.stage3_thumbs or (args.stage4_dir / "stage3_qwen4" / "thumbs")
    missing = []
    copied = 0
    for obj in smap.objects:
        dst = thumbs_dir / f"{obj.instance_id}.jpg"
        if dst.is_file():
            continue
        src = s3_thumbs / f"{obj.instance_id}.jpg"
        if src.is_file():
            shutil.copy2(src, dst)
            copied += 1
        else:
            missing.append(obj)

    cropped = 0
    if missing:
        ds = ARKitScenesDataset(args.scene_dir, rgb_stream="vga_wide", prefer_highres_depth=False, max_pose_time_diff_s=0.15)
        idxs = np.linspace(0, len(ds) - 1, min(140, len(ds)), dtype=int)
        frames = [ds[int(i)] for i in idxs]

        for obj in missing:
            corners = obj.obb.corners()
            ctr = obj.obb.center_array()
            best_score = -1.0
            best_crop = None

            for f in frames:
                T_cw = np.linalg.inv(f.pose_c2w)
                R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
                c_cam = R_cw @ ctr + t_cw
                if c_cam[2] < 0.45 or c_cam[2] > 6.5:
                    continue
                pts_c = corners @ R_cw.T + t_cw[None, :]
                if np.sum(pts_c[:, 2] > 0.25) < 4:
                    continue
                K = f.intrinsics.matrix()
                valid = pts_c[pts_c[:, 2] > 0.25]
                uv = (valid @ K.T)[:, :2] / valid[:, 2:3]
                W, H = f.intrinsics.width, f.intrinsics.height
                x0 = max(0, int(np.floor(uv[:, 0].min())))
                y0 = max(0, int(np.floor(uv[:, 1].min())))
                x1 = min(W, int(np.ceil(uv[:, 0].max())))
                y1 = min(H, int(np.ceil(uv[:, 1].max())))
                bw, bh = x1 - x0, y1 - y0
                if bw < 28 or bh < 28:
                    continue
                area = bw * bh
                in_bounds = float(np.mean((uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)))
                score = in_bounds * min(area, int(0.45 * W * H)) / max(0.8, float(c_cam[2]))
                if score > best_score:
                    best_score = score
                    pad_x, pad_y = int(0.12 * bw), int(0.12 * bh)
                    best_crop = (f.rgb_path, max(0, x0 - pad_x), max(0, y0 - pad_y), min(W, x1 + pad_x), min(H, y1 + pad_y))

            if best_crop is not None:
                rgb_p, rx0, ry0, rx1, ry1 = best_crop
                im = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR)
                if im is not None and rx1 > rx0 + 10 and ry1 > ry0 + 10:
                    crop = im[ry0:ry1, rx0:rx1]
                    cv2.imwrite(str(thumbs_dir / f"{obj.instance_id}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    cropped += 1

    print(
        f"[populate_stage5_thumbs] {smap.scene_id}: copied={copied}, cropped={cropped}, "
        f"total_thumbs={len(list(thumbs_dir.glob('*.jpg')))}/{len(smap.objects)}",
        flush=True,
    )


if __name__ == "__main__":
    main()

