#!/usr/bin/env python3
"""Multi-GPU shard worker for Stage 2 SAM 3 + DINOv3 open-vocabulary 2D->3D observation extraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np

from scenedex.datasets.base import CameraIntrinsics, RGBDFrame
from scenedex.geometry.transforms import compute_sharpness
from scenedex.pipeline.dinov3_encoder import DINOv3Encoder
from scenedex.pipeline.instance_clustering import Observation3D, lift_detection_to_3d
from scenedex.pipeline.sam3_segmenter import SAM3Segmenter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-pkl", type=Path, required=True)
    parser.add_argument("--sam3-weights", type=Path, required=True)
    parser.add_argument("--dinov3-weights", type=Path, required=True)
    parser.add_argument("--score-thresh", type=float, default=0.30)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    prompts: list[str] = list(data["prompts"])
    all_items: list[dict] = list(data["frames"])
    shard_items = [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    print(
        f"[stage2 shard {args.shard_idx}/{args.num_shards}] Processing {len(shard_items)} / {len(all_items)} keyframes...",
        flush=True,
    )
    if not shard_items:
        args.out_pkl.parent.mkdir(parents=True, exist_ok=True)
        args.out_pkl.write_bytes(pickle.dumps({"total_2d": 0, "observations": []}))
        return 0

    segmenter = SAM3Segmenter(
        weights_dir=args.sam3_weights,
        device=args.device,
        score_threshold=args.score_thresh,
    )
    encoder = DINOv3Encoder(
        weights_dir=args.dinov3_weights,
        device=args.device,
    )

    observations: list[Observation3D] = []
    total_2d = 0
    obs_counter = 0

    for step_i, it in enumerate(shard_items):
        intr_d = it["intrinsics"]
        frame = RGBDFrame(
            frame_id=str(it["frame_id"]),
            timestamp=float(it["timestamp"]),
            rgb_path=Path(it["rgb_path"]),
            depth_path=Path(it["depth_path"]) if it.get("depth_path") else None,
            intrinsics=CameraIntrinsics(
                width=int(intr_d["width"]),
                height=int(intr_d["height"]),
                fx=float(intr_d["fx"]),
                fy=float(intr_d["fy"]),
                cx=float(intr_d["cx"]),
                cy=float(intr_d["cy"]),
            ),
            pose_c2w=np.asarray(it["pose_c2w"], dtype=np.float64),
            depth_scale=float(it.get("depth_scale", 1000.0)),
            confidence_path=Path(it["confidence_path"]) if it.get("confidence_path") else None,
            is_highres_depth=bool(it.get("is_highres_depth", False)),
        )
        rgb = frame.load_rgb()
        depth_m = frame.load_depth_m(match_rgb_size=False, min_confidence=1)
        if depth_m is None:
            continue
        sharp = compute_sharpness(rgb)
        kf_idx = int(it["frame_idx"])

        dets = segmenter.segment_image(rgb, prompts=prompts, frame_idx=kf_idx, frame_id=frame.frame_id)
        total_2d += len(dets)
        if not dets:
            continue

        feats = encoder.encode_detections(rgb, dets)
        for det, feat in zip(dets, feats):
            obs = lift_detection_to_3d(
                obs_id=obs_counter,
                det=det,
                dino_feat=feat,
                frame=frame,
                rgb_u8=rgb,
                depth_m=depth_m,
                sharpness=sharp,
            )
            if obs is not None:
                observations.append(obs)
                obs_counter += 1

        if (step_i + 1) % 10 == 0 or (step_i + 1) == len(shard_items):
            print(
                f"[stage2 shard {args.shard_idx}] {step_i + 1}/{len(shard_items)} kf: "
                f"cum_obs={len(observations)} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    args.out_pkl.parent.mkdir(parents=True, exist_ok=True)
    args.out_pkl.write_bytes(pickle.dumps({"total_2d": total_2d, "observations": observations}))
    print(
        f"[stage2 shard {args.shard_idx}] Done: {total_2d} 2D masks -> {len(observations)} 3D obs in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
