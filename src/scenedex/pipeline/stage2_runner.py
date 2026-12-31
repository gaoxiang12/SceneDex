"""Stage 2 end-to-end runner: SAM 3 multi-view segmentation + DINOv3 clustering + 3D model export."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from rich.console import Console
from rich.table import Table
import torch
import trimesh

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.datasets.base import BaseRGBDDataset, RGBDFrame
from scenedex.geometry.transforms import compute_sharpness
from scenedex.pipeline.dinov3_encoder import DINOv3Encoder
from scenedex.pipeline.instance_clustering import (
    Observation3D,
    build_and_export_instances,
    cluster_observations_3d,
    lift_detection_to_3d,
)
from scenedex.pipeline.sam3_segmenter import DEFAULT_INDOOR_PROMPTS, SAM3Segmenter
from scenedex.schema import CameraPoseRecord, SceneMap

console = Console()


def resolve_visible_gpu_tokens(device: str = "cuda") -> list[str]:
    """Return physical GPU token strings visible to this process (respecting CUDA_VISIBLE_DEVICES)."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return []
    n_vis = int(torch.cuda.device_count())
    if n_vis <= 0:
        return []
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_vis:
        tokens = [t.strip() for t in env_vis.split(",") if t.strip()]
        if len(tokens) >= n_vis:
            return tokens[:n_vis]
    return [str(i) for i in range(n_vis)]


def _extract_observations_multigpu(
    dataset: BaseRGBDDataset,
    kf_indices: list[int],
    prompts: list[str],
    *,
    sam3_weights: str | Path,
    dinov3_weights: str | Path,
    sam3_score_thresh: float,
    gpu_tokens: list[str],
    shard_dir: Path,
) -> tuple[list[Observation3D], int]:
    """Shard SAM 3 + DINOv3 extraction across multiple GPUs in parallel subprocesses."""
    repo_root = Path(__file__).resolve().parents[3]
    shard_script = repo_root / "scripts" / "stage2_shard_obs.py"
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = shard_dir / "stage2_manifest.json"

    frame_entries = []
    for idx in kf_indices:
        f = dataset[idx]
        frame_entries.append(
            {
                "frame_idx": int(idx),
                "frame_id": str(f.frame_id),
                "timestamp": float(f.timestamp),
                "rgb_path": str(f.rgb_path.resolve()),
                "depth_path": str(f.depth_path.resolve()) if f.depth_path else None,
                "confidence_path": str(f.confidence_path.resolve()) if f.confidence_path else None,
                "depth_scale": float(f.depth_scale),
                "is_highres_depth": bool(f.is_highres_depth),
                "intrinsics": {
                    "width": int(f.intrinsics.width),
                    "height": int(f.intrinsics.height),
                    "fx": float(f.intrinsics.fx),
                    "fy": float(f.intrinsics.fy),
                    "cx": float(f.intrinsics.cx),
                    "cy": float(f.intrinsics.cy),
                },
                "pose_c2w": f.pose_c2w.tolist(),
            }
        )
    manifest_path.write_text(
        json.dumps({"prompts": list(prompts), "frames": frame_entries}, indent=2),
        encoding="utf-8",
    )

    num_shards = min(len(gpu_tokens), max(1, len(kf_indices) // 8))
    procs: list[tuple[int, subprocess.Popen[str], Path]] = []
    threads: list[threading.Thread] = []

    def _pipe_logs(proc: subprocess.Popen[str], prefix: str) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"[{prefix}] {line.rstrip()}", flush=True)

    for s_idx in range(num_shards):
        out_pkl = shard_dir / f"shard_{s_idx:02d}.pkl"
        cmd = [
            sys.executable,
            str(shard_script),
            "--manifest", str(manifest_path),
            "--out-pkl", str(out_pkl),
            "--sam3-weights", str(Path(sam3_weights).resolve()),
            "--dinov3-weights", str(Path(dinov3_weights).resolve()),
            "--score-thresh", str(sam3_score_thresh),
            "--shard-idx", str(s_idx),
            "--num-shards", str(num_shards),
            "--device", "cuda",
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_tokens[s_idx]
        env["PYTHONUNBUFFERED"] = "1"
        p = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        t = threading.Thread(target=_pipe_logs, args=(p, f"stage2_gpu{gpu_tokens[s_idx]}"), daemon=True)
        t.start()
        procs.append((s_idx, p, out_pkl))
        threads.append(t)

    rcs = [p.wait() for _, p, _ in procs]
    for t in threads:
        t.join(timeout=5.0)
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"Stage 2 multi-GPU extraction shard failed (rcs={rcs})")

    all_obs: list[Observation3D] = []
    total_2d = 0
    for _, _, pkl_p in procs:
        part = pickle.loads(pkl_p.read_bytes())
        total_2d += int(part.get("total_2d", 0))
        all_obs.extend(part.get("observations", []))

    all_obs.sort(key=lambda o: (o.frame_idx, -o.score))
    for new_id, ob in enumerate(all_obs):
        ob.obs_id = new_id
    shutil.rmtree(shard_dir, ignore_errors=True)
    return all_obs, total_2d


def run_stage2_pipeline(
    dataset: BaseRGBDDataset,
    out_dir: str | Path,
    *,
    sam3_weights: str | Path = "playground/Pretrained/sam3",
    dinov3_weights: str | Path = "playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m",
    prompts: tuple[str, ...] | list[str] = DEFAULT_INDOOR_PROMPTS,
    device: str = "cuda",
    keyframe_min_trans_m: float = 0.15,
    keyframe_min_rot_deg: float = 10.0,
    max_keyframes: int | None = None,
    sharpness_window: int = 5,
    sam3_score_thresh: float = 0.30,
    min_views: int = 2,
    geo_radius: float = 0.065,
    obs_cache_dir: str | Path | None = ".cache/stage2_obs",
    allow_multigpu: bool = True,
) -> SceneMap:
    """Execute Stage 2 multi-view open-vocabulary instance discovery, clustering, and 3D export."""
    t0 = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    geom_dir = out_path / "geometry"
    geom_dir.mkdir(parents=True, exist_ok=True)

    # 1. Select well-spaced keyframes, picking the sharpest frame in each local window
    raw_kf_indices = dataset.select_keyframe_indices(
        min_translation_m=keyframe_min_trans_m,
        min_rotation_deg=keyframe_min_rot_deg,
    )
    if max_keyframes is not None and len(raw_kf_indices) > max_keyframes:
        pick = np.linspace(0, len(raw_kf_indices) - 1, max_keyframes, dtype=int)
        raw_kf_indices = [raw_kf_indices[i] for i in pick]

    if sharpness_window > 1 and len(dataset) > len(raw_kf_indices):
        half = sharpness_window // 2
        kf_indices: list[int] = []
        used: set[int] = set()
        for idx in raw_kf_indices:
            lo = max(0, idx - half)
            hi = min(len(dataset), idx + half + 1)
            # Keep same RGB stream inside mixed wide+vga_wide windows so resolution differences
            # in Laplacian variance never swap an HD wide frame for an adjacent VGA frame.
            anchor_stream = (dataset[idx].metadata or {}).get("rgb_stream")
            cands = [k for k in range(lo, hi) if (dataset[k].metadata or {}).get("rgb_stream") == anchor_stream]
            if not cands:
                cands = list(range(lo, hi))
            best_i = max(cands, key=lambda k: compute_sharpness(dataset[k].load_rgb()))
            if best_i not in used:
                kf_indices.append(best_i)
                used.add(best_i)
        kf_indices.sort()
    else:
        kf_indices = raw_kf_indices

    keyframes: list[RGBDFrame] = [dataset[i] for i in kf_indices]
    frames_by_idx = {idx: dataset[idx] for idx in kf_indices}
    console.print(
        f"[bold cyan][Stage 2][/bold cyan] Scene `{dataset.scene_id}`: "
        f"selected {len(keyframes)} / {len(dataset)} keyframes, {len(prompts)} open-vocab prompts"
    )

    # 2 & 3. Load cached 3D observations if matching keyframes/prompts exist, else run SAM 3 + DINOv3
    stream_tag = getattr(dataset, "rgb_stream_name", "default")
    prompt_hash = hashlib.md5(",".join(prompts).encode("utf-8")).hexdigest()[:8]
    cache_file: Path | None = None
    if obs_cache_dir is not None:
        cache_dir = Path(obs_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / (
            f"{dataset.scene_id}_{stream_tag}_{len(kf_indices)}kf_"
            f"t{sam3_score_thresh:.2f}_{prompt_hash}.pkl"
        )

    observations: list[Observation3D] = []
    total_2d = 0
    if cache_file is not None and cache_file.exists():
        t_c = time.time()
        cached = pickle.loads(cache_file.read_bytes())
        if cached.get("kf_indices") == kf_indices:
            observations = cached["observations"]
            total_2d = int(cached["total_2d"])
            console.print(
                f"[bold green]Loaded {len(observations)} cached 3D observations "
                f"from {cache_file} in {time.time() - t_c:.2f}s[/bold green]"
            )

    if not observations:
        gpu_tokens = resolve_visible_gpu_tokens(device) if allow_multigpu else []
        t_seg = time.time()
        if len(gpu_tokens) > 1 and len(kf_indices) >= len(gpu_tokens) * 10:
            console.print(
                f"[bold cyan][Stage 2][/bold cyan] Sharding {len(kf_indices)} keyframes across "
                f"{len(gpu_tokens)} GPUs ({','.join(gpu_tokens)})..."
            )
            observations, total_2d = _extract_observations_multigpu(
                dataset,
                kf_indices,
                list(prompts),
                sam3_weights=sam3_weights,
                dinov3_weights=dinov3_weights,
                sam3_score_thresh=sam3_score_thresh,
                gpu_tokens=gpu_tokens,
                shard_dir=out_path / "_stage2_shards",
            )
        else:
            t_load = time.time()
            segmenter = SAM3Segmenter(
                weights_dir=sam3_weights,
                device=device,
                score_threshold=sam3_score_thresh,
            )
            encoder = DINOv3Encoder(
                weights_dir=dinov3_weights,
                device=device,
            )
            console.print(f"[green]Loaded SAM 3 + DINOv3 in {time.time() - t_load:.1f}s[/green]")

            obs_counter = 0
            for step_i, kf_idx in enumerate(kf_indices):
                frame = dataset[kf_idx]
                rgb = frame.load_rgb()
                depth_m = frame.load_depth_m(match_rgb_size=False, min_confidence=1)
                if depth_m is None:
                    continue
                sharp = compute_sharpness(rgb)

                dets = segmenter.segment_image(
                    rgb, prompts=prompts, frame_idx=kf_idx, frame_id=frame.frame_id
                )
                total_2d += len(dets)
                if not dets:
                    continue

                feats = encoder.encode_detections(rgb, dets)
                lifted_here = 0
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
                        lifted_here += 1

                if (step_i + 1) % 5 == 0 or (step_i + 1) == len(kf_indices):
                    console.print(
                        f"  Keyframe {step_i + 1:2d}/{len(kf_indices)} (id={frame.frame_id}): "
                        f"{len(dets)} 2D masks -> {lifted_here} 3D obs (cum={len(observations)})"
                    )

        console.print(
            f"[cyan]2D->3D lifting complete in {time.time() - t_seg:.1f}s: "
            f"{total_2d} 2D masks -> {len(observations)} valid 3D observations[/cyan]"
        )
        if cache_file is not None:
            cache_file.write_bytes(
                pickle.dumps({"kf_indices": kf_indices, "total_2d": total_2d, "observations": observations})
            )
            console.print(f"[dim]Cached 3D observations to {cache_file}[/dim]")

    # 4. Multi-view cross-frame 3D clustering + Visual Hull mask carving
    t_cl = time.time()
    clusters = cluster_observations_3d(
        observations,
        geo_radius=geo_radius,
        min_views=min_views,
        frames_by_idx=frames_by_idx,
    )
    console.print(
        f"[bold green]Clustered {len(observations)} multi-view observations into "
        f"{len(clusters)} unique 3D object instances in {time.time() - t_cl:.2f}s[/bold green]"
    )

    # 5. Copy / load global scene mesh for clean per-object submesh extraction
    room_mesh_rel: str | None = None
    scene_mesh: trimesh.Trimesh | None = None
    if dataset.gt_mesh_path and dataset.gt_mesh_path.exists():
        dst_mesh = geom_dir / "room_mesh.ply"
        if not dst_mesh.exists():
            shutil.copy2(dataset.gt_mesh_path, dst_mesh)
        room_mesh_rel = "geometry/room_mesh.ply"
        loaded = trimesh.load(str(dataset.gt_mesh_path), process=False)
        if isinstance(loaded, trimesh.Trimesh):
            scene_mesh = loaded

    # 6. Export per-instance & per-category 3D models (.ply + .glb), 3D OBBs, and multi-view crops
    t_exp = time.time()
    instances, category_exports = build_and_export_instances(
        clusters=clusters,
        frames_by_idx=frames_by_idx,
        out_dir=out_path,
        scene_mesh=scene_mesh,
    )
    console.print(
        f"[green]Exported {len(instances)} instance 3D models & "
        f"{len(category_exports)} category 3D collections in {time.time() - t_exp:.1f}s[/green]"
    )

    cameras = [
        CameraPoseRecord(
            frame_id=f.frame_id,
            timestamp=f.timestamp,
            pose_c2w=f.pose_c2w.tolist(),
            rgb_path=str(f.rgb_path),
        )
        for f in keyframes
    ]

    scene_map = SceneMap(
        scene_id=dataset.scene_id,
        dataset=dataset.dataset_name,
        room_mesh_path=room_mesh_rel,
        objects=instances,
        cameras=cameras,
        metadata={
            **dataset.summary(),
            "stage": "stage2_sam3_dinov3_clustering",
            "num_keyframes_used": len(keyframes),
            "num_2d_masks": total_2d,
            "num_3d_observations": len(observations),
            "num_clustered_instances": len(instances),
            "category_3d_exports": category_exports,
            "runtime_s": round(time.time() - t0, 2),
        },
    )
    out_json = scene_map.save(out_path)

    # 7. Print summary table
    tbl = Table(title=f"Stage 2 Clustered 3D Object Instances ({len(instances)} total)")
    tbl.add_column("#", justify="right", style="dim")
    tbl.add_column("Instance ID", style="bold cyan")
    tbl.add_column("Category", style="green")
    tbl.add_column("Views", justify="right")
    tbl.add_column("3D Pts", justify="right")
    tbl.add_column("Mesh Faces", justify="right")
    tbl.add_column("3D Size (L×W×H m)")
    tbl.add_column("3D Model")

    for i, obj in enumerate(instances):
        ex = obj.extra
        e = obj.obb.extent
        tbl.add_row(
            str(i + 1),
            obj.instance_id,
            obj.profile.category,
            str(ex.get("merged_views", len(obj.observed_frame_ids))),
            str(ex.get("num_points_3d", 0)),
            str(ex.get("num_mesh_faces", 0)),
            f"{e[0]:.2f}×{e[1]:.2f}×{e[2]:.2f}",
            obj.mesh_path or obj.pointcloud_path or "-",
        )
    console.print(tbl)

    cat_counts = Counter(o.profile.category for o in instances)
    console.print(
        "[bold]Category distribution:[/bold] "
        + ", ".join(f"{k}({v})" for k, v in cat_counts.most_common())
    )
    console.print(f"[bold green]Saved SceneMap to {out_json} (total {time.time() - t0:.1f}s)[/bold green]")
    return scene_map
