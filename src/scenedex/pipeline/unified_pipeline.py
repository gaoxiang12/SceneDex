"""Unified Single High-Quality SceneDex Pipeline (ARKitScenes / TUM RGB-D / Phone Video).

There is ONLY ONE reconstruction pipeline for every input source — zero `fast` shortcut mode and
zero holey TSDF background meshes:
  - Stage 1 (Input Adapter only):
      * `arkitscenes` / `tum_rgbd`: Load hardware RGB-D frames + poses -> `BaseRGBDDataset` + fused PCD.
      * `phone_video`: ffmpeg orientation normalization + DA3-LARGE-1.1 depth/poses + gravity/metric
        alignment -> `PhoneRGBDDataset(BaseRGBDDataset)` + fused PCD (NO TSDF surface mesh).
  - Stage 2 (Unified): SAM 3 + DINOv3 multi-view open-vocabulary 3D instance clustering.
  - Stage 4 (Unified): Multi-view bundle extraction -> Hunyuan3D-2.1 360° watertight meshes ->
      Metric6D 6DoF pose & metric calibration -> SigLIP 2 5-gate automated QA -> per-object native-res
      HD projective UV texture baking.
  - Stage 3 (Unified): Qwen-VL (local or vLLM/SGLang API) multi-view fine-grained bilingual profiling
      with full-frame context + close-ups + 3D dimensions + spatial neighbors.
  - Stage 5 (Unified): SpatialLM 1.1 parametric architectural shell (closed floor, walls, doors,
      windows) + built-in elevations + ground polylines + portable HD multi-view real photos +
      unified `scene_stage5_complete.glb` + 2D CAD floorplan blueprint + 4-view 3D overview.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gc
import pickle
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch
import trimesh

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.datasets.base import BaseRGBDDataset
from scenedex.datasets.tum_rgbd import TUMRGBDDataset
from scenedex.pipeline.phone_video_pipeline import (
    normalize_video_and_extract_keyframes,
    prompts_for_scene_type,
    reconstruct_da3_rgbd_dataset,
)
from scenedex.pipeline.spatiallm_runner import fuse_dataset_pointcloud
from scenedex.pipeline.stage2_runner import run_stage2_pipeline
from scenedex.pipeline.stage3_profiler import (
    OpenAIVLMObjectProfiler,
    QwenVLObjectProfiler,
    apply_profile_update,
    build_object_visual_prompt_images,
    compute_spatial_neighbors,
)
from scenedex.pipeline.stage4_pipeline import run_stage4_pipeline
from scenedex.pipeline.stage5_structure import run_stage5_pipeline
from scenedex.schema import SceneMap

ProgressCallback = Callable[[str, int, str], None]


@dataclass
class UnifiedPipelineConfig:
    """Single canonical configuration for ALL SceneDex inputs (ARKitScenes, TUM RGB-D, Phone Video)."""

    scene_id: str
    title: str = ""
    input_type: str = "phone_video"  # phone_video | arkitscenes | tum_rgbd
    scene_type: str = "indoor"  # indoor | tabletop | retail
    extra_prompts: tuple[str, ...] = ()
    device: str = "cuda"

    # Stage 1 parameters
    rgb_stream: str = "vga_wide"
    max_keyframes: int = 48
    da3_process_res: int = 504
    da3_weights: Path = Path("playground/Pretrained/DA3-LARGE-1.1")
    da3_repo: Path = Path("playground/repos/depth-anything-3")

    # Stage 2 parameters
    sam3_weights: Path = Path("playground/Pretrained/sam3")
    dinov3_weights: Path = Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m")
    sam3_score_thresh: float = 0.30
    min_views: int = 2
    geo_radius: float = 0.075

    # Stage 4 parameters (identical quality standard across ARKit and Phone)
    hunyuan_model_dir: Path = Path("playground/Pretrained/Hunyuan3D-2.1")
    siglip_dir: Path = Path("playground/Pretrained/siglip2-so400m-patch16-naflex")
    threept_python: str = ""
    max_stage4_objects: int | None = None  # None = ALL eligible objects (same as ARKit)
    hunyuan_steps: int = 28
    hunyuan_octree_res: int = 256
    hunyuan_target_faces: int = 25000
    metric6d_max_views: int = 7
    qa_min_iou: float = 0.48
    qa_min_iou_large: float = 0.38
    qa_min_siglip_margin: float = 1.2
    bake_hd_uv: bool = True
    hd_uv_max_views: int = 6
    hd_uv_tile_size: int = 448

    # Stage 3 VLM parameters
    vlm_model_dir: Path = Path("playground/Pretrained/Qwen3.5-9B")
    vlm_api_base: str = ""
    vlm_api_model: str = ""
    skip_vlm: bool = False

    # Stage 5 parameters
    spatiallm_dir: Path = Path("playground/Pretrained/SpatialLM1.1-Llama-1B")
    force_spatiallm: bool = False


def _run_stage3_profiling(
    stage4_map: SceneMap,
    stage4_dir: Path,
    cfg: UnifiedPipelineConfig,
    progress_cb: ProgressCallback | None = None,
) -> tuple[int, str]:
    """Run unified Stage 3 Qwen-VL semantic profiling on all QA-verified Stage 4 objects."""
    stage4_map_dir = stage4_dir / "scene_map"
    in_root = stage4_dir / "inputs"
    thumbs_dir = stage4_map_dir / "assets" / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    if cfg.skip_vlm or not stage4_map.objects:
        return 0, "skipped"

    if cfg.vlm_api_base:
        model_tag = cfg.vlm_api_model or "Qwen4-API"
        profiler: OpenAIVLMObjectProfiler | QwenVLObjectProfiler = OpenAIVLMObjectProfiler(
            cfg.vlm_api_base,
            model_tag,
            reasoning_effort="off",
        )
    else:
        if not cfg.vlm_model_dir.is_dir():
            return 0, "unavailable"
        model_tag = cfg.vlm_model_dir.name
        profiler = QwenVLObjectProfiler(cfg.vlm_model_dir, device=cfg.device)

    targets = list(stage4_map.objects)
    n_ok = 0

    def _profile_one(obj) -> bool:
        bundle_p = in_root / obj.instance_id / "views_bundle.json"
        if bundle_p.is_file():
            imgs = build_object_visual_prompt_images(bundle_p, max_crops=2, crop_target_size=512)
        else:
            imgs = []
        if not imgs:
            return False
        # Save crisp close-up thumbnail (prefer rank-0 close-up over context view)
        thumb_dst = thumbs_dir / f"{obj.instance_id}.jpg"
        try:
            (imgs[1] if len(imgs) >= 2 else imgs[0]).convert("RGB").save(thumb_dst, format="JPEG", quality=93)
        except Exception:
            pass
        hints = compute_spatial_neighbors(stage4_map, obj)
        parsed, _raw = profiler.profile_object(obj, imgs, hints, max_new_tokens=512)
        if parsed:
            apply_profile_update(obj, parsed, model_tag)
            return True
        return False

    try:
        if isinstance(profiler, OpenAIVLMObjectProfiler) and len(targets) > 1:
            done_cnt = 0
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = {pool.submit(_profile_one, obj): obj for obj in targets}
                for fut in as_completed(futs):
                    obj = futs[fut]
                    done_cnt += 1
                    try:
                        if fut.result():
                            n_ok += 1
                    except Exception as exc:
                        print(f"[stage3] Warning: profiling {obj.instance_id} failed: {exc}", flush=True)
                    if progress_cb is not None:
                        pct = 72 + int(15 * done_cnt / max(len(targets), 1))
                        zh = (obj.extra or {}).get("name_zh") or obj.profile.fine_grained_name
                        progress_cb("stage3_vlm", pct, f"Stage 3：Qwen 细粒度建档 ({done_cnt}/{len(targets)}): {zh}")
        else:
            for idx, obj in enumerate(targets):
                try:
                    if _profile_one(obj):
                        n_ok += 1
                except Exception as exc:
                    print(f"[stage3] Warning: profiling {obj.instance_id} failed: {exc}", flush=True)
                if progress_cb is not None:
                    pct = 72 + int(15 * (idx + 1) / max(len(targets), 1))
                    zh = (obj.extra or {}).get("name_zh") or obj.profile.fine_grained_name
                    progress_cb("stage3_vlm", pct, f"Stage 3：Qwen 细粒度建档 ({idx + 1}/{len(targets)}): {zh}")
    finally:
        del profiler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    stage4_map.metadata = dict(stage4_map.metadata or {})
    stage4_map.metadata["stage3_model"] = model_tag
    stage4_map.metadata["stage3_profiled_count"] = n_ok
    stage4_map.metadata["stage3_total_count"] = len(stage4_map.objects)
    stage4_map.save(stage4_map_dir)
    return n_ok, model_tag


def run_unified_pipeline(
    input_path: str | Path,
    out_stage5_dir: str | Path,
    cfg: UnifiedPipelineConfig,
    *,
    work_dir: str | Path | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute the single unified high-quality SceneDex pipeline (Stage 1 -> 2 -> 4 -> 3 -> 5)."""
    t_total = time.perf_counter()
    inp = Path(input_path).resolve()
    out_dir = Path(out_stage5_dir).resolve()
    wdir = Path(work_dir).resolve() if work_dir is not None else (out_dir / "_work")
    wdir.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, pct: int, msg: str) -> None:
        print(f"[unified_pipeline] [{pct:3d}%] ({stage}) {msg}", flush=True)
        if progress_cb is not None:
            progress_cb(stage, pct, msg)

    # ------------------------------------------------------------------
    # Stage 1: Input Adapter -> BaseRGBDDataset + Fused Room Point Cloud (NO TSDF!)
    # ------------------------------------------------------------------
    source_video: Path | None = None
    preview_grid: Path | None = None
    stage1_meta: dict[str, Any] = {}
    dataset: BaseRGBDDataset
    pcd_path = wdir / "room_rgbd_fused.ply"

    inp_type = cfg.input_type.strip().lower()
    if inp_type == "phone_video":
        _emit("stage1_video", 5, "Stage 1：正在规范化手机视频并抽取清晰关键帧...")
        source_video, kf_records, video_meta = normalize_video_and_extract_keyframes(
            inp,
            wdir,
            num_keyframes=cfg.max_keyframes,
        )
        preview_grid = wdir / "preview_grid.jpg"
        _emit(
            "stage1_da3",
            14,
            f"Stage 1：已抽取 {len(kf_records)} 帧清晰关键帧（{video_meta.get('duration_s', 0)}s），DA3-LARGE-1.1 正在估计深度与位姿...",
        )
        dataset, pts, cols, geom_info = reconstruct_da3_rgbd_dataset(
            kf_records,
            wdir,
            scene_id=cfg.scene_id,
            scene_type=cfg.scene_type,
            device=cfg.device,
            da3_process_res=cfg.da3_process_res,
            da3_weights=cfg.da3_weights,
            da3_repo=cfg.da3_repo,
        )
        pcd_path = Path(geom_info["room_pcd_path"])
        stage1_meta = {
            "source_type": "phone_video",
            "video_start_ts": 0.0,
            "video_duration_s": video_meta.get("duration_s", 0.0),
            "geometry_model": "DA3-LARGE-1.1 + SpatialLM1.1 + Hunyuan3D-2.1 + Metric6D + HD UV 贴图",
            "da3_geometry": geom_info,
        }
        cam_xyz = np.array([f.pose_c2w[:3, 3] for f in dataset.frames], dtype=np.float64)
        kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.0, 0.0, None, 1
    elif inp_type == "arkitscenes":
        _emit("stage1_arkit", 8, f"Stage 1：加载 ARKitScenes 场景 {inp.name} 并融合 RGB-D 稠密点云...")
        dataset = ARKitScenesDataset(
            inp,
            rgb_stream=cfg.rgb_stream,
            prefer_highres_depth=False,
            max_pose_time_diff_s=0.15,
        )
        if pcd_path.is_file():
            pc = trimesh.load(str(pcd_path), process=False)
            pts = np.asarray(pc.vertices, dtype=np.float32)
            cols = np.asarray(pc.colors, dtype=np.uint8)[:, :3]
        else:
            pts, cols = fuse_dataset_pointcloud(
                dataset,
                num_keyframes=180,
                voxel_size_m=0.02,
                depth_min_m=0.25,
                depth_max_m=4.5,
                min_confidence=2,
                pixel_stride=2,
                out_ply=pcd_path,
            )
        cam_idx = np.linspace(0, len(dataset) - 1, min(180, len(dataset)), dtype=int)
        cam_xyz = np.array([dataset[int(i)].pose_c2w[:3, 3] for i in cam_idx], dtype=np.float64)
        vid_start = (
            float(dataset[0].frame_id)
            if len(dataset) > 0 and dataset[0].frame_id.replace(".", "", 1).isdigit()
            else None
        )
        stage1_meta = {
            "source_type": "arkitscenes",
            "video_start_ts": vid_start,
            "geometry_model": "ARKit LiDAR + SpatialLM1.1 + Hunyuan3D-2.1 + Metric6D + HD UV 贴图",
        }
        kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.15, 10.0, cfg.max_keyframes, 5
    elif inp_type == "tum_rgbd":
        _emit("stage1_tum", 8, f"Stage 1：加载 TUM RGB-D 场景 {inp.name} 并融合稠密点云...")
        dataset = TUMRGBDDataset(inp)
        pts, cols = fuse_dataset_pointcloud(
            dataset,
            num_keyframes=160,
            voxel_size_m=0.02,
            depth_min_m=0.25,
            depth_max_m=4.5,
            min_confidence=0,
            pixel_stride=2,
            out_ply=pcd_path,
        )
        cam_idx = np.linspace(0, len(dataset) - 1, min(160, len(dataset)), dtype=int)
        cam_xyz = np.array([dataset[int(i)].pose_c2w[:3, 3] for i in cam_idx], dtype=np.float64)
        stage1_meta = {
            "source_type": "tum_rgbd",
            "geometry_model": "TUM RGB-D + SpatialLM1.1 + Hunyuan3D-2.1 + Metric6D + HD UV 贴图",
        }
        kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.15, 10.0, cfg.max_keyframes, 5
    else:
        raise ValueError(f"Unsupported input_type: {cfg.input_type!r}")

    # ------------------------------------------------------------------
    # Stage 2: Open-Vocabulary SAM 3 + DINOv3 Multi-View 3D Clustering
    # ------------------------------------------------------------------
    _emit("stage2_segment", 24, "Stage 2：正在运行 SAM 3 + DINOv3 开放词汇 3D 实例发现与聚类...")
    stage2_dir = wdir / "stage2"
    obs_cache_dir = wdir / "stage2_obs_cache"
    prompts = prompts_for_scene_type(cfg.scene_type, list(cfg.extra_prompts))
    stage2_map = run_stage2_pipeline(
        dataset=dataset,
        out_dir=stage2_dir,
        sam3_weights=cfg.sam3_weights,
        dinov3_weights=cfg.dinov3_weights,
        prompts=prompts,
        device=cfg.device,
        keyframe_min_trans_m=kf_min_trans,
        keyframe_min_rot_deg=kf_min_rot,
        max_keyframes=kf_max,
        sharpness_window=sharp_win,
        sam3_score_thresh=cfg.sam3_score_thresh,
        min_views=cfg.min_views,
        geo_radius=cfg.geo_radius,
        obs_cache_dir=obs_cache_dir,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    pkl_files = sorted(obs_cache_dir.glob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    observations = pickle.loads(pkl_files[0].read_bytes()).get("observations", []) if pkl_files else []

    # ------------------------------------------------------------------
    # Stage 4: Hunyuan3D-2.1 360° + Metric6D 6DoF + SigLIP 2 5-Gate QA + HD UV Baking
    # ------------------------------------------------------------------
    stage4_dir = wdir / "stage4"
    stage4_map, stage4_summary = run_stage4_pipeline(
        stage2_map=stage2_map,
        stage2_dir=stage2_dir,
        dataset=dataset,
        observations=observations,
        stage4_dir=stage4_dir,
        hunyuan_model_dir=cfg.hunyuan_model_dir,
        siglip_dir=cfg.siglip_dir,
        threept_python=cfg.threept_python or None,
        device=cfg.device,
        min_views=None,
        min_area_px=1200,
        max_objects=cfg.max_stage4_objects,
        hunyuan_steps=cfg.hunyuan_steps,
        hunyuan_octree_res=cfg.hunyuan_octree_res,
        hunyuan_target_faces=cfg.hunyuan_target_faces,
        metric6d_max_views=cfg.metric6d_max_views,
        qa_min_iou=cfg.qa_min_iou,
        qa_min_iou_large=cfg.qa_min_iou_large,
        qa_min_siglip_margin=cfg.qa_min_siglip_margin,
        bake_hd_uv=cfg.bake_hd_uv,
        hd_max_views=cfg.hd_uv_max_views,
        hd_tile_size=cfg.hd_uv_tile_size,
        progress_cb=_emit,
    )

    # ------------------------------------------------------------------
    # Stage 3: Qwen-VL Fine-Grained Multimodal Object Profiling
    # ------------------------------------------------------------------
    _emit(
        "stage3_vlm",
        72,
        f"Stage 3：QA 验收通过 {len(stage4_map.objects)} 个 3D 精模，正在运行 Qwen 多模态细粒度建档...",
    )
    vlm_count, vlm_tag = _run_stage3_profiling(stage4_map, stage4_dir, cfg, progress_cb=_emit)

    # ------------------------------------------------------------------
    # Stage 5: SpatialLM Architectural Shell + Built-In Elevations + Unified HD GLB + Blueprint
    # ------------------------------------------------------------------
    extra_meta = {
        **stage1_meta,
        "title": cfg.title or cfg.scene_id,
        "pipeline_version": "unified_v2_no_tsdf_hd",
        "stage3_model": vlm_tag,
        "stage3_profiled_count": vlm_count,
        "stage3_total_count": len(stage4_map.objects),
        "stage4_summary": stage4_summary,
    }
    stage5_report = run_stage5_pipeline(
        stage2_map_path=stage2_dir / "scene_graph.json",
        stage4_map_dir=stage4_dir / "scene_map",
        pts=pts,
        cols=cols,
        cam_xyz=cam_xyz,
        out_dir=out_dir,
        spatiallm_dir=cfg.spatiallm_dir,
        scene_type=cfg.scene_type,
        stage4_inputs_dir=stage4_dir / "inputs",
        source_video=source_video,
        preview_grid=preview_grid,
        fused_ply_path=pcd_path,
        extra_metadata=extra_meta,
        force_spatiallm=cfg.force_spatiallm,
        progress_cb=_emit,
    )

    elapsed_s = round(time.perf_counter() - t_total, 2)
    _emit(
        "done",
        100,
        f"统一精细建图完成！共 {stage5_report['total_unified_objects']} 个 3D 物体"
        f"（{stage5_report['hd_uv_objects']} 个高清 UV 精模，{len(stage5_report['walls'])} 面建筑墙体，耗时 {elapsed_s:.1f}s）",
    )
    return {
        "scene_id": cfg.scene_id,
        "out_dir": str(out_dir),
        "input_type": cfg.input_type,
        "scene_type": cfg.scene_type,
        "num_objects": stage5_report["total_unified_objects"],
        "stage4": stage4_summary,
        "vlm_profiled": vlm_count,
        "vlm_model": vlm_tag,
        "stage5": stage5_report,
        "elapsed_s": elapsed_s,
    }
