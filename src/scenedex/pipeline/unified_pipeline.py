"""Unified Linear Stage 1–6 High-Quality SceneDex Pipeline (ARKitScenes / Redwood / TUM / Replica / MuSHRoom / Phone Video).

There is ONLY ONE reconstruction pipeline for every input source — zero `fast` shortcut mode and
zero holey TSDF background meshes, strictly organized as linear Stage 1 -> 2 -> 3 -> 4 -> 5 -> 6:
  - Stage 1 (Geometry & Architectural Shell):
      * Load hardware RGB-D frames or DA3-LARGE-1.1 depth/poses -> fused dense PCD (`room_rgbd_fused.ply`).
      * Extract verified SpatialLM 1.1 architectural shell (floor, ceiling, walls, doors, windows).
  - Stage 2 (Instance Discovery & View Bundles):
      * SAM 3 + DINOv3 multi-view open-vocabulary 3D instance clustering -> `stage2_map`.
      * Extract per-instance multi-view crops & 2D masks (`views_bundle.json`) for early semantics.
  - Stage 3 (Pre-Stage-4 Qwen4 Semantics, Support Recall & Spatial Reasoning):
      * 3.1 Per-object mask-outlined Qwen4 identification: authoritative `category` override,
            background false-positive filtering (`is_valid_object`), and structured support relations
            (`supported_by_category` / `support_relation`).
      * 3.2 Triple-gated relation-guided targeted SAM 3 recall: recovers missing or severely partial
            supporting furniture beneath floating child objects (e.g. pillow -> armchair).
      * 3.3 Global room-level Qwen4 spatial reasoning: duplicate merges & wall-grounded amodal priors.
  - Stage 4 (3D Mesh Reconstruction, Metric6D Localization, QA & Appearance Baking):
      * Hybrid-A 360° watertight meshes (Hunyuan3D-Omni bbox/scaffold + TripoSG fallback) guided by
        Stage 3 authoritative categories & amodal priors -> Metric6D 6DoF calibration ->
        SigLIP 2 5-gate QA -> shared prototype instancing & appearance baking.
  - Stage 5 (Scene Assembly, Built-In Architectural Fixtures & Asset Valuation):
      * Assemble walls, built-in cabinetry, ground polylines, GLB, CAD blueprint & 4-view overview.
      * Run 3D-grounded Qwen4 asset valuation on all surviving scene objects.
  - Stage 6 (Scene-Wide 3D Quality Inspection):
      * Shares the warm Stage 5 Qwen4 server for Stage 6a blind self-recognition structural QC and
        Stage 6b exact 3D solid-voxel overlap detection & resolution, rebuilding synced outputs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
import gc
import json
import os
import pickle
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch
import trimesh

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.datasets.base import BaseRGBDDataset
from scenedex.datasets.mushroom import MuSHRoomDataset
from scenedex.datasets.redwood import RedwoodDataset
from scenedex.datasets.replica import ReplicaDataset
from scenedex.datasets.tum_rgbd import TUMRGBDDataset
from scenedex.pipeline.phone_video_pipeline import (
    normalize_video_and_extract_keyframes,
    prepare_image_dir_keyframes,
    prompts_for_scene_type,
    reconstruct_da3_rgbd_dataset,
)
from scenedex.pipeline.spatiallm_runner import fuse_dataset_pointcloud
from scenedex.pipeline.spatial_reasoner import SpatialReasoningResult, run_stage3a_spatial_reasoning
from scenedex.pipeline.stage2_runner import resolve_visible_gpu_tokens, run_stage2_pipeline
from scenedex.pipeline.stage3_5_valuation import (
    OpenAIVLMObjectValuator,
    build_scene_context_line,
    collect_valuation_images,
    is_architectural_fixture,
    make_fixture_price_estimate,
    render_valuation_html,
    summarize_scene_valuation,
)
from scenedex.pipeline.stage3_profiler import (
    DEFAULT_QWEN4_MODEL_DIR,
    DEFAULT_QWEN4_MODEL_NAME,
    LocalQwen4Server,
    OpenAIVLMObjectProfiler,
    QwenVLObjectProfiler,
    apply_profile_update,
    build_object_visual_prompt_images,
    compute_spatial_neighbors,
    discover_qwen4_vllm_bin,
)
from scenedex.pipeline.stage4_pipeline import extract_stage4_bundles, run_stage4_pipeline
from scenedex.pipeline.stage5_structure import (
    ArchitecturalShell,
    extract_architectural_shell,
    run_stage5_pipeline,
)
from scenedex.pipeline.stage6_qc import Stage6QCConfig, run_stage6_qc
from scenedex.pipeline.support_recall import (
    detect_missing_support_tickets,
    execute_targeted_support_recall,
)
from scenedex.schema import SceneMap

ProgressCallback = Callable[[str, int, str], None]


@dataclass
class UnifiedPipelineConfig:
    """Single canonical configuration for ALL SceneDex inputs (ARKitScenes, TUM RGB-D, Phone Video)."""

    scene_id: str
    title: str = ""
    input_type: str = "phone_video"  # phone_video | image_dir | arkitscenes | mushroom | redwood | replica | tum_rgbd
    scene_type: str = "indoor"  # indoor | tabletop | retail
    extra_prompts: tuple[str, ...] = ()
    device: str = "cuda"

    # Stage 1 parameters (unlimited adaptive keyframes + overlapping submap DA3 + loop closure)
    rgb_stream: str | None = None
    max_keyframes: int | None = None  # None = adaptive unlimited (scales with video length)
    keyframe_fps: float = 1.2
    da3_submap_size: int = 56
    da3_submap_overlap: int = 14
    enable_loop_closure: bool = True
    da3_process_res: int = 504
    da3_weights: Path = Path("playground/Pretrained/DA3-LARGE-1.1")
    da3_repo: Path = Path("playground/repos/depth-anything-3")

    # Stage 2 parameters
    sam3_weights: Path = Path("playground/Pretrained/sam3")
    dinov3_weights: Path = Path("playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m")
    sam3_score_thresh: float = 0.30
    min_views: int = 2
    geo_radius: float = 0.075
    allow_multigpu: bool = True

    # Stage 4 parameters (identical quality standard across ARKit and Phone; default: Hybrid A)
    stage4_backend: str = "hybrid_a"  # hybrid_a | omni_bbox | triposg | hunyuan21
    omni_model_dir: Path = Path("playground/Pretrained/Hunyuan3D-Omni")
    triposg_model_dir: Path = Path("playground/Pretrained/TripoSG")
    hunyuan_model_dir: Path = Path("playground/Pretrained/Hunyuan3D-2.1")
    siglip_dir: Path = Path("playground/Pretrained/siglip2-so400m-patch16-naflex")
    threept_python: str = ""
    max_stage4_objects: int | None = None  # None = ALL eligible objects (same as ARKit)
    hunyuan_steps: int = 30
    hunyuan_octree_res: int = 256
    hunyuan_target_faces: int = 25000
    triposg_steps: int = 50
    enable_triposg_fallback: bool = True
    enable_furniture_scaffold: bool = True
    enable_prototype_instancing: bool = True
    metric6d_max_views: int = 7
    qa_min_iou: float = 0.48
    qa_min_iou_large: float = 0.38
    qa_min_siglip_margin: float = 1.2
    bake_hd_uv: bool = True
    object_texture_mode: str = "solid"  # "solid" (clean uniform photo-matched color) | "hd_uv" (photo-projected atlas)
    hd_uv_max_views: int = 6
    hd_uv_tile_size: int = 448

    # Stage 3 parameters (Pre-Stage-4 Qwen4 identification, relation-guided support recall & spatial reasoning)
    vlm_model_dir: Path = DEFAULT_QWEN4_MODEL_DIR
    vlm_api_base: str = ""
    vlm_api_model: str = DEFAULT_QWEN4_MODEL_NAME
    skip_vlm: bool = False
    enable_early_stage3: bool = True  # Run Qwen4 object identification & background filter BEFORE Stage 4
    enable_support_recall: bool = True  # Relation-guided targeted SAM 3 recall for missing supporting furniture
    support_recall_max_tickets: int = 5
    support_recall_max_frames: int = 12
    support_recall_score_thresh: float = 0.20
    enable_spatial_reasoning: bool = True  # Stage 1 architectural shell + Stage 3 Qwen4 amodal spatial reasoning

    # Stage 5 parameters (scene assembly, built-in architectural fixtures & asset valuation)
    spatiallm_dir: Path = Path("playground/Pretrained/SpatialLM1.1-Llama-1B")
    spatiallm_tile_size_m: float = 20.0
    spatiallm_tile_overlap_m: float = 5.0
    force_spatiallm: bool = False
    enable_valuation: bool = True
    valuation_currency: str = "CNY"

    # Stage 6 parameters (3D object structural common-sense, self-recognition & 3D overlap QC)
    enable_stage6_qc: bool = True
    stage6_min_completeness: float = 0.60
    stage6_apply_filter: bool = True
    stage6_reasoning_effort: str = "off"
    stage6_inspect_fixtures: bool = True
    stage6_enable_overlap_check: bool = True


def _profile_objects_with_vlm(
    scene_map: SceneMap,
    bundles_root: Path,
    thumbs_dir: Path,
    cfg: UnifiedPipelineConfig,
    *,
    api_base: str = "",
    api_model: str = "",
    target_ids: set[str] | None = None,
    progress_cb: ProgressCallback | None = None,
    progress_stage: str = "stage3_vlm",
    progress_range: tuple[int, int] = (33, 40),
    stage_label: str = "Stage 3",
) -> tuple[int, str]:
    """Run Qwen4-35B-A3B-FP8 multi-view semantic identification & profiling on `scene_map` objects.

    Reuses an active OpenAI-compatible `(api_base, api_model)` endpoint when provided; otherwise
    auto-launches a managed `LocalQwen4Server` (or falls back to local Transformers QwenVL).
    """
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    if cfg.skip_vlm or not scene_map.objects:
        return 0, "skipped"

    if target_ids is not None:
        targets = [o for o in scene_map.objects if o.instance_id in target_ids]
    else:
        targets = [
            o
            for o in scene_map.objects
            if (not bool((o.extra or {}).get("stage3_profiled")))
            or bool((o.extra or {}).get("stage3_needs_reprofile"))
        ]
    if not targets:
        existing_model = str((scene_map.metadata or {}).get("stage3_model") or api_model or cfg.vlm_api_model or "reused")
        return 0, existing_model

    n_ok = 0

    def _profile_one(profiler: OpenAIVLMObjectProfiler | QwenVLObjectProfiler, model_tag: str, obj) -> bool:
        bundle_p = bundles_root / obj.instance_id / "views_bundle.json"
        if bundle_p.is_file():
            imgs = build_object_visual_prompt_images(bundle_p, max_crops=2, crop_target_size=512)
        else:
            imgs = []
        if not imgs:
            return False
        # Save crisp close-up thumbnail (prefer unmasked rank-0 close-up over contour context view)
        thumb_dst = thumbs_dir / f"{obj.instance_id}.jpg"
        try:
            (imgs[1] if len(imgs) >= 2 else imgs[0]).convert("RGB").save(thumb_dst, format="JPEG", quality=93)
        except Exception:
            pass
        hints = compute_spatial_neighbors(scene_map, obj)
        s3_rels = (obj.extra or {}).get("stage3a_relations") or []
        if s3_rels:
            hints.extend(f"room layout relation: {r}" for r in s3_rels[:3])
        if (obj.extra or {}).get("amodal_completed"):
            hints.append(
                "geometry note: complete 3D extent was amodally inferred from partial/occluded observations "
                "using the room's architectural walls and Qwen4 spatial reasoning"
            )
        parsed: dict[str, Any] = {}
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                parsed, _raw = profiler.profile_object(obj, imgs, hints, max_new_tokens=560)
                if parsed:
                    break
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.5)
        if not parsed and last_exc is not None:
            raise last_exc
        if parsed:
            apply_profile_update(obj, parsed, model_tag)
            obj.extra.pop("stage3_needs_reprofile", None)
            return True
        return False

    def _run_over_api(eff_base: str, eff_model: str) -> int:
        profiler = OpenAIVLMObjectProfiler(
            eff_base,
            eff_model,
            reasoning_effort="off",
        )
        ok_cnt = 0
        done_cnt = 0
        p_lo, p_hi = progress_range
        max_workers = min(8, max(1, len(targets)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_profile_one, profiler, eff_model, obj): obj for obj in targets}
            for fut in as_completed(futs):
                obj = futs[fut]
                done_cnt += 1
                try:
                    if fut.result():
                        ok_cnt += 1
                except Exception as exc:
                    print(f"[stage3] Warning: profiling {obj.instance_id} failed: {exc}", flush=True)
                if progress_cb is not None:
                    pct = p_lo + int((p_hi - p_lo) * done_cnt / max(len(targets), 1))
                    zh = (obj.extra or {}).get("name_zh") or obj.profile.fine_grained_name
                    progress_cb(
                        progress_stage,
                        pct,
                        f"{stage_label}：Qwen4 逐物定类与建档 ({done_cnt}/{len(targets)}): {zh}",
                    )
        return ok_cnt

    eff_api_base = (api_base or cfg.vlm_api_base or os.environ.get("SCENEDEX_VLM_API_BASE", "")).strip()
    use_vllm_api = bool(eff_api_base or discover_qwen4_vllm_bin() is not None)

    if use_vllm_api:
        if eff_api_base:
            model_tag = api_model or cfg.vlm_api_model or DEFAULT_QWEN4_MODEL_NAME
            n_ok = _run_over_api(eff_api_base, model_tag)
        else:
            if progress_cb is not None:
                progress_cb(progress_stage, progress_range[0], f"{stage_label}：正在启动本地 Qwen4-35B-A3B-FP8 推理服务...")
            with LocalQwen4Server(
                api_base=cfg.vlm_api_base,
                api_model=cfg.vlm_api_model,
                model_dir=cfg.vlm_model_dir,
                max_images_per_prompt=10,
                log_path=bundles_root.parent / "qwen4_vllm.log",
            ) as (live_base, model_tag):
                n_ok = _run_over_api(live_base, model_tag)
    else:
        if not cfg.vlm_model_dir.is_dir():
            return 0, "unavailable"
        model_tag = cfg.vlm_model_dir.name
        local_prof = QwenVLObjectProfiler(cfg.vlm_model_dir, device=cfg.device)
        p_lo, p_hi = progress_range
        try:
            for idx, obj in enumerate(targets):
                try:
                    if _profile_one(local_prof, model_tag, obj):
                        n_ok += 1
                except Exception as exc:
                    print(f"[stage3] Warning: profiling {obj.instance_id} failed: {exc}", flush=True)
                if progress_cb is not None:
                    pct = p_lo + int((p_hi - p_lo) * (idx + 1) / max(len(targets), 1))
                    zh = (obj.extra or {}).get("name_zh") or obj.profile.fine_grained_name
                    progress_cb(
                        progress_stage,
                        pct,
                        f"{stage_label}：Qwen4 逐物定类与建档 ({idx + 1}/{len(targets)}): {zh}",
                    )
        finally:
            del local_prof
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    return n_ok, model_tag


def _run_stage5_valuation(
    final_map: SceneMap,
    final_map_dir: Path,
    stage4_dir: Path,
    out_dir: Path,
    cfg: UnifiedPipelineConfig,
    *,
    api_base: str,
    model_tag: str,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any] | None:
    """Run Stage 5 3D-grounded asset valuation on all surviving scene objects using an active Qwen4 endpoint."""
    if not cfg.enable_valuation or cfg.skip_vlm or not final_map.objects:
        return None
    targets = list(final_map.objects)
    if api_base:
        if progress_cb is not None:
            progress_cb("stage5_valuation", 85, f"Stage 5：正在用 {model_tag} 对 {len(targets)} 件物体执行 3D 尺寸约束资产估价...")
        valuator = OpenAIVLMObjectValuator(api_base, model_tag, reasoning_effort="low")
        scene_ctx = build_scene_context_line(final_map)
        val_done = 0

        def _value_one(obj):
            if is_architectural_fixture(obj):
                return make_fixture_price_estimate(obj, currency=cfg.valuation_currency)
            imgs, _ = collect_valuation_images(obj, final_map_dir, stage4_dir=stage4_dir, max_crops=2)
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    pe, _, _ = valuator.estimate_object(obj, imgs, scene_ctx, currency=cfg.valuation_currency)
                    return pe
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        time.sleep(1.5)
            assert last_exc is not None
            raise last_exc

        with ThreadPoolExecutor(max_workers=min(6, max(1, len(targets)))) as vpool:
            vfuts = {vpool.submit(_value_one, obj): obj for obj in targets}
            for fut in as_completed(vfuts):
                obj = vfuts[fut]
                val_done += 1
                try:
                    obj.profile.price_estimate = fut.result()
                except Exception as exc:
                    print(f"[stage5_valuation] Warning: valuation {obj.instance_id} failed: {exc}", flush=True)
                if progress_cb is not None:
                    pct = 85 + int(5 * val_done / max(len(targets), 1))
                    zh = (obj.extra or {}).get("name_zh") or obj.profile.fine_grained_name
                    progress_cb("stage5_valuation", pct, f"Stage 5：资产估价 ({val_done}/{len(targets)}): {zh}")

    if not any(o.profile.price_estimate is not None for o in final_map.objects):
        return None
    for obj in final_map.objects:
        if obj.profile.price_estimate is None and is_architectural_fixture(obj):
            obj.profile.price_estimate = make_fixture_price_estimate(obj, currency=cfg.valuation_currency)
    val_summary = summarize_scene_valuation(
        final_map,
        currency=cfg.valuation_currency,
        mode="offline_vlm",
        model_name=model_tag,
    )
    final_map.metadata = dict(final_map.metadata or {})
    final_map.metadata["valuation_summary"] = val_summary
    final_map.save(final_map_dir)
    val_dir = out_dir / "valuation"
    val_dir.mkdir(parents=True, exist_ok=True)
    (val_dir / "valuation_report.json").write_text(
        json.dumps(
            {
                "summary": val_summary,
                "objects": [
                    {
                        "instance_id": o.instance_id,
                        "category": o.profile.category,
                        "fine_grained_name": o.profile.fine_grained_name,
                        "name_zh": (o.extra or {}).get("name_zh"),
                        "price_estimate": o.profile.price_estimate.model_dump(mode="json") if o.profile.price_estimate else None,
                    }
                    for o in final_map.objects
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    render_valuation_html(final_map, val_summary, val_dir, {})
    return val_summary


def _run_stage3_profiling(
    stage4_map: SceneMap,
    stage4_dir: Path,
    cfg: UnifiedPipelineConfig,
    progress_cb: ProgressCallback | None = None,
) -> tuple[int, str]:
    """Backward-compatible wrapper for post-Stage-4 profiling when `enable_early_stage3=False`."""
    stage4_map_dir = stage4_dir / "scene_map"
    n_ok, model_tag = _profile_objects_with_vlm(
        stage4_map,
        bundles_root=stage4_dir / "inputs",
        thumbs_dir=stage4_map_dir / "assets" / "thumbs",
        cfg=cfg,
        progress_cb=progress_cb,
        progress_stage="stage3_vlm",
        progress_range=(72, 82),
        stage_label="Stage 5（补全建档）",
    )
    stage4_map.metadata = dict(stage4_map.metadata or {})
    stage4_map.metadata["stage3_model"] = model_tag
    stage4_map.metadata["stage3_profiled_count"] = sum(
        1 for o in stage4_map.objects if bool((o.extra or {}).get("stage3_profiled"))
    )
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
    if inp_type in {"phone_video", "image_dir"}:
        if inp_type == "phone_video":
            _emit("stage1_video", 5, "Stage 1：正在规范化手机视频并流式抽取清晰关键帧（支持整层楼长视频）...")
            source_video, kf_records, video_meta = normalize_video_and_extract_keyframes(
                inp,
                wdir,
                num_keyframes=cfg.max_keyframes,
                target_kf_fps=cfg.keyframe_fps,
            )
            stage_label = f"{len(kf_records)} 帧清晰关键帧（{video_meta.get('duration_s', 0)}s）"
        else:
            _emit("stage1_images", 5, f"Stage 1：正在加载多视角纯 RGB 图像序列 {inp.name}...")
            kf_records, video_meta = prepare_image_dir_keyframes(
                inp,
                wdir,
                num_keyframes=cfg.max_keyframes,
            )
            stage_label = f"{len(kf_records)} 帧高清多视角图像（{video_meta.get('width', 0)}x{video_meta.get('height', 0)}）"
        preview_grid = wdir / "preview_grid.jpg"
        n_kf_est = len(kf_records)
        sub_note = (
            f"滑窗分块子图 DA3 + 回环优化（{n_kf_est} 帧）"
            if n_kf_est > cfg.da3_submap_size
            else f"DA3-LARGE-1.1（{n_kf_est} 帧）"
        )
        _emit(
            "stage1_da3",
            14,
            f"Stage 1：已就绪 {stage_label}，正在运行 {sub_note} 估计深度与位姿...",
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
            submap_size=cfg.da3_submap_size,
            submap_overlap=cfg.da3_submap_overlap,
            enable_loop_closure=cfg.enable_loop_closure,
            dinov3_weights=cfg.dinov3_weights,
        )
        pcd_path = Path(geom_info["room_pcd_path"])
        n_subs = int(geom_info.get("num_submaps", 1))
        n_lc = int(geom_info.get("loop_closures_verified", 0))
        gen3d_tag = (
            "Hybrid-A (Hunyuan3D-Omni + TripoSG)"
            if cfg.stage4_backend == "hybrid_a"
            else cfg.stage4_backend
        )
        geom_desc = (
            f"DA3-LARGE-1.1 ({n_subs} 子图, {n_lc} 回环) + SpatialLM1.1 + {gen3d_tag} + Metric6D + HD UV 贴图"
            if n_subs > 1
            else f"DA3-LARGE-1.1 + SpatialLM1.1 + {gen3d_tag} + Metric6D + HD UV 贴图"
        )
        stage1_meta = {
            "source_type": inp_type,
            "video_start_ts": 0.0,
            "video_duration_s": video_meta.get("duration_s", 0.0),
            "geometry_model": geom_desc,
            "da3_geometry": geom_info,
        }
        cam_xyz = np.array([f.pose_c2w[:3, 3] for f in dataset.frames], dtype=np.float64)
        kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.0, 0.0, None, 1
    elif inp_type == "arkitscenes":
        _emit("stage1_arkit", 8, f"Stage 1：加载 ARKitScenes 场景 {inp.name} 并融合 RGB-D 稠密点云...")
        dataset = ARKitScenesDataset(
            inp,
            prefer_highres_rgb=True,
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
                num_keyframes=cfg.max_keyframes,
                voxel_size_m=0.02,
                depth_min_m=0.25,
                depth_max_m=4.5,
                min_confidence=2,
                pixel_stride=2,
                out_ply=pcd_path,
            )
        cam_xyz = np.array([f.pose_c2w[:3, 3] for f in dataset.frames], dtype=np.float64)
        vid_start = (
            float(dataset[0].frame_id)
            if len(dataset) > 0 and dataset[0].frame_id.replace(".", "", 1).isdigit()
            else None
        )
        gen3d_tag = (
            "Hybrid-A (Hunyuan3D-Omni + TripoSG)"
            if cfg.stage4_backend == "hybrid_a"
            else cfg.stage4_backend
        )
        stage1_meta = {
            "source_type": "arkitscenes",
            "video_start_ts": vid_start,
            "geometry_model": f"ARKit LiDAR + SpatialLM1.1 + {gen3d_tag} + Metric6D + HD UV 贴图",
        }
        if len(dataset) <= 250:
            # Sparse high-res `wide` (~1-2 FPS, 60-200 frames): avoid multi-second sharpness jumps
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.08, 6.0, cfg.max_keyframes, 1
        else:
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.15, 10.0, cfg.max_keyframes, 5
    elif inp_type == "mushroom":
        _emit("stage1_mushroom", 8, f"Stage 1：加载 MuSHRoom 场景 {inp.name} 并融合 RGB-D 稠密点云...")
        dataset = MuSHRoomDataset(inp)
        if pcd_path.is_file():
            pc = trimesh.load(str(pcd_path), process=False)
            pts = np.asarray(pc.vertices, dtype=np.float32)
            cols = np.asarray(pc.colors, dtype=np.uint8)[:, :3]
        else:
            pts, cols = fuse_dataset_pointcloud(
                dataset,
                num_keyframes=cfg.max_keyframes,
                voxel_size_m=0.02,
                depth_min_m=0.25,
                depth_max_m=5.0,
                min_confidence=0,
                pixel_stride=2,
                out_ply=pcd_path,
            )
        cam_xyz = np.array([f.pose_c2w[:3, 3] for f in dataset.frames], dtype=np.float64)
        gen3d_tag = (
            "Hybrid-A (Hunyuan3D-Omni + TripoSG)"
            if cfg.stage4_backend == "hybrid_a"
            else cfg.stage4_backend
        )
        stage1_meta = {
            "source_type": "mushroom",
            "mushroom_sensor": dataset.sensor_name,
            "geometry_model": f"MuSHRoom ({dataset.sensor_name}) + SpatialLM1.1 + {gen3d_tag} + Metric6D + HD UV 贴图",
        }
        if len(dataset) <= 250:
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.08, 6.0, cfg.max_keyframes, 1
        else:
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.15, 10.0, cfg.max_keyframes, 5
    elif inp_type == "replica":
        _emit("stage1_replica", 8, f"Stage 1：加载 Replica 场景 {inp.name} 并融合 RGB-D 稠密点云...")
        dataset = ReplicaDataset(inp)
        if pcd_path.is_file():
            pc = trimesh.load(str(pcd_path), process=False)
            pts = np.asarray(pc.vertices, dtype=np.float32)
            cols = np.asarray(pc.colors, dtype=np.uint8)[:, :3]
        else:
            pts, cols = fuse_dataset_pointcloud(
                dataset,
                num_keyframes=cfg.max_keyframes,
                voxel_size_m=0.02,
                depth_min_m=0.20,
                depth_max_m=6.0,
                min_confidence=0,
                pixel_stride=2,
                out_ply=pcd_path,
            )
        cam_xyz = np.array([f.pose_c2w[:3, 3] for f in dataset.frames], dtype=np.float64)
        gen3d_tag = (
            "Hybrid-A (Hunyuan3D-Omni + TripoSG)"
            if cfg.stage4_backend == "hybrid_a"
            else cfg.stage4_backend
        )
        stage1_meta = {
            "source_type": "replica",
            "geometry_model": f"Replica RGB-D + SpatialLM1.1 + {gen3d_tag} + Metric6D + HD UV 贴图",
        }
        if len(dataset) <= 250:
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.08, 6.0, cfg.max_keyframes, 1
        else:
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.15, 10.0, cfg.max_keyframes, 5
    elif inp_type == "redwood":
        _emit("stage1_redwood", 8, f"Stage 1：加载 Redwood 场景 {inp.name}（自动重力对齐至 +Z 朝上）并融合稠密点云...")
        dataset = RedwoodDataset(inp, align_gravity=True)
        if pcd_path.is_file():
            pc = trimesh.load(str(pcd_path), process=False)
            pts = np.asarray(pc.vertices, dtype=np.float32)
            cols = np.asarray(pc.colors, dtype=np.uint8)[:, :3]
        else:
            pts, cols = fuse_dataset_pointcloud(
                dataset,
                num_keyframes=cfg.max_keyframes,
                voxel_size_m=0.02,
                depth_min_m=0.30,
                depth_max_m=5.0,
                min_confidence=0,
                pixel_stride=2,
                out_ply=pcd_path,
            )
        cam_xyz = np.array([f.pose_c2w[:3, 3] for f in dataset.frames], dtype=np.float64)
        stage1_meta = {
            "source_type": "redwood",
            "geometry_model": "Redwood RGB-D (Gravity Z-Up) + SpatialLM1.1 + Hunyuan3D-2.1 + Metric6D + HD UV 贴图",
        }
        if len(dataset) <= 250:
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.08, 6.0, cfg.max_keyframes, 1
        else:
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.15, 10.0, cfg.max_keyframes, 5
    elif inp_type == "tum_rgbd":
        _emit("stage1_tum", 8, f"Stage 1：加载 TUM RGB-D 场景 {inp.name} 并融合稠密点云...")
        dataset = TUMRGBDDataset(inp)
        pts, cols = fuse_dataset_pointcloud(
            dataset,
            num_keyframes=cfg.max_keyframes,
            voxel_size_m=0.02,
            depth_min_m=0.25,
            depth_max_m=4.5,
            min_confidence=0,
            pixel_stride=2,
            out_ply=pcd_path,
        )
        cam_xyz = np.array([f.pose_c2w[:3, 3] for f in dataset.frames], dtype=np.float64)
        gen3d_tag = (
            "Hybrid-A (Hunyuan3D-Omni + TripoSG)"
            if cfg.stage4_backend == "hybrid_a"
            else cfg.stage4_backend
        )
        stage1_meta = {
            "source_type": "tum_rgbd",
            "geometry_model": f"TUM RGB-D + SpatialLM1.1 + {gen3d_tag} + Metric6D + HD UV 贴图",
        }
        if len(dataset) <= 250:
            # Sparse high-res `wide` (~1-2 FPS, 60-200 frames): avoid multi-second sharpness jumps
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.08, 6.0, cfg.max_keyframes, 1
        else:
            kf_min_trans, kf_min_rot, kf_max, sharp_win = 0.15, 10.0, cfg.max_keyframes, 5
    else:
        raise ValueError(f"Unsupported input_type: {cfg.input_type!r}")

    # ------------------------------------------------------------------
    # Stage 1 (cont.): Architectural Shell Extraction (SpatialLM 1.1 walls, floor, ceiling, doors, windows)
    # ------------------------------------------------------------------
    shell: ArchitecturalShell | None = None
    if cfg.enable_spatial_reasoning:
        shell = extract_architectural_shell(
            pts=pts,
            cols=cols,
            cam_xyz=cam_xyz,
            cache_dir=out_dir,
            spatiallm_dir=cfg.spatiallm_dir,
            scene_type=cfg.scene_type,
            force_spatiallm=cfg.force_spatiallm,
            progress_cb=_emit,
            progress_pct=18,
        )

    # ------------------------------------------------------------------
    # Stage 2: Open-Vocabulary SAM 3 + DINOv3 Multi-View 3D Clustering & View Bundle Extraction
    # ------------------------------------------------------------------
    _emit("stage2_segment", 24, "Stage 2：正在运行 SAM 3 + DINOv3 开放词汇 3D 实例初检与聚类...")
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
        allow_multigpu=cfg.allow_multigpu,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    pkl_files = sorted(obs_cache_dir.glob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    observations = pickle.loads(pkl_files[0].read_bytes()).get("observations", []) if pkl_files else []

    if shell is not None:
        stage2_map.metadata = dict(stage2_map.metadata or {})
        stage2_map.metadata["stage5_floor_z_m"] = round(float(shell.z_floor), 3)

    stage2_bundles_root = stage2_dir / "bundles"
    if cfg.enable_early_stage3 and not cfg.skip_vlm and stage2_map.objects:
        _emit("stage2_bundles", 30, f"Stage 2：正在为 {len(stage2_map.objects)} 个候选实例抽取多视角掩码与上下文图包...")
        extract_stage4_bundles(
            stage2_map,
            stage2_dir,
            dataset,
            observations,
            stage2_dir,
            min_views=None,
            min_area_px=1200,
            max_objects=None,
            floor_z_m=float(shell.z_floor) if shell is not None else None,
            scene_type=cfg.scene_type,
            enable_furniture_scaffold=False,
            lightweight_bundles_only=True,
            inputs_subdir="bundles",
        )

    # ------------------------------------------------------------------
    # Stage 3: Pre-Stage-4 Qwen4 Authoritative Identification, Support Recall & Global Spatial Reasoning
    # ------------------------------------------------------------------
    spatial_reasoning = SpatialReasoningResult()
    early_vlm_count = 0
    vlm_tag = "skipped" if cfg.skip_vlm else (cfg.vlm_api_model or DEFAULT_QWEN4_MODEL_NAME)
    stage3_filtered_bg_ids: list[str] = []
    support_recall_report: dict[str, Any] = {"tickets_attempted": 0, "recalled_ids": [], "augmented_ids": [], "results": []}

    has_external_vlm = bool((cfg.vlm_api_base or os.environ.get("SCENEDEX_VLM_API_BASE", "")).strip())
    can_run_vllm = (not cfg.skip_vlm) and bool(has_external_vlm or discover_qwen4_vllm_bin() is not None)
    n_visible_gpus = len(resolve_visible_gpu_tokens(cfg.device))

    def _apply_stage3_background_filter() -> list[str]:
        kept_objs = []
        filtered_meta = []
        removed_ids: list[str] = []
        for obj in stage2_map.objects:
            if (obj.extra or {}).get("stage3_is_valid_object") is False:
                removed_ids.append(obj.instance_id)
                filtered_meta.append(
                    {
                        "instance_id": obj.instance_id,
                        "sam3_category": (obj.extra or {}).get("sam3_category") or obj.profile.category,
                        "qwen_category": obj.profile.category,
                        "fine_grained_name": obj.profile.fine_grained_name,
                        "description": obj.profile.description,
                    }
                )
            else:
                kept_objs.append(obj)
        if removed_ids:
            stage2_map.objects = kept_objs
            stage2_map.metadata = dict(stage2_map.metadata or {})
            stage2_map.metadata["stage3_filtered_background"] = filtered_meta
            print(
                f"[stage3] Filtered {len(removed_ids)} non-object background proposals before Stage 4: {removed_ids}",
                flush=True,
            )
        return removed_ids

    def _resolve_stage3_floor_z() -> float:
        if shell is not None:
            return float(shell.z_floor)
        from scenedex.pipeline.furniture_completion import estimate_room_floor_z

        est = estimate_room_floor_z(pts)
        return float(est) if est is not None else 0.0

    def _run_stage3_global_reasoning(live_base: str, live_model: str) -> SpatialReasoningResult:
        if not (cfg.enable_spatial_reasoning and shell is not None and stage2_map.objects):
            return SpatialReasoningResult()
        return run_stage3a_spatial_reasoning(
            stage2_map=stage2_map,
            stage2_dir=stage2_dir,
            dataset=dataset,
            observations=observations,
            shell=shell,
            cam_xyz=cam_xyz,
            out_dir=wdir / "stage3_spatial_reasoning",
            vlm_model_dir=cfg.vlm_model_dir,
            vlm_api_base=live_base,
            vlm_api_model=live_model,
            skip_vlm=cfg.skip_vlm,
            progress_cb=_emit,
        )

    if stage2_map.objects:
        if cfg.enable_early_stage3 and not cfg.skip_vlm and can_run_vllm:
            eff_floor_z = _resolve_stage3_floor_z()
            tickets = []
            # Step 3.1: Per-object authoritative Qwen4 identification (with SAM 3 mask-contour overlay)
            if has_external_vlm:
                ext_base = (cfg.vlm_api_base or os.environ.get("SCENEDEX_VLM_API_BASE", "")).strip()
                ext_model = (cfg.vlm_api_model or os.environ.get("SCENEDEX_VLM_API_MODEL", "") or DEFAULT_QWEN4_MODEL_NAME).strip()
                _emit("stage3_vlm", 32, f"Stage 3：Qwen4 正在对 {len(stage2_map.objects)} 个候选实例进行掩码轮廓定类与空间支撑分析...")
                early_vlm_count, vlm_tag = _profile_objects_with_vlm(
                    stage2_map,
                    bundles_root=stage2_bundles_root,
                    thumbs_dir=stage2_dir / "assets" / "thumbs",
                    cfg=cfg,
                    api_base=ext_base,
                    api_model=ext_model,
                    progress_cb=_emit,
                    progress_stage="stage3_vlm",
                    progress_range=(33, 39),
                    stage_label="Stage 3",
                )
                stage3_filtered_bg_ids = _apply_stage3_background_filter()

                # Step 3.2: Relation-guided targeted SAM 3 support recall (standing Qwen4 stays warm!)
                if cfg.enable_support_recall and stage2_map.objects:
                    tickets = detect_missing_support_tickets(
                        stage2_map,
                        z_floor=eff_floor_z,
                        room_pts=pts,
                        max_tickets=cfg.support_recall_max_tickets,
                    )
                    if tickets:
                        _emit(
                            "stage3_recall",
                            40,
                            f"Stage 3：检测到 {len(tickets)} 处悬空物体缺失/残缺支撑家具，正在执行关系驱动定向 SAM 3 补检...",
                        )
                        support_recall_report = execute_targeted_support_recall(
                            stage2_map=stage2_map,
                            stage2_dir=stage2_dir,
                            dataset=dataset,
                            observations=observations,
                            tickets=tickets,
                            z_floor=eff_floor_z,
                            sam3_weights=cfg.sam3_weights,
                            dinov3_weights=cfg.dinov3_weights,
                            device=cfg.device,
                            bundles_dir=stage2_bundles_root,
                            max_frames_per_ticket=cfg.support_recall_max_frames,
                            recall_score_thresh=cfg.support_recall_score_thresh,
                        )
                        changed_ids = set(support_recall_report["recalled_ids"] + support_recall_report["augmented_ids"])
                        if changed_ids:
                            extract_stage4_bundles(
                                stage2_map,
                                stage2_dir,
                                dataset,
                                observations,
                                stage2_dir,
                                min_views=2,
                                min_area_px=900,
                                floor_z_m=eff_floor_z,
                                scene_type=cfg.scene_type,
                                enable_furniture_scaffold=False,
                                target_instance_ids=changed_ids,
                                lightweight_bundles_only=True,
                                inputs_subdir="bundles",
                            )
                            n_rec_vlm, _ = _profile_objects_with_vlm(
                                stage2_map,
                                bundles_root=stage2_bundles_root,
                                thumbs_dir=stage2_dir / "assets" / "thumbs",
                                cfg=cfg,
                                api_base=ext_base,
                                api_model=ext_model,
                                target_ids=changed_ids,
                                progress_cb=_emit,
                                progress_stage="stage3_recall",
                                progress_range=(41, 42),
                                stage_label="Stage 3（补检建档）",
                            )
                            early_vlm_count += n_rec_vlm

                # Step 3.3: Global room-level spatial reasoning on authoritative Qwen4 categories
                spatial_reasoning = _run_stage3_global_reasoning(ext_base, ext_model)
            else:
                # Ephemeral single-host LocalQwen4Server: run Step 3.1; if recall tickets fire on a single GPU,
                # cleanly release Qwen4 before loading SAM 3, then run Step 3.2 -> re-profile + Step 3.3.
                _emit("stage3_vlm", 32, f"Stage 3：正在启动本地 Qwen4 服务对 {len(stage2_map.objects)} 个候选实例进行前置定类...")
                run_step33_inside = True
                with LocalQwen4Server(
                    api_base="",
                    api_model=cfg.vlm_api_model,
                    model_dir=cfg.vlm_model_dir,
                    max_images_per_prompt=10,
                    log_path=wdir / "qwen4_stage3_vllm.log",
                ) as (s3_base, s3_model):
                    early_vlm_count, vlm_tag = _profile_objects_with_vlm(
                        stage2_map,
                        bundles_root=stage2_bundles_root,
                        thumbs_dir=stage2_dir / "assets" / "thumbs",
                        cfg=cfg,
                        api_base=s3_base,
                        api_model=s3_model,
                        progress_cb=_emit,
                        progress_stage="stage3_vlm",
                        progress_range=(33, 39),
                        stage_label="Stage 3",
                    )
                    stage3_filtered_bg_ids = _apply_stage3_background_filter()
                    if cfg.enable_support_recall and stage2_map.objects:
                        tickets = detect_missing_support_tickets(
                            stage2_map,
                            z_floor=eff_floor_z,
                            room_pts=pts,
                            max_tickets=cfg.support_recall_max_tickets,
                        )
                    if tickets and n_visible_gpus <= 1:
                        # Defer Step 3.2 + Step 3.3 until after this Qwen4 exits and frees VRAM
                        run_step33_inside = False
                    elif tickets:
                        _emit(
                            "stage3_recall",
                            40,
                            f"Stage 3：检测到 {len(tickets)} 处缺失/残缺支撑家具，正在执行关系驱动定向 SAM 3 补检...",
                        )
                        support_recall_report = execute_targeted_support_recall(
                            stage2_map=stage2_map,
                            stage2_dir=stage2_dir,
                            dataset=dataset,
                            observations=observations,
                            tickets=tickets,
                            z_floor=eff_floor_z,
                            sam3_weights=cfg.sam3_weights,
                            dinov3_weights=cfg.dinov3_weights,
                            device=cfg.device,
                            bundles_dir=stage2_bundles_root,
                            max_frames_per_ticket=cfg.support_recall_max_frames,
                            recall_score_thresh=cfg.support_recall_score_thresh,
                        )
                        changed_ids = set(support_recall_report["recalled_ids"] + support_recall_report["augmented_ids"])
                        if changed_ids:
                            extract_stage4_bundles(
                                stage2_map,
                                stage2_dir,
                                dataset,
                                observations,
                                stage2_dir,
                                min_views=2,
                                min_area_px=900,
                                floor_z_m=eff_floor_z,
                                scene_type=cfg.scene_type,
                                enable_furniture_scaffold=False,
                                target_instance_ids=changed_ids,
                                lightweight_bundles_only=True,
                                inputs_subdir="bundles",
                            )
                            n_rec_vlm, _ = _profile_objects_with_vlm(
                                stage2_map,
                                bundles_root=stage2_bundles_root,
                                thumbs_dir=stage2_dir / "assets" / "thumbs",
                                cfg=cfg,
                                api_base=s3_base,
                                api_model=s3_model,
                                target_ids=changed_ids,
                                progress_cb=_emit,
                                progress_stage="stage3_recall",
                                progress_range=(41, 42),
                                stage_label="Stage 3（补检建档）",
                            )
                            early_vlm_count += n_rec_vlm
                    if run_step33_inside:
                        spatial_reasoning = _run_stage3_global_reasoning(s3_base, s3_model)

                if not run_step33_inside and tickets:
                    _emit(
                        "stage3_recall",
                        40,
                        f"Stage 3：检测到 {len(tickets)} 处缺失/残缺支撑家具，正在执行关系驱动定向 SAM 3 补检...",
                    )
                    support_recall_report = execute_targeted_support_recall(
                        stage2_map=stage2_map,
                        stage2_dir=stage2_dir,
                        dataset=dataset,
                        observations=observations,
                        tickets=tickets,
                        z_floor=eff_floor_z,
                        sam3_weights=cfg.sam3_weights,
                        dinov3_weights=cfg.dinov3_weights,
                        device=cfg.device,
                        bundles_dir=stage2_bundles_root,
                        max_frames_per_ticket=cfg.support_recall_max_frames,
                        recall_score_thresh=cfg.support_recall_score_thresh,
                    )
                    changed_ids = set(support_recall_report["recalled_ids"] + support_recall_report["augmented_ids"])
                    if changed_ids:
                        extract_stage4_bundles(
                            stage2_map,
                            stage2_dir,
                            dataset,
                            observations,
                            stage2_dir,
                            min_views=2,
                            min_area_px=900,
                            floor_z_m=eff_floor_z,
                            scene_type=cfg.scene_type,
                            enable_furniture_scaffold=False,
                            target_instance_ids=changed_ids,
                            lightweight_bundles_only=True,
                            inputs_subdir="bundles",
                        )
                    with LocalQwen4Server(
                        api_base="",
                        api_model=cfg.vlm_api_model,
                        model_dir=cfg.vlm_model_dir,
                        max_images_per_prompt=10,
                        log_path=wdir / "qwen4_stage3_postrecall_vllm.log",
                    ) as (s3_base2, s3_model2):
                        if changed_ids:
                            n_rec_vlm, _ = _profile_objects_with_vlm(
                                stage2_map,
                                bundles_root=stage2_bundles_root,
                                thumbs_dir=stage2_dir / "assets" / "thumbs",
                                cfg=cfg,
                                api_base=s3_base2,
                                api_model=s3_model2,
                                target_ids=changed_ids,
                                progress_cb=_emit,
                                progress_stage="stage3_recall",
                                progress_range=(41, 42),
                                stage_label="Stage 3（补检建档）",
                            )
                            early_vlm_count += n_rec_vlm
                        spatial_reasoning = _run_stage3_global_reasoning(s3_base2, s3_model2)

            stage2_map.metadata = dict(stage2_map.metadata or {})
            stage2_map.metadata["stage3_model"] = vlm_tag
            stage2_map.metadata["stage3_early_profiled_count"] = early_vlm_count
            stage2_map.metadata["stage3_support_recall"] = support_recall_report
            stage2_map.save(stage2_dir)
        elif cfg.enable_spatial_reasoning and shell is not None:
            spatial_reasoning = _run_stage3_global_reasoning(cfg.vlm_api_base, cfg.vlm_api_model)

    # ------------------------------------------------------------------
    # Stage 4: 3D Mesh Reconstruction (Hybrid-A + Scaffolds + Amodal Built-Ins), Metric6D, QA & Baking
    # ------------------------------------------------------------------
    stage4_dir = wdir / "stage4"
    stage4_map, stage4_summary = run_stage4_pipeline(
        stage2_map=stage2_map,
        stage2_dir=stage2_dir,
        dataset=dataset,
        observations=observations,
        stage4_dir=stage4_dir,
        stage4_backend=cfg.stage4_backend,
        omni_model_dir=cfg.omni_model_dir,
        triposg_model_dir=cfg.triposg_model_dir,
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
        triposg_steps=cfg.triposg_steps,
        enable_triposg_fallback=cfg.enable_triposg_fallback,
        enable_furniture_scaffold=cfg.enable_furniture_scaffold,
        enable_prototype_instancing=cfg.enable_prototype_instancing,
        floor_z_m=float(shell.z_floor) if shell is not None else None,
        room_pts=pts,
        scene_type=cfg.scene_type,
        dinov3_dir=cfg.dinov3_weights,
        vlm_api_base=cfg.vlm_api_base,
        vlm_api_model=cfg.vlm_api_model,
        metric6d_max_views=cfg.metric6d_max_views,
        qa_min_iou=cfg.qa_min_iou,
        qa_min_iou_large=cfg.qa_min_iou_large,
        qa_min_siglip_margin=cfg.qa_min_siglip_margin,
        bake_hd_uv=cfg.bake_hd_uv,
        object_texture_mode=cfg.object_texture_mode,
        hd_max_views=cfg.hd_uv_max_views,
        hd_tile_size=cfg.hd_uv_tile_size,
        allow_multigpu=cfg.allow_multigpu,
        progress_cb=_emit,
    )

    if shell is not None:
        stage4_map.metadata = dict(stage4_map.metadata or {})
        stage4_map.metadata["stage5_floor_z_m"] = round(float(shell.z_floor), 3)

    # ------------------------------------------------------------------
    # Stage 5 (Scene Assembly + Valuation) -> Stage 6 (3D Structural & Overlap QC)
    # When Stage 1 precomputed `shell`, Stage 5 assembly is pure CPU, so we keep ONE warm
    # LocalQwen4Server across Stage 5 fallback profiling, Stage 5 asset valuation, and Stage 6 QC!
    # ------------------------------------------------------------------
    needs_post_vlm = bool(
        (not cfg.skip_vlm)
        and (
            cfg.enable_stage6_qc
            or cfg.enable_valuation
            or any(not bool((o.extra or {}).get("stage3_profiled")) for o in stage4_map.objects)
        )
    )
    use_shared_qwen4 = bool(shell is not None and needs_post_vlm and can_run_vllm)

    def _run_stages_5_and_6(
        eff_cfg: UnifiedPipelineConfig,
        active_api_base: str = "",
        active_model_tag: str = "",
    ) -> tuple[int, str, dict[str, Any], dict[str, Any] | None]:
        # Fallback profiling ONLY for objects not already profiled in Stage 3 (0 calls in default early-Stage-3 mode)
        unprofiled_ids = {
            o.instance_id
            for o in stage4_map.objects
            if not bool((o.extra or {}).get("stage3_profiled"))
        }
        cur_model_tag = active_model_tag or vlm_tag
        if unprofiled_ids and not eff_cfg.skip_vlm:
            _emit(
                "stage3_vlm",
                74,
                f"Stage 5：为 {len(unprofiled_ids)} 个尚未建档的 3D 物体补全 Qwen4 语义档案...",
            )
            n_fb, fb_tag = _profile_objects_with_vlm(
                stage4_map,
                bundles_root=stage4_dir / "inputs",
                thumbs_dir=stage4_dir / "scene_map" / "assets" / "thumbs",
                cfg=eff_cfg,
                api_base=active_api_base,
                api_model=cur_model_tag,
                target_ids=unprofiled_ids,
                progress_cb=_emit,
                progress_stage="stage3_vlm",
                progress_range=(74, 78),
                stage_label="Stage 5",
            )
            if n_fb > 0 and fb_tag not in {"skipped", "unavailable"}:
                cur_model_tag = fb_tag
            stage4_map.save(stage4_dir / "scene_map")

        total_profiled_cnt = sum(1 for o in stage4_map.objects if bool((o.extra or {}).get("stage3_profiled")))
        extra_meta = {
            **stage1_meta,
            "title": eff_cfg.title or eff_cfg.scene_id,
            "pipeline_version": "unified_v5_linear_stage1_to_6",
            "stage3_model": cur_model_tag,
            "stage3_profiled_count": total_profiled_cnt,
            "stage3_total_count": len(stage4_map.objects),
            "stage3_early_enabled": bool(eff_cfg.enable_early_stage3),
            "stage3_filtered_background_count": len(stage3_filtered_bg_ids),
            "stage3_support_recall": support_recall_report,
            "stage3a_spatial_reasoning": spatial_reasoning.to_dict() if spatial_reasoning.room_type or spatial_reasoning.amodal_priors else {},
            "stage4_summary": stage4_summary,
        }
        s5_report = run_stage5_pipeline(
            stage2_map_path=stage2_dir / "scene_graph.json",
            stage4_map_dir=stage4_dir / "scene_map",
            pts=pts,
            cols=cols,
            cam_xyz=cam_xyz,
            out_dir=out_dir,
            spatiallm_dir=eff_cfg.spatiallm_dir,
            scene_type=eff_cfg.scene_type,
            stage4_inputs_dir=stage4_dir / "inputs",
            source_video=source_video,
            preview_grid=preview_grid,
            fused_ply_path=pcd_path,
            extra_metadata=extra_meta,
            spatiallm_tile_size_m=eff_cfg.spatiallm_tile_size_m,
            spatiallm_tile_overlap_m=eff_cfg.spatiallm_tile_overlap_m,
            force_spatiallm=eff_cfg.force_spatiallm,
            precomputed_shell=shell,
            progress_cb=_emit,
        )

        # Stage 5 (cont.): 3D-grounded asset valuation on all surviving assembled scene objects
        final_map_dir = out_dir / "scene_map"
        final_map = SceneMap.load(final_map_dir)
        val_api_base = active_api_base or eff_cfg.vlm_api_base or os.environ.get("SCENEDEX_VLM_API_BASE", "").strip()
        if eff_cfg.enable_valuation and not eff_cfg.skip_vlm:
            if val_api_base:
                _run_stage5_valuation(
                    final_map,
                    final_map_dir,
                    stage4_dir,
                    out_dir,
                    eff_cfg,
                    api_base=val_api_base,
                    model_tag=cur_model_tag,
                    progress_cb=_emit,
                )
            elif can_run_vllm:
                with LocalQwen4Server(
                    api_base="",
                    api_model=eff_cfg.vlm_api_model,
                    model_dir=eff_cfg.vlm_model_dir,
                    log_path=stage4_dir / "qwen4_stage5_val_vllm.log",
                ) as (v_base, v_tag):
                    cur_model_tag = v_tag
                    _run_stage5_valuation(
                        final_map,
                        final_map_dir,
                        stage4_dir,
                        out_dir,
                        eff_cfg,
                        api_base=v_base,
                        model_tag=v_tag,
                        progress_cb=_emit,
                    )

        # Stage 6: 3D Object Structural Common-Sense, Self-Recognition & 3D Overlap QC
        s6_report: dict[str, Any] | None = None
        if eff_cfg.enable_stage6_qc:
            _emit(
                "stage6_qc",
                92,
                f"Stage 6：正在对 {len(final_map.objects)} 个 3D 物体执行结构常识自识别与 3D 空间重叠质检...",
            )
            s6_cfg = Stage6QCConfig(
                vlm_model_dir=eff_cfg.vlm_model_dir,
                vlm_api_base=val_api_base or eff_cfg.vlm_api_base,
                vlm_api_model=cur_model_tag or eff_cfg.vlm_api_model,
                skip_vlm=eff_cfg.skip_vlm,
                reasoning_effort=eff_cfg.stage6_reasoning_effort,
                min_completeness_score=eff_cfg.stage6_min_completeness,
                apply_filter=eff_cfg.stage6_apply_filter,
                rebuild_stage5_outputs=True,
                inspect_fixtures=eff_cfg.stage6_inspect_fixtures,
                enable_overlap_check=eff_cfg.stage6_enable_overlap_check,
                siglip_dir=eff_cfg.siglip_dir,
                device=eff_cfg.device,
            )
            s6_report = run_stage6_qc(out_dir, s6_cfg, progress_cb=_emit)
            s5_rep_p = out_dir / "stage5_report.json"
            if s5_rep_p.is_file():
                try:
                    s5_report = json.loads(s5_rep_p.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return total_profiled_cnt, cur_model_tag, s5_report, s6_report

    if use_shared_qwen4:
        if not has_external_vlm:
            _emit("stage5_valuation", 78, "Stage 5/6：正在启动本地 Qwen4-35B-A3B-FP8 推理服务（Stage 5 估价 + Stage 6 质检共享）...")
        with LocalQwen4Server(
            api_base=cfg.vlm_api_base,
            api_model=cfg.vlm_api_model,
            model_dir=cfg.vlm_model_dir,
            log_path=stage4_dir / "qwen4_vllm.log",
        ) as (shared_api_base, shared_model_tag):
            warm_cfg = replace(cfg, vlm_api_base=shared_api_base, vlm_api_model=shared_model_tag)
            vlm_count, vlm_tag, stage5_report, stage6_report = _run_stages_5_and_6(
                warm_cfg,
                active_api_base=shared_api_base,
                active_model_tag=shared_model_tag,
            )
    else:
        vlm_count, vlm_tag, stage5_report, stage6_report = _run_stages_5_and_6(cfg)

    elapsed_s = round(time.perf_counter() - t_total, 2)
    qc_note = ""
    if stage6_report is not None:
        ov_cnt = int(stage6_report.get("overlap_rejected_count", 0))
        ov_txt = f"（含 {ov_cnt} 个重叠冲突）" if ov_cnt > 0 else ""
        qc_note = f"，Stage 6 质检拦截 {stage6_report['rejected_count']} 个异常模型{ov_txt}"
    recall_cnt = len(support_recall_report["recalled_ids"]) + len(support_recall_report["augmented_ids"])
    rec_note = f"，Stage 3 关系补检/增强 {recall_cnt} 件支撑家具" if recall_cnt > 0 else ""
    _emit(
        "done",
        100,
        f"统一 Stage 1–6 精细建图完成！共 {stage5_report['total_unified_objects']} 个 3D 物体"
        f"（{stage5_report['hd_uv_objects']} 个高清 UV 精模，{len(stage5_report['walls'])} 面建筑墙体{rec_note}{qc_note}，耗时 {elapsed_s:.1f}s）",
    )
    return {
        "scene_id": cfg.scene_id,
        "out_dir": str(out_dir),
        "input_type": cfg.input_type,
        "scene_type": cfg.scene_type,
        "num_objects": stage5_report["total_unified_objects"],
        "stage3": {
            "early_enabled": bool(cfg.enable_early_stage3),
            "early_profiled_count": early_vlm_count,
            "filtered_background_ids": stage3_filtered_bg_ids,
            "support_recall": support_recall_report,
            "room_type": spatial_reasoning.room_type,
            "num_merges": len(spatial_reasoning.applied_merges),
            "num_amodal_priors": len(spatial_reasoning.amodal_priors),
        },
        "stage3a_spatial_reasoning": {
            "room_type": spatial_reasoning.room_type,
            "num_merges": len(spatial_reasoning.applied_merges),
            "num_amodal_priors": len(spatial_reasoning.amodal_priors),
        },
        "stage4": stage4_summary,
        "vlm_profiled": vlm_count,
        "vlm_model": vlm_tag,
        "stage5": stage5_report,
        "stage6_qc": stage6_report,
        "elapsed_s": elapsed_s,
    }
