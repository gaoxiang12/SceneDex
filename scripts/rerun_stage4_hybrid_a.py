#!/usr/bin/env python3
"""Re-run Stage 4 (Hybrid A: Hunyuan3D-Omni bbox + TripoSG fallback) + Stage 3 delta + Stage 5
on existing SceneDex scenes whose Stage 2 & Stage 4 input bundles are preserved.

Non-destructively snapshots the previous Hunyuan3D-2.1 baseline metrics & overview renders into
`result/hybrid_a_rerun_comparison/before/<scene_id>/` and backs up prior Stage 4 outputs into
`<stage4_dir>/_backup_hunyuan21/` before refreshing Stage 4 + Stage 5 in place.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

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
    apply_profile_update,
    build_object_visual_prompt_images,
    compute_spatial_neighbors,
)
from scenedex.pipeline.stage4_pipeline import run_stage4_from_manifest
from scenedex.pipeline.stage5_structure import run_stage5_pipeline
from scenedex.schema import SceneMap

FLAGSHIP_SCENES: dict[str, dict[str, str]] = {
    "42446540": {
        "stage2_dir": "result/stage2_42446540_vga",
        "stage4_dir": "result/stage4_42446540",
        "stage5_dir": "result/stage5_42446540",
        "source_type": "arkitscenes",
        "title": "ARKit 42446540",
    },
    "47895341": {
        "stage2_dir": "result/stage2_47895341_vga",
        "stage4_dir": "result/stage4_47895341",
        "stage5_dir": "result/stage5_47895341",
        "source_type": "arkitscenes",
        "title": "ARKit 47895341",
    },
    "47331265": {
        "stage2_dir": "result/stage2_47331265_vga",
        "stage4_dir": "result/stage4_47331265",
        "stage5_dir": "result/stage5_47331265",
        "source_type": "arkitscenes",
        "title": "ARKit 47331265",
    },
    "47331322": {
        "stage2_dir": "result/stage2_47331322_vga",
        "stage4_dir": "result/stage4_47331322",
        "stage5_dir": "result/stage5_47331322",
        "source_type": "arkitscenes",
        "title": "ARKit 47331322",
    },
    "47333452": {
        "stage2_dir": "result/stage2_47333452_vga",
        "stage4_dir": "result/stage4_47333452",
        "stage5_dir": "result/stage5_47333452",
        "source_type": "arkitscenes",
        "title": "ARKit 47333452",
    },
    "47430034": {
        "stage2_dir": "result/stage2_47430034_vga",
        "stage4_dir": "result/stage4_47430034",
        "stage5_dir": "result/stage5_47430034",
        "source_type": "arkitscenes",
        "title": "ARKit 47430034",
    },
    "phone_office1f_unified": {
        "stage2_dir": "result/_work_office1f_unified/stage2",
        "stage4_dir": "result/_work_office1f_unified/stage4",
        "stage5_dir": "result/stage5_phone_office1f_unified",
        "source_type": "phone_video",
        "title": "办公室1楼（统一精细流水线）",
    },
    "phone_20261229_170052_989d68": {
        "stage2_dir": "result/_work_shanghai_v2/stage2",
        "stage4_dir": "result/_work_shanghai_v2/stage4",
        "stage5_dir": "result/stage5_phone_20261229_170052_989d68",
        "source_type": "phone_video",
        "title": "上海办公室",
    },
    "replica_room0": {
        "stage2_dir": "result/_work_replica_room0/stage2",
        "stage4_dir": "result/_work_replica_room0/stage4",
        "stage5_dir": "result/stage5_replica_room0",
        "source_type": "replica",
        "title": "Replica · Room 0（客厅精装）",
    },
}


def _check_vllm_reachable(api_base: str) -> bool:
    if not api_base:
        return False
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{api_base.rstrip('/')}/models", timeout=3.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def _compute_scene_stage4_metrics(
    stage2_dir: Path,
    stage4_dir: Path,
    stage5_dir: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Compute standardized Stage 4/5 metrics (QA count, MV IoU, 3D RGB-D Chamfer, In5cm, Aniso)."""
    manifest_objs = json.loads(manifest_path.read_text(encoding="utf-8")).get("objects", [])
    by_id_m = {str(m["instance_id"]): m for m in manifest_objs}

    qa_p = stage4_dir / "qa_report.json"
    qa_rep = json.loads(qa_p.read_text(encoding="utf-8")) if qa_p.is_file() else {}
    accepted_ids = set(qa_rep.get("accepted_ids") or [])

    s5_sg_p = stage5_dir / "scene_map" / "scene_graph.json"
    s5_objs = []
    if s5_sg_p.is_file():
        s5_objs = json.loads(s5_sg_p.read_text(encoding="utf-8")).get("objects", [])
    s5_complete = [o for o in s5_objs if (o.get("extra") or {}).get("is_complete_mesh")]

    loc_root = stage4_dir / "localized"
    all_ious: list[float] = []
    acc_ious: list[float] = []
    acc_chfs: list[float] = []
    acc_in5: list[float] = []
    acc_aniso: list[float] = []
    per_obj: dict[str, dict[str, Any]] = {}

    for pose_p in sorted(loc_root.glob("*/pose_result.json")):
        d = json.loads(pose_p.read_text(encoding="utf-8"))
        iid = str(d.get("instance_id") or pose_p.parent.name)
        iou = float(d.get("final_multiview_mask_iou", 0.0))
        all_ious.append(iou)
        is_acc = (iid in accepted_ids) if accepted_ids else any(o["instance_id"] == iid for o in s5_complete)

        scales = np.asarray(d.get("scales_applied", [1.0, 1.0, 1.0]), dtype=np.float64)
        aniso = float(np.std(np.log(np.clip(scales, 1e-3, 1e3))))

        chf_mm = None
        in5 = None
        w_glb = Path(str(d.get("world_mesh_glb") or ""))
        if not w_glb.is_file():
            # Fallback to local file in pose_p's dir (in case moved to backup!)
            cands = list(pose_p.parent.glob("*_world.glb")) + list(pose_p.parent.glob("world_mesh.glb"))
            if cands:
                w_glb = cands[0]
        s2_ply_str = (by_id_m.get(iid) or {}).get("stage2_ply")
        s2_ply = Path(s2_ply_str) if s2_ply_str else None
        if s2_ply is not None and not s2_ply.is_absolute():
            s2_ply = REPO_ROOT / s2_ply
        if w_glb.is_file() and s2_ply is not None and s2_ply.is_file():
            try:
                wm = trimesh.load(str(w_glb), force="mesh", process=False)
                pc = trimesh.load(str(s2_ply), process=False)
                pts = np.asarray(pc.vertices, dtype=np.float64)
                if isinstance(wm, trimesh.Trimesh) and len(wm.vertices) >= 12 and len(pts) >= 20:
                    if len(pts) > 1500:
                        pts = pts[np.linspace(0, len(pts) - 1, 1500, dtype=int)]
                    surf_pts, _ = trimesh.sample.sample_surface(wm, 5000)
                    dists, _ = cKDTree(surf_pts).query(pts, k=1)
                    chf_mm = float(np.median(dists) * 1000.0)
                    in5 = float(np.mean(dists <= 0.05))
            except Exception:
                pass

        per_obj[iid] = {
            "accepted": bool(is_acc),
            "mv_iou": round(iou, 4),
            "chamfer_med_mm": round(chf_mm, 1) if chf_mm is not None else None,
            "inlier_5cm": round(in5, 4) if in5 is not None else None,
            "aniso": round(aniso, 4),
        }
        if is_acc:
            acc_ious.append(iou)
            acc_aniso.append(aniso)
            if chf_mm is not None:
                acc_chfs.append(chf_mm)
            if in5 is not None:
                acc_in5.append(in5)

    gen_counts: dict[str, int] = {}
    for o in s5_complete:
        g = str((o.get("extra") or {}).get("stage4_generator") or "Hunyuan3D-2.1")
        gen_counts[g] = gen_counts.get(g, 0) + 1

    return {
        "n_manifest": len(manifest_objs),
        "n_localized": len(all_ious),
        "qa_accepted": int(qa_rep.get("accepted_count", len(acc_ious))),
        "s5_total_objects": len(s5_objs),
        "s5_complete_objects": len(s5_complete),
        "all_mean_iou": round(float(np.mean(all_ious)), 4) if all_ious else 0.0,
        "all_median_iou": round(float(np.median(all_ious)), 4) if all_ious else 0.0,
        "acc_mean_iou": round(float(np.mean(acc_ious)), 4) if acc_ious else 0.0,
        "acc_median_iou": round(float(np.median(acc_ious)), 4) if acc_ious else 0.0,
        "acc_mean_chamfer_mm": round(float(np.mean(acc_chfs)), 1) if acc_chfs else 0.0,
        "acc_median_chamfer_mm": round(float(np.median(acc_chfs)), 1) if acc_chfs else 0.0,
        "acc_mean_inlier_5cm": round(float(np.mean(acc_in5)), 4) if acc_in5 else 0.0,
        "acc_mean_aniso": round(float(np.mean(acc_aniso)), 4) if acc_aniso else 0.0,
        "generator_counts": gen_counts,
        "per_object": per_obj,
    }


def _collect_cam_xyz_from_bundles(stage4_dir: Path) -> np.ndarray:
    cams: list[np.ndarray] = []
    seen_fids: set[str] = set()
    for bp in sorted((stage4_dir / "inputs").glob("*/views_bundle.json")):
        try:
            b = json.loads(bp.read_text(encoding="utf-8"))
            for v in b.get("views") or []:
                fid = str(v.get("frame_id") or v.get("frame_idx") or "")
                if fid in seen_fids:
                    continue
                if "T_c2w" in v:
                    seen_fids.add(fid)
                    cams.append(np.asarray(v["T_c2w"], dtype=np.float64)[:3, 3])
        except Exception:
            continue
    return np.asarray(cams, dtype=np.float64) if cams else np.zeros((1, 3), dtype=np.float64)


def _merge_and_profile_stage3(
    stage4_map: SceneMap,
    stage4_dir: Path,
    old_s5_map_dir: Path,
    *,
    api_base: str,
    api_model: str,
    vlm_model_dir: Path,
    enable_valuation: bool = True,
    currency: str = "CNY",
) -> tuple[int, int, str]:
    """Reuse existing Qwen4 Stage 3 profiles/valuations for unchanged objects and profile new rescues live."""
    stage4_map_dir = stage4_dir / "scene_map"
    in_root = stage4_dir / "inputs"
    thumbs_dir = stage4_map_dir / "assets" / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    old_by_id: dict[str, Any] = {}
    old_thumbs_dir = old_s5_map_dir / "assets" / "thumbs"
    if (old_s5_map_dir / "scene_graph.json").is_file():
        old_map = SceneMap.load(old_s5_map_dir)
        old_by_id = {o.instance_id: o for o in old_map.objects}

    reused_cnt = 0
    need_profile: list[Any] = []
    need_valuation: list[Any] = []

    for obj in stage4_map.objects:
        # Ensure thumbnail exists (reuse or build from views_bundle)
        dst_thumb = thumbs_dir / f"{obj.instance_id}.jpg"
        src_thumb = old_thumbs_dir / f"{obj.instance_id}.jpg"
        if src_thumb.is_file():
            shutil.copy2(src_thumb, dst_thumb)
        else:
            bp = in_root / obj.instance_id / "views_bundle.json"
            if bp.is_file():
                try:
                    imgs = build_object_visual_prompt_images(bp, max_crops=2, crop_target_size=512)
                    if imgs:
                        (imgs[1] if len(imgs) >= 2 else imgs[0]).convert("RGB").save(dst_thumb, format="JPEG", quality=93)
                except Exception:
                    pass

        old_o = old_by_id.get(obj.instance_id)
        old_has_vlm = bool(
            old_o is not None
            and (
                (old_o.extra or {}).get("name_zh")
                or (old_o.profile.fine_grained_name and old_o.profile.fine_grained_name != old_o.profile.category)
            )
        )
        if old_has_vlm:
            # Carry over Qwen4 semantic profile + bilingual extra fields while keeping new Hybrid-A geometry metadata!
            obj.profile.fine_grained_name = old_o.profile.fine_grained_name
            obj.profile.brand = old_o.profile.brand
            obj.profile.contents = old_o.profile.contents
            obj.profile.volume_estimate = old_o.profile.volume_estimate
            obj.profile.material = old_o.profile.material
            obj.profile.color = list(old_o.profile.color or [])
            obj.profile.state = old_o.profile.state
            obj.profile.spatial_relation = old_o.profile.spatial_relation
            obj.profile.ocr_text = list(old_o.profile.ocr_text or [])
            obj.profile.front_view_image_index = old_o.profile.front_view_image_index
            obj.profile.confidence = old_o.profile.confidence
            obj.profile.source = old_o.profile.source
            if old_o.profile.description and not old_o.profile.description.startswith("Stage 4 complete 3D mesh"):
                obj.profile.description = old_o.profile.description
            if old_o.profile.price_estimate is not None:
                obj.profile.price_estimate = old_o.profile.price_estimate
            elif enable_valuation:
                need_valuation.append(obj)
            for k in (
                "name_zh",
                "description_zh",
                "summary_zh",
                "tags_zh",
                "vlm_model",
                "stage3_model",
                "usage_zh",
                "brand_zh",
                "color_zh",
                "material_zh",
            ):
                if k in (old_o.extra or {}):
                    obj.extra[k] = old_o.extra[k]
            reused_cnt += 1
        else:
            need_profile.append(obj)
            if enable_valuation:
                need_valuation.append(obj)

    newly_profiled = 0
    model_tag = api_model

    if need_profile or need_valuation:
        live_api = api_base if _check_vllm_reachable(api_base) else ""
        if live_api:
            print(
                f"[stage3_delta] Using standing Qwen4 API {live_api} for "
                f"{len(need_profile)} new profiles + {len(need_valuation)} valuations (reused {reused_cnt}).",
                flush=True,
            )
            profiler = OpenAIVLMObjectProfiler(live_api, api_model, reasoning_effort="off")
            if need_profile:
                def _prof_one(obj):
                    bp = in_root / obj.instance_id / "views_bundle.json"
                    imgs = build_object_visual_prompt_images(bp, max_crops=2, crop_target_size=512) if bp.is_file() else []
                    if not imgs:
                        return False
                    hints = compute_spatial_neighbors(stage4_map, obj)
                    parsed, _ = profiler.profile_object(obj, imgs, hints, max_new_tokens=512)
                    if parsed:
                        apply_profile_update(obj, parsed, api_model)
                        return True
                    return False

                with ThreadPoolExecutor(max_workers=min(6, len(need_profile))) as pool:
                    futs = {pool.submit(_prof_one, o): o for o in need_profile}
                    for fut in as_completed(futs):
                        try:
                            if fut.result():
                                newly_profiled += 1
                        except Exception as exc:
                            print(f"[stage3_delta] Warning: profile failed for {futs[fut].instance_id}: {exc}", flush=True)

            if enable_valuation and need_valuation:
                valuator = OpenAIVLMObjectValuator(live_api, api_model, reasoning_effort="low")
                scene_ctx = build_scene_context_line(stage4_map)

                def _val_one(obj):
                    if is_architectural_fixture(obj):
                        return make_fixture_price_estimate(obj, currency=currency)
                    imgs, _ = collect_valuation_images(obj, stage4_map_dir, stage4_dir=stage4_dir, max_crops=2)
                    pe, _, _ = valuator.estimate_object(obj, imgs, scene_ctx, currency=currency)
                    return pe

                with ThreadPoolExecutor(max_workers=min(4, len(need_valuation))) as pool:
                    vfuts = {pool.submit(_val_one, o): o for o in need_valuation}
                    for fut in as_completed(vfuts):
                        try:
                            vfuts[fut].profile.price_estimate = fut.result()
                        except Exception as exc:
                            print(f"[stage3_delta] Warning: valuation failed for {vfuts[fut].instance_id}: {exc}", flush=True)
        else:
            print(
                f"[stage3_delta] Standing Qwen4 API unreachable; skipped {len(need_profile)} new profiles "
                f"(reused {reused_cnt} existing Qwen4 profiles).",
                flush=True,
            )

    stage4_map.metadata = dict(stage4_map.metadata or {})
    stage4_map.metadata["stage3_model"] = model_tag
    stage4_map.metadata["stage3_profiled_count"] = reused_cnt + newly_profiled
    stage4_map.metadata["stage3_total_count"] = len(stage4_map.objects)
    stage4_map.save(stage4_map_dir)
    return reused_cnt, newly_profiled, model_tag


def rerun_one_scene(
    scene_id: str,
    spec: dict[str, str],
    *,
    cmp_root: Path,
    api_base: str,
    api_model: str,
    allow_multigpu: bool = True,
    resume_stage4: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    stage2_dir = (REPO_ROOT / spec["stage2_dir"]).resolve()
    stage4_dir = (REPO_ROOT / spec["stage4_dir"]).resolve()
    stage5_dir = (REPO_ROOT / spec["stage5_dir"]).resolve()
    manifest_path = stage4_dir / "manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest for {scene_id}: {manifest_path}")

    print(f"\n==================== RE-RUNNING {scene_id} (Hybrid A) ====================", flush=True)

    # 1. Snapshot BEFORE baseline (only once so re-runs don't clobber original Hunyuan3D-2.1 baseline!)
    before_dir = cmp_root / "before" / scene_id
    before_metrics_p = before_dir / "metrics.json"
    backup_s4 = stage4_dir / "_backup_hunyuan21"

    if not before_metrics_p.is_file():
        before_dir.mkdir(parents=True, exist_ok=True)
        before_metrics = _compute_scene_stage4_metrics(stage2_dir, stage4_dir, stage5_dir, manifest_path)
        before_metrics_p.write_text(json.dumps(before_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        for fn in ("stage5_3d_overview.jpg", "stage5_floorplan_blueprint.png", "stage5_report.json"):
            src = stage5_dir / fn
            if src.is_file():
                shutil.copy2(src, before_dir / fn)
        if (stage4_dir / "qa_report.json").is_file():
            shutil.copy2(stage4_dir / "qa_report.json", before_dir / "qa_report.json")
        if (stage5_dir / "scene_map" / "scene_graph.json").is_file():
            shutil.copy2(stage5_dir / "scene_map" / "scene_graph.json", before_dir / "stage5_scene_graph.json")
        print(
            f"[{scene_id}] Snapshotted BEFORE baseline: QA={before_metrics['qa_accepted']}/{before_metrics['n_manifest']}, "
            f"IoU={before_metrics['acc_mean_iou']:.3f}/{before_metrics['acc_median_iou']:.3f}, "
            f"Chf={before_metrics['acc_mean_chamfer_mm']:.1f}mm, In5={before_metrics['acc_mean_inlier_5cm']*100:.1f}%",
            flush=True,
        )
    else:
        before_metrics = json.loads(before_metrics_p.read_text(encoding="utf-8"))

    # Snapshot old stage5 metadata & scene_map backup path for Stage 3 reuse
    old_meta: dict[str, Any] = {}
    old_s5_map_dir = stage5_dir / "scene_map"
    if (old_s5_map_dir / "scene_graph.json").is_file():
        old_meta = json.loads((old_s5_map_dir / "scene_graph.json").read_text(encoding="utf-8")).get("metadata") or {}

    # Move previous Hunyuan3D-2.1 Stage 4 artifacts into _backup_hunyuan21/ so Hybrid A runs 100% fresh!
    if resume_stage4 and (stage4_dir / "scene_map" / "scene_graph.json").is_file() and (stage4_dir / "qa_report.json").is_file():
        print(f"[{scene_id}] Resuming from completed Hybrid A Stage 4 in {stage4_dir}...", flush=True)
        # Re-export cleanly with fixed generator provenance metadata if fallback_triposg exists
        from scenedex.pipeline.stage4_pipeline import export_stage4_qa_scene_map
        gm_p = stage4_dir / "generated_meshes" / "gen_metadata.json"
        if gm_p.is_file():
            gm = json.loads(gm_p.read_text(encoding="utf-8"))
            for pose_p in (stage4_dir / "localized").glob("*/pose_result.json"):
                pm = json.loads(pose_p.read_text(encoding="utf-8"))
                if pm.get("fallback_promoted"):
                    iid_p = str(pm["instance_id"])
                    gm.setdefault(iid_p, {})["generator"] = "TripoSG(fallback)"
                    gm[iid_p]["fallback_promoted"] = True
            gm_p.write_text(json.dumps(gm, indent=2, ensure_ascii=False), encoding="utf-8")
            for sp in (stage4_dir / "generated_meshes").glob("_gen_metadata_shard_*.json"):
                sp.unlink(missing_ok=True)
        stage4_map = export_stage4_qa_scene_map(
            stage2_map_dir=stage2_dir,
            stage4_dir=stage4_dir,
            qa_report_path=stage4_dir / "qa_report.json",
            min_iou=0.35,
            bake_hd_uv=True,
        )
        qa_r = json.loads((stage4_dir / "qa_report.json").read_text(encoding="utf-8"))
        ious = [float((o.extra or {}).get("stage4_mv_mask_iou", 0.0)) for o in stage4_map.objects]
        s4_summary = {
            "backend": "hybrid_a",
            "attempted": len(json.loads(manifest_path.read_text(encoding="utf-8")).get("objects", [])),
            "generated": len(list((stage4_dir / "generated_meshes").glob("*.glb"))),
            "localized": len(list((stage4_dir / "localized").glob("*/pose_result.json"))),
            "qa_accepted": qa_r.get("accepted_count", len(stage4_map.objects)),
            "qa_rejected": qa_r.get("rejected_count", 0),
            "exported_objects": len(stage4_map.objects),
            "hd_uv_baked": int((stage4_map.metadata or {}).get("stage4_hd_uv_count", 0)),
            "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
            "generator_counts": dict((stage4_map.metadata or {}).get("stage4_generator_counts") or {}),
            "elapsed_s": 0.0,
        }
    else:
        if not backup_s4.exists():
            backup_s4.mkdir(parents=True, exist_ok=True)
            for name in ("generated_meshes", "localized", "qa_report.json", "scene_map", "fallback_triposg"):
                src = stage4_dir / name
                if src.exists():
                    shutil.move(str(src), str(backup_s4 / name))
        else:
            # Clean previous Hybrid A attempt if re-running
            for name in ("generated_meshes", "localized", "qa_report.json", "scene_map", "fallback_triposg"):
                src = stage4_dir / name
                if src.is_dir():
                    shutil.rmtree(src)
                elif src.is_file():
                    src.unlink()

        # 2. Run production Hybrid A Stage 4 pipeline!
        stage4_map, s4_summary = run_stage4_from_manifest(
            stage2_dir=stage2_dir,
            stage4_dir=stage4_dir,
            manifest_path=manifest_path,
            stage4_backend="hybrid_a",
            hunyuan_steps=30,
            hunyuan_octree_res=256,
            triposg_steps=50,
            enable_triposg_fallback=True,
            allow_multigpu=allow_multigpu,
        )

    # 3. Carry over Stage 3 Qwen4 profiles + live profile/valuate any newly rescued objects
    reused_vlm, new_vlm, vlm_tag = _merge_and_profile_stage3(
        stage4_map,
        stage4_dir,
        old_s5_map_dir,
        api_base=api_base,
        api_model=api_model,
        vlm_model_dir=DEFAULT_QWEN4_MODEL_DIR,
        enable_valuation=True,
    )

    # 4. Re-run Stage 5 (reuses cached SpatialLM architectural shell, rebuilds complete HD GLB + 3D overview + blueprint!)
    ply_path = stage5_dir / "room_rgbd_fused.ply"
    if not ply_path.is_file():
        ply_path = stage2_dir / "assets" / "scene_pointcloud.ply"
    pc = trimesh.load(str(ply_path), process=False)
    pts = np.asarray(pc.vertices, dtype=np.float32)
    cols = np.asarray(pc.colors, dtype=np.uint8)[:, :3]
    cam_xyz = _collect_cam_xyz_from_bundles(stage4_dir)

    src_type = str(old_meta.get("source_type") or spec["source_type"])
    old_geom = str(old_meta.get("geometry_model") or "")
    if old_geom and "Hunyuan3D-2.1" in old_geom:
        new_geom = old_geom.replace("Hunyuan3D-2.1", "Hybrid-A (Hunyuan3D-Omni + TripoSG)")
    else:
        prefix = {
            "arkitscenes": "ARKit LiDAR",
            "phone_video": "DA3-LARGE-1.1",
            "replica": "Replica RGB-D",
            "mushroom": "MuSHRoom",
        }.get(src_type, "RGB-D")
        new_geom = f"{prefix} + SpatialLM1.1 + Hybrid-A (Hunyuan3D-Omni + TripoSG) + Metric6D + HD UV 贴图"

    extra_meta = {
        "source_type": src_type,
        "title": old_meta.get("title") or spec["title"],
        "geometry_model": new_geom,
        "pipeline_version": "unified_v2_hybrid_a",
        "stage3_model": vlm_tag,
        "stage3_profiled_count": reused_vlm + new_vlm,
        "stage3_total_count": len(stage4_map.objects),
        "stage4_summary": s4_summary,
    }
    for keep_k in ("video_start_ts", "video_duration_s", "da3_geometry", "mushroom_sensor"):
        if keep_k in old_meta:
            extra_meta[keep_k] = old_meta[keep_k]

    src_video = stage5_dir / "source_video.mp4"
    prev_grid = stage5_dir / "preview_grid.jpg"
    s5_report = run_stage5_pipeline(
        stage2_map_path=stage2_dir / "scene_graph.json",
        stage4_map_dir=stage4_dir / "scene_map",
        pts=pts,
        cols=cols,
        cam_xyz=cam_xyz,
        out_dir=stage5_dir,
        scene_type=str(old_meta.get("scene_type") or "indoor"),
        stage4_inputs_dir=stage4_dir / "inputs",
        source_video=src_video if src_video.is_file() else None,
        preview_grid=prev_grid if prev_grid.is_file() else None,
        fused_ply_path=ply_path,
        extra_metadata=extra_meta,
        force_spatiallm=False,
    )

    # Refresh Stage 3.5 valuation summary if prices are present
    final_map_dir = stage5_dir / "scene_map"
    final_map = SceneMap.load(final_map_dir)
    if any(o.profile.price_estimate is not None for o in final_map.objects):
        for obj in final_map.objects:
            if obj.profile.price_estimate is None and is_architectural_fixture(obj):
                obj.profile.price_estimate = make_fixture_price_estimate(obj, currency="CNY")
        val_summary = summarize_scene_valuation(final_map, currency="CNY", mode="offline_vlm", model_name=vlm_tag)
        final_map.metadata = dict(final_map.metadata or {})
        final_map.metadata["valuation_summary"] = val_summary
        final_map.save(final_map_dir)
        val_dir = stage5_dir / "valuation"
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
                            "price_estimate": o.profile.price_estimate.model_dump(mode="json")
                            if o.profile.price_estimate
                            else None,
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

    # 5. Compute AFTER metrics & save side-by-side snapshot
    after_dir = cmp_root / "after" / scene_id
    after_dir.mkdir(parents=True, exist_ok=True)
    after_metrics = _compute_scene_stage4_metrics(stage2_dir, stage4_dir, stage5_dir, manifest_path)
    after_metrics["stage4_summary"] = s4_summary
    after_metrics["rerun_elapsed_s"] = round(time.perf_counter() - t0, 1)
    (after_dir / "metrics.json").write_text(json.dumps(after_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    for fn in ("stage5_3d_overview.jpg", "stage5_floorplan_blueprint.png", "stage5_report.json"):
        src = stage5_dir / fn
        if src.is_file():
            shutil.copy2(src, after_dir / fn)
    if (stage4_dir / "qa_report.json").is_file():
        shutil.copy2(stage4_dir / "qa_report.json", after_dir / "qa_report.json")

    print(
        f"[{scene_id}] DONE in {after_metrics['rerun_elapsed_s']}s | "
        f"QA: {before_metrics['qa_accepted']} -> {after_metrics['qa_accepted']} | "
        f"IoU(acc): {before_metrics['acc_mean_iou']:.3f} -> {after_metrics['acc_mean_iou']:.3f} | "
        f"Chf(mm): {before_metrics['acc_mean_chamfer_mm']:.1f} -> {after_metrics['acc_mean_chamfer_mm']:.1f} | "
        f"In5cm: {before_metrics['acc_mean_inlier_5cm']*100:.1f}% -> {after_metrics['acc_mean_inlier_5cm']*100:.1f}% | "
        f"Aniso: {before_metrics['acc_mean_aniso']:.3f} -> {after_metrics['acc_mean_aniso']:.3f} | "
        f"Gens: {s4_summary.get('generator_counts')}",
        flush=True,
    )
    return {"scene_id": scene_id, "before": before_metrics, "after": after_metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=list(FLAGSHIP_SCENES.keys()),
        choices=list(FLAGSHIP_SCENES.keys()),
        help="Flagship scenes to re-run with Hybrid A.",
    )
    parser.add_argument(
        "--cmp-root",
        type=Path,
        default=REPO_ROOT / "result" / "hybrid_a_rerun_comparison",
    )
    parser.add_argument("--api-base", type=str, default="http://127.0.0.1:38611/v1")
    parser.add_argument("--api-model", type=str, default=DEFAULT_QWEN4_MODEL_NAME)
    parser.add_argument("--no-multigpu", action="store_true")
    parser.add_argument("--resume-stage4", action="store_true", help="Reuse completed Hybrid A Stage 4 output and finish Stage 3+5.")
    args = parser.parse_args()

    results = []
    for sid in args.scenes:
        res = rerun_one_scene(
            sid,
            FLAGSHIP_SCENES[sid],
            cmp_root=args.cmp_root,
            api_base=args.api_base,
            api_model=args.api_model,
            allow_multigpu=not args.no_multigpu,
            resume_stage4=args.resume_stage4,
        )
        results.append(res)

    # Save combined comparison summary
    sum_p = args.cmp_root / "comparison_summary.json"
    existing: dict[str, Any] = {}
    if sum_p.is_file():
        try:
            existing = json.loads(sum_p.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    for r in results:
        existing[r["scene_id"]] = {
            "before": {k: v for k, v in r["before"].items() if k != "per_object"},
            "after": {k: v for k, v in r["after"].items() if k != "per_object"},
        }
    sum_p.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved comparison summary to {sum_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
