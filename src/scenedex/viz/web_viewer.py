"""Interactive Multi-Scene 3D Scene Map Viewer & Semantic Editor backend (stdlib ThreadingHTTPServer).

Serves the offline Three.js 3D Studio UI, Stage 5 architectural + furniture GLBs,
object close-up thumbnails, HTTP Range-streamed source/AR videos, and live validated REST
endpoints to inspect, edit, reset, or delete object semantic profiles persisted directly
to each scene's `scene_graph.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import math
import mimetypes
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image, ImageDraw

from scenedex.pipeline.job_manager import JobManager
from scenedex.pipeline.online_price_search import build_price_search_query, search_online_prices
from scenedex.pipeline.stage3_5_valuation import (
    derive_retail_size_spec,
    revalue_object_offline,
    sanitize_price_estimate,
    summarize_scene_valuation,
)
from scenedex.pipeline.stage3_profiler import obb_world_wdh_cm
from scenedex.schema import ObjectInstance, PriceEstimate, PriceMatchCandidate, SceneMap

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _parse_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        parts = [p.strip() for p in val.replace("，", ",").replace("；", ",").replace(";", ",").split(",")]
        return [p for p in parts if p]
    return []


def _clean_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s and s.lower() not in {"null", "none"} else None


def _infer_room_type_zh(scene_map: SceneMap) -> str:
    meta = scene_map.metadata or {}
    st = str(meta.get("scene_type") or "").strip().lower()
    if st == "retail":
        return "货架商品"
    if st == "tabletop":
        return "桌面场景"
    cats = {o.profile.category.strip().lower() for o in scene_map.objects}
    has_kitchen = bool(cats & {"stove", "oven", "microwave", "range hood", "refrigerator", "toaster", "countertop"})
    has_living = bool(cats & {"sofa", "couch", "coffee table", "tv"})
    has_bed = bool(cats & {"bed", "pillow", "nightstand"})
    has_bath = bool(cats & {"toilet", "bathtub", "shower"})
    has_desk = bool(cats & {"desk", "monitor", "computer", "laptop", "3d printer", "printer"})
    has_dining = bool(cats & {"dining table", "table"})

    if has_kitchen and has_living:
        return "客餐厅/厨房"
    if has_bath:
        return "卫浴空间"
    if has_bed and has_desk:
        return "卧室/书房"
    if has_bed:
        return "卧室"
    if has_kitchen:
        return "厨房/餐厅"
    if has_living:
        return "客厅"
    if has_desk:
        return "书房/办公"
    if has_dining:
        return "餐厅/起居"
    return "室内家居"


def _compute_room_bounds_manhattan(scene_map: SceneMap) -> dict[str, float]:
    meta = scene_map.metadata or {}
    theta_deg = float(meta.get("stage5_manhattan_yaw_deg", 0.0))
    theta = math.radians(theta_deg)
    z_floor = float(meta.get("stage5_floor_z_m", -1.2))
    z_ceil = float(meta.get("stage5_ceiling_z_m", 1.2))

    c, s = math.cos(theta), math.sin(theta)
    pts_xy: list[tuple[float, float]] = []
    for st in scene_map.structures:
        if st.label in {"floor", "wall"} and st.polygon_3d:
            for p in st.polygon_3d:
                mx = c * float(p[0]) + s * float(p[1])
                my = -s * float(p[0]) + c * float(p[1])
                pts_xy.append((mx, my))
    if not pts_xy:
        for gl in scene_map.ground_lines:
            if gl.line_id == "floor_perimeter" and gl.points_3d:
                for p in gl.points_3d:
                    mx = c * float(p[0]) + s * float(p[1])
                    my = -s * float(p[0]) + c * float(p[1])
                    pts_xy.append((mx, my))
    if not pts_xy:
        for obj in scene_map.objects:
            ctr = obj.obb.center
            mx = c * float(ctr[0]) + s * float(ctr[1])
            my = -s * float(ctr[0]) + c * float(ctr[1])
            pts_xy.append((mx, my))

    if pts_xy:
        xs = [p[0] for p in pts_xy]
        ys = [p[1] for p in pts_xy]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
    else:
        x0, x1, y0, y1 = -2.5, 2.5, -2.5, 2.5

    return {
        "x0": round(x0, 3),
        "x1": round(x1, 3),
        "y0": round(y0, 3),
        "y1": round(y1, 3),
        "cx": round(0.5 * (x0 + x1), 3),
        "cy": round(0.5 * (y0 + y1), 3),
        "span_x": round(max(1.5, x1 - x0), 3),
        "span_y": round(max(1.5, y1 - y0), 3),
        "z_floor": round(z_floor, 3),
        "z_ceil": round(z_ceil, 3),
        "theta": round(theta, 6),
    }


class SceneMapStore:
    """Thread-safe wrapper over one scene's `scene_graph.json` supporting validated edits & reset."""

    def __init__(self, stage5_dir: Path, source_video: Path | None = None) -> None:
        self.stage5_dir = stage5_dir.resolve()
        self.map_dir = self.stage5_dir / "scene_map"
        self.glb_path = self.stage5_dir / "scene_stage5_complete.glb"
        self.thumbs_dir = self.map_dir / "assets" / "thumbs"
        self._lock = threading.RLock()
        self._scene_map = SceneMap.load(self.map_dir)
        self.scene_id = str(self._scene_map.scene_id)
        self.stage4_inputs_dir = self.stage5_dir.parent / f"stage4_{self.scene_id}" / "inputs"
        self.video_files: dict[str, tuple[str, Path]] = {}
        self._discover_videos(source_video)
        self._video_start_ts: float | None = self._infer_video_start_ts()

    def _discover_videos(self, source_video: Path | None) -> None:
        self.video_files.clear()
        src_candidates = [source_video] if source_video is not None else [
            self.stage5_dir / "source_video.mp4",
            self.stage5_dir / "raw_video.mp4",
        ]
        for p in src_candidates:
            if p is not None and p.is_file():
                self.video_files["source"] = ("原始实拍", p.resolve())
                break
        ar_path = self.stage5_dir / "ar_stage5_structure_elevations.mp4"
        if ar_path.is_file():
            self.video_files["ar"] = ("AR 标注", ar_path.resolve())

    def refresh_assets(self) -> None:
        with self._lock:
            self._discover_videos(None)

    def _infer_video_start_ts(self) -> float | None:
        meta = self._scene_map.metadata or {}
        if meta.get("video_start_ts") is not None:
            try:
                return float(meta["video_start_ts"])
            except (TypeError, ValueError):
                pass
        all_ts: list[float] = []
        for obj in self._scene_map.objects:
            for fid in obj.observed_frame_ids or []:
                try:
                    all_ts.append(float(fid))
                except (TypeError, ValueError):
                    pass
        return (min(all_ts) - 1.5) if all_ts else None

    def _best_video_time_s(self, obj: ObjectInstance) -> float | None:
        if self._video_start_ts is None or not obj.observed_frame_ids:
            return None
        vals: list[float] = []
        for fid in obj.observed_frame_ids:
            try:
                vals.append(float(fid))
            except (TypeError, ValueError):
                pass
        if not vals:
            return None
        vals.sort()
        mid = vals[len(vals) // 2]
        return round(max(0.0, mid - self._video_start_ts), 1)

    def _load_diverse_views(self, instance_id: str, max_views: int = 6) -> list[dict[str, Any]]:
        bundle_candidates = [
            self.map_dir / "assets" / "views" / instance_id / "views_bundle.json",
            self.stage4_inputs_dir / instance_id / "views_bundle.json",
        ]
        bundle_p = next((p for p in bundle_candidates if p.is_file()), None)
        if bundle_p is None:
            return []
        try:
            raw_views = json.loads(bundle_p.read_text(encoding="utf-8")).get("views", [])
        except Exception:
            return []
        repo_root = self.stage5_dir.parent.parent
        valid: list[dict[str, Any]] = []
        for v in raw_views:
            raw_rp = Path(str(v.get("rgb_path", "")))
            if raw_rp.is_absolute():
                rp = raw_rp
            else:
                rp_map = (self.map_dir / raw_rp).resolve()
                rp = rp_map if rp_map.is_file() else (repo_root / raw_rp).resolve()
            if rp.is_file():
                item = dict(v)
                item["_resolved_rgb"] = rp
                valid.append(item)
        if len(valid) <= max_views:
            return valid
        chosen = [valid[0]]
        pool = valid[1:]
        while len(chosen) < max_views and pool:
            c_az = [float(c.get("azim_deg", 0.0)) for c in chosen]
            best_i = max(
                range(len(pool)),
                key=lambda i: min(abs(float(pool[i].get("azim_deg", 0.0)) - a) for a in c_az),
            )
            chosen.append(pool.pop(best_i))
        return chosen

    def get_object_photos(self, instance_id: str, scoped: bool = False) -> dict[str, Any]:
        asset_prefix = f"/scene_assets/by_scene/{self.scene_id}" if scoped else "/scene_assets"
        views = self._load_diverse_views(instance_id, max_views=6)
        photos: list[dict[str, Any]] = []
        if views:
            for idx, v in enumerate(views):
                dist_m = float(v.get("dist_m", 0.0))
                tag = "最佳视角" if idx == 0 else f"视角 {idx + 1}"
                if dist_m > 0:
                    tag += f" · {dist_m:.1f}m"
                photos.append(
                    {
                        "index": idx,
                        "label": tag,
                        "frame_id": str(v.get("frame_id", "")),
                        "dist_m": round(dist_m, 2),
                        "crop_url": f"{asset_prefix}/object_photo/{instance_id}/{idx}/crop.jpg",
                        "frame_url": f"{asset_prefix}/object_photo/{instance_id}/{idx}/frame.jpg",
                    }
                )
        else:
            thumb = self.thumbs_dir / f"{instance_id}.jpg"
            if thumb.is_file():
                u = f"{asset_prefix}/thumbs/{instance_id}.jpg"
                photos.append({"index": 0, "label": "实拍参考图", "frame_id": "", "dist_m": 0.0, "crop_url": u, "frame_url": u})
        return {"instance_id": instance_id, "photos": photos}

    def render_object_photo_jpeg(self, instance_id: str, view_idx: int, mode: str) -> bytes | None:
        views = self._load_diverse_views(instance_id, max_views=6)
        if not views or view_idx < 0 or view_idx >= len(views):
            thumb = self.thumbs_dir / f"{instance_id}.jpg"
            return thumb.read_bytes() if thumb.is_file() else None

        v = views[view_idx]
        im = Image.open(v["_resolved_rgb"]).convert("RGB")
        W, H = im.size
        xyxy = v.get("xyxy") or [0, 0, W - 1, H - 1]
        x0, y0, x1, y1 = [int(round(float(c))) for c in xyxy]
        x0, y0 = max(0, min(W - 2, x0)), max(0, min(H - 2, y0))
        x1, y1 = max(x0 + 2, min(W - 1, x1)), max(y0 + 2, min(H - 1, y1))

        if mode == "crop":
            bw, bh = x1 - x0, y1 - y0
            pad_x = max(24, int(round(bw * 0.28)))
            pad_y = max(24, int(round(bh * 0.28)))
            cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            cx1, cy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
            out = im.crop((cx0, cy0, cx1, cy1))
            max_side = max(out.size)
            if 0 < max_side < 1024:
                scale = min(2.5, 1024.0 / max_side)
                out = out.resize((int(round(out.width * scale)), int(round(out.height * scale))), Image.Resampling.LANCZOS)
        else:
            out = im.copy()
            draw = ImageDraw.Draw(out)
            draw.rectangle([(x0, y0), (x1, y1)], outline=(235, 118, 42), width=3)
            cl = max(10, min(26, (x1 - x0) // 4, (y1 - y0) // 4))
            for sx, sy, dx, dy in (
                (x0, y0, cl, cl),
                (x1, y0, -cl, cl),
                (x0, y1, cl, -cl),
                (x1, y1, -cl, -cl),
            ):
                draw.line([(sx, sy), (sx + dx, sy)], fill=(255, 224, 150), width=4)
                draw.line([(sx, sy), (sx, sy + dy)], fill=(255, 224, 150), width=4)

        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=95, subsampling=0)
        return buf.getvalue()

    def _serialize_object(self, obj: ObjectInstance, asset_prefix: str) -> dict[str, Any]:
        d = obj.model_dump(mode="json")
        w_cm, d_cm, h_cm = obb_world_wdh_cm(obj)
        d["wdh_cm"] = [round(w_cm, 1), round(d_cm, 1), round(h_cm, 1)]
        d["corners_3d"] = [[round(float(c), 4) for c in pt] for pt in obj.obb.corners()]
        thumb = self.thumbs_dir / f"{obj.instance_id}.jpg"
        d["thumb_url"] = f"{asset_prefix}/thumbs/{obj.instance_id}.jpg" if thumb.is_file() else None
        d["best_video_time_s"] = self._best_video_time_s(obj)
        d["size_spec"] = derive_retail_size_spec(obj)
        d["suggested_price_query"] = build_price_search_query(obj)
        return d

    def _compute_live_valuation_summary(self, persist_to_metadata: bool = False) -> dict[str, Any] | None:
        sm = self._scene_map
        has_any = any(o.profile.price_estimate is not None for o in sm.objects)
        if not has_any:
            if persist_to_metadata and sm.metadata and "valuation_summary" in sm.metadata:
                meta = dict(sm.metadata)
                meta.pop("valuation_summary", None)
                sm.metadata = meta
            return None
        existing = (sm.metadata or {}).get("valuation_summary") or {}
        currency = str(existing.get("currency") or next(
            (o.profile.price_estimate.currency for o in sm.objects if o.profile.price_estimate is not None),
            "CNY",
        ))
        model_name = str(existing.get("model") or (sm.metadata or {}).get("stage3_model") or "Qwen4-35B-A3B-FP8")
        mode = str(existing.get("mode") or "offline_vlm")
        summary = summarize_scene_valuation(sm, currency=currency, mode=mode, model_name=model_name)
        if persist_to_metadata:
            meta = dict(sm.metadata or {})
            meta["valuation_summary"] = summary
            sm.metadata = meta
        return summary

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            self._discover_videos(None)
            sm = self._scene_map
            meta = sm.metadata or {}
            room_type = _infer_room_type_zh(sm)
            area = float(meta.get("stage5_room_area_m2", 0.0))
            n_objs = len(sm.objects)
            n_walls = int(meta.get("stage5_num_walls", sum(1 for s in sm.structures if s.label == "wall")))
            area_str = f"{area:.1f} m²" if area > 0 else ""
            title = str(meta.get("title") or "").strip()
            display_head = title if (title and title != sm.scene_id) else sm.scene_id
            src_tag = "📱 " if meta.get("source_type") == "phone_video" else ""
            val_sum = self._compute_live_valuation_summary(persist_to_metadata=False)
            val_med = (
                float(val_sum["movable_replacement_total"]["median"])
                if val_sum and val_sum.get("counts", {}).get("valued_movable_assets", 0) > 0
                else None
            )
            val_tag = f" · ≈¥{val_med:,.0f}" if val_med is not None and val_med > 0 else ""
            label = f"{src_tag}{display_head} · {room_type}" + (f" · {area_str}" if area_str else "") + f" ({n_objs}件{val_tag})"
            return {
                "scene_id": sm.scene_id,
                "title": title or sm.scene_id,
                "source_type": str(meta.get("source_type") or sm.dataset),
                "label": label,
                "room_type_zh": room_type,
                "area_m2": round(area, 2),
                "num_objects": n_objs,
                "num_walls": n_walls,
                "has_source_video": "source" in self.video_files,
                "has_ar_video": "ar" in self.video_files,
                "valuation_summary": val_sum,
            }

    def get_scene_payload(self, scoped: bool = False) -> dict[str, Any]:
        with self._lock:
            self._discover_videos(None)
            sm = self._scene_map
            asset_prefix = f"/scene_assets/by_scene/{sm.scene_id}" if scoped else "/scene_assets"
            videos = [
                {"id": vid, "label": label, "url": f"{asset_prefix}/video/{vid}.mp4"}
                for vid, (label, _) in self.video_files.items()
            ]
            glb_v = int(self.glb_path.stat().st_mtime) if self.glb_path.is_file() else 0
            val_sum = self._compute_live_valuation_summary(persist_to_metadata=False)
            return {
                "scene_id": sm.scene_id,
                "dataset": sm.dataset,
                "coordinate_frame": sm.coordinate_frame,
                "room_type_zh": _infer_room_type_zh(sm),
                "room_bounds_manhattan": _compute_room_bounds_manhattan(sm),
                "glb_url": f"{asset_prefix}/scene_stage5_complete.glb",
                "glb_version": glb_v,
                "videos": videos,
                "metadata": sm.metadata,
                "valuation_summary": val_sum,
                "structures": [s.model_dump(mode="json") for s in sm.structures],
                "ground_lines": [g.model_dump(mode="json") for g in sm.ground_lines],
                "objects": [self._serialize_object(o, asset_prefix) for o in sm.objects],
            }

    def export_raw_json(self) -> bytes:
        with self._lock:
            return json.dumps(
                self._scene_map.model_dump(mode="json"),
                indent=2,
                ensure_ascii=False,
            ).encode("utf-8")

    def _find_obj(self, instance_id: str) -> ObjectInstance | None:
        for obj in self._scene_map.objects:
            if obj.instance_id == instance_id:
                return obj
        return None

    def update_object(
        self,
        instance_id: str,
        patch: dict[str, Any],
        scoped: bool = False,
        *,
        vlm_api_base: str = "",
        vlm_api_model: str = "",
        revalue_fn: Callable[..., tuple[PriceEstimate, str]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, bool, str | None]:
        with self._lock:
            obj = self._find_obj(instance_id)
            if obj is None:
                raise KeyError(f"Unknown instance_id: {instance_id}")

            extra = dict(obj.extra or {})
            if "original_profile" not in extra:
                extra["original_profile"] = {
                    "profile": obj.profile.model_dump(mode="json"),
                    "mobility": obj.mobility,
                    "name_zh": extra.get("name_zh", ""),
                    "description_zh": extra.get("description_zh", ""),
                }

            p = obj.profile
            prev_semantic = (
                p.category,
                p.fine_grained_name,
                p.brand,
                tuple(p.ocr_text or ()),
                p.material,
                p.state,
                p.volume_estimate,
                p.description,
                obj.mobility,
                str(extra.get("name_zh") or ""),
                str(extra.get("description_zh") or ""),
            )
            prev_pe = p.price_estimate.model_dump(mode="json") if p.price_estimate is not None else None
            prev_currency = str((prev_pe or {}).get("currency") or "CNY")

            if "category" in patch and str(patch["category"]).strip():
                p.category = str(patch["category"]).strip()
            if "fine_grained_name" in patch and str(patch["fine_grained_name"]).strip():
                p.fine_grained_name = str(patch["fine_grained_name"]).strip()
            if "brand" in patch:
                p.brand = _clean_opt_str(patch["brand"])
            if "contents" in patch:
                p.contents = _clean_opt_str(patch["contents"])
            if "volume_estimate" in patch:
                p.volume_estimate = _clean_opt_str(patch["volume_estimate"])
            if "ocr_text" in patch:
                p.ocr_text = _parse_str_list(patch["ocr_text"])
            if "color" in patch:
                p.color = _parse_str_list(patch["color"])
            if "material" in patch:
                p.material = _clean_opt_str(patch["material"])
            if "state" in patch:
                p.state = _clean_opt_str(patch["state"])
            if "spatial_relation" in patch:
                p.spatial_relation = _clean_opt_str(patch["spatial_relation"])
            if "description" in patch:
                p.description = _clean_opt_str(patch["description"])
            if "mobility" in patch:
                mob = str(patch["mobility"]).strip().lower()
                if mob == "movable":
                    mob = "dynamic"
                if mob in {"static", "semi_static", "dynamic"}:
                    obj.mobility = mob  # type: ignore[assignment]
            if "name_zh" in patch:
                extra["name_zh"] = str(patch["name_zh"] or "").strip()
            if "description_zh" in patch:
                extra["description_zh"] = str(patch["description_zh"] or "").strip()

            next_semantic = (
                p.category,
                p.fine_grained_name,
                p.brand,
                tuple(p.ocr_text or ()),
                p.material,
                p.state,
                p.volume_estimate,
                p.description,
                obj.mobility,
                str(extra.get("name_zh") or ""),
                str(extra.get("description_zh") or ""),
            )
            semantic_changed = next_semantic != prev_semantic
            price_explicitly_changed = False
            revalued = False
            revalue_engine: str | None = None

            # Support full structured or flat form price_estimate updates (only when actually changed)
            if isinstance(patch.get("price_estimate"), dict):
                price_explicitly_changed = True
                raw_pe = dict(patch["price_estimate"])
                base_pe = dict(prev_pe or {})
                merged = {**base_pe, **raw_pe}
                raw_cands = merged.pop("matched_candidates", None)
                sanitized = sanitize_price_estimate(
                    merged,
                    currency=str(merged.get("currency") or "CNY"),
                    size_spec=merged.get("size_spec_used") or derive_retail_size_spec(obj),
                    model_name=str(merged.get("model") or "user_or_web_search"),
                    offline_mode=False,
                )
                if isinstance(raw_cands, list):
                    valid_cands = []
                    for rc in raw_cands[:10]:
                        if isinstance(rc, dict) and rc.get("title") and rc.get("price") is not None:
                            valid_cands.append(
                                PriceMatchCandidate(
                                    title=str(rc["title"])[:160],
                                    price=float(rc["price"]),
                                    currency=str(rc.get("currency") or sanitized.currency),
                                    url=_clean_opt_str(rc.get("url")),
                                    source=_clean_opt_str(rc.get("source")),
                                    visual_sim=float(rc["visual_sim"]) if rc.get("visual_sim") is not None else None,
                                )
                            )
                    sanitized.matched_candidates = valid_cands
                p.price_estimate = sanitized
            else:
                flat_price_keys = {
                    "price_low", "price_median", "price_high",
                    "price_resale_low", "price_resale_high",
                    "price_tier", "price_asset_class", "price_rationale",
                }
                if any(k in patch for k in flat_price_keys):
                    def _parse_opt_float(val: Any) -> float | None:
                        s = str(val if val is not None else "").strip()
                        return None if s == "" else float(s)

                    def _num_diff(new_v: float | None, old_v: Any) -> bool:
                        if new_v is None and old_v is None:
                            return False
                        if new_v is None or old_v is None:
                            return True
                        return abs(float(new_v) - float(old_v)) > 1e-3

                    num_map = {
                        "price_low": "replacement_low",
                        "price_median": "replacement_median",
                        "price_high": "replacement_high",
                        "price_resale_low": "resale_low",
                        "price_resale_high": "resale_high",
                    }
                    parsed_nums: dict[str, float | None] = {}
                    for fk, pk in num_map.items():
                        if fk in patch:
                            parsed_nums[pk] = _parse_opt_float(patch[fk])
                            if _num_diff(parsed_nums[pk], (prev_pe or {}).get(pk)):
                                price_explicitly_changed = True

                    if prev_pe is not None:
                        if "price_tier" in patch and str(patch["price_tier"]).strip() and str(patch["price_tier"]).strip() != str(prev_pe.get("pricing_tier") or ""):
                            price_explicitly_changed = True
                        if "price_asset_class" in patch and str(patch["price_asset_class"]).strip() and str(patch["price_asset_class"]).strip() != str(prev_pe.get("asset_class") or ""):
                            price_explicitly_changed = True
                        if "price_rationale" in patch and (_clean_opt_str(patch["price_rationale"]) or "") != (prev_pe.get("rationale") or ""):
                            price_explicitly_changed = True
                    elif "price_rationale" in patch and _clean_opt_str(patch["price_rationale"]):
                        price_explicitly_changed = True

                    if price_explicitly_changed:
                        base_pe = dict(prev_pe or {})
                        prev_cands = base_pe.pop("matched_candidates", [])
                        merged = {**base_pe, **parsed_nums}
                        if patch.get("price_tier"):
                            merged["pricing_tier"] = str(patch["price_tier"]).strip()
                        if patch.get("price_asset_class"):
                            merged["asset_class"] = str(patch["price_asset_class"]).strip()
                        if "price_rationale" in patch:
                            merged["rationale"] = _clean_opt_str(patch["price_rationale"])
                        sanitized = sanitize_price_estimate(
                            merged,
                            currency=prev_currency,
                            size_spec=base_pe.get("size_spec_used") or derive_retail_size_spec(obj),
                            model_name=str(base_pe.get("model") or "user_edited"),
                            offline_mode=False,
                        )
                        sanitized.matched_candidates = [PriceMatchCandidate.model_validate(c) for c in prev_cands]
                        p.price_estimate = sanitized

            p.source = "user_edited"
            extra["user_edited"] = True
            extra["user_edited_at"] = datetime.now(timezone.utc).isoformat()
            obj.extra = extra

            # Automatically re-estimate offline price when semantic identity (name/category/brand/description)
            # changed and the user did NOT manually override the price numbers in this same save.
            auto_revalue = bool(patch.get("auto_revalue", True))
            if semantic_changed and not price_explicitly_changed and auto_revalue:
                s4_dir = self.stage4_inputs_dir.parent if self.stage4_inputs_dir.is_dir() else None
                fn = revalue_fn or revalue_object_offline
                new_pe, engine = fn(
                    obj,
                    self._scene_map,
                    self.map_dir,
                    stage4_dir=s4_dir,
                    vlm_api_base=vlm_api_base,
                    vlm_api_model=vlm_api_model,
                    currency=prev_currency,
                    user_verified=True,
                )
                obj.profile.price_estimate = new_pe
                revalued = True
                revalue_engine = engine

            val_sum = self._compute_live_valuation_summary(persist_to_metadata=True)
            validated = SceneMap.model_validate(self._scene_map.model_dump(mode="json"))
            self._scene_map = validated
            self._scene_map.save(self.map_dir)
            updated = self._find_obj(instance_id)
            assert updated is not None
            asset_prefix = f"/scene_assets/by_scene/{self.scene_id}" if scoped else "/scene_assets"
            return self._serialize_object(updated, asset_prefix), val_sum, revalued, revalue_engine

    def revalue_object(
        self,
        instance_id: str,
        scoped: bool = False,
        *,
        vlm_api_base: str = "",
        vlm_api_model: str = "",
        revalue_fn: Callable[..., tuple[PriceEstimate, str]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str]:
        with self._lock:
            obj = self._find_obj(instance_id)
            if obj is None:
                raise KeyError(f"Unknown instance_id: {instance_id}")
            extra = dict(obj.extra or {})
            if "original_profile" not in extra:
                extra["original_profile"] = {
                    "profile": obj.profile.model_dump(mode="json"),
                    "mobility": obj.mobility,
                    "name_zh": extra.get("name_zh", ""),
                    "description_zh": extra.get("description_zh", ""),
                }
                obj.extra = extra

            prev_currency = obj.profile.price_estimate.currency if obj.profile.price_estimate else "CNY"
            s4_dir = self.stage4_inputs_dir.parent if self.stage4_inputs_dir.is_dir() else None
            fn = revalue_fn or revalue_object_offline
            new_pe, engine = fn(
                obj,
                self._scene_map,
                self.map_dir,
                stage4_dir=s4_dir,
                vlm_api_base=vlm_api_base,
                vlm_api_model=vlm_api_model,
                currency=prev_currency,
                user_verified=True,
            )
            obj.profile.price_estimate = new_pe
            val_sum = self._compute_live_valuation_summary(persist_to_metadata=True)
            validated = SceneMap.model_validate(self._scene_map.model_dump(mode="json"))
            self._scene_map = validated
            self._scene_map.save(self.map_dir)
            updated = self._find_obj(instance_id)
            assert updated is not None
            asset_prefix = f"/scene_assets/by_scene/{self.scene_id}" if scoped else "/scene_assets"
            return self._serialize_object(updated, asset_prefix), val_sum, engine

    def reset_object(self, instance_id: str, scoped: bool = False) -> tuple[dict[str, Any], dict[str, Any] | None]:
        with self._lock:
            obj = self._find_obj(instance_id)
            if obj is None:
                raise KeyError(f"Unknown instance_id: {instance_id}")
            extra = dict(obj.extra or {})
            orig = extra.pop("original_profile", None)
            if isinstance(orig, dict):
                obj.profile = obj.profile.model_validate(orig["profile"])
                if orig.get("mobility") in {"static", "semi_static", "dynamic"}:
                    obj.mobility = orig["mobility"]
                extra["name_zh"] = orig.get("name_zh", "")
                extra["description_zh"] = orig.get("description_zh", "")
            extra.pop("user_edited", None)
            extra.pop("user_edited_at", None)
            obj.extra = extra

            val_sum = self._compute_live_valuation_summary(persist_to_metadata=True)
            validated = SceneMap.model_validate(self._scene_map.model_dump(mode="json"))
            self._scene_map = validated
            self._scene_map.save(self.map_dir)
            restored = self._find_obj(instance_id)
            assert restored is not None
            asset_prefix = f"/scene_assets/by_scene/{self.scene_id}" if scoped else "/scene_assets"
            return self._serialize_object(restored, asset_prefix), val_sum

    def delete_object(self, instance_id: str) -> dict[str, Any]:
        with self._lock:
            obj = self._find_obj(instance_id)
            if obj is None:
                raise KeyError(f"Unknown instance_id: {instance_id}")
            self._scene_map.objects = [o for o in self._scene_map.objects if o.instance_id != instance_id]
            meta = dict(self._scene_map.metadata or {})
            deleted = list(meta.get("user_deleted_objects", []))
            deleted.append(obj.model_dump(mode="json"))
            meta["user_deleted_objects"] = deleted
            meta["stage5_total_objects"] = len(self._scene_map.objects)
            self._scene_map.metadata = meta

            val_sum = self._compute_live_valuation_summary(persist_to_metadata=True)
            validated = SceneMap.model_validate(self._scene_map.model_dump(mode="json"))
            self._scene_map = validated
            self._scene_map.save(self.map_dir)
            return {
                "deleted": instance_id,
                "remaining": len(self._scene_map.objects),
                "valuation_summary": val_sum,
            }

    def search_object_price(
        self,
        instance_id: str,
        *,
        query: str | None = None,
        search_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            obj = self._find_obj(instance_id)
            if obj is None:
                raise KeyError(f"Unknown instance_id: {instance_id}")
            eff_query = (query or "").strip() or build_price_search_query(obj)
            asset_class = obj.profile.price_estimate.asset_class if obj.profile.price_estimate else ""
            category = obj.profile.category or ""
        fn = search_fn or search_online_prices
        res = fn(eff_query, asset_class=asset_class, category=category)
        return {"instance_id": instance_id, **res}


class SceneCatalog:
    """Manages one or many Stage 5 scenes with dynamic discovery under `results_dir`."""

    def __init__(
        self,
        stage5_dir: Path | None = None,
        results_dir: Path | None = None,
        default_scene_id: str | None = None,
        source_video: Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.results_dir = results_dir.resolve() if results_dir is not None else None
        self._stores: dict[str, SceneMapStore] = {}
        self._dir_mtimes: dict[str, float] = {}
        self.default_scene_id: str | None = default_scene_id

        if stage5_dir is not None:
            st = SceneMapStore(stage5_dir, source_video=source_video)
            self._stores[st.scene_id] = st
            sg_p = st.map_dir / "scene_graph.json"
            if sg_p.is_file():
                self._dir_mtimes[st.scene_id] = sg_p.stat().st_mtime
            if self.default_scene_id is None:
                self.default_scene_id = st.scene_id

        self.refresh()

    def refresh(self) -> None:
        if self.results_dir is None or not self.results_dir.is_dir():
            return
        with self._lock:
            # Prune removed scene directories
            for sid in list(self._stores.keys()):
                st = self._stores[sid]
                if st.stage5_dir.parent == self.results_dir and not (
                    (st.map_dir / "scene_graph.json").is_file() and st.glb_path.is_file()
                ):
                    self._stores.pop(sid, None)
                    self._dir_mtimes.pop(sid, None)

            for d in sorted(self.results_dir.glob("stage5_*")):
                if not d.is_dir():
                    continue
                sg_p = d / "scene_map" / "scene_graph.json"
                glb_p = d / "scene_stage5_complete.glb"
                if not (sg_p.is_file() and glb_p.is_file()):
                    continue
                mtime = sg_p.stat().st_mtime
                # Check if already loaded with same mtime
                existing_id = next((sid for sid, st in self._stores.items() if st.stage5_dir == d.resolve()), None)
                if existing_id is not None:
                    self._stores[existing_id].refresh_assets()
                    if self._dir_mtimes.get(existing_id) == mtime:
                        continue
                try:
                    st = SceneMapStore(d)
                    self._stores[st.scene_id] = st
                    self._dir_mtimes[st.scene_id] = mtime
                except Exception as exc:
                    print(f"[viewer] Skipping incomplete scene {d.name}: {exc}", flush=True)

            if self.default_scene_id not in self._stores and self._stores:
                self.default_scene_id = sorted(self._stores.keys())[0]

    def list_scenes(self) -> dict[str, Any]:
        self.refresh()
        with self._lock:
            ordered_ids = sorted(self._stores.keys())
            if self.default_scene_id in ordered_ids:
                ordered_ids.remove(self.default_scene_id)
                ordered_ids.insert(0, self.default_scene_id)
            return {
                "default_scene_id": self.default_scene_id,
                "scenes": [self._stores[sid].get_summary() for sid in ordered_ids],
            }

    def get_store(self, scene_id: str | None = None) -> SceneMapStore:
        self.refresh()
        with self._lock:
            sid = scene_id or self.default_scene_id
            if sid is None or sid not in self._stores:
                raise KeyError(f"Unknown scene_id: {sid}")
            return self._stores[sid]


class _RobustThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, *args: Any, job_manager: JobManager | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.job_manager = job_manager

    def server_close(self) -> None:
        if self.job_manager is not None:
            self.job_manager.stop_worker()
        super().server_close()


def _append_query_token(url: str | None, token: str) -> str | None:
    if not url or not token:
        return url
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}token={token}"


_PUBLIC_SAFE_META_KEYS = {
    "title",
    "source_type",
    "scene_type",
    "room_type_zh",
    "video_start_ts",
    "stage5_room_area_m2",
    "stage5_num_walls",
    "stage5_num_doors",
    "stage5_num_windows",
    "stage5_floor_z_m",
    "stage5_ceiling_z_m",
    "stage5_manhattan_yaw_deg",
    "stage5_total_objects",
}

_PUBLIC_SAFE_OBJ_EXTRA_KEYS = {
    "name_zh",
    "description_zh",
    "stage5_fixture",
    "hd_uv_textured",
    "user_edited",
    "user_edited_at",
}


def _sanitize_valuation_summary(vs: Any) -> Any:
    if not isinstance(vs, dict):
        return vs
    out = dict(vs)
    out.pop("model", None)
    out.pop("dataset", None)
    return out


def _sanitize_public_scene_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Whitelist-filter scene metadata and object extras in public mode so no internal models leak."""
    out = dict(payload)
    if out.get("dataset") != "phone_video":
        out["dataset"] = "demo_scene"

    raw_meta = out.get("metadata") or {}
    meta: dict[str, Any] = {k: raw_meta[k] for k in _PUBLIC_SAFE_META_KEYS if k in raw_meta}
    if isinstance(raw_meta.get("valuation_summary"), dict):
        meta["valuation_summary"] = _sanitize_valuation_summary(raw_meta["valuation_summary"])
    out["metadata"] = meta

    if isinstance(out.get("valuation_summary"), dict):
        out["valuation_summary"] = _sanitize_valuation_summary(out["valuation_summary"])

    clean_objs = []
    for o in out.get("objects") or []:
        oc = dict(o)
        prof = dict(oc.get("profile") or {})
        if prof.get("source") and prof["source"] != "user_edited":
            prof["source"] = "ai_profile"
        if isinstance(prof.get("price_estimate"), dict):
            pe = dict(prof["price_estimate"])
            pe.pop("model", None)
            if isinstance(pe.get("rationale"), str):
                pe["rationale"] = re.sub(
                    r"(Qwen4[^\s，。,、)]*|Qwen3[^\s，。,、)]*|SAM\s*3|DINOv3|Hunyuan3D[^\s，。,、)]*|Metric6D[^\s，。,、)]*|SpatialLM[^\s，。,、)]*|TripoSG|SigLIP\s*2|DA3[^\s，。,、)]*)",
                    "AI",
                    pe["rationale"],
                    flags=re.IGNORECASE,
                )
            prof["price_estimate"] = pe
        oc["profile"] = prof

        raw_ex = oc.get("extra") or {}
        oc["extra"] = {k: raw_ex[k] for k in _PUBLIC_SAFE_OBJ_EXTRA_KEYS if k in raw_ex}
        clean_objs.append(oc)
    out["objects"] = clean_objs
    return out


def _attach_token_to_payload(payload: dict[str, Any], token: str) -> dict[str, Any]:
    if not token:
        return payload
    payload = dict(payload)
    payload["glb_url"] = _append_query_token(payload.get("glb_url"), token)
    payload["videos"] = [
        {**v, "url": _append_query_token(v.get("url"), token)}
        for v in (payload.get("videos") or [])
    ]
    new_objs = []
    for o in payload.get("objects") or []:
        oc = dict(o)
        if oc.get("thumb_url"):
            oc["thumb_url"] = _append_query_token(oc["thumb_url"], token)
        if isinstance(oc.get("photos"), list):
            oc["photos"] = [
                {
                    **ph,
                    "crop_url": _append_query_token(ph.get("crop_url"), token),
                    "frame_url": _append_query_token(ph.get("frame_url"), token),
                }
                for ph in oc["photos"]
            ]
        new_objs.append(oc)
    payload["objects"] = new_objs
    return payload


def create_viewer_server(
    stage5_dir: str | Path | None = None,
    host: str = "0.0.0.0",
    port: int = 8090,
    source_video: str | Path | None = None,
    results_dir: str | Path | None = None,
    default_scene_id: str | None = None,
    jobs_dir: str | Path | None = None,
    enable_upload: bool = False,
    allowed_gpus: list[int] | None = None,
    gpus_per_job: int = 4,
    max_concurrent_jobs: int = 1,
    max_upload_mb: int = 0,
    access_code: str = "",
    public_mode: bool = False,
    trust_proxy: bool = False,
    strict_gpu_queue: bool | None = None,
    max_queue_size: int = 0,
    max_active_per_ip: int = 0,
    max_jobs_per_ip_hour: int = 0,
    min_free_disk_gb: float = 0.0,
    retention_hours: float = 0.0,
    upload_ttl_minutes: float = 60.0,
    job_timeout_minutes: float = 0.0,
    validate_video: bool | None = None,
    gpu_max_used_mib: int = 12288,
    gpu_probe_fn: Callable[[list[int] | None], list[dict[str, Any]]] | None = None,
    vlm_api_base: str = "",
    vlm_api_model: str = "",
    auto_start_worker: bool = True,
    pipeline_script: str | Path | None = None,
    price_search_fn: Callable[..., dict[str, Any]] | None = None,
    revalue_fn: Callable[..., tuple[PriceEstimate, str]] | None = None,
) -> ThreadingHTTPServer:
    res_dir_path = Path(results_dir) if results_dir is not None else None
    catalog = SceneCatalog(
        stage5_dir=Path(stage5_dir) if stage5_dir is not None else None,
        results_dir=res_dir_path,
        default_scene_id=default_scene_id,
        source_video=Path(source_video) if source_video is not None else None,
    )

    job_manager: JobManager | None = None
    if enable_upload or jobs_dir is not None:
        target_results = res_dir_path or (Path(stage5_dir).resolve().parent if stage5_dir is not None else Path("result"))
        target_jobs = Path(jobs_dir) if jobs_dir is not None else (target_results / "web_jobs")
        job_manager = JobManager(
            jobs_dir=target_jobs,
            results_dir=target_results,
            pipeline_script=Path(pipeline_script) if pipeline_script is not None else None,
            vlm_api_base=vlm_api_base,
            vlm_api_model=vlm_api_model,
            allowed_gpus=allowed_gpus,
            gpus_per_job=gpus_per_job,
            max_concurrent_jobs=max_concurrent_jobs,
            max_upload_mb=max_upload_mb,
            access_code=access_code,
            public_mode=public_mode,
            strict_gpu_queue=strict_gpu_queue,
            max_queue_size=max_queue_size,
            max_active_per_ip=max_active_per_ip,
            max_jobs_per_ip_hour=max_jobs_per_ip_hour,
            min_free_disk_gb=min_free_disk_gb,
            retention_hours=retention_hours,
            upload_ttl_minutes=upload_ttl_minutes,
            job_timeout_minutes=job_timeout_minutes,
            validate_video=validate_video,
            gpu_max_used_mib=gpu_max_used_mib,
            gpu_probe_fn=gpu_probe_fn,
            on_scene_ready=lambda _sid: catalog.refresh(),
            auto_start_worker=auto_start_worker,
        )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[viewer] {self.address_string()} - {fmt % args}", flush=True)

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
            head_only: bool = False,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-cache")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                self.close_connection = True

        def _send_json(self, obj: Any, status: int = 200, head_only: bool = False) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status, head_only=head_only)

        def _serve_file(self, path: Path, head_only: bool = False) -> None:
            if not path.is_file():
                self._send_json({"error": f"Not found: {path.name}"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif path.suffix == ".glb":
                ctype = "model/gltf-binary"
            elif path.suffix == ".mp4":
                ctype = "video/mp4"
            elif not ctype:
                ctype = "application/octet-stream"

            file_size = path.stat().st_size
            start = 0
            end = file_size - 1
            status = HTTPStatus.OK
            range_hdr = self.headers.get("Range")
            if range_hdr and file_size > 0:
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
                if m:
                    s_str, e_str = m.group(1), m.group(2)
                    if s_str:
                        start = int(s_str)
                        end = int(e_str) if e_str else file_size - 1
                    elif e_str:
                        suffix_len = int(e_str)
                        start = max(0, file_size - suffix_len)
                        end = file_size - 1
                    if start >= file_size or start > end:
                        self._send_bytes(
                            b"",
                            "text/plain",
                            status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                            extra_headers={"Content-Range": f"bytes */{file_size}"},
                            head_only=head_only,
                        )
                        return
                    end = min(end, file_size - 1)
                    status = HTTPStatus.PARTIAL_CONTENT

            content_len = max(0, end - start + 1) if file_size > 0 else 0
            try:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(content_len))
                self.send_header("Accept-Ranges", "bytes")
                if status == HTTPStatus.PARTIAL_CONTENT:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-cache" if path.suffix in {".html", ".js", ".css", ".glb"} else "public, max-age=3600")
                self.end_headers()
                if not head_only and content_len > 0:
                    with path.open("rb") as fh:
                        fh.seek(start)
                        remaining = content_len
                        while remaining > 0:
                            chunk = fh.read(min(262144, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                self.close_connection = True

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _read_raw_chunk(self, max_chunk_bytes: int = 64 * 1024 * 1024) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > max_chunk_bytes:
                raise ValueError(f"Chunk size {length} exceeds per-chunk limit ({max_chunk_bytes // (1024 * 1024)} MB)")
            chunks: list[bytes] = []
            remaining = length
            while remaining > 0:
                buf = self.rfile.read(min(262144, remaining))
                if not buf:
                    break
                chunks.append(buf)
                remaining -= len(buf)
            return b"".join(chunks)

        def _client_ip(self) -> str:
            if trust_proxy:
                real_ip = (self.headers.get("X-Real-IP") or "").strip()
                if real_ip:
                    return real_ip
                xff = (self.headers.get("X-Forwarded-For") or "").strip()
                if xff:
                    return xff.split(",")[0].strip()
            return str(self.client_address[0] if self.client_address else "")

        def _is_admin(self) -> bool:
            if not public_mode:
                return True
            if job_manager is not None and job_manager.access_code:
                hdr_code = self.headers.get("X-Access-Code")
                return job_manager.check_access_code(hdr_code)
            return False

        def _get_single_token(self, parsed: Any) -> str:
            hdr_tok = (self.headers.get("X-Job-Token") or "").strip()
            if hdr_tok:
                return hdr_tok
            qs = parse_qs(parsed.query)
            return str((qs.get("token") or [""])[0]).strip()

        def _get_tokens_list(self, parsed: Any) -> list[str]:
            toks: list[str] = []
            single = self._get_single_token(parsed)
            if single:
                toks.append(single)
            hdr_multi = (self.headers.get("X-Job-Tokens") or "").strip()
            if hdr_multi:
                toks.extend(p.strip() for p in hdr_multi.split(",") if p.strip())
            qs = parse_qs(parsed.query)
            for item in qs.get("tokens") or []:
                toks.extend(p.strip() for p in item.split(",") if p.strip())
            # Deduplicate preserving order
            seen: set[str] = set()
            out: list[str] = []
            for t in toks:
                if t and t not in seen:
                    seen.add(t)
                    out.append(t)
            return out

        def _check_upload_auth(self, body_code: str | None = None) -> bool:
            assert job_manager is not None
            if public_mode:
                return True
            hdr_code = self.headers.get("X-Access-Code")
            if job_manager.check_access_code(hdr_code or body_code):
                return True
            self._send_json({"error": "访问口令错误或未提供"}, status=HTTPStatus.UNAUTHORIZED)
            return False

        def _check_job_owner(self, job_id: str, parsed: Any) -> bool:
            assert job_manager is not None
            if not public_mode or self._is_admin():
                return True
            for tok in self._get_tokens_list(parsed):
                if job_manager.verify_job_token(job_id, tok):
                    return True
            self._send_json(
                {"error": "无权访问或操作该任务（缺少有效私密令牌）"},
                status=HTTPStatus.FORBIDDEN,
            )
            return False

        def _can_access_scene(self, scene_id: str, parsed: Any) -> tuple[bool, str]:
            if not public_mode or self._is_admin():
                return True, ""
            if job_manager is not None and job_manager.is_job_scene(scene_id):
                for tok in self._get_tokens_list(parsed):
                    if job_manager.verify_scene_token(scene_id, tok):
                        return True, tok
                return False, ""
            return True, ""

        def _check_write_allowed(self) -> bool:
            if not public_mode or self._is_admin():
                return True
            self._send_json(
                {"error": "公网演示模式为只读（可在浏览器中编辑后点击「导出 JSON」保存到本地）"},
                status=HTTPStatus.FORBIDDEN,
            )
            return False

        def do_OPTIONS(self) -> None:
            self._send_bytes(
                b"",
                "text/plain",
                status=HTTPStatus.NO_CONTENT,
                extra_headers={
                    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, HEAD, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type, X-Access-Code, X-Job-Token, X-Job-Tokens",
                },
            )

        def _serve_scene_asset(self, store: SceneMapStore, subpath: str, head_only: bool) -> None:
            if subpath == "scene_stage5_complete.glb":
                self._serve_file(store.glb_path, head_only=head_only)
                return
            if subpath.startswith("video/"):
                vid = Path(subpath).stem
                store.refresh_assets()
                if vid in store.video_files:
                    self._serve_file(store.video_files[vid][1], head_only=head_only)
                else:
                    self._send_json({"error": f"Unknown video: {vid}"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                return
            if subpath.startswith("thumbs/"):
                fname = Path(subpath).name
                self._serve_file(store.thumbs_dir / fname, head_only=head_only)
                return
            m_photo = re.match(r"^object_photo/([^/]+)/(\d+)/(crop|frame)\.jpg$", subpath)
            if m_photo:
                iid, vidx_s, mode = m_photo.group(1), m_photo.group(2), m_photo.group(3)
                raw = store.render_object_photo_jpeg(iid, int(vidx_s), mode)
                if raw is None:
                    self._send_json({"error": "Photo not found"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                else:
                    self._send_bytes(
                        raw,
                        "image/jpeg",
                        extra_headers={"Cache-Control": "public, max-age=3600"},
                        head_only=head_only,
                    )
                return
            self._send_json({"error": f"Not found: {subpath}"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)

        def _public_queue_payload(self) -> dict[str, Any] | None:
            if job_manager is None:
                return None
            q = job_manager.get_queue_status()
            if not public_mode or self._is_admin():
                return q
            gp = q.get("gpu_pool") or {}
            max_q = int(q.get("max_queue_size") or 0)
            active = int(q.get("active_count") or 0)
            if max_q > 0 and active >= max_q:
                availability = "full"
            elif int(gp.get("idle") or 0) > 0:
                availability = "ready"
            else:
                availability = "busy"
            return {
                "uploading_count": q["uploading_count"],
                "queued_count": q["queued_count"],
                "running_count": q["running_count"],
                "active_count": active,
                "max_queue_size": max_q,
                "availability": availability,
            }

        def _handle_get_or_head(self, head_only: bool = False) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/health":
                summary = catalog.list_scenes()
                pub_scenes = summary["scenes"]
                if public_mode and job_manager is not None:
                    priv = job_manager.get_all_job_scene_ids()
                    pub_scenes = [s for s in pub_scenes if s["scene_id"] not in priv]
                self._send_json(
                    {
                        "status": "ok",
                        "scene_id": pub_scenes[0]["scene_id"] if pub_scenes else summary["default_scene_id"],
                        "num_scenes": len(pub_scenes),
                        "upload_enabled": job_manager is not None,
                        "public_mode": public_mode,
                        "queue": self._public_queue_payload(),
                    },
                    head_only=head_only,
                )
                return
            if path == "/api/config":
                cfg_payload: dict[str, Any] = {
                    "upload_enabled": job_manager is not None,
                    "public_mode": public_mode,
                    "requires_access_code": bool((not public_mode) and job_manager and job_manager.access_code),
                    "max_upload_mb": (
                        job_manager.max_upload_bytes // (1024 * 1024)
                        if (job_manager and job_manager.max_upload_bytes > 0)
                        else 0
                    ),
                    "max_queue_size": job_manager.max_queue_size if job_manager else 0,
                    "retention_hours": job_manager.retention_hours if job_manager else 0,
                    "queue": self._public_queue_payload(),
                }
                if not public_mode or self._is_admin():
                    cfg_payload["max_concurrent_jobs"] = job_manager.max_concurrent_jobs if job_manager else 0
                    cfg_payload["gpus_per_job"] = job_manager.gpus_per_job if job_manager else 0
                    cfg_payload["allowed_gpus"] = job_manager.allowed_gpus if job_manager else None
                self._send_json(cfg_payload, head_only=head_only)
                return
            if path == "/api/jobs":
                if job_manager is None:
                    self._send_json({"jobs": [], "active_count": 0, "upload_enabled": False, "public_mode": public_mode}, head_only=head_only)
                    return
                q_public = self._public_queue_payload()
                assert q_public is not None
                if public_mode and not self._is_admin():
                    jobs = job_manager.list_jobs_for_tokens(self._get_tokens_list(parsed))
                else:
                    jobs = job_manager.list_jobs()
                self._send_json(
                    {
                        "jobs": jobs,
                        "active_count": q_public["active_count"],
                        "upload_enabled": True,
                        "public_mode": public_mode,
                        "queue": q_public,
                    },
                    head_only=head_only,
                )
                return
            if path.startswith("/api/jobs/"):
                if job_manager is None:
                    self._send_json({"error": "Upload service disabled"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    return
                jid = path[len("/api/jobs/"):].strip("/")
                if not self._check_job_owner(jid, parsed):
                    return
                try:
                    self._send_json(
                        job_manager.get_job(jid, include_log=True, include_token=public_mode),
                        head_only=head_only,
                    )
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                return
            if path.startswith("/job_assets/"):
                if job_manager is None:
                    self._send_json({"error": "Upload service disabled"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    return
                rest = path[len("/job_assets/"):]
                if "/" in rest:
                    jid, fname = rest.split("/", 1)
                    if not self._check_job_owner(jid, parsed):
                        return
                    try:
                        asset = job_manager.get_job_asset_path(jid, fname)
                        if asset is not None:
                            self._serve_file(asset, head_only=head_only)
                        else:
                            self._send_json({"error": "Asset not found"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    except KeyError as e:
                        self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    return
            if path == "/api/scenes":
                cat = catalog.list_scenes()
                if public_mode and not self._is_admin() and job_manager is not None:
                    priv_ids = job_manager.get_all_job_scene_ids()
                    my_tokens_map = job_manager.list_scene_tokens_map(self._get_tokens_list(parsed))
                    filtered = []
                    for s in cat["scenes"]:
                        sid = s["scene_id"]
                        if sid in priv_ids:
                            if sid not in my_tokens_map:
                                continue
                            sc = dict(s)
                            sc["is_private_mine"] = True
                            sc["owner_token"] = my_tokens_map[sid]
                            sc["label"] = f"🔒 {sc['label']}"
                        else:
                            sc = dict(s)
                        if sc.get("source_type") != "phone_video":
                            sc["source_type"] = "demo_scene"
                        if isinstance(sc.get("valuation_summary"), dict):
                            sc["valuation_summary"] = _sanitize_valuation_summary(sc["valuation_summary"])
                        filtered.append(sc)
                    def_id = cat["default_scene_id"]
                    if def_id in priv_ids or not any(s["scene_id"] == def_id for s in filtered):
                        pub_only = [s["scene_id"] for s in filtered if not s.get("is_private_mine")]
                        def_id = pub_only[0] if pub_only else (filtered[0]["scene_id"] if filtered else None)
                    cat = {"default_scene_id": def_id, "scenes": filtered}
                self._send_json(cat, head_only=head_only)
                return
            if path == "/api/scene":
                try:
                    store = catalog.get_store()
                    allowed, tok = self._can_access_scene(store.scene_id, parsed)
                    if not allowed:
                        self._send_json({"error": "无权访问该私有场景"}, status=HTTPStatus.FORBIDDEN, head_only=head_only)
                        return
                    payload = store.get_scene_payload(scoped=False)
                    if public_mode and not self._is_admin():
                        payload = _sanitize_public_scene_payload(payload)
                    payload = _attach_token_to_payload(payload, tok)
                    self._send_json(payload, head_only=head_only)
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                return
            if path == "/api/export":
                store = catalog.get_store()
                allowed, _ = self._can_access_scene(store.scene_id, parsed)
                if not allowed:
                    self._send_json({"error": "无权访问该私有场景"}, status=HTTPStatus.FORBIDDEN, head_only=head_only)
                    return
                raw = store.export_raw_json()
                self._send_bytes(
                    raw,
                    "application/json; charset=utf-8",
                    extra_headers={"Content-Disposition": f'attachment; filename="scene_graph_{store.scene_id}.json"'},
                    head_only=head_only,
                )
                return
            if path == "/api/bundle.zip":
                try:
                    from scenedex.viz.bundle import export_scene_bundle_bytes

                    qs = parse_qs(parsed.query)
                    store = catalog.get_store()
                    allowed, _ = self._can_access_scene(store.scene_id, parsed)
                    if not allowed:
                        self._send_json({"error": "无权访问该私有场景"}, status=HTTPStatus.FORBIDDEN, head_only=head_only)
                        return
                    raw = export_scene_bundle_bytes(
                        store,
                        include_video=(qs.get("no_video") or ["0"])[0] not in {"1", "true"},
                        include_ar_video=(qs.get("include_ar") or ["0"])[0] in {"1", "true"},
                        include_photos=(qs.get("include_photos") or ["0"])[0] in {"1", "true"},
                    )
                    self._send_bytes(
                        raw,
                        "application/zip",
                        extra_headers={"Content-Disposition": f'attachment; filename="scenedex_{store.scene_id}.zip"'},
                        head_only=head_only,
                    )
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR, head_only=head_only)
                return

            # Multi-scene APIs: /api/scenes/<scene_id>, /export, /bundle.zip, and /objects/<iid>/photos
            if path.startswith("/api/scenes/"):
                parts = [p for p in path[len("/api/scenes/"):].split("/") if p]
                if len(parts) >= 1:
                    allowed, tok = self._can_access_scene(parts[0], parsed)
                    if not allowed:
                        self._send_json(
                            {"error": "无权访问该私有场景（请使用提交任务后生成的私密链接）"},
                            status=HTTPStatus.FORBIDDEN,
                            head_only=head_only,
                        )
                        return
                if len(parts) == 1:
                    try:
                        store = catalog.get_store(parts[0])
                        payload = store.get_scene_payload(scoped=True)
                        if public_mode and not self._is_admin():
                            payload = _sanitize_public_scene_payload(payload)
                        payload = _attach_token_to_payload(payload, tok)
                        self._send_json(payload, head_only=head_only)
                    except KeyError as e:
                        self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    return
                if len(parts) == 2 and parts[1] == "export":
                    try:
                        store = catalog.get_store(parts[0])
                        raw = store.export_raw_json()
                        self._send_bytes(
                            raw,
                            "application/json; charset=utf-8",
                            extra_headers={"Content-Disposition": f'attachment; filename="scene_graph_{store.scene_id}.json"'},
                            head_only=head_only,
                        )
                    except KeyError as e:
                        self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    return
                if len(parts) == 2 and parts[1] == "bundle.zip":
                    try:
                        from scenedex.viz.bundle import export_scene_bundle_bytes

                        qs = parse_qs(parsed.query)
                        store = catalog.get_store(parts[0])
                        raw = export_scene_bundle_bytes(
                            store,
                            include_video=(qs.get("no_video") or ["0"])[0] not in {"1", "true"},
                            include_ar_video=(qs.get("include_ar") or ["0"])[0] in {"1", "true"},
                            include_photos=(qs.get("include_photos") or ["0"])[0] in {"1", "true"},
                        )
                        self._send_bytes(
                            raw,
                            "application/zip",
                            extra_headers={"Content-Disposition": f'attachment; filename="scenedex_{store.scene_id}.zip"'},
                            head_only=head_only,
                        )
                    except KeyError as e:
                        self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    except Exception as e:
                        self._send_json({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR, head_only=head_only)
                    return
                if len(parts) == 4 and parts[1] == "objects" and parts[3] == "photos":
                    try:
                        store = catalog.get_store(parts[0])
                        ph_resp = store.get_object_photos(parts[2], scoped=True)
                        if tok:
                            ph_resp = {
                                **ph_resp,
                                "photos": [
                                    {
                                        **ph,
                                        "crop_url": _append_query_token(ph.get("crop_url"), tok),
                                        "frame_url": _append_query_token(ph.get("frame_url"), tok),
                                    }
                                    for ph in (ph_resp.get("photos") or [])
                                ],
                            }
                        self._send_json(ph_resp, head_only=head_only)
                    except KeyError as e:
                        self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    return

            # Legacy object photos route: /api/objects/<iid>/photos
            m_leg_ph = re.match(r"^/api/objects/([^/]+)/photos$", path)
            if m_leg_ph:
                try:
                    store = catalog.get_store()
                    allowed, tok = self._can_access_scene(store.scene_id, parsed)
                    if not allowed:
                        self._send_json({"error": "无权访问该私有场景"}, status=HTTPStatus.FORBIDDEN, head_only=head_only)
                        return
                    self._send_json(store.get_object_photos(m_leg_ph.group(1), scoped=False), head_only=head_only)
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                return

            # Multi-scene assets: /scene_assets/by_scene/<scene_id>/<subpath>
            if path.startswith("/scene_assets/by_scene/"):
                rest = path[len("/scene_assets/by_scene/"):]
                if "/" in rest:
                    sid, subpath = rest.split("/", 1)
                    allowed, _ = self._can_access_scene(sid, parsed)
                    if not allowed:
                        self._send_json({"error": "无权访问该私有场景资产"}, status=HTTPStatus.FORBIDDEN, head_only=head_only)
                        return
                    try:
                        store = catalog.get_store(sid)
                        self._serve_scene_asset(store, subpath, head_only)
                    except KeyError as e:
                        self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    return

            # Legacy default-scene assets: /scene_assets/<subpath>
            if path.startswith("/scene_assets/"):
                subpath = path[len("/scene_assets/"):]
                try:
                    store = catalog.get_store()
                    allowed, _ = self._can_access_scene(store.scene_id, parsed)
                    if not allowed:
                        self._send_json({"error": "无权访问该私有场景资产"}, status=HTTPStatus.FORBIDDEN, head_only=head_only)
                        return
                    self._serve_scene_asset(store, subpath, head_only)
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                return

            # Static frontend files
            if path in {"/upload", "/upload/"}:
                rel = "upload.html"
            else:
                rel = "index.html" if path in {"/", ""} else path.lstrip("/")
            candidate = (STATIC_DIR / rel).resolve()
            if not str(candidate).startswith(str(STATIC_DIR.resolve())):
                self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN, head_only=head_only)
                return
            self._serve_file(candidate, head_only=head_only)

        def do_GET(self) -> None:
            self._handle_get_or_head(head_only=False)

        def do_HEAD(self) -> None:
            self._handle_get_or_head(head_only=True)

        def _resolve_object_route(self, path: str) -> tuple[SceneMapStore, str, bool] | None:
            # Returns (store, instance_id, scoped)
            m_multi = re.match(r"^/api/scenes/([^/]+)/objects/([^/]+?)(?:/(reset|search_price|revalue))?$", path)
            if m_multi:
                sid, iid = m_multi.group(1), m_multi.group(2)
                return catalog.get_store(sid), iid, True
            m_single = re.match(r"^/api/objects/([^/]+?)(?:/(reset|search_price|revalue))?$", path)
            if m_single:
                return catalog.get_store(), m_single.group(1), False
            return None

        def do_PUT(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            m_chunk = re.match(r"^/api/jobs/([^/]+)/chunk$", path)
            if m_chunk:
                if job_manager is None:
                    self._send_json({"error": "Upload service disabled"}, status=HTTPStatus.NOT_FOUND)
                    return
                jid = m_chunk.group(1)
                if not self._check_upload_auth():
                    return
                if not self._check_job_owner(jid, parsed):
                    return
                qs = parse_qs(parsed.query)
                try:
                    offset = int((qs.get("offset") or ["0"])[0])
                    data = self._read_raw_chunk()
                    res = job_manager.write_chunk(jid, offset, data)
                    self._send_json(res)
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                resolved = self._resolve_object_route(path)
                if resolved is not None and not path.endswith(("/reset", "/search_price", "/revalue")):
                    if not self._check_write_allowed():
                        return
                    store, iid, scoped = resolved
                    patch = self._read_json_body()
                    updated, val_sum, revalued, engine = store.update_object(
                        iid,
                        patch,
                        scoped=scoped,
                        vlm_api_base=vlm_api_base,
                        vlm_api_model=vlm_api_model,
                        revalue_fn=revalue_fn,
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "object": updated,
                            "valuation_summary": val_sum,
                            "revalued": revalued,
                            "revalue_engine": engine,
                        }
                    )
                    return
            except KeyError as e:
                self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                return
            except Exception as e:
                self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path == "/api/jobs":
                if job_manager is None:
                    self._send_json({"error": "Upload service disabled"}, status=HTTPStatus.NOT_FOUND)
                    return
                try:
                    body = self._read_json_body()
                    if not self._check_upload_auth(body.get("access_code")):
                        return
                    job = job_manager.create_job(
                        filename=str(body.get("filename") or "phone_video.mp4"),
                        file_size=int(body.get("file_size") or 0),
                        title=str(body.get("title") or ""),
                        scene_type=str(body.get("scene_type") or "indoor"),
                        mode=str(body.get("mode") or "quality"),
                        extra_prompts=body.get("extra_prompts"),
                        client_ip=self._client_ip(),
                    )
                    self._send_json({"ok": True, "job": job}, status=HTTPStatus.CREATED)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return

            m_fin = re.match(r"^/api/jobs/([^/]+)/finalize$", path)
            if m_fin:
                if job_manager is None:
                    self._send_json({"error": "Upload service disabled"}, status=HTTPStatus.NOT_FOUND)
                    return
                jid = m_fin.group(1)
                if not self._check_upload_auth():
                    return
                if not self._check_job_owner(jid, parsed):
                    return
                try:
                    job = job_manager.finalize_upload(jid)
                    self._send_json({"ok": True, "job": job})
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return

            m_retry = re.match(r"^/api/jobs/([^/]+)/retry$", path)
            if m_retry:
                if job_manager is None:
                    self._send_json({"error": "Upload service disabled"}, status=HTTPStatus.NOT_FOUND)
                    return
                jid = m_retry.group(1)
                if not self._check_upload_auth():
                    return
                if not self._check_job_owner(jid, parsed):
                    return
                try:
                    job = job_manager.retry_job(jid)
                    self._send_json({"ok": True, "job": job})
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path.endswith("/reset"):
                if not self._check_write_allowed():
                    return
                try:
                    resolved = self._resolve_object_route(path)
                    if resolved is not None:
                        store, iid, scoped = resolved
                        restored, val_sum = store.reset_object(iid, scoped=scoped)
                        self._send_json({"ok": True, "object": restored, "valuation_summary": val_sum})
                        return
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                    return
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                    return

            if path.endswith("/search_price"):
                if not self._check_write_allowed():
                    return
                try:
                    resolved = self._resolve_object_route(path)
                    if resolved is not None:
                        store, iid, _ = resolved
                        body = self._read_json_body()
                        custom_q = _clean_opt_str(body.get("query"))
                        res = store.search_object_price(iid, query=custom_q, search_fn=price_search_fn)
                        self._send_json(res)
                        return
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                    return
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                    return

            if path.endswith("/revalue"):
                if not self._check_write_allowed():
                    return
                try:
                    resolved = self._resolve_object_route(path)
                    if resolved is not None:
                        store, iid, scoped = resolved
                        updated, val_sum, engine = store.revalue_object(
                            iid,
                            scoped=scoped,
                            vlm_api_base=vlm_api_base,
                            vlm_api_model=vlm_api_model,
                            revalue_fn=revalue_fn,
                        )
                        self._send_json(
                            {
                                "ok": True,
                                "object": updated,
                                "valuation_summary": val_sum,
                                "revalued": True,
                                "revalue_engine": engine,
                            }
                        )
                        return
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                    return
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                    return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            m_job = re.match(r"^/api/jobs/([^/]+)$", path)
            if m_job:
                if job_manager is None:
                    self._send_json({"error": "Upload service disabled"}, status=HTTPStatus.NOT_FOUND)
                    return
                jid = m_job.group(1)
                if not self._check_upload_auth():
                    return
                if not self._check_job_owner(jid, parsed):
                    return
                try:
                    res = job_manager.delete_job(jid)
                    catalog.refresh()
                    self._send_json({"ok": True, **res})
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                resolved = self._resolve_object_route(path)
                if resolved is not None and not path.endswith("/reset"):
                    if not self._check_write_allowed():
                        return
                    store, iid, _ = resolved
                    res = store.delete_object(iid)
                    self._send_json({"ok": True, **res})
                    return
            except KeyError as e:
                self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return _RobustThreadingHTTPServer((host, port), Handler, job_manager=job_manager)
