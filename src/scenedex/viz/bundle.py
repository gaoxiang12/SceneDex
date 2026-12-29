"""Portable SceneDex `.zip` map bundle & static GitHub Pages site exporter.

Exports any Stage 5 scene directory (`result/stage5_*`) into:
  1. A self-contained `.zip` bundle that users can drag-and-drop directly into
     the static GitHub Pages 3D viewer (zero installation, 100% local in-browser
     unpacking) AND unzip for Python `SceneMap.load(...)` / Agent spatial queries.
  2. A static web directory (e.g. `docs/`) ready to publish on GitHub Pages with
     optional built-in demo scenes + drag-and-drop `.zip` viewer + video submit link.
"""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from scenedex.viz.web_viewer import STATIC_DIR, SceneMapStore

_PRECOMPRESSED_EXTS = {".glb", ".mp4", ".mov", ".m4v", ".webm", ".jpg", ".jpeg", ".png", ".webp", ".zip"}
_STATIC_SITE_FILES = ("index.html", "app.js", "style.css")


def build_static_scene_assets(
    store: SceneMapStore,
    *,
    include_video: bool = True,
    include_ar_video: bool = False,
    include_photos: bool = False,
    max_photos_per_object: int = 2,
    video_max_mb: float | None = None,
) -> tuple[dict[str, Any], list[tuple[str, Path | bytes]]]:
    """Build relative-path `scene_payload.json` + asset list for static or `.zip` export."""
    payload = store.get_scene_payload(scoped=False)
    assets: list[tuple[str, Path | bytes]] = []
    seen_paths: set[str] = set()

    def _add(rel: str, content: Path | bytes) -> None:
        if rel not in seen_paths:
            seen_paths.add(rel)
            assets.append((rel, content))

    if not store.glb_path.is_file():
        raise FileNotFoundError(f"Missing Stage 5 GLB: {store.glb_path}")
    payload["glb_url"] = "scene_stage5_complete.glb"
    _add("scene_stage5_complete.glb", store.glb_path)

    # Canonical SceneMap JSON so developers can also unzip & call SceneMap.load(...)
    raw_sg_bytes = store.export_raw_json()
    _add("scene_map/scene_graph.json", raw_sg_bytes)

    # Videos (filtered by flags and optional size cap)
    static_videos: list[dict[str, str]] = []
    max_video_bytes = int(video_max_mb * 1024 * 1024) if video_max_mb is not None and video_max_mb > 0 else None
    for vid, (label, vpath) in store.video_files.items():
        if vid == "source" and not include_video:
            continue
        if vid == "ar" and not include_ar_video:
            continue
        if not vpath.is_file():
            continue
        if max_video_bytes is not None and vpath.stat().st_size > max_video_bytes:
            continue
        rel_v = f"videos/{vid}{vpath.suffix.lower() or '.mp4'}"
        static_videos.append({"id": vid, "label": label, "url": rel_v})
        _add(rel_v, vpath)
    payload["videos"] = static_videos

    # Object thumbnails & optional pre-rendered multi-view photos
    for obj in payload.get("objects", []):
        iid = str(obj["instance_id"])
        thumb_path = store.thumbs_dir / f"{iid}.jpg"
        rel_thumb = f"assets/thumbs/{iid}.jpg" if thumb_path.is_file() else None
        obj["thumb_url"] = rel_thumb
        if rel_thumb is not None:
            _add(rel_thumb, thumb_path)

        photos_list: list[dict[str, Any]] = []
        if include_photos and max_photos_per_object > 0:
            photo_meta = store.get_object_photos(iid, scoped=False).get("photos", [])
            for p_idx, p_rec in enumerate(photo_meta[:max_photos_per_object]):
                crop_bytes = store.render_object_photo_jpeg(iid, p_idx, "crop")
                frame_bytes = store.render_object_photo_jpeg(iid, p_idx, "frame")
                if crop_bytes is None and frame_bytes is None:
                    continue
                crop_rel = f"assets/photos/{iid}/{p_idx}_crop.jpg"
                frame_rel = f"assets/photos/{iid}/{p_idx}_frame.jpg"
                if crop_bytes is not None:
                    _add(crop_rel, crop_bytes)
                if frame_bytes is not None:
                    _add(frame_rel, frame_bytes)
                photos_list.append(
                    {
                        "index": p_idx,
                        "label": str(p_rec.get("label") or f"视角 {p_idx + 1}"),
                        "frame_id": str(p_rec.get("frame_id") or ""),
                        "dist_m": float(p_rec.get("dist_m") or 0.0),
                        "crop_url": crop_rel if crop_bytes is not None else frame_rel,
                        "frame_url": frame_rel if frame_bytes is not None else crop_rel,
                    }
                )
        if not photos_list and rel_thumb is not None:
            photos_list.append(
                {
                    "index": 0,
                    "label": "实拍参考图",
                    "frame_id": "",
                    "dist_m": 0.0,
                    "crop_url": rel_thumb,
                    "frame_url": rel_thumb,
                }
            )
        obj["photos"] = photos_list

    payload["bundle_format"] = "scenedex-bundle-v1"
    payload_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    _add("scene_payload.json", payload_bytes)
    return payload, assets


def _write_assets_to_zip(zf: zipfile.ZipFile, assets: list[tuple[str, Path | bytes]], prefix: str = "") -> None:
    norm_prefix = f"{prefix.strip('/')}/" if prefix.strip("/") else ""
    for rel, content in assets:
        arcname = f"{norm_prefix}{rel}"
        ext = Path(rel).suffix.lower()
        comp = zipfile.ZIP_STORED if ext in _PRECOMPRESSED_EXTS else zipfile.ZIP_DEFLATED
        if isinstance(content, Path):
            zf.write(content, arcname=arcname, compress_type=comp)
        else:
            zf.writestr(zipfile.ZipInfo(arcname), content, compress_type=comp)


def export_scene_bundle_bytes(
    store_or_dir: SceneMapStore | Path | str,
    *,
    include_video: bool = True,
    include_ar_video: bool = False,
    include_photos: bool = False,
    max_photos_per_object: int = 2,
    video_max_mb: float | None = None,
) -> bytes:
    """Serialize a Stage 5 scene into an in-memory `.zip` bundle."""
    store = store_or_dir if isinstance(store_or_dir, SceneMapStore) else SceneMapStore(Path(store_or_dir))
    _, assets = build_static_scene_assets(
        store,
        include_video=include_video,
        include_ar_video=include_ar_video,
        include_photos=include_photos,
        max_photos_per_object=max_photos_per_object,
        video_max_mb=video_max_mb,
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", allowZip64=True) as zf:
        _write_assets_to_zip(zf, assets)
    return buf.getvalue()


def export_scene_bundle(
    stage5_dir: Path | str,
    out_zip: Path | str,
    *,
    include_video: bool = True,
    include_ar_video: bool = False,
    include_photos: bool = False,
    max_photos_per_object: int = 2,
    video_max_mb: float | None = None,
    wrap_folder: bool = False,
) -> dict[str, Any]:
    """Export one Stage 5 scene directory into a portable `.zip` map bundle on disk."""
    store = SceneMapStore(Path(stage5_dir))
    payload, assets = build_static_scene_assets(
        store,
        include_video=include_video,
        include_ar_video=include_ar_video,
        include_photos=include_photos,
        max_photos_per_object=max_photos_per_object,
        video_max_mb=video_max_mb,
    )
    out_path = Path(out_zip).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"scenedex_{store.scene_id}" if wrap_folder else ""
    with zipfile.ZipFile(out_path, mode="w", allowZip64=True) as zf:
        _write_assets_to_zip(zf, assets, prefix=prefix)

    size_bytes = out_path.stat().st_size
    return {
        "scene_id": store.scene_id,
        "output_zip": str(out_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "num_objects": len(payload.get("objects", [])),
        "num_files": len(assets),
        "videos": [v["id"] for v in payload.get("videos", [])],
    }


def _copy_assets_to_dir(dest_dir: Path, assets: list[tuple[str, Path | bytes]]) -> int:
    total_bytes = 0
    for rel, content in assets:
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, Path):
            shutil.copy2(content, target)
        else:
            target.write_bytes(content)
        total_bytes += target.stat().st_size
    return total_bytes


def build_static_site(
    out_dir: Path | str,
    demo_dirs: list[Path | str] | None = None,
    *,
    default_scene_id: str | None = None,
    submit_url: str = "",
    submit_label: str = "提交视频试建",
    include_video: bool = True,
    include_ar_video: bool = False,
    include_photos: bool = False,
    max_photos_per_object: int = 2,
    video_max_mb: float | None = 25.0,
    clean: bool = True,
) -> dict[str, Any]:
    """Build a static GitHub Pages viewer site with optional built-in demo scenes."""
    out_path = Path(out_dir).resolve()
    if clean and out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    # Copy core static frontend files & offline vendor bundle (Three.js + mini_zip)
    for fname in _STATIC_SITE_FILES:
        src = STATIC_DIR / fname
        if src.is_file():
            shutil.copy2(src, out_path / fname)
    vendor_src = STATIC_DIR / "vendor"
    if vendor_src.is_dir():
        shutil.copytree(vendor_src, out_path / "vendor", dirs_exist_ok=True)

    # Prevent GitHub Pages Jekyll processing
    (out_path / ".nojekyll").write_text("", encoding="utf-8")

    demos_root = out_path / "demos"
    demos_root.mkdir(parents=True, exist_ok=True)

    scenes_manifest: list[dict[str, Any]] = []
    large_file_warnings: list[str] = []
    total_demo_bytes = 0

    for d in demo_dirs or []:
        store = SceneMapStore(Path(d))
        summary = store.get_summary()
        payload, assets = build_static_scene_assets(
            store,
            include_video=include_video,
            include_ar_video=include_ar_video,
            include_photos=include_photos,
            max_photos_per_object=max_photos_per_object,
            video_max_mb=video_max_mb,
        )
        scene_out = demos_root / store.scene_id
        scene_bytes = _copy_assets_to_dir(scene_out, assets)
        total_demo_bytes += scene_bytes

        # Check GitHub file size thresholds (50 MB warning, 100 MB hard reject)
        for p in scene_out.rglob("*"):
            if p.is_file():
                mb = p.stat().st_size / (1024 * 1024)
                if mb >= 50.0:
                    large_file_warnings.append(f"{p.relative_to(out_path)} ({mb:.1f} MB)")

        scenes_manifest.append(
            {
                "scene_id": store.scene_id,
                "title": summary["title"],
                "source_type": summary["source_type"],
                "label": summary["label"],
                "room_type_zh": summary["room_type_zh"],
                "area_m2": summary["area_m2"],
                "num_objects": len(payload.get("objects", [])),
                "num_walls": summary["num_walls"],
                "has_source_video": any(v["id"] == "source" for v in payload.get("videos", [])),
                "has_ar_video": any(v["id"] == "ar" for v in payload.get("videos", [])),
                "path": f"demos/{store.scene_id}",
                "payload_url": f"demos/{store.scene_id}/scene_payload.json",
                "size_mb": round(scene_bytes / (1024 * 1024), 2),
            }
        )

    valid_ids = [s["scene_id"] for s in scenes_manifest]
    chosen_default = default_scene_id if default_scene_id in valid_ids else (valid_ids[0] if valid_ids else None)

    manifest = {
        "mode": "static",
        "default_scene_id": chosen_default,
        "submit_url": submit_url.strip(),
        "submit_label": submit_label.strip() or "提交视频试建",
        "scenes": scenes_manifest,
    }
    (demos_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    total_site_bytes = sum(p.stat().st_size for p in out_path.rglob("*") if p.is_file())
    return {
        "out_dir": str(out_path),
        "default_scene_id": chosen_default,
        "scenes": scenes_manifest,
        "total_size_mb": round(total_site_bytes / (1024 * 1024), 2),
        "demos_size_mb": round(total_demo_bytes / (1024 * 1024), 2),
        "large_file_warnings": large_file_warnings,
    }
