"""Interactive 3D Scene Map Viewer & Semantic Editor backend (stdlib ThreadingHTTPServer).

Serves the offline Three.js 3D Studio UI, the complete Stage 5 architectural + furniture GLB,
object close-up thumbnails, and live validated REST endpoints to inspect, edit, reset, or
delete object semantic profiles persisted directly to `scene_graph.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from scenedex.pipeline.stage3_profiler import obb_world_wdh_cm
from scenedex.schema import ObjectInstance, SceneMap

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


class SceneMapStore:
    """Thread-safe wrapper over `scene_graph.json` supporting validated edits & reset."""

    def __init__(self, stage5_dir: Path) -> None:
        self.stage5_dir = stage5_dir.resolve()
        self.map_dir = self.stage5_dir / "scene_map"
        self.glb_path = self.stage5_dir / "scene_stage5_complete.glb"
        self.thumbs_dir = self.map_dir / "assets" / "thumbs"
        self._lock = threading.RLock()
        self._scene_map = SceneMap.load(self.map_dir)

    def _serialize_object(self, obj: ObjectInstance) -> dict[str, Any]:
        d = obj.model_dump(mode="json")
        w_cm, d_cm, h_cm = obb_world_wdh_cm(obj)
        d["wdh_cm"] = [round(w_cm, 1), round(d_cm, 1), round(h_cm, 1)]
        d["corners_3d"] = [[round(float(c), 4) for c in pt] for pt in obj.obb.corners()]
        thumb = self.thumbs_dir / f"{obj.instance_id}.jpg"
        d["thumb_url"] = f"/scene_assets/thumbs/{obj.instance_id}.jpg" if thumb.is_file() else None
        return d

    def get_scene_payload(self) -> dict[str, Any]:
        with self._lock:
            sm = self._scene_map
            return {
                "scene_id": sm.scene_id,
                "dataset": sm.dataset,
                "coordinate_frame": sm.coordinate_frame,
                "glb_url": "/scene_assets/scene_stage5_complete.glb",
                "metadata": sm.metadata,
                "structures": [s.model_dump(mode="json") for s in sm.structures],
                "ground_lines": [g.model_dump(mode="json") for g in sm.ground_lines],
                "objects": [self._serialize_object(o) for o in sm.objects],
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

    def update_object(self, instance_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            obj = self._find_obj(instance_id)
            if obj is None:
                raise KeyError(f"Unknown instance_id: {instance_id}")

            extra = dict(obj.extra or {})
            # Preserve original Qwen/Stage5 snapshot on first user edit for one-click reset
            if "original_profile" not in extra:
                extra["original_profile"] = {
                    "profile": obj.profile.model_dump(mode="json"),
                    "mobility": obj.mobility,
                    "name_zh": extra.get("name_zh", ""),
                    "description_zh": extra.get("description_zh", ""),
                }

            p = obj.profile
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

            p.source = "user_edited"
            extra["user_edited"] = True
            extra["user_edited_at"] = datetime.now(timezone.utc).isoformat()
            obj.extra = extra

            # Validate full schema before atomic disk write
            validated = SceneMap.model_validate(self._scene_map.model_dump(mode="json"))
            self._scene_map = validated
            self._scene_map.save(self.map_dir)
            updated = self._find_obj(instance_id)
            assert updated is not None
            return self._serialize_object(updated)

    def reset_object(self, instance_id: str) -> dict[str, Any]:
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

            validated = SceneMap.model_validate(self._scene_map.model_dump(mode="json"))
            self._scene_map = validated
            self._scene_map.save(self.map_dir)
            restored = self._find_obj(instance_id)
            assert restored is not None
            return self._serialize_object(restored)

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

            validated = SceneMap.model_validate(self._scene_map.model_dump(mode="json"))
            self._scene_map = validated
            self._scene_map.save(self.map_dir)
            return {"deleted": instance_id, "remaining": len(self._scene_map.objects)}


class _RobustThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


def create_viewer_server(stage5_dir: str | Path, host: str = "0.0.0.0", port: int = 8090) -> ThreadingHTTPServer:
    store = SceneMapStore(Path(stage5_dir))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[viewer] {self.address_string()} - {fmt % args}", flush=True)

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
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
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                self.close_connection = True

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _serve_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json({"error": f"Not found: {path.name}"}, status=HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif path.suffix == ".glb":
                ctype = "model/gltf-binary"
            elif not ctype:
                ctype = "application/octet-stream"
            self._send_bytes(path.read_bytes(), ctype)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/health":
                self._send_json({"status": "ok", "scene_id": store._scene_map.scene_id})
                return
            if path == "/api/scene":
                self._send_json(store.get_scene_payload())
                return
            if path == "/api/export":
                raw = store.export_raw_json()
                self._send_bytes(
                    raw,
                    "application/json; charset=utf-8",
                    extra_headers={"Content-Disposition": f'attachment; filename="scene_graph_{store._scene_map.scene_id}.json"'},
                )
                return
            if path == "/scene_assets/scene_stage5_complete.glb":
                self._serve_file(store.glb_path)
                return
            if path.startswith("/scene_assets/thumbs/"):
                fname = Path(path).name
                self._serve_file(store.thumbs_dir / fname)
                return

            # Static frontend files
            rel = "index.html" if path in {"/", ""} else path.lstrip("/")
            candidate = (STATIC_DIR / rel).resolve()
            if not str(candidate).startswith(str(STATIC_DIR.resolve())):
                self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                return
            self._serve_file(candidate)

        def do_PUT(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path.startswith("/api/objects/"):
                iid = path[len("/api/objects/"):].strip("/")
                try:
                    patch = self._read_json_body()
                    updated = store.update_object(iid, patch)
                    self._send_json({"ok": True, "object": updated})
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path.startswith("/api/objects/") and path.endswith("/reset"):
                iid = path[len("/api/objects/") : -len("/reset")].strip("/")
                try:
                    restored = store.reset_object(iid)
                    self._send_json({"ok": True, "object": restored})
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path.startswith("/api/objects/"):
                iid = path[len("/api/objects/"):].strip("/")
                try:
                    res = store.delete_object(iid)
                    self._send_json({"ok": True, **res})
                except KeyError as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return _RobustThreadingHTTPServer((host, port), Handler)
