"""SQLite-backed asynchronous job queue & GPU worker manager for SceneDex phone video uploads.

Provides:
  - Thread-safe persistent SQLite store (`<jobs_dir>/jobs.db`, WAL mode)
  - Streaming / chunked file upload support (`write_chunk`, `finalize_upload`) safe over
    reverse-proxy limits and mobile networks, with sparse-offset protection & size caps
  - Strict idle-GPU queueing via `nvidia-smi` (respects `--gpu-ids` pool, never steals busy GPUs
    when `strict_gpu_queue=True`, exposes live GPU pool & FIFO queue position)
  - Anonymous capability tokens (`owner_token`) & per-IP rate limiting for safe `--public-mode`
  - Clean process-group subprocess execution (`start_new_session=True`) with timeout enforcement
    so GPU VRAM is fully reclaimed between jobs and zombie subprocesses are never left behind
  - Periodic cleanup of abandoned uploads and expired public jobs
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import uuid


ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}
ALLOWED_SCENE_TYPES = {"indoor", "tabletop", "retail"}
UNIFIED_PIPELINE_MODE = "quality"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat(timespec="seconds")


def _parse_iso_utc(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _sanitize_public_stage_and_message(stage: str, message: str) -> tuple[str, str]:
    """Map internal pipeline stages/messages to product-level public copy without model names."""
    st = (stage or "").strip().lower()
    if st == "uploading":
        return "上传视频", message if "已上传" in message or "上传" in message else "正在上传视频..."
    if st == "queued":
        return "排队等待", "已进入排队队列，正在等待空闲算力..."
    if st == "starting":
        return "准备任务", "已开始执行 3D 场景重建..."
    if any(k in st for k in ("stage1", "extract", "frame", "da3", "geom", "colmap", "submap")):
        return "空间几何重建", "正在解析视频关键帧与三维空间结构..."
    if any(k in st for k in ("stage2", "sam", "dino", "cluster", "segment")):
        return "3D 物体识别", "正在识别与聚合场景中的三维物体..."
    if any(k in st for k in ("stage6", "struct_qc", "qc")):
        return "结构质检", "正在执行 3D 物体结构常识自识别与空间重叠碰撞质检..."
    if any(k in st for k in ("stage4", "mesh", "gen3d", "hy3d", "hunyuan", "tripo", "metric6d", "localize", "qa", "uv")):
        return "精细 3D 建模", "正在生成完整 3D 物体网格与高清纹理..."
    if any(k in st for k in ("stage3_5", "valuat", "price")):
        return "物体价值分析", "正在估算场景物体的参考价值区间..."
    if "recall" in st:
        return "关系补检", "正在结合空间支撑关系补检遗漏或残缺的主家具..."
    if any(k in st for k in ("stage3", "vlm", "qwen", "profile")):
        return "前置语义建档", "正在识别物体真实类别、空间关系与细粒度档案..."
    if any(k in st for k in ("stage5", "struct", "spatial", "layout", "export", "glb")):
        return "场景组装导出", "正在组装封闭建筑壳体、估价并封装 3D 场景..."
    if st == "done":
        return "重建完成", message if "重建完成" in message else "重建完成，可打开 3D 场景图鉴或下载地图包"
    if st in {"failed", "interrupted"}:
        return "处理中断", "重建失败，可点击重试或更换平稳拍摄的视频"
    return "三维重建中", "正在执行自动 3D 场景重建..."


def _sanitize_public_error(err: str) -> str:
    """Keep user-actionable validation/timeout errors, mask raw internal stack/CLI traces."""
    raw = (err or "").strip()
    if not raw:
        return ""
    safe_prefixes = (
        "上传的文件不是有效",
        "未检测到有效视频",
        "视频分辨率异常",
        "上传体积超出上限",
        "视频文件过大",
        "任务运行超时",
        "服务重启导致任务中断",
    )
    if raw.startswith(safe_prefixes):
        return raw
    return "视频重建过程中发生异常，可点击重试或更换一段平稳拍摄的视频"


def _sanitize_slug(text: str, max_len: int = 24) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip()).strip("_-").lower()
    return cleaned[:max_len]


def _query_nvidia_smi_gpus(allowed_gpus: list[int] | None = None) -> list[dict[str, Any]]:
    """Query nvidia-smi for GPU memory and utilization metrics."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        rows: list[dict[str, Any]] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            gid = int(parts[0])
            if allowed_gpus is not None and gid not in allowed_gpus:
                continue
            rows.append(
                {
                    "gpu_id": gid,
                    "memory_used_mib": int(parts[1]),
                    "memory_total_mib": int(parts[2]),
                    "utilization_gpu": int(parts[3]),
                }
            )
        return rows
    except Exception:
        return []


def inspect_gpu_pool(
    allowed_gpus: list[int] | None = None,
    *,
    max_used_mib: int = 12288,
    max_util_pct: int = 45,
    assigned_gpus: set[int] | None = None,
    gpu_probe_fn: Callable[[list[int] | None], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Return structured status of the configured GPU pool for scheduling & UI display."""
    assigned = assigned_gpus or set()
    probe = gpu_probe_fn or _query_nvidia_smi_gpus
    raw = probe(allowed_gpus)
    if allowed_gpus is not None:
        raw = [r for r in raw if int(r["gpu_id"]) in allowed_gpus]

    gpus: list[dict[str, Any]] = []
    for r in sorted(raw, key=lambda x: int(x["gpu_id"])):
        gid = int(r["gpu_id"])
        mem_used = int(r.get("memory_used_mib", 0))
        mem_total = int(r.get("memory_total_mib", 0))
        util = int(r.get("utilization_gpu", 0))
        if gid in assigned:
            st = "assigned"
        elif mem_used <= max_used_mib and util <= max_util_pct:
            st = "idle"
        else:
            st = "busy"
        gpus.append(
            {
                "gpu_id": gid,
                "memory_used_mib": mem_used,
                "memory_total_mib": mem_total,
                "utilization_gpu": util,
                "status": st,
            }
        )

    return {
        "gpus": gpus,
        "total": len(gpus),
        "idle": sum(1 for g in gpus if g["status"] == "idle"),
        "assigned": sum(1 for g in gpus if g["status"] == "assigned"),
        "busy": sum(1 for g in gpus if g["status"] == "busy"),
    }


def select_free_gpus(
    allowed_gpus: list[int] | None = None,
    *,
    max_gpus: int = 4,
    max_used_mib: int = 12288,
    max_util_pct: int = 45,
    exclude_gpus: set[int] | None = None,
    require_idle: bool = False,
    gpu_probe_fn: Callable[[list[int] | None], list[dict[str, Any]]] | None = None,
) -> list[int]:
    """Query GPU status and return up to `max_gpus` idle GPUs sorted by lowest used memory.

    When `require_idle=True` (strict GPU queue mode), returns `[]` if no allowed GPU is
    genuinely idle instead of falling back to stealing a busy GPU.
    """
    excluded = exclude_gpus or set()
    probe = gpu_probe_fn or _query_nvidia_smi_gpus
    raw = probe(allowed_gpus)
    candidates: list[tuple[int, int, int]] = []  # (mem_mib, util_pct, gpu_idx)
    for r in raw:
        gid = int(r["gpu_id"])
        if gid in excluded:
            continue
        if allowed_gpus is not None and gid not in allowed_gpus:
            continue
        candidates.append((int(r.get("memory_used_mib", 0)), int(r.get("utilization_gpu", 0)), gid))

    if candidates:
        candidates.sort()
        idle = [gid for mem, util, gid in candidates if mem <= max_used_mib and util <= max_util_pct]
        if idle:
            chosen = idle
        elif require_idle:
            return []
        else:
            chosen = [candidates[0][2]]
        if max_gpus > 0:
            chosen = chosen[:max_gpus]
        return chosen

    if require_idle:
        return []
    if allowed_gpus:
        avail = [g for g in allowed_gpus if g not in excluded]
        if avail:
            return avail[:max_gpus] if max_gpus > 0 else avail
    return []


def select_freest_gpu(allowed_gpus: list[int] | None = None) -> int | None:
    """Query nvidia-smi and return the GPU index with lowest used memory."""
    gpus = select_free_gpus(allowed_gpus, max_gpus=1)
    return gpus[0] if gpus else None


def validate_video_file(path: Path) -> dict[str, Any]:
    """Verify via `ffprobe` that `path` contains a real decodable video stream."""
    if shutil.which("ffprobe") is None:
        return {"validated": False}
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,width,height:format=duration",
                "-of", "json",
                str(path),
            ],
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        info = json.loads(out or "{}")
    except Exception as exc:
        raise ValueError("上传的文件不是有效可解码的视频（请上传手机拍摄的 MP4 / MOV / WebM 视频）") from exc

    streams = info.get("streams") or []
    if not streams:
        raise ValueError("未检测到有效视频画面流，请重新选择视频文件")
    st0 = streams[0]
    width = int(st0.get("width") or 0)
    height = int(st0.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("视频分辨率异常，无法解码")
    dur = None
    try:
        raw_dur = (info.get("format") or {}).get("duration")
        if raw_dur is not None:
            dur = float(raw_dur)
    except (TypeError, ValueError):
        dur = None
    return {
        "validated": True,
        "codec": str(st0.get("codec_name") or ""),
        "width": width,
        "height": height,
        "duration_s": dur,
    }


def _terminate_proc_group(proc: subprocess.Popen[str]) -> None:
    """Cleanly terminate a subprocess and its entire process group (prevents GPU VRAM leaks)."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        proc.wait(timeout=6)
        return
    except Exception:
        pass
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
        proc.wait(timeout=3)
        return
    except Exception:
        pass
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class JobManager:
    """Persistent upload job manager + background GPU worker pool."""

    def __init__(
        self,
        jobs_dir: Path,
        results_dir: Path,
        *,
        python_executable: str | Path | None = None,
        pipeline_script: Path | None = None,
        vlm_api_base: str = "",
        vlm_api_model: str = "Qwen4-35B-A3B-FP8",
        allowed_gpus: list[int] | None = None,
        gpus_per_job: int = 4,
        max_upload_mb: int = 0,
        max_concurrent_jobs: int = 1,
        access_code: str = "",
        public_mode: bool = False,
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
        gpu_max_util_pct: int = 45,
        gpu_probe_fn: Callable[[list[int] | None], list[dict[str, Any]]] | None = None,
        on_scene_ready: Callable[[str], None] | None = None,
        auto_start_worker: bool = True,
    ) -> None:
        self.jobs_dir = Path(jobs_dir).resolve()
        self.results_dir = Path(results_dir).resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        repo_root = Path(__file__).resolve().parents[3]
        self.repo_root = repo_root
        self.python_executable = str(python_executable or sys.executable)
        self.pipeline_script = Path(pipeline_script or (repo_root / "scripts" / "run_phone_video.py")).resolve()
        self.vlm_api_base = (vlm_api_base or os.environ.get("SCENEDEX_VLM_API_BASE") or "").strip()
        self.vlm_api_model = (vlm_api_model or os.environ.get("SCENEDEX_VLM_API_MODEL") or "Qwen4-35B-A3B-FP8").strip()
        self.allowed_gpus = list(allowed_gpus) if allowed_gpus else None
        self.gpus_per_job = int(gpus_per_job)
        self.max_upload_bytes = int(max_upload_mb) * 1024 * 1024 if int(max_upload_mb) > 0 else 0
        self.max_concurrent_jobs = max(1, int(max_concurrent_jobs))
        self.access_code = access_code.strip()

        # Public anonymous security & queueing policy
        self.public_mode = bool(public_mode)
        self.strict_gpu_queue = bool(public_mode) if strict_gpu_queue is None else bool(strict_gpu_queue)
        self.max_queue_size = max(0, int(max_queue_size))
        self.max_active_per_ip = max(0, int(max_active_per_ip))
        self.max_jobs_per_ip_hour = max(0, int(max_jobs_per_ip_hour))
        self.min_free_disk_bytes = int(max(0.0, float(min_free_disk_gb)) * 1024 * 1024 * 1024)
        self.retention_hours = max(0.0, float(retention_hours))
        self.upload_ttl_minutes = max(1.0, float(upload_ttl_minutes))
        self.job_timeout_seconds = max(0.0, float(job_timeout_minutes) * 60.0)
        self.validate_video = bool(public_mode) if validate_video is None else bool(validate_video)
        self.gpu_max_used_mib = max(512, int(gpu_max_used_mib))
        self.gpu_max_util_pct = max(5, min(100, int(gpu_max_util_pct)))
        self.gpu_probe_fn = gpu_probe_fn
        self.on_scene_ready = on_scene_ready

        self.db_path = self.jobs_dir / "jobs.db"
        self._db_lock = threading.RLock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._active_procs: dict[str, subprocess.Popen[str]] = {}
        self._active_job_gpus: dict[str, list[int]] = {}
        self._last_cleanup_ts = 0.0
        self._init_db()
        self._recover_interrupted_jobs()

        self._worker_threads: list[threading.Thread] = []
        if auto_start_worker:
            self.start_worker()

    # ------------------------------------------------------------------
    # SQLite schema & helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    scene_id TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_size INTEGER NOT NULL DEFAULT 0,
                    bytes_received INTEGER NOT NULL DEFAULT 0,
                    scene_type TEXT NOT NULL DEFAULT 'indoor',
                    mode TEXT NOT NULL DEFAULT 'quality',
                    extra_prompts TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'uploading',
                    stage TEXT NOT NULL DEFAULT 'uploading',
                    progress INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '',
                    gpu_id INTEGER,
                    gpu_ids TEXT NOT NULL DEFAULT '[]',
                    num_objects INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    raw_video_path TEXT NOT NULL DEFAULT '',
                    output_dir TEXT NOT NULL DEFAULT '',
                    work_dir TEXT NOT NULL DEFAULT '',
                    log_path TEXT NOT NULL DEFAULT '',
                    owner_token TEXT NOT NULL DEFAULT '',
                    client_ip TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    started_at TEXT NOT NULL DEFAULT '',
                    finished_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            for col_name, col_def in (
                ("owner_token", "TEXT NOT NULL DEFAULT ''"),
                ("client_ip", "TEXT NOT NULL DEFAULT ''"),
                ("gpu_ids", "TEXT NOT NULL DEFAULT '[]'"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")
            conn.commit()

    def _recover_interrupted_jobs(self) -> None:
        """Mark stale 'running' jobs from a prior process crash as failed/interrupted."""
        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    stage = 'interrupted',
                    error = '服务重启导致任务中断，可点击重试继续重建',
                    finished_at = ?
                WHERE status = 'running'
                """,
                (_utc_now_iso(),),
            )
            conn.commit()

    def _queue_positions_unlocked(self, conn: sqlite3.Connection) -> dict[str, int]:
        rows = conn.execute(
            "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY created_at ASC"
        ).fetchall()
        return {str(r["job_id"]): idx + 1 for idx, r in enumerate(rows)}

    def _row_to_dict(
        self,
        row: sqlite3.Row,
        *,
        include_token: bool = False,
        queue_positions: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        d = dict(row)
        owner_tok = str(d.pop("owner_token", "") or "")
        d.pop("client_ip", None)
        try:
            d["extra_prompts"] = json.loads(d.get("extra_prompts") or "[]")
        except Exception:
            d["extra_prompts"] = []
        try:
            d["gpu_ids"] = json.loads(d.get("gpu_ids") or "[]")
        except Exception:
            d["gpu_ids"] = []

        wdir = Path(d["work_dir"]) if d.get("work_dir") else None
        odir = Path(d["output_dir"]) if d.get("output_dir") else None
        has_preview = bool(
            (odir and (odir / "preview_grid.jpg").is_file())
            or (wdir and (wdir / "preview_grid.jpg").is_file())
        )
        tok_qs = f"?token={owner_tok}" if (self.public_mode and include_token and owner_tok) else ""
        tok_amp = f"&token={owner_tok}" if (self.public_mode and include_token and owner_tok) else ""
        d["preview_url"] = f"/job_assets/{d['job_id']}/preview_grid.jpg{tok_qs}" if has_preview else None
        d["viewer_url"] = f"/?scene={d['scene_id']}{tok_amp}" if d["status"] == "done" else None
        d["bundle_url"] = (
            f"/api/scenes/{d['scene_id']}/bundle.zip{tok_qs}" if d["status"] == "done" else None
        )
        if queue_positions is not None:
            d["queue_position"] = queue_positions.get(str(d["job_id"]))
        else:
            d["queue_position"] = None
        if include_token and owner_tok:
            d["owner_token"] = owner_tok
        # Never leak internal server paths, hardware IDs, or model/pipeline details in public mode
        if self.public_mode:
            d.pop("raw_video_path", None)
            d.pop("output_dir", None)
            d.pop("work_dir", None)
            d.pop("log_path", None)
            d.pop("gpu_id", None)
            d.pop("gpu_ids", None)
            pub_stage, pub_msg = _sanitize_public_stage_and_message(
                str(d.get("stage") or d.get("status") or ""),
                str(d.get("message") or ""),
            )
            d["stage"] = pub_stage
            d["message"] = pub_msg
            if d.get("error"):
                d["error"] = _sanitize_public_error(str(d["error"]))
        return d

    def check_access_code(self, provided: str | None) -> bool:
        if not self.access_code:
            return True
        return (provided or "").strip() == self.access_code

    def verify_job_token(self, job_id: str, token: str | None) -> bool:
        if not token:
            return False
        with self._db_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT owner_token FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None or not row["owner_token"]:
            return False
        return secrets.compare_digest(str(row["owner_token"]), str(token).strip())

    def get_all_job_scene_ids(self) -> set[str]:
        with self._db_lock, self._connect() as conn:
            rows = conn.execute("SELECT scene_id FROM jobs").fetchall()
        return {str(r["scene_id"]) for r in rows}

    def is_job_scene(self, scene_id: str) -> bool:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT 1 FROM jobs WHERE scene_id = ? LIMIT 1", (scene_id,)).fetchone()
        return row is not None

    def verify_scene_token(self, scene_id: str, token: str | None) -> bool:
        if not token:
            return False
        with self._db_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT owner_token FROM jobs WHERE scene_id = ?",
                (scene_id,),
            ).fetchone()
        if row is None or not row["owner_token"]:
            return False
        return secrets.compare_digest(str(row["owner_token"]), str(token).strip())

    def list_scene_tokens_map(self, tokens: list[str]) -> dict[str, str]:
        """Return `{scene_id: owner_token}` for completed jobs matching `tokens`."""
        clean = [t.strip() for t in tokens if t and t.strip()]
        if not clean:
            return {}
        placeholders = ",".join("?" for _ in clean)
        with self._db_lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT scene_id, owner_token FROM jobs WHERE status = 'done' AND owner_token IN ({placeholders})",
                clean,
            ).fetchall()
        return {str(r["scene_id"]): str(r["owner_token"]) for r in rows}

    def get_queue_status(self) -> dict[str, Any]:
        with self._db_lock, self._connect() as conn:
            counts = {"uploading": 0, "queued": 0, "running": 0, "done": 0, "failed": 0}
            for row in conn.execute("SELECT status, COUNT(*) AS c FROM jobs GROUP BY status").fetchall():
                st = str(row["status"])
                if st in counts:
                    counts[st] = int(row["c"])
            assigned_gpus: set[int] = set()
            for g_list in self._active_job_gpus.values():
                assigned_gpus.update(g_list)

        gpu_pool = inspect_gpu_pool(
            self.allowed_gpus,
            max_used_mib=self.gpu_max_used_mib,
            max_util_pct=self.gpu_max_util_pct,
            assigned_gpus=assigned_gpus,
            gpu_probe_fn=self.gpu_probe_fn,
        )
        active = counts["uploading"] + counts["queued"] + counts["running"]
        return {
            "uploading_count": counts["uploading"],
            "queued_count": counts["queued"],
            "running_count": counts["running"],
            "done_count": counts["done"],
            "failed_count": counts["failed"],
            "active_count": active,
            "max_queue_size": self.max_queue_size,
            "max_concurrent_jobs": self.max_concurrent_jobs,
            "gpus_per_job": self.gpus_per_job,
            "strict_gpu_queue": self.strict_gpu_queue,
            "gpu_pool": gpu_pool,
        }

    # ------------------------------------------------------------------
    # Upload & Job Lifecycle APIs
    # ------------------------------------------------------------------

    def create_job(
        self,
        *,
        filename: str,
        file_size: int = 0,
        title: str = "",
        scene_type: str = "indoor",
        mode: str = UNIFIED_PIPELINE_MODE,
        extra_prompts: list[str] | str | None = None,
        client_ip: str = "",
    ) -> dict[str, Any]:
        ext = Path(filename or "video.mp4").suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTS:
            raise ValueError(f"不支持的视频格式 '{ext}'，支持: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}")
        if self.max_upload_bytes > 0 and file_size > self.max_upload_bytes:
            raise ValueError(f"视频文件过大（上限 {self.max_upload_bytes // (1024 * 1024)} MB）")

        # Opportunistically clean abandoned uploads before checking queue/disk quotas
        self.cleanup_stale_jobs()

        if self.min_free_disk_bytes > 0:
            free_bytes = shutil.disk_usage(self.jobs_dir).free
            if free_bytes < self.min_free_disk_bytes:
                raise ValueError("服务器可用磁盘空间不足，请稍后再试")

        st = (scene_type or "indoor").strip().lower()
        if st not in ALLOWED_SCENE_TYPES:
            st = "indoor"
        md = UNIFIED_PIPELINE_MODE

        if isinstance(extra_prompts, str):
            prompts_list = [p.strip() for p in re.split(r"[,，;\n]+", extra_prompts) if p.strip()]
        elif isinstance(extra_prompts, list):
            prompts_list = [str(p).strip() for p in extra_prompts if str(p).strip()]
        else:
            prompts_list = []
        if self.public_mode:
            prompts_list = [p[:48] for p in prompts_list[:10]]

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]
        job_id = f"job_{stamp}_{short_id}"
        slug = _sanitize_slug(title) or _sanitize_slug(Path(filename).stem)
        scene_id = f"phone_{stamp}_{short_id}" + (f"_{slug[:12]}" if slug else "")
        clean_title = ((title or "").strip() or Path(filename).stem or scene_id)[:48]
        owner_token = secrets.token_urlsafe(24)
        norm_ip = (client_ip or "").strip()[:64]

        now_dt = _utc_now()
        now = now_dt.isoformat(timespec="seconds")

        with self._db_lock, self._connect() as conn:
            if self.max_queue_size > 0:
                active_total = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE status IN ('uploading', 'queued', 'running')"
                    ).fetchone()[0]
                )
                if active_total >= self.max_queue_size:
                    raise ValueError(
                        f"当前排队与处理任务已达上限（{active_total}/{self.max_queue_size}），请稍后再试"
                    )

            if norm_ip and self.max_active_per_ip > 0:
                active_ip = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE client_ip = ? AND status IN ('uploading', 'queued', 'running')",
                        (norm_ip,),
                    ).fetchone()[0]
                )
                if active_ip >= self.max_active_per_ip:
                    raise ValueError(
                        f"同一网络同时最多提交 {self.max_active_per_ip} 个进行中的任务，请等待当前任务完成"
                    )

            if norm_ip and self.max_jobs_per_ip_hour > 0:
                cutoff = (now_dt - timedelta(hours=1)).isoformat(timespec="seconds")
                recent_ip = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE client_ip = ? AND created_at >= ?",
                        (norm_ip, cutoff),
                    ).fetchone()[0]
                )
                if recent_ip >= self.max_jobs_per_ip_hour:
                    raise ValueError(
                        f"提交过于频繁（每小时上限 {self.max_jobs_per_ip_hour} 个任务），请稍后再试"
                    )

            jdir = self.jobs_dir / job_id
            jdir.mkdir(parents=True, exist_ok=True)
            raw_video_path = jdir / f"raw_upload{ext}"
            work_dir = jdir / "work"
            output_dir = self.results_dir / f"stage5_{scene_id}"
            log_path = jdir / "pipeline.log"
            raw_video_path.write_bytes(b"")

            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, scene_id, title, filename, file_size, bytes_received,
                    scene_type, mode, extra_prompts, status, stage, progress, message,
                    raw_video_path, output_dir, work_dir, log_path, owner_token, client_ip, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, 'uploading', 'uploading', 0, '正在上传视频...', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    scene_id,
                    clean_title,
                    Path(filename).name[:120],
                    int(max(0, file_size)),
                    st,
                    md,
                    json.dumps(prompts_list, ensure_ascii=False),
                    str(raw_video_path),
                    str(output_dir),
                    str(work_dir),
                    str(log_path),
                    owner_token,
                    norm_ip,
                    now,
                ),
            )
            conn.commit()
        return self.get_job(job_id, include_token=True)

    def write_chunk(self, job_id: str, offset: int, data: bytes) -> dict[str, Any]:
        """Append or write a chunk at `offset` directly to disk without buffering whole video."""
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT status, raw_video_path FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        if row["status"] != "uploading":
            raise ValueError(f"Job {job_id} is not accepting uploads (status={row['status']})")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        end_pos = offset + len(data)
        if self.max_upload_bytes > 0 and end_pos > self.max_upload_bytes:
            raise ValueError(f"上传体积超出上限 ({self.max_upload_bytes // (1024 * 1024)} MB)")

        raw_path = Path(row["raw_video_path"])
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        cur_size = raw_path.stat().st_size if raw_path.exists() else 0
        if offset > cur_size:
            raise ValueError(f"分片偏移不连续 (offset={offset} > received={cur_size})，请重新上传")

        mode = "r+b" if raw_path.exists() else "wb"
        with raw_path.open(mode) as fh:
            fh.seek(offset)
            fh.write(data)
        actual_size = raw_path.stat().st_size

        with self._db_lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET bytes_received = ?, message = ? WHERE job_id = ?",
                (actual_size, f"已上传 {actual_size / (1024 * 1024):.1f} MB", job_id),
            )
            conn.commit()
        return {"ok": True, "job_id": job_id, "bytes_received": actual_size}

    def finalize_upload(self, job_id: str) -> dict[str, Any]:
        """Validate uploaded video file and transition job into `queued` state."""
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        raw_path = Path(row["raw_video_path"])
        if not raw_path.is_file() or raw_path.stat().st_size == 0:
            raise ValueError("上传的视频文件为空，请重新选择视频上传")
        size = raw_path.stat().st_size
        if self.max_upload_bytes > 0 and size > self.max_upload_bytes:
            raw_path.unlink(missing_ok=True)
            raise ValueError(f"上传体积超出上限 ({self.max_upload_bytes // (1024 * 1024)} MB)")

        if self.validate_video:
            try:
                validate_video_file(raw_path)
            except ValueError as exc:
                raw_path.unlink(missing_ok=True)
                self._mark_failed(job_id, str(exc))
                raise

        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET file_size = ?, bytes_received = ?, status = 'queued',
                    stage = 'queued', progress = 2,
                    message = ?, error = ''
                WHERE job_id = ?
                """,
                (
                    size,
                    size,
                    "上传完成，已进入排队队列..." if self.public_mode else "上传完成，正在排队等待空闲 GPU...",
                    job_id,
                ),
            )
            conn.commit()

        self._wake_event.set()
        return self.get_job(job_id, include_token=True)

    def retry_job(self, job_id: str) -> dict[str, Any]:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        if row["status"] in {"running", "queued"}:
            return self.get_job(job_id, include_token=True)
        raw_path = Path(row["raw_video_path"])
        if not raw_path.is_file() or raw_path.stat().st_size == 0:
            raise ValueError("原始视频文件已不存在，请重新上传")
        with self._db_lock, self._connect() as conn:
            if self.max_queue_size > 0:
                active_total = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE status IN ('uploading', 'queued', 'running')"
                    ).fetchone()[0]
                )
                if active_total >= self.max_queue_size:
                    raise ValueError(
                        f"当前排队任务已达上限（{active_total}/{self.max_queue_size}），请稍后再试"
                    )
            conn.execute(
                """
                UPDATE jobs
                SET status = 'queued', stage = 'queued', progress = 2,
                    message = '已重新加入队列，等待空闲 GPU...', error = '',
                    started_at = '', finished_at = ''
                WHERE job_id = ?
                """,
                (job_id,),
            )
            conn.commit()
        self._wake_event.set()
        return self.get_job(job_id, include_token=True)

    def delete_job(self, job_id: str, delete_scene_output: bool = True) -> dict[str, Any]:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT scene_id, output_dir FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        scene_id = str(row["scene_id"])
        output_dir = str(row["output_dir"] or "")

        proc = self._active_procs.get(job_id)
        if proc is not None:
            _terminate_proc_group(proc)

        with self._db_lock, self._connect() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            conn.commit()

        jdir = self.jobs_dir / job_id
        if jdir.is_dir():
            shutil.rmtree(jdir, ignore_errors=True)
        if delete_scene_output and output_dir:
            odir = Path(output_dir)
            if odir.is_dir() and odir.parent == self.results_dir:
                shutil.rmtree(odir, ignore_errors=True)
        return {"deleted": job_id, "scene_id": scene_id}

    def cleanup_stale_jobs(self, *, force: bool = False) -> dict[str, int]:
        """Remove abandoned uploads (> `upload_ttl_minutes`) and expired jobs (> `retention_hours`)."""
        now_mono = time.monotonic()
        if not force and (now_mono - self._last_cleanup_ts) < 30.0:
            return {"abandoned_deleted": 0, "expired_deleted": 0}
        self._last_cleanup_ts = now_mono

        now = _utc_now()
        abandoned_cutoff = now - timedelta(minutes=self.upload_ttl_minutes)
        expired_cutoff = (now - timedelta(hours=self.retention_hours)) if self.retention_hours > 0 else None

        abandoned_ids: list[str] = []
        expired_ids: list[str] = []
        with self._db_lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT job_id, status, created_at, finished_at FROM jobs WHERE status IN ('uploading', 'done', 'failed')"
            ).fetchall()
        for r in rows:
            st = str(r["status"])
            if st == "uploading":
                cdt = _parse_iso_utc(str(r["created_at"] or ""))
                if cdt is not None and cdt < abandoned_cutoff:
                    abandoned_ids.append(str(r["job_id"]))
            elif expired_cutoff is not None and st in {"done", "failed"}:
                fdt = _parse_iso_utc(str(r["finished_at"] or r["created_at"] or ""))
                if fdt is not None and fdt < expired_cutoff:
                    expired_ids.append(str(r["job_id"]))

        for jid in abandoned_ids:
            try:
                self.delete_job(jid, delete_scene_output=True)
            except Exception:
                pass
        for jid in expired_ids:
            try:
                self.delete_job(jid, delete_scene_output=True)
            except Exception:
                pass
        return {"abandoned_deleted": len(abandoned_ids), "expired_deleted": len(expired_ids)}

    def get_job(
        self,
        job_id: str,
        *,
        include_log: bool = False,
        include_token: bool = False,
    ) -> dict[str, Any]:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            qpos = self._queue_positions_unlocked(conn)
        d = self._row_to_dict(row, include_token=include_token, queue_positions=qpos)
        if include_log and not self.public_mode:
            d["log_tail"] = self.read_log_tail(job_id, max_lines=60)
        elif include_log:
            d["log_tail"] = ""
        return d

    def list_jobs(self, limit: int = 50, *, include_token: bool = False) -> list[dict[str, Any]]:
        with self._db_lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            qpos = self._queue_positions_unlocked(conn)
        return [self._row_to_dict(r, include_token=include_token, queue_positions=qpos) for r in rows]

    def list_jobs_for_tokens(self, tokens: list[str], limit: int = 50) -> list[dict[str, Any]]:
        """Return only jobs belonging to the caller's anonymous `owner_token` list."""
        clean = [t.strip() for t in tokens if t and t.strip()]
        if not clean:
            return []
        placeholders = ",".join("?" for _ in clean)
        with self._db_lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM jobs WHERE owner_token IN ({placeholders}) ORDER BY created_at DESC LIMIT ?",
                [*clean, int(limit)],
            ).fetchall()
            qpos = self._queue_positions_unlocked(conn)
        return [self._row_to_dict(r, include_token=True, queue_positions=qpos) for r in rows]

    def get_job_asset_path(self, job_id: str, filename: str) -> Path | None:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT output_dir, work_dir FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        safe_name = Path(filename).name
        for base in (row["output_dir"], row["work_dir"]):
            if base:
                cand = Path(base) / safe_name
                if cand.is_file():
                    return cand
        return None

    def read_log_tail(self, job_id: str, max_lines: int = 60) -> str:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT log_path FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None or not row["log_path"]:
            return ""
        lp = Path(row["log_path"])
        if not lp.is_file():
            return ""
        try:
            lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max_lines:])
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Background GPU Worker Pool
    # ------------------------------------------------------------------

    def start_worker(self) -> None:
        self._worker_threads = [t for t in self._worker_threads if t.is_alive()]
        if len(self._worker_threads) >= self.max_concurrent_jobs:
            return
        self._stop_event.clear()
        for idx in range(len(self._worker_threads), self.max_concurrent_jobs):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"scenedex-job-worker-{idx}",
                daemon=True,
            )
            t.start()
            self._worker_threads.append(t)

    def stop_worker(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        for proc in list(self._active_procs.values()):
            _terminate_proc_group(proc)

    def _claim_next_queued_job(self) -> tuple[dict[str, Any], list[int]] | None:
        with self._db_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None

            job_id = str(row["job_id"])
            busy_gpus: set[int] = set()
            for g_list in self._active_job_gpus.values():
                busy_gpus.update(g_list)

            gpu_list = select_free_gpus(
                self.allowed_gpus,
                max_gpus=self.gpus_per_job,
                max_used_mib=self.gpu_max_used_mib,
                max_util_pct=self.gpu_max_util_pct,
                exclude_gpus=busy_gpus,
                require_idle=self.strict_gpu_queue,
                gpu_probe_fn=self.gpu_probe_fn,
            )

            # Strict GPU queue mode: never launch on a busy GPU; wait cleanly in queue
            if self.strict_gpu_queue and not gpu_list:
                # Only allow CPU fallback if no GPUs exist at all AND no allowed_gpus were configured
                pool = inspect_gpu_pool(
                    self.allowed_gpus,
                    max_used_mib=self.gpu_max_used_mib,
                    max_util_pct=self.gpu_max_util_pct,
                    assigned_gpus=busy_gpus,
                    gpu_probe_fn=self.gpu_probe_fn,
                )
                if pool["total"] > 0 or self.allowed_gpus:
                    wait_msg = (
                        "当前算力繁忙，正在排队等待处理..."
                        if self.public_mode
                        else "GPU 池当前忙碌中，正在排队等待空闲显卡..."
                    )
                    conn.execute(
                        "UPDATE jobs SET message = ? WHERE job_id = ? AND status = 'queued'",
                        (wait_msg, job_id),
                    )
                    conn.commit()
                    return None

            self._active_job_gpus[job_id] = list(gpu_list)
            primary_gpu = gpu_list[0] if gpu_list else None
            if self.public_mode:
                gpu_msg = "已开始执行 3D 重建流水线..."
            elif len(gpu_list) > 1:
                gpu_msg = f"已分配 {len(gpu_list)} 张 GPU ({','.join(str(g) for g in gpu_list)})，正在启动重建流水线..."
            elif primary_gpu is not None:
                gpu_msg = f"已分配 GPU {primary_gpu}，正在启动重建流水线..."
            else:
                gpu_msg = "正在启动重建流水线..."
            conn.execute(
                """
                UPDATE jobs
                SET status = 'running', stage = 'starting', progress = 3,
                    gpu_id = ?, gpu_ids = ?, started_at = ?, message = ?
                WHERE job_id = ?
                """,
                (
                    primary_gpu,
                    json.dumps(gpu_list),
                    _utc_now_iso(),
                    gpu_msg,
                    job_id,
                ),
            )
            conn.commit()
            raw_row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert raw_row is not None
            return dict(raw_row), gpu_list

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.cleanup_stale_jobs()
            except Exception:
                pass
            claimed = self._claim_next_queued_job()
            if claimed is None:
                self._wake_event.wait(timeout=2.0)
                self._wake_event.clear()
                continue
            job_row, gpu_list = claimed
            try:
                self._execute_job(job_row, gpu_list)
            finally:
                with self._db_lock:
                    self._active_job_gpus.pop(str(job_row["job_id"]), None)
                # Wake sibling workers immediately when a GPU frees up
                self._wake_event.set()

    def _execute_job(self, job: dict[str, Any], gpu_list: list[int] | None = None) -> None:
        job_id = str(job["job_id"])
        work_dir = Path(job["work_dir"])
        out_dir = Path(job["output_dir"])
        log_path = Path(job["log_path"])
        progress_file = work_dir / "progress.json"
        work_dir.mkdir(parents=True, exist_ok=True)
        if progress_file.exists():
            progress_file.unlink(missing_ok=True)

        extra_prompts_raw = job.get("extra_prompts")
        if isinstance(extra_prompts_raw, str):
            try:
                extra_prompts = json.loads(extra_prompts_raw)
            except Exception:
                extra_prompts = []
        elif isinstance(extra_prompts_raw, list):
            extra_prompts = extra_prompts_raw
        else:
            extra_prompts = []

        cmd = [
            self.python_executable,
            str(self.pipeline_script),
            "--video", str(job["raw_video_path"]),
            "--scene-id", str(job["scene_id"]),
            "--title", str(job["title"]),
            "--out-dir", str(out_dir),
            "--work-dir", str(work_dir),
            "--progress-file", str(progress_file),
            "--scene-type", str(job["scene_type"]),
        ]
        if extra_prompts:
            cmd.append("--extra-prompts")
            cmd.extend([str(p) for p in extra_prompts])
        if self.vlm_api_base:
            cmd.extend(["--api-base", self.vlm_api_base])
            if self.vlm_api_model:
                cmd.extend(["--api-model", self.vlm_api_model])

        env = os.environ.copy()
        eff_gpus = list(gpu_list) if gpu_list else ([int(job["gpu_id"])] if job.get("gpu_id") is not None else [])
        if eff_gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in eff_gpus)
        env["PYTHONUNBUFFERED"] = "1"

        timed_out = False
        t0 = time.monotonic()
        try:
            with log_path.open("w", encoding="utf-8") as log_fh:
                log_fh.write(f"=== SceneDex Job {job_id} ({job['scene_id']}) ===\n")
                log_fh.write(f"GPUs: {eff_gpus or job.get('gpu_id')} | CMD: {' '.join(cmd)}\n\n")
                log_fh.flush()

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                self._active_procs[job_id] = proc

                while proc.poll() is None:
                    if self._stop_event.is_set():
                        _terminate_proc_group(proc)
                        break
                    if self.job_timeout_seconds > 0 and (time.monotonic() - t0) > self.job_timeout_seconds:
                        timed_out = True
                        log_fh.write(f"\n[Timeout] Exceeded {self.job_timeout_seconds / 60:.1f} min limit, terminating process group.\n")
                        log_fh.flush()
                        _terminate_proc_group(proc)
                        break
                    self._sync_progress_file(job_id, progress_file)
                    time.sleep(1.0)

                rc = proc.wait()
                self._sync_progress_file(job_id, progress_file)
        except Exception as exc:
            self._mark_failed(job_id, f"任务启动异常: {exc}")
            return
        finally:
            self._active_procs.pop(job_id, None)

        if timed_out:
            self._mark_failed(job_id, f"任务运行超时（上限 {self.job_timeout_seconds / 60:.0f} 分钟），已自动中止")
            return

        if rc == 0 and (out_dir / "scene_stage5_complete.glb").is_file() and (out_dir / "scene_map" / "scene_graph.json").is_file():
            num_objects = 0
            try:
                sg = json.loads((out_dir / "scene_map" / "scene_graph.json").read_text(encoding="utf-8"))
                num_objects = len(sg.get("objects") or [])
            except Exception:
                pass
            with self._db_lock, self._connect() as conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'done', stage = 'done', progress = 100,
                        num_objects = ?, message = ?, error = '', finished_at = ?
                    WHERE job_id = ?
                    """,
                    (num_objects, f"重建完成！识别 {num_objects} 个 3D 物体，点击打开场景图鉴或下载地图包", _utc_now_iso(), job_id),
                )
                conn.commit()
            if self.on_scene_ready is not None:
                try:
                    self.on_scene_ready(str(job["scene_id"]))
                except Exception:
                    pass
        else:
            tail = self.read_log_tail(job_id, max_lines=12)
            err_msg = f"重建流水线退出码 {rc}" + (f": {tail.splitlines()[-1]}" if tail.splitlines() else "")
            self._mark_failed(job_id, err_msg)

    def _sync_progress_file(self, job_id: str, progress_file: Path) -> None:
        if not progress_file.is_file():
            return
        try:
            data = json.loads(progress_file.read_text(encoding="utf-8"))
        except Exception:
            return
        stage = str(data.get("stage") or "running")
        pct = int(max(0, min(99, int(data.get("progress") or 0))))
        msg = str(data.get("message") or "")
        with self._db_lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET stage = ?, progress = ?, message = ? WHERE job_id = ? AND status = 'running'",
                (stage, pct, msg, job_id),
            )
            conn.commit()

    def _mark_failed(self, job_id: str, err_msg: str) -> None:
        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed', stage = 'failed', error = ?,
                    message = '重建失败，可查看日志或点击重试', finished_at = ?
                WHERE job_id = ?
                """,
                (err_msg[:500], _utc_now_iso(), job_id),
            )
            conn.commit()
