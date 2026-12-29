"""SQLite-backed asynchronous job queue & GPU worker manager for SceneDex phone video uploads.

Provides:
  - Thread-safe persistent SQLite store (`<jobs_dir>/jobs.db`, WAL mode)
  - Streaming / chunked file upload support (`write_chunk`, `finalize_upload`) safe over 100 MB
    reverse-proxy limits (e.g. Cloudflare Tunnel) and mobile networks
  - Automatic freest-GPU selection via `nvidia-smi` (or explicit `gpu_ids` allowlist)
  - Clean subprocess execution of `scripts/run_phone_video.py` so GPU VRAM is fully reclaimed
    between jobs and pipeline failures cannot take down the web server
  - Live progress polling from each job's atomic `progress.json` + log tail inspection
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sanitize_slug(text: str, max_len: int = 24) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip()).strip("_-").lower()
    return cleaned[:max_len]


def select_freest_gpu(allowed_gpus: list[int] | None = None) -> int | None:
    """Query nvidia-smi and return the GPU index with lowest used memory."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        candidates: list[tuple[int, int, int]] = []  # (mem_mib, util_pct, gpu_idx)
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            gid = int(parts[0])
            mem = int(parts[1])
            util = int(parts[2])
            if allowed_gpus is not None and gid not in allowed_gpus:
                continue
            candidates.append((mem, util, gid))
        if candidates:
            candidates.sort()
            return candidates[0][2]
    except Exception:
        pass
    if allowed_gpus:
        return allowed_gpus[0]
    return None


class JobManager:
    """Persistent upload job manager + background GPU worker loop."""

    def __init__(
        self,
        jobs_dir: Path,
        results_dir: Path,
        *,
        python_executable: str | Path | None = None,
        pipeline_script: Path | None = None,
        vlm_api_base: str = "",
        vlm_api_model: str = "",
        allowed_gpus: list[int] | None = None,
        max_upload_mb: int = 500,
        max_concurrent_jobs: int = 1,
        access_code: str = "",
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
        self.vlm_api_base = vlm_api_base.strip()
        self.vlm_api_model = vlm_api_model.strip()
        self.allowed_gpus = list(allowed_gpus) if allowed_gpus else None
        self.max_upload_bytes = int(max(10, max_upload_mb)) * 1024 * 1024
        self.max_concurrent_jobs = max(1, int(max_concurrent_jobs))
        self.access_code = access_code.strip()
        self.on_scene_ready = on_scene_ready

        self.db_path = self.jobs_dir / "jobs.db"
        self._db_lock = threading.RLock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._active_procs: dict[str, subprocess.Popen[str]] = {}
        self._init_db()
        self._recover_interrupted_jobs()

        self._worker_thread: threading.Thread | None = None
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
                    num_objects INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    raw_video_path TEXT NOT NULL DEFAULT '',
                    output_dir TEXT NOT NULL DEFAULT '',
                    work_dir TEXT NOT NULL DEFAULT '',
                    log_path TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    started_at TEXT NOT NULL DEFAULT '',
                    finished_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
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

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["extra_prompts"] = json.loads(d.get("extra_prompts") or "[]")
        except Exception:
            d["extra_prompts"] = []
        wdir = Path(d["work_dir"]) if d.get("work_dir") else None
        odir = Path(d["output_dir"]) if d.get("output_dir") else None
        has_preview = bool(
            (odir and (odir / "preview_grid.jpg").is_file())
            or (wdir and (wdir / "preview_grid.jpg").is_file())
        )
        d["preview_url"] = f"/job_assets/{d['job_id']}/preview_grid.jpg" if has_preview else None
        d["viewer_url"] = f"/?scene={d['scene_id']}" if d["status"] == "done" else None
        return d

    def check_access_code(self, provided: str | None) -> bool:
        if not self.access_code:
            return True
        return (provided or "").strip() == self.access_code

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
    ) -> dict[str, Any]:
        ext = Path(filename or "video.mp4").suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTS:
            raise ValueError(f"不支持的视频格式 '{ext}'，支持: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}")
        if file_size > self.max_upload_bytes:
            raise ValueError(f"视频文件过大（上限 {self.max_upload_bytes // (1024 * 1024)} MB）")

        st = (scene_type or "indoor").strip().lower()
        if st not in ALLOWED_SCENE_TYPES:
            st = "indoor"
        # Single unified high-quality pipeline (fast mode removed)
        md = UNIFIED_PIPELINE_MODE

        if isinstance(extra_prompts, str):
            prompts_list = [p.strip() for p in re.split(r"[,，;\n]+", extra_prompts) if p.strip()]
        elif isinstance(extra_prompts, list):
            prompts_list = [str(p).strip() for p in extra_prompts if str(p).strip()]
        else:
            prompts_list = []

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]
        job_id = f"job_{stamp}_{short_id}"
        slug = _sanitize_slug(title) or _sanitize_slug(Path(filename).stem)
        scene_id = f"phone_{stamp}_{short_id}" + (f"_{slug[:12]}" if slug else "")
        clean_title = (title or "").strip() or Path(filename).stem or scene_id

        jdir = self.jobs_dir / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        raw_video_path = jdir / f"raw_upload{ext}"
        work_dir = jdir / "work"
        output_dir = self.results_dir / f"stage5_{scene_id}"
        log_path = jdir / "pipeline.log"

        # Pre-create empty upload file
        raw_video_path.write_bytes(b"")

        now = _utc_now_iso()
        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, scene_id, title, filename, file_size, bytes_received,
                    scene_type, mode, extra_prompts, status, stage, progress, message,
                    raw_video_path, output_dir, work_dir, log_path, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, 'uploading', 'uploading', 0, '正在上传视频...', ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    scene_id,
                    clean_title,
                    Path(filename).name,
                    int(max(0, file_size)),
                    st,
                    md,
                    json.dumps(prompts_list, ensure_ascii=False),
                    str(raw_video_path),
                    str(output_dir),
                    str(work_dir),
                    str(log_path),
                    now,
                ),
            )
            conn.commit()
        return self.get_job(job_id)

    def write_chunk(self, job_id: str, offset: int, data: bytes) -> dict[str, Any]:
        """Append or write a chunk at `offset` directly to disk without buffering whole video."""
        job = self.get_job(job_id)
        if job["status"] != "uploading":
            raise ValueError(f"Job {job_id} is not accepting uploads (status={job['status']})")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        end_pos = offset + len(data)
        if end_pos > self.max_upload_bytes:
            raise ValueError(f"上传体积超出上限 ({self.max_upload_bytes // (1024 * 1024)} MB)")

        raw_path = Path(job["raw_video_path"])
        raw_path.parent.mkdir(parents=True, exist_ok=True)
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
        job = self.get_job(job_id)
        raw_path = Path(job["raw_video_path"])
        if not raw_path.is_file() or raw_path.stat().st_size == 0:
            raise ValueError("上传的视频文件为空，请重新选择视频上传")
        size = raw_path.stat().st_size
        if size > self.max_upload_bytes:
            raise ValueError(f"上传体积超出上限 ({self.max_upload_bytes // (1024 * 1024)} MB)")

        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET file_size = ?, bytes_received = ?, status = 'queued',
                    stage = 'queued', progress = 2,
                    message = '上传完成，正在排队等待空闲 GPU...', error = ''
                WHERE job_id = ?
                """,
                (size, size, job_id),
            )
            conn.commit()

        self._wake_event.set()
        return self.get_job(job_id)

    def retry_job(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job["status"] in {"running", "queued"}:
            return job
        raw_path = Path(job["raw_video_path"])
        if not raw_path.is_file() or raw_path.stat().st_size == 0:
            raise ValueError("原始视频文件已不存在，请重新上传")
        with self._db_lock, self._connect() as conn:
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
        return self.get_job(job_id)

    def delete_job(self, job_id: str, delete_scene_output: bool = True) -> dict[str, Any]:
        job = self.get_job(job_id)
        proc = self._active_procs.get(job_id)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        with self._db_lock, self._connect() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            conn.commit()

        jdir = self.jobs_dir / job_id
        if jdir.is_dir():
            shutil.rmtree(jdir, ignore_errors=True)
        if delete_scene_output and job.get("output_dir"):
            odir = Path(job["output_dir"])
            if odir.is_dir() and odir.parent == self.results_dir:
                shutil.rmtree(odir, ignore_errors=True)
        return {"deleted": job_id, "scene_id": job["scene_id"]}

    def get_job(self, job_id: str, include_log: bool = False) -> dict[str, Any]:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        d = self._row_to_dict(row)
        if include_log:
            d["log_tail"] = self.read_log_tail(job_id, max_lines=60)
        return d

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._db_lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_job_asset_path(self, job_id: str, filename: str) -> Path | None:
        job = self.get_job(job_id)
        safe_name = Path(filename).name
        for base_key in ("output_dir", "work_dir"):
            base = job.get(base_key)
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
    # Background GPU Worker Loop
    # ------------------------------------------------------------------

    def start_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="scenedex-job-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def stop_worker(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        for proc in list(self._active_procs.values()):
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def _claim_next_queued_job(self) -> dict[str, Any] | None:
        with self._db_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            job_id = row["job_id"]
            gpu_id = select_freest_gpu(self.allowed_gpus)
            conn.execute(
                """
                UPDATE jobs
                SET status = 'running', stage = 'starting', progress = 3,
                    gpu_id = ?, started_at = ?, message = ?
                WHERE job_id = ?
                """,
                (
                    gpu_id,
                    _utc_now_iso(),
                    f"已分配 GPU {gpu_id}，正在启动重建流水线..." if gpu_id is not None else "正在启动重建流水线...",
                    job_id,
                ),
            )
            conn.commit()
            return self.get_job(job_id)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self._claim_next_queued_job()
            if job is None:
                self._wake_event.wait(timeout=2.0)
                self._wake_event.clear()
                continue
            self._execute_job(job)

    def _execute_job(self, job: dict[str, Any]) -> None:
        job_id = job["job_id"]
        work_dir = Path(job["work_dir"])
        out_dir = Path(job["output_dir"])
        log_path = Path(job["log_path"])
        progress_file = work_dir / "progress.json"
        work_dir.mkdir(parents=True, exist_ok=True)
        if progress_file.exists():
            progress_file.unlink(missing_ok=True)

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
        if job.get("extra_prompts"):
            cmd.append("--extra-prompts")
            cmd.extend([str(p) for p in job["extra_prompts"]])
        if self.vlm_api_base:
            cmd.extend(["--api-base", self.vlm_api_base])
            if self.vlm_api_model:
                cmd.extend(["--api-model", self.vlm_api_model])

        env = os.environ.copy()
        if job.get("gpu_id") is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(job["gpu_id"])
        env["PYTHONUNBUFFERED"] = "1"

        try:
            with log_path.open("w", encoding="utf-8") as log_fh:
                log_fh.write(f"=== SceneDex Job {job_id} ({job['scene_id']}) ===\n")
                log_fh.write(f"GPU: {job.get('gpu_id')} | CMD: {' '.join(cmd)}\n\n")
                log_fh.flush()

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self._active_procs[job_id] = proc

                # Poll progress.json while subprocess runs
                while proc.poll() is None:
                    if self._stop_event.is_set():
                        proc.terminate()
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
                    (num_objects, f"重建完成！识别 {num_objects} 个 3D 物体，点击打开场景图鉴", _utc_now_iso(), job_id),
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

