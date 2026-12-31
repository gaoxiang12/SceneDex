#!/usr/bin/env python3
"""Launch the SceneDex Multi-Scene Interactive 3D Studio, Video Upload Portal & GPU Job Worker."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.viz.web_viewer import create_viewer_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve SceneDex 3D Studio + phone video upload & reconstruction portal.")
    parser.add_argument("--stage5-dir", type=Path, default=Path("result/stage5_42446540"))
    parser.add_argument("--results-dir", type=Path, default=Path("result"), help="Directory to auto-discover all stage5_* scenes.")
    parser.add_argument("--jobs-dir", type=Path, default=Path("result/web_jobs"), help="Directory for SQLite job queue & uploaded videos.")
    parser.add_argument("--default-scene", type=str, default="42446540", help="Default initial scene_id.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--gpu-ids", type=int, nargs="*", default=None, help="Optional GPU ID allowlist for reconstruction worker.")
    parser.add_argument("--gpus-per-job", type=int, default=4, help="Max idle GPUs allocated per reconstruction job (0 = all free GPUs).")
    parser.add_argument("--max-concurrent-jobs", type=int, default=1, help="Number of jobs allowed to run concurrently on disjoint GPUs.")
    parser.add_argument("--max-upload-mb", type=int, default=0, help="Maximum video upload size in MB (0 = unlimited).")
    parser.add_argument("--access-code", type=str, default="", help="Optional passcode required to upload/manage jobs (or admin override in --public-mode).")
    parser.add_argument("--public-mode", action="store_true", help="Enable anonymous public security mode: per-job owner_token isolation, read-only public demos, strict GPU queue, and video validation.")
    parser.add_argument("--trust-proxy", action="store_true", help="Trust X-Real-IP / X-Forwarded-For headers from reverse proxy (Nginx) for per-IP rate limiting.")
    parser.add_argument("--strict-gpu-queue", action="store_true", help="Never launch jobs on busy GPUs; wait in queue until an idle allowed GPU is available (auto-enabled in --public-mode).")
    parser.add_argument("--max-queue-size", type=int, default=0, help="Maximum total active jobs (uploading + queued + running; 0 = unlimited).")
    parser.add_argument("--max-active-per-ip", type=int, default=0, help="Max simultaneous active jobs per client IP (0 = unlimited).")
    parser.add_argument("--max-jobs-per-ip-hour", type=int, default=0, help="Max jobs created per client IP per hour (0 = unlimited).")
    parser.add_argument("--min-free-disk-gb", type=float, default=0.0, help="Reject new uploads when free disk drops below this threshold in GB.")
    parser.add_argument("--retention-hours", type=float, default=0.0, help="Auto-delete finished/failed jobs and their outputs older than N hours (0 = keep forever).")
    parser.add_argument("--job-timeout-minutes", type=float, default=0.0, help="Terminate any reconstruction job running longer than N minutes (0 = no timeout).")
    parser.add_argument("--gpu-max-used-mib", type=int, default=12288, help="GPU memory threshold (MiB) below which a GPU is considered idle (default: 12288).")
    parser.add_argument("--no-validate-video", action="store_true", help="Skip ffprobe video stream validation even in --public-mode.")
    parser.add_argument("--vlm-api-base", type=str, default="", help="Optional standing OpenAI-compatible vLLM/SGLang API URL for Qwen4-35B-A3B-FP8 (if omitted, jobs auto-launch local .venv-qwen4/bin/vllm).")
    parser.add_argument("--vlm-api-model", type=str, default="Qwen4-35B-A3B-FP8", help="Model name served at --vlm-api-base.")
    parser.add_argument("--no-upload", action="store_true", help="Disable video upload & background reconstruction worker.")
    args = parser.parse_args()

    s5_dir = args.stage5_dir if args.stage5_dir and args.stage5_dir.is_dir() else None
    res_dir = args.results_dir if args.results_dir and args.results_dir.is_dir() else None
    server = create_viewer_server(
        stage5_dir=s5_dir,
        results_dir=res_dir,
        default_scene_id=args.default_scene,
        host=args.host,
        port=args.port,
        jobs_dir=None if args.no_upload else args.jobs_dir,
        enable_upload=not args.no_upload,
        allowed_gpus=args.gpu_ids,
        gpus_per_job=args.gpus_per_job,
        max_concurrent_jobs=args.max_concurrent_jobs,
        max_upload_mb=args.max_upload_mb,
        access_code=args.access_code,
        public_mode=args.public_mode,
        trust_proxy=args.trust_proxy,
        strict_gpu_queue=True if (args.strict_gpu_queue or args.public_mode) else False,
        max_queue_size=args.max_queue_size,
        max_active_per_ip=args.max_active_per_ip,
        max_jobs_per_ip_hour=args.max_jobs_per_ip_hour,
        min_free_disk_gb=args.min_free_disk_gb,
        retention_hours=args.retention_hours,
        job_timeout_minutes=args.job_timeout_minutes,
        validate_video=False if args.no_validate_video else (True if args.public_mode else False),
        gpu_max_used_mib=args.gpu_max_used_mib,
        vlm_api_base=args.vlm_api_base,
        vlm_api_model=args.vlm_api_model,
    )
    print(
        f"[SceneDex 3D Studio] Serving scenes from {res_dir or s5_dir} at http://{args.host}:{args.port} "
        f"(upload portal: http://{args.host}:{args.port}/upload, upload_enabled={not args.no_upload}, "
        f"public_mode={args.public_mode}, gpus={args.gpu_ids}, max_concurrent={args.max_concurrent_jobs}, "
        f"max_queue={args.max_queue_size}, max_upload_mb={args.max_upload_mb})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SceneDex 3D Studio] Stopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
