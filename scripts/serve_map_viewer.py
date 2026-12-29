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
    parser.add_argument("--max-upload-mb", type=int, default=500, help="Maximum video upload size in MB.")
    parser.add_argument("--access-code", type=str, default="", help="Optional passcode required to upload/manage jobs.")
    parser.add_argument("--vlm-api-base", type=str, default="", help="Optional OpenAI-compatible vLLM/SGLang API URL for Qwen4.")
    parser.add_argument("--vlm-api-model", type=str, default="", help="Model name served at --vlm-api-base.")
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
        max_upload_mb=args.max_upload_mb,
        access_code=args.access_code,
        vlm_api_base=args.vlm_api_base,
        vlm_api_model=args.vlm_api_model,
    )
    print(
        f"[SceneDex 3D Studio] Serving scenes from {res_dir or s5_dir} at http://{args.host}:{args.port} "
        f"(upload portal: http://{args.host}:{args.port}/upload, upload_enabled={not args.no_upload})",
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
