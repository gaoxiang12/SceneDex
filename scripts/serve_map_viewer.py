#!/usr/bin/env python3
"""Launch the SceneDex Interactive 3D Scene Viewer & Qwen Semantic Editor."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.viz.web_viewer import create_viewer_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve SceneDex Stage 5 interactive 3D map viewer & editor.")
    parser.add_argument("--stage5-dir", type=Path, default=Path("result/stage5_42446540"))
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()

    server = create_viewer_server(args.stage5_dir, host=args.host, port=args.port)
    print(f"[SceneDex 3D Viewer] Serving {args.stage5_dir} at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SceneDex 3D Viewer] Stopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
