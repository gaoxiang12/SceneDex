#!/usr/bin/env python3
"""Launch the interactive Viser 3D web viewer for a SceneDex scene_map directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.viz.viser_viewer import run_viewer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map-dir",
        type=Path,
        required=True,
        help="Path to a scene_map/ directory containing scene_graph.json",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Server bind host")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    parser.add_argument(
        "--device",
        default=None,
        help="Optional CUDA device for HD server-side 3DGS rendering (auto-selects freest GPU)",
    )
    args = parser.parse_args()

    run_viewer(map_dir=args.map_dir, host=args.host, port=args.port, cuda_device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
