#!/usr/bin/env python3
"""Reconcile stale SAM 3 `profile.category` fields in existing SceneMaps using Qwen's labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from scenedex.pipeline.stage3_profiler import reconcile_scene_map_categories
from scenedex.schema import SceneMap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("result"),
        help="Root directory containing stage4_* / stage5_* scene folders.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print proposed category updates without modifying scene_graph.json files.",
    )
    args = parser.parse_args()

    map_files = sorted(
        list(args.results_dir.glob("stage4_*/scene_map/scene_graph.json"))
        + list(args.results_dir.glob("stage5_*/scene_map/scene_graph.json"))
    )

    total_scenes = 0
    total_changes = 0
    for sg_path in map_files:
        map_dir = sg_path.parent
        scene_name = map_dir.parent.name
        smap = SceneMap.load(map_dir)
        changes = reconcile_scene_map_categories(smap)
        if not changes:
            continue
        total_scenes += 1
        total_changes += len(changes)
        mode_tag = "[DRY-RUN]" if args.dry_run else "[UPDATED]"
        print(f"\n{mode_tag} {scene_name} ({len(changes)} objects):")
        for ch in changes:
            print(
                f"  {ch['instance_id']:26s}: {ch['old_category']:16s} -> {ch['new_category']:20s} "
                f"| fg={ch['fine_grained_name']} | zh={ch['name_zh']}"
            )
        if not args.dry_run:
            smap.save(map_dir)
            SceneMap.load(map_dir)

    print(
        f"\nDone ({'dry-run' if args.dry_run else 'applied'}): "
        f"{total_changes} object categories reconciled across {total_scenes}/{len(map_files)} maps."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
