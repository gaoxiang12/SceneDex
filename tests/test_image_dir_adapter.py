"""Unit tests for the pure-RGB multi-view `image_dir` adapter (Mip-NeRF 360 / DL3DV-10K)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scenedex.pipeline.phone_video_pipeline import prepare_image_dir_keyframes


def test_prepare_image_dir_prefers_images_2_and_natural_sort(tmp_path: Path) -> None:
    sdir = tmp_path / "room"
    (sdir / "images").mkdir(parents=True)
    (sdir / "images_2").mkdir(parents=True)
    for num in [10, 2, 1, 100, 3]:
        cv2.imwrite(str(sdir / "images" / f"DSCF{num}.JPG"), np.full((200, 300, 3), 80, dtype=np.uint8))
        cv2.imwrite(str(sdir / "images_2" / f"DSCF{num}.JPG"), np.full((100, 150, 3), 120, dtype=np.uint8))

    work = tmp_path / "work"
    kfs, meta = prepare_image_dir_keyframes(sdir, work, num_keyframes=None)
    assert len(kfs) == 5
    assert [p.name for p, _ in kfs] == ["DSCF1.JPG", "DSCF2.JPG", "DSCF3.JPG", "DSCF10.JPG", "DSCF100.JPG"]
    assert Path(meta["image_dir"]).name == "images_2"
    assert meta["width"] == 150 and meta["height"] == 100
    assert (work / "preview_grid.jpg").is_file()
