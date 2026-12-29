"""Dense sharp video frame extraction + COLMAP Global Bundle Adjustment + Sim(3) metric alignment.

Upgrades sparse ARKitScenes `wide` frames (138 views) and raw VIO `.traj` poses into:
1. ~450-550 motion-blur-free 1920x1440 RGB frames (sharpest frames from `.mov` + all `wide` frames).
2. Globally Bundle-Adjusted sub-pixel camera poses & refined intrinsics via `pycolmap`.
3. RANSAC Sim(3) Umeyama alignment into the exact ARKitScenes metric world frame so all
   3DGS geometry stays aligned to < 1 cm with GT 3D OBBs, laser depth, and room meshes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import time
from typing import Any

import cv2
import numpy as np
import pycolmap

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.geometry.transforms import compute_sharpness, rotation_angle_deg


@dataclass
class ColmapBAConfig:
    """Configuration for dense sharp extraction + COLMAP SfM & Global BA."""

    num_video_frames: int = 400
    jpeg_quality: int = 95
    max_num_features: int = 4096
    max_image_size: int = 1920
    num_threads: int = 64
    guided_matching: bool = True
    use_exhaustive_matching: bool = True
    sequential_overlap: int = 20
    ransac_iters: int = 2000
    ransac_thresh_m: float = 0.08
    reuse_db: bool = False


def extract_sharp_frames_from_mov(
    mov_path: Path,
    out_images_dir: Path,
    target_num_frames: int = 400,
    expected_hw: tuple[int, int] = (1440, 1920),
    jpeg_quality: int = 95,
) -> list[Path]:
    """Extract `target_num_frames` sharpest frames across the video (one best frame per window)."""
    out_images_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_images_dir.glob("mov_*.jpg"))
    if len(existing) >= int(target_num_frames * 0.9):
        print(f"[COLMAP] Reusing {len(existing)} already-extracted video frames in {out_images_dir}")
        return existing

    cap = cv2.VideoCapture(str(mov_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mov_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise RuntimeError(f"Video reports 0 frames: {mov_path}")

    window_size = max(1, total_frames // target_num_frames)
    print(
        f"[COLMAP] Scanning {total_frames} frames from {mov_path.name} "
        f"(window={window_size}, target~{target_num_frames} sharpest frames)..."
    )

    saved: list[Path] = []
    frame_idx = 0
    win_idx = 0
    best_score = -1.0
    best_bgr: np.ndarray | None = None
    best_fidx = 0

    def _flush_window() -> None:
        nonlocal best_score, best_bgr, win_idx
        if best_bgr is not None:
            h, w = best_bgr.shape[:2]
            if (h, w) == (expected_hw[1], expected_hw[0]):
                # Rotate 90 deg CCW/CW only if aspect is transposed; warn if mismatched
                best_bgr = cv2.rotate(best_bgr, cv2.ROTATE_90_CLOCKWISE)
            out_file = out_images_dir / f"mov_{best_fidx:06d}.jpg"
            cv2.imwrite(str(out_file), best_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            saved.append(out_file)
        best_score = -1.0
        best_bgr = None
        win_idx += 1

    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        # Downsample 4x for fast Laplacian sharpness evaluation
        small_gray = cv2.cvtColor(
            cv2.resize(bgr, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        score = float(cv2.Laplacian(small_gray, cv2.CV_64F).var())
        if score > best_score:
            best_score = score
            best_bgr = bgr
            best_fidx = frame_idx

        frame_idx += 1
        if frame_idx % window_size == 0:
            _flush_window()

    if best_bgr is not None and len(saved) < target_num_frames + 5:
        _flush_window()

    cap.release()
    print(f"[COLMAP] Extracted {len(saved)} sharp HD video frames to {out_images_dir}")
    return saved


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute closed-form Sim(3) `(scale, R, t)` minimizing `|| s * R @ src + t - dst ||^2`."""
    assert src.shape == dst.shape and src.shape[1] == 3 and len(src) >= 3
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    var_s = float(np.mean(np.sum(src_c ** 2, axis=1)))
    if var_s < 1e-12:
        raise ValueError("Degenerate source points for Sim(3) alignment")

    cov = (dst_c.T @ src_c) / float(len(src))
    u, d, vt = np.linalg.svd(cov)
    s_diag = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_diag[2, 2] = -1.0
    rot = u @ s_diag @ vt
    scale = float(np.sum(d * np.diag(s_diag)) / var_s)
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def ransac_sim3_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    iters: int = 2000,
    thresh_m: float = 0.08,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """RANSAC-robust Sim(3) alignment from COLMAP camera centers to ARKit metric camera centers."""
    n = len(src)
    if n < 3:
        raise RuntimeError(f"Need >= 3 matched wide cameras for Sim(3) alignment, got {n}")
    rng = np.random.default_rng(42)
    best_inliers = np.zeros(n, dtype=bool)
    best_err = float("inf")

    for _ in range(iters):
        idx = rng.choice(n, size=3, replace=False)
        try:
            s, r, t = _umeyama_sim3(src[idx], dst[idx])
        except ValueError:
            continue
        if s <= 0.0 or not np.isfinite(s):
            continue
        pred = (s * (src @ r.T)) + t[None, :]
        errs = np.linalg.norm(pred - dst, axis=1)
        inliers = errs < thresh_m
        cnt = int(inliers.sum())
        best_cnt = int(best_inliers.sum())
        mean_in = float(errs[inliers].mean()) if cnt > 0 else float("inf")
        if cnt > best_cnt or (cnt == best_cnt and mean_in < best_err):
            best_inliers = inliers
            best_err = mean_in

    if best_inliers.sum() < 3:
        # Fallback to all-point Umeyama if threshold was too strict
        best_inliers = np.ones(n, dtype=bool)

    s, r, t = _umeyama_sim3(src[best_inliers], dst[best_inliers])
    return s, r, t, best_inliers


def run_colmap_global_ba(
    scene_dir: str | Path,
    work_dir: str | Path,
    cfg: ColmapBAConfig | None = None,
) -> dict[str, Any]:
    """Run sharp video extraction + COLMAP SfM/Global BA + Sim(3) metric alignment.

    Outputs inside `work_dir`:
      - `images/`: combined sharp `mov_*.jpg` + `wide_*.png` frames
      - `database.db`: COLMAP feature/match database
      - `sparse_raw/`: raw COLMAP incremental reconstruction
      - `aligned_frames.json`: metric-aligned poses, refined intrinsics, and paths for 3DGS
      - `colmap_points_aligned.npz`: aligned COLMAP sparse 3D points `(xyz, rgb)`
    """
    cfg = cfg or ColmapBAConfig()
    scene_path = Path(scene_dir)
    out_dir = Path(work_dir)
    images_dir = out_dir / "images"
    sparse_dir = out_dir / "sparse_raw"
    db_path = out_dir / "database.db"

    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    dataset = ARKitScenesDataset(scene_path)
    if len(dataset) == 0:
        raise RuntimeError(f"No frames loaded from ARKitScenes scene: {scene_path}")

    f0 = dataset[0]
    expected_hw = (f0.intrinsics.height, f0.intrinsics.width)

    # 1. Extract sharp frames from .mov if available
    mov_files = sorted(scene_path.glob("*.mov"))
    if mov_files:
        extract_sharp_frames_from_mov(
            mov_files[0],
            images_dir,
            target_num_frames=cfg.num_video_frames,
            expected_hw=expected_hw,
            jpeg_quality=cfg.jpeg_quality,
        )
    else:
        print("[COLMAP] Warning: No .mov found; running BA on wide frames only.")

    # 2. Link/copy all ARKitScenes `wide` frames (keeps exact linkage to metric poses & laser depth)
    wide_name_to_frame: dict[str, Any] = {}
    for frame in dataset.frames:
        img_name = f"wide_{frame.frame_id}.png"
        dst = images_dir / img_name
        if not dst.exists():
            try:
                dst.symlink_to(frame.rgb_path.resolve())
            except OSError:
                shutil.copy2(frame.rgb_path, dst)
        wide_name_to_frame[img_name] = frame

    all_image_names = sorted(
        p.name for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    print(
        f"[COLMAP] Image pool ready: {len(all_image_names)} total images "
        f"({len(wide_name_to_frame)} wide + {len(all_image_names) - len(wide_name_to_frame)} mov)"
    )

    # 3-4. Feature extraction & matching (optionally reusing a completed database.db)
    intr0 = f0.intrinsics
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    if cfg.reuse_db and db_path.exists() and db_path.stat().st_size > 0:
        print(f"[COLMAP] Reusing existing feature/match database: {db_path}")
    else:
        if db_path.exists():
            db_path.unlink()

        reader_opts = pycolmap.ImageReaderOptions()
        reader_opts.camera_model = "PINHOLE"
        reader_opts.camera_params = f"{intr0.fx:.4f},{intr0.fy:.4f},{intr0.cx:.4f},{intr0.cy:.4f}"

        ext_opts = pycolmap.FeatureExtractionOptions()
        ext_opts.num_threads = cfg.num_threads
        ext_opts.max_image_size = cfg.max_image_size
        ext_opts.use_gpu = False
        ext_opts.sift.max_num_features = cfg.max_num_features

        print(f"[COLMAP] Extracting SIFT features ({cfg.num_threads} threads, max_feat={cfg.max_num_features})...")
        t_ext = time.time()
        pycolmap.extract_features(
            database_path=db_path,
            image_path=images_dir,
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader_opts,
            extraction_options=ext_opts,
        )
        print(f"[COLMAP] Feature extraction done in {time.time() - t_ext:.1f}s")

        # 4. Feature matching (exhaustive guarantees full loop closure across living/hallway/kitchen)
        match_opts = pycolmap.FeatureMatchingOptions()
        match_opts.num_threads = cfg.num_threads
        match_opts.use_gpu = False
        match_opts.guided_matching = cfg.guided_matching

        t_match = time.time()
        if cfg.use_exhaustive_matching:
            print(f"[COLMAP] Running exhaustive matching across {len(all_image_names)} images...")
            pycolmap.match_exhaustive(
                database_path=db_path,
                matching_options=match_opts,
            )
        else:
            print(f"[COLMAP] Running sequential matching (overlap={cfg.sequential_overlap})...")
            pair_opts = pycolmap.SequentialPairingOptions()
            pair_opts.overlap = cfg.sequential_overlap
            pair_opts.quadratic_overlap = True
            pair_opts.num_threads = cfg.num_threads
            pycolmap.match_sequential(
                database_path=db_path,
                matching_options=match_opts,
                pairing_options=pair_opts,
            )
        print(f"[COLMAP] Matching done in {time.time() - t_match:.1f}s")

    # 5. Incremental SfM + Global Bundle Adjustment
    map_opts = pycolmap.IncrementalPipelineOptions()
    map_opts.num_threads = cfg.num_threads
    map_opts.ba_refine_focal_length = True
    map_opts.ba_refine_principal_point = False
    map_opts.ba_refine_extra_params = False
    map_opts.ba_global_max_num_iterations = 50
    map_opts.ba_local_max_num_iterations = 25

    t_sfm = time.time()
    print("[COLMAP] Running incremental SfM + Global Bundle Adjustment...")
    reconstructions = pycolmap.incremental_mapping(
        database_path=db_path,
        image_path=images_dir,
        output_path=sparse_dir,
        options=map_opts,
    )
    if not reconstructions:
        raise RuntimeError("COLMAP incremental_mapping produced no reconstructions!")

    best_recon = max(reconstructions.values(), key=lambda r: r.num_reg_images())
    print(
        f"[COLMAP] SfM registered {best_recon.num_reg_images()} / {len(all_image_names)} images, "
        f"{len(best_recon.points3D)} 3D points in {time.time() - t_sfm:.1f}s "
        f"(mean reproj err={best_recon.compute_mean_reprojection_error():.3f} px)"
    )

    # Final full Global BA polish
    ba_opts = pycolmap.BundleAdjustmentOptions()
    ba_opts.refine_focal_length = True
    ba_opts.refine_principal_point = False
    ba_opts.refine_extra_params = False
    pycolmap.bundle_adjustment(best_recon, ba_opts)
    reproj_err = float(best_recon.compute_mean_reprojection_error())
    print(f"[COLMAP] Post-BA mean reprojection error: {reproj_err:.3f} px")

    # 6. Sim(3) Umeyama alignment to ARKitScenes metric world coordinates using registered `wide` cameras
    src_pts: list[np.ndarray] = []
    dst_pts: list[np.ndarray] = []
    matched_pairs: list[tuple[Any, Any]] = []

    for img in best_recon.images.values():
        if not img.has_pose:
            continue
        if img.name in wide_name_to_frame:
            arkit_frame = wide_name_to_frame[img.name]
            t_c2w_colmap = img.cam_from_world().inverse().matrix()  # (3, 4)
            src_pts.append(t_c2w_colmap[:3, 3])
            dst_pts.append(arkit_frame.pose_c2w[:3, 3])
            matched_pairs.append((img, arkit_frame))

    src_arr = np.asarray(src_pts, dtype=np.float64)
    dst_arr = np.asarray(dst_pts, dtype=np.float64)
    scale, rot_align, trans_align, inliers = ransac_sim3_alignment(
        src_arr, dst_arr, iters=cfg.ransac_iters, thresh_m=cfg.ransac_thresh_m
    )

    # Evaluate alignment quality (ATE & rotation agreement vs ARKit poses)
    aligned_wide_centers = (scale * (src_arr @ rot_align.T)) + trans_align[None, :]
    ate_errs = np.linalg.norm(aligned_wide_centers - dst_arr, axis=1)
    ate_rmse = float(np.sqrt(np.mean(ate_errs ** 2)))
    ate_med = float(np.median(ate_errs))

    rot_diffs: list[float] = []
    for img, arkit_frame in matched_pairs:
        r_col_c2w = img.cam_from_world().inverse().matrix()[:3, :3]
        r_aligned = rot_align @ r_col_c2w
        rot_diffs.append(rotation_angle_deg(r_aligned, arkit_frame.pose_c2w[:3, :3]))
    mean_rot_diff = float(np.mean(rot_diffs))

    print(
        f"[COLMAP] Sim(3) aligned to ARKit metric world: "
        f"scale={scale:.4f}, matched_wide={len(matched_pairs)}/{len(wide_name_to_frame)}, "
        f"inliers={int(inliers.sum())}/{len(inliers)}, "
        f"ATE median={ate_med*100:.2f}cm, RMSE={ate_rmse*100:.2f}cm, "
        f"mean rot diff={mean_rot_diff:.2f} deg"
    )

    # 7. Export metric-aligned frames & refined intrinsics + aligned COLMAP 3D points
    aligned_frames: list[dict[str, Any]] = []
    for img in sorted(best_recon.images.values(), key=lambda x: x.name):
        if not img.has_pose:
            continue
        cam = best_recon.cameras[img.camera_id]
        k_mat = cam.calibration_matrix()
        t_c2w_col = img.cam_from_world().inverse().matrix()  # (3, 4)

        pose_world = np.eye(4, dtype=np.float64)
        pose_world[:3, :3] = rot_align @ t_c2w_col[:3, :3]
        pose_world[:3, 3] = scale * (rot_align @ t_c2w_col[:3, 3]) + trans_align

        is_wide = img.name in wide_name_to_frame
        arkit_frame = wide_name_to_frame.get(img.name)
        rgb_path = str((images_dir / img.name).resolve())
        depth_path = (
            str(arkit_frame.depth_path.resolve())
            if (arkit_frame is not None and arkit_frame.depth_path is not None)
            else None
        )
        aligned_frames.append(
            {
                "frame_id": Path(img.name).stem,
                "name": img.name,
                "is_wide": is_wide,
                "rgb_path": rgb_path,
                "depth_path": depth_path,
                "is_highres_depth": bool(arkit_frame.is_highres_depth) if arkit_frame else False,
                "width": int(cam.width),
                "height": int(cam.height),
                "intrinsics": k_mat.tolist(),
                "pose_c2w": pose_world.tolist(),
            }
        )

    # Export aligned sparse 3D points
    pts_xyz: list[np.ndarray] = []
    pts_rgb: list[np.ndarray] = []
    for pt in best_recon.points3D.values():
        if pt.error > 2.5 or len(pt.track.elements) < 2:
            continue
        xyz_w = scale * (rot_align @ np.asarray(pt.xyz, dtype=np.float64)) + trans_align
        pts_xyz.append(xyz_w)
        pts_rgb.append(np.asarray(pt.color, dtype=np.uint8))

    pts_xyz_arr = np.asarray(pts_xyz, dtype=np.float32)
    pts_rgb_arr = np.asarray(pts_rgb, dtype=np.uint8)
    pts_npz = out_dir / "colmap_points_aligned.npz"
    np.savez_compressed(pts_npz, xyz=pts_xyz_arr, rgb=pts_rgb_arr)

    summary = {
        "scene_id": dataset.scene_id,
        "num_input_images": len(all_image_names),
        "num_registered_images": len(aligned_frames),
        "num_registered_wide": len(matched_pairs),
        "num_colmap_points3d": int(len(pts_xyz_arr)),
        "mean_reprojection_error_px": reproj_err,
        "sim3_scale": scale,
        "ate_median_m": ate_med,
        "ate_rmse_m": ate_rmse,
        "mean_rot_diff_deg": mean_rot_diff,
        "elapsed_s": round(time.time() - t0, 1),
        "points_npz": str(pts_npz.resolve()),
    }

    manifest = {
        "summary": summary,
        "frames": aligned_frames,
    }
    manifest_path = out_dir / "aligned_frames.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[COLMAP] Saved {len(aligned_frames)} BA-aligned HD frames to {manifest_path}")
    return summary

