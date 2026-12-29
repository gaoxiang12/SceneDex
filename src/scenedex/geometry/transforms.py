"""Core 3D geometry helpers: backprojection, projection, keyframe selection, and OBB ops."""

from __future__ import annotations

import cv2
import numpy as np


def orthonormalize_rotation(mat: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) (proper right-handed rotation, det == +1)."""
    mat = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    u, _, vt = np.linalg.svd(mat)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        # Flip the last axis column; for symmetric OBBs this keeps identical box geometry.
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def rotation_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """Compute geodesic rotation angle in degrees between two 3x3 rotation matrices."""
    rel = r1.T @ r2
    cos_theta = np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def compute_sharpness(rgb_u8: np.ndarray) -> float:
    """Estimate image sharpness using variance of the Laplacian on grayscale."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY) if rgb_u8.ndim == 3 else rgb_u8
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def backproject_depth(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    pose_c2w: np.ndarray | None = None,
    min_depth: float = 0.15,
    max_depth: float = 8.0,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Backproject an RGB-D image into 3D points and RGB colors in [0, 255] uint8.

    Uses OpenCV camera coordinates (+X right, +Y down, +Z forward).
    If `pose_c2w` is provided, transforms points into world coordinates.
    """
    h, w = depth_m.shape[:2]
    if rgb_u8.shape[:2] != (h, w):
        rgb_u8 = cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_AREA)

    ys = np.arange(0, h, stride, dtype=np.float64)
    xs = np.arange(0, w, stride, dtype=np.float64)
    u, v = np.meshgrid(xs, ys)

    d = depth_m[::stride, ::stride].astype(np.float64)
    valid = np.isfinite(d) & (d >= min_depth) & (d <= max_depth)

    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)

    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])

    z = d[valid]
    x = (u[valid] - cx) * z / fx
    y = (v[valid] - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1)

    if pose_c2w is not None:
        rot = pose_c2w[:3, :3]
        trans = pose_c2w[:3, 3]
        pts = pts_cam @ rot.T + trans[None, :]
    else:
        pts = pts_cam

    colors = rgb_u8[::stride, ::stride][valid]
    return pts, colors


def project_points_to_image(
    points_w: np.ndarray,
    intrinsics: np.ndarray,
    pose_c2w: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) world points into image pixel coordinates.

    Returns:
        uv: (N, 2) float64 pixel coordinates `(u, v)`
        depths: (N,) float64 Z depth in camera frame
        in_bounds: (N,) bool mask where `depth > 0` and `(u, v)` falls inside the image
    """
    pose_w2c = np.linalg.inv(pose_c2w)
    pts_cam = points_w @ pose_w2c[:3, :3].T + pose_w2c[:3, 3][None, :]
    depths = pts_cam[:, 2]
    safe_z = np.where(np.abs(depths) > 1e-6, depths, 1e-6)

    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    u = fx * (pts_cam[:, 0] / safe_z) + cx
    v = fy * (pts_cam[:, 1] / safe_z) + cy
    uv = np.stack([u, v], axis=-1)

    in_bounds = (depths > 0.05) & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
    return uv, depths, in_bounds


def select_keyframes(
    poses_c2w: list[np.ndarray],
    min_translation_m: float = 0.15,
    min_rotation_deg: float = 10.0,
    sharpness_scores: list[float] | None = None,
    sharpness_window: int = 3,
) -> list[int]:
    """Select well-spaced keyframes by camera motion, optionally picking sharpest in local window."""
    n = len(poses_c2w)
    if n == 0:
        return []

    raw_selected = [0]
    last_pose = poses_c2w[0]
    for i in range(1, n):
        cur_pose = poses_c2w[i]
        trans_dist = float(np.linalg.norm(cur_pose[:3, 3] - last_pose[:3, 3]))
        rot_deg = rotation_angle_deg(last_pose[:3, :3], cur_pose[:3, :3])
        if trans_dist >= min_translation_m or rot_deg >= min_rotation_deg:
            raw_selected.append(i)
            last_pose = cur_pose

    if sharpness_scores is None or sharpness_window <= 1:
        return raw_selected

    half = sharpness_window // 2
    refined: list[int] = []
    used: set[int] = set()
    for idx in raw_selected:
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        best = max(range(lo, hi), key=lambda k: sharpness_scores[k])
        if best not in used:
            refined.append(best)
            used.add(best)
    return sorted(refined)
