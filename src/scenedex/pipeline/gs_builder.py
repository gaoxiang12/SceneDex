"""Mainstream high-fidelity offline 3D Gaussian Splatting (3DGS) builder powered by gsplat.

Features:
1. Supports dense COLMAP Bundle-Adjusted HD manifests (`aligned_frames.json`) OR standard
   `BaseRGBDDataset` inputs.
2. Hybrid dense RGB-D + COLMAP sparse 3D initialization with k-NN scale estimation.
3. Official `gsplat` `MCMCStrategy` (or `DefaultStrategy(absgrad=True)`) with full SH degree 3,
   joint per-camera SE(3) differentiable pose refinement (`CameraOpt`), and per-camera
   affine exposure/color compensation (`AppearanceOpt`) for handheld auto-exposure stability.
4. Honest held-out novel-view evaluation (every Nth view held out for unseen test PSNR & SSIM).
5. Standard 3DGS `.ply` export + fast loader for both Viser WebGL & server-side CUDA rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from scenedex.datasets.base import BaseRGBDDataset, CameraIntrinsics
from scenedex.geometry.transforms import backproject_depth

SH_C0 = 0.28209479177387814


@dataclass
class GSConfig:
    """Hyperparameters for mainstream indoor 3DGS reconstruction."""

    iterations: int = 30_000
    downscale: float = 1.3333  # 1920x1440 -> 1440x1080 crisp HD
    strategy: str = "mcmc"  # "mcmc" or "default"
    cap_max: int = 1_000_000
    init_stride: int = 6
    init_voxel_size_m: float = 0.015
    max_init_points: int = 350_000
    min_depth_m: float = 0.15
    max_depth_m: float = 6.5
    sh_degree: int = 3
    sh_increase_interval: int = 1000
    lambda_ssim: float = 0.2
    lambda_depth_start: float = 0.03
    lambda_depth_end: float = 0.005
    lambda_opacity_reg: float = 0.01   # official gsplat MCMC sparsity prior
    lambda_scale_reg: float = 0.01     # official gsplat MCMC scale prior
    lambda_aniso_reg: float = 0.01
    max_aniso_ratio: float = 8.0
    hard_max_scale_m: float = 0.20
    optimize_poses: bool = False       # keep COLMAP Global BA poses frozen by default
    pose_lr: float = 1e-5
    optimize_appearance: bool = False  # avoid train/test exposure mismatch
    appearance_lr: float = 1e-3
    eval_every_n: int = 10  # hold out 10% views for honest novel-view PSNR/SSIM
    device: str = "cuda:0"
    log_every: int = 2000


@dataclass
class _TrainingView:
    frame_id: str
    rgb_path: Path
    depth_path: Path | None
    is_highres_depth: bool
    intrinsics: CameraIntrinsics
    pose_c2w: np.ndarray


class CameraOptModule(nn.Module):
    """Per-camera differentiable SE(3) pose refinement (tangent-space delta_rot + delta_trans)."""

    def __init__(self, num_cameras: int) -> None:
        super().__init__()
        self.embeds = nn.Embedding(num_cameras, 6)
        nn.init.zeros_(self.embeds.weight)

    @staticmethod
    def _so3_exp(omega: torch.Tensor) -> torch.Tensor:
        """Rodrigues exponential map from (B, 3) axis-angle to (B, 3, 3) rotation matrix."""
        theta = torch.linalg.norm(omega, dim=-1, keepdim=True)  # (B, 1)
        wx, wy, wz = omega[:, 0], omega[:, 1], omega[:, 2]
        zero = torch.zeros_like(wx)
        K = torch.stack(
            [
                torch.stack([zero, -wz, wy], dim=-1),
                torch.stack([wz, zero, -wx], dim=-1),
                torch.stack([-wy, wx, zero], dim=-1),
            ],
            dim=-2,
        )  # (B, 3, 3)
        theta2 = theta.unsqueeze(-1) ** 2
        small = (theta.unsqueeze(-1) < 1e-4)
        a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta.unsqueeze(-1)) / theta.unsqueeze(-1).clamp(min=1e-6))
        b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta.unsqueeze(-1))) / theta2.clamp(min=1e-12))
        eye = torch.eye(3, device=omega.device, dtype=omega.dtype).unsqueeze(0)
        return eye + a * K + b * (K @ K)

    def forward(self, viewmats: torch.Tensor, cam_ids: torch.Tensor) -> torch.Tensor:
        """Apply left-multiplied small camera-frame SE(3) correction to `viewmats` (B, 4, 4)."""
        delta = self.embeds(cam_ids)  # (B, 6)
        dR = self._so3_exp(delta[:, :3])
        dt = delta[:, 3:]
        dT = torch.eye(4, device=viewmats.device, dtype=viewmats.dtype).unsqueeze(0).repeat(len(cam_ids), 1, 1)
        dT[:, :3, :3] = dR
        dT[:, :3, 3] = dt
        return dT @ viewmats


class AppearanceOptModule(nn.Module):
    """Per-camera affine color/exposure compensation (`M_i @ rgb + b_i`) for auto-exposure scans."""

    def __init__(self, num_cameras: int) -> None:
        super().__init__()
        self.delta_mat = nn.Embedding(num_cameras, 9)
        self.delta_bias = nn.Embedding(num_cameras, 3)
        nn.init.zeros_(self.delta_mat.weight)
        nn.init.zeros_(self.delta_bias.weight)

    def forward(self, rgb_hw3: torch.Tensor, cam_id: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(3, device=rgb_hw3.device, dtype=rgb_hw3.dtype)
        mat = eye + self.delta_mat(cam_id).view(3, 3)
        bias = self.delta_bias(cam_id).view(1, 1, 3)
        return rgb_hw3 @ mat.T + bias

    def reg_loss(self) -> torch.Tensor:
        return self.delta_mat.weight.pow(2).mean() + self.delta_bias.weight.pow(2).mean()


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


def _ssim_loss(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=3)
    mu2 = F.conv2d(img2, window, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=3) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return 1.0 - ssim_map.mean()


def _voxel_downsample(
    points: np.ndarray, colors: np.ndarray, voxel_size: float
) -> tuple[np.ndarray, np.ndarray]:
    keys = np.floor(points / voxel_size).astype(np.int64)
    keys_contig = np.ascontiguousarray(keys)
    view = keys_contig.view(np.dtype((np.void, keys_contig.dtype.itemsize * 3))).ravel()
    order = np.argsort(view)
    view_sorted = view[order]

    change = np.empty(view_sorted.shape[0], dtype=bool)
    change[0] = True
    change[1:] = view_sorted[1:] != view_sorted[:-1]
    group_starts = np.flatnonzero(change)
    counts = np.diff(np.append(group_starts, len(order))).astype(np.float64)

    pts_sorted = points[order]
    cols_sorted = colors[order].astype(np.float64)
    pts_avg = np.add.reduceat(pts_sorted, group_starts, axis=0) / counts[:, None]
    cols_avg = np.add.reduceat(cols_sorted, group_starts, axis=0) / counts[:, None]
    return pts_avg.astype(np.float32), np.clip(cols_avg, 0, 255).astype(np.uint8)


def _views_from_colmap_manifest(manifest_path: Path) -> tuple[list[_TrainingView], Path | None]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    views: list[_TrainingView] = []
    for item in raw["frames"]:
        k = np.asarray(item["intrinsics"], dtype=np.float64)
        intr = CameraIntrinsics(
            width=int(item["width"]),
            height=int(item["height"]),
            fx=float(k[0, 0]),
            fy=float(k[1, 1]),
            cx=float(k[0, 2]),
            cy=float(k[1, 2]),
        )
        views.append(
            _TrainingView(
                frame_id=str(item["frame_id"]),
                rgb_path=Path(item["rgb_path"]),
                depth_path=Path(item["depth_path"]) if item.get("depth_path") else None,
                is_highres_depth=bool(item.get("is_highres_depth", False)),
                intrinsics=intr,
                pose_c2w=np.asarray(item["pose_c2w"], dtype=np.float64),
            )
        )
    pts_npz_str = raw.get("summary", {}).get("points_npz")
    pts_npz = Path(pts_npz_str) if pts_npz_str and Path(pts_npz_str).exists() else None
    return views, pts_npz


def _views_from_rgbd_dataset(dataset: BaseRGBDDataset) -> list[_TrainingView]:
    return [
        _TrainingView(
            frame_id=f.frame_id,
            rgb_path=f.rgb_path,
            depth_path=f.depth_path,
            is_highres_depth=f.is_highres_depth,
            intrinsics=f.intrinsics,
            pose_c2w=f.pose_c2w,
        )
        for f in dataset.frames
    ]


def _init_points_from_views(
    views: list[_TrainingView],
    cfg: GSConfig,
    colmap_points_npz: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_pts: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []

    if colmap_points_npz is not None and colmap_points_npz.exists():
        data = np.load(colmap_points_npz)
        if len(data["xyz"]) > 0:
            c_xyz = data["xyz"].astype(np.float64)
            c_rgb = data["rgb"].astype(np.uint8)
            cam_centers = np.array([v.pose_c2w[:3, 3] for v in views], dtype=np.float64)
            c_lo = cam_centers.min(axis=0) - 6.0
            c_hi = cam_centers.max(axis=0) + 6.0
            in_room = np.all((c_xyz >= c_lo) & (c_xyz <= c_hi), axis=1)
            if in_room.any():
                all_pts.append(c_xyz[in_room])
                all_cols.append(c_rgb[in_room])

    # Add dense RGB-D points from views that have laser depth (using BA-aligned poses!)
    for v in views:
        if v.depth_path is None or not v.depth_path.exists():
            continue
        bgr = cv2.imread(str(v.rgb_path), cv2.IMREAD_COLOR)
        raw_d = cv2.imread(str(v.depth_path), cv2.IMREAD_UNCHANGED)
        if bgr is None or raw_d is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth_m = raw_d.astype(np.float32) / 1000.0
        if depth_m.shape[:2] != rgb.shape[:2]:
            depth_m = cv2.resize(depth_m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        pts, cols = backproject_depth(
            rgb,
            depth_m,
            v.intrinsics.matrix(),
            v.pose_c2w,
            min_depth=cfg.min_depth_m,
            max_depth=cfg.max_depth_m,
            stride=cfg.init_stride,
        )
        if len(pts) > 0:
            all_pts.append(pts)
            all_cols.append(cols)

    if not all_pts:
        raise RuntimeError("No COLMAP or depth points available for 3DGS initialization")

    pts_merged = np.concatenate(all_pts, axis=0)
    cols_merged = np.concatenate(all_cols, axis=0)
    pts_ds, cols_ds = _voxel_downsample(pts_merged, cols_merged, cfg.init_voxel_size_m)

    if len(pts_ds) > cfg.max_init_points:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(pts_ds), size=cfg.max_init_points, replace=False)
        pts_ds = pts_ds[sel]
        cols_ds = cols_ds[sel]

    tree = cKDTree(pts_ds)
    dists, _ = tree.query(pts_ds, k=4, workers=-1)
    mean_nn = np.mean(dists[:, 1:], axis=1)
    scales = np.clip(mean_nn * 0.75, 0.002, 0.05).astype(np.float32)
    return pts_ds, cols_ds, scales


def save_gaussians_ply(
    out_path: Path,
    means: np.ndarray,
    scales_log: np.ndarray,
    quats_wxyz: np.ndarray,
    opacities_logit: np.ndarray,
    sh0: np.ndarray,
    shN: np.ndarray,
) -> Path:
    """Save 3DGS parameters in standard 3D Gaussian Splatting PLY format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = means.shape[0]
    f_dc = sh0.reshape(n, 3).astype(np.float32)
    f_rest = shN.transpose(0, 2, 1).reshape(n, -1).astype(np.float32)
    n_rest = f_rest.shape[1]

    quats = quats_wxyz.astype(np.float32)
    quats = quats / np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)

    dtype_fields = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
    ]
    dtype_fields.extend([(f"f_rest_{i}", "f4") for i in range(n_rest)])
    dtype_fields.extend([
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ])

    elements = np.empty(n, dtype=dtype_fields)
    elements["x"], elements["y"], elements["z"] = means[:, 0], means[:, 1], means[:, 2]
    elements["nx"] = 0.0
    elements["ny"] = 0.0
    elements["nz"] = 0.0
    elements["f_dc_0"], elements["f_dc_1"], elements["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    for i in range(n_rest):
        elements[f"f_rest_{i}"] = f_rest[:, i]
    elements["opacity"] = opacities_logit.reshape(n).astype(np.float32)
    elements["scale_0"], elements["scale_1"], elements["scale_2"] = (
        scales_log[:, 0], scales_log[:, 1], scales_log[:, 2]
    )
    elements["rot_0"], elements["rot_1"], elements["rot_2"], elements["rot_3"] = (
        quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    )

    PlyData([PlyElement.describe(elements, "vertex")]).write(str(out_path))
    return out_path


def load_gaussians_for_viser(
    ply_path: str | Path,
    min_opacity: float = 0.04,
    max_scale_m: float = 0.12,
    max_gaussians: int = 850_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load standard 3DGS PLY into `(centers, covariances, rgbs, opacities)` for Viser WebGL."""
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]

    opacities = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
    scales_all = np.exp(
        np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1).astype(np.float32)
    )
    max_s = np.max(scales_all, axis=-1)
    keep = (opacities >= min_opacity) & (max_s <= max_scale_m)
    idx = np.flatnonzero(keep)
    if len(idx) > max_gaussians:
        top_local = np.argpartition(opacities[idx], -max_gaussians)[-max_gaussians:]
        idx = idx[top_local]

    centers = np.stack([v["x"][idx], v["y"][idx], v["z"][idx]], axis=-1).astype(np.float32)
    opacities = opacities[idx, None].astype(np.float32)

    f_dc = np.stack([v["f_dc_0"][idx], v["f_dc_1"][idx], v["f_dc_2"][idx]], axis=-1).astype(np.float32)
    rgbs = np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0).astype(np.float32)

    scales = scales_all[idx]
    q = np.stack([v["rot_0"][idx], v["rot_1"][idx], v["rot_2"][idx], v["rot_3"][idx]], axis=-1).astype(
        np.float32
    )
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    r = np.empty((len(idx), 3, 3), dtype=np.float32)
    r[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    r[:, 0, 1] = 2.0 * (x * y - z * w)
    r[:, 0, 2] = 2.0 * (x * z + y * w)
    r[:, 1, 0] = 2.0 * (x * y + z * w)
    r[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    r[:, 1, 2] = 2.0 * (y * z - x * w)
    r[:, 2, 0] = 2.0 * (x * z - y * w)
    r[:, 2, 1] = 2.0 * (y * z + x * w)
    r[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)

    rs = r * scales[:, None, :]
    covariances = np.einsum("nij,nkj->nik", rs, rs).astype(np.float32)
    return centers, covariances, rgbs, opacities


class CudaGSplatRenderer:
    """Server-side full-SH3 float32 CUDA renderer for photorealistic live rendering inside Viser."""

    def __init__(self, ply_path: str | Path, device: str = "cuda:0") -> None:
        from gsplat.rendering import rasterization

        self._rasterization = rasterization
        self.device = torch.device(device)

        ply = PlyData.read(str(ply_path))["vertex"]
        n = len(ply)
        self.means = torch.tensor(
            np.stack([ply["x"], ply["y"], ply["z"]], axis=-1), device=self.device, dtype=torch.float32
        )
        self.scales = torch.exp(
            torch.tensor(
                np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], axis=-1),
                device=self.device,
                dtype=torch.float32,
            )
        )
        quats = torch.tensor(
            np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], axis=-1),
            device=self.device,
            dtype=torch.float32,
        )
        self.quats = F.normalize(quats, dim=-1)
        self.opacities = torch.sigmoid(
            torch.tensor(np.asarray(ply["opacity"]), device=self.device, dtype=torch.float32)
        )

        f_dc = np.stack([ply["f_dc_0"], ply["f_dc_1"], ply["f_dc_2"]], axis=-1)[:, None, :]
        rest_names = [name for name in ply.data.dtype.names if name.startswith("f_rest_")]
        if rest_names:
            f_rest = (
                np.stack([ply[f"f_rest_{i}"] for i in range(len(rest_names))], axis=-1)
                .reshape(n, 3, -1)
                .transpose(0, 2, 1)
            )
            sh_all = np.concatenate([f_dc, f_rest], axis=1)
            self.sh_degree = int(round(math.sqrt(sh_all.shape[1]) - 1))
        else:
            sh_all = f_dc
            self.sh_degree = 0
        self.colors_sh = torch.tensor(sh_all, device=self.device, dtype=torch.float32)
        self.z_vals = self.means[:, 2]
        self.max_scales = self.scales.max(dim=-1).values

    @torch.no_grad()
    def render(
        self,
        pose_c2w: np.ndarray,
        K: np.ndarray,
        width: int,
        height: int,
        z_clip_max: float | None = None,
        bbox_min: np.ndarray | None = None,
        bbox_max: np.ndarray | None = None,
        max_scale_clip: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render `(rgb_u8 (H, W, 3), depth_m (H, W) float32)` from a camera-to-world pose."""
        viewmat = torch.tensor(
            np.linalg.inv(pose_c2w).astype(np.float32), device=self.device
        ).unsqueeze(0)
        Kt = torch.tensor(K.astype(np.float32), device=self.device).unsqueeze(0)

        m: torch.Tensor | None = None
        if z_clip_max is not None:
            m = self.z_vals <= float(z_clip_max)
        if bbox_min is not None and bbox_max is not None:
            bmin = torch.tensor(bbox_min, device=self.device, dtype=torch.float32)
            bmax = torch.tensor(bbox_max, device=self.device, dtype=torch.float32)
            bm = ((self.means >= bmin) & (self.means <= bmax)).all(dim=-1)
            m = bm if m is None else (m & bm)
        if max_scale_clip is not None:
            sm = self.max_scales <= float(max_scale_clip)
            m = sm if m is None else (m & sm)

        if m is not None and m.any():
            means, quats, scales, opas, cols = (
                self.means[m], self.quats[m], self.scales[m], self.opacities[m], self.colors_sh[m]
            )
        else:
            means, quats, scales, opas, cols = (
                self.means, self.quats, self.scales, self.opacities, self.colors_sh
            )

        renders, alphas, _ = self._rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opas,
            colors=cols,
            viewmats=viewmat,
            Ks=Kt,
            width=int(width),
            height=int(height),
            sh_degree=self.sh_degree,
            render_mode="RGB+ED",
            near_plane=0.05,
            far_plane=30.0,
        )
        rgb = (renders[0, :, :, :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        alpha = alphas[0, :, :, 0]
        depth = renders[0, :, :, 3]
        depth = torch.where(alpha > 0.15, depth, torch.full_like(depth, 1e4))
        return rgb, depth.cpu().numpy().astype(np.float32)


def train_3dgs(
    out_ply_path: str | Path,
    cfg: GSConfig | None = None,
    dataset: BaseRGBDDataset | None = None,
    colmap_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Train a mainstream 3DGS model from either a COLMAP BA manifest or an RGB-D dataset."""
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy, MCMCStrategy

    cfg = cfg or GSConfig()
    device = torch.device(cfg.device)
    t0 = time.time()

    colmap_pts_npz: Path | None = None
    if colmap_manifest is not None:
        views, colmap_pts_npz = _views_from_colmap_manifest(Path(colmap_manifest))
        print(f"[3DGS] Loaded {len(views)} COLMAP BA-aligned HD views from {colmap_manifest}")
    elif dataset is not None:
        views = _views_from_rgbd_dataset(dataset)
        print(f"[3DGS] Loaded {len(views)} views from {dataset.dataset_name}")
    else:
        raise ValueError("Must provide either `colmap_manifest` or `dataset`")

    pts_np, cols_np, init_scales_np = _init_points_from_views(views, cfg, colmap_pts_npz)
    n_init = len(pts_np)
    print(
        f"[3DGS] Initialized {n_init:,} Gaussians "
        f"(voxel={cfg.init_voxel_size_m*100:.1f}cm, time={time.time() - t0:.1f}s)"
    )

    # Preload RGB (uint8) + depth (float16) onto GPU
    all_rgbs: list[torch.Tensor] = []
    all_depths: list[torch.Tensor | None] = []
    all_viewmats: list[torch.Tensor] = []
    all_Ks: list[torch.Tensor] = []
    cam_positions: list[np.ndarray] = []

    for v in views:
        bgr = cv2.imread(str(v.rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(v.rgb_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h0, w0 = rgb.shape[:2]
        w = max(64, int(round(w0 / cfg.downscale)))
        h = max(64, int(round(h0 / cfg.downscale)))
        if (w, h) != (w0, h0):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

        depth_t: torch.Tensor | None = None
        if v.depth_path is not None and v.depth_path.exists():
            raw_d = cv2.imread(str(v.depth_path), cv2.IMREAD_UNCHANGED)
            if raw_d is not None:
                d_m = raw_d.astype(np.float32) / 1000.0
                if d_m.shape[:2] != (h, w):
                    d_m = cv2.resize(d_m, (w, h), interpolation=cv2.INTER_NEAREST)
                depth_t = torch.from_numpy(d_m).to(device=device, dtype=torch.float16)

        intr = v.intrinsics.scale_to(w, h)
        all_rgbs.append(torch.from_numpy(rgb).to(device=device, dtype=torch.uint8))
        all_depths.append(depth_t)
        viewmat = np.linalg.inv(v.pose_c2w).astype(np.float32)
        all_viewmats.append(torch.from_numpy(viewmat).to(device=device).unsqueeze(0))
        all_Ks.append(torch.from_numpy(intr.matrix().astype(np.float32)).to(device=device).unsqueeze(0))
        cam_positions.append(v.pose_c2w[:3, 3])

    # Split train / held-out test views (every Nth view held out for honest novel-view evaluation)
    num_total = len(all_rgbs)
    if cfg.eval_every_n > 1 and num_total >= 20:
        test_indices = [i for i in range(num_total) if i % cfg.eval_every_n == 0]
        train_indices = [i for i in range(num_total) if i % cfg.eval_every_n != 0]
    else:
        test_indices = []
        train_indices = list(range(num_total))

    cam_pos_arr = np.asarray(cam_positions, dtype=np.float64)
    scene_scale = max(float(np.max(np.linalg.norm(cam_pos_arr - cam_pos_arr.mean(axis=0), axis=1))), 1.0)
    n_depth = sum(1 for d in all_depths if d is not None)
    print(
        f"[3DGS] Preloaded {num_total} views ({len(train_indices)} train / {len(test_indices)} test, "
        f"{n_depth} with laser depth) at {w}x{h} on {device} (scene_scale={scene_scale:.2f}m)"
    )

    # Learnable 3DGS parameters
    means = nn.Parameter(torch.from_numpy(pts_np).to(device=device, dtype=torch.float32))
    scales = nn.Parameter(
        torch.log(torch.from_numpy(init_scales_np)[:, None].repeat(1, 3)).to(device=device)
    )
    quats = nn.Parameter(
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float32).repeat(n_init, 1)
    )
    init_opa = math.log(0.5 / (1.0 - 0.5)) if cfg.strategy == "mcmc" else math.log(0.25 / 0.75)
    opacities = nn.Parameter(torch.full((n_init,), init_opa, device=device, dtype=torch.float32))

    rgb_init = torch.from_numpy(cols_np.astype(np.float32) / 255.0).to(device=device)
    sh0 = nn.Parameter(((rgb_init - 0.5) / SH_C0).unsqueeze(1))
    n_sh_rest = (cfg.sh_degree + 1) ** 2 - 1
    params_dict: dict[str, nn.Parameter] = {
        "means": means,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sh0": sh0,
    }
    if n_sh_rest > 0:
        params_dict["shN"] = nn.Parameter(
            torch.zeros((n_init, n_sh_rest, 3), device=device, dtype=torch.float32)
        )
    params = nn.ParameterDict(params_dict)

    lr_means_init = 1.6e-4 * scene_scale
    lr_means_final = 1.6e-6 * scene_scale
    optimizers: dict[str, torch.optim.Optimizer] = {
        "means": torch.optim.Adam([params["means"]], lr=lr_means_init, eps=1e-15),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3, eps=1e-15),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3, eps=1e-15),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2, eps=1e-15),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3, eps=1e-15),
    }
    if n_sh_rest > 0:
        optimizers["shN"] = torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0, eps=1e-15)

    # Optional differentiable pose & appearance refinement modules
    pose_opt = CameraOptModule(num_total).to(device) if cfg.optimize_poses else None
    pose_optimizer = (
        torch.optim.Adam(pose_opt.parameters(), lr=cfg.pose_lr, weight_decay=1e-4)
        if pose_opt is not None
        else None
    )
    app_opt = AppearanceOptModule(num_total).to(device) if cfg.optimize_appearance else None
    app_optimizer = (
        torch.optim.Adam(app_opt.parameters(), lr=cfg.appearance_lr, weight_decay=1e-4)
        if app_opt is not None
        else None
    )

    if cfg.strategy == "mcmc":
        strategy: Any = MCMCStrategy(
            cap_max=cfg.cap_max,
            refine_start_iter=500,
            refine_stop_iter=int(cfg.iterations * 0.85),
            refine_every=100,
            min_opacity=0.005,
            verbose=False,
        )
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state()
    else:
        strategy = DefaultStrategy(
            refine_start_iter=500,
            refine_stop_iter=int(cfg.iterations * 0.65),
            refine_every=100,
            reset_every=3000,
            grow_grad2d=0.0002,
            prune_opa=0.01,
            prune_scale3d=0.04,
            absgrad=True,
            revised_opacity=True,
            verbose=False,
        )
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    ssim_win = _gaussian_window(11, 1.5, 3, device)
    rng = np.random.default_rng(42)
    order = rng.permutation(train_indices)
    cursor = 0
    t_train = time.time()
    recent_psnrs: list[float] = []
    use_packed = cfg.strategy == "mcmc"

    @torch.no_grad()
    def _eval_split(indices: list[int], apply_pose_opt: bool) -> tuple[float, float]:
        if not indices:
            return 0.0, 0.0
        psnrs, ssims = [], []
        colors_sh = (
            torch.cat([params["sh0"], params["shN"]], dim=1)
            if "shN" in params
            else params["sh0"]
        )
        for v_idx in indices:
            gt_rgb = all_rgbs[v_idx].float() / 255.0
            vh, vw = gt_rgb.shape[:2]
            vm = all_viewmats[v_idx]
            if apply_pose_opt and pose_opt is not None:
                vm = pose_opt(vm, torch.tensor([v_idx], device=device, dtype=torch.long))
            renders, _, _ = rasterization(
                means=params["means"],
                quats=params["quats"],
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=colors_sh,
                viewmats=vm,
                Ks=all_Ks[v_idx],
                width=vw,
                height=vh,
                sh_degree=cfg.sh_degree,
                render_mode="RGB",
                packed=True,
            )
            pred_rgb = renders[0].clamp(0.0, 1.0)
            mse = F.mse_loss(pred_rgb, gt_rgb).item()
            psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
            ssim_v = 1.0 - _ssim_loss(
                pred_rgb.permute(2, 0, 1).unsqueeze(0),
                gt_rgb.permute(2, 0, 1).unsqueeze(0),
                ssim_win,
            ).item()
            ssims.append(ssim_v)
        return float(np.mean(psnrs)), float(np.mean(ssims))

    for step in range(cfg.iterations):
        if cursor >= len(order):
            order = rng.permutation(train_indices)
            cursor = 0
        v_idx = int(order[cursor])
        cursor += 1

        frac = step / float(max(1, cfg.iterations - 1))
        lr_means = lr_means_init * ((lr_means_final / lr_means_init) ** frac)
        optimizers["means"].param_groups[0]["lr"] = lr_means

        if pose_optimizer is not None:
            pose_lr_cur = cfg.pose_lr * (0.01 ** frac)
            pose_optimizer.param_groups[0]["lr"] = pose_lr_cur

        sh_degree_cur = min(cfg.sh_degree, step // cfg.sh_increase_interval) if cfg.sh_degree > 0 else 0
        colors_sh = (
            torch.cat([params["sh0"], params["shN"]], dim=1)
            if "shN" in params
            else params["sh0"]
        )
        gt_rgb = all_rgbs[v_idx].float() / 255.0
        gt_depth = all_depths[v_idx]
        vh, vw = gt_rgb.shape[:2]

        cam_id_t = torch.tensor([v_idx], device=device, dtype=torch.long)
        viewmat = all_viewmats[v_idx]
        if pose_opt is not None and step >= 300:
            viewmat = pose_opt(viewmat, cam_id_t)

        render_mode = "RGB+ED" if (gt_depth is not None and cfg.lambda_depth_start > 0) else "RGB"
        renders, alphas, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors_sh,
            viewmats=viewmat,
            Ks=all_Ks[v_idx],
            width=vw,
            height=vh,
            sh_degree=sh_degree_cur,
            render_mode=render_mode,
            packed=use_packed,
            absgrad=(cfg.strategy != "mcmc"),
            near_plane=0.05,
            far_plane=40.0,
        )

        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info)

        pred_rgb = renders[0, :, :, :3]
        if app_opt is not None and step >= 500:
            pred_rgb = app_opt(pred_rgb, cam_id_t)
        pred_rgb = pred_rgb.clamp(0.0, 1.0)

        l1_rgb = F.l1_loss(pred_rgb, gt_rgb)
        ssim_l = _ssim_loss(
            pred_rgb.permute(2, 0, 1).unsqueeze(0),
            gt_rgb.permute(2, 0, 1).unsqueeze(0),
            ssim_win,
        )
        loss = (1.0 - cfg.lambda_ssim) * l1_rgb + cfg.lambda_ssim * ssim_l

        # Gentle laser depth supervision on frames with highres_depth
        if gt_depth is not None and render_mode == "RGB+ED":
            pred_depth = renders[0, :, :, 3]
            gt_d = gt_depth.float()
            valid_d = (gt_d > cfg.min_depth_m) & (gt_d < cfg.max_depth_m) & (alphas[0, :, :, 0] > 0.5)
            if valid_d.any():
                lam_d = cfg.lambda_depth_start * (1.0 - frac) + cfg.lambda_depth_end * frac
                loss = loss + lam_d * F.l1_loss(pred_depth[valid_d], gt_d[valid_d])

        # MCMC opacity + scale regularization + anisotropy suppression
        cur_scales = torch.exp(params["scales"])
        if cfg.lambda_opacity_reg > 0:
            loss = loss + cfg.lambda_opacity_reg * torch.sigmoid(params["opacities"]).mean()
        if cfg.lambda_scale_reg > 0:
            loss = loss + cfg.lambda_scale_reg * cur_scales.mean()
        if cfg.lambda_aniso_reg > 0:
            s_max = cur_scales.max(dim=-1).values
            s_min = cur_scales.min(dim=-1).values.clamp(min=1e-4)
            loss = loss + cfg.lambda_aniso_reg * F.relu(s_max / s_min - cfg.max_aniso_ratio).mean()
        if app_opt is not None and step >= 500:
            loss = loss + 0.05 * app_opt.reg_loss()

        loss.backward()

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if pose_optimizer is not None and step >= 300:
            pose_optimizer.step()
            pose_optimizer.zero_grad(set_to_none=True)
        if app_optimizer is not None and step >= 500:
            app_optimizer.step()
            app_optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            params["scales"].data.clamp_(min=math.log(0.0005), max=math.log(cfg.hard_max_scale_m))
            mse_val = F.mse_loss(pred_rgb, gt_rgb).item()
            recent_psnrs.append(-10.0 * math.log10(max(mse_val, 1e-8)))
            if len(recent_psnrs) > 200:
                recent_psnrs.pop(0)

        if cfg.strategy == "mcmc":
            strategy.step_post_backward(
                params=params,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
                lr=lr_means,
            )
        else:
            strategy.step_post_backward(
                params=params,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
                packed=False,
            )

        if (step + 1) % cfg.log_every == 0 or step == 0 or step == cfg.iterations - 1:
            avg_psnr = float(np.mean(recent_psnrs))
            n_gs = params["means"].shape[0]
            elapsed = time.time() - t_train
            test_msg = ""
            if test_indices and (step + 1) % 6000 == 0:
                tp, ts = _eval_split(test_indices[::3], apply_pose_opt=False)
                test_msg = f" | val_novel={tp:.2f} dB (SSIM={ts:.3f})"
            print(
                f"[3DGS] step {step + 1:5d}/{cfg.iterations} | "
                f"loss={loss.item():.4f} | train_avg={avg_psnr:.2f} dB{test_msg} | "
                f"N={n_gs:,} | {elapsed:.1f}s",
                flush=True,
            )

    # Evaluate PSNR & SSIM on both training sample and held-out unseen novel views!
    train_sample = train_indices[:: max(1, len(train_indices) // 40)]
    train_psnr, train_ssim = _eval_split(train_sample, apply_pose_opt=True)
    test_psnr, test_ssim = _eval_split(test_indices, apply_pose_opt=False)

    with torch.no_grad():
        opa_sig = torch.sigmoid(params["opacities"])
        keep = opa_sig >= 0.015
        means_out = params["means"][keep].cpu().numpy()
        scales_out = params["scales"][keep].cpu().numpy()
        quats_out = params["quats"][keep].cpu().numpy()
        opa_out = params["opacities"][keep].cpu().numpy()
        sh0_out = params["sh0"][keep].cpu().numpy()
        if "shN" in params:
            shN_out = params["shN"][keep].cpu().numpy()
        else:
            shN_out = np.zeros((len(means_out), 0, 3), dtype=np.float32)

    out_path = save_gaussians_ply(
        Path(out_ply_path),
        means=means_out,
        scales_log=scales_out,
        quats_wxyz=quats_out,
        opacities_logit=opa_out,
        sh0=sh0_out,
        shN=shN_out,
    )
    total_time = time.time() - t0
    print(
        f"[3DGS] Saved {len(means_out):,} Gaussians to {out_path}\n"
        f"       Train PSNR={train_psnr:.2f} dB / SSIM={train_ssim:.4f} | "
        f"Held-out Novel-View PSNR={test_psnr:.2f} dB / SSIM={test_ssim:.4f} | "
        f"total={total_time:.1f}s"
    )
    return {
        "num_gaussians": int(len(means_out)),
        "train_psnr_db": round(train_psnr, 2),
        "train_ssim": round(train_ssim, 4),
        "test_novel_psnr_db": round(test_psnr, 2),
        "test_novel_ssim": round(test_ssim, 4),
        "train_time_s": round(total_time, 1),
        "num_views_total": num_total,
        "resolution": f"{w}x{h}",
        "sh_degree": cfg.sh_degree,
        "strategy": cfg.strategy,
    }
