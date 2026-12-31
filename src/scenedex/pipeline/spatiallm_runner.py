"""Stage 5A: Pure-PyTorch SpatialLM1.1 (Sonata + Llama-1B) runner & RGB-D room point cloud fuser."""

from __future__ import annotations

import json
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh

from scenedex.datasets.arkitscenes import ARKitScenesDataset
from scenedex.datasets.base import BaseRGBDDataset


# ---------------------------------------------------------------------------
# Pure-PyTorch GPU shims for Sonata (spconv, torch_scatter, flash_attn)
# ---------------------------------------------------------------------------

def _pack_coords_i64(coords: torch.Tensor) -> torch.Tensor:
    """Pack (N, 4) int32 [b, x, y, z] coordinates into unique sorted int64 keys."""
    b = coords[:, 0].to(torch.int64)
    x = coords[:, 1].to(torch.int64) + (1 << 15)
    y = coords[:, 2].to(torch.int64) + (1 << 15)
    z = coords[:, 3].to(torch.int64) + (1 << 15)
    return (b << 48) | (x << 32) | (y << 16) | z


class _TorchSparseConvTensor:
    """Drop-in pure-PyTorch replacement for `spconv.pytorch.SparseConvTensor`."""

    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape: list[int],
        batch_size: int,
        indice_dict: dict[str, Any] | None = None,
    ) -> None:
        self.features = features
        self.indices = indices
        self.spatial_shape = spatial_shape
        self.batch_size = batch_size
        self.indice_dict: dict[str, Any] = {} if indice_dict is None else indice_dict

    def replace_feature(self, feature: torch.Tensor) -> "_TorchSparseConvTensor":
        return _TorchSparseConvTensor(
            features=feature,
            indices=self.indices,
            spatial_shape=self.spatial_shape,
            batch_size=self.batch_size,
            indice_dict=self.indice_dict,
        )


class _TorchSubMConv3d(nn.Module):
    """Exact pure-PyTorch GPU implementation of `spconv.pytorch.SubMConv3d`.

    Weight tensor shape matches spconv 2.x identically: `(out_channels, k0, k1, k2, in_channels)`.
    Neighbor index tables are computed once per `indice_key` and cached on the SparseConvTensor.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        indice_key: str | None = None,
        **_: Any,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            k = (kernel_size, kernel_size, kernel_size)
        else:
            k = tuple(int(v) for v in kernel_size)
        assert k[0] == k[1] == k[2] and k[0] % 2 == 1, f"Unsupported SubMConv3d kernel_size={k}"
        assert groups == 1 and stride == 1 and dilation == 1
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = k
        self.indice_key = indice_key
        self.weight = nn.Parameter(torch.empty(out_channels, k[0], k[1], k[2], in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _get_neighbor_pairs(self, st: _TorchSparseConvTensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        cache_key = f"{self.indice_key or id(self)}_k{self.kernel_size[0]}"
        if cache_key in st.indice_dict:
            return st.indice_dict[cache_key]

        coords = st.indices  # (N, 4): [b, x, y, z]
        n = coords.shape[0]
        device = coords.device
        keys = _pack_coords_i64(coords)
        sorted_keys, sort_order = torch.sort(keys)
        rad = self.kernel_size[0] // 2

        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        # spconv cross-correlation: out[p] += in[p + (k0 - rad, k1 - rad, k2 - rad)] @ W[:, k0, k1, k2, :].T
        offsets = []
        for k0 in range(self.kernel_size[0]):
            for k1 in range(self.kernel_size[1]):
                for k2 in range(self.kernel_size[2]):
                    offsets.append((k0 - rad, k1 - rad, k2 - rad))

        for d0, d1, d2 in offsets:
            if d0 == 0 and d1 == 0 and d2 == 0:
                idx = torch.arange(n, device=device, dtype=torch.long)
                pairs.append((idx, idx))
                continue
            q = coords.clone()
            q[:, 1] += d0
            q[:, 2] += d1
            q[:, 3] += d2
            q_keys = _pack_coords_i64(q)
            pos = torch.searchsorted(sorted_keys, q_keys)
            pos_clamped = pos.clamp(max=max(0, n - 1))
            hit = (pos < n) & (sorted_keys[pos_clamped] == q_keys)
            out_idx = torch.nonzero(hit, as_tuple=False).squeeze(1)
            in_idx = sort_order[pos_clamped[out_idx]]
            pairs.append((out_idx, in_idx))

        st.indice_dict[cache_key] = pairs
        return pairs

    def forward(self, st: _TorchSparseConvTensor) -> _TorchSparseConvTensor:
        x = st.features  # (N, C_in)
        n = x.shape[0]
        w_flat = self.weight.reshape(self.out_channels, -1, self.in_channels)  # (C_out, K^3, C_in)
        if self.bias is not None:
            out = self.bias.unsqueeze(0).expand(n, -1).clone()
        else:
            out = x.new_zeros((n, self.out_channels))

        pairs = self._get_neighbor_pairs(st)
        for k_idx, (out_idx, in_idx) in enumerate(pairs):
            if out_idx.numel() == 0:
                continue
            wk = w_flat[:, k_idx, :]  # (C_out, C_in)
            if out_idx.numel() == n and torch.equal(out_idx, in_idx):
                out.add_(F.linear(x, wk))
            else:
                out.index_add_(0, out_idx, F.linear(x[in_idx], wk))
        return st.replace_feature(out)


def _segment_csr_torch(src: torch.Tensor, indptr: torch.Tensor, reduce: str = "sum") -> torch.Tensor:
    """Pure-PyTorch drop-in replacement for `torch_scatter.segment_csr`."""
    counts = indptr[1:] - indptr[:-1]
    num_seg = counts.shape[0]
    if num_seg == 0 or src.shape[0] == 0:
        return src.new_zeros((num_seg,) + src.shape[1:])
    seg_ids = torch.repeat_interleave(
        torch.arange(num_seg, device=src.device, dtype=torch.long),
        counts.to(torch.long),
    )
    out = src.new_zeros((num_seg,) + src.shape[1:])
    expand_ids = seg_ids.view(-1, *([1] * (src.ndim - 1))).expand_as(src)
    mode_map = {"sum": "sum", "mean": "mean", "max": "amax", "min": "amin"}
    if reduce not in mode_map:
        raise ValueError(f"Unsupported segment_csr reduce={reduce!r}")
    out.scatter_reduce_(0, expand_ids, src, reduce=mode_map[reduce], include_self=False)
    return out


def _flash_attn_varlen_qkvpacked_sdpa(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    **_: Any,
) -> torch.Tensor:
    """Pure-PyTorch fused SDPA replacement for `flash_attn_varlen_qkvpacked_func`."""
    # qkv: (Total, 3, H, D)
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    if len(lengths) > 0 and all(l == lengths[0] for l in lengths):
        k = lengths[0]
        n_chunks = len(lengths)
        h, d = qkv.shape[2], qkv.shape[3]
        qkv_b = qkv.reshape(n_chunks, k, 3, h, d).permute(2, 0, 3, 1, 4)  # (3, B, H, K, D)
        q, k_t, v = qkv_b[0], qkv_b[1], qkv_b[2]
        out = F.scaled_dot_product_attention(q, k_t, v, dropout_p=dropout_p, scale=softmax_scale)
        return out.transpose(1, 2).reshape(-1, h, d)

    outs = []
    starts = cu_seqlens[:-1].tolist()
    ends = cu_seqlens[1:].tolist()
    for s, e in zip(starts, ends):
        if e <= s:
            continue
        seg = qkv[s:e]  # (L, 3, H, D)
        q = seg[:, 0].transpose(0, 1).unsqueeze(0)  # (1, H, L, D)
        k_t = seg[:, 1].transpose(0, 1).unsqueeze(0)
        v = seg[:, 2].transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(q, k_t, v, dropout_p=dropout_p, scale=softmax_scale)
        outs.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(outs, dim=0)


def install_spatiallm_shims(repo_dir: str | Path = "playground/repos/SpatialLM") -> None:
    """Register SpatialLM repo on sys.path and provide pure-PyTorch shims if native extensions are absent."""
    repo_str = str(Path(repo_dir).resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    # 1. spconv shim
    try:
        import spconv.pytorch  # noqa: F401
    except Exception:
        spconv_mod = types.ModuleType("spconv")
        spconv_pt = types.ModuleType("spconv.pytorch")
        spconv_mods = types.ModuleType("spconv.pytorch.modules")
        spconv_mods.is_spconv_module = lambda m: isinstance(m, _TorchSubMConv3d)
        spconv_pt.SparseConvTensor = _TorchSparseConvTensor
        spconv_pt.SubMConv3d = _TorchSubMConv3d
        spconv_pt.modules = spconv_mods
        spconv_mod.pytorch = spconv_pt
        sys.modules["spconv"] = spconv_mod
        sys.modules["spconv.pytorch"] = spconv_pt
        sys.modules["spconv.pytorch.modules"] = spconv_mods

    # 2. torch_scatter shim
    try:
        import torch_scatter  # noqa: F401
    except Exception:
        ts_mod = types.ModuleType("torch_scatter")
        ts_mod.segment_csr = _segment_csr_torch
        sys.modules["torch_scatter"] = ts_mod

    # 3. open3d lightweight stub if absent (SpatialLM's pcd/__init__.py imports pcd_loader)
    try:
        import open3d  # noqa: F401
    except Exception:
        o3d_mod = types.ModuleType("open3d")
        o3d_mod.geometry = types.SimpleNamespace(PointCloud=object)
        o3d_mod.io = types.SimpleNamespace()
        sys.modules["open3d"] = o3d_mod

    # 4. Inject SDPA flash_attn directly into sonata_encoder without polluting sys.modules["flash_attn"]
    try:
        import flash_attn  # noqa: F401
    except Exception:
        import spatiallm.model.sonata_encoder as _sonata_mod

        fa_mod = types.ModuleType("_sonata_flash_attn_sdpa")
        fa_mod.flash_attn_varlen_qkvpacked_func = _flash_attn_varlen_qkvpacked_sdpa
        _sonata_mod.flash_attn = fa_mod


# ---------------------------------------------------------------------------
# RGB-D Fused Room Point Cloud + Manhattan Yaw Alignment
# ---------------------------------------------------------------------------

def fuse_dataset_pointcloud(
    dataset: BaseRGBDDataset,
    *,
    num_keyframes: int | None = None,
    keyframe_min_trans_m: float = 0.08,
    keyframe_min_rot_deg: float = 6.0,
    voxel_size_m: float = 0.02,
    depth_min_m: float = 0.20,
    depth_max_m: float = 5.5,
    min_confidence: int = 2,
    pixel_stride: int = 2,
    chunk_frames: int = 40,
    out_ply: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse posed RGB-D frames from ANY `BaseRGBDDataset` into a voxel-averaged Z-up point cloud.

    Uses chunked streaming voxel accumulation with adaptive motion-based keyframe selection (no
    hardcoded frame cap) so arbitrarily long whole-floor scans (1000+ frames) cover 100% of the
    trajectory without blowing up RAM.
    """
    total = len(dataset)
    if total == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    if num_keyframes is not None and num_keyframes > 0 and num_keyframes < total:
        indices = np.linspace(0, total - 1, int(num_keyframes), dtype=int)
    elif total > 240 and hasattr(dataset, "select_keyframe_indices"):
        kf_idx = dataset.select_keyframe_indices(
            min_translation_m=keyframe_min_trans_m,
            min_rotation_deg=keyframe_min_rot_deg,
        )
        indices = np.asarray(kf_idx if kf_idx else np.arange(total), dtype=int)
    else:
        indices = np.arange(total, dtype=int)
    conf_dir = Path(dataset.scene_dir) / "confidence"
    use_conf_dir = min_confidence > 0 and conf_dir.is_dir()

    # Signed 20-bit voxel packing offset (+524288 -> covers +/- 10,485 m per axis at 2cm!)
    v_bias = np.int64(1 << 19)

    def _pack_voxels(pts_arr: np.ndarray) -> np.ndarray:
        q = np.floor(pts_arr / float(voxel_size_m)).astype(np.int64) + v_bias
        q = np.clip(q, 0, (1 << 20) - 1)
        return (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]

    acc_keys: np.ndarray | None = None
    acc_pts: np.ndarray | None = None
    acc_cols: np.ndarray | None = None
    acc_cnts: np.ndarray | None = None

    def _merge_chunk(chunk_pts_list: list[np.ndarray], chunk_cols_list: list[np.ndarray]) -> None:
        nonlocal acc_keys, acc_pts, acc_cols, acc_cnts
        if not chunk_pts_list:
            return
        p_cat = np.concatenate(chunk_pts_list, axis=0)
        c_cat = np.concatenate(chunk_cols_list, axis=0)
        k_cat = _pack_voxels(p_cat)
        order = np.argsort(k_cat)
        k_s = k_cat[order]
        p_s = p_cat[order].astype(np.float64)
        c_s = c_cat[order].astype(np.float64)
        u_k, idx_start, u_cnt = np.unique(k_s, return_index=True, return_counts=True)
        u_p = np.add.reduceat(p_s, idx_start, axis=0)
        u_c = np.add.reduceat(c_s, idx_start, axis=0)
        u_cnt = u_cnt.astype(np.int32)

        if acc_keys is None:
            acc_keys, acc_pts, acc_cols, acc_cnts = u_k, u_p, u_c, u_cnt
        else:
            all_k = np.concatenate([acc_keys, u_k], axis=0)
            all_p = np.concatenate([acc_pts, u_p], axis=0)
            all_c = np.concatenate([acc_cols, u_c], axis=0)
            all_n = np.concatenate([acc_cnts, u_cnt], axis=0)
            m_ord = np.argsort(all_k)
            all_k = all_k[m_ord]
            all_p = all_p[m_ord]
            all_c = all_c[m_ord]
            all_n = all_n[m_ord]
            acc_keys, m_start = np.unique(all_k, return_index=True)
            acc_pts = np.add.reduceat(all_p, m_start, axis=0)
            acc_cols = np.add.reduceat(all_c, m_start, axis=0)
            acc_cnts = np.add.reduceat(all_n, m_start, axis=0)

    batch_pts: list[np.ndarray] = []
    batch_cols: list[np.ndarray] = []

    for idx in indices:
        frame = dataset[int(idx)]
        if frame.depth_path is None or not frame.depth_path.is_file():
            continue
        bgr = cv2.imread(str(frame.rgb_path), cv2.IMREAD_COLOR)
        dep_raw = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
        if bgr is None or dep_raw is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dh, dw = dep_raw.shape[:2]
        rgb_d = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_LINEAR)
        dep_m = dep_raw.astype(np.float32) / float(frame.depth_scale)

        valid = (dep_m >= depth_min_m) & (dep_m <= depth_max_m)
        if use_conf_dir:
            conf_p = conf_dir / frame.depth_path.name
            if conf_p.is_file():
                conf = cv2.imread(str(conf_p), cv2.IMREAD_UNCHANGED)
                if conf is not None and conf.shape[:2] == (dh, dw):
                    valid &= conf >= min_confidence

        if pixel_stride > 1:
            mask_s = np.zeros_like(valid)
            mask_s[::pixel_stride, ::pixel_stride] = True
            valid &= mask_s

        ys, xs = np.nonzero(valid)
        if ys.size == 0:
            continue
        z = dep_m[ys, xs]
        sx = dw / float(frame.intrinsics.width)
        sy = dh / float(frame.intrinsics.height)
        fx = frame.intrinsics.fx * sx
        fy = frame.intrinsics.fy * sy
        cx = frame.intrinsics.cx * sx
        cy = frame.intrinsics.cy * sy

        x_c = (xs.astype(np.float32) - cx) * z / fx
        y_c = (ys.astype(np.float32) - cy) * z / fy
        pts_c = np.stack([x_c, y_c, z], axis=1)
        R_cw = frame.pose_c2w[:3, :3].astype(np.float32)
        t_cw = frame.pose_c2w[:3, 3].astype(np.float32)
        pts_w = pts_c @ R_cw.T + t_cw[None, :]
        cols = rgb_d[ys, xs].astype(np.float32)
        batch_pts.append(pts_w)
        batch_cols.append(cols)
        if len(batch_pts) >= max(1, int(chunk_frames)):
            _merge_chunk(batch_pts, batch_cols)
            batch_pts.clear()
            batch_cols.clear()

    _merge_chunk(batch_pts, batch_cols)
    batch_pts.clear()
    batch_cols.clear()

    if acc_keys is None or acc_pts is None or acc_cols is None or acc_cnts is None or len(acc_keys) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    keep = acc_cnts >= 2
    if int(keep.sum()) < 500:
        keep = acc_cnts >= 1
    cnt_keep = acc_cnts[keep].astype(np.float64)[:, None]

    pts_out = (acc_pts[keep] / cnt_keep).astype(np.float32)
    cols_out = np.clip(np.round(acc_cols[keep] / cnt_keep), 0, 255).astype(np.uint8)

    if out_ply is not None:
        out_p = Path(out_ply)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rgba = np.full((len(pts_out), 4), 255, dtype=np.uint8)
        rgba[:, :3] = cols_out
        pc = trimesh.points.PointCloud(vertices=pts_out, colors=rgba)
        pc.export(str(out_p))

    return pts_out, cols_out


def fuse_rgbd_room_pointcloud(
    scene_dir: str | Path,
    *,
    num_keyframes: int | None = None,
    voxel_size_m: float = 0.02,
    depth_min_m: float = 0.25,
    depth_max_m: float = 4.5,
    min_confidence: int = 2,
    pixel_stride: int = 2,
    out_ply: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse posed ARKitScenes RGB-D frames into a clean voxel-averaged Z-up colored room point cloud."""
    ds = ARKitScenesDataset(
        scene_dir,
        rgb_stream="vga_wide",
        prefer_highres_depth=False,
        max_pose_time_diff_s=0.15,
    )
    return fuse_dataset_pointcloud(
        ds,
        num_keyframes=num_keyframes,
        voxel_size_m=voxel_size_m,
        depth_min_m=depth_min_m,
        depth_max_m=depth_max_m,
        min_confidence=min_confidence,
        pixel_stride=pixel_stride,
        out_ply=out_ply,
    )


def estimate_manhattan_yaw(points_xyz: np.ndarray, *, max_samples: int = 25000) -> float:
    """Estimate dominant Manhattan wall yaw angle (radians in [-pi/4, pi/4]) from vertical surfaces."""
    from scipy.spatial import cKDTree

    z_min, z_max = float(np.percentile(points_xyz[:, 2], 5)), float(np.percentile(points_xyz[:, 2], 95))
    mid = points_xyz[(points_xyz[:, 2] > z_min + 0.25) & (points_xyz[:, 2] < z_max - 0.15)]
    if mid.shape[0] < 500:
        mid = points_xyz
    rng = np.random.default_rng(42)
    if mid.shape[0] > max_samples:
        sub = mid[rng.choice(mid.shape[0], size=max_samples, replace=False)]
    else:
        sub = mid

    tree = cKDTree(sub)
    _, nn_idx = tree.query(sub, k=16)
    neigh = sub[nn_idx]  # (M, 16, 3)
    centered = neigh - neigh.mean(axis=1, keepdims=True)
    cov = np.einsum("mki,mkj->mij", centered, centered) / 16.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]  # smallest eigenvector
    planarity = (eigvals[:, 1] - eigvals[:, 0]) / (eigvals[:, 2] + 1e-8)

    # Keep planar vertical wall surfaces (|nz| < 0.22)
    vert_mask = (np.abs(normals[:, 2]) < 0.22) & (planarity > 0.35)
    vn = normals[vert_mask]
    if vn.shape[0] < 100:
        return 0.0

    angles = np.arctan2(vn[:, 1], vn[:, 0])
    # Fold modulo pi/2 into [-pi/4, pi/4]
    folded = ((angles + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    hist, edges = np.histogram(folded, bins=180, range=(-math.pi / 4.0, math.pi / 4.0))
    # Circular 5-bin smoothing
    hist_pad = np.concatenate([hist[-2:], hist, hist[:2]])
    smooth = np.convolve(hist_pad, [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid")
    best_bin = int(np.argmax(smooth))
    theta = 0.5 * (edges[best_bin] + edges[best_bin + 1])
    # Refine circular mean within +/- 4 deg of peak
    near = folded[np.abs(folded - theta) < math.radians(4.0)]
    if near.size > 20:
        theta = float(np.median(near))
    return float(theta)


def _rotate_xy(pts: np.ndarray, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=pts.dtype)
    return pts @ R.T


@dataclass
class SpatialLMResult:
    walls: list[dict[str, Any]]
    doors: list[dict[str, Any]]
    windows: list[dict[str, Any]]
    bboxes: list[dict[str, Any]]
    manhattan_yaw_rad: float
    raw_language: str
    world_language: str


def plan_spatial_tiles(
    pts_rot: np.ndarray,
    *,
    tile_size_m: float = 20.0,
    overlap_m: float = 5.0,
    min_tile_points: int = 1200,
) -> list[tuple[float, float, float, float]]:
    """Partition Manhattan-aligned XY coordinates into overlapping `< 32m` tiles for SpatialLM 1.1.

    Returns `[(x0, x1, y0, y1), ...]` skipping empty regions. When the entire scene fits inside
    `tile_size_m + 2.0` meters, returns a single full-scene tile (fast path).
    """
    if len(pts_rot) == 0:
        return []
    xy = pts_rot[:, :2]
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    span_x = x_max - x_min
    span_y = y_max - y_min
    t_sz = min(28.0, max(10.0, float(tile_size_m)))
    ov = max(2.0, min(float(overlap_m), 0.45 * t_sz))
    if max(span_x, span_y) <= t_sz + 2.0:
        return [(x_min - 0.1, x_max + 0.1, y_min - 0.1, y_max + 0.1)]

    def _axis_windows(lo: float, hi: float) -> list[tuple[float, float]]:
        if hi - lo <= t_sz:
            return [(lo - 0.1, hi + 0.1)]
        stride = max(2.0, t_sz - ov)
        wins: list[tuple[float, float]] = []
        cur = lo
        while cur < hi:
            end = cur + t_sz
            if end >= hi:
                w = (max(lo, hi - t_sz) - 0.1, hi + 0.1)
                if not wins or abs(wins[-1][0] - w[0]) > 0.5:
                    wins.append(w)
                break
            wins.append((cur - 0.1, end + 0.1))
            cur += stride
        return wins

    xs = _axis_windows(x_min, x_max)
    ys = _axis_windows(y_min, y_max)
    tiles: list[tuple[float, float, float, float]] = []
    for tx0, tx1 in xs:
        mx = (xy[:, 0] >= tx0) & (xy[:, 0] <= tx1)
        if int(mx.sum()) < min_tile_points:
            continue
        for ty0, ty1 in ys:
            cnt = int(np.sum(mx & (xy[:, 1] >= ty0) & (xy[:, 1] <= ty1)))
            if cnt >= min_tile_points:
                tiles.append((tx0, tx1, ty0, ty1))
    if not tiles:
        return [(x_min - 0.1, x_max + 0.1, y_min - 0.1, y_max + 0.1)]
    return tiles


def merge_tiled_spatiallm_results(
    tile_results: list[SpatialLMResult],
    theta: float,
    *,
    wall_perp_tol: float = 0.30,
    wall_gap_tol: float = 0.45,
    opening_dist_tol: float = 0.55,
    bbox_dist_tol: float = 0.45,
) -> SpatialLMResult:
    """Merge overlapping SpatialLM tile predictions into one globally consistent whole-floor layout."""
    if not tile_results:
        return SpatialLMResult([], [], [], [], theta, "", "")
    if len(tile_results) == 1:
        return tile_results[0]

    # 1. Merge collinear H/V walls in Manhattan XY frame
    # Store each wall as [orient, perp_pos, t0, t1, z_base, height, thickness, weight_len]
    segs: list[dict[str, Any]] = []
    for tr in tile_results:
        for w in tr.walls:
            a_m = _rotate_xy(np.array([[w["ax"], w["ay"], w["az"]]], dtype=np.float64), -theta)[0]
            b_m = _rotate_xy(np.array([[w["bx"], w["by"], w["bz"]]], dtype=np.float64), -theta)[0]
            dx, dy = abs(b_m[0] - a_m[0]), abs(b_m[1] - a_m[1])
            L = math.hypot(dx, dy)
            if L < 0.25:
                continue
            if dx >= dy:
                orient = "H"
                perp = 0.5 * (a_m[1] + b_m[1])
                t0, t1 = min(a_m[0], b_m[0]), max(a_m[0], b_m[0])
            else:
                orient = "V"
                perp = 0.5 * (a_m[0] + b_m[0])
                t0, t1 = min(a_m[1], b_m[1]), max(a_m[1], b_m[1])
            segs.append(
                {
                    "orient": orient,
                    "perp": perp,
                    "t0": t0,
                    "t1": t1,
                    "az": float(min(w["az"], w["bz"])),
                    "height": float(w.get("height", 2.5)),
                    "thickness": float(w.get("thickness", 0.12)),
                    "w_len": L,
                }
            )

    # Iterative collinear interval union
    merged_segs: list[dict[str, Any]] = []
    for orient in ("H", "V"):
        grp = [s for s in segs if s["orient"] == orient]
        grp.sort(key=lambda s: (s["perp"], s["t0"]))
        changed = True
        while changed:
            changed = False
            out_g: list[dict[str, Any]] = []
            used = [False] * len(grp)
            for i in range(len(grp)):
                if used[i]:
                    continue
                cur = dict(grp[i])
                used[i] = True
                for j in range(i + 1, len(grp)):
                    if used[j]:
                        continue
                    nxt = grp[j]
                    if abs(cur["perp"] - nxt["perp"]) <= wall_perp_tol:
                        if nxt["t0"] <= cur["t1"] + wall_gap_tol and cur["t0"] <= nxt["t1"] + wall_gap_tol:
                            wt = cur["w_len"] + nxt["w_len"]
                            cur["perp"] = (cur["perp"] * cur["w_len"] + nxt["perp"] * nxt["w_len"]) / max(wt, 1e-6)
                            cur["t0"] = min(cur["t0"], nxt["t0"])
                            cur["t1"] = max(cur["t1"], nxt["t1"])
                            cur["az"] = min(cur["az"], nxt["az"])
                            cur["height"] = max(cur["height"], nxt["height"])
                            cur["thickness"] = 0.5 * (cur["thickness"] + nxt["thickness"])
                            cur["w_len"] = cur["t1"] - cur["t0"]
                            used[j] = True
                            changed = True
                out_g.append(cur)
            grp = out_g
        merged_segs.extend(grp)

    merged_walls: list[dict[str, Any]] = []
    for wid, s in enumerate(merged_segs):
        if s["orient"] == "H":
            am = np.array([[s["t0"], s["perp"], s["az"]]], dtype=np.float64)
            bm = np.array([[s["t1"], s["perp"], s["az"]]], dtype=np.float64)
        else:
            am = np.array([[s["perp"], s["t0"], s["az"]]], dtype=np.float64)
            bm = np.array([[s["perp"], s["t1"], s["az"]]], dtype=np.float64)
        aw = _rotate_xy(am, theta)[0]
        bw = _rotate_xy(bm, theta)[0]
        merged_walls.append(
            {
                "id": wid,
                "ax": float(aw[0]),
                "ay": float(aw[1]),
                "az": float(aw[2]),
                "bx": float(bw[0]),
                "by": float(bw[1]),
                "bz": float(bw[2]),
                "height": float(s["height"]),
                "thickness": float(s["thickness"]),
            }
        )

    def _nearest_wall_id(pos_w: list[float]) -> int:
        if not merged_walls:
            return 0
        pm = _rotate_xy(np.array([[pos_w[0], pos_w[1], pos_w[2]]], dtype=np.float64), -theta)[0]
        best_id, best_d = 0, float("inf")
        for wid, s in enumerate(merged_segs):
            if s["orient"] == "H":
                dp = abs(pm[1] - s["perp"])
                dt = max(0.0, s["t0"] - pm[0], pm[0] - s["t1"])
            else:
                dp = abs(pm[0] - s["perp"])
                dt = max(0.0, s["t0"] - pm[1], pm[1] - s["t1"])
            d = math.hypot(dp, dt)
            if d < best_d:
                best_d = d
                best_id = wid
        return best_id

    def _dedup_openings(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for it in items:
            p = np.asarray(it["position"], dtype=np.float64)
            if any(float(np.linalg.norm(p - np.asarray(k["position"], dtype=np.float64))) <= opening_dist_tol for k in kept):
                continue
            rec = dict(it)
            rec["id"] = len(kept)
            rec["wall_id"] = _nearest_wall_id(it["position"])
            kept.append(rec)
        return kept

    all_doors = [d for tr in tile_results for d in tr.doors]
    all_windows = [w for tr in tile_results for w in tr.windows]
    merged_doors = _dedup_openings(all_doors)
    merged_windows = _dedup_openings(all_windows)

    merged_bboxes: list[dict[str, Any]] = []
    for tr in tile_results:
        for b in tr.bboxes:
            p = np.asarray(b["position"], dtype=np.float64)
            cls = str(b.get("class_name", "")).strip().lower()
            if any(
                str(k.get("class_name", "")).strip().lower() == cls
                and float(np.linalg.norm(p - np.asarray(k["position"], dtype=np.float64))) <= bbox_dist_tol
                for k in merged_bboxes
            ):
                continue
            rec = dict(b)
            rec["id"] = len(merged_bboxes)
            merged_bboxes.append(rec)

    world_lang = "\n".join(tr.world_language for tr in tile_results if tr.world_language)
    raw_lang = "\n---\n".join(tr.raw_language for tr in tile_results if tr.raw_language)
    return SpatialLMResult(
        walls=merged_walls,
        doors=merged_doors,
        windows=merged_windows,
        bboxes=merged_bboxes,
        manhattan_yaw_rad=theta,
        raw_language=raw_lang,
        world_language=world_lang,
    )


def _run_spatiallm_loaded_single(
    model,
    tokenizer,
    code_template: str,
    pts_rot: np.ndarray,
    colors_rgb_u8: np.ndarray,
    theta: float,
    *,
    detect_type: str = "all",
    categories: list[str] | None = None,
    device: str = "cuda",
    seed: int = 42,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 10,
    max_new_tokens: int = 4096,
) -> SpatialLMResult:
    """Execute one SpatialLM1.1 forward+decode pass using an already-loaded model & Manhattan-rotated points."""
    from transformers import set_seed
    from spatiallm import Layout
    from spatiallm.pcd.transform import Compose

    min_extent = np.min(pts_rot, axis=0)
    num_bins = int(model.config.point_config["num_bins"])
    grid_size = Layout.get_grid_size(num_bins)

    transform = Compose(
        [
            dict(type="PositiveShift"),
            dict(type="NormalizeColor"),
            dict(
                type="GridSample",
                grid_size=grid_size,
                hash_type="fnv",
                mode="test",
                keys=("coord", "color"),
                return_grid_coord=True,
                max_grid_coord=num_bins,
            ),
        ]
    )
    pc_dict = transform({"name": "pcd", "coord": pts_rot.copy(), "color": colors_rgb_u8.astype(np.float32).copy()})
    pc_arr = np.concatenate([pc_dict["grid_coord"], pc_dict["coord"], pc_dict["color"]], axis=1)
    pc_tensor = torch.as_tensor(pc_arr, dtype=torch.float32, device=device)

    prompt_map = {
        "all": "Detect walls, doors, windows, boxes.",
        "arch": "Detect walls, doors, windows.",
        "object": "Detect boxes.",
    }
    task_prompt = prompt_map[detect_type]
    if detect_type != "arch" and categories:
        task_prompt = task_prompt.replace("boxes", ", ".join(categories))

    prompt = f"<|point_start|><|point_pad|><|point_end|>{task_prompt} The reference code is as followed: {code_template}"
    conversation = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if hasattr(input_ids, "input_ids"):
        input_ids = input_ids.input_ids
    input_ids = input_ids.to(device)

    with torch.inference_mode():
        text_embeds = model.model.embed_tokens(input_ids)
        point_feats = model.forward_point_cloud(pc_tensor, device, text_embeds.dtype).squeeze(0)
        p_start = int(torch.where(input_ids[0] == model.config.point_start_token_id)[0][0].item())
        p_end = int(torch.where(input_ids[0] == model.config.point_end_token_id)[0][0].item())
        fused_embeds = torch.cat(
            [text_embeds[0, : p_start + 1], point_feats, text_embeds[0, p_end:]],
            dim=0,
        ).unsqueeze(0)

        set_seed(seed)
        eos_ids = model.config.eos_token_id
        eos_set = {int(eos_ids)} if isinstance(eos_ids, int) else {int(x) for x in eos_ids}
        gen_tokens: list[int] = []

        out = model.model(inputs_embeds=fused_embeds, use_cache=True)
        past_kv = out.past_key_values
        next_logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()

        for _ in range(max_new_tokens):
            if temperature > 0.0:
                scaled = next_logits / temperature
                if top_k > 0:
                    kth = torch.topk(scaled, min(top_k, scaled.shape[-1]), dim=-1).values[:, -1:]
                    scaled = scaled.masked_fill(scaled < kth, float("-inf"))
                probs = torch.softmax(scaled, dim=-1)
                if top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    drop = cum_p - sorted_p > top_p
                    sorted_p = sorted_p.masked_fill(drop, 0.0)
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True)
                    tok_pos = torch.multinomial(sorted_p, num_samples=1)
                    tok = sorted_idx.gather(-1, tok_pos)
                else:
                    tok = torch.multinomial(probs, num_samples=1)
            else:
                tok = torch.argmax(next_logits, dim=-1, keepdim=True)

            tok_id = int(tok.item())
            if tok_id in eos_set:
                break
            gen_tokens.append(tok_id)
            step_emb = model.model.embed_tokens(tok)
            out = model.model(inputs_embeds=step_emb, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()

    raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    layout = Layout(raw_text)
    layout.undiscretize_and_unnormalize(num_bins=num_bins)
    layout.translate(min_extent)
    layout.rotate(theta)
    world_text = layout.to_language_string()

    walls = [
        {
            "id": int(w.id),
            "ax": float(w.ax),
            "ay": float(w.ay),
            "az": float(w.az),
            "bx": float(w.bx),
            "by": float(w.by),
            "bz": float(w.bz),
            "height": float(w.height),
            "thickness": float(w.thickness),
        }
        for w in layout.walls
    ]
    doors = [
        {
            "id": int(d.id),
            "wall_id": int(d.wall_id),
            "position": [float(d.position_x), float(d.position_y), float(d.position_z)],
            "width": float(d.width),
            "height": float(d.height),
        }
        for d in layout.doors
    ]
    windows = [
        {
            "id": int(w.id),
            "wall_id": int(w.wall_id),
            "position": [float(w.position_x), float(w.position_y), float(w.position_z)],
            "width": float(w.width),
            "height": float(w.height),
        }
        for w in layout.windows
    ]
    bboxes = [
        {
            "id": int(b.id),
            "class_name": str(b.class_name),
            "position": [float(b.position_x), float(b.position_y), float(b.position_z)],
            "angle_z": float(b.angle_z),
            "scale": [float(b.scale_x), float(b.scale_y), float(b.scale_z)],
        }
        for b in layout.bboxes
    ]
    return SpatialLMResult(
        walls=walls,
        doors=doors,
        windows=windows,
        bboxes=bboxes,
        manhattan_yaw_rad=theta,
        raw_language=raw_text,
        world_language=world_text,
    )


def run_spatiallm_tiled_inference(
    points_xyz: np.ndarray,
    colors_rgb_u8: np.ndarray,
    *,
    model_dir: str | Path = "playground/Pretrained/SpatialLM1.1-Llama-1B",
    repo_dir: str | Path = "playground/repos/SpatialLM",
    detect_type: str = "all",
    categories: list[str] | None = None,
    manhattan_yaw_rad: float | None = None,
    tile_size_m: float = 20.0,
    overlap_m: float = 5.0,
    min_tile_points: int = 1200,
    device: str = "cuda",
    seed: int = 42,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 10,
    max_new_tokens: int = 4096,
) -> SpatialLMResult:
    """Run SpatialLM1.1 across arbitrarily large floors (>32m) via overlapping Manhattan tiles.

    Loads SpatialLM ONCE on GPU, runs each populated `< 20m` tile safely within SpatialLM's
    native 32m coordinate box, and merges walls/doors/windows/bboxes seamlessly across tile borders.
    """
    install_spatiallm_shims(repo_dir)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import spatiallm.model.spatiallm_llama  # noqa: F401 - registers spatiallm_llama

    theta = estimate_manhattan_yaw(points_xyz) if manhattan_yaw_rad is None else float(manhattan_yaw_rad)
    pts_rot = _rotate_xy(points_xyz.astype(np.float32), -theta)
    tiles = plan_spatial_tiles(pts_rot, tile_size_m=tile_size_m, overlap_m=overlap_m, min_tile_points=min_tile_points)

    model_path = str(Path(model_dir).resolve())
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to(device)
    model.set_point_backbone_dtype(torch.float32)
    model.eval()
    code_template = (Path(repo_dir) / "code_template.txt").read_text(encoding="utf-8")

    tile_results: list[SpatialLMResult] = []
    try:
        for t_idx, (tx0, tx1, ty0, ty1) in enumerate(tiles):
            mask = (
                (pts_rot[:, 0] >= tx0) & (pts_rot[:, 0] <= tx1)
                & (pts_rot[:, 1] >= ty0) & (pts_rot[:, 1] <= ty1)
            )
            sub_pts = pts_rot[mask]
            sub_cols = colors_rgb_u8[mask]
            if len(sub_pts) < min_tile_points and len(tiles) > 1:
                continue
            res_t = _run_spatiallm_loaded_single(
                model,
                tokenizer,
                code_template,
                sub_pts,
                sub_cols,
                theta,
                detect_type=detect_type,
                categories=categories,
                device=device,
                seed=seed + t_idx,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
            )
            tile_results.append(res_t)
            if len(tiles) > 1:
                print(
                    f"[spatiallm/tiled] Tile {t_idx + 1}/{len(tiles)} "
                    f"([{tx0:.1f},{tx1:.1f}]x[{ty0:.1f},{ty1:.1f}], {len(sub_pts)} pts): "
                    f"walls={len(res_t.walls)}, doors={len(res_t.doors)}, wins={len(res_t.windows)}, boxes={len(res_t.bboxes)}",
                    flush=True,
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return merge_tiled_spatiallm_results(tile_results, theta)


def run_spatiallm_inference(
    points_xyz: np.ndarray,
    colors_rgb_u8: np.ndarray,
    *,
    model_dir: str | Path = "playground/Pretrained/SpatialLM1.1-Llama-1B",
    repo_dir: str | Path = "playground/repos/SpatialLM",
    detect_type: str = "all",
    categories: list[str] | None = None,
    manhattan_yaw_rad: float | None = None,
    device: str = "cuda",
    seed: int = 42,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 10,
    max_new_tokens: int = 4096,
) -> SpatialLMResult:
    """Run SpatialLM1.1-Llama-1B in Manhattan-aligned frame and transform results back to world Z-up."""
    return run_spatiallm_tiled_inference(
        points_xyz,
        colors_rgb_u8,
        model_dir=model_dir,
        repo_dir=repo_dir,
        detect_type=detect_type,
        categories=categories,
        manhattan_yaw_rad=manhattan_yaw_rad,
        tile_size_m=28.0,
        overlap_m=5.0,
        device=device,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
    )
