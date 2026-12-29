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
    num_keyframes: int = 160,
    voxel_size_m: float = 0.02,
    depth_min_m: float = 0.20,
    depth_max_m: float = 5.5,
    min_confidence: int = 2,
    pixel_stride: int = 2,
    out_ply: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse posed RGB-D frames from ANY `BaseRGBDDataset` into a voxel-averaged Z-up point cloud."""
    total = len(dataset)
    if total == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    indices = np.linspace(0, total - 1, min(num_keyframes, total), dtype=int)
    conf_dir = Path(dataset.scene_dir) / "confidence"
    use_conf_dir = min_confidence > 0 and conf_dir.is_dir()

    all_pts: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []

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
        all_pts.append(pts_w)
        all_cols.append(cols)

    if not all_pts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    pts_cat = np.concatenate(all_pts, axis=0)
    cols_cat = np.concatenate(all_cols, axis=0)

    # Voxel-grid average + outlier filter (require >= 2 observations per voxel when dense)
    q = np.floor(pts_cat / voxel_size_m).astype(np.int64)
    q_shift = q - q.min(axis=0, keepdims=True)
    keys = (q_shift[:, 0] << 40) | (q_shift[:, 1] << 20) | q_shift[:, 2]
    order = np.argsort(keys)
    keys_s = keys[order]
    pts_s = pts_cat[order]
    cols_s = cols_cat[order]
    _, idx_start, counts = np.unique(keys_s, return_index=True, return_counts=True)

    keep = counts >= 2
    if int(keep.sum()) < 500:
        keep = counts >= 1
    cnt_keep = counts[keep].astype(np.float32)[:, None]

    pts_sum = np.add.reduceat(pts_s, idx_start, axis=0)[keep]
    cols_sum = np.add.reduceat(cols_s, idx_start, axis=0)[keep]
    pts_out = (pts_sum / cnt_keep).astype(np.float32)
    cols_out = np.clip(np.round(cols_sum / cnt_keep), 0, 255).astype(np.uint8)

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
    num_keyframes: int = 160,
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
    install_spatiallm_shims(repo_dir)

    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaForCausalLM, set_seed
    from spatiallm import Layout
    import spatiallm.model.spatiallm_llama  # noqa: F401 - registers spatiallm_llama
    from spatiallm.pcd.transform import Compose

    theta = estimate_manhattan_yaw(points_xyz) if manhattan_yaw_rad is None else float(manhattan_yaw_rad)
    pts_rot = _rotate_xy(points_xyz.astype(np.float32), -theta)
    min_extent = np.min(pts_rot, axis=0)

    model_path = str(Path(model_dir).resolve())
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to(device)
    model.set_point_backbone_dtype(torch.float32)
    model.eval()

    num_bins = int(model.config.point_config["num_bins"])
    grid_size = Layout.get_grid_size(num_bins)

    # Exact SpatialLM preprocessing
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

    template_path = Path(repo_dir) / "code_template.txt"
    code_template = template_path.read_text(encoding="utf-8")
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

    # Pre-splice Sonata point embeddings into Llama inputs_embeds and decode with standard DynamicCache
    with torch.inference_mode():
        text_embeds = model.model.embed_tokens(input_ids)  # (1, L, H)
        point_feats = model.forward_point_cloud(pc_tensor, device, text_embeds.dtype).squeeze(0)  # (P, H)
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
