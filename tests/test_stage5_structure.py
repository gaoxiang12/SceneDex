"""Unit tests for Stage 5 architectural structure, L-shape decomposition & pure-PyTorch Sonata shims."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from scenedex.pipeline.spatiallm_runner import (
    _TorchSparseConvTensor,
    _TorchSubMConv3d,
    _segment_csr_torch,
)
from scenedex.pipeline.stage5_structure import (
    _decompose_l_shape_manhattan,
    manhattan_box_to_obb,
    manhattan_to_world,
    world_to_manhattan,
)


def test_torch_submconv3d_matches_dense_conv3d() -> None:
    """Verify our pure-PyTorch SubMConv3d matches exact dense 3D cross-correlation at active voxels."""
    torch.manual_seed(0)
    grid = torch.zeros((1, 4, 5, 5, 5), dtype=torch.float32)
    coords_list = [
        [0, 1, 1, 1],
        [0, 1, 2, 1],
        [0, 2, 1, 1],
        [0, 2, 2, 2],
        [0, 3, 2, 2],
    ]
    feats = torch.randn((len(coords_list), 4), dtype=torch.float32)
    for i, (b, x, y, z) in enumerate(coords_list):
        grid[b, :, x, y, z] = feats[i]

    conv = _TorchSubMConv3d(4, 6, kernel_size=3, bias=True, indice_key="test_s0")
    st = _TorchSparseConvTensor(
        features=feats,
        indices=torch.tensor(coords_list, dtype=torch.int32),
        spatial_shape=[5, 5, 5],
        batch_size=1,
    )
    out_sparse = conv(st).features

    # Dense PyTorch Conv3d expects weight (C_out, C_in, kD, kH, kW)
    w_dense = conv.weight.permute(0, 4, 1, 2, 3).contiguous()
    out_dense_grid = F.conv3d(grid, w_dense, bias=conv.bias, padding=1)
    expected = torch.stack([out_dense_grid[b, :, x, y, z] for b, x, y, z in coords_list], dim=0)
    assert torch.allclose(out_sparse, expected, atol=1e-5)


def test_segment_csr_torch() -> None:
    src = torch.tensor([[1.0, 2.0], [3.0, 0.0], [5.0, 6.0], [1.0, 10.0]])
    indptr = torch.tensor([0, 2, 4])
    out_max = _segment_csr_torch(src, indptr, reduce="max")
    out_mean = _segment_csr_torch(src, indptr, reduce="mean")
    assert torch.allclose(out_max, torch.tensor([[3.0, 2.0], [5.0, 10.0]]))
    assert torch.allclose(out_mean, torch.tensor([[2.0, 1.0], [3.0, 8.0]]))


def test_manhattan_roundtrip_and_l_shape_decomposition() -> None:
    theta = math.radians(30.5)
    pts = np.array([[1.2, -3.4, 0.5], [-2.0, 4.1, -1.2]], dtype=np.float64)
    back = manhattan_to_world(world_to_manhattan(pts, theta), theta)
    assert np.allclose(pts, back, atol=1e-9)

    obb = manhattan_box_to_obb(-1.0, 1.0, 0.0, 0.5, -1.2, -0.4, theta)
    assert np.allclose(obb.extent_array(), [2.0, 0.5, 0.8], atol=1e-6)

    # Synthetic L-shaped kitchen upper cabinet (wing1 along X, wing2 along Y)
    rng = np.random.default_rng(7)
    wing1 = np.column_stack([rng.uniform(0.0, 1.8, 1500), rng.uniform(0.0, 0.35, 1500), rng.uniform(0.1, 0.8, 1500)])
    wing2 = np.column_stack([rng.uniform(0.0, 0.35, 1200), rng.uniform(0.35, 1.4, 1200), rng.uniform(0.1, 0.8, 1200)])
    l_pts = np.vstack([wing1, wing2])
    boxes = _decompose_l_shape_manhattan(l_pts)
    assert len(boxes) == 2
