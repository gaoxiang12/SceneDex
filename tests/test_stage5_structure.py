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


def test_snap_walls_fuses_spatiallm_doors_and_windows() -> None:
    from scenedex.pipeline.stage5_structure import _snap_walls_orthogonal_manhattan

    raw_walls = [
        {"id": 0, "ax": 0.0, "ay": 0.0, "bx": 4.0, "by": 0.0, "height": 2.6},
        {"id": 1, "ax": 4.0, "ay": 0.0, "bx": 4.0, "by": 3.0, "height": 2.6},
        {"id": 2, "ax": 4.0, "ay": 3.0, "bx": 0.0, "by": 3.0, "height": 2.6},
        {"id": 3, "ax": 0.0, "ay": 3.0, "bx": 0.0, "by": 0.0, "height": 2.6},
    ]
    raw_doors = [{"id": 0, "wall_id": 1, "position": [4.0, 1.5, 1.0], "width": 1.0, "height": 2.0}]
    raw_windows = [{"id": 0, "wall_id": 2, "position": [2.0, 3.0, 1.3], "width": 1.6, "height": 1.4}]

    rng = np.random.default_rng(1)
    floor_pts = np.column_stack([rng.uniform(0.1, 3.9, 600), rng.uniform(0.1, 2.9, 600), np.zeros(600)])
    wall_pts = np.vstack(
        [
            np.column_stack([rng.uniform(0.1, 3.9, 400), np.zeros(400), rng.uniform(0.2, 2.4, 400)]),
            np.column_stack([np.full(400, 4.0), rng.uniform(0.1, 2.9, 400), rng.uniform(0.2, 2.4, 400)]),
            np.column_stack([rng.uniform(0.1, 3.9, 400), np.full(400, 3.0), rng.uniform(0.2, 2.4, 400)]),
            np.column_stack([np.zeros(400), rng.uniform(0.1, 2.9, 400), rng.uniform(0.2, 2.4, 400)]),
        ]
    )
    pts_m = np.vstack([floor_pts, wall_pts])
    cams = np.array([[2.0, 1.5], [1.5, 1.5], [2.5, 1.5], [2.0, 1.2], [2.0, 1.8], [1.8, 1.4]])

    walls, poly, z_f, z_c = _snap_walls_orthogonal_manhattan(
        raw_walls, pts_m, theta=0.0, cam_xy_m=cams, raw_doors=raw_doors, raw_windows=raw_windows
    )
    assert len(walls) == 4
    assert poly.area > 10.0
    assert any(w.opening_type == "door" for w in walls)
    assert any(w.opening_type == "window" for w in walls)


def test_outward_wall_extrusion_and_wall_art_proud_mounting(tmp_path) -> None:
    import trimesh
    from scenedex.pipeline.stage5_structure import (
        VerifiedWall,
        _build_wall_mesh_with_opening,
        _mount_wall_art_proud_of_walls,
    )
    from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile

    # Horizontal wall at y=0 with interior in +Y (inward_n_m = (0, 1))
    w = VerifiedWall(
        wall_id="wall_00",
        a_m=np.array([0.0, 0.0]),
        b_m=np.array([4.0, 0.0]),
        z_floor=0.0,
        z_ceil=2.5,
        thickness=0.10,
        support_pts=500,
        coverage=1.0,
        is_interior=True,
        inward_n_m=(0.0, 1.0),
    )
    parts = _build_wall_mesh_with_opening(w, theta=0.0)
    assert len(parts) == 1
    wall_mesh = parts[0][1]
    # Outward extrusion must keep inner surface at y <= 0.0 (never protruding into y > 0!)
    assert float(wall_mesh.vertices[:, 1].max()) <= 1e-6
    assert float(wall_mesh.vertices[:, 1].min()) <= -0.095

    # Poster initially buried slightly inside wall at y = -0.005..+0.009
    map_dir = tmp_path / "scene_map"
    (map_dir / "assets" / "objects").mkdir(parents=True)
    poster_mesh = trimesh.creation.box(extents=[0.4, 0.014, 0.3])
    poster_mesh.apply_translation([2.0, 0.002, 1.4])
    rel = "assets/objects/obj_001_poster.glb"
    poster_mesh.export(str(map_dir / rel))

    obj = ObjectInstance(
        instance_id="obj_001_poster",
        obb=OBB3D(center=(2.0, 0.002, 1.4), extent=(0.4, 0.014, 0.3)),
        profile=ObjectProfile(category="poster", fine_grained_name="Wall Poster"),
        mesh_path=rel,
    )
    n_adj = _mount_wall_art_proud_of_walls([obj], map_dir, [w], theta=0.0, proud_clearance_m=0.012)
    assert n_adj == 1
    reloaded = trimesh.load(str(map_dir / rel), force="mesh")
    assert float(reloaded.vertices[:, 1].min()) >= 0.0115
    assert obj.obb.center[1] > 0.018


def test_tilted_flat_plane_artifact_detected() -> None:
    import sys
    from pathlib import Path
    import trimesh

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from stage4_batch_gen_meshes import _has_flat_or_slab_artifact

    # 45°-tilted paper-thin square plane (like the Hunyuan3D potted_plant hallucination)
    slab = trimesh.creation.box(extents=[1.0, 1.0, 0.01])
    v, f = slab.vertices, slab.faces
    for _ in range(3):
        v, f = trimesh.remesh.subdivide(v, f)
    slab = trimesh.Trimesh(vertices=v, faces=f)
    rot = trimesh.transformations.rotation_matrix(math.radians(45.0), [1, 0, 0])
    slab.apply_transform(rot)

    bad, reason = _has_flat_or_slab_artifact(slab, category="potted plant")
    assert bad and "flat_plane" in reason

    # Same flat sheet is allowed for a wall poster
    bad_poster, _ = _has_flat_or_slab_artifact(slab, category="poster")
    assert not bad_poster

    # Volumetric 3D cylinder (real pot/plant) passes cleanly
    cyl = trimesh.creation.cylinder(radius=0.35, height=1.0, sections=64)
    bad_cyl, _ = _has_flat_or_slab_artifact(cyl, category="potted plant")
    assert not bad_cyl

    # Crossed-card X-billboard (2 orthogonal thin cards — classic Objaverse plant artifact) is caught
    card_a = trimesh.creation.box(extents=[1.0, 1.0, 0.015])
    card_b = trimesh.creation.box(extents=[0.015, 1.0, 1.0])
    x_cards = trimesh.util.concatenate([card_a, card_b])
    v_x, f_x = x_cards.vertices, x_cards.faces
    for _ in range(2):
        v_x, f_x = trimesh.remesh.subdivide(v_x, f_x)
    x_cards = trimesh.Trimesh(vertices=v_x, faces=f_x)
    bad_x, reason_x = _has_flat_or_slab_artifact(x_cards, category="potted plant")
    assert bad_x and "crossed_billboard" in reason_x

    # Solid 3D box has high top-2 plane fraction on 4 faces (~0.67) but high volume fill (~1.0), so it passes
    solid_box = trimesh.creation.box(extents=[0.8, 0.9, 0.7])
    v_b, f_b = solid_box.vertices, solid_box.faces
    for _ in range(3):
        v_b, f_b = trimesh.remesh.subdivide(v_b, f_b)
    solid_box = trimesh.Trimesh(vertices=v_b, faces=f_b)
    bad_box, _ = _has_flat_or_slab_artifact(solid_box, category="cabinet")
    assert not bad_box


def test_open_plan_floor_recovery_along_walked_trajectory() -> None:
    """When SpatialLM only closes an unvisited side booth while the walked corridor is open,
    Stage 5 must recover the full observed floor along the trajectory and keep supported walls."""
    from shapely.geometry import Point as ShpPoint
    from scenedex.pipeline.stage5_structure import _snap_walls_orthogonal_manhattan

    # Small closed booth at X in [7, 9], Y in [0, 2] (4 m²), plus open 10m corridor walls at Y=0 and Y=3
    raw_walls = [
        {"id": 0, "ax": 7.0, "ay": 0.0, "bx": 9.0, "by": 0.0, "height": 2.6},
        {"id": 1, "ax": 9.0, "ay": 0.0, "bx": 9.0, "by": 2.0, "height": 2.6},
        {"id": 2, "ax": 9.0, "ay": 2.0, "bx": 7.0, "by": 2.0, "height": 2.6},
        {"id": 3, "ax": 7.0, "ay": 2.0, "bx": 7.0, "by": 0.0, "height": 2.6},
        {"id": 4, "ax": -3.0, "ay": 3.0, "bx": 7.0, "by": 3.0, "height": 2.6},
        {"id": 5, "ax": -3.0, "ay": 0.0, "bx": 6.5, "by": 0.0, "height": 2.6},
    ]
    rng = np.random.default_rng(11)
    floor_pts = np.column_stack([rng.uniform(-2.8, 6.8, 3000), rng.uniform(0.1, 2.9, 3000), np.zeros(3000)])
    north_wall = np.column_stack([rng.uniform(-2.8, 6.8, 1200), np.full(1200, 3.0), rng.uniform(0.2, 2.4, 1200)])
    south_wall = np.column_stack([rng.uniform(-2.8, 6.4, 1200), np.zeros(1200), rng.uniform(0.2, 2.4, 1200)])
    pts_m = np.vstack([floor_pts, north_wall, south_wall])
    cams = np.column_stack([np.linspace(-2.5, 6.0, 30), np.full(30, 1.5)])

    walls, poly, _, _ = _snap_walls_orthogonal_manhattan(raw_walls, pts_m, theta=0.0, cam_xy_m=cams)
    assert poly.area > 22.0
    covered = sum(1 for p in cams if poly.buffer(0.2).contains(ShpPoint(float(p[0]), float(p[1]))))
    assert covered == len(cams)
    assert any(float(np.linalg.norm(w.b_m - w.a_m)) > 8.0 for w in walls)


def test_recover_missing_support_tables_3d_t_shaped_workstation(tmp_path) -> None:
    from shapely.geometry import box as shapely_box
    from scenedex.pipeline.stage5_structure import (
        manhattan_box_to_obb,
        recover_missing_support_tables_3d,
    )
    from scenedex.schema import ObjectInstance, ObjectProfile

    rng = np.random.default_rng(77)
    z_floor = 0.05
    z_top = 0.80

    # Synthetic room: floor + white T-shaped tabletop (north bar + central peninsula) + walls
    floor_pts = np.column_stack([rng.uniform(-2.0, 2.0, 800), rng.uniform(-1.5, 2.5, 800), np.full(800, z_floor)])
    north_bar = np.column_stack([rng.uniform(-1.6, 1.8, 3000), rng.uniform(1.4, 2.2, 3000), rng.normal(z_top, 0.01, 3000)])
    peninsula = np.column_stack([rng.uniform(-0.5, 0.9, 3000), rng.uniform(0.0, 1.4, 3000), rng.normal(z_top, 0.01, 3000)])
    north_wall = np.column_stack([rng.uniform(-2.0, 2.0, 1500), np.full(1500, 2.35), rng.uniform(0.1, 2.5, 1500)])

    pts_m = np.vstack([floor_pts, north_bar, peninsula, north_wall])
    cols_u8 = np.vstack(
        [
            np.full((len(floor_pts), 3), [130, 100, 70], dtype=np.uint8),
            np.full((len(north_bar) + len(peninsula), 3), [235, 235, 232], dtype=np.uint8),
            np.full((len(north_wall), 3), [210, 210, 210], dtype=np.uint8),
        ]
    )

    # Floating monitors/keyboards/laptops on the white T-shaped island + a chair beside the peninsula
    objs = [
        ObjectInstance(
            instance_id="obj_004_tv",
            obb=manhattan_box_to_obb(0.20, 0.55, 0.65, 1.15, z_top, z_top + 0.45, 0.0),
            profile=ObjectProfile(category="computer monitor", fine_grained_name="Monitor"),
        ),
        ObjectInstance(
            instance_id="obj_007_keyboard",
            obb=manhattan_box_to_obb(0.55, 0.80, 0.70, 1.10, z_top, z_top + 0.06, 0.0),
            profile=ObjectProfile(category="keyboard", fine_grained_name="Keyboard"),
        ),
        ObjectInstance(
            instance_id="obj_009_laptop",
            obb=manhattan_box_to_obb(-0.40, -0.05, 0.75, 1.15, z_top, z_top + 0.25, 0.0),
            profile=ObjectProfile(category="laptop", fine_grained_name="Laptop"),
        ),
        ObjectInstance(
            instance_id="obj_012_tv",
            obb=manhattan_box_to_obb(-1.30, -0.75, 1.70, 2.00, z_top, z_top + 0.45, 0.0),
            profile=ObjectProfile(category="monitor", fine_grained_name="Monitor 2"),
        ),
        ObjectInstance(
            instance_id="obj_013_chair",
            obb=manhattan_box_to_obb(-1.05, -0.55, 0.45, 1.00, z_floor, z_top + 0.12, 0.0),
            profile=ObjectProfile(category="chair", fine_grained_name="Chair"),
        ),
    ]
    poly = shapely_box(-2.0, -1.5, 2.0, 2.35)
    sp_bboxes = [
        {"id": 27, "class_name": "dining_table", "position": [0.20, 0.65, 0.42], "angle_z": 0.0, "scale": [1.40, 1.40, 0.75]}
    ]

    rec, _meta = recover_missing_support_tables_3d(
        existing_objects=objs,
        pts_m=pts_m,
        cols_u8=cols_u8,
        walls=[],
        interior_poly=poly,
        z_floor=z_floor,
        theta=0.0,
        assets_dir=tmp_path / "structures",
        spatiallm_bboxes=sp_bboxes,
    )
    assert len(rec) >= 1
    all_supported = set()
    for r in rec:
        assert r.profile.category in {"desk", "table"}
        all_supported.update((r.extra or {}).get("supported_object_ids") or [])
        # Grounded to floor and realistic desk height
        corners = r.obb.corners()
        assert abs(float(corners[:, 2].min()) - z_floor) < 0.02
        assert abs(float(corners[:, 2].max()) - z_top) < 0.05
    assert {"obj_004_tv", "obj_007_keyboard", "obj_009_laptop", "obj_012_tv"}.issubset(all_supported)





