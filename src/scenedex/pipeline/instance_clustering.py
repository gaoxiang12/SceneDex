"""Stage 2c: 2D-to-3D mask lifting, multi-view instance clustering, 3D OBB fitting, and 3D model export."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh

from scenedex.datasets.base import RGBDFrame
from scenedex.geometry.transforms import compute_sharpness, orthonormalize_rotation
from scenedex.pipeline.sam3_segmenter import Detection2D
from scenedex.schema import OBB3D, ObjectInstance, ObjectProfile

# Canonical semantic compatibility groups so viewpoint-induced synonym flips
# (e.g., sofa <-> armchair, mug <-> cup) merge cleanly without swallowing small objects.
LABEL_TO_GROUP: dict[str, str] = {
    "bed": "bed",
    "mattress": "bed",
    "sofa": "seating_sofa",
    "armchair": "seating_sofa",
    "chair": "seating_chair",
    "office chair": "seating_chair",
    "stool": "seating_chair",
    "bench": "seating_chair",
    "ottoman": "seating_chair",
    "dining table": "table",
    "coffee table": "table",
    "side table": "table",
    "table": "table",
    "desk": "table",
    "nightstand": "storage",
    "dresser": "storage",
    "wardrobe": "storage",
    "cabinet": "storage",
    "drawer": "storage",
    "shelf": "storage",
    "bookshelf": "storage",
    "tv": "screen",
    "monitor": "screen",
    "laptop": "laptop",
    "computer": "electronics",
    "keyboard": "electronics",
    "bathtub": "bathroom",
    "toilet": "bathroom",
    "robot": "robot",
    "robot dog": "robot",
    "quadruped robot": "robot",
    "vacuum robot": "robot",
    "oven": "kitchen_appliance_large",
    "stove": "kitchen_appliance_large",
    "dishwasher": "kitchen_appliance_large",
    "washer": "kitchen_appliance_large",
    "refrigerator": "refrigerator",
    "microwave": "microwave",
    "sink": "sink",
    "range hood": "range_hood",
    "cup": "drinkware",
    "mug": "drinkware",
    "drinking glass": "drinkware",
    "glass": "drinkware",
    "bottle": "bottle",
    "vase": "bottle",
    "bowl": "dishware",
    "plate": "dishware",
    "tray": "dishware",
    "pot": "cookware",
    "pan": "cookware",
    "kettle": "kettle",
    "coffee maker": "small_appliance",
    "toaster": "small_appliance",
    "printer": "electronics",
    "pillow": "soft_decor",
    "cushion": "soft_decor",
    "blanket": "soft_decor",
    "towel": "soft_decor",
    "box": "container",
    "basket": "container",
    "food container": "container",
    "tissue box": "container",
    "picture frame": "wall_art",
    "painting": "wall_art",
    "poster": "wall_art",
    "mirror": "wall_art",
    "radiator": "radiator",
    "curtain": "curtain",
    "jacket": "clothing",
    "dish rack": "dishware",
    "power strip": "electronics",
    "globe": "globe",
    "world globe": "globe",
    "teddy bear": "toy",
    "stuffed animal": "toy",
    "plush toy": "toy",
    "toy": "toy",
    "figurine": "toy",
}

# Support/container furniture groups vs small/attached objects that sit ON them:
# never cross-category merge a small/part group into a large support furniture group.
SUPPORT_FURNITURE_GROUPS: set[str] = {
    "seating_sofa",
    "seating_chair",
    "table",
    "storage",
    "refrigerator",
    "kitchen_appliance_large",
    "bed",
    "rug",
}
SMALL_OR_PART_GROUPS: set[str] = {
    "soft_decor",
    "drinkware",
    "bottle",
    "dishware",
    "cookware",
    "kettle",
    "small_appliance",
    "container",
    "book",
    "lamp",
    "potted plant",
    "electronics",
    "laptop",
    "speaker",
    "bag",
    "trash can",
    "clock",
    "paper towel",
    "globe",
    "toy",
}


def canonical_group(label: str) -> str:
    return LABEL_TO_GROUP.get(label.strip().lower(), label.strip().lower())


def slugify_label(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return slug or "object"


def voxel_downsample(
    points: np.ndarray,
    colors: np.ndarray,
    voxel_size: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized voxel grid downsampling averaging point positions and RGB colors."""
    if len(points) == 0:
        return points, colors
    coords = np.floor(points / float(voxel_size)).astype(np.int64)
    # Shift to non-negative for hashing via structured array
    min_c = coords.min(axis=0)
    shifted = coords - min_c
    dims = shifted.max(axis=0) + 1
    keys = (
        shifted[:, 0] * (int(dims[1]) * int(dims[2]))
        + shifted[:, 1] * int(dims[2])
        + shifted[:, 2]
    )
    uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_voxels = len(uniq_keys)

    pts_sum = np.zeros((n_voxels, 3), dtype=np.float64)
    col_sum = np.zeros((n_voxels, 3), dtype=np.float64)
    np.add.at(pts_sum, inv, points)
    np.add.at(col_sum, inv, colors.astype(np.float64))

    out_pts = pts_sum / counts[:, None]
    out_cols = np.clip(np.round(col_sum / counts[:, None]), 0, 255).astype(np.uint8)
    return out_pts, out_cols


def statistical_outlier_filter(
    points: np.ndarray,
    colors: np.ndarray,
    k: int = 12,
    std_ratio: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove sparse floating points using k-NN mean distance thresholding."""
    n = len(points)
    if n <= k + 2:
        return points, colors
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=k + 1)
    mean_d = dists[:, 1:].mean(axis=1)
    mu = float(np.mean(mean_d))
    sigma = float(np.std(mean_d))
    keep = mean_d <= (mu + std_ratio * sigma)
    if int(keep.sum()) < max(16, n // 4):
        return points, colors
    return points[keep], colors[keep]


def keep_largest_spatial_component(
    points: np.ndarray,
    colors: np.ndarray,
    radius: float = 0.08,
    min_ratio: float = 0.15,
    max_secondary_gap: float = 0.28,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the main 3D connected component plus sizable nearby occluded parts to drop background bleed."""
    n = len(points)
    if n < 30:
        return points, colors
    tree = cKDTree(points)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")
    if len(pairs) == 0:
        return points, colors
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    if n_comp <= 1:
        return points, colors
    counts = np.bincount(labels)
    best = int(np.argmax(counts))
    keep_mask = labels == best

    # Also retain sizable secondary components sitting close in 3D (e.g., tabletop halves split by
    # a monitor/laptop base or chair legs separated by thin foreground occlusion).
    if min_ratio > 0.0 and max_secondary_gap > 0.0:
        min_sec_cnt = max(20, int(round(float(min_ratio) * int(counts[best]))))
        main_tree = cKDTree(points[keep_mask])
        for cid in range(n_comp):
            if cid == best or int(counts[cid]) < min_sec_cnt:
                continue
            c_mask = labels == cid
            dists, _ = main_tree.query(points[c_mask], k=1)
            if float(np.min(dists)) <= max_secondary_gap:
                keep_mask |= c_mask

    if int(keep_mask.sum()) >= 20:
        return points[keep_mask], colors[keep_mask]
    return points, colors


def split_significant_spatial_components(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    radius: float = 0.08,
    min_points: int = 180,
    min_ratio: float = 0.15,
    merge_gap: float = 0.22,
    min_split_span_m: float = 0.45,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Decompose a large support-furniture cloud into coherent 3D components without dropping real wings.

    - Tiny distant debris is dropped.
    - Nearby components whose union remains compact (e.g. a single desk sliced in half by a laptop
      or monitor stand) are re-merged into one piece.
    - Distinct large pieces that bridged in an L/T shape (e.g. two pushed-together office desks
      whose combined 2D AABB would waste >35% empty space) are returned as separate clean clusters
      instead of silently deleting the smaller desk.
    """
    n = len(points)
    if n < 30:
        return [(points, colors)]
    tree = cKDTree(points)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")
    if len(pairs) == 0:
        return [(points, colors)]
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    if n_comp <= 1:
        return [(points, colors)]

    counts = np.bincount(labels)
    order = np.argsort(-counts)
    best_cnt = int(counts[order[0]])
    sig_thresh = max(int(min_points), int(round(float(min_ratio) * best_cnt)))

    # Seed groups with every sizable component (or just the largest if none pass sig_thresh)
    groups: list[list[int]] = [[int(order[0])]]
    for cid in order[1:]:
        cid_i = int(cid)
        if int(counts[cid_i]) < sig_thresh:
            continue
        c_pts = points[labels == cid_i]
        span_xy = float(np.max(c_pts[:, :2].max(axis=0) - c_pts[:, :2].min(axis=0)))
        if span_xy >= min_split_span_m:
            groups.append([cid_i])

    # Attach non-seed nearby fragments (e.g. occluded legs/strips) to their closest seed group
    seed_cids = {g[0] for g in groups}
    group_trees = [cKDTree(points[labels == g[0]]) for g in groups]
    for cid in order[1:]:
        cid_i = int(cid)
        if cid_i in seed_cids or int(counts[cid_i]) < 20:
            continue
        c_pts = points[labels == cid_i]
        best_gi, best_d = -1, merge_gap
        for gi, gt in enumerate(group_trees):
            d_min = float(np.min(gt.query(c_pts, k=1)[0]))
            if d_min <= best_d:
                best_d = d_min
                best_gi = gi
        if best_gi >= 0:
            groups[best_gi].append(cid_i)

    # Re-merge seed groups that are actually two close halves of ONE single rectangular piece
    if len(groups) > 1:
        merged_groups: list[list[int]] = []
        for g in groups:
            g_mask = np.isin(labels, g)
            g_pts = points[g_mask]
            g_lo, g_hi = g_pts[:, :2].min(axis=0), g_pts[:, :2].max(axis=0)
            g_area = max(0.02, float((g_hi[0] - g_lo[0]) * (g_hi[1] - g_lo[1])))
            g_z_med = float(np.median(g_pts[:, 2]))

            merged_into = -1
            for mi, mg in enumerate(merged_groups):
                m_pts = points[np.isin(labels, mg)]
                if abs(float(np.median(m_pts[:, 2])) - g_z_med) > 0.14:
                    continue
                d_min = float(np.min(cKDTree(m_pts).query(g_pts, k=1)[0]))
                if d_min > merge_gap:
                    continue
                m_lo, m_hi = m_pts[:, :2].min(axis=0), m_pts[:, :2].max(axis=0)
                m_area = max(0.02, float((m_hi[0] - m_lo[0]) * (m_hi[1] - m_lo[1])))
                u_lo = np.minimum(g_lo, m_lo)
                u_hi = np.maximum(g_hi, m_hi)
                u_area = float((u_hi[0] - u_lo[0]) * (u_hi[1] - u_lo[1]))
                if u_area <= 1.35 * (g_area + m_area):
                    merged_into = mi
                    break
            if merged_into >= 0:
                merged_groups[merged_into].extend(g)
            else:
                merged_groups.append(list(g))
        groups = merged_groups

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for g in groups:
        g_mask = np.isin(labels, g)
        if int(g_mask.sum()) >= 20:
            out.append((points[g_mask], colors[g_mask]))
    if not out:
        return [(points[labels == int(order[0])], colors[labels == int(order[0])])]
    out.sort(key=lambda pc: len(pc[0]), reverse=True)
    return out


@dataclass
class Observation3D:
    """A single-frame 2D SAM 3 detection lifted to 3D with DINOv3 visual embedding."""

    obs_id: int
    frame_idx: int
    frame_id: str
    label: str
    score: float
    xyxy: tuple[float, float, float, float]
    mask: np.ndarray  # (mh, mw) bool
    points_w: np.ndarray  # (N, 3) float64
    colors_rgb: np.ndarray  # (N, 3) uint8
    dino_feat: np.ndarray  # (D,) float32 L2-normalized
    camera_pos: np.ndarray  # (3,) float64
    sharpness: float
    alt_labels: list[tuple[str, float]] = field(default_factory=list)
    aabb_min: np.ndarray = field(init=False)
    aabb_max: np.ndarray = field(init=False)
    centroid: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.aabb_min = self.points_w.min(axis=0)
        self.aabb_max = self.points_w.max(axis=0)
        self.centroid = self.points_w.mean(axis=0)

    def __getstate__(self) -> dict[str, object]:
        """Compact bbox-cropped bit-packed mask serialization (~20-40x smaller .pkl for whole-floor scans)."""
        state = self.__dict__.copy()
        m = self.mask
        if isinstance(m, np.ndarray) and m.ndim == 2:
            mh, mw = m.shape
            ys, xs = np.nonzero(m)
            if len(ys) > 0:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                sub = np.ascontiguousarray(m[y0:y1, x0:x1], dtype=bool)
                packed = np.packbits(sub.ravel())
                state["mask"] = ("_packed_bbox_v1", mh, mw, y0, y1, x0, x1, packed)
            else:
                state["mask"] = ("_packed_empty_v1", mh, mw)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        raw_m = state.get("mask")
        if isinstance(raw_m, tuple) and raw_m and raw_m[0] == "_packed_bbox_v1":
            _, mh, mw, y0, y1, x0, x1, packed = raw_m
            full = np.zeros((mh, mw), dtype=bool)
            bh, bw = y1 - y0, x1 - x0
            bits = np.unpackbits(packed)[: bh * bw].reshape(bh, bw).astype(bool)
            full[y0:y1, x0:x1] = bits
            state["mask"] = full
        elif isinstance(raw_m, tuple) and raw_m and raw_m[0] == "_packed_empty_v1":
            _, mh, mw = raw_m
            state["mask"] = np.zeros((mh, mw), dtype=bool)
        self.__dict__.update(state)


def lift_detection_to_3d(
    obs_id: int,
    det: Detection2D,
    dino_feat: np.ndarray,
    frame: RGBDFrame,
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    sharpness: float,
    min_depth: float = 0.15,
    max_depth: float = 6.5,
    voxel_size: float = 0.018,
    min_points: int = 35,
) -> Observation3D | None:
    """Backproject a single 2D SAM 3 mask into a clean, outlier-filtered 3D world point cloud."""
    mh, mw = det.mask.shape[:2]
    h_d, w_d = depth_m.shape[:2]
    if (h_d, w_d) != (mh, mw):
        depth_work = cv2.resize(depth_m, (mw, mh), interpolation=cv2.INTER_NEAREST)
    else:
        depth_work = depth_m

    if rgb_u8.shape[:2] != (mh, mw):
        rgb_work = cv2.resize(rgb_u8, (mw, mh), interpolation=cv2.INTER_AREA)
    else:
        rgb_work = rgb_u8

    # Mild mask erosion to avoid mixed foreground/background depth edges
    mask_u8 = det.mask.astype(np.uint8)
    area_px = int(mask_u8.sum())
    if area_px >= 900:
        kernel = np.ones((5, 5), np.uint8)
        eroded = cv2.erode(mask_u8, kernel, iterations=1) > 0
    elif area_px >= 250:
        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(mask_u8, kernel, iterations=1) > 0
    else:
        eroded = det.mask
    if int(eroded.sum()) < 25:
        eroded = det.mask

    ys, xs = np.nonzero(eroded)
    ds = depth_work[ys, xs].astype(np.float64)
    valid = np.isfinite(ds) & (ds >= min_depth) & (ds <= max_depth)
    if int(valid.sum()) < min_points:
        return None
    ys, xs, ds = ys[valid], xs[valid], ds[valid]

    # IQR depth trimming to strip wall/floor points leaking through mask gaps
    q25, q50, q75 = np.percentile(ds, [25, 50, 75])
    iqr = max(q75 - q25, 0.04)
    lo_d = max(min_depth, q25 - 1.5 * iqr - 0.08)
    hi_d = min(max_depth, q75 + 1.5 * iqr + 0.08)
    in_depth = (ds >= lo_d) & (ds <= hi_d)
    if int(in_depth.sum()) >= min_points:
        ys, xs, ds = ys[in_depth], xs[in_depth], ds[in_depth]

    intr = frame.intrinsics.scale_to(mw, mh)
    x_cam = (xs.astype(np.float64) - intr.cx) * ds / intr.fx
    y_cam = (ys.astype(np.float64) - intr.cy) * ds / intr.fy
    pts_cam = np.stack([x_cam, y_cam, ds], axis=-1)

    rot = frame.pose_c2w[:3, :3]
    trans = frame.pose_c2w[:3, 3]
    pts_w = pts_cam @ rot.T + trans[None, :]
    cols = rgb_work[ys, xs]

    pts_w, cols = voxel_downsample(pts_w, cols, voxel_size=voxel_size)
    if len(pts_w) < min_points:
        return None

    is_support = canonical_group(det.label) in SUPPORT_FURNITURE_GROUPS
    pts_w, cols = keep_largest_spatial_component(
        pts_w,
        cols,
        radius=0.09,
        min_ratio=0.12 if is_support else 0.15,
        max_secondary_gap=0.35 if is_support else 0.25,
    )
    if len(pts_w) < min_points:
        return None

    return Observation3D(
        obs_id=obs_id,
        frame_idx=det.frame_idx,
        frame_id=det.frame_id,
        label=det.label,
        score=det.score,
        xyxy=det.xyxy,
        mask=det.mask,
        points_w=pts_w,
        colors_rgb=cols,
        dino_feat=dino_feat,
        camera_pos=trans.copy(),
        sharpness=sharpness,
        alt_labels=list(det.alt_labels),
    )


@dataclass
class ObjectCluster:
    """A 3D object instance aggregated across multiple camera viewpoints."""

    cluster_id: int
    observations: list[Observation3D] = field(default_factory=list)
    points_w: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    colors_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.uint8))
    dino_feat_sum: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    label_scores: dict[str, float] = field(default_factory=dict)
    label_counts: dict[str, int] = field(default_factory=dict)
    aabb_min: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    aabb_max: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    _kdtree: cKDTree | None = field(default=None, repr=False)

    def add_observation(self, obs: Observation3D, voxel_size: float = 0.018) -> None:
        self.observations.append(obs)
        if len(self.points_w) == 0:
            self.points_w = obs.points_w.copy()
            self.colors_rgb = obs.colors_rgb.copy()
            self.dino_feat_sum = obs.dino_feat.astype(np.float64) * max(obs.score, 0.1)
        else:
            merged_pts = np.concatenate([self.points_w, obs.points_w], axis=0)
            merged_col = np.concatenate([self.colors_rgb, obs.colors_rgb], axis=0)
            self.points_w, self.colors_rgb = voxel_downsample(
                merged_pts, merged_col, voxel_size=voxel_size
            )
            self.dino_feat_sum = self.dino_feat_sum + obs.dino_feat.astype(np.float64) * max(
                obs.score, 0.1
            )

        # Weight label score by confidence * sqrt(spatial_points) so full-object masks
        # are not drowned out by repeated smaller part detections.
        vote_w = obs.score * float(np.sqrt(max(len(obs.points_w), 1)))
        self.label_scores[obs.label] = self.label_scores.get(obs.label, 0.0) + vote_w
        self.label_counts[obs.label] = self.label_counts.get(obs.label, 0) + 1
        for alt_lbl, alt_sc in obs.alt_labels:
            self.label_scores[alt_lbl] = self.label_scores.get(alt_lbl, 0.0) + 0.35 * alt_sc * float(
                np.sqrt(max(len(obs.points_w), 1))
            )

        self.aabb_min = self.points_w.min(axis=0)
        self.aabb_max = self.points_w.max(axis=0)
        self._kdtree = None

    def merge_from(self, other: "ObjectCluster", voxel_size: float = 0.018) -> None:
        self.observations.extend(other.observations)
        merged_pts = np.concatenate([self.points_w, other.points_w], axis=0)
        merged_col = np.concatenate([self.colors_rgb, other.colors_rgb], axis=0)
        self.points_w, self.colors_rgb = voxel_downsample(
            merged_pts, merged_col, voxel_size=voxel_size
        )
        self.dino_feat_sum = self.dino_feat_sum + other.dino_feat_sum
        for lbl, sc in other.label_scores.items():
            self.label_scores[lbl] = self.label_scores.get(lbl, 0.0) + sc
        for lbl, cnt in other.label_counts.items():
            self.label_counts[lbl] = self.label_counts.get(lbl, 0) + cnt
        self.aabb_min = self.points_w.min(axis=0)
        self.aabb_max = self.points_w.max(axis=0)
        self._kdtree = None

    def mean_dino_feat(self) -> np.ndarray:
        norm = float(np.linalg.norm(self.dino_feat_sum))
        if norm < 1e-8:
            return np.zeros_like(self.dino_feat_sum, dtype=np.float32)
        return (self.dino_feat_sum / norm).astype(np.float32)

    def primary_label(self) -> str:
        if not self.label_scores:
            return "object"
        return max(self.label_scores.items(), key=lambda x: x[1])[0]

    def primary_group(self) -> str:
        return canonical_group(self.primary_label())

    def distinct_frames(self) -> set[int]:
        return {o.frame_idx for o in self.observations}

    def kdtree(self) -> cKDTree:
        if self._kdtree is None:
            self._kdtree = cKDTree(self.points_w)
        return self._kdtree


def _aabb_overlaps(
    min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray, pad: float
) -> bool:
    return bool(
        np.all(min_a <= max_b + pad) and np.all(min_b <= max_a + pad)
    )


def _compute_pair_affinity(
    pts_a: np.ndarray,
    tree_a: cKDTree,
    feat_a: np.ndarray,
    label_a: str,
    pts_b: np.ndarray,
    tree_b: cKDTree,
    feat_b: np.ndarray,
    label_b: str,
    geo_radius: float = 0.06,
) -> tuple[bool, float]:
    """Return `(should_merge, affinity_score)` combining 3D geometric overlap, DINOv3, and semantics."""
    # Subsample very dense clusters when checking affinity for speed
    qa = pts_a if len(pts_a) <= 1500 else pts_a[np.linspace(0, len(pts_a) - 1, 1500, dtype=int)]
    qb = pts_b if len(pts_b) <= 1500 else pts_b[np.linspace(0, len(pts_b) - 1, 1500, dtype=int)]

    d_a2b, _ = tree_b.query(qa, k=1)
    d_b2a, _ = tree_a.query(qb, k=1)
    frac_a = float(np.mean(d_a2b <= geo_radius))
    frac_b = float(np.mean(d_b2a <= geo_radius))

    overlap_sym = 0.5 * (frac_a + frac_b)
    overlap_max = max(frac_a, frac_b)
    if overlap_max < 0.22:
        return False, 0.0

    vis_sim = float(np.dot(feat_a, feat_b))
    size_ratio = min(len(pts_a), len(pts_b)) / float(max(len(pts_a), len(pts_b), 1))

    same_label = label_a.strip().lower() == label_b.strip().lower()
    group_a = canonical_group(label_a)
    group_b = canonical_group(label_b)
    same_group = group_a == group_b

    # Never merge a small/attached object (e.g. cushion, pillow, bottle, book, lamp)
    # into a large support furniture item (e.g. sofa, table, cabinet).
    if not same_group and (
        (group_a in SUPPORT_FURNITURE_GROUPS and group_b in SMALL_OR_PART_GROUPS)
        or (group_b in SUPPORT_FURNITURE_GROUPS and group_a in SMALL_OR_PART_GROUPS)
    ):
        return False, 0.0

    if same_label or same_group:
        # Clear symmetric geometric overlap of same semantic category
        if overlap_sym >= 0.24 and vis_sim >= 0.30:
            return True, 0.60 * overlap_sym + 0.40 * vis_sim
        # Partial viewpoint overlap (e.g. one view saw corner of sofa/cabinet, another saw whole)
        if overlap_max >= 0.42 and vis_sim >= 0.46 and size_ratio >= 0.10:
            return True, 0.50 * overlap_max + 0.50 * vis_sim
        # High geometric containment with strong visual confirmation
        if overlap_max >= 0.65 and vis_sim >= 0.35 and size_ratio >= 0.08:
            return True, 0.65 * overlap_max + 0.35 * vis_sim
        return False, 0.0

    # Cross-category merge: require BOTH strong symmetric 3D overlap AND strong DINOv3 visual similarity
    # AND comparable physical size (prevents tabletop bottles/pillows merging into tables/sofas!).
    if overlap_sym >= 0.48 and vis_sim >= 0.55 and size_ratio >= 0.25:
        return True, 0.55 * overlap_sym + 0.45 * vis_sim
    if overlap_sym >= 0.68 and vis_sim >= 0.42 and size_ratio >= 0.35:
        return True, 0.65 * overlap_sym + 0.35 * vis_sim
    return False, 0.0


def _filter_by_multiview_voxel_hits(
    cluster: ObjectCluster,
    voxel_size: float = 0.025,
    min_keep_points: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep 3D points whose coarse voxels are corroborated by multiple distinct camera views."""
    n_views = len(cluster.distinct_frames())
    pts = cluster.points_w
    cols = cluster.colors_rgb
    if n_views < 4 or len(pts) < min_keep_points:
        return pts, cols

    min_c = np.floor(pts.min(axis=0) / voxel_size).astype(np.int64) - 2
    max_c = np.floor(pts.max(axis=0) / voxel_size).astype(np.int64) + 2
    dims = np.maximum(max_c - min_c + 1, 1)
    sy = int(dims[1]) * int(dims[2])
    sz = int(dims[2])

    def _keys(p: np.ndarray) -> np.ndarray:
        c = np.floor(p / voxel_size).astype(np.int64) - min_c
        c = np.clip(c, 0, dims - 1)
        return c[:, 0] * sy + c[:, 1] * sz + c[:, 2]

    # Count distinct frame hits per voxel
    frame_voxels: dict[int, set[int]] = defaultdict(set)
    for obs in cluster.observations:
        for k in np.unique(_keys(obs.points_w)).tolist():
            frame_voxels[obs.frame_idx].add(k)

    hit_counts: Counter[int] = Counter()
    for vset in frame_voxels.values():
        hit_counts.update(vset)

    pt_keys = _keys(pts)
    pt_hits = np.array([hit_counts.get(int(k), 0) for k in pt_keys], dtype=np.int32)

    # Require >=3 hits when many views exist (if enough points survive), else >=2 hits
    target_hits = 3 if n_views >= 10 else 2
    for req in (target_hits, 2):
        keep = pt_hits >= req
        if int(keep.sum()) >= max(min_keep_points, int(0.28 * len(pts))):
            return pts[keep], cols[keep]
    return pts, cols


def _carve_by_multiview_2d_masks(
    pts_w: np.ndarray,
    cols_rgb: np.ndarray,
    cluster: ObjectCluster,
    frames_by_idx: dict[int, RGBDFrame],
    depth_cache: dict[int, np.ndarray | None],
    consistency_thresh: float = 0.55,
    max_eval_views: int = 12,
    min_keep_points: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Occlusion-aware Multi-View Visual Hull carving.

    Projects every 3D candidate point back into the cluster's observing keyframes and
    discards points that consistently land OUTSIDE the SAM 3 2D mask (e.g., floor
    points pierced through a transparent glass coffee table or background wall bleed).
    """
    if len(pts_w) < min_keep_points:
        return pts_w, cols_rgb

    # Build one union binary mask per distinct observing frame
    masks_by_frame: dict[int, np.ndarray] = {}
    for obs in cluster.observations:
        if obs.frame_idx not in frames_by_idx:
            continue
        prev = masks_by_frame.get(obs.frame_idx)
        masks_by_frame[obs.frame_idx] = obs.mask.copy() if prev is None else np.logical_or(prev, obs.mask)

    frame_ids = sorted(masks_by_frame.keys())
    if len(frame_ids) < 2:
        return pts_w, cols_rgb

    if len(frame_ids) > max_eval_views:
        pick = np.linspace(0, len(frame_ids) - 1, max_eval_views, dtype=int)
        frame_ids = [frame_ids[i] for i in pick]

    n_pts = len(pts_w)
    in_fov_cnt = np.zeros(n_pts, dtype=np.int32)
    in_mask_cnt = np.zeros(n_pts, dtype=np.int32)
    dilate_kernel = np.ones((7, 7), np.uint8)

    for fidx in frame_ids:
        frame = frames_by_idx[fidx]
        mask = masks_by_frame[fidx]
        mh, mw = mask.shape[:2]
        dilated = cv2.dilate(mask.astype(np.uint8), dilate_kernel, iterations=1) > 0

        pose_w2c = np.linalg.inv(frame.pose_c2w)
        pts_cam = pts_w @ pose_w2c[:3, :3].T + pose_w2c[:3, 3][None, :]
        zs = pts_cam[:, 2]
        in_front = zs > 0.12
        if not np.any(in_front):
            continue

        intr = frame.intrinsics.scale_to(mw, mh)
        u = np.rint(intr.fx * (pts_cam[:, 0] / np.where(in_front, zs, 1.0)) + intr.cx).astype(np.int32)
        v = np.rint(intr.fy * (pts_cam[:, 1] / np.where(in_front, zs, 1.0)) + intr.cy).astype(np.int32)
        in_img = in_front & (u >= 0) & (u < mw) & (v >= 0) & (v < mh)
        if not np.any(in_img):
            continue

        # Exclude points occluded by an unrelated closer foreground object in this view
        if fidx not in depth_cache:
            d_raw = frame.load_depth_m(match_rgb_size=False, min_confidence=1)
            if d_raw is not None and d_raw.shape[:2] != (mh, mw):
                d_raw = cv2.resize(d_raw, (mw, mh), interpolation=cv2.INTER_NEAREST)
            depth_cache[fidx] = d_raw
        d_map = depth_cache[fidx]

        idx_in = np.nonzero(in_img)[0]
        if d_map is not None:
            d_obs = d_map[v[idx_in], u[idx_in]]
            # Point is visible (not occluded behind a closer foreground surface)
            unocc = (d_obs <= 0.05) | (zs[idx_in] <= d_obs + 0.18)
            idx_vis = idx_in[unocc]
        else:
            idx_vis = idx_in

        if len(idx_vis) == 0:
            continue
        in_fov_cnt[idx_vis] += 1
        hits_mask = dilated[v[idx_vis], u[idx_vis]]
        in_mask_cnt[idx_vis[hits_mask]] += 1

    # Carve points observed unoccluded in >=2 views that mostly fall OUTSIDE the 2D mask
    eval_mask = in_fov_cnt >= 2
    if not np.any(eval_mask):
        return pts_w, cols_rgb

    ratio = np.where(eval_mask, in_mask_cnt / np.maximum(in_fov_cnt, 1), 1.0)
    for thresh in (consistency_thresh, 0.42):
        keep = (~eval_mask) | (ratio >= thresh)
        if int(keep.sum()) >= min_keep_points:
            return pts_w[keep], cols_rgb[keep]
    return pts_w, cols_rgb


def cluster_observations_3d(
    observations: list[Observation3D],
    voxel_size: float = 0.018,
    geo_radius: float = 0.065,
    min_views: int = 2,
    min_points: int = 80,
    single_view_min_score: float = 0.72,
    single_view_min_points: int = 180,
    frames_by_idx: dict[int, RGBDFrame] | None = None,
) -> list[ObjectCluster]:
    """Cluster multi-view 3D observations into unique 3D object instances."""
    clusters: list[ObjectCluster] = []
    next_id = 0

    # Pass 1: Incremental frame-ordered association with vectorized AABB pre-filtering
    cap = 256
    cl_mins = np.empty((cap, 3), dtype=np.float64)
    cl_maxs = np.empty((cap, 3), dtype=np.float64)
    pad = geo_radius + 0.04

    for obs in sorted(observations, key=lambda o: (o.frame_idx, -o.score)):
        obs_tree = cKDTree(obs.points_w)
        best_cluster: ObjectCluster | None = None
        best_cl_idx = -1
        best_aff = 0.0

        n_cl = len(clusters)
        if n_cl > 0:
            hit_mask = (
                np.all(obs.aabb_min[None, :] <= cl_maxs[:n_cl] + pad, axis=1)
                & np.all(cl_mins[:n_cl] <= obs.aabb_max[None, :] + pad, axis=1)
            )
            cand_indices = np.nonzero(hit_mask)[0]
        else:
            cand_indices = np.empty(0, dtype=np.int64)

        for ci in cand_indices:
            cl = clusters[int(ci)]
            should_merge, aff = _compute_pair_affinity(
                obs.points_w,
                obs_tree,
                obs.dino_feat,
                obs.label,
                cl.points_w,
                cl.kdtree(),
                cl.mean_dino_feat(),
                cl.primary_label(),
                geo_radius=geo_radius,
            )
            if should_merge and aff > best_aff:
                best_aff = aff
                best_cluster = cl
                best_cl_idx = int(ci)

        if best_cluster is not None:
            best_cluster.add_observation(obs, voxel_size=voxel_size)
            cl_mins[best_cl_idx] = best_cluster.aabb_min
            cl_maxs[best_cl_idx] = best_cluster.aabb_max
        else:
            cl = ObjectCluster(cluster_id=next_id)
            next_id += 1
            cl.add_observation(obs, voxel_size=voxel_size)
            if n_cl >= cap:
                cap *= 2
                cl_mins = np.resize(cl_mins, (cap, 3))
                cl_maxs = np.resize(cl_maxs, (cap, 3))
            cl_mins[n_cl] = cl.aabb_min
            cl_maxs[n_cl] = cl.aabb_max
            clusters.append(cl)

    # Pass 2: Global post-merge with vectorized AABB candidate filtering
    for _ in range(3):
        merged_any = False
        clusters.sort(key=lambda c: len(c.points_w), reverse=True)
        n_c = len(clusters)
        if n_c <= 1:
            break
        alive = np.ones(n_c, dtype=bool)
        c_mins = np.array([c.aabb_min for c in clusters], dtype=np.float64)
        c_maxs = np.array([c.aabb_max for c in clusters], dtype=np.float64)
        for i in range(n_c):
            if not alive[i]:
                continue
            ci = clusters[i]
            if i + 1 >= n_c:
                break
            rem_alive = alive[i + 1 :]
            ov_mask = (
                rem_alive
                & np.all(ci.aabb_min[None, :] <= c_maxs[i + 1 :] + pad, axis=1)
                & np.all(c_mins[i + 1 :] <= ci.aabb_max[None, :] + pad, axis=1)
            )
            for rel_j in np.nonzero(ov_mask)[0]:
                j = i + 1 + int(rel_j)
                if not alive[j]:
                    continue
                cj = clusters[j]
                should_merge, _ = _compute_pair_affinity(
                    ci.points_w,
                    ci.kdtree(),
                    ci.mean_dino_feat(),
                    ci.primary_label(),
                    cj.points_w,
                    cj.kdtree(),
                    cj.mean_dino_feat(),
                    cj.primary_label(),
                    geo_radius=geo_radius,
                )
                if should_merge:
                    ci.merge_from(cj, voxel_size=voxel_size)
                    c_mins[i] = ci.aabb_min
                    c_maxs[i] = ci.aabb_max
                    alive[j] = False
                    merged_any = True
        clusters = [c for c, ok in zip(clusters, alive.tolist()) if ok]
        if not merged_any:
            break

    # Final filtering & per-cluster geometric purification:
    # 1) Multi-view voxel hit-count filter
    # 2) Occlusion-aware multi-view 2D mask Visual Hull carving (removes glass pierce & wall bleed)
    # 3) Statistical outlier removal + largest 3D connected component
    depth_cache: dict[int, np.ndarray | None] = {}
    final_clusters: list[ObjectCluster] = []
    for cl in clusters:
        n_views = len(cl.distinct_frames())
        max_sc = max((o.score for o in cl.observations), default=0.0)
        if n_views < min_views:
            if not (max_sc >= single_view_min_score and len(cl.points_w) >= single_view_min_points):
                continue

        clean_pts, clean_cols = _filter_by_multiview_voxel_hits(cl, voxel_size=0.025)
        if frames_by_idx is not None and n_views >= 2:
            clean_pts, clean_cols = _carve_by_multiview_2d_masks(
                clean_pts,
                clean_cols,
                cl,
                frames_by_idx=frames_by_idx,
                depth_cache=depth_cache,
                consistency_thresh=0.55,
            )
        clean_pts, clean_cols = statistical_outlier_filter(clean_pts, clean_cols, k=12, std_ratio=1.85)
        # Adaptive spatial radius: tight (8cm) on dense RGB-D, wider (up to 16cm) on sparser distant clouds
        if len(clean_pts) >= 20:
            nn_d, _ = cKDTree(clean_pts).query(clean_pts, k=2)
            adapt_r = float(np.clip(np.median(nn_d[:, 1]) * 3.0, 0.08, 0.16))
        else:
            adapt_r = 0.10

        is_support_cl = cl.primary_group() in SUPPORT_FURNITURE_GROUPS
        if is_support_cl:
            components = split_significant_spatial_components(
                clean_pts,
                clean_cols,
                radius=max(adapt_r, 0.11),
                min_points=min_points,
                min_ratio=0.15,
                merge_gap=0.22,
                min_split_span_m=0.45,
            )
        else:
            c_pts, c_cols = keep_largest_spatial_component(
                clean_pts, clean_cols, radius=adapt_r, min_ratio=0.15, max_secondary_gap=0.24
            )
            components = [(c_pts, c_cols)]

        if len(components) == 1:
            comp_pts, comp_cols = components[0]
            if len(comp_pts) < min_points:
                continue
            cl.points_w = comp_pts
            cl.colors_rgb = comp_cols
            cl.aabb_min = comp_pts.min(axis=0)
            cl.aabb_max = comp_pts.max(axis=0)
            cl._kdtree = None
            final_clusters.append(cl)
        else:
            # Assign each component its matching subset of observations so bridged multi-desk
            # islands split into clean separate instances instead of dropping the smaller table!
            match_r = max(geo_radius + 0.05, adapt_r + 0.04)
            for comp_idx, (comp_pts, comp_cols) in enumerate(components):
                if len(comp_pts) < min_points:
                    continue
                comp_tree = cKDTree(comp_pts)
                c_min = comp_pts.min(axis=0)
                c_max = comp_pts.max(axis=0)
                matched_obs: list[Observation3D] = []
                for ob in cl.observations:
                    if not _aabb_overlaps(ob.aabb_min, ob.aabb_max, c_min, c_max, match_r):
                        continue
                    ob_pts = ob.points_w
                    if len(ob_pts) > 800:
                        ob_pts = ob_pts[np.linspace(0, len(ob_pts) - 1, 800, dtype=int)]
                    d_ob, _ = comp_tree.query(ob_pts, k=1)
                    hit_n = int(np.sum(d_ob <= match_r))
                    if hit_n >= 20 or (len(ob_pts) > 0 and (hit_n / float(len(ob_pts))) >= 0.12):
                        matched_obs.append(ob)
                if not matched_obs:
                    if comp_idx == 0:
                        matched_obs = list(cl.observations)
                    else:
                        continue
                sub_views = len({o.frame_idx for o in matched_obs})
                sub_max_sc = max((o.score for o in matched_obs), default=0.0)
                if sub_views < min_views and not (
                    sub_max_sc >= single_view_min_score and len(comp_pts) >= single_view_min_points
                ):
                    continue
                sub_cl = ObjectCluster(cluster_id=cl.cluster_id if comp_idx == 0 else next_id)
                if comp_idx > 0:
                    next_id += 1
                sub_cl.observations = matched_obs
                sub_cl.points_w = comp_pts
                sub_cl.colors_rgb = comp_cols
                sub_cl.dino_feat_sum = np.zeros_like(cl.dino_feat_sum, dtype=np.float64)
                for ob in matched_obs:
                    sub_cl.dino_feat_sum = sub_cl.dino_feat_sum + ob.dino_feat.astype(np.float64) * max(ob.score, 0.1)
                    vote_w = ob.score * float(np.sqrt(max(len(ob.points_w), 1)))
                    sub_cl.label_scores[ob.label] = sub_cl.label_scores.get(ob.label, 0.0) + vote_w
                    sub_cl.label_counts[ob.label] = sub_cl.label_counts.get(ob.label, 0) + 1
                    for alt_lbl, alt_sc in ob.alt_labels:
                        sub_cl.label_scores[alt_lbl] = (
                            sub_cl.label_scores.get(alt_lbl, 0.0)
                            + 0.35 * alt_sc * float(np.sqrt(max(len(ob.points_w), 1)))
                        )
                sub_cl.aabb_min = c_min
                sub_cl.aabb_max = c_max
                sub_cl._kdtree = None
                final_clusters.append(sub_cl)

    # Deterministic ordering: most observed views & points first
    final_clusters.sort(key=lambda c: (len(c.distinct_frames()), len(c.points_w)), reverse=True)
    return final_clusters


def fit_gravity_aligned_obb(points_w: np.ndarray) -> OBB3D:
    """Fit a tight, outlier-robust gravity-aligned (world +Z up) 3D oriented bounding box.

    Searches yaw in [0, 90) degrees minimizing the robust local-axis quantile box area
    so sparse boundary tails cannot inflate the fitted 3D box dimensions.
    """
    pts = np.asarray(points_w, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return OBB3D(center=(0.0, 0.0, 0.0), extent=(0.05, 0.05, 0.05))

    # Quantile trim percentage adapts gently to point count (tighter for dense noisy clusters)
    q_xy = 3.0 if n >= 300 else (2.0 if n >= 100 else 1.0)
    q_z = 2.0 if n >= 200 else 1.0

    xy = pts[:, :2]
    xy_center = xy.mean(axis=0)
    xy_rel = xy - xy_center[None, :]

    # Subsample up to 2000 points for blazing-fast 1-degree orientation search
    if n > 2000:
        idx = np.linspace(0, n - 1, 2000, dtype=int)
        xy_search = xy_rel[idx]
    else:
        xy_search = xy_rel

    angles = np.radians(np.arange(0, 90, 1, dtype=np.float64))
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Project onto candidate rotated axes: (90, M)
    u_all = cos_a[:, None] * xy_search[None, :, 0] + sin_a[:, None] * xy_search[None, :, 1]
    v_all = -sin_a[:, None] * xy_search[None, :, 0] + cos_a[:, None] * xy_search[None, :, 1]

    u_lo, u_hi = np.percentile(u_all, [q_xy, 100.0 - q_xy], axis=1)
    v_lo, v_hi = np.percentile(v_all, [q_xy, 100.0 - q_xy], axis=1)
    areas = (u_hi - u_lo) * (v_hi - v_lo)
    best_idx = int(np.argmin(areas))
    theta = float(angles[best_idx])

    # Evaluate exact local bounds on full point set at best_theta
    c, s = float(np.cos(theta)), float(np.sin(theta))
    u_full = c * xy_rel[:, 0] + s * xy_rel[:, 1]
    v_full = -s * xy_rel[:, 0] + c * xy_rel[:, 1]
    u0, u1 = [float(x) for x in np.percentile(u_full, [q_xy, 100.0 - q_xy])]
    v0, v1 = [float(x) for x in np.percentile(v_full, [q_xy, 100.0 - q_xy])]

    du = max(u1 - u0, 0.03)
    dv = max(v1 - v0, 0.03)
    u_mid = 0.5 * (u0 + u1)
    v_mid = 0.5 * (v0 + v1)

    # World XY center of the trimmed local box
    cx = float(xy_center[0] + c * u_mid - s * v_mid)
    cy = float(xy_center[1] + s * u_mid + c * v_mid)

    # Orient local X along the longer horizontal edge (dx >= dy)
    if du < dv:
        dx, dy = dv, du
        theta = theta + np.pi / 2.0
        c, s = float(np.cos(theta)), float(np.sin(theta))
    else:
        dx, dy = du, dv

    z_min, z_max = [float(x) for x in np.percentile(pts[:, 2], [q_z, 100.0 - q_z])]
    cz = 0.5 * (z_min + z_max)
    dz = max(z_max - z_min, 0.03)

    rot = orthonormalize_rotation(
        np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    return OBB3D(
        center=(cx, cy, cz),
        extent=(dx, dy, dz),
        rotation=rot.tolist(),
        yaw_rad=yaw,
    )


def _extract_object_submesh(
    points_w: np.ndarray,
    colors_rgb: np.ndarray,
    scene_mesh: trimesh.Trimesh | None,
    scene_vert_tree: cKDTree | None,
    match_radius: float = 0.045,
) -> trimesh.Trimesh | None:
    """Extract a clean colored 3D mesh for an object instance.

    Prefers slicing high-resolution surface triangles from the fused global scene mesh
    (zero Poisson bloating); falls back to a clean voxelized / convex surface mesh
    from the multi-view point cloud for small tabletop objects missing from the coarse scene mesh.
    """
    if scene_mesh is not None and scene_vert_tree is not None and len(scene_mesh.faces) > 0:
        # Query which scene mesh vertices lie near this object's fused point cloud
        obj_tree = cKDTree(points_w)
        # First narrow down scene vertices inside padded AABB for speed
        aabb_min = points_w.min(axis=0) - match_radius
        aabb_max = points_w.max(axis=0) + match_radius
        verts = np.asarray(scene_mesh.vertices, dtype=np.float64)
        in_box = np.all((verts >= aabb_min) & (verts <= aabb_max), axis=1)
        cand_v_idx = np.nonzero(in_box)[0]

        if len(cand_v_idx) >= 20:
            dists, nn_idx = obj_tree.query(verts[cand_v_idx], k=1)
            hit_mask = np.zeros(len(verts), dtype=bool)
            hit_verts = cand_v_idx[dists <= match_radius]
            hit_mask[hit_verts] = True

            faces = np.asarray(scene_mesh.faces)
            face_keep = hit_mask[faces].all(axis=1)
            n_faces = int(face_keep.sum())
            if n_faces >= 20:
                sub = scene_mesh.submesh([np.nonzero(face_keep)[0]], append=True)
                if isinstance(sub, trimesh.Trimesh) and len(sub.faces) >= 20:
                    # Keep significant connected components (drops stray wall specks)
                    parts = sub.split(only_watertight=False)
                    if len(parts) > 1:
                        parts.sort(key=lambda m: len(m.faces), reverse=True)
                        max_f = len(parts[0].faces)
                        kept_parts = [p for p in parts if len(p.faces) >= max(20, int(0.15 * max_f))]
                        if kept_parts:
                            sub = trimesh.util.concatenate(kept_parts)
                    if len(sub.faces) >= 12:
                        # Color vertices directly from our high-res multi-view RGB point cloud
                        sv = np.asarray(sub.vertices, dtype=np.float64)
                        _, c_idx = obj_tree.query(sv, k=1)
                        rgba = np.full((len(sv), 4), 255, dtype=np.uint8)
                        rgba[:, :3] = colors_rgb[c_idx]
                        sub.visual.vertex_colors = rgba
                        return sub

    # Fallback: build a clean colored voxelized surface mesh from the multi-view point cloud
    if len(points_w) < 20:
        return None
    try:
        span = float(np.max(points_w.max(axis=0) - points_w.min(axis=0)))
        pitch = float(np.clip(span / 28.0, 0.015, 0.04))
        vg = trimesh.voxel.ops.points_to_marching_cubes(points_w, pitch=pitch)
        if isinstance(vg, trimesh.Trimesh) and len(vg.faces) >= 8:
            obj_tree = cKDTree(points_w)
            _, c_idx = obj_tree.query(np.asarray(vg.vertices, dtype=np.float64), k=1)
            rgba = np.full((len(vg.vertices), 4), 255, dtype=np.uint8)
            rgba[:, :3] = colors_rgb[c_idx]
            vg.visual.vertex_colors = rgba
            return vg
    except Exception:
        pass

    try:
        hull = trimesh.PointCloud(points_w).convex_hull
        obj_tree = cKDTree(points_w)
        _, c_idx = obj_tree.query(np.asarray(hull.vertices, dtype=np.float64), k=1)
        rgba = np.full((len(hull.vertices), 4), 255, dtype=np.uint8)
        rgba[:, :3] = colors_rgb[c_idx]
        hull.visual.vertex_colors = rgba
        return hull
    except Exception:
        return None


def export_cluster_multiview_crops(
    instance_id: str,
    cluster: ObjectCluster,
    frames_by_idx: dict[int, RGBDFrame],
    crops_dir: Path,
    max_crops: int = 4,
) -> tuple[str | None, list[str]]:
    """Save a contour-highlighted context view + up to `max_crops` azimuth-diverse viewpoint crops."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    center = cluster.points_w.mean(axis=0)

    # Deduplicate to best observation per frame
    best_per_frame: dict[int, Observation3D] = {}
    for obs in cluster.observations:
        prev = best_per_frame.get(obs.frame_idx)
        if prev is None or (obs.score * len(obs.points_w)) > (prev.score * len(prev.points_w)):
            best_per_frame[obs.frame_idx] = obs

    raw_entries: list[tuple[float, float, int, bool, float, float, Observation3D]] = []
    for obs in best_per_frame.values():
        frame = frames_by_idx.get(obs.frame_idx)
        if frame is not None:
            fw, fh = float(frame.intrinsics.width), float(frame.intrinsics.height)
        else:
            mh, mw = obs.mask.shape[:2]
            fw, fh = float(max(mw, 1)), float(max(mh, 1))
        cam_vec = obs.camera_pos - center
        azimuth = float(np.arctan2(cam_vec[1], cam_vec[0]))
        x1, y1, x2, y2 = obs.xyxy
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        area_frac = (bw * bh) / max(fw * fh, 1.0)
        n_clip = int(x1 <= 3) + int(y1 <= 3) + int(x2 >= fw - 4) + int(y2 >= fh - 4)
        usable = min(bw, bh) >= max(24.0, 28.0 * min(1.0, fw / 1280.0))
        # Resolution-invariant area bonus + mild HD tie-breaker; unclipped complete views lead ONLY
        # when they are not tiny occluded slivers compared to clear clipped views of large furniture!
        area_bonus = min(np.sqrt(area_frac) * 3.0, 1.5)
        res_bonus = 0.20 * min(1.0, fw / 1920.0)
        sharp_bonus = min(obs.sharpness / 80.0, 1.0)
        clip_pen = 0.0 if n_clip == 0 else (0.35 if n_clip == 1 else 0.65)
        q = 2.0 * obs.score + area_bonus + res_bonus + 0.4 * sharp_bonus - clip_pen
        raw_entries.append((area_frac, q, n_clip, usable, azimuth, fw, obs))

    max_area_frac = max((e[0] for e in raw_entries), default=0.0)
    ranked: list[tuple[int, float, float, Observation3D]] = []
    for area_frac, q, n_clip, usable, azimuth, _fw, obs in raw_entries:
        is_substantial = area_frac >= max(0.015, 0.30 * max_area_frac)
        complete_tier = 1 if (n_clip == 0 and usable and is_substantial) else 0
        ranked.append((complete_tier, q, azimuth, obs))
    ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)

    chosen: list[tuple[int, float, float, Observation3D]] = []
    for cand in ranked:
        if len(chosen) >= max_crops:
            break
        if all(
            abs(np.arctan2(np.sin(cand[2] - c[2]), np.cos(cand[2] - c[2]))) > 0.40
            for c in chosen
        ):
            chosen.append(cand)
    for cand in ranked:
        if len(chosen) >= max_crops:
            break
        if cand not in chosen:
            chosen.append(cand)

    context_rel: str | None = None
    crop_rels: list[str] = []

    for k, (_, _, az_rad, obs) in enumerate(chosen):
        frame = frames_by_idx[obs.frame_idx]
        rgb = frame.load_rgb()
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in obs.xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        if k == 0:
            ctx = rgb.copy()
            full_mask = cv2.resize(
                obs.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
            )
            contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ctx, contours, -1, (0, 255, 110), thickness=max(3, w // 320))
            cv2.rectangle(ctx, (x1, y1), (x2, y2), (255, 70, 70), thickness=max(2, w // 480))
            ctx_small = cv2.resize(ctx, (640, int(640 * h / w)), interpolation=cv2.INTER_AREA)
            ctx_name = f"{instance_id}_context.jpg"
            cv2.imwrite(
                str(crops_dir / ctx_name),
                cv2.cvtColor(ctx_small, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 88],
            )
            context_rel = f"assets/crops/{ctx_name}"

        pad_x = int((x2 - x1) * 0.14)
        pad_y = int((y2 - y1) * 0.14)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = rgb[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        max_side = 512
        ch, cw = crop.shape[:2]
        if max(ch, cw) > max_side:
            scale = max_side / float(max(ch, cw))
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA)
        crop_name = f"{instance_id}_view{k}.jpg"
        cv2.imwrite(
            str(crops_dir / crop_name),
            cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        )
        crop_rels.append(f"assets/crops/{crop_name}")

    return context_rel, crop_rels


def build_and_export_instances(
    clusters: list[ObjectCluster],
    frames_by_idx: dict[int, RGBDFrame],
    out_dir: Path,
    scene_mesh: trimesh.Trimesh | None = None,
) -> tuple[list[ObjectInstance], dict[str, dict[str, object]]]:
    """Export per-instance 3D models (.ply + .glb), category-grouped 3D models, and SceneMap ObjectInstances."""
    objects_dir = out_dir / "assets" / "objects"
    categories_dir = out_dir / "assets" / "categories"
    crops_dir = out_dir / "assets" / "crops"
    objects_dir.mkdir(parents=True, exist_ok=True)
    categories_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    scene_vert_tree = (
        cKDTree(np.asarray(scene_mesh.vertices, dtype=np.float64))
        if (scene_mesh is not None and len(scene_mesh.vertices) > 0)
        else None
    )

    instances: list[ObjectInstance] = []
    cat_meshes: dict[str, list[trimesh.Trimesh]] = defaultdict(list)
    cat_pts: dict[str, list[np.ndarray]] = defaultdict(list)
    cat_cols: dict[str, list[np.ndarray]] = defaultdict(list)
    cat_instance_ids: dict[str, list[str]] = defaultdict(list)

    for idx, cl in enumerate(clusters):
        label = cl.primary_label()
        slug = slugify_label(label)
        instance_id = f"obj_{idx + 1:03d}_{slug}"

        # 1. Export fused multi-view colored 3D point cloud (.ply)
        pcd_rel = f"assets/objects/{instance_id}.ply"
        rgba = np.full((len(cl.points_w), 4), 255, dtype=np.uint8)
        rgba[:, :3] = cl.colors_rgb
        trimesh.PointCloud(vertices=cl.points_w, colors=rgba).export(str(out_dir / pcd_rel))

        # 2. Export reconstructed 3D surface mesh (.glb)
        mesh_rel: str | None = None
        n_faces = 0
        sub_mesh = _extract_object_submesh(
            cl.points_w, cl.colors_rgb, scene_mesh, scene_vert_tree
        )
        if sub_mesh is not None and len(sub_mesh.faces) > 0:
            mesh_rel = f"assets/objects/{instance_id}.glb"
            sub_mesh.export(str(out_dir / mesh_rel))
            n_faces = int(len(sub_mesh.faces))
            cat_meshes[slug].append(sub_mesh)

        cat_pts[slug].append(cl.points_w)
        cat_cols[slug].append(cl.colors_rgb)
        cat_instance_ids[slug].append(instance_id)

        # 3. Gravity-aligned 3D OBB
        obb = fit_gravity_aligned_obb(cl.points_w)

        # 4. Multi-view evidence crops
        ctx_rel, crop_rels = export_cluster_multiview_crops(
            instance_id, cl, frames_by_idx, crops_dir, max_crops=4
        )

        distinct_fids = sorted({o.frame_id for o in cl.observations})
        mean_score = float(np.mean([o.score for o in cl.observations]))
        votes_sorted = dict(sorted(cl.label_counts.items(), key=lambda x: -x[1]))
        vote_summary = ", ".join(f"{k}({v})" for k, v in list(votes_sorted.items())[:4])

        profile = ObjectProfile(
            category=label,
            fine_grained_name=label,
            description=(
                f"Stage 2 multi-view cluster aggregated from {len(distinct_fids)} camera views "
                f"(votes: {vote_summary}; {len(cl.points_w)} 3D pts, {n_faces} mesh faces)."
            ),
            confidence=round(mean_score, 3),
            source="sam3+dinov3_stage2",
        )
        instances.append(
            ObjectInstance(
                instance_id=instance_id,
                obb=obb,
                profile=profile,
                mobility=(
                    "static"
                    if label in {"cabinet", "sink", "oven", "stove", "refrigerator", "washer", "dishwasher", "range hood"}
                    else "semi_static"
                ),
                mesh_path=mesh_rel,
                pointcloud_path=pcd_rel,
                context_image_path=ctx_rel,
                crop_image_paths=crop_rels,
                observed_frame_ids=distinct_fids,
                extra={
                    "merged_views": len(distinct_fids),
                    "total_detections": len(cl.observations),
                    "num_points_3d": int(len(cl.points_w)),
                    "num_mesh_faces": n_faces,
                    "label_votes": votes_sorted,
                    "semantic_group": cl.primary_group(),
                },
            )
        )

    # 5. Export category-level grouped 3D models (all instances of the same class combined!)
    category_exports: dict[str, dict[str, object]] = {}
    for slug, ids in sorted(cat_instance_ids.items()):
        cat_ply_rel = f"assets/categories/{slug}.ply"
        all_p = np.concatenate(cat_pts[slug], axis=0)
        all_c = np.concatenate(cat_cols[slug], axis=0)
        rgba = np.full((len(all_p), 4), 255, dtype=np.uint8)
        rgba[:, :3] = all_c
        trimesh.PointCloud(vertices=all_p, colors=rgba).export(str(out_dir / cat_ply_rel))

        cat_glb_rel: str | None = None
        if cat_meshes[slug]:
            merged_mesh = trimesh.util.concatenate(cat_meshes[slug])
            cat_glb_rel = f"assets/categories/{slug}.glb"
            merged_mesh.export(str(out_dir / cat_glb_rel))

        category_exports[slug] = {
            "num_instances": len(ids),
            "instance_ids": ids,
            "pointcloud_path": cat_ply_rel,
            "mesh_path": cat_glb_rel,
            "num_points_3d": int(len(all_p)),
        }

    return instances, category_exports
