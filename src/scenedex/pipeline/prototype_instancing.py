"""Same-model furniture prototype clustering (foreground-masked DINOv3 + optional Qwen4 gray-zone check)
and multi-instance canonical asset instancing.

When an indoor room contains multiple instances of the same furniture product (e.g., 5 matching dining
chairs around a table, identical office chairs, matching barstools or nightstands):
  1. Clusters instances using semantic category family + 3D physical size compatibility + foreground-masked
     DINOv3 ViT-L/16 visual similarity (with optional batched Qwen4 visual confirmation in the gray zone).
  2. Selects the single best-observed instance as the Prototype Hero (most 3D points & views).
  3. Fuses depth-verified unoccluded RGB views from ALL cluster members into ONE shared canonical HD UV
     texture atlas on the hero mesh (so front, back, and sides all receive crisp real-photo texture).
  4. Instantiates that identical canonical mesh at every member's 3D world pose and records prototype
     provenance in `scene_graph.json`.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Any, Callable
import urllib.request

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import trimesh

from scenedex.pipeline.uv_texturing import bake_object_solid_color_mesh, compress_glb_images_to_jpeg
from scenedex.schema import OBB3D, ObjectInstance, SceneMap

PROTOTYPE_SHAREABLE_FAMILIES: frozenset[str] = frozenset(
    {
        "chair",
        "stool",
        "nightstand",
        "lamp",
        "monitor",
        "side_table",
        "armchair",
    }
)


@dataclass
class PrototypeCluster:
    """Group of object instances confirmed to be multiple copies of the same physical product model."""

    prototype_id: str
    family: str
    hero_id: str
    member_ids: list[str]
    mean_similarity: float
    verified_by: str  # "dinov3" | "dinov3+vlm"


def normalize_prototype_family(category: str) -> str:
    """Map fine-grained object categories to coarse shareable furniture families."""
    c = (category or "").strip().lower()
    if any(k in c for k in ("office chair", "swivel chair", "desk chair", "gaming chair")):
        return "office_chair"
    if "armchair" in c or "lounge chair" in c:
        return "armchair"
    if "chair" in c and "wheel" not in c:
        return "chair"
    if "stool" in c:
        return "stool"
    if "nightstand" in c or "bedside table" in c:
        return "nightstand"
    if "side table" in c or "end table" in c:
        return "side_table"
    if "monitor" in c:
        return "monitor"
    if "lamp" in c:
        return "lamp"
    return c


def _load_masked_white_pil(rgba_path: Path | None, fallback_crop: Path | None = None) -> Image.Image | None:
    if rgba_path is not None and rgba_path.is_file():
        try:
            im = Image.open(rgba_path).convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, im).convert("RGB")
        except Exception:
            pass
    if fallback_crop is not None and fallback_crop.is_file():
        try:
            return Image.open(fallback_crop).convert("RGB")
        except Exception:
            pass
    return None


def extract_dinov3_embeddings(
    images_by_id: dict[str, Image.Image],
    dinov3_dir: Path,
    *,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Extract L2-normalized DINOv3 CLS/pooled embeddings for each object image."""
    if not images_by_id or not dinov3_dir.is_dir():
        return {}

    from transformers import AutoImageProcessor, AutoModel

    torch_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    dtype = torch.bfloat16 if torch_dev.startswith("cuda") else torch.float32
    proc = AutoImageProcessor.from_pretrained(str(dinov3_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(dinov3_dir), local_files_only=True, dtype=dtype).to(torch_dev).eval()

    feats: dict[str, np.ndarray] = {}
    try:
        ids = list(images_by_id.keys())
        imgs = [images_by_id[k] for k in ids]
        bs = 16
        with torch.inference_mode():
            for i in range(0, len(ids), bs):
                inp = proc(images=imgs[i : i + bs], return_tensors="pt").to(torch_dev)
                out = model(**inp)
                f = (
                    out.pooler_output.float()
                    if getattr(out, "pooler_output", None) is not None
                    else out.last_hidden_state[:, 0].float()
                )
                f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                arr = f.cpu().numpy()
                for j, iid in enumerate(ids[i : i + bs]):
                    feats[iid] = arr[j]
    finally:
        del model, proc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return feats


def _verify_gray_zone_pair_vlm(
    img_a: Image.Image,
    img_b: Image.Image,
    category: str,
    api_base: str,
    api_model: str,
    timeout_s: float = 20.0,
) -> bool:
    """Ask a running OpenAI-compatible VLM (Qwen4) whether two crops show the exact same product model."""
    def _b64(im: Image.Image) -> str:
        cp = im.copy()
        cp.thumbnail((384, 384), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        cp.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    payload = {
        "model": api_model,
        "temperature": 0.0,
        "max_tokens": 64,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(img_a)}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(img_b)}"}},
                    {
                        "type": "text",
                        "text": (
                            f"Both crops show a '{category}' in the same room (possibly from different angles or "
                            "with partial occlusion). Are they two instances of the EXACT SAME furniture product "
                            "model (same style, material, stitching, and color)? Reply strictly JSON: "
                            '{"same_model": true/false}.'
                        ),
                    },
                ],
            }
        ],
    }
    url = api_base.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = str(data["choices"][0]["message"]["content"] or "")
        s, e = txt.find("{"), txt.rfind("}")
        if s >= 0 and e > s:
            parsed = json.loads(txt[s : e + 1])
            return bool(parsed.get("same_model", False))
        return "true" in txt.lower()
    except Exception:
        return False


def cluster_identical_prototypes_from_embeddings(
    objects: list[ObjectInstance],
    embeddings: dict[str, np.ndarray],
    *,
    images_by_id: dict[str, Image.Image] | None = None,
    allowed_families: frozenset[str] | None = None,
    strong_sim_thresh: float = 0.72,
    gray_sim_thresh: float = 0.64,
    max_width_ratio: float = 1.40,
    vlm_verify_fn: Callable[[Image.Image, Image.Image, str], bool] | None = None,
) -> list[PrototypeCluster]:
    """Pure, deterministic prototype clustering from precomputed normalized embeddings + 3D sizes."""
    objs_by_id = {o.instance_id: o for o in objects}
    ids = [o.instance_id for o in objects if o.instance_id in embeddings]
    if len(ids) < 2:
        return []

    fam_by_id = {iid: normalize_prototype_family(objs_by_id[iid].profile.category) for iid in ids}
    # Use mid extent (width) rather than height (which may vary slightly if floor-clamped)
    width_by_id = {iid: float(sorted(objs_by_id[iid].obb.extent)[1]) for iid in ids}

    adj: dict[str, set[str]] = {iid: set() for iid in ids}
    edge_sims: dict[tuple[str, str], float] = {}
    used_vlm_on: set[str] = set()

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            fam = fam_by_id[a]
            if fam != fam_by_id[b]:
                continue
            if allowed_families is not None and fam not in allowed_families:
                continue
            wa, wb = width_by_id[a], width_by_id[b]
            if min(wa, wb) > 1e-4 and (max(wa, wb) / min(wa, wb)) > max_width_ratio:
                continue

            fa = np.asarray(embeddings[a], dtype=np.float64)
            fb = np.asarray(embeddings[b], dtype=np.float64)
            if fa.ndim == 2 and fb.ndim == 2:
                sim = float((fa @ fb.T).max())
            else:
                sim = float(np.dot(fa.reshape(-1), fb.reshape(-1)))

            matched = False
            if sim >= strong_sim_thresh:
                matched = True
            elif (
                sim >= gray_sim_thresh
                and vlm_verify_fn is not None
                and images_by_id is not None
                and a in images_by_id
                and b in images_by_id
            ):
                if vlm_verify_fn(images_by_id[a], images_by_id[b], fam):
                    matched = True
                    used_vlm_on.add(a)
                    used_vlm_on.add(b)

            if matched:
                adj[a].add(b)
                adj[b].add(a)
                edge_sims[(min(a, b), max(a, b))] = sim

    visited: set[str] = set()
    clusters: list[PrototypeCluster] = []
    fam_counters: dict[str, int] = {}

    for iid in ids:
        if iid in visited:
            continue
        comp: list[str] = []
        stack = [iid]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - visited)
        if len(comp) < 2:
            continue

        comp.sort()
        fam = fam_by_id[comp[0]]
        idx = fam_counters.get(fam, 0)
        fam_counters[fam] = idx + 1

        # Select the best-observed hero instance (most 3D points & multi-view observations)
        hero = max(
            comp,
            key=lambda m: (
                int((objs_by_id[m].extra or {}).get("num_points_3d", 0)),
                int((objs_by_id[m].extra or {}).get("merged_views", len(objs_by_id[m].observed_frame_ids or []))),
                float((objs_by_id[m].extra or {}).get("stage4_mv_mask_iou", 0.0)),
            ),
        )
        c_sims = [
            sim
            for (u, v), sim in edge_sims.items()
            if u in comp and v in comp
        ]
        verified_by = "dinov3+vlm" if any(m in used_vlm_on for m in comp) else "dinov3"
        clusters.append(
            PrototypeCluster(
                prototype_id=f"proto_{fam}_{idx}",
                family=fam,
                hero_id=hero,
                member_ids=comp,
                mean_similarity=round(float(np.mean(c_sims)) if c_sims else 1.0, 4),
                verified_by=verified_by,
            )
        )

    return clusters


def _obb_from_mesh_and_pose(mesh_w: trimesh.Trimesh, T_wo: np.ndarray) -> OBB3D:
    R = np.asarray(T_wo[:3, :3], dtype=np.float64)
    t = np.asarray(T_wo[:3, 3], dtype=np.float64)
    verts_w = np.asarray(mesh_w.vertices, dtype=np.float64)
    local = (verts_w - t[None, :]) @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    center_w = t + R @ (0.5 * (lo + hi))
    extent = np.maximum(hi - lo, 0.02)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return OBB3D(
        center=tuple(float(x) for x in center_w),
        extent=tuple(float(x) for x in extent),
        rotation=R.tolist(),
        yaw_rad=yaw,
    )


def bake_multi_instance_canonical_uv(
    canon_mesh: trimesh.Trimesh,
    member_poses_and_bundles: list[tuple[str, np.ndarray, Path]],
    *,
    family: str,
    material_name: str,
    max_views: int = 9,
    tile_size: int = 448,
    depth_tol_m: float = 0.055,
    repo_root: Path | None = None,
) -> trimesh.Trimesh:
    """Fuse unoccluded depth-verified RGB views across ALL instances of a prototype onto ONE canonical mesh."""
    root = repo_root or Path(__file__).resolve().parents[3]
    verts_c = np.asarray(canon_mesh.vertices, dtype=np.float64)
    faces = np.asarray(canon_mesh.faces, dtype=np.int64)
    n_faces = len(faces)
    if n_faces == 0 or not member_poses_and_bundles:
        return canon_mesh

    v0, v1, v2 = verts_c[faces[:, 0]], verts_c[faces[:, 1]], verts_c[faces[:, 2]]
    centroids_c = (v0 + v1 + v2) / 3.0
    fn_c = np.cross(v1 - v0, v2 - v0)
    fn_c /= np.maximum(np.linalg.norm(fn_c, axis=1, keepdims=True), 1e-9)

    y_lo, y_hi = float(verts_c[:, 1].min()), float(verts_c[:, 1].max())
    y_frac_f = np.clip((centroids_c[:, 1] - y_lo) / max(y_hi - y_lo, 1e-6), 0.0, 1.0)
    is_chair_like = family in {"chair", "office_chair", "armchair", "stool"}
    is_leg = (y_frac_f < (0.85 if family == "stool" else 0.44)) if is_chair_like else np.zeros(n_faces, dtype=bool)
    leg_rgb = np.array([46, 36, 30], dtype=np.uint8)
    body_fallback = np.array([196, 190, 184], dtype=np.uint8)

    # Pool camera views across all instances, transformed into the shared canonical object frame
    pooled: list[tuple[str, float, float, np.ndarray, dict[str, Any]]] = []
    for iid, T_wo, bundle_p in member_poses_and_bundles:
        if not bundle_p.is_file():
            continue
        try:
            views = json.loads(bundle_p.read_text(encoding="utf-8")).get("views") or []
            T_ow = np.linalg.inv(np.asarray(T_wo, dtype=np.float64))
        except Exception:
            continue
        for vm in views[:6]:
            if "T_c2w" not in vm:
                continue
            T_c2w = np.asarray(vm["T_c2w"], dtype=np.float64)
            T_oc = T_ow @ T_c2w  # camera-to-canonical-object
            cam_c = T_oc[:3, 3]
            dist = float(np.linalg.norm(cam_c))
            if dist < 0.35 or dist > 5.5:
                continue
            az = float(np.degrees(np.arctan2(cam_c[0], cam_c[2])))
            pooled.append((iid, dist, az, T_oc, vm))

    if not pooled:
        return canon_mesh

    pooled.sort(key=lambda x: abs(x[1] - 1.65))
    selected = [pooled[0]]
    pool = pooled[1:]
    while len(selected) < max_views and pool:
        s_az = [s[2] for s in selected]
        best_i = max(range(len(pool)), key=lambda i: min(abs((pool[i][2] - a + 180.0) % 360.0 - 180.0) for a in s_az))
        selected.append(pool.pop(best_i))

    n_views = len(selected)
    n_cols = min(3, max(1, n_views))
    n_rows = int(math.ceil(n_views / float(n_cols)))
    pad_px = 3
    cell_w = tile_size + 2 * pad_px
    cell_h = tile_size + 2 * pad_px
    swatch_h = 36
    atlas_w = n_cols * cell_w
    atlas_h = n_rows * cell_h + swatch_h
    canvas = np.full((atlas_h, atlas_w, 3), 185, dtype=np.uint8)

    scores = np.zeros((n_faces, n_views), dtype=np.float32)
    view_meta: list[dict[str, Any]] = []
    obs_samples: list[np.ndarray] = []

    for k, (_iid, _dist, _az, T_oc, vm) in enumerate(selected):
        rp = Path(str(vm.get("rgb_path") or ""))
        if not rp.is_absolute():
            rp = (root / rp).resolve()
        if not rp.is_file():
            view_meta.append({"valid": False})
            continue
        bgr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
        if bgr is None:
            view_meta.append({"valid": False})
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]

        depth_m: np.ndarray | None = None
        dp = vm.get("depth_path")
        if dp:
            dp_p = Path(str(dp))
            if not dp_p.is_absolute():
                dp_p = (root / dp_p).resolve()
            if dp_p.is_file():
                raw_d = cv2.imread(str(dp_p), cv2.IMREAD_UNCHANGED)
                if raw_d is not None:
                    d_m = raw_d.astype(np.float32) / max(float(vm.get("depth_scale", 1000.0)), 1e-6)
                    if d_m.shape[:2] != (H, W):
                        d_m = cv2.resize(d_m, (W, H), interpolation=cv2.INTER_NEAREST)
                    depth_m = d_m

        T_co = np.linalg.inv(T_oc)
        R_co, t_co = T_co[:3, :3], T_co[:3, 3]
        cam_c = T_oc[:3, 3]
        K = np.asarray(vm["K"], dtype=np.float64)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

        vc_all = verts_c @ R_co.T + t_co[None, :]
        z_all = vc_all[:, 2]
        in_f = z_all > 0.10
        if not np.any(in_f):
            view_meta.append({"valid": False})
            continue
        u_all = vc_all[:, 0] * fx / np.maximum(z_all, 1e-4) + cx
        v_all = vc_all[:, 1] * fy / np.maximum(z_all, 1e-4) + cy
        in_img = in_f & (u_all >= 0) & (u_all < W) & (v_all >= 0) & (v_all < H)
        if not np.any(in_img):
            view_meta.append({"valid": False})
            continue

        ux0, ux1 = float(u_all[in_img].min()), float(u_all[in_img].max())
        vy0, vy1 = float(v_all[in_img].min()), float(v_all[in_img].max())
        bw, bh = max(16.0, ux1 - ux0), max(16.0, vy1 - vy0)
        cx0 = max(0, int(math.floor(ux0 - 0.04 * bw)))
        cy0 = max(0, int(math.floor(vy0 - 0.04 * bh)))
        cx1 = min(W, int(math.ceil(ux1 + 0.04 * bw)))
        cy1 = min(H, int(math.ceil(vy1 + 0.04 * bh)))
        crop_w, crop_h = cx1 - cx0, cy1 - cy0
        if crop_w < 12 or crop_h < 12:
            view_meta.append({"valid": False})
            continue

        rgb_crop = rgb[cy0:cy1, cx0:cx1]
        interp = cv2.INTER_AREA if (crop_w > tile_size or crop_h > tile_size) else cv2.INTER_LANCZOS4
        tile = cv2.resize(rgb_crop, (tile_size, tile_size), interpolation=interp)
        tile_p = cv2.copyMakeBorder(tile, pad_px, pad_px, pad_px, pad_px, borderType=cv2.BORDER_REPLICATE)
        rg, cg = divmod(k, n_cols)
        canvas[rg * cell_h : (rg + 1) * cell_h, cg * cell_w : (cg + 1) * cell_w] = tile_p

        cc = centroids_c @ R_co.T + t_co[None, :]
        zc = cc[:, 2]
        uc = cc[:, 0] * fx / np.maximum(zc, 1e-4) + cx
        vc = cc[:, 1] * fy / np.maximum(zc, 1e-4) + cy
        u_f, v_f, z_f = u_all[faces], v_all[faces], z_all[faces]
        vdir = cam_c[None, :] - centroids_c
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-6)
        cos_v = np.sum(fn_c * vdir, axis=1)

        in_crop = (
            (~is_leg)
            & (zc > 0.14)
            & (z_f.min(axis=1) > 0.10)
            & (cos_v > 0.18)
            & (u_f.min(axis=1) >= cx0 + 2) & (u_f.max(axis=1) <= cx1 - 2)
            & (v_f.min(axis=1) >= cy0 + 2) & (v_f.max(axis=1) <= cy1 - 2)
        )
        idx_in = np.nonzero(in_crop)[0]
        if len(idx_in) > 0:
            if depth_m is not None:
                ui = np.clip(np.round(uc[idx_in]).astype(np.int32), 0, W - 1)
                vi = np.clip(np.round(vc[idx_in]).astype(np.int32), 0, H - 1)
                d_obs = depth_m[vi, ui]
                vis_ok = (d_obs > 0.12) & (np.abs(zc[idx_in] - d_obs) <= depth_tol_m)
                v_ok = np.zeros(len(idx_in), dtype=np.int32)
                for j in range(3):
                    uj = np.clip(np.round(u_f[idx_in, j]).astype(np.int32), 0, W - 1)
                    vj = np.clip(np.round(v_f[idx_in, j]).astype(np.int32), 0, H - 1)
                    dj = depth_m[vj, uj]
                    v_ok += ((dj > 0.12) & (np.abs(z_f[idx_in, j] - dj) <= depth_tol_m * 1.35)).astype(np.int32)
                vis_ok &= v_ok >= 2
                d_conf = np.exp(-0.5 * ((zc[idx_in[vis_ok]] - d_obs[vis_ok]) / max(0.5 * depth_tol_m, 0.015)) ** 2)
            else:
                vis_ok = np.ones(len(idx_in), dtype=bool)
                d_conf = np.ones(len(idx_in), dtype=np.float64)

            if np.any(vis_ok):
                ok_ids = idx_in[vis_ok]
                sc = (np.power(cos_v[ok_ids], 1.5) * d_conf) / np.power(np.maximum(zc[ok_ids], 0.25), 1.2)
                scores[ok_ids, k] = sc.astype(np.float32)
                samp = rgb[
                    np.clip(np.round(vc[ok_ids]).astype(np.int32), 0, H - 1),
                    np.clip(np.round(uc[ok_ids]).astype(np.int32), 0, W - 1),
                ]
                if len(samp) > 0:
                    obs_samples.append(samp[:: max(1, len(samp) // 200)])

        view_meta.append(
            {
                "valid": True,
                "R_co": R_co,
                "t_co": t_co,
                "K": K,
                "cx0": cx0,
                "cy0": cy0,
                "crop_w": crop_w,
                "crop_h": crop_h,
                "tile": tile,
            }
        )

    best_val = scores.max(axis=1)
    has_vis = best_val > 0.0
    labels = np.where(has_vis, np.argmax(scores, axis=1), -1).astype(np.int32)

    if n_views > 1 and np.any(has_vis):
        try:
            adj = np.asarray(canon_mesh.face_adjacency, dtype=np.int64)
            fa, fb = adj[:, 0], adj[:, 1]
            ok_e = has_vis[fa] & has_vis[fb]
            fa, fb = fa[ok_e], fb[ok_e]
            eligible = scores >= (0.35 * best_val)[:, None]
            for _ in range(3):
                votes = np.zeros((n_faces, n_views), dtype=np.float32)
                np.add.at(votes, (fa, labels[fb]), 1.0)
                np.add.at(votes, (fb, labels[fa]), 1.0)
                comb = np.where(eligible, scores * (1.0 + 0.45 * votes), -1.0)
                labels = np.where(has_vis, np.argmax(comb, axis=1).astype(np.int32), -1)
        except Exception:
            pass

    n_swatches = 16
    swatch_w = max(8, atlas_w // n_swatches)
    med_body = np.median(np.concatenate(obs_samples, axis=0), axis=0).astype(np.uint8) if obs_samples else body_fallback
    palette = np.tile(med_body, (n_swatches, 1))
    palette[0] = leg_rgb
    palette[1] = body_fallback

    unseen_idx = np.nonzero(labels < 0)[0]
    unseen_sw = np.full(len(unseen_idx), 2, dtype=np.int32)
    unseen_sw[is_leg[unseen_idx]] = 0

    obs_body_idx = np.nonzero((labels >= 0) & (~is_leg))[0]
    unseen_body_pos = np.nonzero(~is_leg[unseen_idx])[0]
    if len(obs_body_idx) > 20 and len(unseen_body_pos) > 0:
        obs_rgb = np.zeros((len(obs_body_idx), 3), dtype=np.float64)
        for k in range(n_views):
            vm = view_meta[k]
            if not vm.get("valid"):
                continue
            sub = np.nonzero(labels[obs_body_idx] == k)[0]
            if len(sub) == 0:
                continue
            f_ids = obs_body_idx[sub]
            pc = centroids_c[f_ids] @ vm["R_co"].T + vm["t_co"][None, :]
            z = np.maximum(pc[:, 2], 0.05)
            K = vm["K"]
            upx = pc[:, 0] * K[0, 0] / z + K[0, 2]
            vpx = pc[:, 1] * K[1, 1] / z + K[1, 2]
            tx = np.clip(np.round(((upx - vm["cx0"]) / float(vm["crop_w"])) * (tile_size - 1)).astype(np.int32), 0, tile_size - 1)
            ty = np.clip(np.round(((vpx - vm["cy0"]) / float(vm["crop_h"])) * (tile_size - 1)).astype(np.int32), 0, tile_size - 1)
            obs_rgb[sub] = vm["tile"][ty, tx].astype(np.float64)

        tree = cKDTree(centroids_c[obs_body_idx])
        _, nn = tree.query(centroids_c[unseen_idx[unseen_body_pos]], k=min(5, len(obs_body_idx)))
        ub_rgb = obs_rgb[nn].mean(axis=1) if nn.ndim == 2 else obs_rgb[nn]
        lum = 0.299 * ub_rgb[:, 0] + 0.587 * ub_rgb[:, 1] + 0.114 * ub_rgb[:, 2]
        order = np.argsort(lum)
        buckets = np.array_split(order, min(n_swatches - 2, len(order)))
        for bi, bidx in enumerate(buckets):
            if len(bidx) > 0:
                palette[2 + bi] = np.clip(np.round(np.median(ub_rgb[bidx], axis=0)), 0, 255).astype(np.uint8)
        diffs = ub_rgb[:, None, :] - palette[2:, :].astype(np.float64)[None, :, :]
        unseen_sw[unseen_body_pos] = 2 + np.argmin(np.sum(diffs * diffs, axis=2), axis=1).astype(np.int32)

    y_sw0 = n_rows * cell_h
    for si in range(n_swatches):
        x0 = si * swatch_w
        x1 = atlas_w if si == n_swatches - 1 else (si + 1) * swatch_w
        canvas[y_sw0:atlas_h, x0:x1] = palette[si]

    out_v, out_f, out_uv = [], [], []
    v_off = 0
    for k in range(n_views):
        vm = view_meta[k]
        if not vm.get("valid"):
            continue
        f_idx = np.nonzero(labels == k)[0]
        if len(f_idx) == 0:
            continue
        fk = faces[f_idx]
        uv_idx, inv = np.unique(fk.reshape(-1), return_inverse=True)
        vk = verts_c[uv_idx]
        floc = inv.reshape(-1, 3) + v_off
        pc = vk @ vm["R_co"].T + vm["t_co"][None, :]
        z = np.maximum(pc[:, 2], 0.05)
        K = vm["K"]
        upx = pc[:, 0] * K[0, 0] / z + K[0, 2]
        vpx = pc[:, 1] * K[1, 1] / z + K[1, 2]
        un = np.clip((upx - vm["cx0"]) / float(vm["crop_w"]), 0.0, 1.0)
        vn = np.clip((vpx - vm["cy0"]) / float(vm["crop_h"]), 0.0, 1.0)
        rg, cg = divmod(k, n_cols)
        px_a = cg * cell_w + pad_px + un * max(tile_size - 1.0, 1.0)
        py_a = rg * cell_h + pad_px + vn * max(tile_size - 1.0, 1.0)
        uv_k = np.stack([(px_a + 0.5) / atlas_w, 1.0 - (py_a + 0.5) / atlas_h], axis=-1).astype(np.float32)
        out_v.append(vk.astype(np.float32))
        out_f.append(floc)
        out_uv.append(uv_k)
        v_off += len(vk)

    if len(unseen_idx) > 0:
        for si in np.unique(unseen_sw):
            sub_u = unseen_idx[unseen_sw == si]
            fs = faces[sub_u]
            uv_idx, inv = np.unique(fs.reshape(-1), return_inverse=True)
            vs = verts_c[uv_idx]
            floc = inv.reshape(-1, 3) + v_off
            x0 = int(si) * swatch_w
            x1 = atlas_w if int(si) == n_swatches - 1 else (int(si) + 1) * swatch_w
            uc_s = (0.5 * (x0 + x1)) / float(atlas_w)
            vc_s = 1.0 - (0.5 * (y_sw0 + atlas_h)) / float(atlas_h)
            uv_s = np.tile(np.array([[uc_s, vc_s]], dtype=np.float32), (len(vs), 1))
            out_v.append(vs.astype(np.float32))
            out_f.append(floc)
            out_uv.append(uv_s)
            v_off += len(vs)

    if not out_f:
        return canon_mesh

    mat = trimesh.visual.material.PBRMaterial(
        name=material_name,
        baseColorTexture=Image.fromarray(canvas, mode="RGB"),
        metallicFactor=0.0,
        roughnessFactor=0.80,
        doubleSided=True,
    )
    out = trimesh.Trimesh(
        vertices=np.concatenate(out_v, axis=0),
        faces=np.concatenate(out_f, axis=0),
        visual=trimesh.visual.TextureVisuals(uv=np.concatenate(out_uv, axis=0), material=mat),
        process=False,
    )
    _ = out.vertex_normals
    return out


def apply_shared_prototype_instancing(
    scene_map: SceneMap,
    out_map_dir: Path,
    stage4_inputs_dir: Path,
    *,
    dinov3_dir: Path,
    device: str = "cuda",
    floor_z_m: float | None = None,
    strong_sim_thresh: float = 0.72,
    gray_sim_thresh: float = 0.64,
    vlm_api_base: str = "",
    vlm_api_model: str = "",
    jpeg_quality: int = 92,
    tile_size: int = 448,
    object_texture_mode: str = "solid",
    repo_root: Path | None = None,
) -> list[PrototypeCluster]:
    """Discover same-model furniture clusters and instantiate one shared canonical mesh per cluster."""
    if len(scene_map.objects) < 2 or not dinov3_dir.is_dir():
        return []

    images_by_id: dict[str, Image.Image] = {}
    for o in scene_map.objects:
        iid = o.instance_id
        rgba_p = stage4_inputs_dir / iid / "ref_leveled_rgba.png"
        fb_crop = (out_map_dir / o.crop_image_paths[0]) if o.crop_image_paths else None
        im = _load_masked_white_pil(rgba_p, fb_crop)
        if im is not None:
            images_by_id[iid] = im

    embeddings = extract_dinov3_embeddings(images_by_id, dinov3_dir, device=device)
    if len(embeddings) < 2:
        return []

    vlm_fn = (
        (lambda a, b, cat: _verify_gray_zone_pair_vlm(a, b, cat, vlm_api_base, vlm_api_model))
        if (vlm_api_base and vlm_api_model)
        else None
    )
    clusters = cluster_identical_prototypes_from_embeddings(
        scene_map.objects,
        embeddings,
        images_by_id=images_by_id,
        allowed_families=PROTOTYPE_SHAREABLE_FAMILIES,
        strong_sim_thresh=strong_sim_thresh,
        gray_sim_thresh=gray_sim_thresh,
        vlm_verify_fn=vlm_fn,
    )
    if not clusters:
        return []

    objs_by_id = {o.instance_id: o for o in scene_map.objects}
    shared_meta: dict[str, Any] = {}

    for cl in clusters:
        hero_obj = objs_by_id.get(cl.hero_id)
        if hero_obj is None:
            continue
        hero_canon_rel = str((hero_obj.extra or {}).get("canonical_mesh_path") or "")
        hero_canon_p = out_map_dir / hero_canon_rel if hero_canon_rel else None
        if hero_canon_p is None or not hero_canon_p.is_file():
            continue

        canon_m = trimesh.load(str(hero_canon_p), force="mesh", process=False)
        if not isinstance(canon_m, trimesh.Trimesh) or len(canon_m.faces) < 20:
            continue

        # Collect world poses & view bundles for all cluster members
        member_pb: list[tuple[str, np.ndarray, Path]] = []
        valid_members: list[tuple[ObjectInstance, np.ndarray]] = []
        for mid in cl.member_ids:
            m_obj = objs_by_id.get(mid)
            if m_obj is None:
                continue
            T_raw = (m_obj.extra or {}).get("T_world_obj_m")
            if T_raw is None:
                continue
            T_wo = np.asarray(T_raw, dtype=np.float64)
            if T_wo.shape != (4, 4):
                continue
            valid_members.append((m_obj, T_wo))
            bundle_p = stage4_inputs_dir / mid / "views_bundle.json"
            if bundle_p.is_file():
                member_pb.append((mid, T_wo, bundle_p))

        if len(valid_members) < 2:
            continue

        # Shade shared canonical prototype cleanly (solid color or multi-instance HD UV)
        tex_mode = str(object_texture_mode or "solid").strip().lower()
        proto_solid_rgb: tuple[int, int, int] | None = None
        if tex_mode == "solid":
            hero_bundle = next((bp for mid, _, bp in member_pb if mid == cl.hero_id), member_pb[0][2] if member_pb else None)
            shared_canon, proto_solid_rgb = bake_object_solid_color_mesh(
                canon_m, hero_bundle, repo_root=repo_root
            )
        elif member_pb:
            shared_canon = bake_multi_instance_canonical_uv(
                canon_m,
                member_pb,
                family=cl.family,
                material_name=f"hd_{cl.prototype_id}",
                tile_size=tile_size,
                repo_root=repo_root,
            )
        else:
            shared_canon = canon_m

        proto_canon_rel = f"assets/objects/{cl.prototype_id}_canonical.glb"
        proto_canon_p = out_map_dir / proto_canon_rel
        shared_canon.export(str(proto_canon_p))
        if tex_mode != "solid":
            compress_glb_images_to_jpeg(proto_canon_p, quality=jpeg_quality)

        base_v = np.asarray(shared_canon.vertices, dtype=np.float64)
        for m_obj, T_wo in valid_members:
            R_wo, t_wo = T_wo[:3, :3], T_wo[:3, 3]
            vw = base_v @ R_wo.T + t_wo[None, :]
            if floor_z_m is not None and cl.family in {"chair", "office_chair", "armchair", "stool", "nightstand", "side_table"}:
                vw[:, 2] = np.maximum(vw[:, 2], float(floor_z_m) - 0.004)
            inst_m = trimesh.Trimesh(
                vertices=vw.astype(np.float32),
                faces=shared_canon.faces.copy(),
                visual=shared_canon.visual.copy() if shared_canon.visual is not None else None,
                process=False,
            )
            _ = inst_m.vertex_normals
            rel_w = m_obj.mesh_path or f"assets/objects/{m_obj.instance_id}_stage4_world.glb"
            dst_w = out_map_dir / rel_w
            inst_m.export(str(dst_w))
            if tex_mode != "solid":
                compress_glb_images_to_jpeg(dst_w, quality=jpeg_quality)

            m_obj.mesh_path = rel_w
            m_obj.obb = _obb_from_mesh_and_pose(inst_m, T_wo)
            m_obj.extra = dict(m_obj.extra or {})
            m_obj.extra.update(
                {
                    "canonical_mesh_path": proto_canon_rel,
                    "prototype_id": cl.prototype_id,
                    "prototype_hero": cl.hero_id,
                    "prototype_member_count": len(cl.member_ids),
                    "prototype_members": list(cl.member_ids),
                    "prototype_similarity": cl.mean_similarity,
                    "prototype_verified_by": cl.verified_by,
                    "hd_uv_textured": tex_mode != "solid",
                    "solid_color_shaded": tex_mode == "solid",
                    "solid_color_rgb": list(proto_solid_rgb) if proto_solid_rgb is not None else None,
                }
            )

        shared_meta[cl.prototype_id] = {
            "family": cl.family,
            "hero": cl.hero_id,
            "members": list(cl.member_ids),
            "mean_similarity": cl.mean_similarity,
            "verified_by": cl.verified_by,
        }
        print(
            f"[prototype_instancing] {cl.prototype_id} ({cl.verified_by}, sim={cl.mean_similarity:.3f}): "
            f"hero={cl.hero_id} -> instantiated across {len(valid_members)} objects {cl.member_ids}",
            flush=True,
        )

    if shared_meta:
        scene_map.metadata = dict(scene_map.metadata or {})
        scene_map.metadata["shared_prototypes"] = shared_meta
    return clusters
