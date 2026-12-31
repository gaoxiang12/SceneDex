"""Stage 3: 3D-grounded fine-grained multimodal semantic profiling with Qwen4-35B-A3B-FP8."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from scenedex.schema import ObjectInstance, ObjectProfile, SceneMap

DEFAULT_QWEN4_MODEL_DIR = Path("playground/Pretrained/Qwen4-35B-A3B-FP8")
DEFAULT_QWEN4_MODEL_NAME = "Qwen4-35B-A3B-FP8"


def discover_qwen4_vllm_bin(repo_root: Path | None = None) -> Path | None:
    """Locate the vLLM executable supporting Qwen4-35B-A3B-FP8 (prefers repo `.venv-qwen4/bin/vllm`)."""
    env_bin = os.environ.get("SCENEDEX_QWEN4_VLLM_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()
    root = repo_root or Path(__file__).resolve().parents[3]
    for cand in (
        root / ".venv-qwen4" / "bin" / "vllm",
        root / ".venv" / "bin" / "vllm",
    ):
        if cand.is_file():
            return cand.resolve()
    found = shutil.which("vllm")
    return Path(found).resolve() if found else None


class LocalQwen4Server:
    """Context manager guaranteeing a live local OpenAI-compatible Qwen4-35B-A3B-FP8 endpoint.

    - If `api_base` (or `SCENEDEX_VLM_API_BASE`) is already configured, connects directly with zero overhead.
    - Otherwise launches an ephemeral single-GPU `.venv-qwen4/bin/vllm serve` on a free localhost port,
      waits until `/v1/models` is healthy, and terminates the process group cleanly on exit so 100% of
      GPU VRAM is released before Stage 5.
    """

    def __init__(
        self,
        *,
        api_base: str = "",
        api_model: str = "",
        model_dir: Path | str = DEFAULT_QWEN4_MODEL_DIR,
        vllm_bin: Path | str | None = None,
        max_model_len: int = 16384,
        gpu_memory_utilization: float = 0.88,
        max_images_per_prompt: int = 10,
        startup_timeout_s: float = 240.0,
        log_path: Path | None = None,
    ) -> None:
        self._explicit_api_base = (api_base or os.environ.get("SCENEDEX_VLM_API_BASE") or "").strip().rstrip("/")
        self._explicit_api_model = (api_model or os.environ.get("SCENEDEX_VLM_API_MODEL") or "").strip()
        self.model_dir = Path(model_dir)
        self.vllm_bin = Path(vllm_bin) if vllm_bin else None
        self.max_model_len = int(max_model_len)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.max_images_per_prompt = int(max_images_per_prompt)
        self.startup_timeout_s = float(startup_timeout_s)
        self.log_path = log_path

        self.api_base: str = ""
        self.model_name: str = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._tmp_log: Path | None = None

    def __enter__(self) -> tuple[str, str]:
        if self._explicit_api_base:
            self.api_base = self._explicit_api_base
            self.model_name = self._explicit_api_model or DEFAULT_QWEN4_MODEL_NAME
            return self.api_base, self.model_name

        repo_root = Path(__file__).resolve().parents[3]
        resolved_model = self.model_dir if self.model_dir.is_absolute() else (repo_root / self.model_dir)
        if not resolved_model.is_dir():
            raise FileNotFoundError(
                f"Qwen4 model directory not found: {resolved_model}. "
                "Run `uv run python scripts/prepare_models.py --models qwen4` or pass `--api-base`."
            )
        vllm_exe = self.vllm_bin or discover_qwen4_vllm_bin(repo_root)
        if vllm_exe is None or not vllm_exe.is_file():
            raise FileNotFoundError(
                "Qwen4 vLLM executable not found (expected `.venv-qwen4/bin/vllm` or `SCENEDEX_QWEN4_VLLM_BIN`). "
                "Pass `--api-base` to an existing Qwen4 OpenAI-compatible server."
            )

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])

        model_name = self._explicit_api_model or resolved_model.name or DEFAULT_QWEN4_MODEL_NAME
        cmd = [
            str(vllm_exe),
            "serve",
            str(resolved_model),
            "--served-model-name",
            model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--trust-remote-code",
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            f"{self.gpu_memory_utilization:.2f}",
            "--limit-mm-per-prompt",
            json.dumps({"image": self.max_images_per_prompt}),
            "--mm-encoder-attn-backend",
            "TORCH_SDPA",
            "--enforce-eager",
            "--reasoning-parser",
            "qwen3",
        ]

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = self.log_path
        else:
            fd, tmp_name = tempfile.mkstemp(prefix="scenedex_qwen4_vllm_", suffix=".log")
            os.close(fd)
            log_file = Path(tmp_name)
            self._tmp_log = log_file

        print(
            f"[stage3/qwen4] Starting local vLLM ({model_name}) on 127.0.0.1:{port} "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')})...",
            flush=True,
        )
        t0 = time.perf_counter()
        self._log_fh = log_file.open("wb")
        self._proc = subprocess.Popen(
            cmd,
            env=os.environ.copy(),
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{port}/v1/models"
        deadline = time.perf_counter() + self.startup_timeout_s
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                tail = self._read_log_tail(log_file)
                self._cleanup()
                raise RuntimeError(
                    f"Local Qwen4 vLLM exited unexpectedly (rc={self._proc.returncode if self._proc else '?'}).\n{tail}"
                )
            try:
                with opener.open(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        self.api_base = f"http://127.0.0.1:{port}/v1"
                        self.model_name = model_name
                        print(
                            f"[stage3/qwen4] Local Qwen4 vLLM ready in {time.perf_counter() - t0:.1f}s "
                            f"at {self.api_base}",
                            flush=True,
                        )
                        return self.api_base, self.model_name
            except Exception:
                pass
            time.sleep(1.0)

        tail = self._read_log_tail(log_file)
        self._cleanup()
        raise TimeoutError(
            f"Local Qwen4 vLLM did not become ready within {self.startup_timeout_s:.0f}s.\n{tail}"
        )

    @staticmethod
    def _read_log_tail(log_file: Path, lines: int = 35) -> str:
        try:
            txt = log_file.read_text(encoding="utf-8", errors="ignore")
            return "\n".join(txt.splitlines()[-lines:])
        except Exception:
            return ""

    def _cleanup(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait(timeout=5)
                except Exception:
                    pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
        if self._tmp_log is not None:
            try:
                self._tmp_log.unlink(missing_ok=True)
            except Exception:
                pass
            self._tmp_log = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self._cleanup()

STAGE3_SYSTEM_PROMPT = """You are a meticulous 3D indoor scene understanding & product recognition expert for a universal semantic SLAM system.
You are given multiple real camera images of ONE specific 3D object instance (Image 1 shows the object in scene context highlighted by a cyan mask outline and thin cyan corner brackets; subsequent images are unmasked close-up crops from different camera angles) together with its measured 3D physical dimensions and nearby 3D map neighbors.

Return ONLY a single valid JSON object (no markdown fences, no commentary) with EXACTLY these keys:
{
  "is_valid_object": true,
  "category": "concise canonical lowercase English object category determined STRICTLY from the pixels inside the cyan mask outline (1-3 words, e.g. '3d printer', 'microwave', 'oven', 'armchair', 'office chair', 'pillow', 'poster', 'coffee table', 'storage box'). Override any wrong detector hint!",
  "fine_grained_name": "concise specific English object name (2-6 words, e.g. 'Bambu Lab X1 Carbon 3D Printer', 'Black Retro Countertop Microwave', 'Ornate Damask Decorative Throw Pillow')",
  "name_zh": "concise natural Chinese object name (e.g. 'Bambu Lab X1 Carbon 3D打印机', '黑色复古台式微波炉', '华丽锦缎装饰抱枕')",
  "brand": "exact brand or maker name ONLY if clearly readable or unmistakable, otherwise null",
  "contents": "visible contents, items on/inside, screen content, or artwork subject if applicable, otherwise null",
  "volume_estimate": "brief realistic size/capacity spec grounded in the provided 3D cm dimensions (e.g. '~20L compact countertop microwave (46×25×26 cm)')",
  "ocr_text": ["list of exact clearly readable text/words/logos on the object; empty list [] if none are legible"],
  "color": ["1 to 3 concise color descriptors, e.g. 'matte black', 'chrome silver'"],
  "material": "primary physical materials (e.g. 'smoked tempered glass, brushed chrome metal')",
  "state": "brief observable physical/functional state (e.g. 'door closed, bowls resting on top', 'powered on displaying fireplace', 'resting on upholstered armchair')",
  "spatial_relation": "concise grounded spatial relation in English referencing room surface and nearby objects",
  "supported_by_category": "concise lowercase English category of the physical furniture/surface directly supporting or containing this object (e.g. 'armchair', 'bed', 'sofa', 'chair', 'table', 'desk', 'coffee table', 'nightstand', 'cabinet', 'shelf', 'countertop', 'floor', 'wall'), or null if unclear",
  "support_relation": "one of: on | inside | mounted_on | leaning_against | standing_on_floor | null",
  "mobility": "one of: static (built-in/mounted fixture like sink, oven, stove, radiator, cabinet, range hood, wall clock, TV, curtain) | semi_static (heavy furniture/appliances like sofa, armchair, bed, table, 3d printer, microwave, toaster, printer, speaker, potted plant) | dynamic (easily carried everyday items like book, jacket, pillow, towel, box, cup)",
  "description": "1-2 concise factual sentences describing this specific object instance in English",
  "description_zh": "1-2 句简洁客观的中文细粒度描述（包含外观、材质、状态与位置）",
  "front_view_image_index": 0
}

Rules:
- STRICT MASK GROUNDING: Image 1 highlights the exact 2D segmentation mask with a cyan outline and subtle cyan tint. Identify ONLY the physical object covered by that cyan mask! For example, if a chair's frame/seat is outlined in cyan and a teddy bear or pillow sits on top outside the mask, classify the object as 'chair' (and mention the item sitting on it in `state`/`contents`); conversely, if ONLY the pillow is outlined in cyan, classify it as 'pillow' with `"supported_by_category": "armchair"` and `"support_relation": "on"`.
- `is_valid_object`: Set to `false` ONLY when the cyan-outlined region clearly covers an empty blank wall, bare floor shadow/reflection, empty doorway/hallway void, or meaningless background noise with NO real physical object. Set to `true` for ANY real furniture, appliance, fixture, decor, or everyday item (even if partially occluded).
- `supported_by_category` & `support_relation`: Inspect the surrounding pixels in Image 1 carefully. If the target rests on or inside a piece of furniture (e.g., throw pillow on an armchair/bed/sofa, vase/lamp on a nightstand/side table, mug/monitor on a desk, book inside a shelf), ALWAYS name that supporting furniture category in `supported_by_category` even if it is not listed among the 3D neighbors! Use `"floor"` with `"standing_on_floor"` for floor-standing furniture, and `"wall"` with `"mounted_on"` for wall-hung art/radiators/curtains.
- NEVER invent or hallucinate brand names or OCR text from device shape or category priors alone. Read each visible letter directly from the pixels; if the letters are too blurry or uncertain to spell accurately, use null / [].
- Your `category` field is AUTHORITATIVE and replaces the upstream 2D detector label. NEVER blindly trust the unverified detector proposal — upstream detectors frequently confuse armchairs with rugs, enclosed 3D printers or built-in ovens with microwaves, wall posters with books, or floor mats with washers. Always determine `category` strictly from visual evidence!
- Be specific in `fine_grained_name` while keeping `category` clean and canonical (1-3 lowercase words).
- Base `volume_estimate` on the measured 3D physical extents provided in the prompt.
- Output strict valid JSON only."""


# Canonical category override rules used ONLY when a legacy Stage 3 profile lacks an explicit
# Qwen `category` field and Qwen's `fine_grained_name` / `name_zh` clearly disagrees with SAM 3.
_LEGACY_QWEN_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    # (canonical_category, English regex patterns, Chinese substrings)
    # Ordered from most specific compound nouns / head nouns to broader ones
    ("3d printer", (r"\b3d\s*(?:desktop\s*)?printer\b",), ("3d打印", "3d打机印")),
    ("water dispenser", (r"\bwater\s*(?:dispenser|cooler)\b",), ("饮水机",)),
    ("induction cooktop", (r"\binduction\s*(?:cooktop|cooker|burner|stove)\b",), ("电磁炉",)),
    ("food warmer", (r"\bfood\s*warmer\b", r"\bwarming\s*cabinet\b"), ("食品保温", "保温器", "保温柜")),
    ("christmas tree", (r"\bchristmas\s*tree\b",), ("圣诞树",)),
    ("security vest", (r"\b(?:security|safety|reflective|high[- ]visibility)\s*vest\b",), ("安保背心", "反光背心", "安全背心")),
    ("door stopper", (r"\bdoor\s*stop(?:per)?\b",), ("门挡", "门吸")),
    ("floor medallion", (r"\bfloor\s*medallion\b",), ("地中花",)),
    ("floor mat", (r"\b(?:floor|entrance|door|welcome|chair)\s*mat\b",), ("地垫", "门垫")),
    ("wall sill", (r"\b(?:wall|window)\s*sill\b",), ("墙沿", "窗台沿")),
    ("cup noodles", (r"\b(?:cup\s*noodles?|instant\s*noodle\s*cup|noodle\s*cup|cup\s*noodle\s*bowl)\b",), ("方便面杯", "杯装方便面", "杯面", "桶面", "桶装方便面")),
    ("storage bin", (r"\b(?:shelf|storage|plastic)\s*bin\b",), ("收纳盒", "储物盒")),
    ("equipment enclosure", (r"\bequipment\s*enclosure\b",), ("设备外壳",)),
    ("shelf", (r"\b(?:storage|display|wall[- ]mounted|microwave)\s*shelf\b",), ("置物架", "展示架", "储物架")),
    ("oven", (r"\b(?:wall|built[- ]in|toaster|convection)\s*oven\b",), ("嵌入式烤箱", "电烤箱")),
    ("microwave", (r"\bmicrowave(?:\s*oven)?\b",), ("微波炉",)),
    ("printer", (r"\b(?:inkjet|laser|multifunction|office|desktop)\s*printer\b",), ("喷墨打印机", "激光打印机", "多功能打印机")),
    ("sign", (r"\b(?:brand|company|logo|wall[- ]mounted|office)\s*sign\b",), ("标识牌", "标牌", "指示牌")),
    ("banner", (r"\b(?:award|wall|hanging|cloth|fabric)\s*banner\b",), ()),
    ("poster", (r"\bposter\b",), ("海报", "挂图")),
    ("mirror", (r"\bmirror\b",), ("镜子", "落地镜", "挂墙镜", "壁挂镜")),
)

# Synonym groups where SAM 3's coarse category already agrees semantically with Qwen's fine-grained wording
_CATEGORY_SYNONYMS: dict[str, set[str]] = {
    "stove": {"stove", "cooktop", "hob", "range", "burner", "燃气灶"},
    "washer": {"washer", "washing machine", "洗衣机"},
    "lamp": {"lamp", "chandelier", "pendant light", "light", "ceiling light", "sconce", "吊灯", "台灯", "灯"},
    "pillow": {"pillow", "cushion", "抱枕", "靠垫"},
    "painting": {"painting", "artwork", "art print", "canvas", "canvas print", "canvas panel", "装饰画", "画布画"},
    "picture frame": {"picture frame", "framed", "poster", "artwork", "art print", "相框", "画框"},
    "sofa": {"sofa", "couch", "armchair", "sectional", "沙发"},
    "rug": {"rug", "carpet", "mat", "floor mat", "地毯", "地垫"},
    "cabinet": {"cabinet", "sideboard", "console", "cupboard", "drawer", "柜", "橱柜", "边柜", "电视柜"},
    "bookshelf": {"bookshelf", "shelf", "书架", "搁板架"},
    "countertop": {"countertop", "worktop", "台面"},
    "book": {"book", "booklet", "magazine", "notebook", "书", "小册子"},
    "box": {"box", "carton", "storage box", "storage bin", "箱", "盒"},
    "bag": {"bag", "pouch", "袋"},
    "chair": {"chair", "seat", "椅"},
    "table": {"table", "desk", "桌"},
    "desk": {"desk", "table", "办公桌", "书桌"},
    "globe": {"globe", "world globe", "地球仪"},
    "teddy bear": {"teddy bear", "stuffed animal", "plush toy", "toy", "玩具熊", "泰迪熊", "毛绒玩具"},
    "stuffed animal": {"teddy bear", "stuffed animal", "plush toy", "toy", "玩具熊", "泰迪熊", "毛绒玩具"},
    "plush toy": {"teddy bear", "stuffed animal", "plush toy", "toy", "玩具熊", "泰迪熊", "毛绒玩具"},
}


def normalize_category_label(raw: Any) -> str | None:
    """Clean and normalize a Qwen-produced canonical category label."""
    if not isinstance(raw, str):
        return None
    s = re.sub(r"[_/]+", " ", raw.strip().lower())
    s = re.sub(r"\s+", " ", s).strip(" -.,;:")
    if not s or s in {"null", "none", "unknown", "n/a", "other", "object", "item", "thing", "misc"}:
        return None
    # Canonicalize common variants
    aliases = {
        "3d-printer": "3d printer",
        "3 d printer": "3d printer",
        "microwave oven": "microwave",
        "countertop microwave": "microwave",
        "washing machine": "washer",
        "gas cooktop": "stove",
        "cooktop": "stove",
        "wall oven": "oven",
        "built-in oven": "oven",
        "cup noodle": "cup noodles",
        "instant noodle cup": "cup noodles",
        "instant cup noodles": "cup noodles",
        "wall mirror": "mirror",
        "floor mirror": "mirror",
        "throw pillow": "pillow",
        "television": "tv",
        "smart tv": "tv",
        "flat-screen tv": "tv",
    }
    return aliases.get(s, s)


def infer_category_from_qwen_text(
    fine_grained_name: str,
    name_zh: str,
    fallback_category: str,
) -> str:
    """Infer Qwen's authoritative category from `fine_grained_name` / `name_zh` for legacy profiles.

    Preserves `fallback_category` when Qwen's name semantically agrees with it (including known
    synonyms like `stove`/`cooktop`, `washer`/`washing machine`, `lamp`/`chandelier`), and overrides
    it whenever Qwen clearly identifies a different object type (e.g. `microwave` -> `3d printer`).
    """
    fb = normalize_category_label(fallback_category) or fallback_category.strip().lower()
    fg = (fine_grained_name or "").strip()
    fg_l = fg.lower()
    zh = (name_zh or "").strip()
    if not fg and not zh:
        return fb

    # 1. Check high-specificity override rules FIRST (check lowercase combined text so
    #    Chinese text inside either `fine_grained_name` or `name_zh` matches cleanly).
    zh_l = zh.lower()
    combined_l = f"{fg_l} {zh_l}"
    matched_cat: str | None = None
    for canon_cat, en_pats, zh_subs in _LEGACY_QWEN_CATEGORY_RULES:
        if any(re.search(pat, fg_l) for pat in en_pats) or any(sub in combined_l for sub in zh_subs):
            matched_cat = canon_cat
            break

    if matched_cat is None:
        return fb

    # Guard compound-noun edge cases where head noun already matches fallback
    if fb == "picture frame" and matched_cat == "poster" and ("frame" in fg_l or "相框" in zh or "框" in zh):
        return fb
    if fb == "book" and matched_cat == "poster" and ("booklet" in fg_l or "小册子" in zh):
        return fb
    if fb == "cabinet" and matched_cat == "shelf" and ("cabinet" in fg_l or "柜" in zh):
        return fb
    if fb == "bag" and matched_cat == "poster" and ("bag" in fg_l or "袋" in zh):
        return fb
    if fb == "painting" and matched_cat == "banner" and ("canvas" in fg_l or "print" in fg_l or "画" in zh):
        return fb
    if fb == "stove" and matched_cat == "oven" and ("burner" in fg_l or "range" in fg_l or "cooktop" in fg_l or "燃气灶" in zh):
        return fb

    syns = _CATEGORY_SYNONYMS.get(fb, {fb})
    if matched_cat in syns:
        return fb
    return matched_cat


def obb_world_wdh_cm(obj: ObjectInstance) -> tuple[float, float, float]:
    """Return physical (width_cm, depth_cm, height_cm) aligned with world +Z up."""
    R = obj.obb.rotation_matrix()
    e = obj.obb.extent_array()
    up_ax = int(np.argmax(np.abs(R[2, :])))
    h_cm = float(e[up_ax] * 100.0)
    horiz = sorted([float(e[i] * 100.0) for i in range(3) if i != up_ax], reverse=True)
    return horiz[0], horiz[1], h_cm


def obb_world_z_extent_m(obj: ObjectInstance) -> float:
    """Return full vertical span (meters) of the OBB projected onto world Z."""
    R = obj.obb.rotation_matrix()
    e = obj.obb.extent_array()
    return float(np.sum(np.abs(R[2, :]) * e))


def _estimate_scene_floor_z(scene_map: SceneMap) -> float:
    """Resolve the scene's actual floor elevation (meters) instead of assuming ARKit's z=-1.22m."""
    meta = scene_map.metadata or {}
    for key in ("stage5_floor_z_m", "z_floor_m"):
        val = meta.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    for st in scene_map.structures:
        if st.label == "floor" and st.polygon_3d:
            return float(np.median([p[2] for p in st.polygon_3d]))
    bottoms = [
        float(o.obb.center_array()[2] - 0.5 * obb_world_z_extent_m(o))
        for o in scene_map.objects
    ]
    if bottoms:
        return float(np.percentile(bottoms, 5))
    return 0.0


def compute_spatial_neighbors(
    scene_map: SceneMap,
    target_obj: ObjectInstance,
    max_neighbors: int = 4,
) -> list[str]:
    """Compute concise 3D spatial relationships from target_obj to its closest verified neighbors."""
    tc = target_obj.obb.center_array()
    z_ext = obb_world_z_extent_m(target_obj)
    z_bot = float(tc[2] - 0.5 * z_ext)
    z_floor = _estimate_scene_floor_z(scene_map)
    h_bot = z_bot - z_floor
    h_ctr = float(tc[2]) - z_floor

    dists: list[tuple[float, ObjectInstance]] = []
    for other in scene_map.objects:
        if other.instance_id == target_obj.instance_id:
            continue
        oc = other.obb.center_array()
        d = float(np.linalg.norm(oc - tc))
        if d <= 2.2:
            dists.append((d, other))
    dists.sort(key=lambda x: x[0])

    hints: list[str] = []
    if h_bot < 0.22:
        hints.append(f"height level: floor-standing (~{max(0.0, h_bot):.2f}m above floor)")
    elif h_ctr > 1.65:
        hints.append(f"height level: ceiling/upper-wall mounted (~{h_ctr:.2f}m above floor)")
    elif h_ctr > 0.72:
        hints.append(f"height level: countertop/desk/mid-wall elevation (~{h_ctr:.2f}m above floor)")
    else:
        hints.append(f"height level: low furniture/seat level (~{h_ctr:.2f}m above floor)")

    for d, other in dists[:max_neighbors]:
        oc = other.obb.center_array()
        dz = float(oc[2] - tc[2])
        rel = "at similar height next to"
        if dz > 0.30:
            rel = "below"
        elif dz < -0.30:
            rel = "above"
        hints.append(f"{rel} {other.instance_id} ({other.profile.category}, {d:.2f}m away)")
    return hints


def build_object_visual_prompt_images(
    bundle_path: Path,
    *,
    max_crops: int = 2,
    crop_target_size: int = 512,
) -> list[Image.Image]:
    """Build [1 context image with cyan corner brackets] + [up to 2 sharpest diverse close-up crops]."""
    bundle = json.loads(bundle_path.read_text())
    views = bundle.get("views", [])
    if not views:
        return []

    # Pick rank 0 for context + close-up 1, and widest-azimuth unclipped view for close-up 2
    selected = [views[0]]
    if max_crops >= 2 and len(views) > 1:
        az0 = float(views[0]["azim_deg"])
        rest = [v for v in views[1:] if not v.get("clipped", False)] or views[1:]
        best2 = max(
            rest,
            key=lambda v: min(abs(float(v["azim_deg"]) - az0), 360.0 - abs(float(v["azim_deg"]) - az0))
            * (float(v.get("area", 100)) ** 0.30)
            * (max(float(v.get("sharpness", 50.0)), 10.0) ** 0.45),
        )
        if best2["frame_idx"] != views[0]["frame_idx"]:
            selected.append(best2)

    images: list[Image.Image] = []

    # 1. Scene context image (2.3x padded around v0 with exact SAM 3 mask contour + crisp cyan brackets)
    v0 = selected[0]
    rgb0 = cv2.cvtColor(cv2.imread(v0["rgb_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H, W = rgb0.shape[:2]
    x0, y0, x1, y1 = [int(round(c)) for c in v0["xyxy"]]
    bw, bh = max(20, x1 - x0), max(20, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    pad_w, pad_h = int(max(bw * 1.25, 110)), int(max(bh * 1.25, 90))
    rx0, ry0 = max(0, int(cx - pad_w)), max(0, int(cy - pad_h))
    rx1, ry1 = min(W, int(cx + pad_w)), min(H, int(cy + pad_h))
    ctx = rgb0[ry0:ry1, rx0:rx1].copy()
    col = (0, 235, 255)
    # Overlay subtle cyan mask tint + crisp mask outline when exact 2D mask is available so VLM
    # identifies the exact segmented object rather than items resting on/in front of it.
    mask_p_raw = v0.get("mask_path")
    if mask_p_raw:
        mp = Path(str(mask_p_raw))
        if mp.is_file():
            m_raw = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m_raw is not None:
                if m_raw.shape[:2] != (H, W):
                    m_raw = cv2.resize(m_raw, (W, H), interpolation=cv2.INTER_NEAREST)
                m_crop = m_raw[ry0:ry1, rx0:rx1] > 127
                if int(m_crop.sum()) >= 20:
                    tint = np.array(col, dtype=np.float32)
                    ctx_f = ctx.astype(np.float32)
                    ctx_f[m_crop] = 0.84 * ctx_f[m_crop] + 0.16 * tint
                    ctx = np.clip(ctx_f, 0, 255).astype(np.uint8)
                    contours, _ = cv2.findContours(
                        m_crop.astype(np.uint8) * 255,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    if contours:
                        thickness = max(2, int(round(max(ctx.shape[:2]) / 260.0)))
                        cv2.drawContours(ctx, contours, -1, col, thickness, cv2.LINE_AA)
    # Draw subtle cyan corner brackets around the exact target object inside context crop
    bx0, by0, bx1, by1 = x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0
    L = max(8, min(22, int(0.2 * min(bw, bh))))
    for px, py, dx, dy in ((bx0, by0, L, L), (bx1, by0, -L, L), (bx0, by1, L, -L), (bx1, by1, -L, -L)):
        cv2.line(ctx, (px, py), (px + dx, py), col, 2, cv2.LINE_AA)
        cv2.line(ctx, (px, py), (px, py + dy), col, 2, cv2.LINE_AA)
    ctx_pil = Image.fromarray(ctx)
    ctx_pil.thumbnail((448, 448), Image.Resampling.LANCZOS)
    images.append(ctx_pil)

    # 2. Close-up unmasked tight crops (1.14x padded) so fine details & OCR text stay razor-clear
    for v in selected[:max_crops]:
        rgb = rgb0 if v["rgb_path"] == v0["rgb_path"] else cv2.cvtColor(cv2.imread(v["rgb_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        Hv, Wv = rgb.shape[:2]
        ux0, uy0, ux1, uy1 = [int(round(c)) for c in v["xyxy"]]
        uw, uh = max(16, ux1 - ux0), max(16, uy1 - uy0)
        ucx, ucy = 0.5 * (ux0 + ux1), 0.5 * (uy0 + uy1)
        px, py = int(uw * 0.58), int(uh * 0.58)
        cx0, cy0 = max(0, int(ucx - px)), max(0, int(ucy - py))
        cx1, cy1 = min(Wv, int(ucx + px)), min(Hv, int(ucy + py))
        crop = Image.fromarray(rgb[cy0:cy1, cx0:cx1])
        # Gently upscale small/medium crops so VLM vision encoder resolves small logos & OCR cleanly
        if max(crop.size) < 448:
            scale = 448.0 / max(1, max(crop.size))
            crop = crop.resize((int(round(crop.width * scale)), int(round(crop.height * scale))), Image.Resampling.LANCZOS)
        elif max(crop.size) > crop_target_size:
            crop.thumbnail((crop_target_size, crop_target_size), Image.Resampling.LANCZOS)
        images.append(crop)

    return images


def parse_vlm_json(raw_text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from VLM output (handles code fences or stray think tags)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


class QwenVLObjectProfiler:
    """Local Hugging Face Transformers VLM profiler supporting Qwen4 / Qwen3.5 / Qwen3-VL / Qwen2.5-VL."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "cuda",
        *,
        device_map: str | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_dir = Path(model_dir)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            trust_remote_code=trust_remote_code,
        )
        load_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "dtype": torch.bfloat16,
            "trust_remote_code": trust_remote_code,
        }
        if device_map is not None:
            load_kwargs["device_map"] = device_map
            self.model = AutoModelForImageTextToText.from_pretrained(str(self.model_dir), **load_kwargs).eval()
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(str(self.model_dir), **load_kwargs).to(device).eval()

    @torch.inference_mode()
    def profile_object(
        self,
        obj: ObjectInstance,
        images: list[Image.Image],
        spatial_hints: list[str],
        *,
        max_new_tokens: int = 420,
    ) -> tuple[dict[str, Any], str]:
        user_text = build_stage3_user_prompt(obj, spatial_hints, len(images))
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": user_text})
        messages = [
            {"role": "system", "content": STAGE3_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

        # Qwen4 reference processor prefers tokenize=True with reasoning_effort="off";
        # Qwen3.5 / Qwen3-VL uses apply_chat_template(tokenize=False, enable_thinking=False) + processor(...)
        inputs = None
        try:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                reasoning_effort="off",
                enable_thinking=False,
            )
        except (TypeError, ValueError, KeyError):
            tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            try:
                prompt_str = self.processor.apply_chat_template(messages, enable_thinking=False, **tpl_kwargs)
            except TypeError:
                prompt_str = self.processor.apply_chat_template(messages, **tpl_kwargs)
            inputs = self.processor(text=[prompt_str], images=images, return_tensors="pt", padding=True)

        target_dev = next(self.model.parameters()).device
        inputs = {k: v.to(target_dev) if hasattr(v, "to") else v for k, v in inputs.items()}
        gen_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
        prompt_len = inputs["input_ids"].shape[1]
        raw_out = self.processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()
        parsed = parse_vlm_json(raw_out)
        return parsed, raw_out


def build_stage3_user_prompt(obj: ObjectInstance, spatial_hints: list[str], num_images: int) -> str:
    """Format grounded 3D dimensions & neighbor hints for Stage 3 VLM profiling."""
    w_cm, d_cm, h_cm = obb_world_wdh_cm(obj)
    raw_sam3 = str((obj.extra or {}).get("sam3_category") or obj.profile.category)
    return (
        f"Target instance ID: {obj.instance_id}\n"
        f"Unverified 2D detector hint (often wrong on similar-shaped objects — judge strictly from images): {raw_sam3}\n"
        f"Measured 3D physical size: {w_cm:.0f} cm × {d_cm:.0f} cm × {h_cm:.0f} cm (W×D×H)\n"
        f"3D spatial context:\n- " + "\n- ".join(spatial_hints) + "\n\n"
        f"Image 1 is the scene context (exact target 2D mask highlighted by cyan outline, light cyan tint, and corner brackets). "
        f"Images 2-{num_images} are unmasked close-up crops of the target from different views.\n"
        f"Identify ONLY the object inside the cyan mask outline, determine its validity (`is_valid_object`), true `category`, "
        f"supporting furniture/surface (`supported_by_category`, `support_relation`), and fine-grained attributes, and output ONLY the required JSON object."
    )


def _pil_to_data_url(im: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class OpenAIVLMObjectProfiler:
    """OpenAI-compatible HTTP VLM profiler (works with local vLLM / SGLang serving Qwen4-35B-A3B-FP8)."""

    def __init__(
        self,
        api_base: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        reasoning_effort: str = "off",
        timeout_s: float = 180.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s

    def profile_object(
        self,
        obj: ObjectInstance,
        images: list[Image.Image],
        spatial_hints: list[str],
        *,
        max_new_tokens: int = 1024,
    ) -> tuple[dict[str, Any], str]:
        user_text = build_stage3_user_prompt(obj, spatial_hints, len(images))
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _pil_to_data_url(im)}} for im in images
        ]
        content.append({"type": "text", "text": user_text})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": STAGE3_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {
                "reasoning_effort": self.reasoning_effort,
                "enable_thinking": self.reasoning_effort != "off",
            },
        }
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        # Bypass any shell HTTP proxy for local serving endpoints
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        raw_out = str(msg.get("content") or "").strip()
        if not raw_out and msg.get("reasoning_content"):
            raw_out = str(msg["reasoning_content"]).strip()
        parsed = parse_vlm_json(raw_out)
        return parsed, raw_out


def apply_profile_update(obj: ObjectInstance, parsed: dict[str, Any], model_name: str) -> None:
    """Update ObjectInstance.profile and extra cleanly from parsed Stage 3 JSON.

    Qwen's category label is authoritative and overrides SAM 3's initial detection category,
    while SAM 3's original category is preserved in `obj.extra["sam3_category"]` for provenance.
    """
    if not parsed:
        return
    p = obj.profile
    obj.extra = dict(obj.extra or {})
    if "sam3_category" not in obj.extra and p.category:
        obj.extra["sam3_category"] = p.category

    fg_name = str(parsed.get("fine_grained_name") or "").strip()
    if fg_name:
        p.fine_grained_name = fg_name
    name_zh = str(parsed.get("name_zh") or obj.extra.get("name_zh") or "").strip()

    # Authoritative category resolution: prefer Qwen's explicit `category`, fallback to inferring
    # from Qwen's `fine_grained_name` / `name_zh` for legacy Stage 3 outputs without `category`.
    qwen_cat = normalize_category_label(parsed.get("category"))
    if qwen_cat is None:
        qwen_cat = infer_category_from_qwen_text(p.fine_grained_name, name_zh, p.category)
    if qwen_cat:
        p.category = qwen_cat
        obj.extra["semantic_group"] = qwen_cat
        obj.extra["category_source"] = f"stage3_{model_name}"
        sam3_cat = str(obj.extra.get("sam3_category") or "").strip().lower()
        if sam3_cat and sam3_cat != qwen_cat.lower():
            obj.extra["category_overridden_from_sam3"] = True

    brand = parsed.get("brand")
    if isinstance(brand, str) and brand.strip().lower() not in {"", "null", "none", "unknown", "n/a"}:
        p.brand = brand.strip()
    else:
        p.brand = None
    contents = parsed.get("contents")
    if isinstance(contents, str) and contents.strip().lower() not in {"", "null", "none", "n/a"}:
        p.contents = contents.strip()
    vol = parsed.get("volume_estimate")
    if isinstance(vol, str) and vol.strip():
        p.volume_estimate = vol.strip()
    ocr = parsed.get("ocr_text")
    if isinstance(ocr, list):
        p.ocr_text = [str(s).strip() for s in ocr if str(s).strip()]
    colors = parsed.get("color")
    if isinstance(colors, list):
        p.color = [str(c).strip() for c in colors if str(c).strip()]
    elif isinstance(colors, str) and colors.strip():
        p.color = [colors.strip()]
    mat = parsed.get("material")
    if isinstance(mat, list):
        p.material = ", ".join(str(m).strip() for m in mat if str(m).strip())
    elif isinstance(mat, str) and mat.strip():
        p.material = mat.strip()
    state = parsed.get("state")
    if isinstance(state, str) and state.strip():
        p.state = state.strip()
    spat = parsed.get("spatial_relation")
    if isinstance(spat, str) and spat.strip():
        p.spatial_relation = spat.strip()
    desc = parsed.get("description")
    if isinstance(desc, str) and desc.strip():
        p.description = desc.strip()
    fvi = parsed.get("front_view_image_index")
    if isinstance(fvi, int) and fvi >= 0:
        p.front_view_image_index = fvi
    p.source = f"stage3_{model_name}"

    mob = str(parsed.get("mobility") or "").strip().lower()
    if mob == "movable":
        mob = "dynamic"
    if mob in {"static", "semi_static", "dynamic"}:
        obj.mobility = mob  # type: ignore[assignment]

    if parsed.get("name_zh"):
        obj.extra["name_zh"] = str(parsed["name_zh"]).strip()
    if parsed.get("description_zh"):
        obj.extra["description_zh"] = str(parsed["description_zh"]).strip()

    # Structured Stage 3 validity & physical support relation metadata (used by Stage 3 filtering & support recall)
    raw_valid = parsed.get("is_valid_object")
    if isinstance(raw_valid, bool):
        obj.extra["stage3_is_valid_object"] = raw_valid
    elif isinstance(raw_valid, str):
        obj.extra["stage3_is_valid_object"] = raw_valid.strip().lower() not in {"false", "no", "0"}
    else:
        obj.extra.setdefault("stage3_is_valid_object", True)

    sup_cat = normalize_category_label(parsed.get("supported_by_category"))
    if sup_cat:
        obj.extra["supported_by_category"] = sup_cat
    elif "supported_by_category" in parsed and parsed.get("supported_by_category") is None:
        obj.extra["supported_by_category"] = None

    raw_rel = str(parsed.get("support_relation") or "").strip().lower().replace(" ", "_")
    if raw_rel in {"on", "inside", "mounted_on", "leaning_against", "standing_on_floor"}:
        obj.extra["support_relation"] = raw_rel
    elif raw_rel in {"resting_on", "placed_on", "sitting_on", "on_top_of"}:
        obj.extra["support_relation"] = "on"
    elif raw_rel in {"in", "within", "stored_in", "stored_inside"}:
        obj.extra["support_relation"] = "inside"
    elif raw_rel in {"floor", "on_floor"}:
        obj.extra["support_relation"] = "standing_on_floor"
    elif raw_rel in {"wall", "on_wall", "hung_on"}:
        obj.extra["support_relation"] = "mounted_on"

    obj.extra["stage3_profiled"] = True


def reconcile_scene_map_categories(scene_map: SceneMap) -> list[dict[str, str]]:
    """Reconcile stale SAM 3 `profile.category` values in an existing SceneMap using Qwen's labels.

    Preserves `sam3_category` in `obj.extra`, skips structural Stage 5 fixtures, and keeps any
    category that a user already explicitly changed away from SAM 3 in the Web Studio.
    """
    changes: list[dict[str, str]] = []
    for obj in scene_map.objects:
        ex = dict(obj.extra or {})
        if ex.get("stage5_fixture"):
            continue
        p = obj.profile
        is_qwen = bool(ex.get("stage3_profiled")) or str(p.source or "").startswith("stage3_")
        if not is_qwen and not ex.get("user_edited"):
            continue

        cur_cat = (p.category or "").strip().lower()
        # Preserve original SAM 3 category before any override
        orig_sam3 = str(
            ex.get("sam3_category")
            or (ex.get("original_profile") or {}).get("profile", {}).get("category")
            or cur_cat
        ).strip().lower()

        # If user manually edited the category to something other than SAM 3's label, respect it!
        if ex.get("user_edited") and cur_cat and orig_sam3 and cur_cat != orig_sam3:
            continue

        fg = (p.fine_grained_name or "").strip()
        zh = str(ex.get("name_zh") or "").strip()
        inferred = infer_category_from_qwen_text(fg, zh, cur_cat)
        if inferred and inferred != cur_cat:
            ex.setdefault("sam3_category", orig_sam3 or cur_cat)
            p.category = inferred
            ex["semantic_group"] = inferred
            ex["category_source"] = p.source or "stage3_qwen"
            ex["category_overridden_from_sam3"] = True
            # Also refresh saved `original_profile` category snapshot if it was still stale SAM 3
            if isinstance(ex.get("original_profile"), dict) and isinstance(ex["original_profile"].get("profile"), dict):
                op_prof = ex["original_profile"]["profile"]
                op_zh = str(ex["original_profile"].get("name_zh") or "")
                op_fg = str(op_prof.get("fine_grained_name") or "")
                op_inf = infer_category_from_qwen_text(op_fg, op_zh, str(op_prof.get("category") or ""))
                if op_inf:
                    op_prof["category"] = op_inf
            obj.extra = ex
            changes.append(
                {
                    "instance_id": obj.instance_id,
                    "old_category": cur_cat,
                    "new_category": inferred,
                    "fine_grained_name": fg,
                    "name_zh": zh,
                }
            )
    return changes
