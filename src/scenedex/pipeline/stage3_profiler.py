"""Stage 3: 3D-grounded fine-grained multimodal semantic profiling with Qwen3.5 / Qwen-VL."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from scenedex.schema import ObjectInstance, ObjectProfile, SceneMap

STAGE3_SYSTEM_PROMPT = """You are a meticulous 3D indoor scene understanding & product recognition expert for a universal semantic SLAM system.
You are given multiple real camera images of ONE specific 3D object instance (first image shows the object in scene context highlighted by a thin cyan corner bracket; subsequent images are close-up crops from different camera angles) together with its measured 3D physical dimensions and nearby 3D map neighbors.

Return ONLY a single valid JSON object (no markdown fences, no commentary) with EXACTLY these keys:
{
  "fine_grained_name": "concise specific English object name (2-6 words, e.g. 'Black Retro Countertop Microwave', 'Two-Tier Smoked Glass Coffee Table', 'High-Visibility Security Vest')",
  "name_zh": "concise natural Chinese object name (e.g. '黑色复古台式微波炉', '双层烟灰玻璃茶几', '反光安保背心')",
  "brand": "exact brand or maker name ONLY if clearly readable or unmistakable, otherwise null",
  "contents": "visible contents, items on/inside, screen content, or artwork subject if applicable, otherwise null",
  "volume_estimate": "brief realistic size/capacity spec grounded in the provided 3D cm dimensions (e.g. '~20L compact countertop microwave (46×25×26 cm)')",
  "ocr_text": ["list of exact clearly readable text/words/logos on the object; empty list [] if none are legible"],
  "color": ["1 to 3 concise color descriptors, e.g. 'matte black', 'chrome silver'"],
  "material": "primary physical materials (e.g. 'smoked tempered glass, brushed chrome metal')",
  "state": "brief observable physical/functional state (e.g. 'door closed, bowls resting on top', 'powered on displaying fireplace', 'draped over dining chair')",
  "spatial_relation": "concise grounded spatial relation in English referencing room surface and nearby objects",
  "mobility": "one of: static (built-in/mounted fixture like sink, oven, stove, radiator, cabinet, range hood, wall clock, TV, curtain) | semi_static (heavy furniture/appliances like sofa, table, microwave, toaster, printer, speaker, potted plant) | dynamic (easily carried everyday items like book, jacket, pillow, towel, box, cup)",
  "description": "1-2 concise factual sentences describing this specific object instance in English",
  "description_zh": "1-2 句简洁客观的中文细粒度描述（包含外观、材质、状态与位置）",
  "front_view_image_index": 0
}

Rules:
- NEVER invent or hallucinate brand names or OCR text from device shape or category priors alone. Read each visible letter directly from the pixels; if the letters are too blurry or uncertain to spell accurately, use null / [].
- Do not blindly trust the initial coarse category if the visual evidence clearly shows a more accurate object type (e.g., an artificial Christmas tree instead of a potted plant, a security vest instead of a jacket, or a wall mirror instead of a cabinet).
- Be specific! Prefer 'Black Retro Countertop Microwave' over 'microwave', 'High-Visibility Security Vest' over 'jacket', 'Four-Burner Stainless Gas Cooktop' over 'stove'.
- Base `volume_estimate` on the measured 3D physical extents provided in the prompt.
- Output strict valid JSON only."""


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


def compute_spatial_neighbors(
    scene_map: SceneMap,
    target_obj: ObjectInstance,
    max_neighbors: int = 4,
) -> list[str]:
    """Compute concise 3D spatial relationships from target_obj to its closest verified neighbors."""
    tc = target_obj.obb.center_array()
    z_ext = obb_world_z_extent_m(target_obj)
    z_bot = float(tc[2] - 0.5 * z_ext)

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
    if z_bot < -1.05:
        hints.append("height level: floor-standing (~floor z=-1.22m)")
    elif tc[2] > 0.45:
        hints.append("height level: ceiling/upper-wall mounted")
    elif tc[2] > -0.45:
        hints.append("height level: countertop/mid-wall elevation")
    else:
        hints.append("height level: low furniture/seat level")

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

    # 1. Scene context image (2.3x padded around v0 with crisp thin cyan target brackets)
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
    # Draw subtle cyan corner brackets around the exact target object inside context crop
    bx0, by0, bx1, by1 = x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0
    L = max(8, min(22, int(0.2 * min(bw, bh))))
    col = (0, 235, 255)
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
    return (
        f"Target instance ID: {obj.instance_id}\n"
        f"Initial coarse category: {obj.profile.category}\n"
        f"Measured 3D physical size: {w_cm:.0f} cm × {d_cm:.0f} cm × {h_cm:.0f} cm (W×D×H)\n"
        f"3D spatial context:\n- " + "\n- ".join(spatial_hints) + "\n\n"
        f"Image 1 is the scene context (target marked by thin cyan corner brackets). "
        f"Images 2-{num_images} are close-up crops of the target from different views.\n"
        f"Analyze the target object carefully and output ONLY the required JSON object."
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
    """Update ObjectInstance.profile and extra cleanly from parsed Stage 3 JSON."""
    if not parsed:
        return
    p = obj.profile
    fg_name = str(parsed.get("fine_grained_name") or "").strip()
    if fg_name:
        p.fine_grained_name = fg_name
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

    obj.extra = dict(obj.extra or {})
    if parsed.get("name_zh"):
        obj.extra["name_zh"] = str(parsed["name_zh"]).strip()
    if parsed.get("description_zh"):
        obj.extra["description_zh"] = str(parsed["description_zh"]).strip()
    obj.extra["stage3_profiled"] = True
