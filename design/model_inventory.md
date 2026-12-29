# SceneDex（场景图鉴）模型资产整理与候选模型准备清单

> 整理日期：2026-12-28
> 路径约定：所有模型统一通过相对路径挂载到 `playground/Pretrained/`（已在 `.gitignore` 中忽略），复用 `../3pt` 的权重优先使用相对软链接避免重复占用磁盘；新增 HuggingFace 权重默认走 `hf-mirror`（不走代理），DINOv3 默认走 ModelScope 或复用已有本地路径。

---

## 1. 已就绪的本地模型资产（复用 `../3pt`）

经核查，`../3pt`（**Metric6D** 仓库，BOP-Classic-Core Pure RGB #1 & XYZ-IBD World #1，可直接作为 **FoundationPose 的更强替代**）已经包含 SceneDex 多个核心模块的高精度权重：

| 模型名称 | 对应 SceneDex 阶段 | 大小 | 源相对路径 | 项目内挂载路径 | 状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **SAM 3** (`Sam3VideoModel`) | Stage 2a：开放词汇概念分割 + 视频跨帧跟踪 | 3.3 GB | `../3pt/playground/Pretrained/sam3` | `playground/Pretrained/sam3` | ✅ 已软链就绪 |
| **DINOv3 ViT-S/16** | Stage 2c：轻量视觉外观特征 | 83 MB | `../3pt/playground/Pretrained/dinov3-vits16-pretrain-lvd1689m` | `playground/Pretrained/dinov3-vits16-pretrain-lvd1689m` | ✅ 已软链就绪 |
| **DINOv3 ViT-B/16** | Stage 2c：中等视觉外观特征 | 327 MB | `../3pt/playground/Pretrained/dinov3-vitb16-pretrain-lvd1689m` | `playground/Pretrained/dinov3-vitb16-pretrain-lvd1689m` | ✅ 已软链就绪 |
| **DINOv3 ViT-L/16** | Stage 2c：跨视角实例聚类主力特征 | 1.2 GB | `../3pt/playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m` | `playground/Pretrained/dinov3-vitl16-pretrain-lvd1689m` | ✅ 已软链就绪 |
| **DINOv3 ViT-H+/16** | Stage 2c：最高精度外观特征 | 3.2 GB | `../3pt/playground/Pretrained/dinov3-vith16plus-pretrain-lvd1689m` | `playground/Pretrained/dinov3-vith16plus-pretrain-lvd1689m` | ✅ 已软链就绪 |
| **Metric6D-Omni-HPlus** (`Soup` / `v3`) | Stage 4：零样本 6DoF 位姿估计与跟踪（替代 FoundationPose） | 2.3 GB × 2 | `../3pt/result/metric6d_omni_hplus_export/` | 直接通过 `../3pt` 调用 | ✅ 已就绪 |
| **Metric6D-Base / Omni-Base** | Stage 4：轻量 6DoF 位姿估计 | 326–647 MB | `../3pt/result/metric6d_*_export/` | 直接通过 `../3pt` 调用 | ✅ 已就绪 |
| **MobileCLIP2-B** (TorchScript) | 轻量图文对齐基线 | 243 MB | `../3pt/mobileclip2_b.ts` | 直接通过 `../3pt` 调用 | ✅ 已就绪 |

> **关键协同点**：`TRELLIS.2` / `SAM 3D Objects` 对日常物体补全 3D Mesh 后，可以直接喂给 `../3pt` 的 **Metric6D** 做毫米级 6DoF 位姿精修与跨帧跟踪（包括透明/反光饮料瓶），形成闭环！

---

## 2. 需要新准备的候选模型（非 Gated，走 `hf-mirror` 直下）

以下权重在 HuggingFace 上均为公开免审批（`gated=False`），通过 `HF_ENDPOINT=https://hf-mirror.com`（关闭代理）下载至 `playground/Pretrained/`：

| 优先级 | 模型仓库 ID | 对应阶段 | 预估大小 | 本地目标目录 | 说明 |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **P0 核心** | `Qwen/Qwen4-35B-A3B-FP8` | Stage 2b + Stage 3（动态词表发现 + 细粒度品牌/OCR 档案） | 60.2 GB | `playground/Pretrained/Qwen4-35B-A3B-FP8` | 2026-12 最新原生多模态 MoE（3B 激活，1M 上下文，Blackwell 原生 FP8） |
| **P0 核心** | `google/siglip2-so400m-patch16-naflex` | Stage 2c（开放词汇图文检索向量） | 4.6 GB | `playground/Pretrained/siglip2-so400m-patch16-naflex` | Google 最新 SigLIP 2，多语种 + NaFlex 原生分辨率 |
| **P0 核心** | `manycore-research/SpatialLM1.1-Llama-1B` | Stage 5a（点云建筑结构：墙/门/窗/家具布局） | 5.4 GB | `playground/Pretrained/SpatialLM1.1-Llama-1B` | 室内点云结构化布局解析主力 |
| **P1 拓展** | `facebook/map-anything-apache` | Stage 1（纯 RGB 视觉米级 3D 重建基座） | 4.9 GB | `playground/Pretrained/map-anything-apache` | Apache 2.0 通用多视角几何基座 |
| **P1 拓展** | `depth-anything/DA3-LARGE-1.1` | Stage 1（单目/多视角深度与射线估计） | 1.6 GB | `playground/Pretrained/DA3-LARGE-1.1` | Depth Anything 3 最新 1.1 轻量高精版 |
| **P1 拓展** | `microsoft/TRELLIS.2-4B` | Stage 4（单图生成完整 3D Mesh + PBR，可喂给 Metric6D） | 16.2 GB | `playground/Pretrained/TRELLIS.2-4B` | 开源高保真 3D 物体几何生成 |
| **P2 可选** | `tencent/Hunyuan3D-2mv` | Stage 4（多视角特写图生成 3D Mesh 备选） | 29.6 GB | `playground/Pretrained/Hunyuan3D-2mv` | 按需下载 |

---

## 3. 需要 HuggingFace 登录与人工审批的候选模型（Gated）

以下 Meta 模型在 HuggingFace 上标记为 `gated=manual`，需先在 HuggingFace 网页端登录并点击 **Agree & Access** 后再拉取（下载前需确认本地 HF Token 已获批）：

| 模型仓库 ID | 对应阶段 | 预估大小 | 实测状态（2026-12-28） | 与已有模型的替代关系 |
| :--- | :--- | :---: | :---: | :--- |
| `facebook/sam3.1` | Stage 2a（SAM 3 多目标联合跟踪 7× 提速升级版） | 3.5 GB | ❌ `403 GatedRepoError`（需申请） | 当前已有 `sam3` 本地权重可直接先跑 |
| `facebook/sam-3d-objects` | Stage 4（单图杂乱场景 3D 形状 + 布局） | 13.2 GB | ❌ `403 GatedRepoError`（需申请） | 可先用免审批的 `TRELLIS.2-4B` + `Metric6D` |
| `facebook/loopmap` | Stage 1（循环 VGGT-Ω 纯视觉 SfM/SLAM） | 4.6 GB | ❌ `403 GatedRepoError`（需申请） | 可先用免审批的 `map-anything-apache` / `DA3-LARGE-1.1` |

---

## 4. 一键准备命令

```bash
# 仅准备 P0/P1 轻量级核心模型（~16.5 GB，不含 60GB Qwen4 与 16GB TRELLIS.2）
uv run python scripts/prepare_models.py --group light

# 准备全量 P0 + P1（包含 Qwen4-35B-A3B-FP8 与 TRELLIS.2-4B，建议在 tmux 会话中运行）
tmux new-session -d -s scenedex_models "uv run python scripts/prepare_models.py --group core"

# 检查所有本地已链接及已下载模型状态
uv run python scripts/prepare_models.py --status
```
