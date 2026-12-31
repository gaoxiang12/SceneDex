# SceneDex（场景图鉴）

**SceneDex（场景图鉴）** 是一个通用、**Model-Free** 的开放词汇 3D 实例级场景建图与理解系统（支持离线 RGB-D 扫描与手机纯视觉视频）。

在传统视觉 SLAM 稠密几何重建（点云 / Mesh / 3DGS）的基础上，SceneDex 自动构建包含 **完整 3D 物体网格与 6DoF 位姿 + 3D OBB + 多模态细粒度物体档案（名称、品牌、OCR、颜色、材质、内容物、状态、空间关系）+ 建筑结构平面 + 地面矢量线条** 的分层场景图，并配套 **3D 语义场景地图工作室（交互浏览与在线编辑）** 与 **Viser 3D 地图浏览器**。

---

## 在线体验与免费上传试建（零安装）

- 📱 **[在线上传手机视频 · 自动 3D 重建（免注册 · 匿名可用）](http://47.103.220.190:8090/upload)**：直接用手机或电脑浏览器上传 MP4 / MOV / WebM 扫描视频（单视频上限 **150 MB**，后台自动排队重建），支持实时查看排队进度；重建完成后自动生成**仅你本人可见的私密 3D 场景链接**，可在线漫游并一键下载便携 `.zip` 地图包（在线产物保留 **72 小时**，下载 `.zip` 后可随时拖入下方 GitHub Pages 查看器永久离线回看）。
- 🌐 **[在线交互式 3D Demo（GitHub Pages）](https://gaoxiang12.github.io/SceneDex/)**：无需安装环境，直接在浏览器中 360° 漫游精选重建场景、查看细粒度物体档案与整屋估值、联动回放原始实拍视频；同时支持点击顶部 **「打开地图包」** 或直接**拖拽本地 `.zip` 地图包**到网页零安装离线查看（纯浏览器本地解包，文件不上传）。
- 💬 *若在线队列临时已满或需要提交 > 150 MB 的大视频，也可通过 [GitHub Issue 视频试建表单](https://github.com/gaoxiang12/SceneDex/issues/new?template=video_reconstruction_request.yml) 提交网盘链接。*

---

## 完整流水线演示（Pipeline Demo）

[![SceneDex 完整流水线演示](demo/pipeline_demo_preview.gif)](https://github.com/gaoxiang12/SceneDex/releases/download/demo-v1/scenedex_pipeline_demo.mp4)

> ▶ **[点击观看 / 下载完整 1080p 高清带配乐演示视频（1 分 53 秒）](https://github.com/gaoxiang12/SceneDex/releases/download/demo-v1/scenedex_pipeline_demo.mp4)**（或前往 [Release `demo-v1`](https://github.com/gaoxiang12/SceneDex/releases/tag/demo-v1) 获取）  
> 基于实景 `42446540`（客厅 + 餐厅 + 厨房 · 27.4 m²），完整展示 **原始扫描视频 → Stage 1 稠密点云/3DGS → Stage 2 开放词汇分割与 3D 聚类 → Stage 4 Model-Free 3D 网格与 6DoF → Stage 3 Qwen4 细粒度档案与 Stage 5 建筑一体化 → 3D 场景图鉴工作室交互浏览** 全流程。

---

## SceneDex 的使用方法

- **灵活采集输入**：首先准备一段场景扫描视频——**用手机直接拍摄即可**（MP4 / MOV）；有条件时也可以使用机器人或 iPhone / iPad LiDAR 采集激光 / 深度 + 图像数据，同时原生支持 **ARKitScenes** 与 **TUM RGB-D** 数据集。
- **稠密 3D 几何重建**：SceneDex 能像传统视觉 SLAM 那样输出米级相机轨迹、稠密点云、表面网格以及 3D Gaussian Splatting（3DGS）高保真重建结果。
- **Model-Free 场景图鉴构建**：经过 SceneDex 处理后，你会得到场景中绝大多数物体的 3D 结构信息（完整 3D 网格与 3D OBB）、精确 3D 位置与姿态、类别以及细粒度语义档案（品牌、OCR 文字、材质、状态与空间关系），并自动提取墙面、门窗、地面矢量线等建筑骨架，共同构成一份结构化的「场景图鉴」。**全程 Model-Free，无需提前准备任何物体的 3D CAD 模型。**
- **在线查看与图鉴编辑**：通过内置的 3D Web 工作室，可在浏览器中自由漫游场景、点选任意物体查看多视角特写与 AI 生成的详细档案，并对名称、类别、品牌、OCR、描述等信息进行实时修改、一键恢复原始 AI 标注、移除误检，修改直接写回 `scene_graph.json` 并支持导出。
- **面向 Agent 的空间语义查询**：所有实例的 3D 坐标、物理尺寸、语义属性与邻接关系均以统一的 `scene_graph.json` 落盘，既可通过 Python SDK 直接检索，也可对接 LLM / 具身智能 Agent 回答自然语言空间问题，例如：*「房间里有多少张桌子？把最近的可乐瓶位置找出来」*（自然语言 Agent 问答封装接口持续完善中）。

---

## 分层场景地图表示

SceneDex 将真实室内环境解耦为 4 个统一在世界坐标系（重力方向对齐 `+Z`）下的结构化层级：

| 层级 | 表达对象 | 存储形式 | 作用 |
| :--- | :--- | :--- | :--- |
| **L0 底层几何层** | 全局三维表面与视觉外观 | 相机关键帧位姿 + 稠密点云 / Mesh / 3DGS（`.ply`） | 提供米级几何基准与真实感底图 |
| **L1 建筑结构层** | 墙面、地面、天花板、门、窗、嵌入式立面 | 带边界的 3D 平面多边形（`StructurePlane`）+ 一体化 GLB | 刻画室内长程静态骨架与房间拓扑 |
| **L2 地面矢量层** | 墙地交线、可行走路径、区域/标线边界 | 贴合地面的 3D 折线（`GroundPolyline`） | 辅助导航、避障与平面布局表达 |
| **L3 物体实例层** | 家具、家电、日常物品、货架商品等 | 实例 ID + 3D OBB + 完整 3D Mesh / 6DoF 位姿 + 细粒度 JSON 档案 + 多视角截图 | 支撑图鉴浏览、在线编辑与细粒度空间查询 |

---

## SceneDex 用到的模型

SceneDex 默认采用统一线性 **Stage 1 → Stage 6** 离线建图流水线，各阶段核心模型与职责如下（模型权重统一存放在 `playground/Pretrained/`）：

| 流水线阶段 | 核心模型 / 工具 | 主要职责 | 说明 |
| :--- | :--- | :--- | :--- |
| **Stage 1 · 几何重建与建筑壳体** | **DA3-LARGE-1.1**（纯视频）/ RGB-D 融合 + **`manycore-research/SpatialLM1.1-Llama-1B`** | 相机位姿估计、稠密点云融合，并提前解析正交墙体、地面、天花板与门窗建筑壳体 | 所有输入源统一输出世界坐标系（`+Z` 朝上）稠密点云与已验证房间壳体 |
| **Stage 2 · 开放词汇初检与图包抽取** | **`SAM 3`** + **`DINOv3`**（`facebook/dinov3-vitl16-pretrain-lvd1689m`） | 开放词汇 2D 实例分割、跨视角 3D 实例聚类，并抽取每实例多视角掩码与上下文图包 | 无需固定闭集词表，支持 `--extra-prompts` 自由扩展类别 |
| **Stage 3 · 前置 Qwen4 定类、关系补检与空间推理** | **`Qwen/Qwen4-35B-A3B-FP8`** + 定向 **`SAM 3`** | ① 叠加 SAM 3 掩码轮廓逐物权威定类、过滤背景假阳性并提取 `supported_by_category` 支撑关系；② 三重门控（语义支撑 + 3D 悬空 + 下方点云）触发定向 SAM 3 补检/增强缺失支撑家具；③ 结合房间壳体执行同物合并与非模态靠墙补全 | 在进入 3D 生成前即修正错类、清理噪点并补齐漏检主家具，直接赋能 Stage 4 脚手架与定位 |
| **Stage 4 · 3D 精模重建、6DoF 定位与外观烘焙** | **Hybrid-A**（`Hunyuan3D-Omni` bbox/脚手架 + `TripoSG` 回退）+ **`Metric6D`** + **`SigLIP 2`** | 携带 Stage 3 权威类别与非模态/脚手架先验生成 360° 完整水密 3D 网格，经 Metric6D 多视角公制 6DoF 校准、SigLIP 2 五门控 QA 与外观/HD UV 烘焙 | 无需预先准备 CAD 模型，自动共享同款家具原型 |
| **Stage 5 · 场景组装、内置构件与资产估价** | **SpatialLM 1.1** 内置构件补全 + **`Qwen4-35B-A3B-FP8`** | 组装墙体、门窗、嵌入式柜体与全部 3D 精模，导出 `scene_stage5_complete.glb` / 2D 平面蓝图 / 3D 总览，并执行 3D 尺寸约束整屋资产估价 | 复用 Stage 1 预计算建筑壳体，与 Stage 6 共享同一次热启动 Qwen4 服务 |
| **Stage 6 · 全场景 3D 质检（自识别 + 重叠碰撞）** | **`Qwen/Qwen4-35B-A3B-FP8`** + 3D 实心体素求交 | **6a** 零标签泄漏 6 视角（纹理 + 灰模）盲测自识别与结构常识验收，拦截残缺碎片；**6b** 精确 3D 体素重叠与穿插碰撞仲裁（保留合理收纳/搁置白名单），拦截后自动同步重建全套产物 | 默认开启，所有结果留档 `stage6_qc_report.json` 与可视化汇总图卡 |

---

## 快速开始

### 1. 环境安装

推荐使用 [`uv`](https://docs.astral.sh/uv/)（Python `>= 3.10`）：

```bash
# 标准安装（包含核心依赖与测试工具）
uv sync --extra dev

# 如需运行 Stage 4 3D 网格生成（Hunyuan3D-2.1 / diffusers 等依赖），额外加上 --extra gen3d
uv sync --extra dev --extra gen3d
```

国内环境可通过清华 PyPI 镜像直连安装（不走代理）：

```bash
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
  uv sync --extra dev --extra gen3d
```

### 2. 准备预训练模型

查看当前 `playground/Pretrained/` 下的模型就绪状态（如本机同级目录存在 `../3pt`，脚本会自动为 SAM 3 与 DINOv3 建立软链接）：

```bash
uv run python scripts/prepare_models.py --status
```

按需下载免审批公开模型（脚本默认走 `hf-mirror.com` 镜像下载）：

```bash
# 仅下载轻量级核心模型（DA3 + SigLIP 2 + SpatialLM 1.1 + MapAnything，约 16.5 GB）
uv run python scripts/prepare_models.py --group light

# 下载完整核心模型（额外包含 Qwen4-35B-A3B-FP8 与 TRELLIS.2-4B）
uv run python scripts/prepare_models.py --group core

# 或按模型名单独下载
uv run python scripts/prepare_models.py --models siglip2 spatiallm
```

> **可选外部仓库说明**：
> - Stage 4 的 **Hunyuan3D-2.1** 网格生成默认加载 `playground/repos/Hunyuan3D-2.1` 与 `playground/Pretrained/Hunyuan3D-2.1`。
> - Stage 4/5 的 **Metric6D** 6DoF 位姿估计与高精度 AR 渲染默认复用同级目录 `../3pt`（Metric6D 仓库及其含 `nvdiffrast` 的运行环境）。
> - Stage 5 的 **SpatialLM 1.1** 推理默认加载 `playground/repos/SpatialLM` 与 `playground/Pretrained/SpatialLM1.1-Llama-1B`。

### 3. 五分钟体验：下载示例场景并预览 3D 地图

以下以 **ARKitScenes** Validation 集中的 `42446540`（客厅 + 餐厅 + 厨房，含 1920×1440 高清 RGB、激光深度与 26 个官方 3D Box 标注）为例：

```bash
# 1) 下载单个示例场景
python3 scripts/download_arkitscenes.py --video-id 42446540 --split Validation

# 2) 检查数据加载与深度/网格几何一致性，并导出预览 SceneMap
uv run python scripts/inspect_scene.py \
  --scene-dir data/arkitscenes/Validation/42446540 \
  --export-preview result/preview_42446540

# 3) 启动 Viser 3D 交互式地图浏览器
uv run python scripts/view_map.py --map-dir result/preview_42446540 --port 8080
```

在浏览器打开 `http://localhost:8080`（远程服务器通过 SSH 转发端口 `8080` 即可）查看 3D 场景、物体实例总数以及每个物体的多视角截图与详情。

---

## 完整使用指南

SceneDex 支持 **RGB-D 室内全流程建图** 与 **手机纯视觉视频扫描** 两种典型工作流。

### 工作流一：RGB-D 室内全流程场景图鉴构建（Stage 1 → 5）

#### Stage 1（可选）：COLMAP 全局 BA 与 3DGS 高保真底图重建

如需为场景构建照片级 3DGS 底图（可在 Viser 浏览器中与 3D 物体框联合渲染）：

```bash
# 1) 提取清晰帧并执行 COLMAP 全局 Bundle Adjustment（对齐至 ARKitScenes 世界坐标系）
uv run python scripts/run_colmap_ba.py \
  --scene-dir data/arkitscenes/Validation/42446540 \
  --work-dir outputs/colmap_42446540

# 2) 基于对齐位姿训练 3DGS 并自动关联到 SceneMap
uv run python scripts/build_3dgs.py \
  --colmap-manifest outputs/colmap_42446540/aligned_frames.json \
  --map-dir result/preview_42446540
```

#### Stage 2：开放词汇 2D 分割与多视角 3D 实例聚类

使用 SAM 3 + DINOv3 从多视角 RGB-D 关键帧中自动发现并聚类 3D 物体实例（支持 `arkitscenes` 和 `tum_rgbd`）：

```bash
uv run python scripts/run_stage2.py \
  --dataset arkitscenes \
  --scene-dir data/arkitscenes/Validation/42446540 \
  --rgb-stream vga_wide \
  --out-dir result/stage2_42446540_vga \
  --max-keyframes 110 \
  --score-thresh 0.34 \
  --extra-prompts "coffee mug" "bottle"
```

输出位于 `result/stage2_42446540_vga/`，包含 `scene_graph.json`、实例点云与多视角裁剪图。

#### Stage 4：Model-Free 3D 物体补全、6DoF 精定位与 5 门控 QA 验收

为 Stage 2 聚类的每个物体自动生成完整 3D 网格、对齐公制 6DoF 位姿并执行自动化质量筛查：

```bash
# 1) 提取重力对齐的清晰 RGBA 抠图与多视角定位数据包
uv run python scripts/stage4_extract_all.py \
  --scene-dir data/arkitscenes/Validation/42446540 \
  --stage2-map result/stage2_42446540_vga \
  --out-dir result/stage4_42446540

# 2) 批量生成完整 3D 物体网格（支持多卡分片：--shard-idx / --num-shards）
uv run python scripts/stage4_batch_gen_meshes.py \
  --manifest result/stage4_42446540/manifest.json \
  --out-dir result/stage4_42446540/generated_meshes

# 3) 使用 Metric6D 对生成网格做多视角公制 6DoF 位姿估计与纹理烘焙（需在 ../3pt 环境运行）
/path/to/3pt/env/python scripts/stage4_batch_localize_metric6d.py \
  --manifest result/stage4_42446540/manifest.json \
  --meshes-dir result/stage4_42446540/generated_meshes \
  --out-root result/stage4_42446540/localized

# 4) 执行 5 门控自动 QA 验收（SigLIP 2 语义真实性 + 分辨率 + 多视角 IoU + 空间锚定 + 3D 去重）
uv run python scripts/stage4_qa_verify.py \
  --stage2-map result/stage2_42446540_vga \
  --stage4-dir result/stage4_42446540
```

#### Stage 3：多模态细粒度物体档案建库（Qwen4-35B-A3B-FP8）

基于验收通过的 3D 实例，结合上下文高亮图、多角度特写图、真实 3D 物理尺寸与空间邻居提示，统一使用 **`Qwen4-35B-A3B-FP8`** 生成结构化中英文物体档案：

```bash
# 方式 A：零配置直接运行（自动在当前 GPU 启动临时 .venv-qwen4/bin/vllm，8 路并发建档后自动退出释放显存）
uv run python scripts/run_stage3.py \
  --stage4-dir result/stage4_42446540

# 方式 B：复用已常驻的本地 vLLM / SGLang OpenAI 兼容服务（跳过启动耗时）
uv run python scripts/run_stage3.py \
  --stage4-dir result/stage4_42446540 \
  --api-base http://127.0.0.1:8123/v1 \
  --api-model Qwen4-35B-A3B-FP8 \
  --workers 8

# 合并全部实例档案写回 scene_graph.json，并生成可搜索的 HTML 物体图鉴与汇总图卡
uv run python scripts/run_stage3.py \
  --stage4-dir result/stage4_42446540 \
  --merge-only
```

合并完成后，可在 `result/stage4_42446540/stage3_profiles/stage3_object_catalog.html` 直接用浏览器打开交互式物体图鉴。

#### Stage 5：建筑结构解析、地面矢量线与一体化场景导出

整合融合点云、SpatialLM 1.1 房间布局与 Stage 3+4 精细物体，导出完整分层场景地图：

```bash
uv run python scripts/run_stage5.py \
  --scene-dir data/arkitscenes/Validation/42446540 \
  --stage2-map result/stage2_42446540_vga/scene_graph.json \
  --stage4-map-dir result/stage4_42446540/scene_map \
  --spatiallm-dir playground/Pretrained/SpatialLM1.1-Llama-1B \
  --out-dir result/stage5_42446540
```

输出产物包含：
- `result/stage5_42446540/scene_map/scene_graph.json`：包含 L0~L3 全量信息的最终场景图鉴；
- `result/stage5_42446540/scene_stage5_complete.glb`：包含建筑墙体、门窗、嵌入式立面与全部精细物体的统一 3D 场景模型；
- `result/stage5_42446540/stage5_floorplan_blueprint.png`：2D 建筑平面蓝图；
- `result/stage5_42446540/stage5_3d_overview.jpg`：多视角 3D 场景总览图；
- `result/stage5_42446540/stage5_report.json`：房间面积、层高、墙体与物体统计报告。

---

### 工作流二：手机纯视觉视频扫描（无需深度相机）

#### 方式 A：通过 Web 上传页面一键自动建图（最快捷 · 支持手机浏览器）

启动多场景 3D 工作室与上传服务（默认同时开启分片上传、SQLite 任务队列与自动空闲 GPU 调度 Worker）：

```bash
uv run python scripts/serve_map_viewer.py \
  --results-dir result \
  --jobs-dir result/web_jobs \
  --host 0.0.0.0 \
  --port 8090
```

- 在手机或电脑浏览器打开 **`http://localhost:8090/upload`**（或在 3D 工作室顶栏点击 **「上传视频」**）；
- 选择手机拍摄的扫描视频（支持 MP4 / MOV / WebM，自动矫正手机旋转方向，12 MB 分片上传，兼容 Cloudflare Tunnel 等反代限额）；
- 选择场景类型（`室内房间` / `桌面物体` / `货架商品`），提交后后台自动分配空闲 GPU 运行**与 ARKitScenes / Redwood / TUM 完全统一的默认线性 Stage 1–6 流水线**（无快速简版、无孔洞 TSDF 网格）：**Stage 1 DA3-LARGE-1.1 几何与 SpatialLM 建筑壳体 → Stage 2 SAM 3 + DINOv3 聚类与图包 → Stage 3 前置 Qwen4 掩码定类、关系补检与空间推理 → Stage 4 Hybrid-A 3D 精模 + Metric6D 6DoF + SigLIP 2 QA → Stage 5 场景组装与 3D 估价 → Stage 6 结构自识别与 3D 重叠碰撞质检**；
- 建图完成后页面实时更新，点击 **「进入 3D 场景图鉴」** 即可直接漫游、联动查看原视频并在线编辑物体档案。
- 若需公网对外开放，可追加 `--access-code <口令> --max-upload-mb 300 --gpu-ids 1 3` 限制访问与显存占用。

#### 方式 B：命令行直接运行默认统一 Stage 1–6 流水线（支持手机视频 / ARKitScenes / Redwood / TUM / Replica / MuSHRoom）

```bash
# 手机视频一键运行默认线性 Stage 1 → 6 流水线
uv run python scripts/run_pipeline.py \
  --input data/my_phone/your_scan.mp4 \
  --input-type phone_video \
  --scene-id my_room_01 \
  --title "客厅扫描" \
  --scene-type indoor

# ARKitScenes / Redwood / TUM RGB-D 同样直接走同一默认入口
uv run python scripts/run_pipeline.py \
  --input data/arkitscenes/Validation/42446540 \
  --input-type arkitscenes \
  --scene-id 42446540 \
  --scene-type indoor
```

如需对高密度货架视频执行逐帧光流跟踪与 3D 闭环：

```bash
uv run python scripts/track_video_instances.py \
  --video data/my_phone/your_scan.mp4 \
  --out-dir result/video_track_demo \
  --prompts "bottle" "cup" "snack" "packaged food" \
  --gpus 0 1
```

运行完成后将输出带实例 ID 标注的跟踪视频、`instances.json`、每个目标的高清多视角裁剪图与总览图卡。

针对密集商品货架场景，仓库还提供了从视频追踪到单 SKU 3D 网格重建、Metric6D 6DoF 位姿估计及零售商品建档的配套脚本：
- `scripts/export_rack_bundle.py` / `scripts/export_shelf_bundle.py`：提取货架坐标系与 SKU 最佳视角 RGBA 抠图
- `scripts/gen_shelf_bin_meshes.py` & `scripts/calibrate_shelf_bin_meshes.py`：为每个 SKU 生成并标定公制 3D 网格
- `scripts/estimate_shelf_6dof.py` / `scripts/estimate_noodle_6dof.py`：批量估计全货架商品 6DoF 位姿
- `scripts/run_retail_stage3.py`：运行多模态商品细粒度 OCR 与语义建档，导出标准 `scene_map/scene_graph.json` 与商品 HTML 图鉴

---

## 交互式查看、编辑与渲染

### 1. SceneDex 3D 语义场景地图工作室（推荐 · 支持在线编辑）

面向 Stage 5 完整场景图鉴提供内置 Three.js 离线 3D Web 工作室，**无需额外前端构建步骤**：

```bash
uv run python scripts/serve_map_viewer.py \
  --stage5-dir result/stage5_42446540 \
  --host 0.0.0.0 \
  --port 8090
```

在浏览器打开 `http://localhost:8090`，即可进行以下交互：
- **自由漫游与视角预设**：左键旋转、右键平移、滚轮缩放、双击物体自动聚焦，支持一键切换「全景鸟瞰 / 厨房立面 / 客厅沙发 / 电视墙 / 顶视平面」；
- **图层与墙体控制**：支持墙体「实心 / 半透明 / 剖切 / 隐藏」四种显示模式，独立开关地面线、3D 标签与包围盒；
- **即时搜索与筛选**：按中英文名称、类别、品牌、OCR 文字或材质实时过滤左侧列表，支持按「全部 / Qwen 物体 / 建筑立面 / 已修改」分组查看；
- **在线编辑与持久化**：单击任意 3D 物体即可在右侧面板查看多视角缩略图与完整 Qwen 档案，直接修改并按 `Ctrl+S` 持久化写入 `scene_graph.json`；支持**一键恢复 Qwen 原始标注**、**移除误检物体**（自动备份至 metadata）、**下载便携 `.zip` 地图包**以及**导出 JSON**。

### 1b. 便携 `.zip` 地图包与静态 GitHub Pages 构建

可将任意已重建的 Stage 5 场景打包为便携 `.zip` 发给他人（对方拖入 [GitHub Pages 在线查看器](https://gaoxiang12.github.io/SceneDex/) 即可零安装离线 3D 浏览，解压后也可直接供 Python `SceneMap.load(...)` 加载）：

```bash
# 打包单个场景为便携 .zip 地图包
uv run python scripts/export_scene_bundle.py \
  --stage5-dir result/stage5_phone_demo_155447 \
  --out result/bundles/scenedex_phone_demo_155447.zip

# 构建包含精选 Demo 与离线 .zip 查看器的静态站点（docs/）
uv run python scripts/build_gh_pages.py \
  --out-dir docs \
  --scenes result/stage5_47895341 result/stage5_42446540
```

### 2. Viser 3D 实例地图浏览器（支持点云 / Mesh / 3DGS）

适用于预览地图、Stage 2 聚类地图或挂载了 3DGS 的任意 `scene_map/` 目录：

```bash
uv run python scripts/view_map.py \
  --map-dir result/stage2_42446540_vga \
  --port 8080
```

支持远程服务器通过 SSH 端口转发（例如 `ssh -L 8080:localhost:8080 user@host`）在本地浏览器访问。

### 3. AR 叠加视频渲染

将重建出的 3D 物体轮廓、包围盒、完整 3D 网格或建筑结构重投影回原始扫描视频，生成直观的 AR 展示影片：

```bash
# Stage 2 轮廓 / 3D OBB AR 叠加视频
uv run python scripts/render_ar_video.py \
  --scene-dir data/arkitscenes/Validation/42446540 \
  --map-dir result/stage2_42446540_vga \
  --rgb-stream vga_wide \
  --style contour

# Stage 4 完整 3D 网格 Metric6D 风格 AR 视频（需在 ../3pt 环境运行）
/path/to/3pt/env/python scripts/stage4_render_metric6d_video.py \
  --scene-dir data/arkitscenes/Validation/42446540 \
  --stage4-dir result/stage4_42446540

# Stage 5 全场景（建筑墙体 + 嵌入式立面 + 精细物体 + 360° 环绕）AR 视频
/path/to/3pt/env/python scripts/stage5_render_ar_video.py \
  --scene-dir data/arkitscenes/Validation/42446540 \
  --stage5-dir result/stage5_42446540
```

---

## 统一地图格式与 Agent 空间查询

### 地图落盘目录结构（`scene_map/`）

```text
scene_map/
├── scene_graph.json             # 核心场景图鉴：元信息、建筑平面、地面折线、相机关键帧、全量物体 3D OBB 与细粒度档案
├── geometry/
│   ├── room_mesh.ply            # 全局房间网格（可选）
│   ├── room_rgbd_fused.ply      # 融合 RGB-D 稠密点云（可选）
│   └── scene_3dgs.ply           # 3DGS 高斯场景模型（可选）
└── assets/
    ├── objects/                 # 每个实例的 3D 网格（.glb）或局部点云（.ply）
    ├── structures/              # Stage 5 嵌入式立面与建筑构件网格
    ├── thumbs/                  # 物体高清缩略图（供 Web 工作室展示）
    └── crops/                   # 上下文高亮图与多视角特写图
```

### 读取场景图鉴并执行空间查询（Python / Agent 集成示例）

所有地图文件均通过 Pydantic Schema（`scenedex.schema.SceneMap`）严格校验，可以直接在 Python 中加载或作为 Tool 接入 LLM Agent，实现类似 *「房间里有多少张桌子？把最近的可乐瓶位置找出来」* 的空间问答：

```python
import numpy as np
from scenedex.schema import SceneMap

scene = SceneMap.load("result/stage5_42446540/scene_map")

# 1. 统计场景中的桌子数量
tables = [
    obj for obj in scene.objects
    if "table" in obj.profile.category.lower()
    or "table" in obj.profile.fine_grained_name.lower()
    or "桌" in str((obj.extra or {}).get("name_zh", ""))
]
print(f"房间里共有 {len(tables)} 张桌子：", [t.profile.fine_grained_name for t in tables])

# 2. 查找距离给定机器人/人位置最近的特定物体（按名称、品牌、OCR 联合匹配）
query_pos = np.array([0.0, 0.0, 0.0])  # 当前查询位置 (x, y, z)
keyword = "cola"  # 或 "可乐" / "microwave" 等
candidates = []
for obj in scene.objects:
    searchable = " ".join([
        obj.profile.category,
        obj.profile.fine_grained_name,
        obj.profile.brand or "",
        " ".join(obj.profile.ocr_text),
        str((obj.extra or {}).get("name_zh", "")),
        obj.profile.description or "",
    ]).lower()
    if keyword in searchable:
        dist = float(np.linalg.norm(obj.obb.center_array() - query_pos))
        candidates.append((dist, obj))

if candidates:
    dist, nearest = min(candidates, key=lambda x: x[0])
    print(f"最近目标: {nearest.profile.fine_grained_name} ({nearest.instance_id})")
    print(f"3D 中心坐标 (m): {nearest.obb.center}, 距离: {dist:.2f} m")
```

---

## 项目目录结构

```text
SceneDex/
├── configs/
│   └── default.yaml                 # 数据集、关键帧、TSDF 与浏览器默认参数
├── demo/
│   └── pipeline_demo_preview.gif    # 全流水线动态预览图（完整 1080p 视频见 Release）
├── src/scenedex/
│   ├── schema.py                    # SceneMap / ObjectInstance / ObjectProfile / StructurePlane 等 Pydantic 定义
│   ├── datasets/                    # ARKitScenes、TUM RGB-D 数据加载器
│   ├── geometry/                    # 位姿变换、深度反投影、关键帧筛选与清晰度计算
│   ├── pipeline/                    # COLMAP BA、3DGS、SAM3、DINOv3、3D 聚类、视频跟踪、Stage 3/5 流水线
│   └── viz/                         # Three.js Web 语义编辑工作室、Viser 3D 浏览器、AR 叠加视频渲染
├── scripts/                         # 各阶段一键 CLI 脚本、模型/数据准备与可视化入口
├── tests/                           # 单元测试（数据加载、聚类、视频跟踪、Stage 3/5、Web 编辑器 API）
└── pyproject.toml                   # 项目元数据与依赖配置
```

---

## 开发与测试

运行全量单元测试（覆盖数据加载、3D 实例聚类、视频跨帧跟踪、Stage 3 档案解析、Stage 5 建筑结构提取及 Web 编辑器 REST API）：

```bash
uv run pytest -v
```
