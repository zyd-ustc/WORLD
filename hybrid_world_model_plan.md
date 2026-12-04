# Agent-Driven Code World Model：双专家闭环架构与工程落地方案（v2.0）

> **定位定义**：**Open-world Reconstruction through Agentic World Modeling and Generative Rendering**
>
> 我们要构建的不是传统单图 3D 重建，也不是纯 Text-to-Video，而是一个由 **建模专家（Expert A: Agentic World Builder）** 与 **视频专家（Expert B: Generative Video Renderer）** 双向协同、互为约束与纠错的 **Agent-driven Code World Model**：
> - **建模专家（World Builder）**：回答「这个世界是什么、由什么组成、物体在哪里、遵循什么物理/交互规则」，维护**唯一结构化事实来源（Canonical `WorldSpec` + 360° 几何 Proxy）**；
> - **视频专家（Video Generator）**：回答「这个世界在动态演化和外观细节上看起来像什么、接下来会发生什么」，并在新视角/新时序下产生**带置信度约束的新观测**反哺建模专家。
> - **核心科学问题**：*Can a generative video expert actively improve an agent-constructed world, rather than merely render it?*

---

## 1. 核心架构原则与现状进度

### 1.1 四条不可动摇的设计原则

1. **World State 是唯一事实来源，绝不让视频模型维护世界状态**：实体 ID、3D 坐标、遮挡关系、物理碰撞由上游 `WorldSpec` + Proxy Engine 严格托管；视频模型仅负责外观补全、材质光影与局部自然动态。
2. **分层几何置信度协议（`Exact / Coarse / Unknown`）**：单图无法唯一确定物体背面与绝对尺度，必须把每个实体/像素标记为：
   - `Exact`：来自真实观测（原图深度/掩码/多帧验证）的高置信几何；
   - `Coarse`：由 Agent 结合空间常识推断的粗几何（如 360° 视野外构想家具）；
   - `Unknown`：无证据区域，允许视频专家依据外观锚点与语义先验自由补全。
3. **生成帧≠真实证据（防幻觉污染闭环）**：真实手机视频的新观测经几何校验后可升级为 `Exact`；视频模型生成的新视角只能作为**伪观测（Pseudo-Observation）**进入暂定缓存，必须通过 Known-Pose 尺度对齐 + 多视角一致性门控，且**只补充 `Unknown/Coarse` 区域**，绝不覆写 `Exact` 真值。
4. **严格解耦 Proxy Renderer 与 Generative Renderer**：
   - **Proxy Renderer**（低成本、毫秒级）：将 `WorldSpec` 实时光栅化为 `Proxy Bundle`（`Structural RGB` / `Entity ID` / `Metric Depth` / `Normal` / `World Position` / `M_known & Tier Map`）。
   - **Generative Video Renderer**（神经外观生成）：消费 `Proxy Bundle + First Frame Anchor + Text Prompt` 输出真实视频流。

### 1.2 当前进度与 v6「精打细算·空间优先」World Builder 重构方向

当前已在 `modelarts-qwen`（4× Ascend 910 64GB NPU）跑通 v5 原型（[`world_proxy_server`](world_proxy_server/)），但实测暴露出 **Agent 算力投错位置** 的根本问题：
- **过度纠结细节**：让 LLM 编造 Blender 级多部件细节与颜色，既不可能比得上视频模型，又消耗了 60%+ Token；
- **多轮审查性价比极低**：Visual Critic + Stage 4 LLM 修复耗时 30–100s，但原图可见实体的 2D 重投影 IoU 仍只有 `0.244`；
- **硬编码封闭室内盒子**：无论输入室内还是室外运河/街道，都被硬套四面墙 + 天花板，不具备开放世界延展性；
- **单次 VLM 检测覆盖度不足**：漏检展示台、窗框、背景建筑等结构性实体。

因此，在对接 `EdenLive-5B` 之前，**先将 World Builder 重构为 v6（Lean Spatial-First World Builder）**——核心思想是 **「能用 SAM + Depth + 几何数学 50ms 确定性算死的，绝不花 LLM 多轮审查；把唯一一次高价值 Agent 推理 100% 聚焦在空间拓扑与世界延展上」**：

| 维度 | 旧版 v5（算力浪费） | 新版 v6（精打细算 · 面向 EdenLive-5B） | 耗时 / 算力成本 |
|---|---|---|---|
| **几何粒度** | LLM 手写复杂 `compound` Blender 子部件 | **干净语义粗体块（Oriented Box / Cylinder / Arch / Plane + 语义色）**，细节全权交给 `EdenLive-5B` | LLM Token **-65%** |
| **实体覆盖度** | 单次 `Qwen3-VL` 框选（易漏检） | **两级低成本覆盖**：`Qwen3-VL` 开放清单 + **SAM 全图网格残差扫描（Residual Mask Scan）**，把 SAM 检出但 VLM 漏掉的显著前景块自动反投影成候选实体 | `npu:0` SAM **< 0.6s** |
| **位置/对齐/遮挡验证** | 跑 `Qwen3-VL` Visual Critic + DeepSeek Stage 4 多轮修复（30–100s） | **完全删除多轮 LLM 审查！** 改为确定性三件套：① **SAM 掩码反投影锁死**（直接将 3D OBB 投影贴合 SAM Mask，原机位 IoU 锁到 **>0.75**）；② **SAM 边界深度序校验**（确定性修正前后遮挡）；③ **大→小 + 螺旋避障 + 精确落地** | **< 50 ms，0 LLM Token** |
| **环境拓扑判断** | 所有图硬套 4 面墙室内盒 | **Agent 单次核心推理 #1**：识别 `indoor_room` / `semi_open` / `outdoor_corridor`（街道/运河）/ `outdoor_open`（广场/自然），生成对应拓扑壳体（天空开放、建筑立面、无限延展地平线） | 归入单次 Agent 推理 |
| **世界可延展性** | 死板 6m×6m 封闭盒 | **三圈可延展区块协议**：`Zone 0 (Exact 实测区)` + `Zone 1 (Coarse 360° 邻接体块)` + `Zone 2 (Expandable Frontiers 延展接口：门洞/街道延伸/走廊拐角)`，相机靠近边界即可按 Chunk 增量延展 | 归入单次 Agent 推理 |
| **多镜头适配性** | 仅看单机位，转视角易穿进物体 | **面向 EdenLive-5B 的 Multi-Shot 安全包**：自动计算可通行自由空间（Navigable Corridor），生成 0° / ±35° / Orbit / Dolly-in / 180° 多条 **0 穿模、0 虚空、首帧像素级对齐** 的验证相机轨迹与 `proxy_rgb.mp4` 导出 | **< 100 ms 确定性校验** |

> **算力总账**：砍掉多轮 Visual Critic 与 Stage 4 LLM 修复后，整套单图建世界耗时从 **45–125s 压降至 ~10–15s**，且原机位重投影对齐度、实体覆盖率、室外泛化性与多镜头稳定性反而大幅提升。

#### 当前 NPU 底座状态（`modelarts-qwen` 4× Ascend 910 64GB）
- `npu:0`：`SAM-ViT-Base` (~1.5GB) | `npu:1`：`Depth-Anything-V2-Metric` (~1.5GB) | **`npu:2`：64GB 完全空闲（预留给 `EdenLive-5B`）** | `npu:3`：`Qwen3-VL-8B` (`:8193`)。

---

## 2. Generative Renderer 选型决策（最终拍板）

结合**双专家架构契合度**与我们当前的**真实硬件约束（4× 华为昇腾 Ascend 910 64GB NPU，`torch_npu`，`aarch64`）**，对全部候选 Renderer 逐一评估如下：

| 候选 Renderer | 底座与参数量 | 输入接口 | 显存 / 卡数需求 | 昇腾 Ascend 910 NPU 适配度 | 最终结论 |
|---|---|---|---|---|---|
| **1. EdenLive (5B)** (`VAST-AI-Research/EdenLive`) | **Wan2.2-TI2V-5B** + 后训练 DINOv3 视觉编码器 | **普通 Proxy 参考视频 + 首帧外观图 + Text Prompt**（与我们现有输出 **1:1 完美对齐**） | **单卡 24–32 GB（BF16）**，可独占 `npu:2` (64GB) 且余量翻倍；支持双向与少步 Chunk-AR 流式 | **最高**：提供标准 PyTorch / Diffusers 权重（`EdenLive-5B-Diffusers`），可将 `flash_attn` 直接替换为 `torch_npu.npu_fusion_attention` / SDPA，无 TensorRT/8卡硬依赖 | **✅ 首选主 Renderer（立刻下载代码与 5B 权重）** |
| **2. SolarRenderer** (`Enderfga/SolarRenderer`) | **MiniMax-H3 (33B)** + rank-384 Control/4-Step/Causal LoRA | 任意结构视频（灰模/深度/语义/骨架/线框）+ 可选 `--first` 首帧 + Prompt | **33B BF16 权重约 66 GB**，单卡 64GB 需 CPU Offload 或双卡切分（合并 SAM+Depth 到 `npu:0` 后用 `npu:1+2`）；参考脚本单片段约 3.5 分钟 | **中**：PyTorch/DiffSynth 可跑，但非实时，且 MiniMax-H3 Community License 有地域限制 | **🟡 备选离线对照 Renderer（Phase 2 做多粒度 Proxy 消融实验时按需下载）** |
| **3. Invoker-Render / CWM 2.0** (`inclusionAI/CodeWorldModel`) | MiniMax-H3 + SGLang-Omni | 多粒度 Proxy + 外观图 + 文本 | 默认 **8 卡集群**（Ulysses8 + TP4），本地仓库已存在 | **低**：重度绑定 CUDA SGLang-Omni 与 8 卡部署 | **⏸ 远期参考**（学习其 Progressive Forcing & Sink KV 思想） |
| **4. AnyGameRenderer** (`AlayaLab/AnyGameRenderer`) | MiniMax-H3 (33B) + 2.4GB LoRA | 普通低模视频 + Prompt | 同 MiniMax-H3 (33B)，离线重渲染，无流式 Chunk-AR | **中低**：大底座但无实时流式能力 | **⏸ 评测参考**（复用其 Entity Consistency 指标） |
| **5. AlayaRenderer-Flash** (`AlayaLab/AlayaRenderer-Flash`) | G-buffer 实时模型 | 完整 G-buffer（Albedo/Depth/Metallic/Normal/Roughness） | 单卡实时，但**开源权重仅限 SuperTuxKart 赛道** | **不适用开放世界** | **❌ 不采用** |
| **6. MaLiang** (`YeyingLab/MaLiang`) | 离散整数语义画布 DiT | Per-pixel 整数语义 ID Map | 偏特定游戏地图表示，开放世界纹理与细粒度几何受限 | **低** | **⏸ 远期探索**（作为离散状态表示对照） |

### 2.1 拍板结论：主选 **`EdenLive-5B`**（附带复用其 `EdenGolem` Harness 机制）

选择 **`EdenLive-5B`** 作为我们第一版与实时版统一 Video Renderer 的四大硬理由：
1. **零接口改造成本**：`EdenLive` 的输入契约就是 `Reference/Proxy Video Stream + Target First Frame + Text Prompt`——直接把我们现有 `world_proxy_server` 输出的 **Solid Proxy RGB 视频流** + **用户原始输入图（作为首帧外观锚点）** + **DeepSeek 生成的场景风格/动态描述** 灌进去即可跑通！
2. **昇腾 910 单卡原生装得下**：5B BF16 模型主权重仅 ~10 GB，加上 DINOv3、VAE 和 KV Cache 仅占 **24–32 GB**，直接放到目前 100% 空闲的 **`npu:2`（64 GB HBM）** 上毫无压力，不需要折腾 33B 模型的跨卡切分或慢速 CPU Offload。
3. **兼顾离线验证与实时流式**：同一套代码库同时提供 **双向高精度（`dit-5b-bidir`）** 和 **少步 Chunk-AR 实时流式（`dit-5b`）** 两种模式——Phase 2 先用双向/少步模式验证“Proxy 驱动 + 首帧锚定 + 跨视角一致性”，Phase 4 直接切入 Chunk-AR 实时交互流，无需换引擎。
4. **一鱼两吃**：`VAST-AI-Research/EdenLive` 仓库自带 `realtime/skills/edengolem`，其分阶段状态机（`brief.json` / `.state.json` / `check_step*.py` / `evidence/`）正好指导我们升级 Harness 工程框架。

### 2.2 立刻要下载的代码与模型清单（仅下 5B，避免拉取 210GB 全量包！）

> ⚠️ **注意**：`VAST-AI/EdenLive` 全量仓库包含 5B + 14B 全部变体约 **210 GB**。在 `modelarts-qwen`（`/data/zyd_workspace/`）上，**请只拉取 5B 所需组件（约 15–25 GB）**即可立即开工！

#### 必下项（Phase 2 主力：EdenLive-5B）

1. **代码仓库**（放到 `/data/zyd_workspace/WORLD/Related Works/EdenLive` 或 `/data/zyd_workspace/models/EdenLive_repo`）：
   ```bash
   git clone https://github.com/VAST-AI-Research/EdenLive.git
   ```
2. **模型权重（推荐优先下载 Diffusers 5B 独立仓，纯 PyTorch 最易适配 `torch_npu`）**：
   - **选项 A（最轻量、最推荐，约 15–20 GB）**：
     - HuggingFace 仓库：`VAST-AI/EdenLive-5B-Diffusers`
     ```bash
     huggingface-cli download VAST-AI/EdenLive-5B-Diffusers \
       --local-dir /data/zyd_workspace/models/EdenLive-5B-Diffusers
     ```
   - **选项 B（若需原生 Chunk-AR 实时流式权重，从主仓按需过滤只下 5B 组件，不拉 14B）**：
     - HuggingFace 仓库：`VAST-AI/EdenLive`（仅拉 `*5b*` 及共享编码器/配置文件，排除 `*14b*`）
     ```bash
     huggingface-cli download VAST-AI/EdenLive \
       --exclude "*14b*" "*14B*" \
       --local-dir /data/zyd_workspace/models/EdenLive-5B
     ```
   *(若服务器无法直连外网 HuggingFace，可用 `HF_ENDPOINT=https://hf-mirror.com` 或本地下载后 `scp`/中转上传至 `/data/zyd_workspace/models/`。)*

#### 可选后续项（仅当 Phase 2 需要做“不同 Proxy 形态离线对照实验”时再下）
- `Enderfga/SolarRenderer`（代码 + rank-384 LoRA，约几 GB）+ `MiniMaxAI/MiniMax-H3`（33B 底座，约 66 GB）——**现阶段暂不需要下载**，先用 `EdenLive-5B` 跑通完整「World Builder ↔ Video Renderer」双专家闭环。

---

## 3. 统一双专家系统架构与三项核心协议

### 3.1 完整闭环数据流

```mermaid
flowchart TD
    In["多源输入 (单图 / 手机视频 / 文本)"] --> Ev["Stage 1: Evidence Package<br/>(VLM + SAM + Metric Depth + Amodal Audit + Tracks)"]
    Ev --> Plan["Stage 2: World Planner (DeepSeek V4.1 Flash)<br/>输出 Canonical WorldSpec (Exact / Coarse / Unknown)"]
    Plan --> Build["Stage 3: World Builder & Physics Gate<br/>(大→小落位 + 螺旋避障 + 精确落地 + Rapier/Mesh)"]
    Build --> Audit["Stage 4: Dual Validator<br/>(数学几何审计 + 2×2 Contact Sheet 视觉 Critic)"]
    Audit -->|"不通过: Repair Task"| Plan
    Audit -->|"通过"| Engine["WorldEngine (唯一事实来源)<br/>Entity Registry + Scene Graph + Confidence Tiers"]

    Engine -->|"低成本 0 延迟相机变换"| Proxy["Proxy Exporter (Three.js / Solid Rasterizer)<br/>Proxy Bundle: RGB + Entity ID + Depth + Normal + WorldPos + TierMap"]
    Proxy --> Renderer["Expert B: EdenLive-5B Video Renderer (npu:2)<br/>条件: Proxy Video + First Frame Anchor + Text Prompt"]
    Renderer --> Video["生成动态视频流 / 新视角观测"]

    Video -.->|"异步抽帧 (0.5-2 Hz)"| VisionObs["Observation Extractor<br/>(Depth + SAM/Track + VLM Critic)"]
    VisionObs -.->|"Known-Pose 对齐 + 置信度过滤<br/>(仅补 Unknown/Coarse, 不污染 Exact)"| Maintainer["WorldMaintainer<br/>生成局部 Repair Task / 增量补全几何"]
    Maintainer -.-> Engine
```

### 3.2 4× Ascend 910 NPU 算力分配方案

| 卡号 | 显存 | 分配角色 | 预计显存占用 |
|---|---|---|---|
| **`npu:0`** | 64 GB | 感知轻量组：`SAM-ViT-Base` + `Depth-Anything-V2-Metric`（合并到单卡） | ~4 GB |
| **`npu:1`** | 64 GB | **预留给 Phase 3 异步回写重建**（`MoGe-2` / `LingBot-Map` / `SAM2 Tracking`）或 `EdenLive-5B` 双卡并行加速 | 0 → ~16 GB |
| **`npu:2`** | 64 GB | **独占给 Expert B：`EdenLive-5B` 视频渲染服务**（`dit-5b` + `DINOv3` + `vae-5b` + KV Cache） | ~26–32 GB（余量充足） |
| **`npu:3`** | 64 GB | 现有 `vllm serve Qwen3-VL-8B`（`:8193`，同时服务 Stage 1 检测、Stage 3B 视觉 Critic 与 Phase 3 Video Critic） | ~20 GB |

### 3.3 三项稳定工程接口（解耦一切具体模型）

后续重构与新模块接入严格围绕以下 3 个抽象接口展开（位于 `world_proxy_server/world_proxy/`）：

1. **`WorldEngine`**（封装 `WorldSpec` + 物理门控 + Proxy 多通道导出）：
   ```python
   world = build_world(evidence_package, world_spec)
   state = world.step(action, dt)
   proxy_bundle = world.render_proxy(
       camera_trajectory,
       channels=["rgb", "entity_id", "depth", "normal", "world_position", "tier_map"],
   )
   ```
2. **`VideoRenderer`**（可插拔视频专家接口，首版实现 `EdenLive5BRenderer`，未来无缝切换 `SolarRenderer` / `InvokerRender`）：
   ```python
   video_chunk = renderer.generate(
       proxy_bundle=proxy_bundle,
       appearance_reference=first_frame_rgb,
       prompt=dynamic_caption,
       history=visual_history,
   )
   ```
3. **`WorldMaintainer`**（视频反哺世界的置信度感知维护器）：
   ```python
   observation = critic.analyze(video=video_chunk, camera=camera_trajectory, expected_state=state)
   repair_tasks = maintainer.merge(
       world=world,
       observation=observation,
       evidence_policy="confidence_aware",  # pseudo-obs only updates Unknown/Coarse, never overwrites Exact
   )
   ```

---

## 4. 升级后的四阶段落地路线与评测协议

### 4.1 四阶段里程碑

| 阶段 | 状态 | 核心任务与交付物 | 验收标准 |
|---|---|---|---|
| **Phase 1.5: Lean Spatial-First World Builder (v6 大改)** | **🔥 当前最高优先级** | ① **砍掉多轮 LLM 视觉审查与复杂部件细节**：全面转为干净语义粗体块 + 1 次高杠杆 Agent 推理；② **SAM+Depth 低成本替代审查**：增加 SAM 全图残差扫描补漏检 + SAM 掩码重投影锁死（IoU >0.75）+ 边界深度遮挡校验；③ **开放环境拓扑与延展性**：支持 `indoor_room / semi_open / outdoor_corridor / outdoor_open` 四类拓扑 + `Zone 0/1/2` 延展边界；④ **多镜头适配与导出**：自动生成无穿帮自由通行相机轨道与 `Proxy Bundle (proxy_rgb.mp4 + first_frame.png + depth/id/tier_map)` | 单图建世界 **< 15s**；原机位 SAM 重投影 IoU **> 0.75**；室内（`studio`）与室外（`canal`）均正确建出对应环境拓扑；多镜头轨迹 0 穿模、0 虚空 |
| **Phase 2: Generative Rendering (`EdenLive-5B`)** | **🔜 下一步立刻启动** | ① 在 `npu:2` 上完成 `EdenLive-5B` 的 `torch_npu` 适配（`flash_attn` → `npu_fusion_attention` / SDPA）；② 实现独立 `edenlive_worker` 微服务（`:8195`）接收 `proxy.mp4 + first_frame.png + prompt`；③ 前端 `http://127.0.0.1:8099/` 新增「**一键生成真实渲染视频 / 相机轨迹漫游渲染**」面板，同屏对比 Proxy 与生成视频 | 单图建出 360° Proxy 后，沿环绕/转身 180° 相机轨迹渲染出真实写实视频：原视角忠实保留原图外观，换视角后家具位置、数量、遮挡严格服从 Proxy |
| **Phase 3: Closed-Loop World Maintenance** | **规划中** | ① 从 `EdenLive-5B` 渲染出的新视角帧提取 `Observation`（`Depth-Anything-V2` / `MoGe-2` + `Qwen3-VL` + `SAM`）；② `World Critic` 对比新观测与预期 `WorldSpec`，检测漂移、身份变化、遮挡异常与 `Unknown` 区新线索；③ 按 `confidence_aware` 策略只向 `Coarse/Unknown` 区生成 `Repair Task` 回写世界 | 对比「无反馈 (B)」与「几何验证+状态更新闭环 (D)」，闭环后跨视角重投影一致性和 360° 几何完整度显著提升 |
| **Phase 4: Real-Time Open World Streaming** | **远期演进** | 将 `EdenLive-5B` 切换至 Chunk-AR 因果流式推理 + WebRTC 推流；后台 `npu:1` 异步运行 World Maintenance；实现实时 WASD/拖拽交互 + 暂停期实体文本编辑与 KV Re-anchor | 连续交互漫游、编辑后无旧物体鬼影复活、长时序无明显漂移 |

### 4.2 四组科学对照评测矩阵（用于论文/汇报验证核心假设）

| 对照组 | 建模专家 | 视频专家 | 视频→世界反馈 | 验证目的 |
|---|---|---|---|---|
| **A** | 单图粗深度投影 Proxy | `EdenLive-5B` | 无 | 基线：暴露单图视角变换后背面空洞与结构崩坏 |
| **B** | **Harness v5 完整 360° 建模** | `EdenLive-5B` | 无 | 验证 Agent 主动建模对跨视角结构一致性的增益 |
| **C** | Harness v5 建模 | `EdenLive-5B` | 仅 VLM 视觉反馈（无几何校验） | 消融：检验无门控伪观测是否会引入幻觉漂移 |
| **D（目标系统）** | Harness v5 建模 | `EdenLive-5B` | **Known-Pose 几何校验 + 置信度感知 WorldSpec 更新** | **核心命题：视频专家能否主动纠错并完善 Agent 构建的世界** |

评测拆分为两层：**建模侧**（Entity Recall / Mask IoU / Reprojection Error / Cross-view Consistency 0°→±30°→90°→180°→0° / Penetration & Floating / Tier Coverage）与 **视频侧**（Visual Quality / tLPIPS / Entity Count & Identity Consistency / Proxy Geometry Adherence / Streaming Latency）。

---

## 5. 紧接着的执行动作（下载完成即开干）

1. **你这边下载**：拉取 `VAST-AI-Research/EdenLive` 代码 + `VAST-AI/EdenLive-5B-Diffusers`（或 `VAST-AI/EdenLive` 排除 `*14b*` 的 5B 权重）放到 `/data/zyd_workspace/models/`。
2. **我这边同步准备（无需等你下完）**：
   - 在 `world_proxy_server` 中补齐 **Phase 2 导出契约**：将 0°→360° 或自定义相机轨迹直接导出为标准 `Proxy Bundle`（`proxy_rgb.mp4` + `first_frame.png` + `depth/semantic/tier_map` + `camera.json`），以及 `VideoRenderer` 抽象适配器接口；
   - 等权重落盘后，立刻在 `modelarts-qwen` 的 `npu:2` 上完成 `torch_npu` 推理打通并接入 `http://127.0.0.1:8099/` 前端实时展示。
