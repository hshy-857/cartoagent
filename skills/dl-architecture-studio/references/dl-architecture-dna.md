# 深度学习网络架构图设计 DNA（ISPRS JPRS 2025 30 幅顶刊样本提炼）

本文件提炼自用户提供的三期《科研绘图 | 深度学习网络架构图分享（第 1–3 期）》PDF 合集（共 **30 幅** 2025 年发表于摄影测量与遥感顶刊 *ISPRS Journal of Photogrammetry and Remote Sensing*，`10.1016/j.isprsjprs.2025.*` 的方法与网络架构总图），作为 `cartoagent.dl_arch` 渲染引擎、质量审计器与智能体制图技能的权威设计规范。

---

## 1. 样本库全景与六大版式原型（Archetypes）

30 幅顶刊架构图并非简单的“方框加箭头流程图”，而是高信息密度、强几何隐喻、宏微观耦合的**学术视觉工程图**，可归纳为 6 类核心拓扑原型：

| 原型代号 | 版式结构 | 代表样本（`10.1016/j.isprsjprs.2025.*`） | 核心视觉特征 |
|---|---|---|---|
| **J1 · 多尺度编码-解码 + 微观块放大** | 上部宏观 U 形/金字塔主干 `(a)` + 下部虚线投影展开 2–3 个核心算子块 `(b)(c)` | `07.010`、`06.006`、`07.011`、`07.023`、`07.026`、`07.031` | 4 级 2.5D 特征长方体（`H/4→H/32`）、下采样/上采样棱台、红/蓝正交跳跃连接、底栏微结构（Attention / VSS-Mamba / 残差密集块） |
| **J2 · 多模态基础模型 / VLM + 冻结微调** | 多源输入（RGB/SAR/HSI/DEM/文本）→ 视觉编码器 → 感知重采样/MoE → LLM/解码器 | `06.003`、`05.028`、`07.002` | 雪花（❄ Freeze）与火焰（🔥 Trainable）状态角标、LoRA 低秩双梯形旁路、1D 彩色分段 Token 条带、对比学习环形嵌入图与推理问答卡片 |
| **J3 · 双流孪生 / 跨域对齐与交互融合** | 上下对称双分支（Source/Target 或 Optical/DEM）+ 中央跨分支交互与阶段箭头条 | `06.009`、`06.022`、`07.017`、`07.034`、`07.037` | `Shared Weights` / `EMA` 虚线双向耦合、跨层斜向/正交交互流、底部三色阶段燕尾条（Chevron Stage Bar）、高斯分布对齐插图 |
| **J4 · 三维点云 / 体素 / 时空图网络** | 点云/多时相序列 → 采样/建图 → 3D 魔方体素或图卷积 → 拓扑注意力重排 | `07.014`、`07.036`、`07.041`、`08.010` | `N×3` 点云散点缩略图、`K-NN` 局部几何建图示意、3D 魔方体素网格（Rubik's Voxel Cube $\mathbb{R}^{H\times W\times S}$）、实线=训练 / 虚线=推理双模路由 |
| **J5 · 时序记忆与多阶段条件触发** | 左侧时间轴 `t_1..t_T` 或检索库圆柱 → 记忆编解码器 → 条件触发反馈环 | `06.033`、`07.032`、`07.036(Overview)` | 时间片叠层影像、纹理填充编码小方块、记忆库圆柱（Database Cylinder）、带条件判断（`If active`）的闭环反馈总线 |
| **J6 · 物理先验引导与神经混合专家** | 数据驱动多尺度特征 + 显式物理/频域先验分支 → 动态门控路由 MoE → 概率输出 | `07.031`、`07.039` + `PhyScale-KGMoE` | 显式物理公式面板、3D 地形网格/频谱缩略图、专家并行阵列、编号损失旗标（`①②③` / $\mathcal{L}_{phys}$）与不确定性分布曲线 |

---

## 2. 色彩系统（Semantic Pastel Zones + High-Contrast Accents）

顶刊深度学习架构图严禁高饱和荧光色块直接作大背景，统一遵循 **“低饱和粉彩功能分区底衬（明度 $L > 0.90$）+ 同色系中深饱和描边与标题条 + 高对比立体张量渐变”**：

### 2.1 模块功能分区色对（Fill / Border & Accent）
- **视觉/主干编码区（Cool Steel Blue）**：底色 `#EDF4FA`，标题带 `#D7E7F5`，描边/主色 `#2B6CB0`，深部立体面 `#1E4E8C`
- **物理/几何/知识区（Sage Mint Green）**：底色 `#EDF7F1`，标题带 `#D5EDE0`，描边/主色 `#277953`，深部立体面 `#1B573B`
- **多尺度融合/解码/记忆区（Warm Apricot Peach）**：底色 `#FDF3EB`，标题带 `#F9E2CE`，描边/主色 `#C26428`，深部立体面 `#8F4619`
- **注意力/路由/Transformer 微观区（Soft Lavender Violet）**：底色 `#F4F0FA`，标题带 `#E5DBF5`，描边/主色 `#6345A8`，深部立体面 `#462F7A`
- **损失监督/对比优化/输出头（Rose Coral / Amber Gold）**：
  - 珊瑚粉：底色 `#FCEFF1`，标题带 `#F7D8DD`，描边/主色 `#B83B4A`
  - 琥珀黄（Loss Flag / 门控）：底色 `#FEF8E7`，标题带 `#FBECC2`，描边/主色 `#B7811E`
- **冻结模块/中性上下文（Neutral Cool Slate）**：底色 `#F3F5F7`，标题带 `#E2E7EC`，描边/主色 `#5A6875`

### 2.2 立体张量三面明度律（2.5D Isometric Shading）
任何 2.5D 特征长方体（Cuboid）或魔方体素（Voxel Cube）必须具备三面受光关系，拒绝平面单色：
- **正面（Front Face）**：基准色向白混合 18%（明亮清晰，承载通道/尺寸标注或切片纹理）；
- **顶面（Top Face）**：基准色向白混合 38%（受顶光最亮）；
- **右侧面（Right Side Face）**：基准色向黑混合 16%（背光立面，强化体积厚度感）；
- **棱线（Edge Stroke）**：同色系深色 `0.45–0.60 pt` 细描边，多通道切片内部加 `0.30 pt` 半透明白色/深色分片线。

---

## 3. 核心几何与张量图元库（8 大必需图元，告别纯文本框）

业务生成的架构图**严禁退化为“纯圆角矩形 + 多行文字列表”**，必须由以下 8 类顶刊标准图元构成视觉主体：

1. **2.5D 多通道特征长方体（Isometric Feature Cuboid）**：
   - 轴测投影斜角 $\theta = 32^\circ\text{–}38^\circ$；宽度映射通道数 $C$（`64 → 128 → 256 → 512` 递增），高宽映射空间分辨率 $H\times W$（`H/4 → H/8 → H/16 → H/32` 递减），内部绘制通道分片刻度线，下方或上方紧贴数学维度标签（如 $\frac{H}{8}\times\frac{W}{8}\times 256$）。
2. **3D 魔方体素块（Rubik's Voxel Grid Cube）**：
   - $N_x \times N_y \times N_z$（如 $3\times 3\times 3$ 或 $4\times 4\times 4$）轴测小立方体阵列，支持多时相/多光谱渐变着色或稀疏激活高亮（参考 `07.010`、`07.037`、`07.041`）。
3. **编码/解码棱台与梯形算子（Pyramid Frustum / Trapezoid）**：
   - 左宽右窄表示下采样/特征压缩（Encoder / DownConv / Pooling / LoRA-$A$），左窄右宽表示上采样/通道扩展（Decoder / PixelShuffle / UpConv / LoRA-$B$），斜平行四边形表示线性映射（`Linear` / `1×1 Conv`）。
4. **1D 分段彩色 Token / 向量条带（Segmented Token Strip）**：
   - $1\times K$ 连续微方格条带，首格可用特殊色标示 `[CLS]` 或 `[Query]`，其余格按模态渐变，表达 Patch Embedding、Latent Queries 或特征向量 $(N, D)$。
5. **2D 注意力/相似度矩阵网格（Attention / Affinity Matrix Grid）**：
   - $M\times M$ 热力方格矩阵（如 $5\times 5$ 或 $6\times 6$ 归一化注意力权重 $W = \text{Softmax}(QK^\top/\sqrt{d})$），直观展现 Self/Cross-Attention 与对比学习相似度矩阵。
6. **标准化圆形/胶囊算子徽章（Operator Nodes）**：
   - 固定圆径 `3.6–4.6 mm`，高对比描边：
     - `⊕` 逐元素相加（Element-wise Add / Residual）
     - `⊗` 逐元素相乘或矩阵乘（Element-wise Mul / MatMul）
     - `⊖` 差分/残差相减（Difference / Subtraction）
     - `C` 通道拼接（Concatenation）
     - `S` 激活门控（Sigmoid / Softmax / SiLU）
     - `σ` / `LN` 归一化或非线性映射胶囊
7. **训练状态与权重共享标识（Training State Badges）**：
   - **❄ 雪花徽章（Frozen）**：冰蓝底 `#E6F2FA` + `#2368A2` 矢量六角雪花，标记冻结骨干（如 SigLIP / SAM / LLaMA）；
   - **🔥 火焰徽章（Trainable）**：暖橙红底 `#FDECE6` + `#C84B31` 矢量火焰，标记可训练 Adapter / LoRA / Head；
   - **双向虚线耦合（Shared Weights / EMA）**：带胶囊标签的双箭头虚线连接孪生或师生分支。
8. **领域数据视觉缩略图（Domain Data Thumbnails）**：
   - 输入端、中间监督与输出端必须锚定真实感数据缩略图：光学遥感影像切片、SAR/DEM 地形晕渲网格、伪彩色注意力热力图、二值/多类分割掩膜、三维点云散点 + K-NN 拓扑边、高斯分布对齐曲线或对比学习环形嵌入图。

---

## 4. 宏微观耦合、正交布线与图例铁律

1. **宏微观虚线投影放大（Macro-to-Micro Zoom Callout）**：
   - 主干图中的核心模块外加高亮虚线选框，以两条半透明投影虚线（或锥形淡色投影束）引向下方或侧方的放大详情面板 `(b)` / `(c)`，在保持主干清爽的同时完整交代内部算子级连线。
2. **正交圆角折线布线（Orthogonal Rounded-Elbow Routing）**：
   - 严禁随意斜穿模块的凌乱直线；跨级跳跃连接（Skip Connections）、残差旁路（Residual Bypass）与多专家汇流总线（Bus）一律采用水平-垂直正交路径（带微圆角过渡），并用线型/颜色区分语义：
     - 主数据流：`0.80 pt` 深炭黑 `#2B2B28` 实线箭头；
     - 跨尺度跳跃连接 / 残差流：`0.75 pt` 朱砂红 `#B83B4A` 或钢青 `#2B6CB0` 正交折线箭头；
     - 损失梯度 / 仅训练期 / 权重共享：`0.65 pt` 虚线 `(3, 2)` 箭头。
3. **阶段燕尾导航条（Stage Chevron Banner）**：
   - 多阶段流水线在顶部或底部配置等高燕尾箭头条（如 `Stage I: Multi-Modal Encoding` → `Stage II: Cross-Scale Rectification` → `Stage III: Task Decoding`），一眼建立全局阅读动线。
4. **强制标准图例栏（Mandatory Neural Legend Bar）**：
   - 30 幅顶刊图中超过 85% 配备独立 `Legend` 框/底栏，集中解释图中出现的全部算子圆标（`⊕, ⊗, C, S`）、张量几何符号（特征体、下采样/上采样块）、状态图标（❄ Frozen / 🔥 Trainable）以及实虚线箭头语义。**无图例的复杂架构图视为不合格。**
5. **数学与维度排版规范**：
   - 模块卡片拒绝大段说明文（每个操作节点文本 ≤ 2 行，单行 ≤ 24 字符）；
   - 所有关键总线标注精确张量维度（如 $\mathbb{R}^{H\times W\times C}$、$\frac{H}{16}\times\frac{W}{16}\times 256$、$N\times D$）与数学符号（$Q, K, V, \mathcal{L}_{\text{total}}$）；
   - 全部文字字号 ≥ `5.2 pt`，任何文字包围盒不得与其它文字或框线重叠。
