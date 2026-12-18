# 深度学习网络架构图业务输入模板（DL Architecture Brief Templates）

## 模板 A（J1 原型）：多尺度编码-解码 + 微观模块虚线放大
- **模型名称**：SpectralMamba-UNet
- **输入 / 输出缩略图**：高分辨率光学遥感切片 $X \in \mathbb{R}^{H\times W\times 3}$ → 建筑物精细分割掩膜 $\hat{Y} \in \{0,1\}^{H\times W}$
- **宏观主干 `(a)`**：4 阶段对称编码-解码金字塔（$C = 64, 128, 256, 512$；空间尺度 $H/4, H/8, H/16, H/32$），跨层红色正交跳跃连接经 `CSAF` 融合圆标汇入解码器
- **微观放大块 `(b)`**：Spatial-Spectral VSS Block（LayerNorm → 双分支：左路 Linear + DWConv + 四向 Cross-Scan `S6`；右路 Linear + SiLU 门控 `⊗` → 残差 `⊕`）
- **微观放大块 `(c)`**：Cross-Scale Attention Fusion（高/低层特征 → $Q, K, V$ 切片 → `⊗` MatMul → `S` Softmax 注意力热力网格 $W$ → `⊗` → `C` Concat）
- **损失监督**：$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{BCE}} + \lambda \mathcal{L}_{\mathrm{Dice}}$

## 模板 B（J2 原型）：多模态遥感基础模型 / VLM + 冻结骨干与 LoRA 微调
- **模型名称**：GeoPerceiver-VLM
- **多模态输入**：光学 RGB 影像 + 数字高程 DEM 晕渲 + 文本指令 Prompt Tokens
- **参数状态**：视觉编码器 `SigLIP-L/14`（❄ Frozen）+ 多尺度空谱适配器 `Adapter`（🔥 Trainable）+ `Perceiver Resampler` 潜在查询条带 `[q_1..q_M]` + 大语言模型 `LLaMA-3`（❄ Frozen 主权重 $W_0$ + 🔥 LoRA 低秩旁路 $\Delta W = BA$）
- **对比优化与输出**：视觉-语义环形对比对齐 $\mathcal{L}_{\mathrm{InfoNCE}}$ + 地物推理文本卡片与变化掩膜解码

## 模板 C（J3/J4 原型）：双流孪生 / 三维点云与魔方体素时空融合
- **模型名称**：TopoVoxel-3DNet
- **输入数据**：LiDAR 点云 $P \in \mathbb{R}^{N\times 3}$（含局部 K-NN 几何建图）与多时相光谱魔方体素 $\mathcal{V} \in \mathbb{R}^{H\times W\times S}$
- **双分支耦合**：几何拓扑流与时空体素流（`Shared Weights` / 跨层特征校准 `Block 1..L`），训练期实线监督 $\mathcal{L}_{\mathrm{geo}} + \mathcal{L}_{\mathrm{kl}}$，推理期虚线直通分类头
