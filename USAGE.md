# CartoAgent 使用指南与提示词手册（USAGE.md）

## 一、如何唤醒与高效使用 Skill

- **自然语言自动路由**：当您提到“深度学习网络框架图 / 模型架构图 / U-Net / Mamba / VLM / PyTorch 可视化”时，智能体会自动激活 `dl-architecture-studio`；当您提到“地形图 / 区位三拼图 / 双变量地图 / 分级设色图 / QGIS 制图”时，智能体会自动激活 `cartography-studio`。
- **显式锁定技能（推荐科研正式出图）**：在提示词首句写明 **`请使用 dl-architecture-studio 技能...`** 或 **`请使用 cartography-studio 技能...`**。

---

## 二、深度学习网络架构图（`dl-architecture-studio` · J1–J6）

### 1. 支持的六大顶刊架构原型

| 代号 | 架构原型 | 适用模型场景 | 参考示例 |
|---|---|---|---|
| **J1** | 多尺度编码-解码 + 微观算子块虚线放大 | U-Net、SegFormer、Mamba-UNet、超分重建 | `examples/02_dl_unet_mamba_j1.py` |
| **J2** | 多模态基础模型 / VLM + 冻结骨干(❄)与 LoRA 微调(🔥) | 遥感 VLM、SAM 提示分割、PEFT 微调、对比学习 | `examples/03_dl_multimodal_vlm_j2.py` |
| **J3** | 双流孪生 / 跨域对齐与多阶段燕尾流 | 双时相变化检测、Optical-SAR 融合、师生 EMA | `examples/samples/dl_specs/bimamba_cd_j3.json` |
| **J4** | 三维点云 K-NN 拓扑图与四维魔方体素融合 | LiDAR 点云分割/重定位、多时相地块 4D 体素 | `examples/04_dl_pointcloud_voxel_j4.py` |
| **J5** | 长时序记忆库检索与条件触发重排闭环 | 连续帧目标跟踪、生态通量长时序监测、检索+重排 | `examples/samples/dl_specs/chronomem_j5.json` |
| **J6** | 显式物理先验引导与神经混合专家（MoE） | 频谱/辐射/地统计物理先验融合、不确定性拒识 | `examples/05_dl_physics_moe_j6.py` |

### 2. 高质量提示词模板

#### 场景 A：从论文方法描述直接画顶刊架构图
```text
请使用 dl-architecture-studio 技能，为模型【模型名称】绘制一张 ISPRS JPRS 顶刊风格的深度学习网络架构图：
- 原型：J1 四阶编码-解码 + 微观模块虚线放大
- 输入/输出：输入高分光学遥感切片 H×W×3，输出建筑物分割掩膜 H×W×1 与显著性热图
- 宏观主干 (a)：编码器 H/4·64 → H/8·128 → H/16·256 → H/32·512，跨层红色正交跳跃连接经注意力门控拼接解码
- 微观放大面板：(b) 三维膨胀空谱体素块；(c) Q/K/V 跨尺度注意力热力矩阵块
- 损失与交付：监督损失 L_BCE + λL_Dice；双栏 180 mm 宽，配底部 Legend 图例栏，输出 300 DPI PNG、矢量 PDF 与 Figma SVG，并通过 audit_dl_plate 与 carto audit --strict 满分校验。
```

#### 场景 B：直接把 PyTorch 模型代码（`.py`）转成顶刊架构图
```text
请使用 dl-architecture-studio 技能，解析我项目中的 model.py（PyTorch nn.Module），提取各阶段特征图分辨率/通道维度变化、冻结/可训练模块状态与核心创新子模块连线，绘制一张顶刊出版级网络架构图（导出 PNG、矢量 PDF 与 Figma SVG），并确保 audit_dl_plate 达到 95 分以上且零文字碰撞。
```

---

## 三、GIS 空间专题制图（`cartography-studio` · A–I）

### 1. 常用制图提示词模板

#### 地形综合图（Archetype A · PyQGIS）
```text
请使用 cartography-studio 技能，基于 examples/samples/gis_relief 中的 DEM、水系、山峰与研究区数据，使用无头 PyQGIS（UTM 47N 投影）制作一张期刊级高山峡谷综合地形图版：包含四方向瑞士晕渲正片叠底、500 m 等高线、Chaikin 平滑水系与顺流弯曲注记、单层实测地形横剖面、整数比例尺、指北针、外刻度经纬网、图例与垂直自然带谱，导出 PNG/PDF/SVG/.qgz 并通过严格质量审计。
```

#### 分级设色 / 双变量 / 区位三拼图（Archetypes C / D / F）
```text
请使用 cartography-studio 技能，读取 examples/samples/gis_choropleth/countries_wb.gpkg，制作一张五级顺序色板分级设色专题图版（显式区分数据缺失类别，附前十位排行条形子图、经纬网与完整数据源注记），导出 300 DPI PNG 与矢量 PDF 并通过 carto audit --strict。
```

### 2. 全类型源数据准备核查表
在准备自有业务数据时，请查阅 [`examples/samples/SOURCE_DATA_CHECKLIST.md`](examples/samples/SOURCE_DATA_CHECKLIST.md)，其中逐项列出了 **深度学习 `J1`–`J6`** 与 **GIS `A`–`I`** 共 15 类图件的最小必需字段、推荐投影与文件格式。

---

## 四、`carto` 命令行工具速查

```bash
carto palettes [--kind sequential|diverging|categorical|terrain]  # 查看 18 套内置学术色板
carto theme [journal|atlas|night]                                 # 查看排版字号与边距参数
carto qgis-info                                                   # 检测本机 QGIS / PyQGIS 环境
carto qgis-render <qgis_job.json>                                 # 无头 PyQGIS 渲染地图面板与 .qgz
carto dl-render <arch_spec.json> --out examples/output --strict   # 声明式渲染并严格审计深度学习架构图
carto figma-tokens --out examples/output/figma --svgs <file.svg>  # 导出 Figma 设计变量并清洗可编辑 SVG
carto audit <image1.png> [image2.png ...] --strict                # 印刷分辨率、边距裁切、死角与色彩审计
```
