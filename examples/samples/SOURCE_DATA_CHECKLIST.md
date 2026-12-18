# 全类型制图源数据总清单（深度学习网络架构 J1–J6 + GIS 空间专题制图 A–I）

本清单汇总了 `cartoagent` 支持的全部 **15 类顶刊科研图件**（其中 **深度学习网络架构图 6 大细分原型 `J1`–`J6`**，**GIS 空间专题地图与方法图 9 大原型 `A`–`I`**）在正式业务出图与逐类测试时所需的源数据规范。所有配套实测数据均已整理保存在`examples/samples/` 及用户工作区。

---

## 一、深度学习网络架构图（6 大细分原型 · `01_DL_Architectures_J1_J6/`）

> 对标收集的 3 期共 **30 幅 2025 *ISPRS JPRS* 顶刊架构图**（DOI 元数据索引见 `examples/samples/dl_specs/arch_catalog_isprs30.json`）。
> 实际业务测试中，您只需提供 **① 论文方法文字大纲（Markdown/Word）或 PyTorch `nn.Module` 代码（`.py`）** + **② 1–3 张领域输入/输出样例小图（可选，无实图时引擎可自动合成遥感/地形/点云/热力缩略图）**。

| 原型代号 | 架构类型 | 典型适用模型 | 必需源数据（★最小测试包） | 可选增强素材 | 本地测试包路径 |
|---|---|---|---|---|---|
| **J1** | 多尺度编码-解码 + 微观块虚线放大 | U-Net、SegFormer、Mamba-UNet、超分重建 | ★各阶分辨率与通道维度表（`H/4..H/32`）、★跳跃连接方式、★1–2 个创新微块内部算子流 | 输入影像切片、分割真值/预测掩膜、显著性热图 | `01_DL_Architectures_J1_J6/J1_unet_encoder_decoder/` |
| **J2** | 多模态基础模型 / VLM + 冻结与 LoRA 微调 | 遥感 VLM、SAM 提示分割、CLIP/SigLIP + LLaMA 微调 | ★多模态输入清单、★冻结（❄）与可训练（🔥）模块划分、★Token 长度与 LoRA 秩 $r$ / MoE 路由 | RGB/SAR/DEM 配对切片、Prompt 问答对 JSON、对比损失公式 | `01_DL_Architectures_J1_J6/J2_multimodal_vlm_lora/` |
| **J3** | 双流孪生 / 跨域对齐与阶段燕尾流 | 双时相变化检测、Optical-SAR 融合、师生 EMA 域自适应 | ★双分支配对关系（Shared Weights / EMA / 异构）、★跨分支差分/交互算子、★三阶段划分 | T1/T2 双时相切片、变化掩膜、源域-目标域分布对齐图 | `01_DL_Architectures_J1_J6/J3_siamese_cross_domain/` |
| **J4** | 三维点云 K-NN 图与四维魔方体素融合 | LiDAR 点云分割/重定位、多时相地块 4D 体素与图网络 | ★点云采样维度（`N×3 → Ns×K×C`）或体素维度（`H×W×S`）、★几何建图/亲和矩阵逻辑 | 点云 CSV（`x,y,z,intensity`）、多时相 `.npz`、训练/推理双路径说明 | `01_DL_Architectures_J1_J6/J4_3d_pointcloud_voxel/` |
| **J5** | 长时序记忆库检索与条件触发重排 | 365 天生态通量/作物监测、视频卫星跟踪、检索+重排闭环 | ★时间步序列长度 $T$、★Memory Bank 槽位数 $K$、★条件触发准则（$u_t > \tau$）与反馈闭环 | 多日时间序列 CSV、连续帧切片 `frame_t1..t3`、记忆库配置 JSON | `01_DL_Architectures_J1_J6/J5_temporal_memory_trigger/` |
| **J6** | 物理先验引导与神经混合专家（MoE） | 辐射/频域/地统计物理引导网络、多尺度专家门控、不确定性拒识 | ★显式物理算子定义、★数据分支维度、★专家分工区间与路由输入、★概率融合公式 | RAPS 功率谱/地形曲率图、专家路由权重 CSV、拒识阈值 $\tau$ | `01_DL_Architectures_J1_J6/J6_physics_guided_moe/` |

---

## 二、GIS 空间专题制图与科研方法图（9 大原型 · `02_GIS_Cartography_A_I/`）

| 类型 | 图型名称 | 必需源数据图层（★最小测试包） | 关键属性字段与格式要求 | 推荐投影 / 规范 | 本地测试包路径 |
|---|---|---|---|---|---|
| **A** | 高山峡谷地形综合图 | ★DEM（GeoTIFF）、★河流水系、★山峰点、★研究区边界 | `elev`（m）、`name/elev_m/lon/lat`（CSV/GeoJSON） | 区域 UTM（如 EPSG:32647） | `02_GIS_Cartography_A_I/A_relief/` |
| **B** | 城市肌理与图底关系图 | ★建筑物面、★道路网、★水系面/线、★绿地公园、★地标点 | `fclass`（道路等级）、`name`；GeoPackage（`.gpkg`） | 城市对应 UTM 分带（1:25 000） | `02_GIS_Cartography_A_I/B_urban/` |
| **C** | 双变量空间耦合网格图 | ★规则分析网格（500 m/1 km）、★双变量统计表、★研究区框 | `cell_id`、`valueA`、`valueB`（GPKG + CSV） | 等积或 UTM 投影；3×3 分位数分级 | `02_GIS_Cartography_A_I/C_bivariate/` |
| **D** | SCI 多尺度研究区三拼图 | ★宏观国界/省界、★区域水系湖泊、★核心研究区框、★剖面条带 | `ADM0_A3`、`name`（GPKG + GeoJSON） | 全国 Albers 等积圆锥 + 核心区斑马框 | `02_GIS_Cartography_A_I/D_locator/` |
| **E** | 科研方法总体流程图 | ★分阶段模块大纲、核心数学公式、分支配色语义 | Markdown / Word 结构化步骤列表 | 双栏 180 mm 宽，严禁大段论文原文堆砌 | `02_GIS_Cartography_A_I/E_framework/` |
| **F** | 行政区划单变量分级设色图 | ★行政单元多边形、★统计指标表、★单位与年份说明 | `iso_a3/code`、`value`、`unit`（GPKG + CSV，需标缺失值） | 全球罗宾森/等积投影；4–5 级顺序色阶 | `02_GIS_Cartography_A_I/F_choropleth/` |
| **G** | 土地利用/土地覆盖分类图 | ★土地分类面图层、★分类体系与标准色表 | `class_code`、`class_name`、`color`（GPKG + CSV） | 区域 UTM；分类色≤9 类且明度均衡 | `02_GIS_Cartography_A_I/G_landcover/` |
| **H** | 多维点符号专题地图 | ★事件/站点坐标表、★分级设色/大小映射字段、底图边界 | `lon`、`lat`、`mag/value`、`depth/category`（CSV/GPKG） | 区域等积/等角投影；重叠点需引线标注 | `02_GIS_Cartography_A_I/H_points/` |
| **I** | 空间流线与 OD 网络图 | ★节点坐标表（机场/城市）、★有向/无向连接边表 | `id/lon/lat`、`src/dst/weight`（CSV + GPKG） | Albers 圆锥；大流量边置顶 + 低透明度底网 | `02_GIS_Cartography_A_I/I_flow/` |
