# CartoAgent · 期刊级空间制图与深度学习架构开源 Agent Skill (v0.3)

**把 GIS 空间数据与 AI 模型论文直接变成顶刊出版级图版（300+ DPI PNG · Type-42 矢量 PDF · Figma 可编辑 SVG · QGIS `.qgz` 工程）。**

`cartoagent` 是一套面向 **Google Antigravity**、**Claude Code**、**Cursor** 与 **Codex** 的标准开源 **Agent Skill + Python 确定性渲染与质量审计工具箱**，内置两大专职技能：

- **`cartography-studio`（QGIS × Figma 期刊级空间专题制图）**：支持 `A`–`I` 九大地图原型（高山峡谷四方向瑞士晕渲地形图、城市套色路网图底图、3×3 双变量耦合网格图、SCI 多尺度研究区三拼区位图、分级设色图、土地覆盖图、点符号图、OD 流线网络图）。
- **`dl-architecture-studio`（ISPRS 顶刊级深度学习网络框架图）**：提炼自 30 幅 *ISPRS JPRS* 顶刊架构总图，覆盖 `J1`–`J6` 六大神经网络原型，彻底告别简陋的“纯文字方框流程图”，内置三面受光 **2.5D 多通道特征长方体**、**3D 魔方体素**、**编码/解码棱台**、**1D Token 条带**、**2D 注意力矩阵**、**Mamba 四向交叉扫描网格**、**纯矢量雪花冻结(❄)/火焰微调(🔥)徽章**、**宏微观虚线放大投影**及**正交圆角布线引擎**。

---

## 样图画廊（全部由 `cartoagent` 自动生成并通过 `100/100` 严格审计）

| GIS 空间专题制图（`cartography-studio`） | 深度学习网络架构图（`dl-architecture-studio`） |
|---|---|
| ![横断山地形综合图版](assets/showcase/gis_hengduan_relief.png) | ![SpecMamba-UNet 架构](assets/showcase/dl_unet_mamba_j1.png) |
| **A · 横断山区高山峡谷综合地形图** — 无头 PyQGIS UTM 47N 四方向瑞士晕渲、Chaikin 平滑水系顺流弯曲注记与单层实测地形剖面 | **J1 · SpecMamba-UNet 编码—解码架构** — 四阶 U 形 2.5D 金字塔 + 三维膨胀体素与跨尺度注意力虚线投影放大 |
| ![SCI研究区多尺度三拼图](assets/showcase/gis_study_area_triptych.png) | ![GeoPerceiver-VLM 架构](assets/showcase/dl_multimodal_vlm_j2.png) |
| **D · SCI 多尺度研究区三拼区位图 `(a)(b)(c)`** — Albers 等积圆锥宏观定位 + 区域地形 + 斑马框核心研究区 | **J2 · GeoPerceiver-VLM 多模态微调架构** — 冻结骨干（❄）+ 可训练多源适配器与低秩 LoRA（🔥）+ 超球面对比对齐 |
| ![双变量网格](assets/showcase/gis_bivariate_urban.png) | ![TopoVoxel-3DNet 架构](assets/showcase/dl_pointcloud_voxel_j4.png) |
| **C · 开发强度 × 绿地覆盖双变量图版** — 色彩严格绑定的 3×3 九宫格矩阵与结构统计条 | **J4 · TopoVoxel-3DNet 点云体素融合架构** — K-NN 局部几何图 + 4D 魔方体素跨模态校准 + 训练/推理双模路由 |

---

## 1 分钟快速开始

详细安装步骤见 [**INSTALL.md**](INSTALL.md)，提示词模板与源数据清单见 [**USAGE.md**](USAGE.md)。

```bash
# 1. 安装 Python 核心引擎与 `carto` 命令行工具
pip install -e .

# 2. 一键渲染开源示例（02-05 深度学习顶刊架构图 + 06 分级设色地图，无需安装 QGIS 即可直接运行！）
python examples/02_dl_unet_mamba_j1.py
python examples/03_dl_multimodal_vlm_j2.py
python examples/04_dl_pointcloud_voxel_j4.py
python examples/06_gis_choropleth_map.py

# 3. 声明式 JSON 一键生成并严格审计双时相变化检测 / 时序记忆架构图（J3 & J5）
carto dl-render examples/samples/dl_specs/bimamba_cd_j3.json examples/samples/dl_specs/chronomem_j5.json --out examples/output --strict

# 4. 检测本机可选 QGIS 环境并运行无头 PyQGIS 地形综合图版示例
carto qgis-info
python examples/07_gis_qgis_relief_plate.py
```

---

## 安装为 AI 智能体 Skill

### Google Antigravity
- **方式 A（全局技能安装，推荐）**：将 `skills/cartography-studio` 与 `skills/dl-architecture-studio` 复制到用户技能目录 `~/.agents/skills/`（Windows 为 `C:\Users\<用户名>\.agents\skills\`）。
- **方式 B（项目级自动加载）**：仓库内置 [`.agents/skills.json`](.agents/skills.json) 与 [`plugin.json`](plugin.json)，在 Antigravity 中打开本仓库即自动挂载。

### Claude Code / Cursor / Codex (`npx skills`)
```bash
npx skills add <your-org>/cartoagent
# 或手动复制 skills/* 到 ~/.claude/skills/ 或项目 .agents/skills/
```

---

## 仓库目录结构

```text
cartoagent/
├── SKILL.md                        # 根级路由 Skill（兼容单根扫描器与 npx skills）
├── plugin.json                     # Antigravity 一体化插件清单
├── .agents/skills.json             # Antigravity 工作区自动发现配置
├── agents/openai.yaml              # Codex / OpenAI Agent Skill 元数据
├── INSTALL.md                      # 跨平台环境、QGIS 与多智能体详细安装说明
├── USAGE.md                        # 15 类图型提示词大全、源数据清单与审计工作流
├── skills/
│   ├── cartography-studio/         # GIS 空间专题制图技能（A–I 原型 + 设计规范库）
│   └── dl-architecture-studio/     # 深度学习网络架构图技能（J1–J6 原型 + 30幅顶刊设计 DNA）
├── cartoagent/                     # Python 渲染、无头 PyQGIS 桥接、Figma 导出与确定性审计引擎
├── examples/                       # 01–07 可直接运行脚本 + samples/ 轻量公开测试数据集
├── assets/                         # 品牌图标与画廊展示图
└── evals/evals.json                # 自动化 Agent Skill 评测基准集
```

## 开源许可

本项目采用 [MIT License](LICENSE) 开源；内置 `Carto Serif/Sans SC` 字体子集遵循 SIL Open Font License 1.1；随附 `examples/samples/` 微型空间测试数据来自 Natural Earth（公有领域）、AWS Terrain Tiles（SRTM/ASTER 公有领域）与 World Bank（CC BY 4.0）。
