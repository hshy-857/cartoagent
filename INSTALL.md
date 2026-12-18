# CartoAgent 安装与环境配置指南（INSTALL.md）

`cartoagent` 由 **Agent Skill 指令集（`skills/`）** 与 **本地 Python 确定性渲染/审计引擎（`cartoagent/`）** 两部分组成。

- **深度学习网络架构图（`dl-architecture-studio`，`J1`–`J6`）** 与 **基础矢量统计地图**：**仅需 Python >= 3.10**，开箱即用，无需安装 QGIS。
- **高级 GIS 空间投影与地形晕渲制图（`cartography-studio`，`A`–`D` 无头空间渲染与 `.qgz` 交付）**：建议安装本地 **QGIS 3.28+ / 3.44 LTR**。

---

## 一、安装 Python 核心引擎

```bash
# 克隆仓库后进入根目录
cd cartoagent

# 推荐使用虚拟环境或 Conda 环境，以可编辑模式安装
pip install -e .

# 验证 CLI 是否就绪（应列出 18 套期刊色板）
carto palettes
```

---

## 二、（可选）配置 QGIS / PyQGIS 无头空间制图环境

`cartoagent` 会自动扫描系统常见路径发现本机 QGIS：
- **Windows**：自动检测 `C:\Program Files\QGIS*`、`C:\OSGeo4W`、`C:\OSGeo4W64` 及系统 `PATH` 中的 `python-qgis-ltr.bat` / `python-qgis.bat`。
- **macOS**：自动检测 `/Applications/QGIS-LTR.app` 与 `/Applications/QGIS.app`。
- **Linux**：自动检测 `/usr/bin/qgis` 与系统 Python `qgis.core`。

如果您的 QGIS 安装在自定义目录，只需设置环境变量 `CARTO_QGIS_ROOT`：

```powershell
# Windows PowerShell 示例
$env:CARTO_QGIS_ROOT = "D:\CustomPath\QGIS"
carto qgis-info
```

```bash
# macOS / Linux 示例
export CARTO_QGIS_ROOT="/opt/qgis"
carto qgis-info
```

---

## 三、将 Skill 安装到您的 AI 编程智能体

### 1. Google Antigravity

#### 方式 A：安装到全局用户技能目录（推荐，所有工程均可直接调用）

- **Windows PowerShell**：
  ```powershell
  New-Item -ItemType Directory -Force "$HOME\.agents\skills" | Out-Null
  Copy-Item -Recurse -Force .\skills\dl-architecture-studio "$HOME\.agents\skills\dl-architecture-studio"
  Copy-Item -Recurse -Force .\skills\cartography-studio "$HOME\.agents\skills\cartography-studio"
  ```
- **macOS / Linux**：
  ```bash
  mkdir -p ~/.agents/skills
  cp -R ./skills/dl-architecture-studio ~/.agents/skills/
  cp -R ./skills/cartography-studio ~/.agents/skills/
  ```

安装后新建对话，Antigravity 即会按需自动激活 `dl-architecture-studio` 与 `cartography-studio`。

#### 方式 B：项目内零拷贝引用（`.agents/skills.json`）

在任意业务工程根目录下创建 `.agents/skills.json`，指向本仓库的 `skills` 目录：
```json
{
  "entries": [
    { "path": "/absolute/path/to/cartoagent/skills" }
  ]
}
```

### 2. Claude Code / Cursor / Codex / `npx skills`

- **一键 CLI 安装（推送到 Git 仓库后）**：
  ```bash
  npx skills add <your-github-org>/cartoagent
  ```
- **本地手动安装到 Claude Code**：
  ```bash
  mkdir -p ~/.claude/skills
  cp -R ./skills/dl-architecture-studio ~/.claude/skills/
  cp -R ./skills/cartography-studio ~/.claude/skills/
  ```

---

## 四、安装后快速验收自检

运行以下两条命令，若全部输出 `score 100/100 | PASS` 则说明环境 100% 就绪：

```bash
# 自检 1：声明式深度学习网络架构渲染 + 严格质量审计
carto dl-render examples/samples/dl_specs/bimamba_cd_j3.json --out examples/output --strict

# 自检 2：Python GIS 专题地图示例渲染 + 严格图像审计
python examples/06_gis_choropleth_map.py
carto audit examples/output/06_gis_choropleth_map.png --strict
```
