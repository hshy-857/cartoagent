"""Plate 04 - colour system specimen derived from the reference sheets."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from cartoagent.theme import apply_theme, get_theme
from cartoagent.frames import Plate
from cartoagent import palettes

OUT = Path(__file__).resolve().parents[1] / "examples" / "output"
OUT.mkdir(parents=True, exist_ok=True)
t = apply_theme(get_theme("atlas"))
plate = Plate(paper="double", theme=t,
    kicker="DESIGN SYSTEM · 04  /  COLOUR",
    title="制图色彩系统",
    subtitle="从参考图集提取的连续、发散与分类色板  |  Cartographic colour system",
    caption="图 4  制图色彩系统。四级顺序色板用于单变量分级，五级发散色板用于带中性中点的异常值，分类色板用于地表覆盖；所有色值均可在 cartoagent.palettes 中直接调用。",
    source="色值来源：期刊专题制图标准色板集（四级绿阶 / 紫阶 / 红蓝五色 / 九宫格）· 扩展：cartoagent",
    header=31, footer=20)

cards = [
    ("verdant", "单变量 · 分级绿", "植被、适宜性、单变量分级"),
    ("violet", "单变量 · 分级紫", "密度、强度、冷色系分级"),
    ("ocean", "单变量 · 海洋蓝", "降水、水系、冷色连续量"),
    ("terracotta", "单变量 · 陶土", "干旱、热浪、土壤属性"),
    ("redblue", "发散 · 红蓝五级", "异常值、趋势、正负偏离"),
    ("landcover", "分类 · 地表覆盖", "耕地、林地、水体、建设用地"),
]
left, bottom, gap = 0.0, 0.035, 0.018
cw = (1 - 2 * gap) / 3
ch = (1 - bottom - gap) / 2

for k, (name, title, use) in enumerate(cards):
    col = k % 3
    row = 1 - k // 3
    ax = plate.panel(f"card{k}", [left + col * (cw + gap), bottom + row * (ch + gap), cw, ch])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#FBF9F3")
    pal = palettes.palette(name)
    ax.text(0.06, 0.90, title, fontsize=8.4, fontfamily="Carto Serif SC", color="#1D1D1B")
    ax.text(0.06, 0.825, name, fontsize=5.6, color="#8A8A84")
    n = len(pal)
    if n <= 6:
        bw = 0.88 / n
        for i, c in enumerate(pal):
            ax.add_patch(Rectangle((0.06 + i * bw, 0.42), bw, 0.30, transform=ax.transAxes,
                                   facecolor=c, edgecolor="#FFFFFF", linewidth=0.6))
            ax.text(0.06 + i * bw + bw / 2, 0.375, c, transform=ax.transAxes, ha="center", va="top",
                    fontsize=5.3, color="#4A4A46")
    else:
        first, second = pal[:5], pal[5:]
        for row_i, (chunk, yy) in enumerate(((first, 0.53), (second, 0.30))):
            bw = 0.88 / len(first)
            for i, c in enumerate(chunk):
                ax.add_patch(Rectangle((0.06 + i * bw, yy), bw, 0.15, transform=ax.transAxes,
                                       facecolor=c, edgecolor="#FFFFFF", linewidth=0.6))
                ax.text(0.06 + i * bw + bw / 2, yy - 0.012, c, transform=ax.transAxes,
                        ha="center", va="top", fontsize=5.3, color="#4A4A46")
    uy = 0.125 if n > 6 else 0.24
    ax.text(0.06, uy, use, fontsize=5.4, color="#4A4A46")
    ax.text(0.06, uy - 0.09, f"{n} classes · {pal.kind}", fontsize=5.3, color="#8A8A84")

plate.neatline(offset=3.0)
plate.fig.savefig(OUT / "01_palette_system.png", dpi=300)
plate.fig.savefig(OUT / "01_palette_system.pdf")
print("saved")
