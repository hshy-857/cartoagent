"""Plate 07 - world population choropleth (F)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from cartoagent.theme import apply_theme, get_theme
from cartoagent.frames import Plate
from cartoagent import palettes
from cartoagent.furniture import halo

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "output"
OUT.mkdir(parents=True, exist_ok=True); OUT.mkdir(exist_ok=True)
DATA = ROOT / "examples/samples/gis_choropleth"
t = apply_theme(get_theme("atlas"))

g = gpd.read_file(DATA / "countries_wb.gpkg")
classes = [0, 1e6, 1e7, 5e7, 2e8, np.inf]
labels = ["< 100 万", "100 万–1 000 万", "1 000 万–5 000 万", "5 000 万–2 亿", "> 2 亿"]
colors = palettes.palette("verdant").classes(5)
def cidx(v):
    if pd.isna(v): return -1
    for i in range(5):
        if classes[i] <= v < classes[i+1]: return i
    return 4
g["cidx"] = g.pop_2023.apply(cidx)
g["fill"] = [colors[i] if i >= 0 else "#E6E3DB" for i in g.cidx]

plate = Plate(paper="double", theme=t,
    kicker="THEMATIC PLATE · 07  /  CHOROPLETH",
    title="世界人口分布 2023",
    subtitle="国家尺度分级设色与前十位人口大国  |  World population by country",
    caption="图 7  世界人口分布（2023）。按国家总人口分为五级（100 万 / 1 000 万 / 5 000 万 / 2 亿），浅灰为数据缺失；右下为人口前十位国家。",
    source="数据：World Bank SP.POP.TOTL（2023）· 边界：Natural Earth 1:50m · 制图：cartoagent · 投影：WGS 84 等距圆柱（示意）",
    header=31, footer=20)

ax = plate.panel("main", [0.0, 0.32, 1.0, 0.68])
ax.add_patch(Rectangle((-180,-60),360,152, facecolor="#F4F8FA", edgecolor="none", zorder=0))
g.plot(ax=ax, color=g.fill, edgecolor="#FFFFFF", linewidth=0.25)
for lon in (-120, -60, 0, 60, 120):
    ax.axvline(lon, color="#6B6558", lw=0.3, alpha=0.22, ls=(0, (1, 3)))
for lat in (-60, -30, 0, 30, 60):
    ax.axhline(lat, color="#6B6558", lw=0.3, alpha=0.22, ls=(0, (1, 3)))
for lon in (-120, -60, 0, 60, 120):
    tt = ax.text(lon, 92, f"{abs(lon)}°{'W' if lon < 0 else ('E' if lon > 0 else '')}", ha="center", va="bottom", fontsize=5.6, color="#4A4A46")
    halo(tt, 1.5)
for lat in (-60, -30, 0, 30, 60):
    tt = ax.text(-178, lat, f"{abs(lat)}°{'S' if lat < 0 else ('N' if lat > 0 else '')}", ha="left", va="center", fontsize=5.6, color="#4A4A46")
    halo(tt, 1.5)
ax.set_xlim(-180, 180); ax.set_ylim(-60, 92); ax.set_aspect("equal")
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_linewidth(t.frame); s.set_color(t.rule)

# legend
axl = plate.panel("legend", [0.0, 0.0, 0.54, 0.295], frame=False)
axl.set_xlim(0, 1); axl.set_ylim(0, 1); axl.set_xticks([]); axl.set_yticks([])
axl.text(0.03, 0.86, "人口分级 · Population", fontsize=7.4, fontfamily="Carto Serif SC")
for i, (lab, c) in enumerate(zip(labels, colors)):
    y = 0.62 - i * 0.115
    axl.add_patch(Rectangle((0.03, y), 0.055, 0.085, transform=axl.transAxes, facecolor=c, edgecolor="#FFFFFF", linewidth=0.5))
    axl.text(0.10, y + 0.042, lab, fontsize=6.2, va="center", color="#2B2B28")
axl.add_patch(Rectangle((0.03, 0.02), 0.055, 0.085, transform=axl.transAxes, facecolor="#E6E3DB", edgecolor="#FFFFFF", linewidth=0.5))
axl.text(0.10, 0.062, "数据缺失", fontsize=6.2, va="center", color="#2B2B28")

# top10 bars
axb = plate.panel("bars", [0.56, 0.0, 0.44, 0.295], frame=False)
axb.set_xlim(0, 1); axb.set_ylim(0, 1); axb.set_xticks([]); axb.set_yticks([])
axb.text(0.04, 0.90, "人口前十位 · Top 10", fontsize=7.4, fontfamily="Carto Serif SC")
top = g.dropna(subset=["pop_2023"]).nlargest(10, "pop_2023")
mx = top.pop_2023.max()
for i, r in enumerate(top.itertuples()):
    y = 0.80 - i * 0.072
    name = r.NAME_ZH if isinstance(r.NAME_ZH, str) and r.NAME_ZH else r.NAME
    axb.text(0.04, y, f"{i+1}  {name}", fontsize=5.3, color="#2B2B28", va="center")
    axb.add_patch(Rectangle((0.38, y - 0.013), 0.46 * r.pop_2023 / mx, 0.026, transform=axb.transAxes,
                            facecolor=colors[4], edgecolor="none", alpha=0.85))
    axb.text(0.96, y, f"{r.pop_2023/1e6:.0f} M", fontsize=5.35, color="#4A4A46", va="center", ha="right")

plate.neatline(offset=3.0)
plate.fig.savefig(OUT / "06_gis_choropleth_map.png", dpi=300)
plate.fig.savefig(OUT / "06_gis_choropleth_map.pdf")
print("saved")
