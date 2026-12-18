"""Example 07 - End-to-end Headless PyQGIS + Publication Relief Atlas Plate (Archetype A).

Reads `examples/samples/gis_relief/` (DEM + D8 rivers + peaks + study_area), invokes headless PyQGIS
if available (falling back gracefully with instructions if QGIS is not installed), composes the
publication relief plate with a clean single-layer 28.2°N topographic profile, and runs `audit_plate`.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import LineString, Point

from cartoagent import palettes
from cartoagent.audit import audit_plate
from cartoagent.figma_bridge import sanitize_svg_for_figma
from cartoagent.frames import Plate
from cartoagent.qgis_engine import QgisMapJob, chaikin_smooth, find_qgis_root, run_qgis_spec, write_qgis_batch_spec
from cartoagent.theme import apply_theme, get_theme

DATA_DIR = ROOT / "examples" / "samples" / "gis_relief"
OUT_DIR = ROOT / "examples" / "output"
QGIS_OUT = OUT_DIR / "qgis_relief"
WORK_INP = QGIS_OUT / "_inputs"


def prepare_inputs() -> dict:
    WORK_INP.mkdir(parents=True, exist_ok=True)

    # 1. Read GeoTIFF DEM & geotransform tags directly from data1
    tif_path = DATA_DIR / "dem_hengduan_sample.tif"
    im = Image.open(tif_path)
    elev = np.asarray(im, dtype=np.float32)
    sx, sy = float(im.tag_v2[33550][0]), float(im.tag_v2[33550][1])
    x0, y0 = float(im.tag_v2[33922][3]), float(im.tag_v2[33922][4])
    h, w = elev.shape
    lon = x0 + (np.arange(w) + 0.5) * sx
    lat = y0 - (np.arange(h) + 0.5) * sy
    # Ascending latitude for NPZ convention
    elev = elev[::-1, :]
    lat = lat[::-1]
    npz_path = WORK_INP / "hengduan_dem.npz"
    np.savez_compressed(npz_path, elev=elev, lon=lon, lat=lat)

    # 2. Chain 2-point D8 river segments & apply Chaikin corner-cutting smoothing
    raw_rivers = gpd.read_file(DATA_DIR / "rivers.geojson")
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for geom in raw_rivers.geometry:
        if geom is None or geom.is_empty:
            continue
        cs = list(geom.coords) if geom.geom_type == "LineString" else [c for part in geom.geoms for c in part.coords]
        if len(cs) >= 2:
            segs.append((tuple(np.round(cs[0], 6)), tuple(np.round(cs[-1], 6))))

    adj: dict[tuple[float, float], list[tuple[int, tuple[float, float]]]] = defaultdict(list)
    for idx, (p, q) in enumerate(segs):
        adj[p].append((idx, q))
        adj[q].append((idx, p))
    used = [False] * len(segs)
    deg = {p: len(v) for p, v in adj.items()}

    def walk(start_pt, first_seg):
        chain = [start_pt]
        cur, s_idx = start_pt, first_seg
        while True:
            used[s_idx] = True
            a, b = segs[s_idx]
            nxt = b if a == cur else a
            chain.append(nxt)
            cur = nxt
            if deg[cur] != 2:
                break
            cands = [(j, o) for j, o in adj[cur] if not used[j]]
            if not cands:
                break
            s_idx = cands[0][0]
        return chain

    chains = []
    for s_pt in [p for p, d in deg.items() if d == 1]:
        for j, _ in list(adj[s_pt]):
            if not used[j]:
                chains.append(walk(s_pt, j))
    for i in range(len(segs)):
        if not used[i]:
            chains.append(walk(segs[i][0], i))

    polys = [LineString(c) for c in chains if len(c) >= 3]
    riv = gpd.GeoDataFrame(geometry=polys, crs="EPSG:4326").to_crs("EPSG:32647")
    riv["length_km"] = riv.geometry.length / 1000.0
    riv = riv[riv.length_km > 1.2].copy()
    riv["width_mm"] = (0.16 + 0.44 * np.clip(riv.length_km / 210.0, 0.0, 1.0) ** 0.60).round(2)
    riv["geometry"] = [
        LineString(chaikin_smooth(np.asarray(g_ll.coords), iterations=3))
        for g_ll in riv.to_crs("EPSG:4326").geometry
    ]
    riv = riv.set_crs("EPSG:4326", allow_override=True)
    rivers_path = WORK_INP / "rivers_smooth.geojson"
    riv.to_file(rivers_path, driver="GeoJSON")

    # 3. Extract smooth ~26 km guide curves along the 3 major river trunks for PAL Curved labeling
    riv_utm = riv.to_crs("EPSG:32647")

    def extract_curved_guide(lon_c: float, lat_c: float, half_win_m: float = 14000.0, offset_m: float = 1600.0) -> LineString:
        tgt = gpd.GeoSeries([Point(lon_c, lat_c)], crs="EPSG:4326").to_crs("EPSG:32647").iloc[0]
        dists = riv_utm.distance(tgt)
        trunk = riv_utm.iloc[int(dists.argmin())].geometry
        d0 = trunk.project(tgt)
        s_vals = np.linspace(max(0.0, d0 - half_win_m), min(trunk.length, d0 + half_win_m), 18)
        pts = np.array([[trunk.interpolate(s).x, trunk.interpolate(s).y] for s in s_vals])
        # Heavy smoothing so PAL curved glyphs follow a graceful valley arc without jitter
        sm = chaikin_smooth(pts, iterations=3)
        # Orient North-to-South (downstream) for steep N-S gorges, or West-to-East otherwise
        dx_span = sm[-1, 0] - sm[0, 0]
        dy_span = sm[-1, 1] - sm[0, 1]
        if abs(dy_span) > abs(dx_span):
            if sm[-1, 1] > sm[0, 1]:
                sm = sm[::-1]
        elif dx_span < 0:
            sm = sm[::-1]
        tang = sm[-1] - sm[0]
        norm = np.array([-tang[1], tang[0]]) / (np.hypot(tang[0], tang[1]) + 1e-6)
        if norm[0] < 0:
            norm = -norm
        sm_off = sm + norm * offset_m
        return LineString(sm_off)

    guide_rows = []
    for rname, rlon, rlat, off_m in [
        ("怒江", 98.76, 27.98, 2100.0),
        ("澜沧江", 98.934, 27.90, 2100.0),
        ("金沙江", 99.55, 27.72, 2200.0),
    ]:
        guide_rows.append({"name": rname, "geometry": extract_curved_guide(rlon, rlat, offset_m=off_m)})
    river_guides_path = WORK_INP / "river_curved_guides.geojson"
    gpd.GeoDataFrame(guide_rows, crs="EPSG:32647").to_crs("EPSG:4326").to_file(river_guides_path, driver="GeoJSON")

    # 4. Read peaks.csv & study_area.geojson from data1
    pk_df = pd.read_csv(DATA_DIR / "peaks.csv")
    in_frame_peaks = []
    off_frame_peaks = []
    lon_min, lat_min, lon_max, lat_max = float(lon[0]), float(lat[0]), float(lon[-1]), float(lat[-1])
    for _, row in pk_df.iterrows():
        rec = {
            "name": str(row["name"]),
            "lon": float(row["lon"]),
            "lat": float(row["lat"]),
            "elev_m": int(row["elev_m"]),
            "elev_str": f"{int(row['elev_m']):,} m".replace(",", " "),
        }
        if lat_min <= rec["lat"] <= lat_max and lon_min <= rec["lon"] <= lon_max:
            in_frame_peaks.append(rec)
        else:
            off_frame_peaks.append(rec)

    peak_files = []
    quad_map = {"卡瓦格博": ("above_right", 10), "白马雪山": ("above_right", 9), "哈巴雪山": ("above_left", 9)}
    for i, rec in enumerate(in_frame_peaks):
        p_file = WORK_INP / f"peak_{i}_{rec['name']}.geojson"
        gpd.GeoDataFrame(
            [{"name": rec["name"], "elev_str": rec["elev_str"], "geometry": Point(rec["lon"], rec["lat"])}],
            crs="EPSG:4326",
        ).to_file(p_file, driver="GeoJSON")
        quad, prio = quad_map.get(rec["name"], ("above_right", 9))
        peak_files.append((p_file, quad, prio))

    study_src = gpd.read_file(DATA_DIR / "study_area.geojson")
    study_path = WORK_INP / "study_area.geojson"
    study_src.to_file(study_path, driver="GeoJSON")

    # 5. Build 28.2°N A-A' transect & elevation profile (including 25 km N-S swath min/max envelope!)
    tlat = 28.20
    transect_lons = np.linspace(98.60, 100.05, 420)
    transect_path = WORK_INP / "transect.geojson"
    transect_ends_path = WORK_INP / "transect_ends.geojson"
    gpd.GeoDataFrame(
        [{"name": "A-A'", "geometry": LineString([(98.60, tlat), (100.05, tlat)])}],
        crs="EPSG:4326",
    ).to_file(transect_path, driver="GeoJSON")
    gpd.GeoDataFrame(
        [{"name": "A", "geometry": Point(98.60, tlat)}, {"name": "A\u2032", "geometry": Point(100.05, tlat)}],
        crs="EPSG:4326",
    ).to_file(transect_ends_path, driver="GeoJSON")

    iy_center = int(np.clip(np.searchsorted(lat, tlat) - 1, 0, h - 1))
    half_band = 13  # ~ +/- 7.5 km swath envelope around 28.2°N
    iy0, iy1 = max(0, iy_center - half_band), min(h, iy_center + half_band + 1)
    z_line = np.empty_like(transect_lons)
    z_swath_max = np.empty_like(transect_lons)
    z_swath_min = np.empty_like(transect_lons)
    for i, lv in enumerate(transect_lons):
        ix = int(np.clip(np.searchsorted(lon, lv) - 1, 0, w - 1))
        z_line[i] = elev[iy_center, ix]
        col_slice = elev[iy0:iy1, ix]
        z_swath_max[i] = float(np.max(col_slice))
        z_swath_min[i] = float(np.min(col_slice))

    profile_data = {
        "lat": tlat,
        "lon": np.round(transect_lons, 5).tolist(),
        "elev": np.round(z_line, 1).tolist(),
        "swath_max": np.round(z_swath_max, 1).tolist(),
        "swath_min": np.round(z_swath_min, 1).tolist(),
    }
    (WORK_INP / "profile_28_2N.json").write_text(json.dumps(profile_data), encoding="utf-8")

    # 6. Morphometric & vertical vegetation belt statistics
    flat = elev.ravel()
    band_defs = [
        ("冰雪带 · Nival", 5000, 9999, "#EEF2F6"),
        ("高山草甸 · Alpine meadow", 4200, 5000, "#C9C37E"),
        ("暗针叶林 · Subalpine conifer", 3200, 4200, "#4F6B45"),
        ("针阔混交林 · Mixed forest", 2500, 3200, "#7E9A5C"),
        ("河谷阔叶林 · Valley broadleaf", -9999, 2500, "#B7C99B"),
    ]
    belts = []
    for bname, lo, hi, col in band_defs:
        share = float(((flat >= lo) & (flat < hi)).mean() * 100.0)
        rng = "< 2 500 m" if hi == 2500 and lo < 0 else ("> 5 000 m" if hi == 9999 else f"{lo:,}–{hi:,} m".replace(",", " "))
        belts.append({"label": bname, "range": rng, "share_pct": round(share, 1), "color": col})

    stats = {
        "elev_min_m": int(np.min(flat)),
        "elev_max_m": int(np.max(flat)),
        "elev_mean_m": int(np.mean(flat)),
        "relief_m": int(np.max(flat) - np.min(flat)),
        "river_chains": int(len(riv)),
        "raw_river_segments": int(len(segs)),
        "dem_shape": [int(h), int(w)],
        "dem_bounds": [round(lon_min, 5), round(lat_min, 5), round(lon_max, 5), round(lat_max, 5)],
        "study_bounds": [round(float(v), 4) for v in study_src.total_bounds],
        "in_frame_peaks": in_frame_peaks,
        "off_frame_peaks": off_frame_peaks,
        "belts": belts,
    }
    (WORK_INP / "hengduan_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 7. Build headless PyQGIS job spec (projected to WGS 84 / UTM Zone 47N EPSG:32647)
    layers = [
        {
            "type": "dem_npz",
            "name": "hengduan_dem",
            "npz_path": str(npz_path),
            "vmin": float(stats["elev_min_m"]),
            "vmax": float(stats["elev_max_m"]),
            "snowline": 5150,
            "z_factor": 1.70,
            "shade_opacity": 0.52,
            "shade_smooth_sigma": 1.5,
            "coarse_shade": {"sigma": 10.0, "z_factor": 0.95, "opacity": 0.36, "blend": "softlight"},
            "contour_interval": 500,
            "contour_major": 2500,
            "contour_smooth_sigma": 2.2,
            "contour_minor_mm": 0.11,
            "contour_minor_opacity": 0.18,
            "contour_major_mm": 0.24,
            "contour_major_opacity": 0.40,
        },
        {
            "type": "lines",
            "name": "rivers_smooth",
            "path": str(rivers_path),
            "width_field": "width_mm",
            "color": "#266482",
            "casing_color": "#EAF3F7",
            "casing_extra_mm": 0.14,
            "opacity": 0.95,
        },
        {
            "type": "lines",
            "name": "river_curved_labels",
            "path": str(river_guides_path),
            "color": "#FFFFFF00",
            "width_mm": 0.01,
            "label_field": "name",
            "curved": True,
            "font_family": "Carto Serif SC",
            "label_italic": True,
            "font_size_pt": 7.5,
            "label_color": "#134A65",
            "halo_mm": 0.85,
            "letter_spacing": 0.8,
            "priority": 9,
        },
        {
            "type": "polygons",
            "name": "study_area_box",
            "path": str(study_path),
            "fill_color": "none",
            "stroke_color": "#8E5B4A",
            "stroke_width_mm": 0.30,
            "stroke_style": "dash",
            "opacity": 0.55,
        },
        {
            "type": "lines",
            "name": "transect_line",
            "path": str(transect_path),
            "color": "#A8332A",
            "width_mm": 0.36,
            "dash_pattern": [2.1, 1.1],
            "opacity": 0.92,
        },
        {
            "type": "points",
            "name": "transect_endpoints",
            "path": str(transect_ends_path),
            "marker": "circle",
            "size_mm": 0.98,
            "color": "#A8332A",
            "label_field": "name",
            "font_family": "Carto Serif SC",
            "label_bold": True,
            "font_size_pt": 7.2,
            "label_color": "#A8332A",
            "label_dist_mm": 0.55,
            "halo_mm": 0.80,
        },
    ]

    for p_file, quad, prio in peak_files:
        layers.append({
            "type": "points",
            "name": p_file.stem,
            "path": str(p_file),
            "marker": "peak",
            "size_mm": 2.55,
            "color": "#2A1D16",
            "label_expr": "\"name\" || '\\n' || \"elev_str\"",
            "font_family": "Carto Serif SC",
            "label_bold": True,
            "font_size_pt": 6.6,
            "label_color": "#241812",
            "label_dist_mm": 1.2,
            "label_quadrant": quad,
            "halo_mm": 0.90,
            "priority": prio,
        })

    job = QgisMapJob(
        job_id="hengduan_data1_relief",
        out_dir=str(QGIS_OUT),
        crs="EPSG:32647",
        extent=[98.50, 27.265, 100.20, 28.785],
        extent_crs="EPSG:4326",
        width_mm=96.0,
        dpi=520,
        background_color="#FCFBF7",
        map_background_color="#EDE6D6",
        frame_mm=0.34,
        frame_color="#2B2B28",
        margins_mm={"left": 5.2, "right": 4.8, "top": 4.6, "bottom": 4.2},
        layers=layers,
        grid={
            "crs": "EPSG:4326",
            "interval_x": 0.5,
            "interval_y": 0.5,
            "frame_style": "exterior_ticks",
            "frame_width_mm": 1.15,
            "frame_pen_mm": 0.26,
            "show_lines": True,
            "line_opacity": 0.20,
            "annotations": True,
            "precision": 1,
            "font_size_pt": 6.2,
            "sides": ["top", "bottom", "left", "right"],
            "vertical_lat": True,
        },
        scale_bar={
            "segment_length": 20,
            "segments": 2,
            "units": "km",
            "height_mm": 1.5,
            "font_size_pt": 6.2,
            "background": True,
            "bg_alpha": 0.88,
        },
        north_arrow={"width_mm": 5.2, "offset_right_mm": 3.0, "offset_top_mm": 3.0},
    )

    spec_path = WORK_INP / "qgis_job_hengduan.json"
    write_qgis_batch_spec([job], spec_path)
    print(f"Prepared A_relief inputs from {DATA_DIR}")
    print(f"  DEM: {h}x{w}, elev {stats['elev_min_m']}..{stats['elev_max_m']} m")
    print(f"  Rivers: {stats['raw_river_segments']} D8 segments -> {stats['river_chains']} smooth chains")
    print(f"  QGIS spec: {spec_path}")
    return {"spec_path": str(spec_path)}






def export_standalone_profile_svg(prof: dict, theme) -> Path:
    """Export standalone analytical A-A' transect profile SVG sanitized for Figma."""
    fig, ax = plt.subplots(figsize=(3.2, 1.35))
    plon = np.asarray(prof["lon"], dtype=float)
    pz = np.asarray(prof["elev"], dtype=float)
    pmax = np.asarray(prof["swath_max"], dtype=float)
    pmin = np.asarray(prof["swath_min"], dtype=float)
    k = np.ones(5) / 5.0
    pz_s = np.convolve(pz, k, mode="same")
    pz_s[:2], pz_s[-2:] = pz[:2], pz[-2:]
    pmax_s = np.convolve(pmax, k, mode="same")
    pmax_s[:2], pmax_s[-2:] = pmax[:2], pmax[-2:]

    ax.fill_between(plon, 0, pz_s, color="#D8C59E", alpha=0.65, linewidth=0)
    ax.plot(plon, pz_s, color="#7E4E36", linewidth=0.95)
    for rv in (98.860, 99.347):
        ax.axvline(rv, color="#266482", lw=0.6, ls=(0, (2.2, 1.5)), alpha=0.65)
    ax.set_xlim(98.60, 100.05)
    ax.set_ylim(0, 7200)
    ax.set_xticks([98.6, 99.1, 99.6, 100.0])
    ax.set_xticklabels(["98.6°E", "99.1°E", "99.6°E", "100.0°E"], fontsize=6.0)
    ax.set_yticks([0, 2000, 4000, 6000])
    ax.set_yticklabels(["0", "2 000", "4 000", "6 000"], fontsize=6.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.45)
        ax.spines[s].set_color("#8A857B")
    fig.tight_layout(pad=0.3)
    matplotlib.rcParams["svg.fonttype"] = "none"
    svg_p = OUT_DIR / "hengduan_28_2N_profile_figma.svg"
    fig.savefig(svg_p, transparent=True)
    plt.close(fig)
    sanitize_svg_for_figma(svg_p, target_width_px=420)
    return svg_p


def build_plate():
    stats = json.loads((WORK_INP / "hengduan_stats.json").read_text(encoding="utf-8"))
    prof = json.loads((WORK_INP / "profile_28_2N.json").read_text(encoding="utf-8"))
    res_raw = json.loads((WORK_INP / "qgis_job_hengduan.result.json").read_text(encoding="utf-8"))
    gmeta = res_raw["results"][0] if "results" in res_raw else res_raw

    t = apply_theme(get_theme("atlas"))
    W_MM, H_MM = 180.0, 162.0
    plate = Plate(
        paper="double",
        width_mm=W_MM,
        height_mm=H_MM,
        theme=t,
        kicker="THEMATIC ATLAS PLATE · ARCHETYPE A · PYQGIS 3.44 × FIGMA EDITION",
        title="横断山区 · 三江并流高山峡谷综合地形图",
        subtitle="四方向瑞士晕渲 × Chaikin 平滑水系 × 28.2°N 地形剖面 | Hengduan Ranges · WGS 84 / UTM 47N",
        caption=(
            "图 1  横断山区三江并流综合地形图。主图以高程分层设色叠加细—粗双尺度四方向瑞士晕渲（Multiply 叠底），"
            "配 500 m 等高线、Chaikin 平滑水系与沿河弯曲注记；右栏为高程统计、A—A′ 实测地形横剖面及垂直自然带谱。"
        ),
        source=(
            "数据：examples/samples/gis_relief（SRTM/ASTER DEM、水系、山峰、研究区）｜"
            "投影：WGS 84 / UTM 47N (EPSG:32647)｜制图：PyQGIS 3.44 × CartoAgent"
        ),
        header=31.0,
        footer=21.5,
    )

    mx, my, mw, mh = plate.map_area  # mm

    # ---------------- Left Hero Map Panel (exact projected aspect ratio) ----------------
    pw, ph = gmeta["page_size_mm"]
    img_w = 96.0
    img_h = img_w * (ph / pw)
    note_h = 6.2
    gap_v = 1.4
    map_ax = plate.embed_qgis_map(
        "main",
        [0.0, (note_h + gap_v) / mh, img_w / mw, img_h / mh],
        gmeta["framed_png"],
        frame=False,
    )

    # Off-map Yulong Snow Mountain cue along southern neatline (27.095°N is 19 km south of DEM edge)
    if stats["off_frame_peaks"]:
        yl = stats["off_frame_peaks"][0]
        pad_l, pad_b = 5.2, 4.2
        xf = (pad_l + (yl["lon"] - 98.50) / (100.20 - 98.50) * 96.0) / pw
        yf = pad_b / ph
        map_ax.plot(
            [xf], [yf + 0.006], marker="v", ms=4.6, mfc="#FCFBF7", mec="#2A1D16",
            mew=0.8, transform=map_ax.transAxes, clip_on=False, zorder=20,
        )
        tt = map_ax.text(
            0.795, yf + 0.006, f"{yl['name']} {yl['elev_str']} ↓",
            ha="right", va="bottom", fontsize=5.6, color="#241812",
            fontfamily=t.serif(), zorder=21, transform=map_ax.transAxes,
        )
        tt.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="#FFFFFFE6")])
        map_ax.plot(
            [0.800, xf - 0.004], [yf + 0.013, yf + 0.008],
            color="#5A5449", lw=0.42, ls=(0, (1.6, 1.2)), transform=map_ax.transAxes, zorder=20,
        )

    # Footnote strip under main map
    note_ax = plate.panel("note", [0.0, 0.0, img_w / mw, note_h / mh], frame=False)
    note_ax.set_xlim(0.0, img_w)
    note_ax.set_ylim(0.0, note_h)
    note_ax.text(
        0.0, note_h - 0.6,
        "注：玉龙雪山（5 596 m）位于 DEM 南界以南约 19 km，以图外引线符号标示；各主峰高程采用国家权威测绘值。",
        fontsize=5.4, color=t.ink_soft, va="top", fontfamily=t.sans(),
    )
    note_ax.text(
        0.0, note_h - 3.3,
        "研究区范围 98.20°–100.50°E / 26.75°–29.30°N · 比例尺约 1 : 1 700 000 · 四方位瑞士晕渲（315°/270°/355°/60°）",
        fontsize=5.35, color=t.ink_faint, va="top", fontfamily=t.sans(),
    )

    # ---------------- Right Analytical Sidebar (4 Editorial Cards) ----------------
    sx = (img_w + 2.6) / mw
    sw = (mw - img_w - 2.6) / mw
    side = plate.panel("side", [sx, 0.0, sw, 1.0], frame=False)
    SW = mw - img_w - 2.6
    SH = mh
    side.set_xlim(0.0, SW)
    side.set_ylim(0.0, SH)

    def draw_card(y_top: float, h_c: float, title: str, right_tag: str = "") -> float:
        y_bot = y_top - h_c
        side.add_patch(
            FancyBboxPatch(
                (0.2, y_bot + 0.35), SW - 0.5, h_c - 0.75,
                boxstyle="round,pad=0.0,rounding_size=1.3",
                facecolor="#F7F4EC", edgecolor="#DBD5C7", linewidth=0.55, zorder=1,
            )
        )
        side.text(2.6, y_top - 4.2, title, fontsize=6.6, fontweight="bold", color=t.ink, fontfamily=t.serif(), va="center", zorder=3)
        if right_tag:
            side.text(SW - 2.4, y_top - 4.2, right_tag, fontsize=5.4, color=t.ink_faint, fontfamily=t.sans(), va="center", ha="right", zorder=3)
        return y_bot

    hA, hB, hC, hD = 21.5, 31.0, 24.5, 24.5
    gap_c = (SH - (hA + hB + hC + hD)) / 3.0
    yA = draw_card(SH, hA, "高程分层设色 · Hypsometric", "m a.s.l.")
    yB = draw_card(yA - gap_c, hB, "A—A′ 地形横剖面 · 28.2°N", "W → E")
    yC = draw_card(yB - gap_c, hC, "图例 · Legend", "Symbols")
    yD = draw_card(yC - gap_c, hD, "山地垂直自然带谱 · Altitudinal Belts", "Share")

    # Card A: Hypsometric continuous ramp + morphometric summary
    cb_ax = plate.fig.add_axes([
        (mx + sx * mw + 4.2) / W_MM,
        (my + yA + 9.8) / H_MM,
        (SW - 8.4) / W_MM,
        3.0 / H_MM,
    ])
    cmap = palettes.palette("hypsometric").cmap()
    nstep = 64
    for i in range(nstep):
        cb_ax.add_patch(
            Rectangle(
                (i / nstep, 0.0), 1.0 / nstep + 0.0015, 1.0,
                transform=cb_ax.transAxes, facecolor=cmap((i + 0.5) / nstep),
                edgecolor="none", linewidth=0, zorder=2,
            )
        )
    cb_ax.add_patch(
        Rectangle((0.0, 0.0), 1.0, 1.0, transform=cb_ax.transAxes, facecolor="none", edgecolor="#7E796F", linewidth=0.45, zorder=3)
    )
    cb_ax.set_xlim(0.0, 1.0)
    cb_ax.set_ylim(0.0, 1.0)
    cb_ax.axis("off")
    vspan = stats["elev_max_m"] - stats["elev_min_m"]
    for val, lab in [(1500, "1 500"), (3000, "3 000"), (4500, "4 500"), (6000, "6 000")]:
        tx = (val - stats["elev_min_m"]) / vspan
        cb_ax.text(tx, 1.30, lab, transform=cb_ax.transAxes, ha="center", va="bottom", fontsize=5.35, color=t.ink_soft, fontfamily=t.sans())

    metrics = [
        ("最低", f"{stats['elev_min_m']:,}".replace(",", " ")),
        ("平均", f"{stats['elev_mean_m']:,}".replace(",", " ")),
        ("最高", f"{stats['elev_max_m']:,}".replace(",", " ")),
        ("起伏度", f"{stats['relief_m']:,}".replace(",", " ")),
    ]
    for i, (mk, mv) in enumerate(metrics):
        cx = 3.8 + (i + 0.5) * (SW - 7.6) / 4.0
        side.text(cx, yA + 6.0, mv, fontsize=6.6, color=t.ink, ha="center", fontfamily=t.sans(), fontweight="bold")
        side.text(cx, yA + 3.4, mk + " / m", fontsize=5.35, color=t.ink_faint, ha="center", fontfamily=t.sans())

    # Card B: A-A' Topographic Profile + +/-7.5 km Swath Envelope + Three Rivers Gorge Callouts
    prof_ax = plate.fig.add_axes([
        (mx + sx * mw + 4.4) / W_MM,
        (my + yB + 3.5) / H_MM,
        (SW - 8.2) / W_MM,
        (hB - 10.6) / H_MM,
    ])
    plon = np.asarray(prof["lon"], dtype=float)
    pz = np.asarray(prof["elev"], dtype=float)
    pmax = np.asarray(prof["swath_max"], dtype=float)
    pmin = np.asarray(prof["swath_min"], dtype=float)
    k = np.ones(5) / 5.0
    pz_s = np.convolve(pz, k, mode="same"); pz_s[:2], pz_s[-2:] = pz[:2], pz[-2:]
    pmax_s = np.convolve(pmax, k, mode="same"); pmax_s[:2], pmax_s[-2:] = pmax[:2], pmax[-2:]

    prof_ax.fill_between(plon, 0, pz_s, color="#D8C59E", alpha=0.65, linewidth=0)
    prof_ax.plot(plon, pz_s, color="#7E4E36", linewidth=0.90)

    for rv, rlbl, ha_dir, dx_lbl in [(98.860, "澜沧江", "right", -0.025), (99.347, "金沙江", "left", 0.025)]:
        prof_ax.axvline(rv, color="#266482", lw=0.58, ls=(0, (2.2, 1.5)), alpha=0.70, zorder=2)
        prof_ax.text(rv + dx_lbl, 6500, rlbl, fontsize=5.35, color="#1B5470", ha=ha_dir, va="top", fontfamily=t.serif())
    prof_ax.plot([98.977], [5120], marker="^", ms=3.4, mfc="#5A3927", mec="#5A3927", zorder=4)
    prof_ax.text(98.977, 5420, "白马脊", fontsize=5.35, color="#5A3927", ha="center", va="bottom", fontfamily=t.sans())

    prof_ax.set_xlim(98.60, 100.05)
    prof_ax.set_ylim(0, 7200)
    prof_ax.set_xticks([98.6, 99.1, 99.6, 100.0])
    prof_ax.set_xticklabels(["98.6°E", "99.1°E", "99.6°E", "100.0°E"])
    prof_ax.set_yticks([0, 2000, 4000, 6000])
    prof_ax.set_yticklabels(["0", "2 000", "4 000", "6 000"])
    prof_ax.tick_params(labelsize=5.35, length=1.4, width=0.4, pad=1.2, colors=t.ink_soft)
    for lbl in prof_ax.get_xticklabels() + prof_ax.get_yticklabels():
        lbl.set_fontfamily(t.sans())
    for s in ("left", "bottom"):
        prof_ax.spines[s].set_linewidth(0.45)
        prof_ax.spines[s].set_color("#B9B7AE")
    prof_ax.spines["top"].set_visible(False)
    prof_ax.spines["right"].set_visible(False)
    prof_ax.set_facecolor("none")
    prof_ax.text(0.012, 0.92, "A", transform=prof_ax.transAxes, fontsize=5.6, color=t.accent, fontfamily=t.serif(), fontweight="bold")
    prof_ax.text(0.988, 0.92, "A′", transform=prof_ax.transAxes, fontsize=5.6, color=t.accent, fontfamily=t.serif(), fontweight="bold", ha="right")
    prof_ax.text(0.985, 0.06, "VE ≈ 7.4×", transform=prof_ax.transAxes, fontsize=5.35, color=t.ink_faint, ha="right", fontfamily=t.sans())

    # Card C: Cartographic Legend (all light swatches carry dark crisp strokes)
    legend_rows = [
        ("500 m 等高线 · 2 500 m 加粗计曲线", "contour"),
        ("Chaikin 平滑水系 · 三江并流", "river"),
        ("A—A′ 地形剖面线（28.2°N）", "transect"),
        ("研究区边界（98.2°–100.5°E）", "study_box"),
        ("极高山主峰 / 5 150 m 现代雪线", "peak_snow"),
    ]
    yy = yC + hC - 7.8
    for label, kind in legend_rows:
        if kind == "contour":
            side.plot([2.8, 5.2], [yy - 0.35, yy - 0.35], color="#6E4A35", lw=2.2, alpha=0.28, solid_capstyle="round")
            side.plot([2.8, 5.2], [yy - 0.35, yy - 0.35], color="#5A3927", lw=1.05, alpha=0.62, solid_capstyle="round")
        elif kind == "river":
            side.plot([2.8, 5.2], [yy, yy], color="#266482", lw=1.55, solid_capstyle="round")
        elif kind == "transect":
            side.plot([2.8, 5.2], [yy, yy], color="#A8332A", lw=0.95, ls=(0, (2.0, 1.1)))
        elif kind == "study_box":
            side.add_patch(Rectangle((2.8, yy - 0.9), 2.4, 1.8, facecolor="none", edgecolor="#8E5B4A", linewidth=0.75, linestyle=(0, (2.0, 1.2)), zorder=5))
        elif kind == "peak_snow":
            side.plot([3.35], [yy], marker="^", ms=4.5, mfc="#2A1D16", mec="#2A1D16", mew=0.5)
            side.add_patch(Rectangle((4.15, yy - 0.85), 1.15, 1.7, facecolor="#EEF2F6", edgecolor="#52504A", linewidth=0.55, zorder=5))
        side.text(6.4, yy, label, fontsize=5.45, color=t.ink, va="center", fontfamily=t.sans())
        yy -= 3.45

    # Card D: Altitudinal Vegetation Belts
    yy = yD + hD - 7.8
    for b in stats["belts"]:
        edge_c = "#5C5850" if b["color"] in ("#EEF2F6", "#C9C37E", "#B7C99B") else "#3D4F35"
        side.add_patch(
            Rectangle((2.8, yy - 1.05), 3.0, 2.1, facecolor=b["color"], edgecolor=edge_c, linewidth=0.55, zorder=5)
        )
        side.text(7.2, yy, b["label"].split(" · ")[0], fontsize=5.5, color=t.ink, va="center", fontfamily=t.sans())
        side.text(SW - 9.4, yy, b["range"], fontsize=5.35, color=t.ink_soft, va="center", ha="right", fontfamily=t.sans())
        side.text(SW - 2.4, yy, f"{b['share_pct']:.1f}%", fontsize=5.45, color=t.ink, va="center", ha="right", fontfamily=t.sans(), fontweight="bold")
        yy -= 3.45

    plate.neatline(offset=3.0)

    # Artist-level deterministic audit
    rep = audit_plate(plate)
    print(rep.text())
    if not rep.ok:
        raise SystemExit("Artist audit failed!")

    png_out = OUT_DIR / "hengduan_relief_plate.png"
    pdf_out = OUT_DIR / "hengduan_relief_plate.pdf"
    svg_out = OUT_DIR / "hengduan_relief_plate_figma.svg"
    plate.save(png_out, dpi=350)
    plate.save(pdf_out)
    matplotlib.rcParams["svg.fonttype"] = "none"
    plate.save(svg_out)
    sanitize_svg_for_figma(svg_out)
    plt.close(plate.fig)

    prof_svg = export_standalone_profile_svg(prof, t)
    print("Saved PNG:", png_out)
    print("Saved PDF:", pdf_out)
    print("Saved Figma Plate SVG:", svg_out)
    print("Saved Figma Profile SVG:", prof_svg)





def main():
    if find_qgis_root() is None:
        print("QGIS not detected on this machine (run `carto qgis-info`). Skipping PyQGIS example 07.")
        return
    res = prepare_inputs()
    run_qgis_spec(res["spec_path"])
    build_plate()


if __name__ == "__main__":
    main()
