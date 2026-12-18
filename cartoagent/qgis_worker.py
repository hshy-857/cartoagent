"""Headless PyQGIS worker executed inside OSGeo4W / QGIS Python.

Consumes a declarative JSON job specification produced by `cartoagent.qgis_engine`
and produces:
  - Georeferenced GeoTIFFs (elevation + multi-directional Swiss hillshade)
  - Contour & hydrology vector layers
  - A complete standalone QGIS 3.x project (`.qgz`)
  - High-DPI framed `QgsPrintLayout` PNG + borderless canvas PNG
  - Editable layered vector SVG (`exportLayersAsSvgGroups=True`) + vector PDF
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr

from qgis.PyQt.QtCore import QSize, Qt, QVariant
from qgis.PyQt.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCategorizedSymbolRenderer,
    QgsColorRampShader,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsDrawSourceEffect,
    QgsDropShadowEffect,
    QgsEffectStack,
    QgsFillSymbol,
    QgsInnerGlowEffect,
    QgsLayoutExporter,
    QgsLayoutItemMap,
    QgsLayoutItemMapGrid,
    QgsLayoutItemPicture,
    QgsLayoutItemScaleBar,
    QgsLayoutMeasurement,
    QgsLayoutPoint,
    QgsLayoutSize,
    QgsLineSymbol,
    QgsMapSettings,
    QgsMapRendererCustomPainterJob,
    QgsMarkerSymbol,
    QgsOuterGlowEffect,
    QgsPalLayerSettings,
    QgsProject,
    QgsProperty,
    QgsRasterLayer,
    QgsRasterShader,
    QgsRectangle,
    QgsRendererCategory,
    QgsRuleBasedRenderer,
    QgsSimpleFillSymbolLayer,
    QgsSimpleLineCallout,
    QgsSimpleLineSymbolLayer,
    QgsSimpleMarkerSymbolLayer,
    QgsSingleBandGrayRenderer,
    QgsSingleBandPseudoColorRenderer,
    QgsSymbol,
    QgsSymbolLayer,
    QgsTextBufferSettings,
    QgsTextFormat,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
    QgsPrintLayout,
)

gdal.UseExceptions()


# ---------------------------------------------------------------------------
# Color & DEM raster utilities
# ---------------------------------------------------------------------------
def _make_crs(crs_str: str) -> QgsCoordinateReferenceSystem:
    s = crs_str.strip()
    if s.startswith("+proj="):
        return QgsCoordinateReferenceSystem.fromProj(s)
    return QgsCoordinateReferenceSystem(s)


def _qcolor(hex_or_rgba: str, alpha: float | None = None) -> QColor:
    s = hex_or_rgba.strip()
    if s.startswith("#") and len(s) == 9:
        r = int(s[1:3], 16)
        g = int(s[3:5], 16)
        b = int(s[5:7], 16)
        a = int(s[7:9], 16)
        c = QColor(r, g, b, a)
    else:
        c = QColor(s)
    if alpha is not None:
        c.setAlphaF(max(0.0, min(1.0, float(alpha))))
    return c



def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    if r < 1:
        return a.astype(np.float64)
    k = 2 * r + 1
    pad = np.pad(a.astype(np.float64), ((r, r), (0, 0)), mode="edge")
    cs = np.cumsum(pad, axis=0)
    cs = np.vstack([np.zeros((1, cs.shape[1])), cs])
    out = (cs[k:] - cs[:-k]) / k
    pad = np.pad(out, ((0, 0), (r, r)), mode="edge")
    cs = np.cumsum(pad, axis=1)
    cs = np.hstack([np.zeros((cs.shape[0], 1)), cs])
    return (cs[:, k:] - cs[:, :-k]) / k


def _gauss_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Fast 3x box-blur approximation of a Gaussian (used for regional hillshade)."""
    if sigma is None or sigma <= 0:
        return a.astype(np.float64)
    r = max(1, int(round(float(sigma) * 1.15)))
    b = a.astype(np.float64)
    for _ in range(3):
        b = _box_blur(b, r)
    return b


def _multi_hillshade(z: np.ndarray, dx_m: float, dy_m: float, z_factor: float = 1.65) -> np.ndarray:
    """Igor / Swiss multi-directional relief + subtle slope ambient occlusion (0..255 uint8)."""
    gy, gx = np.gradient(z.astype(np.float64), dy_m, dx_m)
    slope = np.arctan(z_factor * np.hypot(gx, gy))
    slope_comp = np.pi / 2.0 - slope
    aspect = np.arctan2(-gx, gy)

    lights = [
        (315.0, 42.0, 0.46),
        (270.0, 38.0, 0.22),
        (355.0, 45.0, 0.20),
        (60.0, 55.0, 0.12),
    ]
    hs = np.zeros_like(z, dtype=np.float64)
    for az_deg, alt_deg, w in lights:
        az = np.deg2rad(360.0 - az_deg + 90.0)
        alt = np.deg2rad(alt_deg)
        val = np.sin(alt) * np.sin(slope_comp) + np.cos(alt) * np.cos(slope_comp) * np.cos(az - aspect)
        hs += w * np.clip((val + 1.0) * 0.5, 0.0, 1.0)

    # Ambient slope darkening in deep gorges + bright flat basins so Multiply keeps valleys luminous
    ambient = 1.0 - 0.24 * np.clip(slope / (np.pi / 3.0), 0.0, 1.0)
    combined = np.clip(0.32 + 0.86 * hs * ambient, 0.0, 1.0)
    return (combined * 255.0).astype(np.uint8)


def _write_geotiff_wgs84(path: Path, arr: np.ndarray, lon: np.ndarray, lat: np.ndarray, gdal_type) -> Path:
    h, w = arr.shape
    lon_min, lon_max = float(np.min(lon)), float(np.max(lon))
    lat_min, lat_max = float(np.min(lat)), float(np.max(lat))
    px_w = (lon_max - lon_min) / max(w - 1, 1)
    px_h = (lat_max - lat_min) / max(h - 1, 1)

    # Ensure row 0 is north (lat_max)
    data = arr if lat[0] >= lat[-1] else arr[::-1, :]
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(str(path), w, h, 1, gdal_type, options=["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform((lon_min - px_w * 0.5, px_w, 0.0, lat_max + px_h * 0.5, 0.0, -px_h))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds.SetProjection(srs.ExportToWkt())
    band = ds.GetRasterBand(1)
    band.WriteArray(data)
    band.FlushCache()
    ds.FlushCache()
    ds = None
    return path


def _warp_tif(src: Path, dst: Path, dst_crs: str, resample: str = "cubic", nodata: float | None = None) -> Path:
    alg = gdal.GRA_Cubic if resample == "cubic" else gdal.GRA_Bilinear
    kw = dict(
        dstSRS=dst_crs,
        resampleAlg=alg,
        creationOptions=["COMPRESS=DEFLATE", "TILED=YES"],
    )
    if nodata is not None:
        kw["dstNodata"] = nodata
    gdal.Warp(str(dst), str(src), **kw)
    return dst


def _generate_contours(elev_tif: Path, out_gpkg: Path, interval: float, major_every: float) -> Path:
    if out_gpkg.exists():
        out_gpkg.unlink()
    src_ds = gdal.Open(str(elev_tif))
    band = src_ds.GetRasterBand(1)
    srs = osr.SpatialReference()
    srs.ImportFromWkt(src_ds.GetProjectionRef())

    drv = ogr.GetDriverByName("GPKG")
    ods = drv.CreateDataSource(str(out_gpkg))
    lyr = ods.CreateLayer("contours", srs, ogr.wkbLineString)
    lyr.CreateField(ogr.FieldDefn("id", ogr.OFTInteger))
    lyr.CreateField(ogr.FieldDefn("elev", ogr.OFTReal))
    gdal.ContourGenerate(band, float(interval), 0.0, [], 0, 0.0, lyr, 0, 1)

    # Add major flag
    lyr.CreateField(ogr.FieldDefn("is_major", ogr.OFTInteger))
    lyr.ResetReading()
    feat = lyr.GetNextFeature()
    while feat:
        ev = float(feat.GetField("elev"))
        is_maj = 1 if abs(round(ev / major_every) * major_every - ev) < 1e-2 else 0
        feat.SetField("is_major", is_maj)
        lyr.SetFeature(feat)
        feat = lyr.GetNextFeature()

    ods.FlushCache()
    ods = None
    src_ds = None
    return out_gpkg


# ---------------------------------------------------------------------------
# Labeling & Effects builders
# ---------------------------------------------------------------------------
def _make_text_format(
    font_family: str = "Carto Sans SC",
    size_pt: float = 6.5,
    color: str = "#1D1D1B",
    bold: bool = False,
    italic: bool = False,
    halo_mm: float = 0.65,
    halo_color: str = "#FFFFFF",
    halo_opacity: float = 0.88,
    letter_spacing: float = 0.0,
) -> QgsTextFormat:
    fmt = QgsTextFormat()
    f = QFont(font_family)
    f.setBold(bold)
    f.setItalic(italic)
    if letter_spacing:
        f.setLetterSpacing(QFont.AbsoluteSpacing, float(letter_spacing))
    fmt.setFont(f)
    fmt.setSize(float(size_pt))
    fmt.setSizeUnit(Qgis.RenderUnit.Points)
    fmt.setColor(_qcolor(color))
    if bold:
        fmt.setForcedBold(True)
    if italic:
        fmt.setForcedItalic(True)

    if halo_mm and halo_mm > 0:
        buf = QgsTextBufferSettings()
        buf.setEnabled(True)
        buf.setSize(float(halo_mm))
        buf.setSizeUnit(Qgis.RenderUnit.Millimeters)
        buf.setColor(_qcolor(halo_color))
        buf.setOpacity(float(halo_opacity))
        fmt.setBuffer(buf)
    return fmt


def _apply_effects(symbol: QgsSymbol, effect_spec: dict | None):
    if not effect_spec:
        return
    kind = effect_spec.get("kind")
    stack = QgsEffectStack()
    if kind == "coastal_inner_glow":
        src = QgsDrawSourceEffect()
        glow = QgsInnerGlowEffect()
        glow.setSpread(float(effect_spec.get("spread_mm", 1.4)))
        glow.setSpreadUnit(Qgis.RenderUnit.Millimeters)
        glow.setBlurLevel(float(effect_spec.get("blur", 2.2)))
        glow.setColor(_qcolor(effect_spec.get("color", "#6BA4BE")))
        glow.setOpacity(float(effect_spec.get("opacity", 0.36)))
        stack.appendEffect(src)
        stack.appendEffect(glow)
        symbol.symbolLayer(0).setPaintEffect(stack)
    elif kind == "boundary_outer_glow":
        glow = QgsOuterGlowEffect()
        glow.setSpread(float(effect_spec.get("spread_mm", 1.6)))
        glow.setSpreadUnit(Qgis.RenderUnit.Millimeters)
        glow.setBlurLevel(float(effect_spec.get("blur", 2.4)))
        glow.setColor(_qcolor(effect_spec.get("color", "#C0504D")))
        glow.setOpacity(float(effect_spec.get("opacity", 0.34)))
        src = QgsDrawSourceEffect()
        stack.appendEffect(glow)
        stack.appendEffect(src)
        symbol.symbolLayer(0).setPaintEffect(stack)
    elif kind == "drop_shadow":
        sh = QgsDropShadowEffect()
        sh.setBlurLevel(float(effect_spec.get("blur", 2.0)))
        sh.setOffsetDistance(float(effect_spec.get("offset_mm", 0.6)))
        sh.setOffsetUnit(Qgis.RenderUnit.Millimeters)
        sh.setColor(_qcolor(effect_spec.get("color", "#1D1D1B")))
        sh.setOpacity(float(effect_spec.get("opacity", 0.25)))
        src = QgsDrawSourceEffect()
        stack.appendEffect(sh)
        stack.appendEffect(src)
        symbol.symbolLayer(0).setPaintEffect(stack)


# ---------------------------------------------------------------------------
# Layer builders
# ---------------------------------------------------------------------------
def _build_dem_layers(spec: dict, work_dir: Path, map_crs: str) -> list:
    npz_path = Path(spec["npz_path"])
    d = np.load(npz_path)
    elev = d["elev"].astype(np.float32)
    lon = d["lon"].astype(np.float64)
    lat = d["lat"].astype(np.float64)

    lat0 = float(np.mean(lat))
    dx_m = abs(float(lon[1] - lon[0])) * 111320.0 * math.cos(math.radians(lat0))
    dy_m = abs(float(lat[1] - lat[0])) * 110574.0

    # Two-scale shading: fine (detail) + regional (massif) hillshade
    sig = float(spec.get("shade_smooth_sigma", 0.0))
    elev_fine = _gauss_blur(elev, sig) if sig > 0 else elev
    hs_u8 = _multi_hillshade(elev_fine, dx_m, dy_m, z_factor=float(spec.get("z_factor", 1.55)))

    tag = spec.get("name", "dem")
    elev_4326 = _write_geotiff_wgs84(work_dir / f"{tag}_elev_4326.tif", elev, lon, lat, gdal.GDT_Float32)
    hs_4326 = _write_geotiff_wgs84(work_dir / f"{tag}_hs_4326.tif", hs_u8, lon, lat, gdal.GDT_Byte)

    coarse_spec = spec.get("coarse_shade")
    hs_coarse_u8 = None
    if coarse_spec:
        ce = _gauss_blur(elev, float(coarse_spec.get("sigma", 8.0)))
        hs_coarse_u8 = _multi_hillshade(ce, dx_m, dy_m, z_factor=float(coarse_spec.get("z_factor", 0.85)))

    if map_crs.upper() != "EPSG:4326":
        elev_tif = _warp_tif(elev_4326, work_dir / f"{tag}_elev.tif", map_crs, "cubic", nodata=-9999.0)
        hs_tif = _warp_tif(hs_4326, work_dir / f"{tag}_hs.tif", map_crs, "cubic", nodata=255.0)
        if hs_coarse_u8 is not None:
            hs_c_4326 = _write_geotiff_wgs84(work_dir / f"{tag}_hsc_4326.tif", hs_coarse_u8, lon, lat, gdal.GDT_Byte)
            hs_c_tif = _warp_tif(hs_c_4326, work_dir / f"{tag}_hsc.tif", map_crs, "cubic", nodata=255.0)
    else:
        elev_tif, hs_tif = elev_4326, hs_4326
        if hs_coarse_u8 is not None:
            hs_c_tif = _write_geotiff_wgs84(work_dir / f"{tag}_hsc.tif", hs_coarse_u8, lon, lat, gdal.GDT_Byte)

    # 1. Hypsometric color layer
    rl_elev = QgsRasterLayer(str(elev_tif), f"{tag}_hypsometric")
    zmin = float(spec.get("vmin", np.nanmin(elev)))
    zmax = float(spec.get("vmax", np.nanmax(elev)))
    colors = spec.get("colors", [
        "#356E52", "#62915E", "#99B372", "#CACE91",
        "#E5D8A7", "#DFBC88", "#CA9668", "#AA7352", "#8C5D47", "#EFECE6",
    ])
    snowline = spec.get("snowline")

    ramp = QgsColorRampShader()
    ramp.setColorRampType(QgsColorRampShader.Interpolated)
    items = []
    upper_tint = float(snowline - 120.0) if snowline and snowline < zmax else zmax
    for i, hex_c in enumerate(colors):
        t = i / max(len(colors) - 1, 1)
        val = zmin + t * (upper_tint - zmin)
        items.append(QgsColorRampShader.ColorRampItem(val, _qcolor(hex_c), f"{val:.0f}"))
    if snowline and snowline < zmax:
        items.append(QgsColorRampShader.ColorRampItem(float(snowline + 60.0), _qcolor("#F2F3F5"), "snow_low"))
        items.append(QgsColorRampShader.ColorRampItem(float(max(zmax, snowline + 450.0)), _qcolor("#FCFDFE"), "snow_peak"))
    items.sort(key=lambda it: it.value)
    ramp.setColorRampItemList(items)

    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    renderer = QgsSingleBandPseudoColorRenderer(rl_elev.dataProvider(), 1, shader)
    rl_elev.setRenderer(renderer)
    dp = rl_elev.dataProvider()
    if hasattr(dp, "setZoomedInResamplingMethod") and hasattr(dp, "ResamplingMethod"):
        dp.setZoomedInResamplingMethod(dp.ResamplingMethod.Cubic)
        dp.setZoomedOutResamplingMethod(dp.ResamplingMethod.Bilinear)

    # 2. Multi-directional Swiss hillshade with Multiply blending
    rl_hs = QgsRasterLayer(str(hs_tif), f"{tag}_hillshade")
    gray_r = QgsSingleBandGrayRenderer(rl_hs.dataProvider(), 1)
    gray_r.setGradient(QgsSingleBandGrayRenderer.BlackToWhite)
    rl_hs.setRenderer(gray_r)
    rl_hs.setBlendMode(QPainter.CompositionMode_Multiply)
    rl_hs.setOpacity(float(spec.get("shade_opacity", 0.56)))
    dp_hs = rl_hs.dataProvider()
    if hasattr(dp_hs, "setZoomedInResamplingMethod") and hasattr(dp_hs, "ResamplingMethod"):
        dp_hs.setZoomedInResamplingMethod(dp_hs.ResamplingMethod.Cubic)

    layers = [rl_elev, rl_hs]

    # 2b. Regional (coarse-scale) hillshade for macro relief reading
    if hs_coarse_u8 is not None:
        rl_hsc = QgsRasterLayer(str(hs_c_tif), f"{tag}_hillshade_regional")
        gray_c = QgsSingleBandGrayRenderer(rl_hsc.dataProvider(), 1)
        gray_c.setGradient(QgsSingleBandGrayRenderer.BlackToWhite)
        rl_hsc.setRenderer(gray_c)
        blend_name = str(coarse_spec.get("blend", "softlight")).lower()
        blend = {
            "multiply": QPainter.CompositionMode_Multiply,
            "softlight": getattr(QPainter, "CompositionMode_SoftLight", QPainter.CompositionMode_Multiply),
            "overlay": getattr(QPainter, "CompositionMode_Overlay", QPainter.CompositionMode_Multiply),
        }.get(blend_name, getattr(QPainter, "CompositionMode_SoftLight", QPainter.CompositionMode_Multiply))
        rl_hsc.setBlendMode(blend)
        rl_hsc.setOpacity(float(coarse_spec.get("opacity", 0.42)))
        dp_c = rl_hsc.dataProvider()
        if hasattr(dp_c, "setZoomedInResamplingMethod") and hasattr(dp_c, "ResamplingMethod"):
            dp_c.setZoomedInResamplingMethod(dp_c.ResamplingMethod.Cubic)
        layers.append(rl_hsc)

    # 3. Optional contours
    c_int = spec.get("contour_interval")
    if c_int:
        major_ev = float(spec.get("contour_major", c_int * 4))
        csig = float(spec.get("contour_smooth_sigma", 0.0))
        if csig > 0:
            c_elev = _gauss_blur(elev, csig)
            c_4326 = _write_geotiff_wgs84(work_dir / f"{tag}_elev_contour_4326.tif", c_elev, lon, lat, gdal.GDT_Float32)
            if map_crs.upper() != "EPSG:4326":
                c_tif = _warp_tif(c_4326, work_dir / f"{tag}_elev_contour.tif", map_crs, "cubic", nodata=-9999.0)
            else:
                c_tif = c_4326
        else:
            c_tif = elev_tif
        c_gpkg = _generate_contours(c_tif, work_dir / f"{tag}_contours.gpkg", float(c_int), major_ev)
        vl_c = QgsVectorLayer(f"{c_gpkg}|layername=contours", f"{tag}_contours", "ogr")
        root_rule = QgsRuleBasedRenderer.Rule(None)

        sym_min = QgsLineSymbol.createSimple({
            "color": spec.get("contour_minor_color", "#6E4A35"),
            "width": str(spec.get("contour_minor_mm", 0.11)),
            "width_unit": "MM",
        })
        sym_min.setOpacity(float(spec.get("contour_minor_opacity", 0.18)))
        r_min = QgsRuleBasedRenderer.Rule(sym_min)
        r_min.setFilterExpression('"is_major" = 0')
        r_min.setLabel("Minor contour")
        root_rule.appendChild(r_min)

        sym_maj = QgsLineSymbol.createSimple({
            "color": spec.get("contour_major_color", "#5A3927"),
            "width": str(spec.get("contour_major_mm", 0.22)),
            "width_unit": "MM",
        })
        sym_maj.setOpacity(float(spec.get("contour_major_opacity", 0.38)))
        r_maj = QgsRuleBasedRenderer.Rule(sym_maj)
        r_maj.setFilterExpression('"is_major" = 1')
        r_maj.setLabel("Major contour")
        root_rule.appendChild(r_maj)

        vl_c.setRenderer(QgsRuleBasedRenderer(root_rule))
        layers.append(vl_c)

    return layers


def _build_polygon_layer(spec: dict) -> QgsVectorLayer:
    uri = spec["path"]
    if spec.get("layername"):
        uri = f"{uri}|layername={spec['layername']}"
    vl = QgsVectorLayer(uri, spec.get("name", "polygons"), "ogr")
    if spec.get("filter"):
        vl.setSubsetString(spec["filter"])

    stroke_style = spec.get("stroke_style", "solid")
    outline_col = "35,35,35,0" if stroke_style == "no" else spec.get("stroke_color", "#8A857B")
    if spec.get("color_field"):
        cfield = spec["color_field"]
        fidx = vl.fields().indexFromName(cfield)
        cats = []
        for val in sorted(str(v) for v in vl.uniqueValues(fidx) if v is not None and str(v).strip()):
            csym = QgsFillSymbol.createSimple({
                "color": val,
                "outline_color": outline_col,
                "outline_width": str(spec.get("stroke_width_mm", 0.12)),
                "outline_width_unit": "MM",
                "outline_style": stroke_style,
            })
            if spec.get("opacity") is not None:
                csym.setOpacity(float(spec["opacity"]))
            _apply_effects(csym, spec.get("effects"))
            cats.append(QgsRendererCategory(val, csym, val))
        vl.setRenderer(QgsCategorizedSymbolRenderer(cfield, cats))
    else:
        sym = QgsFillSymbol.createSimple({
            "color": spec.get("fill_color", "#EFECE4"),
            "outline_color": outline_col,
            "outline_width": str(spec.get("stroke_width_mm", 0.12)),
            "outline_width_unit": "MM",
            "outline_style": stroke_style,
            "style": "no" if spec.get("fill_color") in (None, "none", "transparent") else "solid",
        })
        if spec.get("opacity") is not None:
            sym.setOpacity(float(spec["opacity"]))
        _apply_effects(sym, spec.get("effects"))
        vl.setRenderer(_single_symbol(sym))

    if spec.get("label_field"):
        _attach_labels(vl, spec, geom_kind="polygon")
    return vl


def _single_symbol(sym: QgsSymbol):
    from qgis.core import QgsSingleSymbolRenderer
    return QgsSingleSymbolRenderer(sym)


def _build_line_layer(spec: dict) -> QgsVectorLayer:
    uri = spec["path"]
    if spec.get("layername"):
        uri = f"{uri}|layername={spec['layername']}"
    vl = QgsVectorLayer(uri, spec.get("name", "lines"), "ogr")
    if spec.get("filter"):
        vl.setSubsetString(spec["filter"])

    sym = QgsLineSymbol()
    sym.deleteSymbolLayer(0)

    # Optional outer casing (e.g., river bank tint or boundary halo stroke)
    if spec.get("casing_color"):
        casing = QgsSimpleLineSymbolLayer()
        casing.setColor(_qcolor(spec["casing_color"]))
        casing.setWidth(float(spec.get("width_mm", 0.35)) + float(spec.get("casing_extra_mm", 0.24)))
        casing.setWidthUnit(Qgis.RenderUnit.Millimeters)
        casing.setPenCapStyle(Qt.RoundCap)
        casing.setPenJoinStyle(Qt.RoundJoin)
        if spec.get("width_field"):
            extra = float(spec.get("casing_extra_mm", 0.22))
            casing.setDataDefinedProperty(
                QgsSymbolLayer.PropertyStrokeWidth,
                QgsProperty.fromExpression(f'"{spec["width_field"]}" + {extra}'),
            )
        sym.appendSymbolLayer(casing)

    core = QgsSimpleLineSymbolLayer()
    core.setColor(_qcolor(spec.get("color", "#2E6C96")))
    core.setWidth(float(spec.get("width_mm", 0.35)))
    core.setWidthUnit(Qgis.RenderUnit.Millimeters)
    core.setPenCapStyle(Qt.RoundCap)
    core.setPenJoinStyle(Qt.RoundJoin)
    if spec.get("dash_pattern"):
        core.setUseCustomDashPattern(True)
        core.setCustomDashVector([float(v) for v in spec["dash_pattern"]])
        core.setCustomDashPatternUnit(Qgis.RenderUnit.Millimeters)
    if spec.get("width_field"):
        core.setDataDefinedProperty(
            QgsSymbolLayer.PropertyStrokeWidth,
            QgsProperty.fromField(spec["width_field"]),
        )
    sym.appendSymbolLayer(core)

    if spec.get("opacity") is not None:
        sym.setOpacity(float(spec["opacity"]))
    _apply_effects(sym, spec.get("effects"))
    vl.setRenderer(_single_symbol(sym))

    if spec.get("label_field") or spec.get("label_expr"):
        _attach_labels(vl, spec, geom_kind="line")
    return vl


def _build_osm_roads_layer(spec: dict) -> QgsVectorLayer:
    vl = QgsVectorLayer(spec["path"], spec.get("name", "osm_roads"), "ogr")
    if spec.get("filter"):
        vl.setSubsetString(spec["filter"])

    casing_col = spec.get("casing_color", "#C4BDB0")
    minor_fill = spec.get("fill_color", "#FBF9F4")
    major_fill = spec.get("major_fill_color", "#FFFFFF")

    hierarchy = [
        ("service", '"fclass" IN (\'service\', \'unclassified\')', 0.14, minor_fill),
        ("residential", '"fclass" = \'residential\'', 0.25, minor_fill),
        ("tertiary", '"fclass" = \'tertiary\'', 0.40, minor_fill),
        ("secondary", '"fclass" = \'secondary\'', 0.56, major_fill),
        ("primary", '"fclass" = \'primary\'', 0.74, major_fill),
        ("trunk", '"fclass" = \'trunk\'', 0.90, major_fill),
        ("motorway", '"fclass" = \'motorway\'', 1.05, major_fill),
    ]

    root = QgsRuleBasedRenderer.Rule(None)
    for rank, (label, expr, w_mm, f_col) in enumerate(hierarchy):
        sym = QgsLineSymbol()
        sym.deleteSymbolLayer(0)

        sl_case = QgsSimpleLineSymbolLayer()
        sl_case.setColor(_qcolor(casing_col))
        sl_case.setWidth(w_mm + 0.22)
        sl_case.setWidthUnit(Qgis.RenderUnit.Millimeters)
        sl_case.setPenCapStyle(Qt.RoundCap)
        sl_case.setPenJoinStyle(Qt.RoundJoin)
        sl_case.setRenderingPass(0)

        sl_fill = QgsSimpleLineSymbolLayer()
        sl_fill.setColor(_qcolor(f_col))
        sl_fill.setWidth(w_mm)
        sl_fill.setWidthUnit(Qgis.RenderUnit.Millimeters)
        sl_fill.setPenCapStyle(Qt.RoundCap)
        sl_fill.setPenJoinStyle(Qt.RoundJoin)
        sl_fill.setRenderingPass(10 + rank)

        sym.appendSymbolLayer(sl_case)
        sym.appendSymbolLayer(sl_fill)

        rule = QgsRuleBasedRenderer.Rule(sym)
        rule.setFilterExpression(expr)
        rule.setLabel(label)
        root.appendChild(rule)

    renderer = QgsRuleBasedRenderer(root)
    renderer.setUsingSymbolLevels(True)
    vl.setRenderer(renderer)
    return vl


def _build_point_layer(spec: dict) -> QgsVectorLayer:
    uri = spec["path"]
    if spec.get("layername"):
        uri = f"{uri}|layername={spec['layername']}"
    vl = QgsVectorLayer(uri, spec.get("name", "points"), "ogr")
    if spec.get("filter"):
        vl.setSubsetString(spec["filter"])

    marker_kind = spec.get("marker", "town_ring")
    size_mm = float(spec.get("size_mm", 1.8))
    sym = QgsMarkerSymbol()
    sym.deleteSymbolLayer(0)

    if marker_kind == "peak":
        halo = QgsSimpleMarkerSymbolLayer()
        halo.setShape(Qgis.MarkerShape.Triangle)
        halo.setSize(size_mm + 0.7)
        halo.setSizeUnit(Qgis.RenderUnit.Millimeters)
        halo.setColor(_qcolor("#FFFFFF"))
        halo.setStrokeColor(_qcolor("#FFFFFF"))
        halo.setStrokeWidth(0.25)
        halo.setStrokeWidthUnit(Qgis.RenderUnit.Millimeters)

        tri = QgsSimpleMarkerSymbolLayer()
        tri.setShape(Qgis.MarkerShape.Triangle)
        tri.setSize(size_mm)
        tri.setSizeUnit(Qgis.RenderUnit.Millimeters)
        tri.setColor(_qcolor(spec.get("color", "#2E211A")))
        tri.setStrokeColor(_qcolor("#FFFFFF"))
        tri.setStrokeWidth(0.18)
        tri.setStrokeWidthUnit(Qgis.RenderUnit.Millimeters)
        sym.appendSymbolLayer(halo)
        sym.appendSymbolLayer(tri)
    elif marker_kind == "town_ring":
        outer = QgsSimpleMarkerSymbolLayer()
        outer.setShape(Qgis.MarkerShape.Circle)
        outer.setSize(size_mm)
        outer.setSizeUnit(Qgis.RenderUnit.Millimeters)
        outer.setColor(_qcolor("#FFFFFF"))
        outer.setStrokeColor(_qcolor(spec.get("stroke_color", "#2B2620")))
        outer.setStrokeWidth(0.38)
        outer.setStrokeWidthUnit(Qgis.RenderUnit.Millimeters)

        inner = QgsSimpleMarkerSymbolLayer()
        inner.setShape(Qgis.MarkerShape.Circle)
        inner.setSize(size_mm * 0.36)
        inner.setSizeUnit(Qgis.RenderUnit.Millimeters)
        inner.setColor(_qcolor(spec.get("color", "#B03A2E")))
        inner.setStrokeStyle(Qt.NoPen)
        sym.appendSymbolLayer(outer)
        sym.appendSymbolLayer(inner)
    else:
        dot = QgsSimpleMarkerSymbolLayer()
        dot.setShape(Qgis.MarkerShape.Circle)
        dot.setSize(size_mm)
        dot.setSizeUnit(Qgis.RenderUnit.Millimeters)
        dot.setColor(_qcolor(spec.get("color", "#B03A2E")))
        dot.setStrokeColor(_qcolor(spec.get("stroke_color", "#FFFFFF")))
        dot.setStrokeWidth(0.32)
        dot.setStrokeWidthUnit(Qgis.RenderUnit.Millimeters)
        sym.appendSymbolLayer(dot)

    vl.setRenderer(_single_symbol(sym))
    if spec.get("label_field") or spec.get("label_expr"):
        _attach_labels(vl, spec, geom_kind="point")
    return vl


def _attach_labels(vl: QgsVectorLayer, spec: dict, geom_kind: str):
    pal = QgsPalLayerSettings()
    if spec.get("label_expr"):
        pal.fieldName = spec["label_expr"]
        pal.isExpression = True
    else:
        pal.fieldName = spec["label_field"]
        pal.isExpression = False

    fmt = _make_text_format(
        font_family=spec.get("font_family", "Carto Serif SC" if geom_kind == "line" else "Carto Sans SC"),
        size_pt=float(spec.get("font_size_pt", 7.0)),
        color=spec.get("label_color", "#1F5B74" if geom_kind == "line" else "#22201C"),
        bold=bool(spec.get("label_bold", False)),
        italic=bool(spec.get("label_italic", geom_kind == "line")),
        halo_mm=float(spec.get("halo_mm", 0.72)),
        halo_color=spec.get("halo_color", "#FFFFFF"),
        halo_opacity=float(spec.get("halo_opacity", 0.90)),
        letter_spacing=float(spec.get("letter_spacing", 0.4 if geom_kind == "line" else 0.0)),
    )
    pal.setFormat(fmt)

    if geom_kind == "line":
        pal.placement = Qgis.LabelPlacement.Curved if spec.get("curved", True) else Qgis.LabelPlacement.Line
        try:
            pal.lineSettings().setPlacementFlags(Qgis.LabelLinePlacementFlag.OnLine)
        except Exception:
            try:
                pal.placementFlags = QgsPalLayerSettings.OnLine
            except Exception:
                pass
        if spec.get("repeat_mm"):
            pal.repeatDistance = float(spec["repeat_mm"])
            pal.repeatDistanceUnit = Qgis.RenderUnit.Millimeters
        pal.maxCurvedCharAngleIn = 48.0
        pal.maxCurvedCharAngleOut = -48.0
        pal.priority = int(spec.get("priority", 6))
    elif geom_kind == "point":
        pal.placement = Qgis.LabelPlacement.AroundPoint
        pal.dist = float(spec.get("label_dist_mm", 1.15))
        pal.distUnits = Qgis.RenderUnit.Millimeters
        pal.priority = int(spec.get("priority", 8))
        quadrant = spec.get("label_quadrant")
        if quadrant:
            qmap = {
                "above": "QuadrantAbove", "above_left": "QuadrantAboveLeft", "above_right": "QuadrantAboveRight",
                "below": "QuadrantBelow", "below_left": "QuadrantBelowLeft", "below_right": "QuadrantBelowRight",
                "left": "QuadrantLeft", "right": "QuadrantRight",
            }
            try:
                pal.offsetType = QgsPalLayerSettings.OffsetFromPoint
                pal.quadrant = getattr(QgsPalLayerSettings, qmap[quadrant])
            except Exception:
                pass
        if spec.get("callout"):
            co = QgsSimpleLineCallout()
            co.setEnabled(True)
            co.setMinimumLength(1.2)
            co.setMinimumLengthUnit(Qgis.RenderUnit.Millimeters)
            co.lineSymbol().setColor(_qcolor(spec.get("callout_color", "#4A4A46")))
            co.lineSymbol().setWidth(0.16)
            pal.setCallout(co)
    else:
        pal.placement = Qgis.LabelPlacement.Horizontal

    vl.setLabeling(QgsVectorLayerSimpleLabeling(pal))
    vl.setLabelsEnabled(True)


# ---------------------------------------------------------------------------
# Print Layout & Export
# ---------------------------------------------------------------------------
def _configure_grid(map_item: QgsLayoutItemMap, gspec: dict, proj: QgsProject):
    grid = QgsLayoutItemMapGrid("CartoGrid", map_item)
    map_item.grids().addGrid(grid)
    grid.setEnabled(True)
    grid.setCrs(_make_crs(gspec.get("crs", "EPSG:4326")))
    grid.setIntervalX(float(gspec["interval_x"]))
    grid.setIntervalY(float(gspec["interval_y"]))

    fstyle = gspec.get("frame_style", "exterior_ticks")
    style_map = {
        "zebra": QgsLayoutItemMapGrid.Zebra,
        "zebra_nautical": QgsLayoutItemMapGrid.ZebraNautical,
        "exterior_ticks": QgsLayoutItemMapGrid.ExteriorTicks,
        "interior_exterior_ticks": QgsLayoutItemMapGrid.InteriorExteriorTicks,
        "line_border": QgsLayoutItemMapGrid.LineBorder,
        "none": QgsLayoutItemMapGrid.NoFrame,
    }
    grid.setFrameStyle(style_map.get(fstyle, QgsLayoutItemMapGrid.ExteriorTicks))
    grid.setFrameWidth(float(gspec.get("frame_width_mm", 1.15)))
    grid.setFramePenSize(float(gspec.get("frame_pen_mm", 0.25)))
    grid.setFramePenColor(_qcolor(gspec.get("frame_color", "#2B2B28")))
    grid.setFrameFillColor1(_qcolor(gspec.get("zebra_dark", "#2B2B28")))
    grid.setFrameFillColor2(_qcolor(gspec.get("zebra_light", "#FFFFFF")))

    if gspec.get("show_lines", True):
        grid.setStyle(QgsLayoutItemMapGrid.Solid)
        lsym = QgsLineSymbol.createSimple({
            "color": gspec.get("line_color", "#6B6558"),
            "width": str(gspec.get("line_width_mm", 0.10)),
            "width_unit": "MM",
            "line_style": gspec.get("line_style", "dot"),
        })
        lsym.setOpacity(float(gspec.get("line_opacity", 0.26)))
        grid.setLineSymbol(lsym)
    else:
        grid.setStyle(QgsLayoutItemMapGrid.FrameAnnotationsOnly)

    if gspec.get("annotations", True):
        grid.setAnnotationEnabled(True)
        grid.setAnnotationFormat(QgsLayoutItemMapGrid.DecimalWithSuffix)
        grid.setAnnotationPrecision(int(gspec.get("precision", 1)))
        grid.setAnnotationFrameDistance(float(gspec.get("label_pad_mm", 1.0)))
        afmt = _make_text_format(
            font_family="Carto Sans SC",
            size_pt=float(gspec.get("font_size_pt", 6.0)),
            color=gspec.get("label_color", "#4A4A46"),
            halo_mm=0.0,
        )
        grid.setAnnotationTextFormat(afmt)

        sides = set(gspec.get("sides", ["top", "left"]))
        side_enum = {
            "left": QgsLayoutItemMapGrid.Left,
            "right": QgsLayoutItemMapGrid.Right,
            "top": QgsLayoutItemMapGrid.Top,
            "bottom": QgsLayoutItemMapGrid.Bottom,
        }
        lon_only = getattr(QgsLayoutItemMapGrid, "LongitudeOnly", QgsLayoutItemMapGrid.ShowAll)
        lat_only = getattr(QgsLayoutItemMapGrid, "LatitudeOnly", QgsLayoutItemMapGrid.ShowAll)
        for s_name, s_val in side_enum.items():
            if s_name not in sides:
                disp = QgsLayoutItemMapGrid.HideAll
            elif s_name in ("top", "bottom"):
                disp = lon_only
            else:
                disp = lat_only
            grid.setAnnotationDisplay(disp, s_val)
            if s_name in ("left", "right") and gspec.get("vertical_lat", True):
                grid.setAnnotationDirection(QgsLayoutItemMapGrid.BoundaryDirection, s_val)
            else:
                grid.setAnnotationDirection(QgsLayoutItemMapGrid.Horizontal, s_val)


def _add_scale_bar(layout: QgsPrintLayout, map_item: QgsLayoutItemMap, sspec: dict, pad_left: float, pad_top: float, map_h: float):
    sb = QgsLayoutItemScaleBar(layout)
    sb.setLinkedMap(map_item)
    sb.setStyle(sspec.get("style", "Single Box"))
    sb.setUnits(Qgis.DistanceUnit.Kilometers if sspec.get("units", "km") == "km" else Qgis.DistanceUnit.Meters)
    sb.setUnitLabel(sspec.get("units", "km"))
    sb.setUnitsPerSegment(float(sspec["segment_length"]))
    sb.setNumberOfSegments(int(sspec.get("segments", 2)))
    sb.setNumberOfSegmentsLeft(0)
    sb.setHeight(float(sspec.get("height_mm", 1.35)))
    sb.setBoxContentSpace(float(sspec.get("box_pad_mm", 0.75)))
    sb.setLabelBarSpace(float(sspec.get("label_bar_space_mm", 0.65)))
    if sspec.get("background", True):
        sb.setBackgroundEnabled(True)
        sb.setBackgroundColor(_qcolor(sspec.get("bg_color", "#FFFFFF"), float(sspec.get("bg_alpha", 0.84))))
    fmt = _make_text_format(
        font_family="Carto Sans SC",
        size_pt=float(sspec.get("font_size_pt", 6.0)),
        color="#1D1D1B",
        halo_mm=0.45,
    )
    sb.setTextFormat(fmt)
    sb.update()
    if hasattr(sb, "resizeBoxToContents"):
        sb.resizeBoxToContents()
    layout.addLayoutItem(sb)
    ox = float(sspec.get("offset_x_mm", 2.8))
    oy = float(sspec.get("offset_y_mm", 2.6))
    sb_h = min(float(sb.rect().height()), 7.2)
    sb.attemptResize(QgsLayoutSize(float(sb.rect().width()), sb_h, Qgis.LayoutUnit.Millimeters))
    sb.attemptMove(QgsLayoutPoint(pad_left + ox, pad_top + map_h - sb_h - oy, Qgis.LayoutUnit.Millimeters))


def _write_north_arrow_svg(path: Path, color: str = "#1D1D1B") -> Path:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="64" height="96" viewBox="0 0 64 96">
  <text x="32" y="18" text-anchor="middle" font-family="Times New Roman, serif" font-weight="bold" font-size="18" fill="{color}" stroke="#FFFFFF" stroke-width="3" paint-order="stroke">N</text>
  <polygon points="32,24 17,64 32,56" fill="{color}" stroke="{color}" stroke-width="1.2"/>
  <polygon points="32,24 47,64 32,56" fill="#FFFFFF" stroke="{color}" stroke-width="1.2"/>
  <polygon points="32,88 17,64 32,56" fill="#FFFFFF" stroke="{color}" stroke-width="1.2"/>
  <polygon points="32,88 47,64 32,56" fill="{color}" stroke="{color}" stroke-width="1.2" fill-opacity="0.22"/>
</svg>"""
    path.write_text(svg, encoding="utf-8")
    return path


def run_job(job_path: Path) -> dict:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_qgis_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Register bundled Carto Serif/Sans fonts in Qt
    font_dir = Path(job["font_dir"])
    for ttf in sorted(font_dir.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(ttf))

    proj = QgsProject.instance()
    proj.clear()
    map_crs = _make_crs(job["crs"])
    proj.setCrs(map_crs)

    # Compute target extent in map CRS
    ext = job["extent"]
    rect = QgsRectangle(float(ext[0]), float(ext[1]), float(ext[2]), float(ext[3]))
    ext_crs_str = job.get("extent_crs", job["crs"])
    if ext_crs_str.upper() != job["crs"].upper():
        tr = QgsCoordinateTransform(_make_crs(ext_crs_str), map_crs, proj)
        rect = tr.transformBoundingBox(rect)

    # Build layers bottom -> top, then insert in top -> bottom order into layer tree
    built_bottom_to_top = []
    for lspec in job["layers"]:
        ltype = lspec["type"]
        if ltype == "dem_npz":
            built_bottom_to_top.extend(_build_dem_layers(lspec, work_dir, job["crs"]))
        elif ltype == "polygons":
            built_bottom_to_top.append(_build_polygon_layer(lspec))
        elif ltype == "lines":
            built_bottom_to_top.append(_build_line_layer(lspec))
        elif ltype == "osm_roads":
            built_bottom_to_top.append(_build_osm_roads_layer(lspec))
        elif ltype == "points":
            built_bottom_to_top.append(_build_point_layer(lspec))
        else:
            raise ValueError(f"Unsupported layer type: {ltype}")

    top_to_bottom = list(reversed(built_bottom_to_top))
    for lyr in top_to_bottom:
        if not lyr.isValid():
            raise RuntimeError(f"Invalid QGIS layer: {lyr.name()} ({lyr.source()})")
        proj.addMapLayer(lyr, True)

    # Compute exact map dimensions matching extent aspect if height_mm omitted
    aspect = rect.width() / max(rect.height(), 1e-9)
    map_w = float(job["width_mm"])
    map_h = float(job.get("height_mm") or (map_w / aspect))
    # Adjust extent slightly if both width_mm and height_mm were fixed
    target_aspect = map_w / map_h
    if abs(aspect - target_aspect) > 1e-3:
        cx, cy = rect.center().x(), rect.center().y()
        if aspect < target_aspect:
            nw = rect.height() * target_aspect
            rect = QgsRectangle(cx - nw / 2, rect.yMinimum(), cx + nw / 2, rect.yMaximum())
        else:
            nh = rect.width() / target_aspect
            rect = QgsRectangle(rect.xMinimum(), cy - nh / 2, rect.xMaximum(), cy + nh / 2)

    pads = job.get("margins_mm", {"left": 5.5, "right": 3.0, "top": 5.0, "bottom": 3.0})
    pad_l, pad_r = float(pads.get("left", 5.0)), float(pads.get("right", 3.0))
    pad_t, pad_b = float(pads.get("top", 5.0)), float(pads.get("bottom", 3.0))
    page_w = map_w + pad_l + pad_r
    page_h = map_h + pad_t + pad_b
    dpi = int(job.get("dpi", 450))
    bg_hex = job.get("background_color", "#FCFBF7")

    # 1) Export borderless exact-extent high-DPI map canvas PNG
    ms = QgsMapSettings()
    ms.setLayers(top_to_bottom)
    ms.setDestinationCrs(map_crs)
    ms.setExtent(rect)
    ms.setBackgroundColor(_qcolor(job.get("map_background_color", "#F4F1E9")))
    px_w = max(64, int(round(map_w / 25.4 * dpi)))
    px_h = max(64, int(round(map_h / 25.4 * dpi)))
    ms.setOutputSize(QSize(px_w, px_h))
    ms.setOutputDpi(dpi)
    ms.setFlag(Qgis.MapSettingsFlag.Antialiasing, True)
    ms.setFlag(Qgis.MapSettingsFlag.UseRenderingOptimization, True)

    img = QImage(QSize(px_w, px_h), QImage.Format_ARGB32_Premultiplied)
    img.setDotsPerMeterX(int(round(dpi / 0.0254)))
    img.setDotsPerMeterY(int(round(dpi / 0.0254)))
    img.fill(_qcolor(job.get("map_background_color", "#F4F1E9")))
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing, True)
    render_job = QgsMapRendererCustomPainterJob(ms, painter)
    render_job.start()
    render_job.waitForFinished()
    painter.end()

    job_id = job["job_id"]
    canvas_png = out_dir / f"{job_id}_canvas.png"
    img.save(str(canvas_png), "PNG")

    # 2) Build QgsPrintLayout with exterior ticks/zebra graticule, scale bar, north arrow
    layout = QgsPrintLayout(proj)
    layout.initializeDefaults()
    layout.setName(job_id)
    page = layout.pageCollection().page(0)
    page.setPageSize(QgsLayoutSize(page_w, page_h, Qgis.LayoutUnit.Millimeters))
    page_sym = QgsFillSymbol.createSimple({
        "color": bg_hex,
        "outline_style": "no",
    })
    page.setPageStyleSymbol(page_sym)

    map_item = QgsLayoutItemMap(layout)
    layout.addLayoutItem(map_item)
    map_item.attemptMove(QgsLayoutPoint(pad_l, pad_t, Qgis.LayoutUnit.Millimeters))
    map_item.attemptResize(QgsLayoutSize(map_w, map_h, Qgis.LayoutUnit.Millimeters))
    map_item.setCrs(map_crs)
    map_item.setLayers(top_to_bottom)
    map_item.setBackgroundEnabled(True)
    map_item.setBackgroundColor(_qcolor(job.get("map_background_color", "#F4F1E9")))
    map_item.setExtent(rect)
    map_item.setFrameEnabled(True)
    map_item.setFrameStrokeWidth(QgsLayoutMeasurement(float(job.get("frame_mm", 0.30)), Qgis.LayoutUnit.Millimeters))
    map_item.setFrameStrokeColor(_qcolor(job.get("frame_color", "#2B2B28")))

    if job.get("grid"):
        _configure_grid(map_item, job["grid"], proj)

    if job.get("scale_bar"):
        _add_scale_bar(layout, map_item, job["scale_bar"], pad_l, pad_t, map_h)

    if job.get("north_arrow", True):
        na_spec = job["north_arrow"] if isinstance(job["north_arrow"], dict) else {}
        na_svg = _write_north_arrow_svg(work_dir / "north_arrow.svg", na_spec.get("color", "#1D1D1B"))
        pic = QgsLayoutItemPicture(layout)
        pic.setPicturePath(str(na_svg))
        na_w = float(na_spec.get("width_mm", 5.2))
        na_h = na_w * 1.5
        layout.addLayoutItem(pic)
        pic.attemptResize(QgsLayoutSize(na_w, na_h, Qgis.LayoutUnit.Millimeters))
        ox = float(na_spec.get("offset_right_mm", 3.0))
        oy = float(na_spec.get("offset_top_mm", 2.8))
        pic.attemptMove(QgsLayoutPoint(pad_l + map_w - na_w - ox, pad_t + oy, Qgis.LayoutUnit.Millimeters))

    proj.layoutManager().addLayout(layout)

    exporter = QgsLayoutExporter(layout)
    framed_png = out_dir / f"{job_id}_framed.png"
    img_settings = QgsLayoutExporter.ImageExportSettings()
    img_settings.dpi = dpi
    res_img = exporter.exportToImage(str(framed_png), img_settings)
    if res_img != QgsLayoutExporter.Success:
        raise RuntimeError(f"QGIS image export failed with status {res_img}")

    svg_path = out_dir / f"{job_id}_layers.svg"
    svg_settings = QgsLayoutExporter.SvgExportSettings()
    svg_settings.dpi = dpi
    svg_settings.exportLayersAsSvgGroups = True
    svg_settings.forceVectorOutput = False
    svg_settings.simplifyGeometries = True
    if hasattr(svg_settings, "textRenderFormat"):
        svg_settings.textRenderFormat = Qgis.TextRenderFormat.AlwaysText
    exporter.exportToSvg(str(svg_path), svg_settings)

    pdf_path = out_dir / f"{job_id}_vector.pdf"
    pdf_settings = QgsLayoutExporter.PdfExportSettings()
    pdf_settings.dpi = dpi
    if hasattr(pdf_settings, "textRenderFormat"):
        pdf_settings.textRenderFormat = Qgis.TextRenderFormat.AlwaysText
    exporter.exportToPdf(str(pdf_path), pdf_settings)

    qgz_path = out_dir / f"{job_id}.qgz"
    proj.write(str(qgz_path))

    result = {
        "job_id": job_id,
        "crs": job["crs"],
        "extent_map_crs": [rect.xMinimum(), rect.yMinimum(), rect.xMaximum(), rect.yMaximum()],
        "map_size_mm": [map_w, map_h],
        "page_size_mm": [page_w, page_h],
        "dpi": dpi,
        "canvas_png": str(canvas_png),
        "framed_png": str(framed_png),
        "svg_path": str(svg_path),
        "pdf_path": str(pdf_path),
        "qgz_path": str(qgz_path),
    }
    proj.clear()
    return result


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python-qgis-ltr.bat qgis_worker.py <job_or_batch.json> [out_result.json]")
    job_file = Path(sys.argv[1]).resolve()
    out_result = Path(sys.argv[2]).resolve() if len(sys.argv) >= 3 else job_file.with_suffix(".result.json")

    qgis_prefix = os.environ.get("QGIS_PREFIX_PATH") or r"D:\software\QGIS\apps\qgis-ltr"
    QgsApplication.setPrefixPath(qgis_prefix, True)
    qgs = QgsApplication([], False)
    qgs.initQgis()
    try:
        payload = json.loads(job_file.read_text(encoding="utf-8"))
        if "jobs" in payload and isinstance(payload["jobs"], list):
            results = []
            for j in payload["jobs"]:
                tmp_j = job_file.parent / f"_single_{j['job_id']}.json"
                tmp_j.write_text(json.dumps(j, ensure_ascii=False, indent=2), encoding="utf-8")
                res = run_job(tmp_j)
                results.append(res)
                print(json.dumps({"ok": True, "job_id": res["job_id"], "framed_png": res["framed_png"]}))
            out_result.write_text(json.dumps({"ok": True, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            res = run_job(job_file)
            out_result.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"ok": True, "job_id": res["job_id"], "framed_png": res["framed_png"]}))
    finally:
        QgsProject.instance().clear()
        qgs.exitQgis()


if __name__ == "__main__":
    main()
