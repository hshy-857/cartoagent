"""OSM basemap preparation and rendering.

The Geofabrik shapefiles in the reference library store UTF-8 names but the
bundled DBF code page is misread by GDAL, so names are re-read directly from
the DBF bytes before projection.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon

from ..theme import Theme
from .. import palettes


def _dbf_strings(dbf_path: Path, field_name: str = "name") -> list[str]:
    b = dbf_path.read_bytes()
    n = struct.unpack("<I", b[4:8])[0]
    hs = struct.unpack("<H", b[8:10])[0]
    rs = struct.unpack("<H", b[10:12])[0]
    fields, pos = [], 32
    while b[pos] != 0x0D:
        name = b[pos : pos + 11].split(b"\x00")[0].decode("ascii")
        fields.append((name, b[pos + 16]))
        pos += 32
    off = 1
    target_off = None
    for name, ln in fields:
        if name == field_name:
            target_off = off
            target_ln = ln
            break
        off += ln
    if target_off is None:
        return []
    out = []
    for i in range(n):
        rec = b[hs + i * rs : hs + (i + 1) * rs]
        if not rec:
            break
        raw = rec[target_off : target_off + target_ln]
        out.append(raw.split(b"\x00")[0].decode("utf-8", "replace").strip())
    return out


def _read(path: Path, bbox_wgs84, columns=None) -> gpd.GeoDataFrame:
    g = gpd.read_file(path, columns=columns)
    names = _dbf_strings(path.with_suffix(".dbf"))
    if names and len(names) == len(g):
        g["name"] = names
    if bbox_wgs84 is not None and len(g):
        g = g[g.intersects(box(*bbox_wgs84))]
    return g


@dataclass
class CityData:
    roads: gpd.GeoDataFrame
    water: gpd.GeoDataFrame
    waterways: gpd.GeoDataFrame
    landuse: gpd.GeoDataFrame
    buildings: gpd.GeoDataFrame
    places: gpd.GeoDataFrame
    railways: gpd.GeoDataFrame
    crs: str
    bounds: tuple[float, float, float, float] = field(default_factory=tuple)


ROAD_ORDER = ["motorway", "trunk", "primary", "secondary", "tertiary", "residential", "service", "unclassified"]


def load_city(
    base_dir: str | Path,
    bbox: Sequence[float] | None = None,
    crs: str = "EPSG:32651",
    include_buildings: bool = True,
    simplify_m: float = 0.8,
) -> CityData:
    """Load and project the OSM extract, clipped to bbox (lon/lat)."""
    base = Path(base_dir)
    roads = _read(base / "gis_osm_roads_free_1.shp", bbox,
                  columns=["fclass", "name", "geometry"])
    roads = roads[roads["fclass"].isin(ROAD_ORDER)]
    water = _read(base / "gis_osm_water_a_free_1.shp", bbox, columns=["fclass", "geometry"])
    waterways = _read(base / "gis_osm_waterways_free_1.shp", bbox, columns=["fclass", "geometry"])
    landuse = _read(base / "gis_osm_landuse_a_free_1.shp", bbox, columns=["fclass", "name", "geometry"])
    places = _read(base / "gis_osm_places_free_1.shp", bbox, columns=["fclass", "name", "geometry"])
    railways = _read(base / "gis_osm_railways_free_1.shp", bbox, columns=["fclass", "geometry"])
    if include_buildings:
        buildings = _read(base / "gis_osm_buildings_a_free_1.shp", bbox, columns=["geometry"])
    else:
        buildings = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    layers = dict(roads=roads, water=water, waterways=waterways, landuse=landuse,
                  buildings=buildings, places=places, railways=railways)
    out = {}
    for k, g in layers.items():
        if len(g):
            g = g.to_crs(crs)
            if simplify_m and k != "places":
                g["geometry"] = g.geometry.simplify(simplify_m, preserve_topology=True)
            out[k] = g
        else:
            out[k] = g.to_crs(crs) if g.crs else g.set_crs(crs)
    roads = out["roads"]
    bounds = tuple(roads.total_bounds) if len(roads) else (0, 0, 0, 0)
    return CityData(crs=crs, bounds=bounds, **out)


def _plot_polys(ax, g, face, edge="none", lw=0.0, z=2, alpha=1.0):
    if g is None or len(g) == 0:
        return
    ax.add_collection(
        plt.matplotlib.collections.PatchCollection(
            [MplPolygon(np.asarray(p.exterior.coords)) for p in g.geometry if p.geom_type == "Polygon"]
            + [MplPolygon(np.asarray(pp.exterior.coords)) for p in g.geometry if p.geom_type == "MultiPolygon" for pp in p.geoms],
            facecolor=face, edgecolor=edge, linewidth=lw, zorder=z, alpha=alpha, antialiased=True,
        )
    )


def _plot_lines(ax, g, color, lw, z=5, alpha=1.0, cap="butt"):
    if g is None or len(g) == 0:
        return
    segs = []
    for geom in g.geometry:
        if geom is None:
            continue
        if geom.geom_type == "LineString":
            segs.append(np.asarray(geom.coords))
        elif geom.geom_type == "MultiLineString":
            segs.extend(np.asarray(p.coords) for p in geom.geoms)
    if segs:
        ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, zorder=z,
                                         alpha=alpha, capstyle=cap))


def render_city(
    ax,
    city: CityData,
    theme: Theme,
    extent: Sequence[float] | None = None,
    show_buildings: bool = True,
    building_color: str | None = None,
    road_style: str = "paper",
    water_color: str | None = None,
    land_color: str | None = None,
    park_color: str = "#CBDCC4",
    park_alpha: float = 0.85,
    road_alpha: float = 1.0,
    building_alpha: float = 1.0,
):
    """Draw a layered figure-ground city map in projected metres."""
    t = theme
    water_color = water_color or t.water
    land_color = land_color or t.land
    building_color = building_color or "#D6D1C6"
    if extent is not None:
        ax.set_xlim(extent[0], extent[2]); ax.set_ylim(extent[1], extent[3])

    # land / parks
    ax.set_facecolor(land_color)
    lu = city.landuse
    if len(lu):
        parks = lu[lu["fclass"].isin(["park", "forest", "grass", "garden", "nature_reserve", "recreation_ground"])]
        _plot_polys(ax, parks, park_color, edge="none", z=2, alpha=park_alpha)
        res = lu[lu["fclass"].isin(["residential", "retail", "commercial", "industrial"])]
        _plot_polys(ax, res, "#EFEBE1", edge="none", z=1.5, alpha=0.7)

    # buildings
    if show_buildings and len(city.buildings):
        _plot_polys(ax, city.buildings, building_color, edge="#BDB6A7", lw=0.18, z=3, alpha=building_alpha)

    # water
    _plot_polys(ax, city.water, water_color, edge=palettes.darken(water_color, 0.18), lw=0.25, z=6)
    _plot_lines(ax, city.waterways, palettes.darken(water_color, 0.25), 0.7, z=6)

    # railway
    if len(city.railways):
        _plot_lines(ax, city.railways, "#8B8578", 0.55, z=7, alpha=0.8)

    # roads: casing then fill
    if road_style == "paper":
        casing, fill, major = "#C9C2B2", "#FBF9F3", "#F4EFE4"
    else:
        casing, fill, major = "#B9B2A4", "#FFFFFF", "#FFFFFF"
    widths = {"motorway": 2.4, "trunk": 2.1, "primary": 1.8, "secondary": 1.35,
              "tertiary": 0.95, "residential": 0.55, "service": 0.32, "unclassified": 0.4}
    order = ["service", "residential", "unclassified", "tertiary", "secondary", "primary", "trunk", "motorway"]
    for f in order:
        sub = city.roads[city.roads["fclass"] == f]
        w = widths[f]
        _plot_lines(ax, sub, casing, w + 0.55, z=8, alpha=road_alpha)
        _plot_lines(ax, sub, major if f in ("motorway", "trunk", "primary") else fill, w, z=9, alpha=road_alpha)

    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(t.frame); s.set_color(t.rule)


def label_places(
    ax,
    city: CityData,
    classes: Sequence[str] = ("city", "town", "suburb", "village"),
    fontsize: float = 7.2,
    color: str = "#3A3833",
    min_gap: float = 2600.0,
    max_labels: int = 40,
    halo_width: float = 2.4,
    city_style: bool = True,
):
    """Greedy non-overlapping place labels, larger for higher classes."""
    from ..furniture import halo
    if not len(city.places):
        return
    pts = city.places[city.places["fclass"].isin(classes)].copy()
    if not len(pts):
        return
    rank = {"city": 0, "town": 1, "suburb": 2, "village": 3}
    pts["rank"] = pts["fclass"].map(rank).fillna(4)
    pts = pts.sort_values("rank")
    placed: list[tuple[float, float]] = []
    n = 0
    for _, r in pts.iterrows():
        x, y = r.geometry.x, r.geometry.y
        if any((x - px) ** 2 + (y - py) ** 2 < min_gap ** 2 for px, py in placed):
            continue
        name = str(r["name"]).strip()
        if not name:
            continue
        fs = fontsize + (1.6 if r["fclass"] == "city" else 0.8 if r["fclass"] == "town" else 0)
        t = ax.text(x, y, name, fontsize=fs, ha="center", va="bottom", color=color,
                    fontfamily="Carto Serif SC", zorder=30)
        halo(t, halo_width)
        ax.plot([x], [y], marker="o", ms=1.6, color=color, zorder=31)
        placed.append((x, y)); n += 1
        if n >= max_labels:
            break
