"""Declarative PyQGIS Cartography & Print Layout Engine bridge.

Provides:
  - Automatic discovery of local QGIS / OSGeo4W Python (`python-qgis-ltr.bat`)
  - Chaikin spline smoothing & hydrological vector preparation for D8 DEM rivers
  - Declarative `QgisMapJob` builder and batch execution wrapper
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Sequence

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .basemaps.tiles import DEM
from .basemaps.dem import RiverNet

ASSET_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
WORKER_SCRIPT = Path(__file__).resolve().parent / "qgis_worker.py"


def find_qgis_root() -> Path | None:
    """Discover local QGIS / OSGeo4W installation across Windows, macOS, and Linux."""
    candidates: list[Path] = []
    if os.environ.get("CARTO_QGIS_ROOT"):
        candidates.append(Path(os.environ["CARTO_QGIS_ROOT"]))
    candidates.extend([
        Path(r"C:\OSGeo4W"),
        Path(r"C:\OSGeo4W64"),
        Path("/Applications/QGIS-LTR.app/Contents/MacOS"),
        Path("/Applications/QGIS.app/Contents/MacOS"),
        Path("/usr"),
    ])
    for pf in (os.environ.get("ProgramFiles", r"C:\Program Files"), r"D:\Program Files", r"D:\software"):
        p = Path(pf)
        if p.exists():
            candidates.extend(sorted(p.glob("QGIS*"), reverse=True))
    markers = ("bin/python-qgis-ltr.bat", "bin/python-qgis.bat", "bin/qgis", "bin/qgis_process")
    for c in candidates:
        if any((c / m).exists() for m in markers):
            return c
    return None


def find_qgis_python() -> Path:
    if os.environ.get("CARTO_QGIS_PYTHON"):
        p = Path(os.environ["CARTO_QGIS_PYTHON"])
        if p.exists():
            return p
    root = find_qgis_root()
    if root:
        for bat in ("python-qgis-ltr.bat", "python-qgis.bat"):
            p = root / "bin" / bat
            if p.exists():
                return p
    if root:
        for unix_py in ("bin/python3", "bin/python"):
            p = root / unix_py
            if p.exists():
                return p
    for cmd in ("python-qgis-ltr.bat", "python-qgis.bat", "python-qgis"):
        found = shutil.which(cmd)
        if found:
            return Path(found)
    raise FileNotFoundError(
        "QGIS Python launcher (python-qgis-ltr.bat / python-qgis.bat) not found. "
        "Set CARTO_QGIS_ROOT or CARTO_QGIS_PYTHON."
    )


def world_basemap_gpkg() -> Path | None:
    root = find_qgis_root()
    if not root:
        return None
    for sub in ("qgis-ltr", "qgis"):
        p = root / "apps" / sub / "resources" / "data" / "world_map.gpkg"
        if p.exists():
            return p
    return None


def chaikin_smooth(coords: np.ndarray, iterations: int = 3) -> np.ndarray:
    """Chaikin corner-cutting algorithm to eliminate D8 raster stair-stepping."""
    pts = np.asarray(coords, dtype=np.float64)
    if len(pts) < 3:
        return pts
    for _ in range(iterations):
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        out = np.empty((2 * len(pts) - 2, 2), dtype=np.float64)
        out[0::2] = q
        out[1::2] = r
        pts = np.vstack([pts[0], out, pts[-1]])
    return pts


def save_dem_npz(dem: DEM, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, elev=dem.elev.astype(np.float32), lon=dem.lon.astype(np.float64), lat=dem.lat.astype(np.float64))
    return p


def export_rivers_vector(
    dem: DEM,
    net: RiverNet,
    out_geojson: str | Path,
    named_rivers: Sequence[tuple[str, float, float]] = (),
) -> Path:
    """Convert `RiverNet` km-space polylines & segments back to smooth WGS84 GIS LineStrings.

    `named_rivers`: sequence of `(river_name, sample_lon, sample_lat)` matched to the nearest
    major trunk polyline so QGIS PAL can place curved labels directly along the river channel!
    """
    out_p = Path(out_geojson)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    lon0 = float(np.mean(dem.lon))
    lat0 = float(np.mean(dem.lat))
    kx = 111.320 * math.cos(math.radians(lat0))
    ky = 110.574

    def km_to_lonlat(arr_km: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr_km, dtype=np.float64)
        out[:, 0] = lon0 + arr_km[:, 0] / kx
        out[:, 1] = lat0 + arr_km[:, 1] / ky
        return out

    rows: list[dict[str, Any]] = []

    # Minor drainage segments (merged into clean LineStrings)
    if len(net.segments):
        step = max(1, len(net.segments) // 2800)
        for seg, w_pt in zip(net.segments[::step], net.widths[::step]):
            ll = km_to_lonlat(np.asarray(seg, dtype=np.float64))
            if np.hypot(ll[1, 0] - ll[0, 0], ll[1, 1] - ll[0, 1]) > 1e-6:
                w_mm = float(np.clip(w_pt * 0.24, 0.10, 0.42))
                rows.append({"kind": "tributary", "name": "", "width_mm": w_mm, "geometry": LineString(ll)})

    # Smooth major trunks + match river names for QGIS curved labeling
    trunk_geoms: list[LineString] = []
    for t_km in net.trunks:
        sm_km = chaikin_smooth(np.asarray(t_km, dtype=np.float64), iterations=3)
        ll = km_to_lonlat(sm_km)
        trunk_geoms.append(LineString(ll))

    assigned_names = [""] * len(trunk_geoms)
    for rname, slon, slat in named_rivers:
        pt = Point(slon, slat)
        best_i, best_d = -1, 1e9
        for idx, g in enumerate(trunk_geoms):
            d = g.distance(pt)
            if d < best_d:
                best_d, best_i = d, idx
        if best_i >= 0 and best_d < 0.35:
            assigned_names[best_i] = rname

    for g, nm in zip(trunk_geoms, assigned_names):
        rows.append({
            "kind": "trunk",
            "name": nm,
            "width_mm": 0.56 if nm else 0.42,
            "geometry": g,
        })

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    if out_p.exists():
        out_p.unlink()
    gdf.to_file(out_p, driver="GeoJSON")
    return out_p


def export_points_vector(
    points: Sequence[dict[str, Any]],
    out_geojson: str | Path,
    crs: str = "EPSG:4326",
) -> Path:
    """Write point features (`lon`, `lat`, `name`, plus extra attributes) to GeoJSON."""
    out_p = Path(out_geojson)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in points:
        rec = {k: v for k, v in p.items() if k not in ("lon", "lat", "x", "y")}
        x = p["lon"] if "lon" in p else p["x"]
        y = p["lat"] if "lat" in p else p["y"]
        rec["geometry"] = Point(float(x), float(y))
        rows.append(rec)
    gdf = gpd.GeoDataFrame(rows, crs=crs)
    if out_p.exists():
        out_p.unlink()
    gdf.to_file(out_p, driver="GeoJSON")
    return out_p


def export_bbox_polygon(
    bbox: Sequence[float],
    out_geojson: str | Path,
    crs: str = "EPSG:4326",
    name: str = "",
) -> Path:
    x0, y0, x1, y1 = [float(v) for v in bbox]
    poly = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
    gdf = gpd.GeoDataFrame([{"name": name, "geometry": poly}], crs=crs)
    out_p = Path(out_geojson)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        out_p.unlink()
    gdf.to_file(out_p, driver="GeoJSON")
    return out_p


@dataclass
class QgisMapJob:
    job_id: str
    out_dir: str
    crs: str
    extent: list[float]
    width_mm: float
    height_mm: float | None = None
    extent_crs: str | None = None
    dpi: int = 450
    background_color: str = "#FCFBF7"
    map_background_color: str = "#F4F1E9"
    frame_mm: float = 0.30
    frame_color: str = "#2B2B28"
    margins_mm: dict[str, float] = field(default_factory=lambda: {"left": 4.8, "right": 2.4, "top": 4.8, "bottom": 2.4})
    layers: list[dict[str, Any]] = field(default_factory=list)
    grid: dict[str, Any] | None = None
    scale_bar: dict[str, Any] | None = None
    north_arrow: dict[str, Any] | bool = True
    font_dir: str = str(ASSET_FONTS_DIR)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["extent_crs"] is None:
            d["extent_crs"] = d["crs"]
        return d


def write_qgis_batch_spec(jobs: Sequence[QgisMapJob], spec_path: str | Path) -> Path:
    p = Path(spec_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"jobs": [j.to_dict() for j in jobs]}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def run_qgis_spec(spec_path: str | Path, result_path: str | Path | None = None) -> dict[str, Any]:
    """Invoke headless PyQGIS worker on a single job or batch JSON spec."""
    qpy = find_qgis_python()
    sp = Path(spec_path).resolve()
    rp = Path(result_path).resolve() if result_path else sp.with_suffix(".result.json")

    env = os.environ.copy()
    root = find_qgis_root()
    if root:
        for sub in ("qgis-ltr", "qgis"):
            cand = root / "apps" / sub
            if cand.exists():
                env["QGIS_PREFIX_PATH"] = str(cand)
                break

    proc = subprocess.run(
        [str(qpy), str(WORKER_SCRIPT), str(sp), str(rp)],
        capture_output=True,
        text=True,
        env=env,
    )
    if not rp.exists():
        raise RuntimeError(
            f"PyQGIS worker failed (code={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(rp.read_text(encoding="utf-8"))
