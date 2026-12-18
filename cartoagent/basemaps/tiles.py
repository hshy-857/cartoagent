"""AWS Terrain Tiles (terrarium) downloader and DEM mosaic.

Tiles: https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png
Elevation (m) = R*256 + G + B/256 - 32768
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CACHE = Path(__file__).resolve().parents[1] / "data" / "tiles"
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def _tile_xy(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lat = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat) + 1.0 / math.cos(lat)) / math.pi) / 2.0 * n
    return x, y


def _fetch(z: int, x: int, y: int, cache: Path = CACHE) -> np.ndarray:
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / f"{z}_{x}_{y}.png"
    if not p.exists():
        import requests
        r = requests.get(URL.format(z=z, x=x, y=y), timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    im = np.asarray(Image.open(p).convert("RGB")).astype(np.float32)
    return im[..., 0] * 256.0 + im[..., 1] + im[..., 2] / 256.0 - 32768.0


@dataclass
class DEM:
    elev: np.ndarray            # metres, row 0 = north
    lon: np.ndarray             # 1D, west -> east
    lat: np.ndarray             # 1D, north -> south
    source: str = "AWS Terrain Tiles (SRTM/ASTER mosaic)"

    @property
    def extent(self):
        return (self.lon.min(), self.lon.max(), self.lat.min(), self.lat.max())

    def km(self):
        lon0, lat0 = float(np.mean(self.lon)), float(np.mean(self.lat))
        x = (self.lon - lon0) * 111.320 * math.cos(math.radians(lat0))
        y = (self.lat - lat0) * 110.574
        return x, y

    def profile(self, lat: float):
        i = int(np.argmin(np.abs(self.lat - lat)))
        return self.lon, self.elev[i], float(self.lat[i])


def load_dem(bbox, zoom: int = 10, cache: Path = CACHE) -> DEM:
    """bbox = (lon_min, lat_min, lon_max, lat_max)."""
    lon_min, lat_min, lon_max, lat_max = bbox
    x0, y0 = _tile_xy(lon_min, lat_max, zoom)
    x1, y1 = _tile_xy(lon_max, lat_min, zoom)
    tx0, tx1 = int(x0), int(x1)
    ty0, ty1 = int(y0), int(y1)
    rows = []
    for ty in range(ty0, ty1 + 1):
        rows.append(np.hstack([_fetch(zoom, tx, ty, cache) for tx in range(tx0, tx1 + 1)]))
    mosaic = np.vstack(rows)

    # pixel -> lon/lat (web mercator)
    n = 2 ** zoom
    # global pixel coordinates
    px0, px1 = x0 - tx0, x1 - tx0
    py0, py1 = y0 - ty0, y1 - ty0
    mosaic = mosaic[int(py0 * 256): int(py1 * 256), int(px0 * 256): int(px1 * 256)]

    h, w = mosaic.shape
    gx0 = (tx0 + px0) / n * 360.0 - 180.0
    gx1 = (tx0 + px1) / n * 360.0 - 180.0
    gy0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty0 + py0) / n))))
    gy1 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty0 + py1) / n))))
    lon = np.linspace(gx0, gx1, w)
    lat = np.linspace(gy0, gy1, h)
    return DEM(elev=mosaic.astype(np.float32), lon=lon, lat=lat)
