"""Hydrology and rendering helpers for real DEM mosaics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
from scipy.ndimage import gaussian_filter

from .tiles import DEM
from .terrain import priority_flood, hillshade
from ..theme import Theme
from .. import palettes


@dataclass
class RiverNet:
    segments: np.ndarray        # (k, 2, 2) km
    widths: np.ndarray
    trunks: list[np.ndarray]
    acc: np.ndarray


def _d8(z: np.ndarray):
    n, m = z.shape
    down = -np.ones((n, m), dtype=np.int64)
    best = np.zeros((n, m), dtype=np.float64)
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    ii, jj = np.mgrid[0:n, 0:m]
    for di, dj in dirs:
        dst = np.full_like(z, np.inf)
        si = slice(max(0, -di), n + min(0, -di)); sj = slice(max(0, -dj), m + min(0, -dj))
        ni = slice(max(0, di), n + min(0, di)); nj = slice(max(0, dj), m + min(0, dj))
        dst[si, sj] = z[ni, nj]
        drop = (z - dst) / np.hypot(di, dj)
        mask = drop > best
        best[mask] = drop[mask]
        down[mask] = (ii[mask] + di) * m + (jj[mask] + dj)
    down[best <= 0] = -1
    return down


def river_network(dem: DEM, downsample: int = 2, threshold_pct: float = 99.55,
                  cache_dir: Path | None = None) -> RiverNet:
    key = hashlib.md5(f"{dem.extent}-{dem.elev.shape}-{downsample}-{threshold_pct}".encode()).hexdigest()[:10]
    if cache_dir:
        p = Path(cache_dir) / f"rivers_{key}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            return RiverNet(d["segments"], d["widths"], list(d["trunks"]), d["acc"])

    z = dem.elev[::downsample, ::downsample].astype(np.float64)
    x, y = dem.km()
    x = x[::downsample]; y = y[::downsample]
    n, m = z.shape
    zf = priority_flood(z, eps=2e-3)
    down = _d8(zf)
    acc = np.ones(n * m)
    order = np.argsort(zf.ravel())[::-1]
    downf = down.ravel()
    for idx in order:
        d = downf[idx]
        if d >= 0:
            acc[d] += acc[idx]
    acc = acc.reshape(n, m)

    thr = np.percentile(acc, threshold_pct)
    segs = []
    widths = []
    ii, jj = np.where((acc >= thr) & (down >= 0))
    for i, j in zip(ii, jj):
        d = down[i, j]
        di, dj = divmod(int(d), m)
        segs.append([(x[j], y[i]), (x[dj], y[di])])
        widths.append(0.22 + 1.05 * np.log1p(acc[i, j] / thr) / np.log(120))
    segs = np.array(segs, dtype=float)
    widths = np.array(widths)

    # trunk polylines: trace upstream from the biggest accumulation cells
    trunks = []
    flat = acc.ravel()
    for idx in np.argsort(flat)[::-1][:400]:
        i, j = divmod(int(idx), m)
        if flat[idx] < thr * 25:
            break
        if any((x[j] - t[0, 0]) ** 2 + (y[i] - t[0, 1]) ** 2 < 60 ** 2 for t in trunks):
            continue
        path = [(i, j)]
        for _ in range(3000):
            a = acc[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
            ai, aj = np.unravel_index(np.argmax(a), a.shape)
            ni, nj = i - 1 + ai, j - 1 + aj
            if (ni, nj) == (i, j) or acc[ni, nj] < acc[i, j] * 0.6:
                break
            i, j = ni, nj
            path.append((i, j))
            if acc[i, j] < thr * 1.2:
                break
        if len(path) > 60:
            p = np.array(path[::-1], dtype=float)
            trunks.append(np.column_stack([x[p[:, 1]], y[p[:, 0]]]))
        if len(trunks) >= 8:
            break

    net = RiverNet(segments=segs, widths=widths, trunks=trunks, acc=acc)
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, segments=segs, widths=widths, trunks=np.array(trunks, dtype=object), acc=acc)
    return net


def render_dem(
    ax,
    dem: DEM,
    theme: Theme,
    net: RiverNet | None = None,
    palette_name: str = "hypsometric",
    contours_m: int = 200,
    shade_strength: float = 0.5,
    relief_blend: float = 0.16,
    rivers: bool = True,
    snowline: float | None = 5200,
    extent_km=None,
):
    x, y = dem.km()
    z = dem.elev
    cmap = palettes.palette(palette_name).cmap()
    zn = (z - z.min()) / (z.max() - z.min())
    rgb = cmap(zn)[..., :3]

    dx = (x[1] - x[0]) * 1000; dy = abs((y[1] - y[0])) * 1000
    hs1 = hillshade(z, dx, dy, z_factor=1.25)
    hs2 = hillshade(gaussian_filter(z, 2.0), dx, dy, z_factor=2.2)
    hs = 0.55 * hs1 + 0.45 * hs2
    shade = (1 - shade_strength) + shade_strength * 1.55 * hs
    relief = np.stack([hs] * 3, -1)
    img = np.clip(rgb * (1 - relief_blend) + relief * relief_blend, 0, 1) * shade[..., None]
    img = np.clip(img, 0, 1)

    if snowline:
        from scipy.ndimage import gaussian_filter as gf
        zs = gf(z, 2.0)
        snow = np.clip((zs - snowline) / 380.0, 0, 1) ** 1.15
        a = (snow * 0.96)[..., None]
        img = img * (1 - a) + np.array([0.97, 0.975, 0.985]) * a

    ax.imshow(img, extent=(x.min(), x.max(), y.min(), y.max()), origin="upper",
              interpolation="bilinear", zorder=1)

    if contours_m:
        zs = gaussian_filter(z, 1.5)
        levels = np.arange(1000, z.max(), contours_m)
        ax.contour(x, y, zs, levels=levels, colors="#6E4A35",
                   linewidths=0.2, alpha=0.20, zorder=3)
        ax.contour(x, y, zs, levels=np.arange(2000, z.max(), 1000),
                   colors="#5E3B28", linewidths=0.4, alpha=0.42, zorder=3)

    if rivers and net is not None and len(net.segments):
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(net.segments, colors=palettes.darken(theme.water_deep, 0.15),
                                         linewidths=net.widths, zorder=5, alpha=0.9, capstyle="round"))
        for t in net.trunks:
            ax.plot(t[:, 0], t[:, 1], color=palettes.darken(theme.water_deep, 0.25),
                    lw=1.0, zorder=6, alpha=0.95)

    if extent_km:
        ax.set_xlim(extent_km[0], extent_km[2]); ax.set_ylim(extent_km[1], extent_km[3])
    else:
        ax.set_xlim(x.min(), x.max()); ax.set_ylim(y.min(), y.max())
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(theme.frame); s.set_color(theme.rule)
