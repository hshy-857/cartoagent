"""Procedural mountain terrain for atlas-style relief plates.

The surface is a stylised parallel-range belt (in the spirit of the Hengduan
Mountains): north-south ridges separated by deep valleys, roughened with
multi-octave noise, then routed with a priority-flood + D8 flow network so
that rivers follow real drainage lines.

It is explicitly a *concept* surface for style demonstration, not survey data.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from ..theme import Theme
from .. import palettes


# ------------------------------------------------------------------ noise
def _value_noise(shape, rng, cells=8):
    coarse = rng.random((cells + 1, cells + 1))
    z = np.linspace(0, cells, shape[0])
    y = np.linspace(0, cells, shape[1])
    xi = np.clip(z.astype(int), 0, cells - 1)
    yi = np.clip(y.astype(int), 0, cells - 1)
    fx = z - xi
    fy = y - yi
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    a = coarse[np.ix_(xi, yi)]
    b = coarse[np.ix_(xi + 1, yi)]
    c = coarse[np.ix_(xi, yi + 1)]
    d = coarse[np.ix_(xi + 1, yi + 1)]
    return (a * (1 - fx)[:, None] + b * fx[:, None]) * (1 - fy)[None, :] + \
           (c * (1 - fx)[:, None] + d * fx[:, None]) * fy[None, :]


def fbm(shape, rng, octaves=7, gain=0.5, lacunarity=2.03, base_cells=3):
    total = np.zeros(shape)
    amp, norm, cells = 1.0, 0.0, base_cells
    for _ in range(octaves):
        total += amp * _value_noise(shape, rng, cells)
        norm += amp
        amp *= gain
        cells = max(2, int(cells * lacunarity))
    return total / norm


# ------------------------------------------------------------------ hydrology
def priority_flood(z: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Fill depressions so every cell drains to the border (Barnes et al.)."""
    n, m = z.shape
    filled = z.copy()
    visited = np.zeros((n, m), dtype=bool)
    heap = []
    for i in range(n):
        for j in (0, m - 1):
            heapq.heappush(heap, (filled[i, j], i, j)); visited[i, j] = True
    for j in range(m):
        for i in (0, n - 1):
            if not visited[i, j]:
                heapq.heappush(heap, (filled[i, j], i, j)); visited[i, j] = True
    while heap:
        h, i, j = heapq.heappop(heap)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ii, jj = i + di, j + dj
                if 0 <= ii < n and 0 <= jj < m and not visited[ii, jj]:
                    visited[ii, jj] = True
                    filled[ii, jj] = max(filled[ii, jj], h + eps)
                    heapq.heappush(heap, (filled[ii, jj], ii, jj))
    return filled


def flow_network(z: np.ndarray):
    """D8 directions + accumulation on a filled DEM."""
    n, m = z.shape
    down = -np.ones(n * m, dtype=np.int64)
    dist = np.array([[np.hypot(di, dj) for dj in (-1, 0, 1)] for di in (-1, 0, 1)])
    for i in range(n):
        for j in range(m):
            best, bi, bj = 0.0, -1, -1
            zi = z[i, j]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ii, jj = i + di, j + dj
                    if 0 <= ii < n and 0 <= jj < m:
                        drop = (zi - z[ii, jj]) / dist[di + 1, dj + 1]
                        if drop > best:
                            best, bi, bj = drop, ii, jj
            if bi >= 0:
                down[i * m + j] = bi * m + bj
    acc = np.ones(n * m)
    order = np.argsort(z.ravel())[::-1]
    for idx in order:
        d = down[idx]
        if d >= 0:
            acc[d] += acc[idx]
    return down.reshape(n, m), acc.reshape(n, m)


# ------------------------------------------------------------------ terrain
@dataclass
class TerrainField:
    z: np.ndarray
    x: np.ndarray
    y: np.ndarray
    rivers: list[np.ndarray]
    streams: tuple[np.ndarray, np.ndarray]
    peaks: list[tuple[float, float, float]]
    acc: np.ndarray | None = None

    @property
    def extent(self):
        return (self.x.min(), self.x.max(), self.y.min(), self.y.max())


def make_terrain(seed: int = 12, n: int = 820, size_km: float = 240.0) -> TerrainField:
    rng = np.random.default_rng(seed)
    m = n
    shape = (n, n)
    xs = np.linspace(0, size_km, n)
    ys = np.linspace(0, size_km, n)
    X, Y = np.meshgrid(xs, ys)

    # ---- parallel ranges ------------------------------------------------
    ranges = [
        (26, 3400, 9.5, 0.021, 0.0),
        (68, 4300, 11.0, 0.017, 1.4),
        (111, 4700, 9.0, 0.023, 2.7),
        (154, 4100, 12.5, 0.015, 4.1),
        (199, 3300, 10.0, 0.019, 5.2),
    ]
    z = np.full(shape, 1450.0)
    for c, h, w, freq, phase in ranges:
        centre = c + 7.5 * np.sin(Y * freq + phase) + 3.0 * np.sin(Y * freq * 2.7 + phase * 1.6)
        ridge = np.exp(-((X - centre) ** 2) / (2 * w ** 2))
        along = 0.72 + 0.28 * fbm(shape, rng, octaves=4, base_cells=4)
        z += h * ridge * along

    # south-east foreland gradually lowers
    z -= 520 * (X / size_km) ** 1.4
    z += 260 * (1 - Y / size_km)

    # ---- fractal detail -------------------------------------------------
    detail = (fbm(shape, rng, octaves=8, gain=0.52, base_cells=5) - 0.5)
    fine = (fbm(shape, rng, octaves=6, gain=0.55, base_cells=28) - 0.5)
    z += 620 * detail + 210 * fine

    # incise valleys along the mid-lines between ranges
    for c in (47, 90, 133, 177):
        centre = c + 9 * np.sin(Y * 0.02 + c)
        valley = np.exp(-((X - centre) ** 2) / (2 * 5.2 ** 2))
        z -= 480 * valley

    z = gaussian_filter(z, 1.1)
    z = np.clip(z, 420, 5600)

    # ---- hydrology ------------------------------------------------------
    zf = priority_flood(z, eps=2e-3)
    down, acc = flow_network(zf)

    # trunk rivers: trace upstream from major outlets
    rivers = []
    # choose boundary cells with largest accumulation
    border = [(i, 0) for i in range(n)] + [(i, m - 1) for i in range(n)] + \
             [(0, j) for j in range(m)] + [(n - 1, j) for j in range(m)]
    border = sorted(border, key=lambda ij: acc[ij], reverse=True)
    for i0, j0 in border[:14]:
        if len(rivers) >= 6:
            break
        path = [(i0, j0)]
        i, j = i0, j0
        for _ in range(4000):
            a = acc[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
            # move upstream to the largest-accumulation donor
            ai, aj = np.unravel_index(np.argmax(a), a.shape)
            ii, jj = i - 1 + ai, j - 1 + aj
            if (ii, jj) == (i, j) or acc[ii, jj] < acc[i, j] * 0.55:
                break
            i, j = ii, jj
            path.append((i, j))
            if acc[i, j] < 40:
                break
        if len(path) > 40:
            p = np.array(path[::-1], dtype=float)
            rivers.append(np.column_stack([xs[p[:, 1]], ys[p[:, 0]]]))

    # stream segments for the fine network
    thr = np.percentile(acc, 99.55)
    segs, widths = [], []
    for i in range(1, n - 1):
        for j in range(1, m - 1):
            if acc[i, j] >= thr and down[i, j] >= 0:
                ii, jj = divmod(int(down[i, j]), m)
                segs.append([(xs[j], ys[i]), (xs[jj], ys[ii])])
                widths.append(0.18 + 0.85 * np.log1p(acc[i, j] / thr) / np.log(80))
    streams = (np.array(segs, dtype=float), np.array(widths))

    # peaks: local maxima, spaced apart
    peaks = []
    zs = gaussian_filter(z, 8)
    for idx in np.argsort(zs.ravel())[::-1]:
        i, j = divmod(int(idx), n)
        x, y = xs[j], ys[i]
        if all((x - px) ** 2 + (y - py) ** 2 > (size_km * 0.14) ** 2 for px, py, _ in peaks):
            peaks.append((x, y, float(z[i, j])))
        if len(peaks) >= 5:
            break

    return TerrainField(z=z, x=xs, y=ys, rivers=rivers, streams=streams, peaks=peaks, acc=acc)


def hillshade(z, dx, dy, azimuth=315.0, altitude=40.0, z_factor=2.2):
    gy, gx = np.gradient(z, dy, dx)
    slope = np.pi / 2 - np.arctan(z_factor * np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = np.deg2rad(360.0 - azimuth + 90.0)
    alt = np.deg2rad(altitude)
    hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip((hs + 1) / 2, 0, 1)


def render_terrain(
    ax,
    terrain: TerrainField,
    theme: Theme,
    palette_name: str = "hypsometric",
    contours_m: int = 200,
    rivers: bool = True,
    labels: bool = True,
    shade_strength: float = 0.52,
    relief_blend: float = 0.22,
    vignette: bool = True,
):
    z = terrain.z
    cmap = palettes.palette(palette_name).cmap()
    zn = (z - z.min()) / (z.max() - z.min())
    rgb = cmap(zn)[..., :3]

    dx = (terrain.x[1] - terrain.x[0]) * 1000
    dy = (terrain.y[1] - terrain.y[0]) * 1000
    hs = hillshade(z, dx, dy)
    shade = (1.0 - shade_strength) + shade_strength * 1.65 * hs
    # blend a touch of grey relief into the tint for a printed, matte look
    relief = np.stack([hs] * 3, -1)
    img = np.clip(rgb * (1 - relief_blend) + relief * relief_blend, 0, 1) * shade[..., None]
    img = np.clip(img, 0, 1)

    if vignette:
        ny, nx = z.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        r = np.hypot((xx - nx / 2) / (nx / 2), (yy - ny / 2) / (ny / 2))
        img *= (1 - 0.06 * np.clip(r - 0.5, 0, 1)[..., None])

    ax.imshow(img, extent=terrain.extent, origin="lower", interpolation="bilinear", zorder=1)

    if contours_m:
        zs = gaussian_filter(z, 2.0)
        levels = np.arange(600, z.max(), contours_m)
        ax.contour(terrain.x, terrain.y, zs, levels=levels, colors="#6E4A35",
                   linewidths=0.22, alpha=0.30, zorder=3)
        major = np.arange(1000, z.max(), contours_m * 5)
        ax.contour(terrain.x, terrain.y, zs, levels=major, colors="#5E3B28",
                   linewidths=0.42, alpha=0.5, zorder=3)

    if rivers:
        from matplotlib.collections import LineCollection
        segs, widths = terrain.streams
        if len(segs):
            ax.add_collection(LineCollection(segs, colors=palettes.darken(theme.water_deep, 0.15),
                                             linewidths=widths * 0.9, zorder=4, alpha=0.85,
                                             capstyle="round"))
        for r in terrain.rivers:
            ax.plot(r[:, 0], r[:, 1], color=palettes.darken(theme.water_deep, 0.2),
                    lw=1.15, solid_capstyle="round", zorder=5, alpha=0.95)
            ax.plot(r[:, 0], r[:, 1], color="#DCEFF6", lw=0.35, solid_capstyle="round", zorder=6, alpha=0.95)

    if labels:
        from ..furniture import halo
        for x, y, h in terrain.peaks:
            ax.plot([x], [y], marker="^", ms=2.2, color="#33241C", zorder=15)
            t = ax.text(x + 1.8, y + 1.4, f"{h:,.0f}", fontsize=5.6, color="#33241C",
                        ha="left", va="bottom", zorder=16, fontfamily="Carto Sans SC")
            halo(t, 1.8, "#FFFFFFC0")

    ax.set_xlim(terrain.extent[0], terrain.extent[1])
    ax.set_ylim(terrain.extent[2], terrain.extent[3])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(theme.frame); s.set_color(theme.rule)
