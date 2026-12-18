"""Cartographic furniture: scale bars, north arrows, graticules, legends."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

from .palettes import contrast_ratio
from .theme import Theme


def _visual_len(s: str) -> float:
    return sum(1.85 if ord(ch) > 127 else 1.0 for ch in str(s))


# ------------------------------------------------------------------ helpers
def halo(artist, width: float = 2.2, color: str = "#FFFFFFE6"):
    artist.set_path_effects([patheffects.withStroke(linewidth=width, foreground=color)])
    return artist


def _axes_xy(ax, x, y):
    return ax.transAxes.transform((x, y))


# ------------------------------------------------------------------ scale bar
def scale_bar(
    ax,
    length: float,
    subdivisions: int = 4,
    units: str = "km",
    loc: tuple[float, float] = (0.07, 0.075),
    height: float = 0.008,
    bar_width_frac: float | None = None,
    color: str = "#1D1D1B",
    alt_color: str = "#FFFFFF",
    fontsize: float = 7.0,
    halo_width: float = 1.8,
    label_color: str | None = None,
    ticks_above: bool = True,
    unit_gap: float = 0.014,
    label_factor: float = 1.0,
    backdrop: bool = False,
    ratio_text: str | None = None,
):
    """Alternating black/white scale bar, measured in data units.

    The bar is drawn in axes coordinates but its length is computed from the
    data limits, so it stays metrically correct when the map is zoomed or the
    figure is resized (axes must use an equal aspect).
    """
    x0, x1 = ax.get_xlim()
    if x1 < x0:
        x0, x1 = x1, x0
    span = x1 - x0
    total_frac = (length / span) if bar_width_frac is None else bar_width_frac
    bx, by = loc
    if backdrop:
        pad_x, pad_top, pad_bot = 0.018, 0.030, (0.032 if ratio_text else 0.012)
        ax.add_patch(FancyBboxPatch(
            (bx - pad_x, by - pad_bot),
            total_frac + unit_gap + 0.055 + 2 * pad_x,
            height + pad_top + pad_bot,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            transform=ax.transAxes,
            facecolor="#FFFFFFD8",
            edgecolor="#B9B7AE",
            linewidth=0.4,
            zorder=29,
            clip_on=False,
        ))
    seg = total_frac / subdivisions
    for i in range(subdivisions):
        face = color if i % 2 == 0 else alt_color
        ax.add_patch(Rectangle((bx + i * seg, by), seg, height, transform=ax.transAxes,
                               facecolor=face, edgecolor=color, linewidth=0.55, zorder=30, clip_on=False))
    # labels
    lab = label_color or color
    for i in range(subdivisions + 1):
        v = length * i / subdivisions * label_factor
        txt = f"{v:g}"
        t = ax.text(bx + i * seg, by + (height + 0.0045 if ticks_above else -0.0045), txt,
                    transform=ax.transAxes, ha="center",
                    va="bottom" if ticks_above else "top",
                    fontsize=fontsize, color=lab, zorder=31)
        halo(t, halo_width)
    t = ax.text(bx + total_frac + unit_gap, by + (height + 0.0045 if ticks_above else -0.0045), units,
                transform=ax.transAxes, ha="left",
                va="bottom" if ticks_above else "top",
                fontsize=fontsize, color=lab, zorder=31)
    halo(t, halo_width)
    if ratio_text:
        tr = ax.text(bx, by - 0.012, ratio_text, transform=ax.transAxes, ha="left",
                     va="top", fontsize=max(5.4, fontsize - 0.6), color="#3A3833", zorder=31)
        halo(tr, halo_width)


def scale_bar_km(
    ax,
    km: float,
    subdivisions: int = 4,
    loc: tuple[float, float] = (0.06, 0.07),
    **kw,
):
    """Convenience wrapper when axes are in metres."""
    scale_bar(ax, km * 1000.0, subdivisions=subdivisions, loc=loc, **kw)


# ------------------------------------------------------------------ north arrow
def north_arrow(
    ax,
    loc: tuple[float, float] = (0.93, 0.9),
    size: float = 0.075,
    style: str = "needle",
    color: str = "#1D1D1B",
    fill_color: str | None = None,
    fontsize: float = 8.0,
    halo_width: float = 2.6,
):
    """Elegant north arrow.  `size` is the needle height in axes fraction."""
    cx, cy = loc
    h = size
    w = size * 0.42
    if style in ("needle", "classic"):
        # upper (dark) and lower (light) needle
        ax.add_patch(Polygon([(cx, cy + h * 0.62), (cx - w / 2, cy - h * 0.10),
                              (cx + w / 2, cy - h * 0.10)], closed=True,
                             transform=ax.transAxes, facecolor=color, edgecolor=color,
                             linewidth=0.5, zorder=32, clip_on=False))
        ax.add_patch(Polygon([(cx, cy - h * 0.62), (cx - w / 2, cy - h * 0.10),
                              (cx + w / 2, cy - h * 0.10)], closed=True,
                             transform=ax.transAxes, facecolor="#FFFFFF", edgecolor=color,
                             linewidth=0.5, zorder=33, clip_on=False))
        ax.add_patch(Circle((cx, cy - h * 0.10), w * 0.16, transform=ax.transAxes,
                            facecolor="#FFFFFF", edgecolor=color, linewidth=0.4,
                            zorder=34, clip_on=False))
        t = ax.text(cx, cy + h * 0.70, "N", transform=ax.transAxes, ha="center",
                    va="bottom", fontsize=fontsize, fontweight="bold",
                    fontfamily="Carto Serif SC", color=color, zorder=35)
        halo(t, halo_width)
    elif style == "minimal":
        ax.annotate("", xy=(cx, cy + h / 2), xytext=(cx, cy - h / 2),
                    xycoords=ax.transAxes, textcoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, mutation_scale=9),
                    zorder=32)
        t = ax.text(cx, cy + h / 2 + 0.012, "N", transform=ax.transAxes, ha="center",
                    va="bottom", fontsize=fontsize, color=color, zorder=33)
        halo(t, halo_width)


# ------------------------------------------------------------------ graticule
def graticule(
    ax,
    lons: Sequence[float],
    lats: Sequence[float],
    fontsize: float = 6.8,
    color: str = "#4A4A46",
    line_color: str = "#8A8A84",
    line_alpha: float = 0.35,
    label_top: bool = True,
    label_right: bool = True,
    line: bool = True,
    tick_len: float = 2.2,
):
    """Lat/lon graticule with labels on the top and right edges."""
    ax.set_xticks(list(lons))
    ax.set_yticks(list(lats))
    ax.set_xticklabels([f"{abs(v):g}°{'E' if v >= 0 else 'W'}" for v in lons])
    ax.set_yticklabels([f"{abs(v):g}°{'N' if v >= 0 else 'S'}" for v in lats])
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=label_top, labelbottom=False,
                   direction="out", length=tick_len, width=0.6, pad=2.5,
                   labelsize=fontsize, colors=color)
    ax.tick_params(axis="y", right=True, left=False, labelright=label_right, labelleft=False,
                   direction="out", length=tick_len, width=0.6, pad=2.5,
                   labelsize=fontsize, colors=color)
    if line:
        for v in lons:
            ax.axvline(v, color=line_color, lw=0.4, alpha=line_alpha, zorder=1, linestyle=(0, (1, 3)))
        for v in lats:
            ax.axhline(v, color=line_color, lw=0.4, alpha=line_alpha, zorder=1, linestyle=(0, (1, 3)))
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontfamily("Carto Sans SC")


# ------------------------------------------------------------------ legend
def swatch_legend(
    ax,
    items: Sequence[tuple],
    title: str = "",
    loc: tuple[float, float] = (0.03, 0.05),
    fontsize: float = 7.0,
    title_size: float | None = None,
    swatch: float = 0.030,
    row: float | None = None,
    box: bool = False,
    box_face: str = "#FFFFFFE8",
    box_edge: str = "#B9B7AE",
    ink: str = "#1D1D1B",
    anchor: str = "lower left",
    align: str = "left",
    columns: int = 1,
    column_gap: float = 0.02,
):
    """Manual, pixel-stable legend drawn in axes coordinates.

    items: list of (label, color) or (label, color, kind) where kind is one of
    'patch', 'line', 'dot', 'ring', 'square_line', 'triangle'.
    """
    if row is None:
        row = swatch * 1.65
    title_size = title_size or fontsize + 0.8
    n = len(items)
    rows = math.ceil(n / columns)
    # measure roughly for box (CJK-aware)
    w_max = max([_visual_len(it[0]) for it in items] + ([_visual_len(title)] if title else [0])) * swatch * 0.34
    box_w = swatch * 1.45 + w_max + 0.025 + (columns - 1) * (w_max * 0.65 + column_gap)
    box_h = rows * row + (0.022 if title else 0.0) + swatch * 0.65
    x0, y0 = loc
    if anchor in ("lower left", "left"):
        pass
    elif anchor in ("lower right", "right"):
        x0 -= box_w
    elif anchor in ("upper left",):
        y0 -= box_h
    elif anchor in ("upper right",):
        x0 -= box_w; y0 -= box_h
    if box:
        ax.add_patch(Rectangle((x0 - 0.012, y0 - 0.008), box_w, box_h,
                               transform=ax.transAxes, facecolor=box_face,
                               edgecolor=box_edge, linewidth=0.5, zorder=36, clip_on=False))
    cy = y0 + box_h - swatch * 0.62
    if title:
        t = ax.text(x0 + 0.004, cy + swatch * 0.45, title, transform=ax.transAxes,
                    ha=align, va="center", fontsize=title_size, color=ink,
                    fontfamily="Carto Serif SC", zorder=38)
        cy -= row
    col_w = w_max * 0.62 + swatch * 1.5 + column_gap
    for i, item in enumerate(items):
        label, color = item[0], item[1]
        kind = item[2] if len(item) > 2 else "patch"
        custom_edge = item[3] if len(item) > 3 else None
        low_contrast = contrast_ratio(color, "#FCFBF7") < 1.28
        c = i % columns
        r = i // columns
        x = x0 + c * col_w
        y = cy - r * row
        if kind == "patch":
            edge = custom_edge if custom_edge is not None else (ink if low_contrast else "none")
            ax.add_patch(Rectangle((x, y - swatch / 2), swatch * 1.18, swatch,
                                   transform=ax.transAxes, facecolor=color,
                                   edgecolor=edge,
                                   linewidth=0.55 if low_contrast or custom_edge else 0.0, zorder=37))
        elif kind == "line":
            ax.add_line(Line2D([x, x + swatch * 1.3], [y, y], transform=ax.transAxes,
                               color=color, linewidth=1.6, zorder=37, solid_capstyle="round"))
        elif kind == "dot":
            edge = custom_edge or (ink if low_contrast else "#FFFFFF")
            ax.add_patch(Circle((x + swatch * 0.6, y), swatch * 0.32, transform=ax.transAxes,
                                facecolor=color, edgecolor=edge, linewidth=0.55, zorder=37))
        elif kind == "ring":
            ring_edge = custom_edge or (ink if low_contrast else color)
            ax.add_patch(Circle((x + swatch * 0.6, y), swatch * 0.34, transform=ax.transAxes,
                                facecolor="#FFFFFF", edgecolor=ring_edge, linewidth=1.1, zorder=37))
            ax.add_patch(Circle((x + swatch * 0.6, y), swatch * 0.13, transform=ax.transAxes,
                                facecolor="#B03A2E", edgecolor="none", zorder=38))
        elif kind == "triangle":
            ax.add_patch(Polygon([(x + swatch * 0.6, y + swatch * 0.45), (x, y - swatch * 0.3),
                                  (x + swatch * 1.2, y - swatch * 0.3)], closed=True,
                                 transform=ax.transAxes, facecolor=color, edgecolor=custom_edge or ink,
                                 linewidth=0.45, zorder=37))
        t = ax.text(x + swatch * 1.5, y, str(label), transform=ax.transAxes,
                    ha="left", va="center", fontsize=fontsize, color=ink,
                    zorder=38)
        halo(t, 2.0, "#FFFFFFD0")


# ------------------------------------------------------------------ annotation
def callout(
    ax,
    xy,
    text,
    xytext=None,
    fontsize: float = 7.0,
    color: str = "#1D1D1B",
    arrow_color: str = "#4A4A46",
    ha: str = "left",
    va: str = "center",
    weight: str = "normal",
    connection: str = "arc3,rad=0.0",
    lw: float = 0.55,
):
    xytext = xytext or xy
    ann = ax.annotate(
        text, xy=xy, xytext=xytext, fontsize=fontsize, color=color, ha=ha, va=va,
        fontweight=weight, zorder=45,
        arrowprops=dict(arrowstyle="-", color=arrow_color, lw=lw,
                        shrinkA=2, shrinkB=1.5, connectionstyle=connection),
    )
    halo(ann, 2.4)
    return ann


def connect(fig, ax_from, xy_from, ax_to, xy_to, style="--", color="#4A4A46", lw=0.6):
    con = ConnectionPatch(xyA=xy_from, coordsA=ax_from.transData,
                          xyB=xy_to, coordsB=ax_to.transData,
                          linestyle=style, color=color, linewidth=lw, zorder=6)
    fig.add_artist(con)
    return con
