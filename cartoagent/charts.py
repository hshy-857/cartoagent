"""Small analytical graphics used inside plates."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .palettes import BivariatePalette
from .theme import Theme


def bivariate_legend(
    ax,
    bv: BivariatePalette,
    loc=(0.03, 0.05),
    size=0.085,
    title: str = "",
    x_label: str = "",
    y_label: str = "",
    fontsize: float = 6.4,
    ink: str = "#1D1D1B",
):
    """3x3 matrix legend in axes coordinates."""
    x0, y0 = loc
    cw = size
    for a in range(3):          # rows: high -> low (top to bottom)
        for b in range(3):      # cols: low -> high
            ax.add_patch(Rectangle((x0 + b * cw, y0 + (2 - a) * cw), cw, cw,
                                   transform=ax.transAxes, facecolor=bv.color(a, b),
                                   edgecolor="#FFFFFF", linewidth=0.4, zorder=40))
    if title:
        ax.text(x0, y0 + 3 * cw + 0.012, title, transform=ax.transAxes,
                fontsize=fontsize + 0.6, color=ink, ha="left", va="bottom",
                fontfamily="Carto Serif SC", zorder=41)
    if x_label:
        ax.text(x0 + 1.5 * cw, y0 - 0.012, x_label, transform=ax.transAxes,
                fontsize=fontsize, color=ink, ha="center", va="top", zorder=41)
        ax.annotate("", xy=(x0 + 3 * cw, y0 - 0.006), xytext=(x0, y0 - 0.006),
                    xycoords=ax.transAxes, textcoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.5, mutation_scale=5), zorder=41)
    if y_label:
        ax.text(x0 - 0.012, y0 + 1.5 * cw, y_label, transform=ax.transAxes,
                fontsize=fontsize, color=ink, ha="right", va="center", rotation=90, zorder=41)
        ax.annotate("", xy=(x0 - 0.006, y0 + 3 * cw), xytext=(x0 - 0.006, y0),
                    xycoords=ax.transAxes, textcoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.5, mutation_scale=5), zorder=41)
    for i, lab in enumerate(bv.labels):
        ax.text(x0 - 0.008, y0 + (2 - i) * cw + cw / 2, lab, transform=ax.transAxes,
                fontsize=fontsize - 0.6, color=ink, ha="right", va="center", zorder=41)


def hist_inset(
    fig_or_ax,
    values,
    rect=(0.66, 0.06, 0.3, 0.2),
    color="#6E8B9E",
    bins=18,
    theme: Theme | None = None,
    label: str = "",
    fontsize: float = 5.6,
):
    """Histogram inset with a minimalist frame."""
    if hasattr(fig_or_ax, "inset_axes"):
        iax = fig_or_ax.inset_axes(rect)
    else:
        iax = fig_or_ax.add_axes(rect)
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    iax.hist(v, bins=bins, color=color, edgecolor="#FFFFFF", linewidth=0.3)
    iax.set_yticks([])
    iax.tick_params(labelsize=fontsize, length=1.6, width=0.4, pad=1.2, colors="#4A4A46")
    for s in iax.spines.values():
        s.set_linewidth(0.4); s.set_color("#B9B7AE")
    if label:
        iax.set_title(label, fontsize=fontsize, color="#4A4A46", pad=2)
    iax.set_facecolor("#FFFFFFE0")
    return iax


def palette_strip(ax, colors: Sequence[str], x=0.02, y=0.02, w=0.96, h=0.06,
                  labels: Sequence[str] | None = None, fontsize: float = 5.6):
    n = len(colors)
    cw = w / n
    for i, c in enumerate(colors):
        ax.add_patch(Rectangle((x + i * cw, y), cw, h, transform=ax.transAxes,
                               facecolor=c, edgecolor="none", zorder=40))
        if labels and i < len(labels):
            ax.text(x + i * cw + cw / 2, y - 0.008, labels[i], transform=ax.transAxes,
                    ha="center", va="top", fontsize=fontsize, color="#4A4A46", zorder=41)
