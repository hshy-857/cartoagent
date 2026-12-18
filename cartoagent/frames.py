"""Plate composition: a page-like canvas with header, panel grid, caption."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib import patheffects

from .theme import Theme, get_theme, PAPER, MM


@dataclass
class Panel:
    key: str
    ax: plt.Axes
    rect: tuple[float, float, float, float]  # x, y, w, h in figure fraction


class Plate:
    """A publication plate.

    The canvas is divided into a header block (kicker + title + deck),
    a map area, and a footer (caption + source).  Panels are placed with
    normalized rects inside the map area so compositions stay balanced when
    the paper size changes.
    """

    def __init__(
        self,
        paper: str = "double",
        width_mm: float | None = None,
        height_mm: float | None = None,
        theme: Theme | str = "journal",
        title: str = "",
        subtitle: str = "",
        kicker: str = "",
        caption: str = "",
        source: str = "",
        margin: float = 8.0,
        header: float = 20.0,
        footer: float = 14.0,
    ):
        self.theme = get_theme(theme) if isinstance(theme, str) else theme
        w_mm, h_mm = PAPER.get(paper, PAPER["double"])
        self.width_mm = width_mm or w_mm
        self.height_mm = height_mm or h_mm
        self.fig: Figure = plt.figure(figsize=(self.width_mm * MM, self.height_mm * MM))
        self.margin = margin
        self.header_h = header
        self.footer_h = footer
        self.title = title
        self.subtitle = subtitle
        self.kicker = kicker
        self.caption = caption
        self.source = source
        self.panels: dict[str, Panel] = {}
        # header height follows the actual stack of kicker/title/subtitle
        need = margin + 2.0
        if kicker:
            need += 4.8
        if title:
            need += 8.8
        if subtitle:
            need += 5.9
        need += 7.2
        self.header_h = max(header, need)
        self._draw_header_footer()

    # geometry ---------------------------------------------------------
    def _fr(self, x_mm, y_mm, w_mm, h_mm):
        return (x_mm / self.width_mm, y_mm / self.height_mm, w_mm / self.width_mm, h_mm / self.height_mm)

    @property
    def map_area(self):
        return (self.margin, self.footer_h, self.width_mm - 2 * self.margin,
                self.height_mm - self.header_h - self.footer_h)

    def rect_in_map(self, rect: Sequence[float]):
        """rect = (x, y, w, h) normalized in the map area, origin bottom-left."""
        mx, my, mw, mh = self.map_area
        x, y, w, h = rect
        return (mx + x * mw, my + y * mh, w * mw, h * mh)

    def panel(self, key: str, rect: Sequence[float], label: str | None = None, frame: bool = True) -> plt.Axes:
        x, y, w, h = self.rect_in_map(rect)
        ax = self.fig.add_axes(self._fr(x, y, w, h))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(frame)
            s.set_linewidth(self.theme.frame)
            s.set_color(self.theme.rule)
        ax.set_facecolor("none")
        self.panels[key] = Panel(key, ax, (x, y, w, h))
        if label:
            self.panel_label(ax, label)
        return ax

    def panel_label(self, ax: plt.Axes, label: str, loc: str = "upper left"):
        x, y, ha, va = {
            "upper left": (0.012, 0.985, "left", "top"),
            "upper right": (0.988, 0.985, "right", "top"),
            "lower left": (0.012, 0.015, "left", "bottom"),
        }[loc]
        t = ax.text(
            x, y, label, transform=ax.transAxes, ha=ha, va=va,
            fontsize=self.theme.panel_size, fontfamily=self.theme.serif(),
            color=self.theme.ink, zorder=40,
        )
        t.set_path_effects([patheffects.withStroke(linewidth=2.6, foreground="#FFFFFFCC")])
        return t

    # header / footer --------------------------------------------------
    def _draw_header_footer(self):
        t = self.theme
        left = self.margin / self.width_mm
        y_mm = self.margin + 1.6

        if self.kicker:
            y_mm += 3.4
            self.fig.text(left, 1 - y_mm / self.height_mm, self.kicker, ha="left", va="center",
                          fontsize=t.tiny_size + 0.5, color=t.accent,
                          fontfamily=t.sans(), fontweight="bold")
        if self.title:
            y_mm += 8.7
            self.fig.text(left, 1 - y_mm / self.height_mm, self.title, ha="left", va="baseline",
                          fontsize=t.title_size, color=t.ink, fontfamily=t.serif())
        if self.subtitle:
            y_mm += 6.2
            self.fig.text(left, 1 - y_mm / self.height_mm, self.subtitle, ha="left", va="baseline",
                          fontsize=t.subtitle_size, color=t.ink_soft, fontfamily=t.serif())
        rule_y = 1 - (self.header_h - 4.0) / self.height_mm
        self.fig.add_artist(plt.Line2D([left, 1 - left], [rule_y, rule_y],
                                       transform=self.fig.transFigure,
                                       color=t.rule, linewidth=t.hairline + 0.2))

        # footer: caption anchored below the map area, source at the bottom
        fy = (self.footer_h - 2.2) / self.height_mm
        if self.caption:
            caption = self.caption
            if "\n" not in caption:
                caption = _wrap_cjk(caption, 54)
            self.fig.text(left, fy, caption, ha="left", va="top",
                          fontsize=t.caption_size, color=t.ink_soft,
                          fontfamily=t.serif(), linespacing=1.45)
        if self.source:
            self.fig.text(left, 5.2 / self.height_mm, self.source, ha="left", va="bottom",
                          fontsize=t.tiny_size, color=t.ink_faint, fontfamily=t.sans())

    def neatline(self, offset: float = 3.2, double: bool = True):
        """Thin border around the full plate (drawn behind panels)."""
        t = self.theme
        for i, (o, lw) in enumerate([(offset, 0.4)] if not double else [(offset, 0.4), (offset + 1.1, 0.4)]):
            x = o / self.width_mm
            y = o / self.height_mm
            w = 1 - 2 * x
            h = 1 - 2 * y
            self.fig.add_artist(Rectangle((x, y), w, h, transform=self.fig.transFigure,
                                          fill=False, edgecolor=t.rule_faint, linewidth=lw, zorder=0))

    def credit(self, text: str, right: bool = True):
        x = 1 - self.margin / self.width_mm if right else self.margin / self.width_mm
        self.fig.text(x, 5.2 / self.height_mm, text, ha="right" if right else "left",
                      va="bottom", fontsize=self.theme.tiny_size,
                      color=self.theme.ink_faint, fontfamily=self.theme.sans())

    def save(self, path, dpi: int = 300, **kw):
        self.fig.savefig(path, dpi=dpi, **kw)
        return path

    def embed_qgis_map(self, key: str, rect: Sequence[float], image_path: str, label: str | None = None, frame: bool = False) -> plt.Axes:
        """Place a high-DPI PyQGIS rendered map panel into the plate with exact aspect preservation."""
        from PIL import Image
        im = Image.open(image_path)
        ax = self.panel(key, rect, label=label, frame=frame)
        ax.imshow(im, interpolation="lanczos", aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return ax


def _wrap_cjk(text: str, width: int = 54) -> str:
    """Wrap mixed CJK/Latin text by character count, keeping Latin words intact."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9:.,%/°–—-]*|\s+|.", text)
    lines, cur = [], ""
    for tok in tokens:
        if tok.isspace():
            if cur and not cur.endswith(" "):
                cur += " "
            continue
        if cur and len(cur) + len(tok) > width:
            lines.append(cur.rstrip())
            cur = ""
        cur += tok
    if cur.strip():
        lines.append(cur.rstrip())
    return "\n".join(lines)


def map_axes_style(ax: plt.Axes, theme: Theme, frame: bool = True, aspect: str = "equal"):
    ax.set_aspect(aspect, adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    if frame:
        for s in ax.spines.values():
            s.set_linewidth(theme.frame)
            s.set_color(theme.rule)
            s.set_visible(True)
