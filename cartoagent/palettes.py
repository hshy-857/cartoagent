"""Color system distilled from the reference collection.

Every palette is stored as an ordered list of hex colors plus a semantic
description and intended use.  Palettes are sampled by *class*, not by index,
so a 4-class palette can be resampled to 5 or 7 classes with equal perceptual
spacing where needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


def _hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))


def _rgb_to_hex(rgb: Sequence[float]) -> str:
    return "#" + "".join(f"{max(0, min(255, round(c * 255))):02X}" for c in rgb[:3])


def mix(c1: str, c2: str, t: float) -> str:
    """Linear RGB mix in sRGB space (good enough for map tints)."""
    a, b = _hex_to_rgb(c1), _hex_to_rgb(c2)
    return _rgb_to_hex([(1 - t) * x + t * y for x, y in zip(a, b)])


def lighten(color: str, amount: float) -> str:
    return mix(color, "#FFFFFF", amount)


def darken(color: str, amount: float) -> str:
    return mix(color, "#000000", amount)


def desaturate(color: str, amount: float) -> str:
    r, g, b = _hex_to_rgb(color)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return _rgb_to_hex([(1 - amount) * c + amount * gray for c in (r, g, b)])


def luminance(color: str) -> float:
    r, g, b = _hex_to_rgb(color)

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(c1: str, c2: str) -> float:
    l1, l2 = sorted((luminance(c1), luminance(c2)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def text_on(color: str) -> str:
    """Readable ink for a swatch."""
    return "#1D1D1B" if contrast_ratio(color, "#FFFFFF") < 2.2 else "#FFFFFF"


def interpolate(cols: Sequence[str], n: int) -> list[str]:
    """Resample a palette to *n* ordered classes with smooth interpolation."""
    if n == len(cols):
        return list(cols)
    src = np.linspace(0, 1, len(cols))
    dst = np.linspace(0, 1, n)
    rgb = np.array([_hex_to_rgb(c) for c in cols])
    out = []
    for t in dst:
        v = [np.interp(t, src, rgb[:, i]) for i in range(3)]
        out.append(_rgb_to_hex(v))
    return out


def ramp(cols: Sequence[str], n: int = 256):
    """Continuous matplotlib colormap from an ordered palette."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("carto_ramp", list(cols), N=n)


@dataclass(frozen=True)
class Palette:
    name: str
    colors: tuple[str, ...]
    kind: str = "sequential"          # sequential | diverging | categorical | terrain | bivariate
    use: str = ""
    source: str = "reference collection"
    extra: dict = field(default_factory=dict)

    def __getitem__(self, i):
        return self.colors[i]

    def __len__(self):
        return len(self.colors)

    def classes(self, n: int) -> list[str]:
        return interpolate(self.colors, n)

    def cmap(self, n: int = 256):
        return ramp(self.colors, n)


PALETTES: dict[str, Palette] = {}


def _register(name, colors, kind="sequential", use="", source="reference collection", **extra):
    PALETTES[name] = Palette(name, tuple(colors), kind, use, source, extra)


# ---------------------------------------------------------------- sequential
_register("verdant", ["#C7E8C0", "#A2D39D", "#2BA25E", "#006D2C"], use="single-variable choropleth, vegetation, suitability", source="四级绿阶 palette sheet #02")
_register("violet", ["#F0EAF8", "#D2C1EB", "#9B7CCC", "#5E3EA1"], use="cool sequential, density, intensity", source="四级紫阶 palette sheet #04")
_register("ocean", ["#EAF2F8", "#C2D8E8", "#74A3C4", "#2E6C96", "#173F5F"], use="water, precipitation, cold quantitative ramps")
_register("terracotta", ["#FBF0E4", "#F0D2B4", "#DCA06D", "#B96A3C", "#7E3B1F"], use="warm sequential, drought, heat, soil")
_register("sand", ["#FAF7EE", "#EFE6CF", "#DCC79B", "#BE9E68", "#8A6A3C"], use="neutral sequential, elevation tints, backgrounds")
_register("slate", ["#F2F4F5", "#D5DBDE", "#A7B3B9", "#6E7F88", "#3C4A52"], use="neutral greys for context layers")
_register("plum", ["#F7EDF3", "#E8C9DC", "#C98BB0", "#96517E", "#5E2C4E"], use="magenta sequential, land-surface anomalies")

# ---------------------------------------------------------------- diverging
_register("redblue", ["#E87C79", "#4A627A", "#F0D0D1", "#A7B2C8", "#F7F7F7"], kind="diverging", use="trend / anomaly with neutral midpoint", source="红蓝五色 palette sheet #03")
_register("rdbu", ["#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#F7F7F7", "#D1E5F0", "#92C5DE", "#4393C3", "#2166AC"], kind="diverging", use="classic red-blue diverging, softened")
_register("tealorange", ["#0B6E6E", "#5FA8A2", "#D9E8E4", "#F6E3C4", "#E0A458", "#A85C1E"], kind="diverging", use="color-blind-safe diverging alternative")

# ---------------------------------------------------------------- terrain
_register("hypsometric", ["#2F6B4F", "#5E8F5C", "#96B26F", "#C9CE8E", "#E4D7A4", "#DDB983", "#C99465", "#A9714F", "#8A5A45", "#EFEAE3"], kind="terrain", use="elevation tints, atlas terrain")
_register("hypsometric_arid", ["#3E6B57", "#7C9A63", "#B3B97C", "#D9CE9A", "#E8D3A4", "#DDB27E", "#C98A5C", "#A9633F", "#E9E3D8"], kind="terrain", use="arid mountain belts")

# ---------------------------------------------------------------- categorical
_register("landcover", ["#F5E9A8", "#BFE3E0", "#2E7D4F", "#8FBF6A", "#D9C56A", "#2F6FA8", "#C0504D", "#D9A7A0", "#9C8AC4"], kind="categorical", use="land cover / land use", source="land-use panel, locator figure")
_register("qualitative", ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2", "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"], kind="categorical", use="generic categories (muted tableau)")
_register("urban", ["#D8D3C8", "#B9B3A5", "#8E8778", "#6A6355", "#3F3A31"], kind="categorical", use="figure-ground building tints")

# ---------------------------------------------------------------- deep learning architecture (ISPRS JPRS 2025)
_register("dl_accents", ["#2B6CB0", "#277953", "#C26428", "#6345A8", "#B83B4A", "#B7811E", "#5A6875"], kind="categorical", use="semantic module accents (encoder, physics/geom, fusion/decoder, attention, loss, gate, frozen)", source="ISPRS JPRS 2025 30-figure DL architecture collection")
_register("dl_pastels", ["#EDF4FA", "#EDF7F1", "#FDF3EB", "#F4F0FA", "#FCEFF1", "#FEF8E7", "#F3F5F7"], kind="categorical", use="low-saturation pastel functional module zones paired with dl_accents", source="ISPRS JPRS 2025 30-figure DL architecture collection")
_register("dl_attention", ["#F5F8FC", "#CFE1F2", "#7FB0D8", "#3B7BB5", "#C96A5B", "#A8332A"], kind="sequential", use="2D attention/affinity matrix and feature activation heatmaps", source="ISPRS JPRS 2025 30-figure DL architecture collection")


class BivariatePalette:
    """3x3 bivariate matrix; rows = variable A (high->low), cols = B (low->high)."""

    def __init__(self, name: str, rows: Sequence[Sequence[str]], labels=("High", "Mid", "Low"), source=""):
        self.name = name
        self.rows = [tuple(r) for r in rows]
        self.labels = labels
        self.source = source

    def color(self, a: int, b: int) -> str:
        """a: 0=high..2=low ; b: 0=low..2=high"""
        return self.rows[a][b]

    def flat(self) -> list[str]:
        return [c for r in self.rows for c in r]


_BIVARIATE = {
    "risk_resilience": BivariatePalette(
        "risk_resilience",
        [
            ["#C85A59", "#985356", "#574249"],
            ["#E4ACAD", "#AD9EA5", "#62808B"],
            ["#E8E8E8", "#B0D5DE", "#65ACBE"],
        ],
        labels=("高风险", "中风险", "低风险"),
        source="红蓝九宫格 palette sheet #05",
    ),
    "density_green": BivariatePalette(
        "density_green",
        [
            ["#B34A44", "#9C6A62", "#5E7F6A"],
            ["#D89C8B", "#C3B7A4", "#8FAE97"],
            ["#F0E6D8", "#CDE0D2", "#9BC7AC"],
        ],
        labels=("高密度", "中密度", "低密度"),
        source="cartoagent bivariate system (warm density x cool green)",
    ),
}


def palette(name: str) -> Palette:
    if name not in PALETTES:
        raise KeyError(f"unknown palette {name!r}; available: {', '.join(sorted(PALETTES))}")
    return PALETTES[name]


def bivariate(name: str = "risk_resilience") -> BivariatePalette:
    return _BIVARIATE[name]


def register_palette(name: str, colors: Iterable[str], kind: str = "sequential", use: str = "") -> Palette:
    _register(name, list(colors), kind=kind, use=use, source="user defined")
    return PALETTES[name]
