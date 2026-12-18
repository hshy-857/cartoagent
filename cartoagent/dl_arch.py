"""Publication-grade Deep Learning Network Architecture rendering engine (`cartoagent.dl_arch`).

Distilled from 30 reference figures in *ISPRS Journal of Photogrammetry and Remote Sensing* (2025).
Provides:
  1. `DLCanvas`: millimeter-calibrated drawing context on `Plate` panels with automatic element tracking.
  2. 2.5D/3D neural & tensor primitives: isometric multi-channel cuboids, Rubik's 3D voxel cubes,
     encoder/decoder pyramid frustums, skewed linear operators, 1D segmented token strips,
     2D attention/affinity heatmap matrices, 4-direction Mamba cross-scan grids.
  3. Standardized mathematical operator nodes (`⊕`, `⊗`, `⊖`, `C`, `S`, `σ`), pure-vector status badges
     (Snowflake = Frozen, Flame = Trainable), loss supervision flags, and stage chevron banners.
  4. Domain remote-sensing / 3D data visual thumbnails (RGB aerial patch, shaded DEM, SAR speckle,
     segmentation mask, attention saliency heatmap, RAPS frequency spectrum, 3D point cloud + KNN,
     Gaussian distribution alignment, contrastive radial embedding).
  5. Macro-to-micro dashed zoom-in projection cones, rounded-corner orthogonal wire/skip-connection
     routing, standardized *ISPRS*-style Neural Legend bar, and declarative JSON spec rendering.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.path import Path as MplPath
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
    Wedge,
)
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from .figma_bridge import sanitize_svg_for_figma
from .frames import Plate
from .palettes import contrast_ratio, darken, lighten, mix, palette
from .theme import Theme, apply_theme, get_theme


_ROOT = Path(__file__).resolve().parents[1]
MIN_FONT_PT = 5.35


def _fs(pt: float) -> float:
    """Enforce publication typography floor (>= 5.35 pt, safely above 5.2 pt audit threshold)."""
    return max(MIN_FONT_PT, float(pt))


def _mt(s: str) -> str:
    """Normalize common LaTeX shorthands unsupported by Matplotlib's built-in mathtext parser."""
    if "$" not in str(s):
        return str(s)
    out = str(s)
    out = out.replace(r"\le ", r"\leq ").replace(r"\ge ", r"\geq ")
    out = out.replace(r"\le$", r"\leq$").replace(r"\ge$", r"\geq$")
    out = out.replace(r"\parallel", r"\|")
    return out


def _visual_width_mm(text: str, fontsize_pt: float) -> float:
    """Approximate rendered string width in mm for mixed CJK / Latin / LaTeX strings."""
    s = str(text).replace("$", "")
    # Strip common LaTeX commands to estimate glyph count accurately
    for cmd in (
        r"\mathcal", r"\mathbb", r"\mathrm", r"\mathbf", r"\hat", r"\tilde",
        r"\Sigma", r"\mu", r"\sigma", r"\theta", r"\varphi", r"\times",
        r"\oplus", r"\otimes", r"\in", r"\le", r"\ge", r"\cdot", r"\dots",
        "{", "}", "_", "^",
    ):
        s = s.replace(cmd, "X" if cmd.startswith("\\") and len(cmd) > 3 else "")
    units = sum(1.75 if ord(ch) > 127 else 0.95 for ch in s)
    pt_to_mm = 25.4 / 72.0
    return units * fontsize_pt * pt_to_mm * 0.62


@dataclass(frozen=True)
class ZoneStyle:
    name: str
    fill: str
    header_fill: str
    accent: str
    deep: str
    card_fill: str = "#FFFFFF"


DL_ZONES: dict[str, ZoneStyle] = {
    "encoder": ZoneStyle("encoder", "#EDF4FA", "#D7E7F5", "#2B6CB0", "#1E4E8C"),
    "physics": ZoneStyle("physics", "#EDF7F1", "#D5EDE0", "#277953", "#1B573B"),
    "fusion": ZoneStyle("fusion", "#FDF3EB", "#F9E2CE", "#C26428", "#8F4619"),
    "decoder": ZoneStyle("decoder", "#FDF3EB", "#F9E2CE", "#C26428", "#8F4619"),
    "attention": ZoneStyle("attention", "#F4F0FA", "#E5DBF5", "#6345A8", "#462F7A"),
    "loss": ZoneStyle("loss", "#FCEFF1", "#F7D8DD", "#B83B4A", "#822733"),
    "gate": ZoneStyle("gate", "#FEF8E7", "#FBECC2", "#B7811E", "#805912"),
    "frozen": ZoneStyle("frozen", "#F2F5F8", "#E1E7EE", "#526273", "#374350"),
    "neutral": ZoneStyle("neutral", "#F7F5EF", "#EAE5D9", "#5C5850", "#3D3A34"),
}


WIRE_STYLES: dict[str, dict[str, Any]] = {
    "flow": {"color": "#2B2B28", "lw": 0.82, "ls": "-", "ms": 6.4},
    "skip": {"color": "#B83B4A", "lw": 0.78, "ls": "-", "ms": 6.0},
    "aux": {"color": "#2B6CB0", "lw": 0.74, "ls": "-", "ms": 5.8},
    "loss": {"color": "#B83B4A", "lw": 0.70, "ls": (0, (3.2, 2.0)), "ms": 5.6},
    "inference": {"color": "#277953", "lw": 0.74, "ls": (0, (3.6, 2.0)), "ms": 5.8},
    "shared": {"color": "#526273", "lw": 0.70, "ls": (0, (2.6, 1.8)), "ms": 5.6},
}


OPERATOR_GLYPHS: dict[str, tuple[str, str, str]] = {
    # op_key: (display_symbol, default_accent, default_legend_label)
    "add": ("+", "#2B6CB0", "逐元素相加 (Add)"),
    "mul": ("×", "#C26428", "逐元素/矩阵乘 (Mul)"),
    "sub": ("−", "#B83B4A", "特征差分 (Diff)"),
    "concat": ("C", "#277953", "通道拼接 (Concat)"),
    "softmax": ("S", "#6345A8", "Softmax / 门控"),
    "sigmoid": ("σ", "#B7811E", "Sigmoid 激活"),
    "norm": ("LN", "#526273", "层归一化 (LN)"),
}


@dataclass
class DLMeta:
    """Telemetry tracked on `plate._dl_meta` for deterministic `audit_dl_plate` verification."""
    canvas_size: tuple[float, float] = (164.0, 108.0)
    zones: list[dict[str, Any]] = field(default_factory=list)
    primitives: list[dict[str, Any]] = field(default_factory=list)
    operators: list[str] = field(default_factory=list)
    badges: list[str] = field(default_factory=list)
    thumbnails: list[str] = field(default_factory=list)
    wires: list[dict[str, Any]] = field(default_factory=list)
    dim_annotations: list[str] = field(default_factory=list)
    zoom_callouts: int = 0
    has_legend: bool = False
    card_line_counts: list[tuple[str, int]] = field(default_factory=list)


def make_dl_plate(
    *,
    title: str,
    subtitle: str = "",
    kicker: str = "DEEP LEARNING ARCHITECTURE · ISPRS EDITION",
    caption: str = "",
    source: str = "",
    width_mm: float = 180.0,
    canvas_h_mm: float = 108.0,
    margin_mm: float = 8.0,
    theme: Theme | str = "atlas",
) -> tuple[Plate, "DLCanvas"]:
    """Create a publication `Plate` + `DLCanvas` whose inner drawing height is guaranteed to equal `canvas_h_mm`."""
    from .frames import _wrap_cjk

    t = apply_theme(get_theme(theme) if isinstance(theme, str) else theme)
    # Compute exact header height matching Plate.__init__
    header_need = margin_mm + 2.0 + (4.8 if kicker else 0.0) + (8.8 if title else 0.0) + (5.9 if subtitle else 0.0) + 7.2
    header_h = max(30.0, header_need)

    # Compute exact footer height from wrapped caption lines so caption never touches source
    if caption:
        wrapped = caption if "\n" in caption else _wrap_cjk(caption, 54)
        n_lines = wrapped.count("\n") + 1
    else:
        n_lines = 0
    footer_h = max(18.5, 10.2 + n_lines * 4.3)
    total_h_mm = header_h + canvas_h_mm + footer_h

    plate = Plate(
        paper="double",
        width_mm=width_mm,
        height_mm=total_h_mm,
        theme=t,
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        caption=caption,
        source=source,
        margin=margin_mm,
        header=header_h,
        footer=footer_h,
    )
    cv = DLCanvas.on_plate(plate, "main", [0.0, 0.0, 1.0, 1.0], frame=False)
    cv.meta.canvas_size = (cv.w, cv.h)
    return plate, cv


# ---------------------------------------------------------------------- pure-vector micro-icons
def draw_snowflake_icon(ax: plt.Axes, cx: float, cy: float, r: float = 1.45, color: str = "#1F669E", lw: float = 0.68, zorder: int = 22):
    """Draw a crisp 6-arm crystalline vector snowflake (Frozen status) in data coordinates."""
    for k in range(6):
        ang = math.radians(k * 60.0 + 30.0)
        x1 = cx + r * math.cos(ang)
        y1 = cy + r * math.sin(ang)
        ax.add_line(Line2D([cx, x1], [cy, y1], color=color, lw=lw, solid_capstyle="round", zorder=zorder))
        # V-ticks near outer tip
        bx = cx + 0.58 * r * math.cos(ang)
        by = cy + 0.58 * r * math.sin(ang)
        for delta in (-38.0, 38.0):
            a2 = ang + math.radians(delta)
            tx = bx + 0.36 * r * math.cos(a2)
            ty = by + 0.36 * r * math.sin(a2)
            ax.add_line(Line2D([bx, tx], [by, ty], color=color, lw=lw * 0.85, solid_capstyle="round", zorder=zorder))
    ax.add_patch(Circle((cx, cy), r * 0.18, facecolor="#FFFFFF", edgecolor=color, linewidth=lw * 0.8, zorder=zorder + 1))


def draw_flame_icon(ax: plt.Axes, cx: float, cy: float, r: float = 1.50, color: str = "#C84B31", core: str = "#F4A93B", zorder: int = 22):
    """Draw a crisp two-tone vector flame (Trainable status) in data coordinates."""
    outer = [
        (cx, cy + r * 1.05),
        (cx + r * 0.52, cy + r * 0.42),
        (cx + r * 0.78, cy - r * 0.12),
        (cx + r * 0.62, cy - r * 0.72),
        (cx + r * 0.18, cy - r * 0.98),
        (cx - r * 0.24, cy - r * 0.95),
        (cx - r * 0.68, cy - r * 0.62),
        (cx - r * 0.74, cy - r * 0.04),
        (cx - r * 0.34, cy + r * 0.46),
        (cx - r * 0.16, cy + r * 0.18),
    ]
    inner = [
        (cx + r * 0.04, cy + r * 0.36),
        (cx + r * 0.34, cy - r * 0.15),
        (cx + r * 0.24, cy - r * 0.66),
        (cx - r * 0.04, cy - r * 0.82),
        (cx - r * 0.32, cy - r * 0.56),
        (cx - r * 0.28, cy - r * 0.10),
    ]
    ax.add_patch(Polygon(outer, closed=True, facecolor=color, edgecolor=darken(color, 0.22), linewidth=0.42, zorder=zorder))
    ax.add_patch(Polygon(inner, closed=True, facecolor=core, edgecolor="none", zorder=zorder + 1))


# ---------------------------------------------------------------------- synthetic & real thumbnail generators
def _load_or_make_thumbnail(kind: str, seed: int = 42, size: int = 96) -> np.ndarray:
    """Return an (H, W, 3) float32 RGB image in [0, 1] for domain remote-sensing / 3D thumbnails."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    if kind == "rs_rgb":
        whu = _ROOT / "examples" / "samples" / "dl_specs" / "sample_rs_rgb.png"
        if whu.exists():
            im = Image.open(whu).convert("RGB")
            w0, h0 = im.size
            crop_s = min(w0, h0) // 2
            ox = int((seed * 53) % max(1, w0 - crop_s))
            oy = int((seed * 97) % max(1, h0 - crop_s))
            im = im.crop((ox, oy, ox + crop_s, oy + crop_s)).resize((size, size), Image.Resampling.LANCZOS)
            return np.asarray(im, dtype=np.float32) / 255.0
        # Fallback structured parcel + building RGB synthesis
        img = np.zeros((size, size, 3), dtype=np.float32)
        img[:] = (0.34, 0.49, 0.33)
        road = (np.abs(xx - 0.46 * yy - 0.28) < 0.045) | (np.abs(yy - 0.62) < 0.04)
        img[road] = (0.72, 0.72, 0.70)
        for bx, by, bw, bh, col in [
            (0.10, 0.14, 0.20, 0.15, (0.78, 0.44, 0.32)),
            (0.56, 0.18, 0.24, 0.16, (0.84, 0.83, 0.80)),
            (0.16, 0.72, 0.22, 0.16, (0.62, 0.67, 0.74)),
            (0.58, 0.74, 0.25, 0.15, (0.80, 0.56, 0.38)),
        ]:
            m = (xx >= bx) & (xx <= bx + bw) & (yy >= by) & (yy <= by + bh)
            img[m] = col
        return np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1).astype(np.float32)

    if kind == "dem_relief":
        dem_p = _ROOT / "examples" / "samples" / "gis_relief" / "dem_hengduan_sample.tif"
        if dem_p.exists():
            im = Image.open(dem_p)
            arr = np.asarray(im, dtype=np.float32)
            s = min(arr.shape) // 2
            z = arr[120 : 120 + s, 180 : 180 + s]
            z = np.asarray(Image.fromarray(z).resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
        else:
            z = (
                0.55 * np.sin(3.4 * np.pi * xx) * np.cos(2.6 * np.pi * yy)
                + 0.35 * np.cos(6.0 * np.pi * (xx + 0.6 * yy))
                + 0.25 * np.exp(-((xx - 0.62) ** 2 + (yy - 0.38) ** 2) / 0.06)
            )
        gy, gx = np.gradient(z)
        slope = np.pi / 2.0 - np.arctan(3.0 * np.hypot(gx, gy) / (np.ptp(z) / 18.0 + 1e-5))
        aspect = np.arctan2(-gx, gy)
        hs = np.sin(np.deg2rad(42)) * np.sin(slope) + np.cos(np.deg2rad(42)) * np.cos(slope) * np.cos(np.deg2rad(315) - aspect)
        hs = np.clip((hs + 1.0) / 2.0, 0.0, 1.0)
        zn = (z - z.min()) / (np.ptp(z) + 1e-6)
        cmap = palette("hypsometric").cmap()
        rgb = cmap(zn)[..., :3]
        return np.clip(rgb * (0.56 + 0.72 * hs[..., None]), 0.0, 1.0).astype(np.float32)

    if kind == "sar_speckle":
        base = _load_or_make_thumbnail("rs_rgb", seed=seed, size=size)
        gray = 0.299 * base[..., 0] + 0.587 * base[..., 1] + 0.114 * base[..., 2]
        gy, gx = np.gradient(gray)
        edges = np.clip(np.hypot(gx, gy) * 3.8, 0.0, 1.0)
        speckle = rng.gamma(shape=3.2, scale=1.0 / 3.2, size=(size, size))
        sar = np.clip((0.35 + 0.55 * gray + 0.45 * edges) * speckle, 0.0, 1.0)
        return np.stack([sar * 0.94, sar * 0.97, sar], axis=-1).astype(np.float32)

    if kind == "seg_mask":
        # Clean crisp building / parcel semantic segmentation output mask
        mask = np.full((size, size, 3), (0.11, 0.19, 0.31), dtype=np.float32)
        veg = np.sin(3.0 * np.pi * xx) * np.cos(2.4 * np.pi * yy) > 0.12
        mask[veg] = (0.24, 0.58, 0.44)
        road = (np.abs(xx - 0.38 * yy - 0.32) < 0.05) | (np.abs(yy - 0.56) < 0.042)
        mask[road] = (0.86, 0.88, 0.90)
        rects = [
            (0.10, 0.12, 0.19, 0.15), (0.35, 0.14, 0.16, 0.14), (0.64, 0.16, 0.22, 0.16),
            (0.12, 0.68, 0.22, 0.17), (0.44, 0.70, 0.18, 0.16), (0.70, 0.68, 0.19, 0.19),
            (0.66, 0.38, 0.18, 0.12),
        ]
        for bx, by, bw, bh in rects:
            m = (xx >= bx) & (xx <= bx + bw) & (yy >= by) & (yy <= by + bh)
            mask[m] = (0.91, 0.42, 0.31)
        return mask

    if kind == "heatmap":
        sal = (
            0.90 * np.exp(-((xx - 0.30) ** 2 + (yy - 0.32) ** 2) / 0.035)
            + 0.82 * np.exp(-((xx - 0.72) ** 2 + (yy - 0.68) ** 2) / 0.042)
            + 0.55 * np.exp(-((xx - 0.68) ** 2 + (yy - 0.26) ** 2) / 0.025)
            + 0.35 * np.exp(-((xx - 0.24) ** 2 + (yy - 0.75) ** 2) / 0.030)
        )
        sal = (sal - sal.min()) / (np.ptp(sal) + 1e-6)
        cmap = palette("dl_attention").cmap()
        return cmap(sal)[..., :3].astype(np.float32)

    if kind == "spectrum_raps":
        r = np.hypot(xx - 0.5, yy - 0.5) * 2.0
        ang = np.arctan2(yy - 0.5, xx - 0.5)
        spec = np.exp(-2.4 * r) * (0.72 + 0.28 * np.cos(4.0 * ang)) + 0.12 * np.cos(18.0 * r) ** 2 * np.exp(-1.5 * r)
        spec = (spec - spec.min()) / (np.ptp(spec) + 1e-6)
        cmap = palette("ocean").cmap()
        rgb = cmap(1.0 - 0.85 * spec)[..., :3].copy()
        # Add subtle concentric RAPS ring ticks
        for rad in (0.28, 0.56, 0.84):
            ring = np.abs(r - rad) < 0.018
            rgb[ring] = (0.96, 0.72, 0.32)
        return rgb.astype(np.float32)

    # Default clean latent grid
    sal = 0.5 + 0.5 * np.sin(5 * np.pi * xx) * np.cos(5 * np.pi * yy)
    return palette("dl_attention").cmap()(sal)[..., :3].astype(np.float32)


# ---------------------------------------------------------------------- main DLCanvas class
class DLCanvas:
    """Millimeter-calibrated Deep Learning Architecture drawing canvas."""

    def __init__(self, plate: Plate, ax: plt.Axes, width_mm: float, height_mm: float):
        self.plate = plate
        self.ax = ax
        self.w = float(width_mm)
        self.h = float(height_mm)
        self.theme: Theme = plate.theme
        ax.set_xlim(0.0, self.w)
        ax.set_ylim(0.0, self.h)
        ax.set_aspect("equal")
        ax.axis("off")
        if not hasattr(plate, "_dl_meta"):
            plate._dl_meta = DLMeta(canvas_size=(self.w, self.h))  # type: ignore[attr-defined]
        self.meta: DLMeta = plate._dl_meta  # type: ignore[attr-defined]
        self.meta.canvas_size = (self.w, self.h)

    @classmethod
    def on_plate(
        cls,
        plate: Plate,
        key: str = "main",
        rect: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
        frame: bool = False,
    ) -> "DLCanvas":
        _, _, mw, mh = plate.rect_in_map(rect)
        ax = plate.panel(key, rect, frame=frame)
        return cls(plate, ax, mw, mh)

    # -------------------------------------------------- zones & macro-micro projections
    def zone(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str = "",
        subtitle: str = "",
        style: str = "encoder",
        dashed: bool = False,
        radius: float = 2.4,
        header_h: float = 6.2,
        pill_header: bool = False,
        status: str | None = None,
        zorder: int = 1,
    ) -> ZoneStyle:
        """Draw a semantic pastel functional container zone with top header band or pill title."""
        zs = DL_ZONES.get(style, DL_ZONES["encoder"])
        ls = (0, (4.0, 2.2)) if dashed else "-"
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=zs.fill,
                edgecolor=zs.accent,
                linewidth=0.65,
                linestyle=ls,
                zorder=zorder,
            )
        )
        if title:
            if pill_header:
                pw = min(w - 4.0, _visual_width_mm(title, 6.4) + 5.6)
                ph = 5.0
                self.ax.add_patch(
                    FancyBboxPatch(
                        (x + 2.0, y + h - ph / 2.0 - 0.4), pw, ph,
                        boxstyle="round,pad=0,rounding_size=1.6",
                        facecolor=zs.accent,
                        edgecolor="#FFFFFF",
                        linewidth=0.5,
                        zorder=zorder + 3,
                    )
                )
                self.ax.text(
                    x + 2.0 + pw / 2.0, y + h - 0.4, title,
                    fontsize=_fs(6.2), fontweight="bold", color="#FFFFFF",
                    ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 4,
                )
            else:
                # Top tinted header band properly anchored at top of zone!
                hh = min(header_h, h * 0.35)
                self.ax.add_patch(
                    FancyBboxPatch(
                        (x + 0.9, y + h - hh - 0.8), w - 1.8, hh,
                        boxstyle=f"round,pad=0,rounding_size={max(1.0, radius - 0.8)}",
                        facecolor=zs.header_fill,
                        edgecolor="none",
                        zorder=zorder + 1,
                    )
                )
                tx = x + 3.0
                if status in ("frozen", "trainable"):
                    self.status_badge(x + 3.6, y + h - hh / 2.0 - 0.8, kind=status, r=1.55, label="", zorder=zorder + 3)
                    tx = x + 6.4
                self.ax.text(
                    tx, y + h - hh / 2.0 - 0.8, title,
                    fontsize=_fs(6.7), fontweight="bold", color=zs.deep,
                    ha="left", va="center", fontfamily=self.theme.sans(), zorder=zorder + 3,
                )
                if subtitle:
                    self.ax.text(
                        x + w - 2.8, y + h - hh / 2.0 - 0.8, subtitle,
                        fontsize=_fs(5.4), color=zs.accent,
                        ha="right", va="center", fontfamily=self.theme.sans(), zorder=zorder + 3,
                    )
        self.meta.zones.append({"title": title, "style": style, "rect": (x, y, w, h)})
        return zs

    def zoom_projection(
        self,
        src_rect: tuple[float, float, float, float],
        dst_rect: tuple[float, float, float, float],
        color: str = "#6345A8",
        direction: str = "down",
        highlight_src: bool = True,
        zorder: int = 2,
    ):
        """Draw macro-to-micro dashed zoom-in selection box and translucent projection cone."""
        sx, sy, sw, sh = src_rect
        dx, dy, dw, dh = dst_rect
        if highlight_src:
            self.ax.add_patch(
                FancyBboxPatch(
                    (sx, sy), sw, sh,
                    boxstyle="round,pad=0,rounding_size=1.4",
                    facecolor="none",
                    edgecolor=color,
                    linewidth=0.85,
                    linestyle=(0, (2.8, 1.8)),
                    zorder=zorder + 12,
                )
            )
        if direction == "down":
            p_src_l, p_src_r = (sx, sy), (sx + sw, sy)
            p_dst_l, p_dst_r = (dx, dy + dh), (dx + dw, dy + dh)
        elif direction == "up":
            p_src_l, p_src_r = (sx, sy + sh), (sx + sw, sy + sh)
            p_dst_l, p_dst_r = (dx, dy), (dx + dw, dy)
        elif direction == "right":
            p_src_l, p_src_r = (sx + sw, sy + sh), (sx + sw, sy)
            p_dst_l, p_dst_r = (dx, dy + dh), (dx, dy)
        else:
            p_src_l, p_src_r = (sx, sy + sh), (sx, sy)
            p_dst_l, p_dst_r = (dx + dw, dy + dh), (dx + dw, dy)

        cone = Polygon(
            [p_src_l, p_src_r, p_dst_r, p_dst_l],
            closed=True,
            facecolor=lighten(color, 0.84),
            edgecolor="none",
            alpha=0.36,
            zorder=zorder,
        )
        self.ax.add_patch(cone)
        for a, b in ((p_src_l, p_dst_l), (p_src_r, p_dst_r)):
            self.ax.add_line(
                Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=0.62, ls=(0, (3.0, 2.0)), alpha=0.82, zorder=zorder + 1)
            )
        self.meta.zoom_callouts += 1

    def stage_chevrons(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        stages: Sequence[tuple[str, str]],
        tip_mm: float = 2.8,
        gap_mm: float = 1.2,
        fontsize: float = 6.0,
        zorder: int = 8,
    ):
        """Draw a multi-stage interlocking chevron banner (`stages` = list of `(label, style_or_hex)`)."""
        n = len(stages)
        if n == 0:
            return
        seg_w = (w - (n - 1) * gap_mm) / n
        for i, (label, col_key) in enumerate(stages):
            c = DL_ZONES[col_key].accent if col_key in DL_ZONES else col_key
            fill = lighten(c, 0.84)
            x0 = x + i * (seg_w + gap_mm)
            x1 = x0 + seg_w
            ym = y + h / 2.0
            pts = [(x0, y + h)]
            if i < n - 1:
                pts.extend([(x1 - tip_mm, y + h), (x1, ym), (x1 - tip_mm, y)])
            else:
                pts.extend([(x1, y + h), (x1, y)])
            pts.append((x0, y))
            if i > 0:
                pts.append((x0 + tip_mm, ym))
            self.ax.add_patch(
                Polygon(pts, closed=True, facecolor=fill, edgecolor=c, linewidth=0.62, zorder=zorder)
            )
            cx = (x0 + x1) / 2.0 + (tip_mm * 0.22 if i > 0 and i == n - 1 else (0.0 if i > 0 else -tip_mm * 0.22))
            self.ax.text(
                cx, ym, label,
                fontsize=_fs(fontsize), fontweight="bold", color=darken(c, 0.22),
                ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 1,
            )
        self.meta.primitives.append({"kind": "stage_chevrons", "count": n})

    # -------------------------------------------------- 2.5D & 3D tensor primitives
    def cuboid(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        depth: float = 2.8,
        angle_deg: float = 34.0,
        color: str = "#3B82C4",
        slices: int = 3,
        label: str = "",
        dim: str = "",
        dim_pos: str = "bottom",
        fontsize: float = 5.8,
        zorder: int = 10,
    ) -> tuple[float, float, float, float]:
        """Draw a 3-face shaded 2.5D isometric multi-channel feature cuboid.

        Returns visual bounding box `(x, y, total_w, total_h)` including isometric depth projection.
        """
        rad = math.radians(angle_deg)
        dx = depth * math.cos(rad)
        dy = depth * math.sin(rad)

        c_front = lighten(color, 0.22)
        c_top = lighten(color, 0.46)
        c_side = darken(color, 0.16)
        c_edge = darken(color, 0.36)

        front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        top = [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)]
        side = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]

        self.ax.add_patch(Polygon(front, closed=True, facecolor=c_front, edgecolor=c_edge, linewidth=0.55, zorder=zorder))
        self.ax.add_patch(Polygon(top, closed=True, facecolor=c_top, edgecolor=c_edge, linewidth=0.55, zorder=zorder))
        self.ax.add_patch(Polygon(side, closed=True, facecolor=c_side, edgecolor=c_edge, linewidth=0.55, zorder=zorder))

        # Internal channel slice lines along width (front + top)
        if slices >= 2 and w >= 2.8:
            for k in range(1, slices):
                fx = x + w * (k / slices)
                self.ax.add_line(Line2D([fx, fx], [y + 0.15, y + h - 0.15], color="#FFFFFF", lw=0.35, alpha=0.72, zorder=zorder + 1))
                self.ax.add_line(Line2D([fx, fx + dx], [y + h, y + h + dy], color="#FFFFFF", lw=0.35, alpha=0.72, zorder=zorder + 1))

        if label:
            t = self.ax.text(
                x + w / 2.0, y + h / 2.0, label,
                fontsize=_fs(fontsize), fontweight="bold", color="#1D1D1B",
                ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 3,
            )
            t.set_path_effects([patheffects.withStroke(linewidth=1.8, foreground="#FFFFFFD8")])

        if dim:
            self.meta.dim_annotations.append(dim)
            if dim_pos == "top":
                tx, ty, va = x + (w + dx) / 2.0, y + h + dy + 1.0, "bottom"
            else:
                tx, ty, va = x + w / 2.0, y - 1.0, "top"
            td = self.ax.text(
                tx, ty, dim,
                fontsize=_fs(5.4), color=self.theme.ink_soft,
                ha="center", va=va, fontfamily=self.theme.sans(), zorder=zorder + 3,
            )
            td.set_path_effects([patheffects.withStroke(linewidth=1.6, foreground="#FFFFFFCC")])

        self.meta.primitives.append({"kind": "cuboid", "rect": (x, y, w + dx, h + dy), "dim": dim})
        return (x, y, w + dx, h + dy)

    def voxel_cube(
        self,
        x: float,
        y: float,
        size: float = 9.0,
        n: int = 3,
        palette_name: str = "dl_attention",
        label: str = "",
        dim: str = "",
        zorder: int = 10,
    ) -> tuple[float, float, float, float]:
        """Draw a 3D Rubik's-style isometric voxel tensor cube (n x n x n)."""
        cols = palette(palette_name).classes(max(5, n * 2))
        cell = size / n
        angle = math.radians(33.0)
        ux = cell * 0.52 * math.cos(angle)
        uy = cell * 0.52 * math.sin(angle)
        c_edge = "#2C3540"

        # Painter's algorithm back-to-front: depth k (back->front: n-1..0), row j (0..n-1), col i (0..n-1)
        for k in range(n - 1, -1, -1):
            for j in range(n):
                for i in range(n):
                    # Only render exterior visible shell sub-voxels
                    if i < n - 1 and j < n - 1 and k > 0:
                        continue
                    bx = x + i * cell + k * ux
                    by = y + j * cell + k * uy
                    base_c = cols[(i + j + (n - 1 - k)) % len(cols)]
                    if k == 0:
                        self.ax.add_patch(
                            Polygon(
                                [(bx, by), (bx + cell, by), (bx + cell, by + cell), (bx, by + cell)],
                                closed=True, facecolor=lighten(base_c, 0.14), edgecolor=c_edge, linewidth=0.38, zorder=zorder + (n - k),
                            )
                        )
                    if j == n - 1:
                        self.ax.add_patch(
                            Polygon(
                                [(bx, by + cell), (bx + cell, by + cell), (bx + cell + ux, by + cell + uy), (bx + ux, by + cell + uy)],
                                closed=True, facecolor=lighten(base_c, 0.38), edgecolor=c_edge, linewidth=0.38, zorder=zorder + (n - k),
                            )
                        )
                    if i == n - 1:
                        self.ax.add_patch(
                            Polygon(
                                [(bx + cell, by), (bx + cell + ux, by + uy), (bx + cell + ux, by + cell + uy), (bx + cell, by + cell)],
                                closed=True, facecolor=darken(base_c, 0.18), edgecolor=c_edge, linewidth=0.38, zorder=zorder + (n - k),
                            )
                        )

        tot_w = size + n * ux
        tot_h = size + n * uy
        if label:
            tl = self.ax.text(
                x + tot_w / 2.0, y + tot_h + 0.9, label,
                fontsize=_fs(5.6), fontweight="bold", color=self.theme.ink,
                ha="center", va="bottom", fontfamily=self.theme.sans(), zorder=zorder + n + 2,
            )
            tl.set_path_effects([patheffects.withStroke(linewidth=1.6, foreground="#FFFFFFD0")])
        if dim:
            self.meta.dim_annotations.append(dim)
            td = self.ax.text(
                x + size / 2.0, y - 1.0, dim,
                fontsize=_fs(5.4), color=self.theme.ink_soft,
                ha="center", va="top", fontfamily=self.theme.sans(), zorder=zorder + n + 2,
            )
            td.set_path_effects([patheffects.withStroke(linewidth=1.6, foreground="#FFFFFFD0")])
        self.meta.primitives.append({"kind": "voxel_cube", "rect": (x, y, tot_w, tot_h), "dim": dim})
        return (x, y, tot_w, tot_h)

    def frustum(
        self,
        x: float,
        y: float,
        w: float,
        h_left: float,
        h_right: float,
        color: str = "#2B6CB0",
        label: str = "",
        sublabel: str = "",
        depth: float = 1.4,
        fontsize: float = 5.6,
        zorder: int = 10,
    ):
        """Draw a 2.5D encoder/decoder pyramid trapezoid centered vertically around `y + max(h)/2`."""
        h_max = max(h_left, h_right)
        yc = y + h_max / 2.0
        yl0, yl1 = yc - h_left / 2.0, yc + h_left / 2.0
        yr0, yr1 = yc - h_right / 2.0, yc + h_right / 2.0
        dx, dy = depth * 0.78, depth * 0.55

        c_front = lighten(color, 0.25)
        c_top = lighten(color, 0.48)
        c_side = darken(color, 0.16)
        c_edge = darken(color, 0.34)

        front = [(x, yl0), (x + w, yr0), (x + w, yr1), (x, yl1)]
        top = [(x, yl1), (x + w, yr1), (x + w + dx, yr1 + dy), (x + dx, yl1 + dy)]
        side = [(x + w, yr0), (x + w + dx, yr0 + dy), (x + w + dx, yr1 + dy), (x + w, yr1)]

        self.ax.add_patch(Polygon(front, closed=True, facecolor=c_front, edgecolor=c_edge, linewidth=0.55, zorder=zorder))
        self.ax.add_patch(Polygon(top, closed=True, facecolor=c_top, edgecolor=c_edge, linewidth=0.52, zorder=zorder))
        self.ax.add_patch(Polygon(side, closed=True, facecolor=c_side, edgecolor=c_edge, linewidth=0.52, zorder=zorder))

        if label:
            t = self.ax.text(
                x + w / 2.0, yc, label,
                fontsize=_fs(fontsize), fontweight="bold", color="#1D1D1B",
                ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
            t.set_path_effects([patheffects.withStroke(linewidth=1.8, foreground="#FFFFFFE0")])
        if sublabel:
            self.ax.text(
                x + w / 2.0, min(yl0, yr0) - 1.0, sublabel,
                fontsize=_fs(5.35), color=self.theme.ink_soft,
                ha="center", va="top", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
        self.meta.primitives.append({"kind": "frustum", "rect": (x, y, w + dx, h_max + dy)})

    def token_strip(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        n_cells: int = 7,
        color: str = "#6345A8",
        cls_color: str | None = "#C26428",
        vertical: bool = False,
        label: str = "",
        dim: str = "",
        zorder: int = 10,
    ):
        """Draw a 1D segmented colored token/embedding strip (`[CLS, t_1..t_k]`)."""
        c_edge = darken(color, 0.34)
        for i in range(n_cells):
            if i == 0 and cls_color:
                fc = lighten(cls_color, 0.18)
            else:
                t = i / max(1, n_cells - 1)
                fc = mix(lighten(color, 0.56), lighten(color, 0.08), t)
            if vertical:
                ch = h / n_cells
                self.ax.add_patch(
                    Rectangle((x, y + (n_cells - 1 - i) * ch), w, ch, facecolor=fc, edgecolor=c_edge, linewidth=0.45, zorder=zorder)
                )
            else:
                cw = w / n_cells
                self.ax.add_patch(
                    Rectangle((x + i * cw, y), cw, h, facecolor=fc, edgecolor=c_edge, linewidth=0.45, zorder=zorder)
                )
        if cls_color and not vertical and (w / n_cells) >= 2.2 and h >= 2.6:
            self.ax.text(
                x + 0.5 * (w / n_cells), y + h / 2.0, "*",
                fontsize=_fs(5.8), fontweight="bold", color="#FFFFFF",
                ha="center", va="center", zorder=zorder + 1,
            )
        if label:
            self.ax.text(
                x + w / 2.0, y + h + 0.8, label,
                fontsize=_fs(5.5), fontweight="bold", color=self.theme.ink,
                ha="center", va="bottom", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
        if dim:
            self.meta.dim_annotations.append(dim)
            self.ax.text(
                x + w / 2.0, y - 0.9, dim,
                fontsize=_fs(5.35), color=self.theme.ink_soft,
                ha="center", va="top", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
        self.meta.primitives.append({"kind": "token_strip", "rect": (x, y, w, h), "dim": dim})

    def matrix_grid(
        self,
        x: float,
        y: float,
        size: float = 10.0,
        n: int = 5,
        palette_name: str = "dl_attention",
        label: str = "",
        dim: str = "",
        seed: int = 7,
        zorder: int = 10,
    ):
        """Draw a 2D attention/affinity heatmap matrix grid (`W = Softmax(QK^T)`)."""
        rng = np.random.default_rng(seed)
        cmap = palette(palette_name).cmap()
        cell = size / n
        for r in range(n):
            for c in range(n):
                diag_boost = math.exp(-abs(r - c) / 1.35)
                val = np.clip(0.68 * diag_boost + 0.32 * rng.uniform(0.05, 0.95), 0.05, 0.98)
                self.ax.add_patch(
                    Rectangle(
                        (x + c * cell, y + (n - 1 - r) * cell), cell, cell,
                        facecolor=cmap(val), edgecolor="#FFFFFF", linewidth=0.45, zorder=zorder,
                    )
                )
        self.ax.add_patch(
            Rectangle((x, y), size, size, facecolor="none", edgecolor="#3A4654", linewidth=0.65, zorder=zorder + 1)
        )
        if label:
            self.ax.text(
                x + size / 2.0, y + size + 0.85, label,
                fontsize=_fs(5.5), fontweight="bold", color=self.theme.ink,
                ha="center", va="bottom", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
        if dim:
            self.meta.dim_annotations.append(dim)
            self.ax.text(
                x + size / 2.0, y - 0.9, dim,
                fontsize=_fs(5.35), color=self.theme.ink_soft,
                ha="center", va="top", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
        self.meta.primitives.append({"kind": "matrix_grid", "rect": (x, y, size, size), "dim": dim})

    def cross_scan_grid(
        self,
        x: float,
        y: float,
        size: float = 9.5,
        n: int = 3,
        color: str = "#277953",
        direction: str = "h",
        label: str = "",
        zorder: int = 10,
    ):
        """Draw a Mamba / SS2D directional cross-scan patch grid with serpentine scan arrow."""
        cell = size / n
        for r in range(n):
            for c in range(n):
                t = (r * n + c) / max(1, n * n - 1)
                fc = mix(lighten(color, 0.72), lighten(color, 0.25), t)
                self.ax.add_patch(
                    Rectangle(
                        (x + c * cell, y + (n - 1 - r) * cell), cell, cell,
                        facecolor=fc, edgecolor="#FFFFFF", linewidth=0.5, zorder=zorder,
                    )
                )
        self.ax.add_patch(
            Rectangle((x, y), size, size, facecolor="none", edgecolor=darken(color, 0.28), linewidth=0.62, zorder=zorder + 1)
        )
        # Serpentine trajectory centers
        pts: list[tuple[float, float]] = []
        for idx_a in range(n):
            seq = range(n) if idx_a % 2 == 0 else range(n - 1, -1, -1)
            for idx_b in seq:
                r, c = (idx_a, idx_b) if direction == "h" else (idx_b, idx_a)
                pts.append((x + (c + 0.5) * cell, y + (n - 1 - r + 0.5) * cell))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.ax.plot(xs[:-1], ys[:-1], color=darken(color, 0.42), lw=0.82, zorder=zorder + 2)
        self.ax.add_patch(
            FancyArrowPatch(
                pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=5.2,
                lw=0.82, color=darken(color, 0.42), shrinkA=0.0, shrinkB=0.3, zorder=zorder + 3,
            )
        )
        if label:
            self.ax.text(
                x + size / 2.0, y - 0.9, label,
                fontsize=_fs(5.35), color=self.theme.ink_soft,
                ha="center", va="top", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
        self.meta.primitives.append({"kind": "cross_scan_grid", "rect": (x, y, size, size)})

    # -------------------------------------------------- neural blocks, operators & badges
    def block(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: Sequence[str] = (),
        style: str = "encoder",
        accent: str | None = None,
        fill: str = "#FFFFFF",
        stripe: bool = True,
        dashed: bool = False,
        status: str | None = None,
        align: str = "center",
        radius: float = 1.6,
        title_size: float = 6.0,
        body_size: float = 5.4,
        zorder: int = 8,
    ):
        """Draw a compact neural operator/module card (enforces concise lines, never text walls)."""
        zs = DL_ZONES.get(style, DL_ZONES["encoder"])
        acc = accent or zs.accent
        ls = (0, (3.0, 1.8)) if dashed else "-"
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=fill,
                edgecolor=acc,
                linewidth=0.62,
                linestyle=ls,
                zorder=zorder,
            )
        )
        if stripe and not lines and align == "left":
            stripe = True
        if stripe and align == "left":
            self.ax.add_patch(
                FancyBboxPatch(
                    (x + 0.85, y + 1.0), 0.95, max(1.0, h - 2.0),
                    boxstyle="round,pad=0,rounding_size=0.4",
                    facecolor=acc,
                    edgecolor="none",
                    zorder=zorder + 1,
                )
            )
        if status in ("frozen", "trainable"):
            self.status_badge(x + w - 2.2, y + h - 2.1, kind=status, r=1.35, label="", zorder=zorder + 3)

        status_shift = 1.45 if (status in ("frozen", "trainable") and align == "center") else 0.0
        if not lines:
            tx = (x + w / 2.0 - status_shift) if align == "center" else x + (2.7 if stripe else 2.0)
            self.ax.text(
                tx, y + h / 2.0, _mt(title),
                fontsize=_fs(title_size), fontweight="bold", color=darken(acc, 0.18),
                ha=align, va="center", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
        else:
            tx = (x + w / 2.0 - status_shift) if align == "center" else x + (2.8 if stripe else 2.0)
            total_lines = 1 + len(lines)
            step = min(3.1, (h - 2.2) / max(1.5, total_lines))
            top_y = y + h / 2.0 + (total_lines - 1) * step / 2.0
            self.ax.text(
                tx, top_y, _mt(title),
                fontsize=_fs(title_size), fontweight="bold", color=darken(acc, 0.18),
                ha=align, va="center", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
            for idx, ln in enumerate(lines):
                self.ax.text(
                    tx, top_y - (idx + 1) * step, _mt(ln),
                    fontsize=_fs(body_size), color=self.theme.ink_soft,
                    ha=align, va="center", fontfamily=self.theme.sans(), zorder=zorder + 2,
                )
        self.meta.card_line_counts.append((title, 1 + len(lines)))
        self.meta.primitives.append({"kind": "block", "title": title, "rect": (x, y, w, h)})

    def operator(
        self,
        cx: float,
        cy: float,
        op: str = "add",
        r: float = 2.05,
        color: str | None = None,
        zorder: int = 18,
    ) -> tuple[float, float]:
        """Draw a standardized circular mathematical operator node (`+`, `×`, `−`, `C`, `S`, `σ`)."""
        sym, default_c, _ = OPERATOR_GLYPHS.get(op, (op, "#2B6CB0", op))
        acc = color or default_c
        self.ax.add_patch(
            Circle(
                (cx, cy), r,
                facecolor=lighten(acc, 0.88),
                edgecolor=acc,
                linewidth=0.78,
                zorder=zorder,
            )
        )
        fs = 6.8 if len(sym) == 1 else 5.4
        self.ax.text(
            cx, cy - 0.04, sym,
            fontsize=_fs(fs), fontweight="bold", color=darken(acc, 0.22),
            ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 1,
        )
        if op not in self.meta.operators:
            self.meta.operators.append(op)
        self.meta.primitives.append({"kind": "operator", "op": op, "center": (cx, cy)})
        return (cx, cy)

    def status_badge(
        self,
        cx: float,
        cy: float,
        kind: str = "frozen",
        r: float = 1.75,
        label: str = "",
        zorder: int = 20,
    ):
        """Draw a pure-vector Freeze (snowflake) or Trainable (flame) status badge."""
        if kind == "frozen":
            bg, edge = "#E6F2FA", "#1F669E"
        else:
            bg, edge = "#FDECE6", "#C84B31"

        if not label:
            self.ax.add_patch(Circle((cx, cy), r, facecolor=bg, edgecolor=edge, linewidth=0.55, zorder=zorder))
            if kind == "frozen":
                draw_snowflake_icon(self.ax, cx, cy, r=r * 0.68, color=edge, lw=0.58, zorder=zorder + 1)
            else:
                draw_flame_icon(self.ax, cx, cy, r=r * 0.66, color=edge, zorder=zorder + 1)
        else:
            lw_mm = _visual_width_mm(label, 5.45)
            pw = r * 2.2 + lw_mm + 2.4
            ph = r * 2.1
            x0, y0 = cx - pw / 2.0, cy - ph / 2.0
            self.ax.add_patch(
                FancyBboxPatch(
                    (x0, y0), pw, ph,
                    boxstyle=f"round,pad=0,rounding_size={ph / 2.0}",
                    facecolor=bg, edgecolor=edge, linewidth=0.58, zorder=zorder,
                )
            )
            icx = x0 + r * 1.15
            if kind == "frozen":
                draw_snowflake_icon(self.ax, icx, cy, r=r * 0.64, color=edge, lw=0.56, zorder=zorder + 1)
            else:
                draw_flame_icon(self.ax, icx, cy, r=r * 0.62, color=edge, zorder=zorder + 1)
            self.ax.text(
                icx + r * 0.95, cy, label,
                fontsize=_fs(5.45), fontweight="bold", color=darken(edge, 0.16),
                ha="left", va="center", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
        if kind not in self.meta.badges:
            self.meta.badges.append(kind)

    def loss_flag(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        tex: str,
        tag: str = "",
        color: str = "#B83B4A",
        zorder: int = 12,
    ):
        """Draw a supervision / objective loss badge (`L_seg`, `L_NCE`, `L_phys`)."""
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0,rounding_size=1.5",
                facecolor=lighten(color, 0.88),
                edgecolor=color,
                linewidth=0.72,
                linestyle=(0, (3.0, 1.6)),
                zorder=zorder,
            )
        )
        if tag:
            self.ax.add_patch(
                Circle((x + 2.5, y + h / 2.0), 1.45, facecolor=color, edgecolor="none", zorder=zorder + 1)
            )
            self.ax.text(
                x + 2.5, y + h / 2.0, tag,
                fontsize=_fs(5.4), fontweight="bold", color="#FFFFFF",
                ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 2,
            )
            tx = x + 4.5 + (w - 5.2) / 2.0
        else:
            tx = x + w / 2.0
        self.ax.text(
            tx, y + h / 2.0, _mt(tex),
            fontsize=_fs(5.8), fontweight="bold", color=darken(color, 0.20),
            ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 2,
        )
        self.meta.primitives.append({"kind": "loss_flag", "tex": tex, "rect": (x, y, w, h)})

    # -------------------------------------------------- domain data visual thumbnails
    def thumbnail(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        kind: str = "rs_rgb",
        label: str = "",
        dim: str = "",
        stack: int = 1,
        border_color: str = "#3A4654",
        seed: int = 42,
        zorder: int = 9,
    ):
        """Render an authentic domain visual thumbnail (raster patch or vector micro-plot)."""
        # Optional multi-band / multi-temporal stacked backing sheets
        if stack > 1:
            for s in range(stack - 1, 0, -1):
                ox, oy = s * 1.05, s * 1.05
                self.ax.add_patch(
                    Rectangle(
                        (x + ox, y + oy), w, h,
                        facecolor=lighten(border_color, 0.72 + 0.06 * s),
                        edgecolor=border_color,
                        linewidth=0.45,
                        zorder=zorder - s,
                    )
                )

        if kind == "point_cloud":
            self._draw_point_cloud_thumb(x, y, w, h, border_color, seed, zorder)
        elif kind == "gaussian_align":
            self._draw_gaussian_thumb(x, y, w, h, border_color, zorder)
        elif kind == "radial_embed":
            self._draw_radial_embed_thumb(x, y, w, h, border_color, zorder)
        else:
            rgb = _load_or_make_thumbnail(kind, seed=seed, size=96)
            self.ax.imshow(
                rgb,
                extent=(x, x + w, y, y + h),
                origin="upper",
                interpolation="bilinear",
                zorder=zorder,
            )
            self.ax.add_patch(
                Rectangle((x, y), w, h, facecolor="none", edgecolor=border_color, linewidth=0.65, zorder=zorder + 1)
            )

        if label:
            top_off = (stack - 1) * 1.05 if stack > 1 else 0.0
            self.ax.text(
                x + w / 2.0, y + h + top_off + 0.85, label,
                fontsize=_fs(5.6), fontweight="bold", color=self.theme.ink,
                ha="center", va="bottom", fontfamily=self.theme.sans(), zorder=zorder + 3,
            )
        if dim:
            self.meta.dim_annotations.append(dim)
            self.ax.text(
                x + w / 2.0, y - 0.9, dim,
                fontsize=_fs(5.35), color=self.theme.ink_soft,
                ha="center", va="top", fontfamily=self.theme.sans(), zorder=zorder + 3,
            )
        self.meta.thumbnails.append(kind)
        self.meta.primitives.append({"kind": "thumbnail", "subkind": kind, "rect": (x, y, w, h)})

    def _draw_point_cloud_thumb(self, x: float, y: float, w: float, h: float, border: str, seed: int, zorder: int):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor="#F7FAFC", edgecolor=border, linewidth=0.62, zorder=zorder))
        rng = np.random.default_rng(seed)
        n_pts = 38
        ang = rng.uniform(0, 2 * np.pi, n_pts)
        rad = rng.uniform(0.12, 0.44, n_pts)
        px = x + w * (0.5 + rad * np.cos(ang) * 0.95)
        py = y + h * (0.5 + rad * np.sin(ang) * 0.88)
        elev = (py - y) / max(1e-5, h)
        cmap = palette("dl_attention").cmap()
        # Draw KNN local topology edges around a central query centroid
        q_idx = 0
        px[q_idx], py[q_idx] = x + w * 0.50, y + h * 0.52
        dists = np.hypot(px - px[q_idx], py - py[q_idx])
        nbrs = np.argsort(dists)[1:8]
        for j in nbrs:
            self.ax.add_line(Line2D([px[q_idx], px[j]], [py[q_idx], py[j]], color="#2B6CB0", lw=0.45, alpha=0.65, zorder=zorder + 1))
        for i in range(n_pts):
            c = "#B83B4A" if i == q_idx else cmap(float(elev[i]))
            r_pt = 0.48 if i == q_idx else 0.30
            self.ax.add_patch(Circle((float(px[i]), float(py[i])), r_pt, facecolor=c, edgecolor="none", zorder=zorder + 2))

    def _draw_gaussian_thumb(self, x: float, y: float, w: float, h: float, border: str, zorder: int):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=border, linewidth=0.60, zorder=zorder))
        ts = np.linspace(-3.0, 3.2, 80)
        xs = x + 1.0 + (ts + 3.0) / 6.2 * (w - 2.0)
        y_base = y + 1.3
        avail_h = h - 2.6
        g1 = np.exp(-0.5 * ((ts + 0.55) / 0.82) ** 2)
        g2 = 0.88 * np.exp(-0.5 * ((ts - 0.48) / 0.92) ** 2)
        mix_g = 0.55 * g1 + 0.52 * g2
        for curve, col, ls, fill_a in [
            (g1, "#2B6CB0", "--", 0.14),
            (g2, "#277953", "--", 0.14),
            (mix_g, "#C26428", "-", 0.22),
        ]:
            ys = y_base + curve * avail_h * 0.92
            poly = [(float(xs[0]), y_base)] + list(zip(xs.tolist(), ys.tolist())) + [(float(xs[-1]), y_base)]
            self.ax.add_patch(Polygon(poly, closed=True, facecolor=col, edgecolor="none", alpha=fill_a, zorder=zorder + 1))
            self.ax.plot(xs, ys, color=col, lw=0.72 if ls == "-" else 0.52, ls=ls, zorder=zorder + 2)
        self.ax.add_line(Line2D([x + 0.8, x + w - 0.8], [y_base, y_base], color="#8A8A84", lw=0.45, zorder=zorder + 2))

    def _draw_radial_embed_thumb(self, x: float, y: float, w: float, h: float, border: str, zorder: int):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=border, linewidth=0.60, zorder=zorder))
        cx, cy = x + w / 2.0, y + h / 2.0
        r = min(w, h) * 0.36
        self.ax.add_patch(Circle((cx, cy), r, facecolor="#F5F8FC", edgecolor="#7FB0D8", linewidth=0.55, linestyle=(0, (2.2, 1.5)), zorder=zorder + 1))
        angles_vis = [25, 135, 250]
        angles_txt = [33, 143, 258]
        for av, at, col in zip(angles_vis, angles_txt, ("#2B6CB0", "#277953", "#C26428")):
            xv, yv = cx + r * math.cos(math.radians(av)), cy + r * math.sin(math.radians(av))
            xt, yt = cx + r * math.cos(math.radians(at)), cy + r * math.sin(math.radians(at))
            self.ax.add_line(Line2D([cx, xv], [cy, yv], color=col, lw=0.55, alpha=0.7, zorder=zorder + 2))
            self.ax.add_patch(Circle((xv, yv), 0.52, facecolor=col, edgecolor="#FFFFFF", linewidth=0.35, zorder=zorder + 3))
            self.ax.add_patch(Rectangle((xt - 0.45, yt - 0.45), 0.90, 0.90, facecolor=lighten(col, 0.25), edgecolor=col, linewidth=0.4, zorder=zorder + 3))

    # -------------------------------------------------- orthogonal rounded-elbow wire routing
    def wire(
        self,
        points: Sequence[tuple[float, float]],
        kind: str = "flow",
        color: str | None = None,
        lw: float | None = None,
        arrow: bool = True,
        both: bool = False,
        corner_r: float = 1.2,
        label: str = "",
        label_pos: tuple[float, float] | None = None,
        zorder: int = 15,
    ):
        """Route a straight or multi-segment orthogonal rounded-elbow wire with clean arrowhead."""
        pts = [(float(px), float(py)) for px, py in points]
        if len(pts) < 2:
            return
        st = WIRE_STYLES.get(kind, WIRE_STYLES["flow"])
        col = color or st["color"]
        w_lw = lw or st["lw"]
        ls = st["ls"]
        ms = st["ms"]

        if len(pts) == 2:
            style_str = "<|-|>" if both else ("-|>" if arrow else "-")
            self.ax.add_patch(
                FancyArrowPatch(
                    pts[0], pts[1],
                    arrowstyle=style_str,
                    mutation_scale=ms,
                    linewidth=w_lw,
                    linestyle=ls,
                    color=col,
                    shrinkA=0.4,
                    shrinkB=0.4,
                    zorder=zorder,
                )
            )
        else:
            # Build rounded-elbow Bezier path up to a short stub before final point, then attach crisp arrowhead
            verts: list[tuple[float, float]] = [pts[0]]
            codes: list[int] = [MplPath.MOVETO]
            for i in range(1, len(pts) - 1):
                p_prev, p_cur, p_next = pts[i - 1], pts[i], pts[i + 1]
                v1 = (p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
                v2 = (p_next[0] - p_cur[0], p_next[1] - p_cur[1])
                l1 = math.hypot(*v1)
                l2 = math.hypot(*v2)
                if l1 < 1e-3 or l2 < 1e-3:
                    continue
                rc = min(corner_r, l1 * 0.42, l2 * 0.42)
                p_in = (p_cur[0] - v1[0] / l1 * rc, p_cur[1] - v1[1] / l1 * rc)
                p_out = (p_cur[0] + v2[0] / l2 * rc, p_cur[1] + v2[1] / l2 * rc)
                verts.append(p_in)
                codes.append(MplPath.LINETO)
                verts.extend([p_cur, p_out])
                codes.extend([MplPath.CURVE3, MplPath.CURVE3])

            p_pen, p_end = verts[-1], pts[-1]
            seg_len = math.hypot(p_end[0] - p_pen[0], p_end[1] - p_pen[1])
            if arrow and seg_len > 0.9:
                stub = (
                    p_end[0] - (p_end[0] - p_pen[0]) / seg_len * 0.55,
                    p_end[1] - (p_end[1] - p_pen[1]) / seg_len * 0.55,
                )
                verts.append(stub)
                codes.append(MplPath.LINETO)
                self.ax.add_patch(
                    PathPatch(
                        MplPath(verts, codes),
                        facecolor="none",
                        edgecolor=col,
                        linewidth=w_lw,
                        linestyle=ls,
                        capstyle="round",
                        zorder=zorder,
                    )
                )
                a_start = (
                    p_end[0] - (p_end[0] - p_pen[0]) / seg_len * 1.4,
                    p_end[1] - (p_end[1] - p_pen[1]) / seg_len * 1.4,
                )
                self.ax.add_patch(
                    FancyArrowPatch(
                        a_start, p_end,
                        arrowstyle="-|>",
                        mutation_scale=ms,
                        linewidth=w_lw,
                        color=col,
                        shrinkA=0.0,
                        shrinkB=0.25,
                        zorder=zorder + 1,
                    )
                )
            else:
                verts.append(p_end)
                codes.append(MplPath.LINETO)
                self.ax.add_patch(
                    PathPatch(
                        MplPath(verts, codes),
                        facecolor="none",
                        edgecolor=col,
                        linewidth=w_lw,
                        linestyle=ls,
                        capstyle="round",
                        zorder=zorder,
                    )
                )

        if label:
            if label_pos is None:
                mid_i = len(pts) // 2
                lx = 0.5 * (pts[mid_i - 1][0] + pts[mid_i][0])
                ly = 0.5 * (pts[mid_i - 1][1] + pts[mid_i][1]) + 1.45
            else:
                lx, ly = label_pos
            tl = self.ax.text(
                lx, ly, label,
                fontsize=_fs(5.4), color=darken(col, 0.12),
                ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 3,
            )
            tl.set_path_effects([patheffects.withStroke(linewidth=2.4, foreground="#FFFFFFF0")])

        self.meta.wires.append({"kind": kind, "points": pts, "label": label})

    # -------------------------------------------------- standardized ISPRS Neural Legend Bar
    def legend_bar(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        items: Sequence[tuple[str, str]] | None = None,
        title: str = "Legend",
        columns: int | None = None,
        zorder: int = 24,
    ):
        """Draw a dedicated publication-grade *ISPRS JPRS* Neural Architecture Legend bar.

        `items`: sequence of `(icon_key, label)` where `icon_key` can be:
          - `"cuboid"`, `"voxel"`, `"frustum"`, `"token"`, `"matrix"`,
          - `"add"`, `"mul"`, `"sub"`, `"concat"`, `"softmax"`, `"sigmoid"`, `"norm"`,
          - `"frozen"`, `"trainable"`,
          - `"flow"`, `"skip"`, `"loss"`, `"inference"`, `"shared"`.
        If `items` is None, automatically synthesizes the legend from elements drawn on this canvas!
        """
        if items is None:
            auto: list[tuple[str, str]] = [("cuboid", "多尺度特征体")]
            kinds = {p["kind"] for p in self.meta.primitives}
            if "frustum" in kinds:
                auto.append(("frustum", "上下采样算子"))
            if "voxel_cube" in kinds:
                auto.append(("voxel", "3D 体素张量"))
            if "token_strip" in kinds:
                auto.append(("token", "Token 序列"))
            if "matrix_grid" in kinds:
                auto.append(("matrix", "注意力矩阵"))
            for op in self.meta.operators:
                if op in OPERATOR_GLYPHS:
                    auto.append((op, OPERATOR_GLYPHS[op][2]))
            if "frozen" in self.meta.badges:
                auto.append(("frozen", "冻结参数 (Frozen)"))
            if "trainable" in self.meta.badges:
                auto.append(("trainable", "可训练 (Trainable)"))
            w_kinds = {w_it["kind"] for w_it in self.meta.wires}
            auto.append(("flow", "主数据流"))
            if "skip" in w_kinds:
                auto.append(("skip", "跨层跳跃/残差"))
            if "loss" in w_kinds:
                auto.append(("loss", "损失监督流"))
            elif "inference" in w_kinds:
                auto.append(("inference", "推理期路径"))
            elif "shared" in w_kinds:
                auto.append(("shared", "权重共享/EMA"))
            items = auto[:8]

        self.ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0,rounding_size=1.8",
                facecolor="#FAF9F5",
                edgecolor="#C8C3B8",
                linewidth=0.60,
                zorder=zorder,
            )
        )
        # Left title pill
        tw = _visual_width_mm(title, 5.8) + 4.0
        self.ax.add_patch(
            FancyBboxPatch(
                (x + 1.2, y + 1.1), tw, h - 2.2,
                boxstyle="round,pad=0,rounding_size=1.2",
                facecolor="#EAE5D9",
                edgecolor="#B9B3A5",
                linewidth=0.45,
                zorder=zorder + 1,
            )
        )
        self.ax.text(
            x + 1.2 + tw / 2.0, y + h / 2.0, title,
            fontsize=_fs(5.8), fontweight="bold", color=self.theme.ink,
            ha="center", va="center", fontfamily=self.theme.serif(), zorder=zorder + 2,
        )

        n = len(items)
        if n == 0:
            self.meta.has_legend = True
            return
        avail_x = x + tw + 3.0
        avail_w = w - tw - 4.2
        cols = columns or (n if h <= 8.5 else math.ceil(n / 2))
        rows = math.ceil(n / cols)
        row_h = (h - 1.4) / rows

        if rows == 1:
            # Proportional slot allocation so long labels never collide with the next legend icon
            weights = [4.8 + _visual_width_mm(lbl, 5.4) for _, lbl in items]
            tot_wt = max(1e-3, sum(weights))
            cur_x = avail_x
            for (ikey, lbl), wt in zip(items, weights):
                slot_w = avail_w * (wt / tot_wt)
                ix = cur_x + 1.7
                iy = y + h / 2.0
                self._draw_legend_icon(ix, iy, ikey, zorder=zorder + 2)
                self.ax.text(
                    ix + 2.7, iy, lbl,
                    fontsize=_fs(5.4), color=self.theme.ink,
                    ha="left", va="center", fontfamily=self.theme.sans(), zorder=zorder + 3,
                )
                cur_x += slot_w
        else:
            col_w = avail_w / cols
            for idx, (ikey, lbl) in enumerate(items):
                r_idx = idx // cols
                c_idx = idx % cols
                ix = avail_x + c_idx * col_w + 1.8
                iy = y + h - 0.7 - (r_idx + 0.5) * row_h
                self._draw_legend_icon(ix, iy, ikey, zorder=zorder + 2)
                self.ax.text(
                    ix + 2.8, iy, lbl,
                    fontsize=_fs(5.4), color=self.theme.ink,
                    ha="left", va="center", fontfamily=self.theme.sans(), zorder=zorder + 3,
                )

        self.meta.has_legend = True

    def _draw_legend_icon(self, cx: float, cy: float, key: str, zorder: int = 26):
        if key == "cuboid":
            w, h, dx, dy = 2.2, 2.2, 0.9, 0.65
            x0, y0 = cx - 1.3, cy - 1.3
            c = "#3B82C4"
            self.ax.add_patch(Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)], closed=True, facecolor=lighten(c, 0.22), edgecolor=darken(c, 0.35), lw=0.45, zorder=zorder))
            self.ax.add_patch(Polygon([(x0, y0 + h), (x0 + w, y0 + h), (x0 + w + dx, y0 + h + dy), (x0 + dx, y0 + h + dy)], closed=True, facecolor=lighten(c, 0.45), edgecolor=darken(c, 0.35), lw=0.45, zorder=zorder))
            self.ax.add_patch(Polygon([(x0 + w, y0), (x0 + w + dx, y0 + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)], closed=True, facecolor=darken(c, 0.16), edgecolor=darken(c, 0.35), lw=0.45, zorder=zorder))
        elif key == "voxel":
            s = 1.15
            x0, y0 = cx - 1.2, cy - 1.2
            for r in range(2):
                for c_i in range(2):
                    col = "#7FB0D8" if (r + c_i) % 2 == 0 else "#C96A5B"
                    self.ax.add_patch(Rectangle((x0 + c_i * s, y0 + r * s), s, s, facecolor=col, edgecolor="#2C3540", lw=0.38, zorder=zorder))
        elif key == "frustum":
            x0 = cx - 1.5
            pts = [(x0, cy - 1.3), (x0 + 2.8, cy - 0.7), (x0 + 2.8, cy + 0.7), (x0, cy + 1.3)]
            self.ax.add_patch(Polygon(pts, closed=True, facecolor=lighten("#C26428", 0.28), edgecolor=darken("#C26428", 0.3), lw=0.48, zorder=zorder))
        elif key == "token":
            x0, y0 = cx - 1.7, cy - 0.8
            for i, col in enumerate(("#C26428", "#9B7CCC", "#6345A8")):
                self.ax.add_patch(Rectangle((x0 + i * 1.1, y0), 1.1, 1.6, facecolor=lighten(col, 0.2), edgecolor="#462F7A", lw=0.4, zorder=zorder))
        elif key == "matrix":
            x0, y0, s = cx - 1.25, cy - 1.25, 1.25
            for r in range(2):
                for c_i in range(2):
                    col = "#A8332A" if r == c_i else "#CFE1F2"
                    self.ax.add_patch(Rectangle((x0 + c_i * s, y0 + r * s), s, s, facecolor=col, edgecolor="#3A4654", lw=0.38, zorder=zorder))
        elif key in OPERATOR_GLYPHS:
            sym, acc, _ = OPERATOR_GLYPHS[key]
            r = 1.45
            self.ax.add_patch(Circle((cx, cy), r, facecolor=lighten(acc, 0.88), edgecolor=acc, linewidth=0.65, zorder=zorder))
            self.ax.text(cx, cy - 0.03, sym, fontsize=_fs(5.4), fontweight="bold", color=darken(acc, 0.22), ha="center", va="center", fontfamily=self.theme.sans(), zorder=zorder + 1)
        elif key == "frozen":
            self.ax.add_patch(Circle((cx, cy), 1.45, facecolor="#E6F2FA", edgecolor="#1F669E", linewidth=0.52, zorder=zorder))
            draw_snowflake_icon(self.ax, cx, cy, r=0.98, color="#1F669E", lw=0.52, zorder=zorder + 1)
        elif key == "trainable":
            self.ax.add_patch(Circle((cx, cy), 1.45, facecolor="#FDECE6", edgecolor="#C84B31", linewidth=0.52, zorder=zorder))
            draw_flame_icon(self.ax, cx, cy, r=0.96, color="#C84B31", zorder=zorder + 1)
        elif key in WIRE_STYLES:
            st = WIRE_STYLES[key]
            style_str = "<|-|>" if key == "shared" else "-|>"
            self.ax.add_patch(
                FancyArrowPatch(
                    (cx - 1.9, cy), (cx + 1.9, cy),
                    arrowstyle=style_str, mutation_scale=4.8,
                    linewidth=st["lw"], linestyle=st["ls"], color=st["color"],
                    shrinkA=0.0, shrinkB=0.0, zorder=zorder,
                )
            )


# ---------------------------------------------------------------------- Figma SVG symbol pack exporter
def export_dl_figma_symbols(out_dir: str | Path) -> list[Path]:
    """Export clean standalone Figma-ready SVG neural primitives (cuboid, operator, frozen, trainable)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    symbols: dict[str, str] = {
        "dl_cuboid_feature.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg" width="84" height="96" viewBox="0 0 84 96" fill="none">'
            '<polygon points="10,26 54,26 54,84 10,84" fill="#639CD2" stroke="#1E4E8C" stroke-width="1.6" stroke-linejoin="round"/>'
            '<polygon points="10,26 54,26 72,12 28,12" fill="#9BC3E8" stroke="#1E4E8C" stroke-width="1.6" stroke-linejoin="round"/>'
            '<polygon points="54,26 72,12 72,70 54,84" fill="#2A639E" stroke="#1E4E8C" stroke-width="1.6" stroke-linejoin="round"/>'
            '<line x1="25" y1="27" x2="25" y2="83" stroke="#FFFFFF" stroke-opacity="0.7" stroke-width="1.1"/>'
            '<line x1="40" y1="27" x2="40" y2="83" stroke="#FFFFFF" stroke-opacity="0.7" stroke-width="1.1"/>'
            '<line x1="25" y1="26" x2="43" y2="12" stroke="#FFFFFF" stroke-opacity="0.7" stroke-width="1.1"/>'
            '<line x1="40" y1="26" x2="58" y2="12" stroke="#FFFFFF" stroke-opacity="0.7" stroke-width="1.1"/>'
            '</svg>'
        ),
        "dl_op_add.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36" fill="none">'
            '<circle cx="18" cy="18" r="15" fill="#E8F1FA" stroke="#2B6CB0" stroke-width="2.0"/>'
            '<line x1="11" y1="18" x2="25" y2="18" stroke="#1E4E8C" stroke-width="2.4" stroke-linecap="round"/>'
            '<line x1="18" y1="11" x2="18" y2="25" stroke="#1E4E8C" stroke-width="2.4" stroke-linecap="round"/>'
            '</svg>'
        ),
        "dl_op_mul.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36" fill="none">'
            '<circle cx="18" cy="18" r="15" fill="#FCEFE6" stroke="#C26428" stroke-width="2.0"/>'
            '<line x1="12.5" y1="12.5" x2="23.5" y2="23.5" stroke="#8F4619" stroke-width="2.3" stroke-linecap="round"/>'
            '<line x1="23.5" y1="12.5" x2="12.5" y2="23.5" stroke="#8F4619" stroke-width="2.3" stroke-linecap="round"/>'
            '</svg>'
        ),
        "dl_badge_frozen.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40" fill="none">'
            '<circle cx="20" cy="20" r="17" fill="#E6F2FA" stroke="#1F669E" stroke-width="1.8"/>'
            '<line x1="20" y1="8" x2="20" y2="32" stroke="#1F669E" stroke-width="1.8" stroke-linecap="round"/>'
            '<line x1="9.6" y1="14" x2="30.4" y2="26" stroke="#1F669E" stroke-width="1.8" stroke-linecap="round"/>'
            '<line x1="30.4" y1="14" x2="9.6" y2="26" stroke="#1F669E" stroke-width="1.8" stroke-linecap="round"/>'
            '<circle cx="20" cy="20" r="2.6" fill="#FFFFFF" stroke="#1F669E" stroke-width="1.4"/>'
            '</svg>'
        ),
        "dl_badge_trainable.svg": (
            '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40" fill="none">'
            '<circle cx="20" cy="20" r="17" fill="#FDECE6" stroke="#C84B31" stroke-width="1.8"/>'
            '<path d="M20 8 C25 14 29 19 27 26 C25.5 30.5 21 32 17 31 C13 30 11 25 13 19 C14.5 15 17 13 18 16 C18.5 12 19 10 20 8 Z" fill="#C84B31"/>'
            '<path d="M20.5 16 C23 19 24 23 22.5 26.5 C21.5 28.5 18.5 29 17 27 C15.5 25 16.5 21 20.5 16 Z" fill="#F4A93B"/>'
            '</svg>'
        ),
    }
    written: list[Path] = []
    for fname, content in symbols.items():
        p = out / fname
        p.write_text(content, encoding="utf-8")
        written.append(p)
    return written


# ---------------------------------------------------------------------- declarative JSON spec renderer
def render_dl_spec(
    spec_or_path: str | Path | dict[str, Any],
    out_dir: str | Path | None = None,
    dpi: int = 300,
) -> dict[str, Any]:
    """Render a declarative Deep Learning Network Architecture JSON/dict specification to PNG, PDF, and Figma SVG."""
    if isinstance(spec_or_path, (str, Path)):
        spec_path = Path(spec_or_path)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        default_stem = spec_path.stem
    else:
        spec = spec_or_path
        default_stem = spec.get("id", "dl_architecture")

    p_cfg = spec.get("plate", {})
    canvas_h = float(p_cfg.get("canvas_h_mm", 108.0))
    plate, cv = make_dl_plate(
        title=p_cfg.get("title", "深度神经网络架构图"),
        subtitle=p_cfg.get("subtitle", ""),
        kicker=p_cfg.get("kicker", "DEEP LEARNING ARCHITECTURE · ISPRS EDITION"),
        caption=p_cfg.get("caption", ""),
        source=p_cfg.get("source", "制图：CartoAgent · DL Architecture Studio"),
        width_mm=float(p_cfg.get("width_mm", 180.0)),
        canvas_h_mm=canvas_h,
        theme=p_cfg.get("theme", "atlas"),
    )

    for zp in spec.get("zoom_projections", []):
        cv.zoom_projection(
            tuple(zp["src_rect"]),
            tuple(zp["dst_rect"]),
            color=zp.get("color", "#6345A8"),
            direction=zp.get("direction", "down"),
            highlight_src=zp.get("highlight_src", True),
        )

    for z in spec.get("zones", []):
        cv.zone(
            z["x"], z["y"], z["w"], z["h"],
            title=z.get("title", ""),
            subtitle=z.get("subtitle", ""),
            style=z.get("style", "encoder"),
            dashed=z.get("dashed", False),
            header_h=z.get("header_h", 6.2),
            pill_header=z.get("pill_header", False),
            status=z.get("status"),
        )

    if "chevrons" in spec:
        ch = spec["chevrons"]
        cv.stage_chevrons(
            ch["x"], ch["y"], ch["w"], ch["h"],
            stages=[(s[0], s[1]) for s in ch["stages"]],
            fontsize=ch.get("fontsize", 5.9),
        )

    for node in spec.get("nodes", []):
        kind = node["kind"]
        if kind == "cuboid":
            cv.cuboid(
                node["x"], node["y"], node["w"], node["h"],
                depth=node.get("depth", 2.6),
                color=node.get("color", "#3B82C4"),
                slices=node.get("slices", 3),
                label=node.get("label", ""),
                dim=node.get("dim", ""),
                dim_pos=node.get("dim_pos", "bottom"),
            )
        elif kind == "voxel":
            cv.voxel_cube(
                node["x"], node["y"],
                size=node.get("size", 8.5),
                n=node.get("n", 3),
                palette_name=node.get("palette", "dl_attention"),
                label=node.get("label", ""),
                dim=node.get("dim", ""),
            )
        elif kind == "frustum":
            cv.frustum(
                node["x"], node["y"], node["w"], node["h_left"], node["h_right"],
                color=node.get("color", "#2B6CB0"),
                label=node.get("label", ""),
                sublabel=node.get("sublabel", ""),
                depth=node.get("depth", 1.3),
            )
        elif kind == "token_strip":
            cv.token_strip(
                node["x"], node["y"], node["w"], node["h"],
                n_cells=node.get("n_cells", 7),
                color=node.get("color", "#6345A8"),
                cls_color=node.get("cls_color", "#C26428"),
                vertical=node.get("vertical", False),
                label=node.get("label", ""),
                dim=node.get("dim", ""),
            )
        elif kind == "matrix":
            cv.matrix_grid(
                node["x"], node["y"],
                size=node.get("size", 9.0),
                n=node.get("n", 5),
                palette_name=node.get("palette", "dl_attention"),
                label=node.get("label", ""),
                dim=node.get("dim", ""),
                seed=node.get("seed", 7),
            )
        elif kind == "cross_scan":
            cv.cross_scan_grid(
                node["x"], node["y"],
                size=node.get("size", 8.5),
                n=node.get("n", 3),
                color=node.get("color", "#277953"),
                direction=node.get("direction", "h"),
                label=node.get("label", ""),
            )
        elif kind == "block":
            cv.block(
                node["x"], node["y"], node["w"], node["h"],
                title=node["title"],
                lines=node.get("lines", ()),
                style=node.get("style", "encoder"),
                accent=node.get("accent"),
                fill=node.get("fill", "#FFFFFF"),
                stripe=node.get("stripe", True),
                dashed=node.get("dashed", False),
                status=node.get("status"),
                align=node.get("align", "center"),
            )
        elif kind == "operator":
            cv.operator(
                node["cx"], node["cy"],
                op=node.get("op", "add"),
                r=node.get("r", 2.0),
                color=node.get("color"),
            )
        elif kind == "badge":
            cv.status_badge(
                node["cx"], node["cy"],
                kind=node.get("status", "frozen"),
                r=node.get("r", 1.7),
                label=node.get("label", ""),
            )
        elif kind == "loss":
            cv.loss_flag(
                node["x"], node["y"], node["w"], node["h"],
                tex=node["tex"],
                tag=node.get("tag", ""),
                color=node.get("color", "#B83B4A"),
            )
        elif kind == "thumbnail":
            cv.thumbnail(
                node["x"], node["y"], node["w"], node["h"],
                kind=node.get("subkind", "rs_rgb"),
                label=node.get("label", ""),
                dim=node.get("dim", ""),
                stack=node.get("stack", 1),
                seed=node.get("seed", 42),
            )

    for w_spec in spec.get("wires", []):
        lpos = tuple(w_spec["label_pos"]) if "label_pos" in w_spec else None
        cv.wire(
            [tuple(pt) for pt in w_spec["points"]],
            kind=w_spec.get("kind", "flow"),
            color=w_spec.get("color"),
            arrow=w_spec.get("arrow", True),
            both=w_spec.get("both", False),
            label=w_spec.get("label", ""),
            label_pos=lpos,
        )

    if "legend" in spec:
        lg = spec["legend"]
        raw_items = lg.get("items")
        items = [(it[0], it[1]) for it in raw_items] if raw_items else None
        cv.legend_bar(
            lg["x"], lg["y"], lg["w"], lg["h"],
            items=items,
            title=lg.get("title", "图例 · Legend"),
            columns=lg.get("columns"),
        )

    plate.neatline(offset=3.0)

    from .audit import audit_dl_plate

    report = audit_dl_plate(plate)

    target_dir = Path(out_dir) if out_dir else (_ROOT / "examples" / "output")
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = spec.get("id", default_stem)
    png_path = target_dir / f"{stem}.png"
    pdf_path = target_dir / f"{stem}.pdf"
    svg_path = target_dir / f"{stem}.svg"

    plate.save(png_path, dpi=dpi)
    plate.save(pdf_path)
    matplotlib.rcParams["svg.fonttype"] = "none"
    plate.save(svg_path)
    sanitize_svg_for_figma(svg_path)
    plt.close(plate.fig)

    return {
        "id": stem,
        "png": str(png_path),
        "pdf": str(pdf_path),
        "svg": str(svg_path),
        "audit_score": report.score,
        "audit_ok": report.ok,
        "audit_text": report.text(),
    }
