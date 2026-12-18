"""Typography, spacing and paper presets.

The design system follows the reference plates: serif display type for
titles and captions, humanist sans for map labels, hairline frames, generous
white space and a restrained ink palette (near-black, never pure black).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

_ASSET_FONTS = Path(__file__).resolve().parent / "assets" / "fonts"
_FONT_FILES = {
    "Carto Serif SC": ["CartoSerifSC-Regular.ttf", "CartoSerifSC-Bold.ttf"],
    "Carto Sans SC": ["CartoSansSC-Regular.ttf", "CartoSansSC-Bold.ttf"],
    "Times New Roman": ["times.ttf"],
    "Times New Roman Bold": ["timesbd.ttf"],
}

_REGISTERED = False


def register_fonts() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    for names in _FONT_FILES.values():
        for name in names:
            for d in (_ASSET_FONTS, Path(r"C:\Windows\Fonts"), Path("/Library/Fonts"), Path("/usr/share/fonts")):
                p = d / name
                if p.exists():
                    try:
                        font_manager.fontManager.addfont(str(p))
                    except Exception:
                        pass
                    break
    _REGISTERED = True


def font_stack(serif: bool = True) -> list[str]:
    register_fonts()
    primary = "Carto Serif SC" if serif else "Carto Sans SC"
    return [primary, "Times New Roman", "DejaVu Serif" if serif else "DejaVu Sans"]


@dataclass(frozen=True)
class Theme:
    name: str = "journal"
    paper: str = "#FFFFFF"
    ink: str = "#1D1D1B"
    ink_soft: str = "#4A4A46"
    ink_faint: str = "#8A8A84"
    rule: str = "#2B2B28"
    rule_faint: str = "#B9B7AE"
    water: str = "#BBD7E4"
    water_deep: str = "#4C8FAE"
    land: str = "#F4F1E9"
    green: str = "#A9C4A2"
    urban: str = "#D8D3C8"
    accent: str = "#B03A2E"
    highlight: str = "#F2C14E"
    # typography (points)
    title_size: float = 15.5
    subtitle_size: float = 9.2
    panel_size: float = 10.0
    label_size: float = 7.8
    small_size: float = 7.0
    tiny_size: float = 6.2
    caption_size: float = 7.6
    # geometry (mm)
    margin: float = 8.0
    panel_gap: float = 2.4
    hairline: float = 0.6
    frame: float = 0.8
    halo: float = 2.2

    def rc(self) -> dict:
        return {
            "font.family": font_stack(True),
            "font.size": self.label_size,
            "text.color": self.ink,
            "axes.edgecolor": self.rule,
            "axes.linewidth": self.frame,
            "axes.labelcolor": self.ink,
            "axes.facecolor": "none",
            "xtick.color": self.ink_soft,
            "ytick.color": self.ink_soft,
            "xtick.labelsize": self.tiny_size,
            "ytick.labelsize": self.tiny_size,
            "xtick.major.width": self.hairline,
            "ytick.major.width": self.hairline,
            "xtick.major.size": 1.8,
            "ytick.major.size": 1.8,
            "grid.color": self.rule_faint,
            "grid.linewidth": 0.35,
            "legend.frameon": False,
            "figure.facecolor": self.paper,
            "savefig.facecolor": self.paper,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "dejavuserif",
        }

    def serif(self) -> list[str]:
        return font_stack(True)

    def sans(self) -> list[str]:
        return font_stack(False)


THEMES = {
    "journal": Theme(name="journal"),
    "atlas": Theme(
        name="atlas",
        title_size=17.0,
        ink="#22201C",
        paper="#FCFBF7",
        land="#F1EDE2",
        water="#B9D2DC",
        rule="#2E2A24",
    ),
    "night": Theme(
        name="night",
        paper="#101720",
        ink="#EDE9DF",
        ink_soft="#C3BDB0",
        ink_faint="#857F73",
        rule="#D9D2C4",
        rule_faint="#4A5460",
        land="#1A232E",
        water="#16394D",
        water_deep="#2C6E8A",
        green="#25402F",
        urban="#2A3138",
    ),
}


def get_theme(name: str = "journal") -> Theme:
    return THEMES[name]


# Paper sizes (mm) -----------------------------------------------------------
PAPER = {
    "single": (90.0, 110.0),
    "1.5col": (140.0, 120.0),
    "double": (180.0, 150.0),
    "a4": (210.0, 297.0),
    "slide": (338.7, 190.5),
    "square": (160.0, 160.0),
}

MM = 1 / 25.4


def figsize(paper: str = "double", scale: float = 1.0, height: float | None = None):
    w, h = PAPER[paper]
    if height is not None:
        h = height
    return (w * scale * MM, h * scale * MM)


def apply_theme(theme: Theme | None = None) -> Theme:
    theme = theme or THEMES["journal"]
    mpl.rcParams.update(theme.rc())
    return theme
