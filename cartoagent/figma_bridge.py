"""Figma Design System bridge, clean SVG sanitizer, and plate manifest packager.

Bridges `cartoagent` + `PyQGIS` outputs into Figma via:
  1. Structured Design Tokens (`design_tokens.json`) mapping themes, 15+ palettes,
     3x3 bivariate matrices, paper presets, spacing, and editorial typography.
  2. SVG sanitization (`sanitize_svg_for_figma`) fixing units (`pt`/`mm` -> `px`),
     `viewBox`, and `currentColor` gotchas so `figma.createNodeFromSvg` and
     `upload_assets` import clean editable vector trees.
  3. Standalone vector SVG cartographic symbols & analytical sub-charts.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

from . import palettes
from .theme import PAPER, THEMES


def _unit_to_px(val_str: str, dpi: float = 96.0) -> float | None:
    m = re.match(r"^\s*([0-9.]+)\s*(px|pt|mm|cm|in)?\s*$", val_str or "")
    if not m:
        return None
    v = float(m.group(1))
    u = (m.group(2) or "px").lower()
    if u == "px":
        return v
    if u == "pt":
        return v * (dpi / 72.0)
    if u == "mm":
        return v * (dpi / 25.4)
    if u == "cm":
        return v * (dpi / 2.54)
    if u == "in":
        return v * dpi
    return v


def sanitize_svg_for_figma(svg_path: str | Path, out_path: str | Path | None = None, target_width_px: float | None = None) -> Path:
    """Ensure explicit pixel `width`, `height`, and `viewBox`, and replace `currentColor`."""
    src = Path(svg_path)
    dst = Path(out_path) if out_path else src
    raw = src.read_text(encoding="utf-8")
    raw = raw.replace("currentColor", "#1D1D1B")

    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(raw)

    vb = root.attrib.get("viewBox")
    w_px = _unit_to_px(root.attrib.get("width", ""))
    h_px = _unit_to_px(root.attrib.get("height", ""))

    if vb:
        parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
        if len(parts) == 4:
            if w_px is None:
                w_px = parts[2]
            if h_px is None:
                h_px = parts[3]
    elif w_px and h_px:
        root.attrib["viewBox"] = f"0 0 {w_px:.2f} {h_px:.2f}"

    if target_width_px and w_px and h_px:
        scale = target_width_px / w_px
        w_px = target_width_px
        h_px = h_px * scale

    if w_px and h_px:
        root.attrib["width"] = f"{w_px:.2f}"
        root.attrib["height"] = f"{h_px:.2f}"

    dst.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=False)
    dst.write_bytes(xml_bytes)
    return dst


def north_arrow_svg(color: str = "#1D1D1B", accent: str = "#B03A2E", size_px: int = 48) -> str:
    h_px = int(round(size_px * 1.45))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size_px}" height="{h_px}" viewBox="0 0 64 92" fill="none">'
        f'<text x="32" y="17" text-anchor="middle" font-family="Georgia, Times New Roman, serif" '
        f'font-weight="700" font-size="17" fill="{color}">N</text>'
        f'<polygon points="32,23 17,64 32,55" fill="{color}" stroke="{color}" stroke-width="1.2" stroke-linejoin="round"/>'
        f'<polygon points="32,23 47,64 32,55" fill="#FFFFFF" stroke="{color}" stroke-width="1.2" stroke-linejoin="round"/>'
        f'<polygon points="32,86 17,64 32,55" fill="#FFFFFF" stroke="{color}" stroke-width="1.1" stroke-linejoin="round"/>'
        f'<polygon points="32,86 47,64 32,55" fill="{color}" fill-opacity="0.18" stroke="{color}" stroke-width="1.1" stroke-linejoin="round"/>'
        f'<circle cx="32" cy="55" r="2.6" fill="#FFFFFF" stroke="{accent}" stroke-width="1.2"/>'
        f'</svg>'
    )


def export_figma_design_tokens(out_dir: str | Path) -> Path:
    """Export all `cartoagent` design tokens & SVG icons for Figma Variables & Components."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    themes_dict = {}
    for name, t in THEMES.items():
        themes_dict[name] = {
            "colors": {
                "paper": t.paper,
                "ink": t.ink,
                "ink_soft": t.ink_soft,
                "ink_faint": t.ink_faint,
                "rule": t.rule,
                "rule_faint": t.rule_faint,
                "water": t.water,
                "water_deep": t.water_deep,
                "land": t.land,
                "green": t.green,
                "urban": t.urban,
                "accent": t.accent,
                "highlight": t.highlight,
            },
            "typography_pt": {
                "title": t.title_size,
                "subtitle": t.subtitle_size,
                "panel": t.panel_size,
                "label": t.label_size,
                "small": t.small_size,
                "tiny": t.tiny_size,
                "caption": t.caption_size,
            },
            "geometry_mm": {
                "margin": t.margin,
                "panel_gap": t.panel_gap,
                "hairline_pt": t.hairline,
                "frame_pt": t.frame,
            },
        }

    palettes_dict = {
        name: {"kind": p.kind, "colors": list(p.colors), "use": p.use, "source": p.source}
        for name, p in palettes.PALETTES.items()
    }
    bivariate_dict = {}
    for bname in ("risk_resilience", "density_green"):
        bv = palettes.bivariate(bname)
        bivariate_dict[bname] = {
            "rows": [list(r) for r in bv.rows],
            "labels": list(bv.labels),
            "source": bv.source,
        }

    # 1 mm at 6 px/mm (= 152.4 dpi) gives crisp 1080x900 px Figma boards for 180x150 mm double plates
    px_per_mm = 6.0
    papers_dict = {
        k: {
            "width_mm": w,
            "height_mm": h,
            "figma_width_px": round(w * px_per_mm),
            "figma_height_px": round(h * px_per_mm),
            "px_per_mm": px_per_mm,
        }
        for k, (w, h) in PAPER.items()
    }

    payload = {
        "system": "CartoAgent Publication Design System",
        "version": "0.3.0",
        "px_per_mm": px_per_mm,
        "papers": papers_dict,
        "themes": themes_dict,
        "palettes": palettes_dict,
        "bivariate": bivariate_dict,
    }
    try:
        from .dl_arch import DL_ZONES, WIRE_STYLES, export_dl_figma_symbols

        payload["dl_architecture"] = {
            "zones": {
                k: {
                    "fill": z.fill,
                    "header_fill": z.header_fill,
                    "accent": z.accent,
                    "deep": z.deep,
                    "card_fill": z.card_fill,
                }
                for k, z in DL_ZONES.items()
            },
            "wires": {
                k: {"color": w["color"], "lw_pt": w["lw"]}
                for k, w in WIRE_STYLES.items()
            },
        }
        export_dl_figma_symbols(out)
    except Exception:
        pass

    token_path = out / "design_tokens.json"
    token_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    (out / "north_arrow.svg").write_text(north_arrow_svg(), encoding="utf-8")
    return token_path


def write_plate_manifest(plate_id: str, manifest: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{plate_id}_manifest.json"
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
