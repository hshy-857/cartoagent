"""cartoagent - publication-grade QGIS x Figma thematic cartography & DL architecture toolkit."""
__version__ = "0.3.0"
from .theme import Theme, get_theme, THEMES
from .palettes import PALETTES, palette, bivariate
from .qgis_engine import QgisMapJob, find_qgis_root, find_qgis_python, run_qgis_spec
from .figma_bridge import export_figma_design_tokens, sanitize_svg_for_figma
from .dl_arch import DLCanvas, DL_ZONES, make_dl_plate, render_dl_spec, export_dl_figma_symbols
from .audit import audit_plate, audit_dl_plate, audit_image

__all__ = [
    "Theme",
    "get_theme",
    "THEMES",
    "PALETTES",
    "palette",
    "bivariate",
    "QgisMapJob",
    "find_qgis_root",
    "find_qgis_python",
    "run_qgis_spec",
    "export_figma_design_tokens",
    "sanitize_svg_for_figma",
    "DLCanvas",
    "DL_ZONES",
    "make_dl_plate",
    "render_dl_spec",
    "export_dl_figma_symbols",
    "audit_plate",
    "audit_dl_plate",
    "audit_image",
]
