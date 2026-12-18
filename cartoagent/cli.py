"""Command line interface: carto palettes | audit | gallery | theme | qgis-info | qgis-render | figma-tokens."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from .audit import audit_image
from .dl_arch import render_dl_spec
from .figma_bridge import export_figma_design_tokens, sanitize_svg_for_figma
from .palettes import PALETTES
from .qgis_engine import find_qgis_python, find_qgis_root, run_qgis_spec, world_basemap_gpkg
from .theme import get_theme


def cmd_palettes(args):
    for name, p in PALETTES.items():
        if args.kind and p.kind != args.kind:
            continue
        print(f"{name:16} {p.kind:12} {' '.join(p.colors)}")
    if not args.kind:
        print("\nbivariate: risk_resilience, density_green")


def cmd_audit(args):
    failed = False
    for p in args.paths:
        rep = audit_image(p, strict=args.strict)
        print(rep.text())
        print()
        if not rep.ok:
            failed = True
    if failed and args.strict:
        raise SystemExit(1)


def cmd_gallery(args):
    root = Path(__file__).resolve().parents[1]
    scripts = sorted((root / "examples").glob("*.py"))
    for s in scripts:
        if args.only and not any(k in s.name for k in args.only):
            continue
        print(f"- rendering {s.name} -")
        subprocess.run([sys.executable, str(s)], check=True)


def cmd_theme(args):
    t = get_theme(args.name)
    print(f"theme {t.name}: paper={t.paper} ink={t.ink} rule={t.rule} water={t.water}")
    print(f"  title {t.title_size}pt / label {t.label_size}pt / caption {t.caption_size}pt")
    print(f"  margin {t.margin}mm / gap {t.panel_gap}mm / frame {t.frame}pt")


def cmd_qgis_info(_args):
    root = find_qgis_root()
    py = find_qgis_python()
    world = world_basemap_gpkg()
    print(f"QGIS root:      {root}")
    print(f"QGIS Python:    {py}")
    print(f"World basemap:  {world}")


def cmd_qgis_render(args):
    res = run_qgis_spec(args.spec, args.out)
    print(f"Rendered QGIS spec: {args.spec}")
    if "results" in res:
        for r in res["results"]:
            print(f"  - {r['job_id']}: {r['framed_png']} | {r['qgz_path']}")
    else:
        print(f"  - {res['job_id']}: {res['framed_png']} | {res['qgz_path']}")


def cmd_figma_tokens(args):
    out = export_figma_design_tokens(args.out)
    print(f"Exported Figma design tokens & vector symbols to: {out}")
    if args.svgs:
        for s in args.svgs:
            p = sanitize_svg_for_figma(s)
            print(f"  sanitized SVG for Figma: {p}")


def cmd_dl_render(args):
    failed = False
    for spec_path in args.specs:
        res = render_dl_spec(spec_path, out_dir=args.out, dpi=args.dpi)
        print(f"Rendered DL architecture: {res['id']}")
        print(f"  PNG: {res['png']}")
        print(f"  PDF: {res['pdf']}")
        print(f"  SVG: {res['svg']}")
        print(res["audit_text"])
        img_rep = audit_image(res["png"], strict=args.strict)
        print(img_rep.text())
        print()
        if not res["audit_ok"] or not img_rep.ok:
            failed = True
    if failed and args.strict:
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="carto", description="Publication-grade QGIS x Figma cartography toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("palettes", help="list the design-system palettes")
    p.add_argument("--kind", choices=["sequential", "diverging", "categorical", "terrain"])
    p.set_defaults(func=cmd_palettes)

    p = sub.add_parser("audit", help="audit exported images")
    p.add_argument("paths", nargs="+")
    p.add_argument("--strict", action="store_true", help="exit non-zero on FAIL findings")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("gallery", help="render the example plates")
    p.add_argument("--only", nargs="*", default=None)
    p.set_defaults(func=cmd_gallery)

    p = sub.add_parser("theme", help="inspect a theme")
    p.add_argument("name", nargs="?", default="journal")
    p.set_defaults(func=cmd_theme)

    p = sub.add_parser("qgis-info", help="inspect detected local QGIS / PyQGIS installation")
    p.set_defaults(func=cmd_qgis_info)

    p = sub.add_parser("qgis-render", help="execute a headless PyQGIS map or batch JSON spec")
    p.add_argument("spec", help="path to QGIS job or batch JSON file")
    p.add_argument("--out", default=None, help="optional output result JSON path")
    p.set_defaults(func=cmd_qgis_render)

    p = sub.add_parser("figma-tokens", help="export Figma design tokens and sanitize SVGs for Figma")
    p.add_argument("--out", default="examples/output/figma", help="output directory for Figma tokens")
    p.add_argument("--svgs", nargs="*", default=None, help="optional SVG files to sanitize for Figma")
    p.set_defaults(func=cmd_figma_tokens)

    p = sub.add_parser("dl-render", help="render declarative Deep Learning architecture JSON spec(s) with strict audit")
    p.add_argument("specs", nargs="+", help="path(s) to DL architecture JSON spec file(s)")
    p.add_argument("--out", default="examples/output", help="output directory for PNG/PDF/SVG deliverables")
    p.add_argument("--dpi", type=int, default=300, help="raster export DPI (default: 300)")
    p.add_argument("--strict", action="store_true", help="exit non-zero if DL or image audit fails")
    p.set_defaults(func=cmd_dl_render)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
