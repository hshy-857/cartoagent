---
name: cartography-studio
description: Produce publication-grade GIS thematic maps, SCI multi-scale study-area triptychs, and atlas plates by combining headless PyQGIS spatial rendering (multi-directional hillshade, shoreline/boundary glow, symbol-level cased roads, curved PAL river labels, zebra/tick coordinate grids, .qgz export) with Figma editorial design systems (Variables, Noto Serif/Sans SC styles, reusable Auto-Layout cartographic components) and a strict artist/pixel quality gate.
---

# Cartography Studio (PyQGIS × Figma Open-Source Edition)

A dual-engine publication mapping skill powered by the `cartoagent` Python package (`carto` CLI):

1. **PyQGIS (`cartoagent.qgis_engine`)** for authentic GIS projections, 4-azimuth Swiss relief Multiply blending, shoreline inner glow, boundary outer glow, symbol-level cased road fusion, curved PAL river labels, Zebra/exterior-tick coordinate frames, and standalone `.qgz` project delivery.
2. **Figma (`cartoagent.figma_bridge` + Figma MCP)** for Auto-Layout editorial composition, Design System Variables, `Carto Serif SC` / `Carto Sans SC` (`Noto Serif/Sans SC`) typography hierarchy, reusable legends, 3×3 bivariate matrices, and interactive vector polish.
3. **Strict Quality Gate (`cartoagent.audit`)** for deterministic text-collision, font-floor (`>= 5.2 pt`), swatch-contrast (`>= 1.22`), and high-DPI margin verification.

## Non-negotiable rules

1. **GIS maps render in PyQGIS, editorial layout refines in Plate / Figma.** Check PyQGIS availability with `carto qgis-info` (or `python -m cartoagent.cli qgis-info`). Do not fake curved projections, road intersections, or curved river labels with plain Matplotlib approximations when PyQGIS is available.
2. **Never ship defaults.** No rainbow/`jet` ramps, no pure `#000000` ink, no unstyled GIS legends.
3. **Aspect ratio = projected data aspect.** Size every Plate/Figma map slot to the exact pixel aspect ratio of the PyQGIS `_framed.png` output (`scaleMode: "FIT"`). Never stretch a map.
4. **Unambiguous analytical profiles.** For topographic cross-sections (`A—A'`), use a clean single-layer shaded terrain profile (`0` to `elev`) aligned to verified DEM valley/ridge coordinates; never overlap two semi-transparent fills that create false subsurface strata bands.
5. **Complete cartographic furniture:** round-number metric scale bar, compass needle north arrow, projected exterior graticule (`LongitudeOnly` on Top/Bottom, vertical `LatitudeOnly` on Left/Right), ordered high-contrast legend, and full data/CRS/cartographer source line.
6. **Typography & contrast floors:** every map/legend text `>= 5.2 pt`; every light swatch on light paper MUST carry a high-contrast border stroke (contrast `>= 1.22`).
7. **Always audit before delivery:** run `audit_plate(plate)` and `carto audit <output.png> --strict`, targeting `>= 92/100` and **zero `FAIL` findings**.

## Workflow

Read `references/qgis-figma-workflow.md`, `references/design-system.md`, `references/layout-recipes.md`, `references/palette-atlas.md`, and `references/qa-rubric.md`.

### 1. Choose an archetype (`A`–`J`)

| Archetype | Typical GIS / Scientific Use | Open-Source Example / Reference |
|---|---|---|
| **A. Relief atlas** | Mountain physiography, DEM + contours + single-layer transect + vertical belts | `examples/07_gis_qgis_relief_plate.py` |
| **B. Figure-ground** | Urban morphology, buildings, symbol-level cased roads, locator | `references/layout-recipes.md` (§B) |
| **C. Bivariate grid** | Two-variable spatial coupling (3×3 matrix + composition bars) | `references/layout-recipes.md` (§C) |
| **D. SCI Locator triptych** | Multi-scale `(a)` Albers macro + `(b)` regional + `(c)` zebra core | `references/layout-recipes.md` (§D) |
| **E. Methods framework** | Hybrid physics-AI workflow & MoE methodology diagrams | `examples/05_dl_physics_moe_j6.py` |
| **F. Choropleth** | Administrative statistics, explicit missing-data class, Top-N bars | `examples/06_gis_choropleth_map.py` |
| **G. Land cover** | Categorical land use / land cover with class table | `examples/samples/SOURCE_DATA_CHECKLIST.md` |
| **H. Points** | Sampling stations, hazards, multi-variate point symbols | `examples/samples/SOURCE_DATA_CHECKLIST.md` |
| **I. Flow / network** | OD flows, transport and logistics networks | `examples/samples/SOURCE_DATA_CHECKLIST.md` |
| **J. Deep learning architecture** | ISPRS-grade 2.5D/3D neural network diagrams (`J1`–`J6`) | See `skills/dl-architecture-studio/SKILL.md` |

### 2. Prepare spatial layers & render via headless PyQGIS
- Project regional/urban panels to metric UTM and national/continental locators to Albers Equal-Area Conic.
- Chain D8 river segments and smooth with `chaikin_smooth(..., iterations=3)`; orient curved PAL river label guides downstream (`NW -> SE`, `dx > 0`) so curved labels read naturally top-to-bottom.
- Build a `QgisMapJob` JSON spec and execute:
  ```bash
  python -m cartoagent.cli qgis-render path/to/qgis_job.json
  ```
- Inspect `_framed.png` visually and retain the generated `.qgz` project file.

### 3. Export Figma tokens, compose plate & run strict dual audit
```bash
python -m cartoagent.cli figma-tokens --out examples/output/figma
python -m cartoagent.cli audit path/to/final_plate.png --strict
```
Ensure `audit_plate(plate)` and `carto audit --strict` both pass with zero `FAIL` items, and visually inspect the rendered PNG before delivery.
