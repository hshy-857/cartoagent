# PyQGIS × Figma Dual-Engine Workflow

To match the publication quality of top-tier GIS journals (*Nature Geoscience*, *Remote Sensing of Environment*, *Earth-Science Reviews*) and the 15-PDF reference collection, `cartography-studio` separates **geospatial cartographic rendering (PyQGIS)** from **editorial vector layout and typography (Figma)**.

---

## Stage 1 · Headless PyQGIS Spatial Rendering (`cartoagent.qgis_engine`)

Use PyQGIS (`carto qgis-render <spec.json>` or `QgisMapJob`) for all geospatial map panels:

1. **Authentic CRS & Projections**:
   - Regional / urban scale: metric UTM zone (`EPSG:32647` for Hengduan, `EPSG:32651` for Shanghai).
   - Macro national / continental locator: Albers Equal-Area Conic (`+proj=aea +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +datum=WGS84 +units=m +no_defs`).
   - Always pass `dstNodata` when warping rasters so rotated bounds never leave dark rims.

2. **Terrain & Hydrology Craft**:
   - **4-azimuth Swiss hillshade** (`315°`, `270°`, `355°`, `60°` + ambient gorge slope shading) blended over the hypsometric pseudocolor DEM via `QPainter.CompositionMode_Multiply` (`opacity 0.50–0.60`).
   - **Chaikin corner-cutting (`chaikin_smooth`)** on D8-traced stream polylines to eliminate raster stair-stepping.
   - **Curved river labels**: use `Qgis.LabelPlacement.Curved` along simplified smooth guide curves (`Carto Serif SC` italic, `#134A65`, `0.80 mm` white buffer halo).

3. **Urban, Choropleth & Boundary Effects**:
   - **Cased roads**: use `QgsRuleBasedRenderer` with `setUsingSymbolLevels(True)` (pass 0 = all casings, pass 10+ = fills by hierarchy) so street intersections fuse seamlessly.
   - **Shoreline inner glow**: apply `effects: {"kind": "coastal_inner_glow"}` (`QgsInnerGlowEffect`) on water bodies.
   - **Study-area outer glow**: apply `effects: {"kind": "boundary_outer_glow"}` (`QgsOuterGlowEffect`) on locator study boxes.
   - **Bivariate / Choropleth grids**: classify hex colours into a column (`fill_hex`) and render via `QgsCategorizedSymbolRenderer` so map swatches and `.qgz` legends match 1:1.

4. **Standard Journal Coordinate Frames (`QgsLayoutItemMapGrid`)**:
   - Set `LongitudeOnly` on Top/Bottom edges and `LatitudeOnly` (`BoundaryDirection` vertical text) on Left/Right edges so curved meridians never collide with latitude labels at map corners.
   - Use `exterior_ticks` for overview/atlas panels and `zebra` for zoomed study-area hero panels.
   - Export 450 DPI `_framed.png`, `_canvas.png`, editable `_layers.svg` (`AlwaysText`), `_vector.pdf`, and standalone `.qgz`.

---

## Stage 2 · Figma Design System & Editorial Composition (`cartoagent.figma_bridge` + Figma MCP)

1. **Export Design Tokens & Clean SVGs**:
   ```powershell
   python -m cartoagent.cli figma-tokens --out gallery\figma
   ```
   Always run `sanitize_svg_for_figma()` on Matplotlib/QGIS SVGs so `<svg>` carries explicit pixel `width`, `height`, `viewBox`, and literal hex colours (never `currentColor`).

2. **Figma Foundations & Reusable Components**:
   - Typefaces: **`Noto Serif SC`** (`Regular` / `SemiBold` / `Bold`) for display titles, section headers, panel badges `(a)(b)(c)`, and captions; **`Noto Sans SC`** (`Regular` / `Medium` / `Bold`) for map metrics, legends, kickers, and source lines.
   - Variable collections: `Carto Primitives`, `Carto Color` (semantic aliases with explicit `TEXT_FILL`, `FRAME_FILL`, `STROKE_COLOR` scopes), and `Carto Layout` (`6 px/mm` scale: `180×150 mm` double plate = `1080×900 px`).
   - Reusable components: `Carto/PlateHeader`, `Carto/PlateFooter`, `Carto/SectionTitle`, `Carto/PanelBadge`, `Carto/MetricRow`, `Carto/NorthArrow`.

3. **Discrete Panel Upload & Auto-Layout Assembly**:
   - Never upload a flattened whole-plate screenshot into Figma.
   - Size target image slots to the **exact aspect ratio** of each PyQGIS `_framed.png` panel, then upload discrete map renders and profile sub-charts via `upload_assets` (`scaleMode: "FIT"`).
   - Build all headers, `(a)(b)(c)` badges, legends, 3×3 bivariate matrices, composition bars, metric tables, reading cards, captions, and source lines as live editable Figma Auto-Layout nodes bound to design variables.

---

## Stage 3 · Strict Artist & Visual Audit (`cartoagent.audit`)

Before delivery, run both checks:

1. **Artist-level check (`audit_plate(plate)`)**:
   - Every visible `Text` artist ≥ `5.2 pt`;
   - Zero pairwise `Text` pixel bounding-box overlaps (`text-collision`);
   - Zero canvas edge clipping (`text-clipped`);
   - Every high-zorder legend/symbol patch has contrast ratio ≥ `1.22` against paper (`invisible-symbol` guard).
2. **Exported image check (`python -m cartoagent.cli audit <files> --strict`)**:
   - Print resolution ≥ `2000 px` width (`300+ dpi`), clean outer margins, balanced interior ink density, and rich colour quantisation.
   - In Figma, inspect `await frame.screenshot({ scale: 2 })` to confirm zero text clipping, zero overlapping Auto-Layout rows, and verified `Noto Serif SC` / `Noto Sans SC` font bindings.
