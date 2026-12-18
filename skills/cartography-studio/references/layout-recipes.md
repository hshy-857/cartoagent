# Layout recipes

All rects are `(x, y, w, h)` normalized to the plate **map area** with origin bottom-left.
`wfrac` is computed from the projected data aspect:

```python
wfrac = (plate.map_area[3] * data_aspect) / plate.map_area[2]
```

## A. Relief atlas

```
+--------------------------------------------------+
| kicker / title / subtitle                         |
+---------------------------+----------------------+
|                           |  elevation colorbar  |
|      terrain map          |  A–A' profile        |
|      (aspect-true)        |  legend              |
|                           |  morphometry         |
|  scale  N                 |  altitudinal belts   |
+---------------------------+----------------------+
| caption                                           |
| source                                            |
+--------------------------------------------------+
```

- map `[0, 0, wfrac, 1]`, side `[wfrac + 0.024, 0, 1 - wfrac - 0.024, 1]`
- header 31 mm, footer 18.5 mm
- terrain: hypsometric + two-scale hillshade + 400–500 m contours + drainage network
- profile: filled section, y-ticks 1000/3000/5000, x-ticks in degrees
- optional: vertical vegetation belt diagram (4–5 bands)

## B. Figure-ground city

```
+---------------------------+----------------------+
|                           |  locator inset       |
|   buildings / roads /     |  metrics             |
|   water / parks           |  legend              |
|   (1:25 000)              |  reading note        |
|  scale  N                 |                      |
+---------------------------+----------------------+
```

- map `[0.05, 0, wfrac, 1]` (left gutter 5 % for latitude labels)
- side `[0.05 + wfrac + 0.024, 0, ...]`
- buildings `#D6D1C6`, roads white `#FBF9F3` with `#C9C2B2` casing, water `#CADFE8`,
  parks `#CBDCC4`
- locator inset: full extract roads + water + red extent rectangle
- metrics: building density, road density, water share, green share, building count

## C. Bivariate grid

```
+---------------------------+----------------------+
|                           |  3x3 legend + %      |
|   500 m grid cells        |  composition bars    |
|   red -> green matrix     |  reading             |
|  scale  N                 |  method              |
+---------------------------+----------------------+
```

- 500 m cells; white 0.35 pt edges; water cells 50 %+ masked in `#CADFE8`
- breakpoints must be stated in the source line (e.g. 8 %/18 % and 2 %/8 %)
- 3×3 legend: rows = density high→low, columns = green low→high
- show the share of cells in each class inside the swatches

## D. Locator triptych (journal)

```
+----------------+-------------------------+
| (a) overview   |                         |
+----------------+      (c) main map       |
| (b) terrain    |      + inset + pie      |
+----------------+-------------------------+
| caption                                 |
+-----------------------------------------+
```

- (a) `[0, 0.52, 0.34, 0.48]`, (b) `[0, 0, 0.34, 0.48]`, (c) `[0.36, 0, 0.64, 1]`
- panel letters `(a)(b)(c)` serif 10 pt inside top-left
- shared scale only on the main panel; locator uses a simple 0–500–1000 km bar
- connectors: dashed 0.6 pt from locator rectangle to main frame

## E & J. Methods & Deep Learning Architecture (`cartoagent.dl_arch`)

```
+-------------------------------------------------------------------+
| kicker / title / subtitle                                         |
+-------------------------------------------------------------------+
| [Stage I Chevron]  -->  [Stage II Chevron]  -->  [Stage III]      |
+-------------------------------------------------------------------+
| (a) Macro Architecture Pipeline (2.5D cuboids, frustums, skips)   |
|     [RS/3D Thumb] -> [E1..E4 Pyramids] ==(skip)==> [D3..D1] -> Y  |
+-------------------------\---------------------\-------------------+
| (b) Micro Block Zoom 1   \  (c) Micro Block Zoom 2 (Attention/    |
|     (VSS / 3D Voxel /     \     LoRA / Contrastive Sphere)        |
|      4-Dir Cross-Scan)     \                                      |
+-------------------------------------------------------------------+
| Legend: [2.5D Tensor] [Frustum] [+] [x] [C] [Frozen] [Trainable]  |
+-------------------------------------------------------------------+
```

- Always construct via `plate, cv = make_dl_plate(width_mm=180.0, canvas_h_mm=114.0)` or declarative `carto dl-render <spec.json>`.
- Never draw plain text-box flowcharts: require `>= 3` geometric tensor primitives (`cuboid`, `voxel_cube`, `frustum`, `token_strip`, `matrix_grid`, `cross_scan_grid`), domain visual thumbnails (`rs_rgb`, `dem_relief`, `sar_speckle`, `seg_mask`, `point_cloud`, `gaussian_align`, `radial_embed`), circular math operators (`+`, `×`, `−`, `C`, `S`), rounded-elbow orthogonal wires, and a bottom `Legend` bar.
- Full API & archetype catalog (`J1`–`J6`): see `references/dl-architecture-spec.md` and `docs/dl-architecture-dna.md`.
