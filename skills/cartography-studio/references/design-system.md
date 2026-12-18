# Design system

Values are derived from the reference collection: Chinese journal plates, Nature/Science
locator figures, Geoscience Frontiers map plates and the palette sheets in
top-tier journal reference plates.

## 1. Paper and grid

| Preset | Size (mm) | Typical use |
|---|---|---|
| `single` | 90 × 110 | one-column journal figure |
| `1.5col` | 140 × 120 | two-column figure, small plate |
| `double` | 180 × 150 | atlas plate, research figure |
| `A4` | 210 × 297 | report page / poster module |
| `slide` | 338.7 × 190.5 | 16:9 slide |

Spacing:

- outer margin 8 mm (never < 6 mm)
- header 30–32 mm (kicker 3.4 mm, title 8.7 mm, subtitle 6.2 mm, rule 4 mm)
- footer 18–20 mm (caption at 10.5 mm, source at 5.2 mm)
- panel gap 2.4 mm (2–3 mm)
- neatline offset 3 mm, double hairline 0.4 pt

## 2. Type

| Role | Family | Size | Notes |
|---|---|---|---|
| Kicker | Carto Sans SC Bold | 6.7 pt | uppercase Latin, accent colour |
| Title | Carto Serif SC | 15.5–17 pt | one line, ≤ 18 Chinese chars |
| Subtitle | Carto Serif SC | 9.2 pt | Chinese + English separated by ` | ` |
| Panel letter | Carto Serif SC | 10 pt | `(a)`, top-left inside frame |
| Map label | Carto Sans SC | 5.8–7.2 pt | halo 1.8–2.2 pt |
| Water name | Carto Serif SC italic | 7–8 pt | blue-grey `#1F5B74` |
| Legend | Carto Sans SC | 5.6–6.4 pt | swatch 2.6–3.0 mm |
| Caption | Carto Serif SC | 7.9 pt | wrap at 54 CJK chars |
| Source | Carto Sans SC | 6.2 pt | faint ink |

Ink: `#1D1D1B` (never `#000000`), soft `#4A4A46`, faint `#8A8A84`, rule `#2B2B28`.

## 3. Line and fill weights

| Element | Weight | Colour |
|---|---|---|
| Neatline | 0.4 pt | `#B9B7AE` |
| Map frame | 0.8 pt | `#2B2B28` |
| Graticule | 0.3 pt dashed (1,3) | `#6B6558` at 22–25 % |
| Contour minor | 0.20 pt | `#6E4A35` at 20 % |
| Contour major | 0.40 pt | `#5E3B28` at 40 % |
| River trunk | 1.0–1.2 pt | `#2C6480` + 0.35 pt light core |
| Road casing | +0.55 pt | `#C9C2B2` |
| Building edge | 0.18 pt | `#BDB6A7` |
| Leader line | 0.40 pt | `#5A5449` |

## 4. Furniture specifications

### Scale bar
- Alternating black/white blocks, 4–5 mm wide, 1.2–1.6 mm tall.
- Lengths: 1, 2, 5, 10, 20, 30, 50 km (round numbers only).
- Labels above the bar, 6.2 pt; unit after the last label with 1.4 mm gap.
- Ratio text `1 : 25 000` optional, 4.6 pt, below the bar.

### North arrow
- Needle style: dark upper triangle, white lower triangle, small centre dot.
- Height 5.8–7.2 mm (0.06–0.072 of axes height), `N` above in 7.4 pt bold.
- Place 12–18 mm from the top-right corner, inside the frame.

### Graticule
- Labels on top and right (or left), outside the frame, 6.0–6.8 pt.
- Format `121.5°E`, `31.25°N`; 1–2 decimals depending on extent.
- Interior lines dashed, 22–25 % opacity. Never draw a full graticule over a busy basemap.

### Legend
- Title `图例 · Legend`, 6.4 pt serif.
- Items: patch for areas, line for networks, dot/ring/triangle for points.
- Row height 3.4–4.0 mm; swatch 2.6–3.0 mm.
- Order: by hierarchy or by value (high → low), never alphabetically.
- Maximum 7 items per legend; split into two columns beyond that.

## 5. Colour rules

- Sequential: 4–5 classes; light → dark; never reverse without reason.
- Diverging: odd number of classes, neutral midpoint, symmetric value range.
- Bivariate: 3×3, rows = variable A (high → low), columns = variable B (low → high).
- Categorical: ≤ 8 hues, equal lightness range, colour-blind checked.
- Terrain: hypsometric ramp + hillshade multiply (0.5–0.6) + snow whitening above the
  snowline; keep valley greens and ridge browns desaturated.

Contrast: adjacent classes ≥ 1.25; label over fill ≥ 3.0.

## 6. Label placement

- Water: follow the channel, rotate to the local flow direction, italic serif.
- Peaks: triangle marker + name + elevation on two lines; leader only if offset > 8 mm.
- Cities: open circle + sans label; rank by population/class.
- Districts: sans, letterspaced +8 %, no marker.
- Never place a label over a legend, scale bar, north arrow or the neatline.
