# QA rubric (100 points)

Use this rubric for every plate before delivery. A plate below 85 or with any FAIL item
must be revised.

## 1. Data integrity — 15

- [ ] CRS stated in the source line and appropriate for the extent (5)
- [ ] Map aspect matches the projected extent, no stretching (4)
- [ ] Extent includes 3–5 % padding around the study area (3)
- [ ] Class breaks / thresholds documented (3)

## 2. Cartographic furniture — 20

- [ ] Scale bar with round-number length, alternating blocks, unit (5)
- [ ] North arrow, aligned to true north, inside frame (3)
- [ ] Graticule labels outside frame, top + right/left (4)
- [ ] Legend complete, ordered by data logic, units shown (5)
- [ ] Source line: data + date + projection + cartographer (3)

## 3. Typography — 15

- [ ] Title ≤ 1 line; subtitle supports it (3)
- [ ] No label collisions; no text touching frame (4)
- [ ] Map labels ≥ 5.2 pt; caption 7.5–8.5 pt (3)
- [ ] Serif display / sans labels hierarchy respected (3)
- [ ] Chinese and Latin spacing consistent (2)

## 4. Colour — 15

- [ ] Palette semantically matches data type (4)
- [ ] No rainbow / jet ramps (3)
- [ ] Adjacent class contrast ≥ 1.25 (4)
- [ ] Categorical palette colour-blind safe (2)
- [ ] Accent colour used once or twice, not everywhere (2)

## 5. Composition — 15

- [ ] Margins 6–8 mm, consistent on all sides (4)
- [ ] Panel gaps 2–3 mm, aligned edges (4)
- [ ] Header / map / footer rhythm balanced (3)
- [ ] Whitespace intentional, no dead zones (2)
- [ ] Neatline present and unobtrusive (2)

## 6. Detail craft — 10

- [ ] Halos on labels over imagery (2)
- [ ] Leader lines straight, minimal, 0.4 pt (2)
- [ ] Hairlines consistent (0.2 / 0.4 / 0.8 pt family) (2)
- [ ] Legend swatches correct geometry (patch/line/dot) (2)
- [ ] Snow / water / parks read as materials, not noise (2)

## 7. Export — 10

- [ ] PNG ≥ 300 dpi for review; PDF/SVG for delivery (4)
- [ ] Fonts embedded (pdf.fonttype 42) (3)
- [ ] File naming: `NN_topic_variant.ext` (2)
- [ ] No clipped text or elements outside the canvas (1)

## Automatic checks

```bash
python -m cartoagent.cli audit gallery/*.png --strict
python -m cartoagent.cli dl-render datasets/J_dl_arch/data/spec_rs_change_mamba.json --out gallery --strict
```

The CLI checks resolution, margins, ink coverage, palette richness and (for plates) panel
bounds, gaps, font floors, caption wrapping and source presence. For Deep Learning Network Architecture plates (`Archetype J` / `E`), `audit_dl_plate(plate)` additionally enforces ISPRS JPRS parity: `>= 3` 2.5D/3D tensor/structural primitives, domain visual thumbnails, explicit tensor dimension annotations, concise non-wall-of-text blocks (`<= 4` lines), canvas bounds integrity, and a dedicated `Legend` bar.
