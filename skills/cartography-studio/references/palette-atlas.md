# Palette atlas

Distilled from the reference collection. Hex values are the shipped defaults;
every palette can be resampled with `.classes(n)` or `.cmap()`.

## verdant  ·  sequential

`#C7E8C0`  `#A2D39D`  `#2BA25E`  `#006D2C`

- use: single-variable choropleth, vegetation, suitability
- source: 四级绿阶 palette sheet #02

## violet  ·  sequential

`#F0EAF8`  `#D2C1EB`  `#9B7CCC`  `#5E3EA1`

- use: cool sequential, density, intensity
- source: 四级紫阶 palette sheet #04

## ocean  ·  sequential

`#EAF2F8`  `#C2D8E8`  `#74A3C4`  `#2E6C96`  `#173F5F`

- use: water, precipitation, cold quantitative ramps
- source: reference collection

## terracotta  ·  sequential

`#FBF0E4`  `#F0D2B4`  `#DCA06D`  `#B96A3C`  `#7E3B1F`

- use: warm sequential, drought, heat, soil
- source: reference collection

## sand  ·  sequential

`#FAF7EE`  `#EFE6CF`  `#DCC79B`  `#BE9E68`  `#8A6A3C`

- use: neutral sequential, elevation tints, backgrounds
- source: reference collection

## slate  ·  sequential

`#F2F4F5`  `#D5DBDE`  `#A7B3B9`  `#6E7F88`  `#3C4A52`

- use: neutral greys for context layers
- source: reference collection

## plum  ·  sequential

`#F7EDF3`  `#E8C9DC`  `#C98BB0`  `#96517E`  `#5E2C4E`

- use: magenta sequential, land-surface anomalies
- source: reference collection

## redblue  ·  diverging

`#E87C79`  `#4A627A`  `#F0D0D1`  `#A7B2C8`  `#F7F7F7`

- use: trend / anomaly with neutral midpoint
- source: 红蓝五色 palette sheet #03

## rdbu  ·  diverging

`#B2182B`  `#D6604D`  `#F4A582`  `#FDDBC7`  `#F7F7F7`  `#D1E5F0`  `#92C5DE`  `#4393C3`  `#2166AC`

- use: classic red-blue diverging, softened
- source: reference collection

## tealorange  ·  diverging

`#0B6E6E`  `#5FA8A2`  `#D9E8E4`  `#F6E3C4`  `#E0A458`  `#A85C1E`

- use: color-blind-safe diverging alternative
- source: reference collection

## hypsometric  ·  terrain

`#2F6B4F`  `#5E8F5C`  `#96B26F`  `#C9CE8E`  `#E4D7A4`  `#DDB983`  `#C99465`  `#A9714F`  `#8A5A45`  `#EFEAE3`

- use: elevation tints, atlas terrain
- source: reference collection

## hypsometric_arid  ·  terrain

`#3E6B57`  `#7C9A63`  `#B3B97C`  `#D9CE9A`  `#E8D3A4`  `#DDB27E`  `#C98A5C`  `#A9633F`  `#E9E3D8`

- use: arid mountain belts
- source: reference collection

## landcover  ·  categorical

`#F5E9A8`  `#BFE3E0`  `#2E7D4F`  `#8FBF6A`  `#D9C56A`  `#2F6FA8`  `#C0504D`  `#D9A7A0`  `#9C8AC4`

- use: land cover / land use
- source: land-use panel, locator figure

## qualitative  ·  categorical

`#4E79A7`  `#F28E2B`  `#59A14F`  `#E15759`  `#76B7B2`  `#EDC948`  `#B07AA1`  `#FF9DA7`  `#9C755F`  `#BAB0AC`

- use: generic categories (muted tableau)
- source: reference collection

## urban  ·  categorical

`#D8D3C8`  `#B9B3A5`  `#8E8778`  `#6A6355`  `#3F3A31`

- use: figure-ground building tints
- source: reference collection

## bivariate · risk_resilience

rows = A high → low, columns = B low → high

- `#C85A59`  `#985356`  `#574249`
- `#E4ACAD`  `#AD9EA5`  `#62808B`
- `#E8E8E8`  `#B0D5DE`  `#65ACBE`

## bivariate · density_green

rows = A high → low, columns = B low → high

- `#B34A44`  `#9C6A62`  `#5E7F6A`
- `#D89C8B`  `#C3B7A4`  `#8FAE97`
- `#F0E6D8`  `#CDE0D2`  `#9BC7AC`

## Rules

- Sequential ramps: magnitude only, light → dark.
- Diverging: symmetric range, neutral midpoint, never for skewed data.
- Bivariate: exactly 3×3, keep row/column semantics constant across figures.
- Categorical: max 8 hues; run a deuteranopia check before shipping.
- Terrain: keep saturation moderate; let hillshade carry the relief.