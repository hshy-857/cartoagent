---
name: cartoagent-studio
description: Produce publication-grade scientific figures: (1) GIS thematic maps, SCI multi-scale study-area triptychs, relief atlases, urban figure-ground, and bivariate grids via headless PyQGIS x Figma; and (2) top-tier Deep Learning Network Architecture Diagrams (ISPRS JPRS / IEEE TGRS / CVPR style) with 2.5D feature cuboids, 3D Rubik's voxels, pyramid frustums, Frozen/Trainable vector badges, macro-to-micro zoom projections, and strict deterministic pixel-collision auditing.
---

# CartoAgent Studio (Open-Source Scientific Mapping & DL Architecture Skill)

CartoAgent unifies two specialized publication figure workflows backed by the `cartoagent` Python toolkit (`carto` CLI) and a deterministic artist/pixel quality gate (`cartoagent.audit`):

1. **GIS Thematic Cartography (`skills/cartography-studio/SKILL.md`)** — Archetypes `A`–`I` (Relief Atlas, Urban Figure-Ground, 3×3 Bivariate Grid, SCI Multi-Scale Study-Area Triptych, Methods Framework, Choropleth, Land Cover, Proportional Points, OD Flow Network). Combines headless **PyQGIS** spatial rendering (`.qgz`, 4-azimuth Swiss hillshade, curved PAL river labels, cased roads, exterior graticules) with **Figma** design tokens and vector polish.
2. **Deep Learning Network Architecture Studio (`skills/dl-architecture-studio/SKILL.md`)** — Archetypes `J1`–`J6` (Encoder-Decoder + Micro Zoom-In, Multimodal VLM + Frozen/LoRA, Siamese Cross-Domain, 3D Point-Cloud & 4D Voxel, Temporal Memory & Trigger Loop, Physics-Guided MoE). Replaces flat box flowcharts with 3-face shaded 2.5D tensor cuboids, 3D voxel grids, token strips, 2D attention matrices, pure-vector status icons, rounded-elbow orthogonal routing, and mandatory neural legends.

## Routing Instructions

- If the user's request involves **geospatial maps, Shapefile/GeoPackage/GeoTIFF/DEM/CSV coordinates, study-area location figures, or QGIS/Figma atlas plates**, load and follow [`skills/cartography-studio/SKILL.md`](skills/cartography-studio/SKILL.md).
- If the user's request involves **deep learning model diagrams, neural network architectures, PyTorch `nn.Module` visualization, or paper methodology frameworks**, load and follow [`skills/dl-architecture-studio/SKILL.md`](skills/dl-architecture-studio/SKILL.md).
- Always verify deliverables with `audit_plate` / `audit_dl_plate` and `carto audit <output.png> --strict` (target `>= 92/100` and zero `FAIL` findings) before returning results.
