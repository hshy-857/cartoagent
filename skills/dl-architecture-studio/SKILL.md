---
name: dl-architecture-studio
description: Produce publication-grade Deep Learning Network Architecture Diagrams (深度学习网络框架图/网络架构图/模型结构图) matching top-tier journal standards (ISPRS JPRS / IEEE TGRS / CVPR). Uses cartoagent.dl_arch for 2.5D isometric multi-channel feature cuboids, 3D Rubik's voxel cubes, encoder/decoder pyramid frustums, 1D segmented token strips, 2D attention heatmap grids, Mamba 4-direction cross-scan grids, pure-vector Frozen/Trainable badges, domain remote-sensing/3D thumbnails, macro-to-micro dashed zoom-in projections, rounded-elbow orthogonal routing, Figma-ready editable SVGs, and deterministic audit_dl_plate verification.
---

# Deep Learning Architecture Studio (ISPRS Publication Edition)

Powered by `cartoagent.dl_arch` and `cartoagent.audit.audit_dl_plate`, distilled from 30 top-tier reference architectures in *ISPRS Journal of Photogrammetry and Remote Sensing* (2025).
- Bundled design references: `references/dl-architecture-dna.md` and `references/dl-architecture-spec.md`.

## When to use

- Drawing publication-grade deep learning network architecture diagrams (`深度学习网络框架图 / 模型总体结构图`)
- Visualizing U-Net, Transformer/ViT, Mamba/SS2D, Multimodal Foundation Models (VLM/SAM + Frozen/LoRA), Siamese Change Detection, 3D Point-Cloud / 4D Voxel networks, Temporal Memory loops, or Physics-Guided MoE models
- Converting a paper Methods draft or a PyTorch `nn.Module` `.py` file into 300+ DPI PNG, Type-42 vector PDF, and Figma-ready editable SVG

## Non-negotiable publication rules

1. **Never draw plain text-box flowcharts.** Simple rounded boxes with bullet paragraphs or Mermaid-like blocks are forbidden. Every architecture figure MUST contain **`>= 3` geometric tensor/structural primitives** (`cuboid`, `voxel_cube`, `frustum`, `token_strip`, `matrix_grid`, `cross_scan_grid`).
2. **Macro-to-micro hierarchy (`zoom_projection`).** Pair a clean macro pipeline `(a)` with `1–2` dashed zoom-in detail panels `(b)` / `(c)` connected via highlighted dashed frames and translucent projection cones.
3. **Anchor inputs, supervision, and outputs with domain thumbnails.** Use `cv.thumbnail(...)` (`rs_rgb`, `sar_speckle`, `dem_relief`, `seg_mask`, `heatmap`, `spectrum_raps`, `point_cloud`, `gaussian_align`, `radial_embed`) or task imagery.
4. **Semantic low-saturation pastel zones (`DL_ZONES`).** Group functional stages in rounded pastel containers (`encoder`, `physics`, `fusion`, `decoder`, `attention`, `loss`, `gate`, `frozen`) with top-anchored header bands.
5. **Standardized circular operators & pure-vector status badges.** Use `cv.operator(...)` (`+`, `×`, `−`, `C`, `S`, `σ`) and pure-vector Snowflake (`frozen`) / Flame (`trainable`) badges via `cv.status_badge(...)` (never OS emoji fonts).
6. **Dimensional & mathematical rigor without text walls.** Keep every `cv.block(...)` to `<= 3` concise lines; annotate tensors with LaTeX dimensions (`$H/8\cdot 128$`, `$\mathbb{R}^{H\times W\times S}$`, `$(N_s, 256)$`) and loss formulas.
7. **Orthogonal rounded-elbow routing & mandatory Legend.** Route skip connections, residual bypasses, and shared-weight links with 90° rounded elbows (`cv.wire(...)`), and ALWAYS include a bottom `cv.legend_bar(...)`.
8. **Strict dual audit & visual verification.** Run `audit_dl_plate(plate)` and `python -m cartoagent.cli audit <output.png> --strict`, plus visual PNG inspection to confirm **zero collisions** and **`>= 95/100`** score.

## Workflow

### 1. Select the canonical ISPRS archetype (`J1`–`J6`)

| Archetype | Network Paradigm | Bundled Open-Source Exemplar |
|---|---|---|
| **J1** | Multi-scale U-Net / Pyramid Encoder-Decoder + Micro-block dashed zoom-in | `examples/02_dl_unet_mamba_j1.py` |
| **J2** | Multimodal Foundation VLM / SAM + Frozen Backbone (❄) & Trainable Adapter/LoRA (🔥) | `examples/03_dl_multimodal_vlm_j2.py` |
| **J3** | Dual-stream Siamese / Cross-domain alignment + Stage Chevron banner | `examples/samples/dl_specs/bimamba_cd_j3.json` |
| **J4** | 3D Point-cloud (`N×3` + K-NN) & 4D Rubik's Voxel Cube + Train/Inference dual routing | `examples/04_dl_pointcloud_voxel_j4.py` |
| **J5** | Temporal memory bank retrieval & uncertainty-triggered Top-K reranking loop | `examples/samples/dl_specs/chronomem_j5.json` |
| **J6** | Physics-guided explicit prior branch + Heteroscedastic Mixture-of-Experts (MoE) | `examples/05_dl_physics_moe_j6.py` |

### 2. Render via Declarative JSON (`carto dl-render`) or Python API (`make_dl_plate`)

- **Option A — Declarative JSON Spec**:
  ```bash
  python -m cartoagent.cli dl-render examples/samples/dl_specs/bimamba_cd_j3.json --out examples/output --strict
  ```
- **Option B — Python Builder (`make_dl_plate` + `DLCanvas`)**:
  Initialize via `plate, cv = make_dl_plate(width_mm=180.0, canvas_h_mm=114.0, ...)` so header and footer auto-fit wrapped captions and `cv` provides an exact `164.0 × 114.0 mm` millimeter coordinate canvas. Export `.png` (`300+ dpi`), `.pdf` (`Type 42` fonts), and `sanitize_svg_for_figma(...)` `.svg`.
