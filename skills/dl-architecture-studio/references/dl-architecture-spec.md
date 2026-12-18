# Deep Learning Network Architecture Specification (`cartoagent.dl_arch`)

Reference guide for building *ISPRS JPRS*-caliber Deep Learning Network Architecture plates (`Archetype J` & `Archetype E`).

## 1. Canvas Geometry (`make_dl_plate`)

Always initialize plates with `make_dl_plate(...)` rather than hardcoding `height_mm`:

```python
from cartoagent.dl_arch import make_dl_plate
from cartoagent.audit import audit_dl_plate
from cartoagent.figma_bridge import sanitize_svg_for_figma

plate, cv = make_dl_plate(
    kicker="DEEP LEARNING ARCHITECTURE · ARCHETYPE J1",
    title="模型中文主标题",
    subtitle="核心创新副标题 | English Architecture Subtitle",
    caption="图 N  网络总体架构说明……",
    source="数据/原型来源 ｜ 制图：cartoagent.dl_arch",
    width_mm=180.0,       # Double-column journal width (inner cv.w = 164.0 mm)
    canvas_h_mm=114.0,    # Exact guaranteed inner drawing height (cv.h = 114.0 mm)
    theme="atlas",
)
```

Recommended vertical budget inside `164.0 × 114.0 mm`:
- `y = 108.0 .. 113.2` (`5.2 mm`): Optional `cv.stage_chevrons(...)` global 3-stage banner.
- `y = 51.5 .. 106.2` (`54.7 mm`): `(a)` Macro architecture pipeline zone.
- `y = 47.0 .. 51.5` (`4.5 mm`): Clean breathing gap bridged by `cv.zoom_projection(...)` dashed cones.
- `y = 9.0 .. 47.0` (`38.0 mm`): `(b)` and `(c)` Micro sub-module detail zones (`dashed=True`).
- `y = 0.5 .. 7.3` (`6.8 mm`): Full-width `cv.legend_bar(...)` (`7–8` items).

## 2. Semantic Zone Styles (`DL_ZONES`)

| Key | Fill | Header Band | Border / Accent | Typical Semantic Role |
|---|---|---|---|---|
| `encoder` | `#EDF4FA` | `#D7E7F5` | `#2B6CB0` | Visual / feature backbone, data-driven encoder |
| `physics` | `#EDF7F1` | `#D5EDE0` | `#277953` | Explicit physics, 3D geometry, Mamba SSM, adapter |
| `fusion` / `decoder` | `#FDF3EB` | `#F9E2CE` | `#C26428` | Multi-scale decoder, MoE fusion, LoRA fine-tuning |
| `attention` | `#F4F0FA` | `#E5DBF5` | `#6345A8` | Self/Cross-Attention, Perceiver, probabilistic head |
| `loss` | `#FCEFF1` | `#F7D8DD` | `#B83B4A` | Contrastive / supervised objective & alignment space |
| `gate` | `#FEF8E7` | `#FBECC2` | `#B7811E` | Dynamic router, gating branch, activation weighting |
| `frozen` | `#F2F5F8` | `#E1E7EE` | `#526273` | Frozen pretrained foundation backbone (`status="frozen"`) |

## 3. Core Primitive Methods (`DLCanvas`)

- `cv.zone(x, y, w, h, title, subtitle="", style="encoder", dashed=False, status=None)`
- `cv.zoom_projection(src_rect, dst_rect, color="#6345A8", direction="down")`
- `cv.stage_chevrons(x, y, w, h, stages=[("Stage I ...", "encoder"), ...])`
- `cv.cuboid(x, y, w, h, depth=2.3, color="#2B6CB0", slices=3, label="$F_2$", dim="$H/8\\cdot 128$", dim_pos="bottom")`
- `cv.voxel_cube(x, y, size=9.6, n=3, palette_name="dl_attention", label="4D Voxel", dim="$\\mathbb{R}^{H\\times W\\times S}$")`
- `cv.frustum(x, y, w, h_left, h_right, color="#C26428", label="Up2", sublabel="")`
- `cv.token_strip(x, y, w, h, n_cells=6, color="#6345A8", cls_color="#C26428", vertical=False, label="", dim="")`
- `cv.matrix_grid(x, y, size=9.2, n=5, label="$W$", dim="$N\\times N$")`
- `cv.cross_scan_grid(x, y, size=9.2, n=3, color="#277953", direction="h", label="4-Dir S6")`
- `cv.block(x, y, w, h, title, lines=[...], style="encoder", status=None, align="center")`
- `cv.operator(cx, cy, op="add" | "mul" | "sub" | "concat" | "softmax" | "sigmoid" | "norm")`
- `cv.status_badge(cx, cy, kind="frozen" | "trainable", label="")`
- `cv.loss_flag(x, y, w, h, tex="$\\mathcal{L}_{\\mathrm{seg}}$", tag="L")`
- `cv.thumbnail(x, y, w, h, kind="rs_rgb" | "dem_relief" | "sar_speckle" | "seg_mask" | "heatmap" | "spectrum_raps" | "point_cloud" | "gaussian_align" | "radial_embed", stack=1)`
- `cv.wire([(x0, y0), (x1, y1), ...], kind="flow" | "skip" | "aux" | "loss" | "inference" | "shared", both=False, label="")`
- `cv.legend_bar(x, y, w, h, items=[("cuboid", "2.5D 特征图"), ...], title="Legend")`

## 4. Wire Clearance & Anti-Collision Rules

1. Leave at least `3.5–4.5 mm` between adjacent blocks for arrow heads (`mutation_scale ~ 6`).
2. When routing an orthogonal skip wire above a row of 2.5D cuboids, place cuboid dimension tags at `dim_pos="bottom"` (or route the wire ≥ `3.5 mm` above `dim_pos="top"` text) so wires never slice through dimension strings.
3. Keep `Mathtext` compatible with Matplotlib's built-in parser (`\leq`, `\geq`, `\|`, `\mathrm{...}`, `\mathcal{...}`, `\mathbb{...}`).
