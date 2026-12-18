"""Plate 12 - Archetype J1: U-Shaped 4-Stage Encoder-Decoder + Micro-Block Zoom-In (ISPRS JPRS edition)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cartoagent.audit import audit_dl_plate
from cartoagent.dl_arch import make_dl_plate
from cartoagent.figma_bridge import sanitize_svg_for_figma

OUT = ROOT / "examples" / "output"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    plate, cv = make_dl_plate(
        kicker="DEEP LEARNING ARCHITECTURE · ARCHETYPE J1 · HIERARCHICAL U-NET & MICRO ZOOM-IN",
        title="SpecMamba-UNet 多尺度空谱编码—解码网络架构",
        subtitle="四阶对称 U 形特征金字塔 × 三维膨胀体素感知 × 跨尺度注意力跳跃融合 | Hierarchical U-Shape & Micro Blocks",
        caption=(
            "图 12  SpecMamba-UNet 总体网络架构。(a) 四阶对称 U 形编码—解码主干，跨尺度跳跃连接经 CSAF 模块自适应抑制背景噪声；"
            "(b) 虚线放大展示三维膨胀空谱体素块（DSSB）；(c) 跨尺度多头注意力融合模块（CSAF）内部张量计算流。"
        ),
        source="参考原型：ISPRS JPRS 2025 (07.010 / 06.006 / 07.011) ｜ 引擎：cartoagent.dl_arch ｜ 审计：audit_dl_plate",
        width_mm=180.0,
        canvas_h_mm=114.0,
        theme="atlas",
    )

    # ---------------- Zoom projections (drawn behind zones/cards) ----------------
    cv.zoom_projection((31.2, 65.5, 9.2, 9.5), (0.0, 9.0, 81.0, 38.5), color="#277953", direction="down")
    cv.zoom_projection((76.8, 86.2, 10.4, 6.2), (85.0, 9.0, 79.0, 38.5), color="#6345A8", direction="down")

    # ---------------- Macro U-Net Zone (a) (y = 52.0..113.2) ----------------
    cv.zone(0.0, 52.0, 164.0, 61.2, "(a) 四阶对称 U 形编码—解码主干 · 4-Stage U-Shaped Backbone", "MACRO ENCODER-DECODER", style="encoder", header_h=5.8)

    # Left Input Thumbnail
    cv.thumbnail(3.5, 89.5, 11.2, 11.2, kind="rs_rgb", stack=3, label="高分遥感输入", dim="$H\\times W\\times C_0$", seed=42)

    # Encoder descending staircase (left side)
    # Level 1 (top, y=90)
    cv.cuboid(20.5, 89.2, 4.0, 11.0, depth=2.2, color="#3B82C4", slices=2, label="$E_1$", dim="$H/4\\cdot 64$", dim_pos="top")
    # Level 2 (y=75)
    cv.frustum(22.5, 76.5, 5.2, 7.6, 5.6, color="#2B6CB0", label="Down")
    cv.cuboid(32.0, 74.8, 5.0, 8.8, depth=2.3, color="#2B6CB0", slices=3, label="$E_2$", dim="$H/8\\cdot 128$", dim_pos="top")
    # DSSB block at Stage 2-3 transition (zoom target 1)
    cv.block(31.8, 66.2, 8.0, 5.6, "DSSB", style="physics")
    # Level 3 (y=61)
    cv.cuboid(45.5, 62.5, 6.2, 7.0, depth=2.4, color="#235A96", slices=4, label="$E_3$", dim="$H/16\\cdot 256$")
    # Level 4 Bottleneck (center bottom, y=55.5)
    cv.frustum(57.5, 56.8, 6.2, 6.2, 4.4, color="#1E4E8C", label="Down")
    cv.cuboid(68.2, 56.2, 8.2, 5.4, depth=2.6, color="#6345A8", slices=5, label="$B_4$")
    cv.block(80.5, 55.8, 17.5, 6.2, "Global VSS", ["$H/32\\cdot 512$"], style="attention")
    cv.frustum(101.8, 56.8, 6.2, 4.4, 6.2, color="#C26428", label="Up2")

    # Decoder ascending staircase (right side)
    # Level 3 Decoder (y=62.5)
    cv.cuboid(112.5, 62.5, 6.2, 7.0, depth=2.4, color="#C26428", slices=4, label="$D_3$", dim="$H/16\\cdot 256$")
    # Level 2 Decoder (y=74.8)
    cv.cuboid(125.5, 74.8, 5.0, 8.8, depth=2.3, color="#D4783A", slices=3, label="$D_2$", dim="$H/8\\cdot 128$")
    # Level 1 Decoder (y=89.2)
    cv.frustum(128.5, 89.8, 5.6, 6.4, 9.2, color="#C26428", label="Up4")
    cv.cuboid(138.2, 89.2, 4.0, 11.0, depth=2.2, color="#E08A4E", slices=2, label="$D_1$", dim="$H/4\\cdot 64$", dim_pos="bottom")

    # Right Output Thumbnails & Deep Supervision Loss
    cv.thumbnail(148.5, 90.2, 11.2, 11.2, kind="seg_mask", label="分割预测 $\\hat{Y}$", dim="$H\\times W\\times K$")
    cv.thumbnail(148.5, 72.5, 11.2, 9.5, kind="heatmap", label="显著性热图")
    cv.loss_flag(138.0, 56.2, 22.8, 6.2, "$\\mathcal{L}_{\\mathrm{seg}} + \\mathcal{L}_{\\mathrm{deep}}$", tag="L")

    # Central Horizontal Skip-Connection Bridges with CSAF pills & concat operators
    # Level 1 skip (y = 94.5 -> shifted to y=89.3 CSAF block)
    cv.block(77.4, 86.8, 9.2, 5.0, "CSAF", style="attention")
    cv.operator(134.8, 102.6, op="concat", r=1.85)
    cv.wire([(26.2, 95.0), (26.2, 89.3), (77.2, 89.3)], kind="skip", label="Skip $L_1$", label_pos=(52.0, 91.2))
    cv.wire([(86.8, 89.3), (122.0, 89.3), (122.0, 102.6), (132.7, 102.6)], kind="skip")
    cv.wire([(136.8, 102.6), (140.2, 102.6), (140.2, 101.6)], kind="skip")

    # Level 2 skip (y = 79.2)
    cv.block(77.4, 76.8, 9.2, 5.0, "CSAF", style="attention")
    cv.operator(119.5, 79.3, op="concat", r=1.85)
    cv.wire([(38.8, 79.3), (77.2, 79.3)], kind="skip", label="Skip $L_2$", label_pos=(58.0, 81.1))
    cv.wire([(86.8, 79.3), (117.4, 79.3)], kind="skip")
    cv.wire([(121.6, 79.3), (125.3, 79.3)], kind="flow")

    # Level 3 skip (y = 66.2)
    cv.operator(82.0, 66.2, op="add", r=1.9)
    cv.wire([(53.8, 66.2), (79.9, 66.2)], kind="skip", label="Skip $L_3$", label_pos=(67.0, 68.0))
    cv.wire([(84.1, 66.2), (112.2, 66.2)], kind="skip")

    # Forward encoder & decoder staircase wires
    cv.wire([(16.8, 94.8), (20.2, 94.8)], kind="flow")
    cv.wire([(22.5, 88.8), (22.5, 84.5)], kind="flow")
    cv.wire([(28.6, 79.5), (31.8, 79.5)], kind="flow")
    cv.wire([(35.5, 74.6), (35.5, 72.0)], kind="flow")
    cv.wire([(40.0, 68.8), (45.2, 66.5)], kind="flow")
    cv.wire([(53.5, 62.5), (57.2, 59.8)], kind="flow")
    cv.wire([(64.8, 59.2), (68.0, 59.2)], kind="flow")
    cv.wire([(78.4, 59.0), (80.3, 59.0)], kind="flow")
    cv.wire([(98.2, 59.0), (101.6, 59.0)], kind="flow")
    cv.wire([(109.0, 59.8), (112.2, 63.5)], kind="flow")
    cv.wire([(116.5, 70.8), (119.5, 77.2)], kind="flow")
    cv.wire([(128.5, 85.0), (128.5, 89.5)], kind="flow")
    cv.wire([(135.2, 94.5), (138.0, 94.5)], kind="flow")
    cv.wire([(144.0, 95.5), (148.2, 95.5)], kind="flow")
    cv.wire([(132.2, 78.0), (148.2, 78.0)], kind="aux")
    cv.wire([(154.0, 72.2), (154.0, 62.6)], kind="loss")

    # ---------------- Bottom-Left Micro Zone (b): DSSB 3D Voxel Block (y = 9.0..47.5) ----------------
    cv.zone(0.0, 9.0, 81.0, 38.5, "(b) 三维膨胀空谱体素块 · DSSB", "3D VOXEL MICRO-BLOCK", style="physics", dashed=True, header_h=5.6)
    cv.voxel_cube(3.6, 20.5, size=9.6, n=3, palette_name="dl_attention", label="3D Voxel", dim="$h\\times w\\times c$")
    cv.frustum(19.5, 22.2, 7.5, 8.6, 5.2, color="#277953", label="Red.", sublabel="$C/r$")
    cv.block(31.2, 29.8, 18.5, 6.4, "Dilated Conv3D", style="physics")
    cv.block(31.2, 15.8, 18.5, 6.4, "Spectral Gate", style="gate")
    cv.operator(55.0, 25.8, op="mul", r=1.95)
    cv.frustum(60.2, 22.2, 7.5, 5.2, 8.6, color="#277953", label="Exp.", sublabel="$C$")
    cv.operator(74.8, 25.8, op="add", r=1.95)

    cv.wire([(15.8, 25.8), (19.2, 25.8)], kind="flow")
    cv.wire([(28.0, 25.8), (29.5, 25.8), [29.5, 33.0][0] if False else 29.5, 33.0] if False else [(28.0, 25.8), (29.5, 25.8), (29.5, 33.0), (31.0, 33.0)], kind="flow")
    cv.wire([(28.0, 25.8), (29.5, 25.8), (29.5, 19.0), (31.0, 19.0)], kind="flow")
    cv.wire([(49.9, 33.0), (55.0, 33.0), (55.0, 28.0)], kind="flow")
    cv.wire([(49.9, 19.0), (55.0, 19.0), (55.0, 23.6)], kind="flow")
    cv.wire([(57.2, 25.8), (60.0, 25.8)], kind="flow")
    cv.wire([(68.8, 25.8), (72.6, 25.8)], kind="flow")
    cv.wire([(17.4, 25.8), (17.4, 39.2), (74.8, 39.2), (74.8, 28.0)], kind="skip", label="Residual", label_pos=(46.0, 37.6))

    # ---------------- Bottom-Right Micro Zone (c): CSAF Cross-Scale Attention (y = 9.0..47.5) ----------------
    cv.zone(85.0, 9.0, 79.0, 38.5, "(c) 跨尺度注意力融合 · CSAF", "CROSS-SCALE ATTENTION", style="attention", dashed=True, header_h=5.6)
    cv.cuboid(88.8, 31.2, 3.8, 5.8, depth=1.6, color="#6345A8", label="$Q$")
    cv.cuboid(88.8, 22.6, 3.8, 5.8, depth=1.6, color="#2B6CB0", label="$K$")
    cv.cuboid(88.8, 14.0, 3.8, 5.8, depth=1.6, color="#C26428", label="$V$")

    cv.operator(102.0, 28.8, op="mul", r=1.95)
    cv.operator(110.5, 28.8, op="softmax", r=1.95)
    cv.matrix_grid(116.5, 24.2, size=9.2, n=5, label="$W$", dim="$N\\times N$")
    cv.operator(132.2, 20.2, op="mul", r=1.95)
    cv.operator(140.5, 20.2, op="sigmoid", r=1.95)
    cv.block(146.2, 16.6, 14.8, 7.2, "CSAF Out", ["$\\tilde{F}_l \\in \\mathbb{R}^{C}$"], style="attention")

    cv.wire([(94.0, 34.2), (102.0, 34.2), (102.0, 31.0)], kind="flow")
    cv.wire([(94.0, 25.6), (102.0, 25.6), (102.0, 26.6)], kind="flow")
    cv.wire([(104.2, 28.8), (108.3, 28.8)], kind="flow")
    cv.wire([(112.7, 28.8), (116.2, 28.8)], kind="flow")
    cv.wire([(126.0, 28.8), (132.2, 28.8), (132.2, 22.4)], kind="flow")
    cv.wire([(94.0, 17.0), (132.2, 17.0), (132.2, 18.0)], kind="flow")
    cv.wire([(134.4, 20.2), (138.3, 20.2)], kind="flow")
    cv.wire([(142.7, 20.2), (146.0, 20.2)], kind="flow")

    # ---------------- Bottom Legend Bar ----------------
    cv.legend_bar(
        0.0, 0.5, 164.0, 6.8,
        title="Legend",
        items=[
            ("cuboid", "2.5D 特征图"),
            ("voxel", "3D 膨胀体素"),
            ("frustum", "上下采样/瓶颈"),
            ("matrix", "注意力矩阵"),
            ("add", "残差相加"),
            ("mul", "矩阵/门控乘"),
            ("concat", "通道拼接"),
            ("skip", "跨层跳跃连接"),
        ],
    )

    plate.neatline(offset=3.0)
    rep = audit_dl_plate(plate)
    print(rep.text())

    png_p = OUT / "02_dl_unet_mamba_j1.png"
    pdf_p = OUT / "02_dl_unet_mamba_j1.pdf"
    svg_p = OUT / "02_dl_unet_mamba_j1.svg"
    plate.save(png_p, dpi=300)
    plate.save(pdf_p)
    matplotlib.rcParams["svg.fonttype"] = "none"
    plate.save(svg_p)
    sanitize_svg_for_figma(svg_p)
    plt.close(plate.fig)
    print("saved", png_p)


if __name__ == "__main__":
    main()
