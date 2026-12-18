"""Plate 05 - PhyScale-KGMoE hybrid physics-guided deep learning architecture (ISPRS JPRS edition)."""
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
        kicker="METHODS & DL ARCHITECTURE · ARCHETYPE J6 / E · PHYSICS-GUIDED MOE",
        title="PhyScale-KGMoE 物理引导混合专家网络架构",
        subtitle="多尺度视觉金字塔 × 频域—地统计物理先验 × 异方差高斯门控路由 | Physics-Guided Mixture-of-Experts",
        caption=(
            "图 5  PhyScale-KGMoE 网络总体架构。(a) 尺度守恒输入经 ConvNeXt 四阶金字塔与标尺注意力提取多尺度视觉表征；"
            "(b) 亮度域显式解耦 RAPS 径向功率谱与局部方差物理先验；(c) 混合专家门控在对数空间完成异方差高斯融合与拒识。"
        ),
        source="数据大纲：examples/samples/dl_specs ｜ 制图引擎：cartoagent.dl_arch ｜ 对标：ISPRS JPRS 2025 顶刊规范",
        width_mm=180.0,
        canvas_h_mm=114.0,
        theme="atlas",
    )

    # ---------------- Top Row: Input & Scale-Conserving Augmentation (y = 95..113) ----------------
    cv.zone(0.0, 95.5, 164.0, 18.0, "(a) 严格物理尺度守恒输入与去伪增强", "SCALE-INVARIANT INPUT", style="encoder", header_h=5.4)
    cv.thumbnail(3.2, 97.2, 9.6, 9.6, kind="rs_rgb", stack=2, seed=21)
    cv.block(
        15.8, 97.4, 42.0, 9.4,
        "单视场光学切片 $X$",
        ["$3\\times H\\times W$ ($512^2$, 100% 物理 GSD)"],
        style="encoder", align="left",
    )
    cv.block(
        64.5, 97.4, 52.0, 9.4,
        "S1 · 尺度守恒几何/辐射去伪",
        ["训练: $D_4$ 旋转翻转 + 通道重排", "推理: 仅标准化 (禁随机缩放裁剪)"],
        style="encoder", align="left",
    )
    cv.token_strip(123.5, 100.8, 22.0, 3.6, n_cells=6, color="#2B6CB0", cls_color="#277953", label="亮度/色彩解耦", dim="$I_L, X_{\\mathrm{norm}}$")
    cv.wire([(58.0, 102.1), (64.2, 102.1)], kind="flow")
    cv.wire([(116.8, 102.1), (123.2, 102.1)], kind="flow")

    # ---------------- Middle Row: Dual Parallel Data vs Physics Branches (y = 48..92.5) ----------------
    cv.zone(0.0, 48.0, 81.0, 44.5, "(b) 数据驱动多尺度视觉分支", "DATA-DRIVEN", style="encoder", header_h=5.8)
    cv.zone(85.0, 48.0, 79.0, 44.5, "(c) 知识驱动显式物理先验分支", "PHYSICS-GUIDED", style="physics", header_h=5.8)

    # Data-driven 4-stage ConvNeXt 2.5D pyramid (y = 70..83)
    stages = [
        (4.0, 70.5, 3.6, 11.2, "#3B82C4", "$F_1$", "$H/4\\cdot 192$"),
        (16.2, 71.8, 4.6, 9.2, "#2B6CB0", "$F_2$", "$H/8\\cdot 384$"),
        (29.4, 73.0, 5.8, 7.2, "#235A96", "$F_3$", "$H/16\\cdot 768$"),
        (43.8, 74.0, 7.0, 5.4, "#1E4E8C", "$F_4$", "$H/32\\cdot 1536$"),
    ]
    for sx, sy, sw, sh, col, lbl, dm in stages:
        cv.cuboid(sx, sy, sw, sh, depth=2.1, color=col, slices=3, label=lbl, dim=dm)
    cv.wire([(9.5, 76.2), (15.9, 76.2)], kind="flow")
    cv.wire([(22.7, 76.2), (29.1, 76.2)], kind="flow")
    cv.wire([(37.1, 76.2), (43.5, 76.2)], kind="flow")

    # Scale-attention matrix A (4x4) & entropy quantification
    cv.matrix_grid(57.5, 71.2, size=10.2, n=4, palette_name="dl_attention", label="标尺注意力 $A$", dim="$4\\times 4$")
    cv.wire([(52.8, 76.3), (57.2, 76.3)], kind="flow")

    cv.block(
        3.5, 51.0, 48.5, 13.0,
        "S3 · 局部标尺池化与注意力熵",
        ["多阶隐特征 $\\{\\varphi_1\\dots\\varphi_4\\}$", "归一化熵 $H \\in [0,1]$ 量化地表均匀度"],
        style="encoder", align="left",
    )
    cv.token_strip(56.5, 55.6, 20.5, 3.8, n_cells=4, color="#6345A8", cls_color="#C26428", label="标尺向量 $\\theta$", dim="$4\\times 1$")
    cv.wire([(62.6, 67.2), (62.6, 63.2)], kind="flow")
    cv.wire([(52.2, 57.5), (56.2, 57.5)], kind="flow")

    # Physics-driven branch (x = 85..164)
    cv.thumbnail(88.4, 71.5, 11.4, 11.4, kind="spectrum_raps", label="RAPS 功率谱", dim="8 环 × 8 扇区")
    cv.block(
        103.5, 69.8, 57.2, 14.8,
        "S2.2 · 亮度域四类显式物理算子",
        [
            "① RAPS 径向谱 (光学 MTF 混叠)  ② 方向各向异性",
            "③ Woodcock 局部方差 (林冠)      ④ 四向多尺度 LBP",
        ],
        style="physics", align="left",
    )
    cv.wire([(100.1, 77.2), (103.2, 77.2)], kind="flow")

    cv.block(88.4, 52.2, 22.0, 9.6, "1D-CNN", ["频谱支路 (64d)"], style="physics")
    cv.block(114.0, 52.2, 23.0, 9.6, "Geostat MLP", ["地统计支路 (64d)"], style="physics")
    cv.operator(142.2, 57.0, op="concat")
    cv.token_strip(147.2, 55.2, 13.8, 3.6, n_cells=5, color="#277953", cls_color=None, label="$\\varphi_{\\mathrm{phys}}$", dim="$\\mathbb{R}^{128}$")

    cv.wire([(99.4, 69.5), (99.4, 62.1)], kind="flow")
    cv.wire([(125.5, 69.5), (125.5, 62.1)], kind="flow")
    cv.wire([(110.6, 57.0), (110.6, 64.2), (142.2, 64.2), (142.2, 59.3)], kind="aux")
    cv.wire([(137.2, 57.0), (139.9, 57.0)], kind="flow")
    cv.wire([(144.5, 57.0), (147.0, 57.0)], kind="flow")

    # Top-to-branches routing
    cv.wire([(40.0, 95.3), (40.0, 92.7)], kind="flow")
    cv.wire([(128.0, 95.3), (128.0, 92.7)], kind="flow")

    # ---------------- Row 3: Hybrid MoE Core (y = 26..45) ----------------
    cv.zone(0.0, 26.2, 164.0, 18.8, "(d) 混合智能核心层 · 物理尺度专家库 × 联合知识软路由", "HYBRID MIXTURE-OF-EXPERTS", style="fusion", header_h=5.2)
    experts = [
        ("E1 亚米域", "$0.6<\\delta\\leq 1$ m"),
        ("E2 米级域", "$1<\\delta\\leq 2$ m"),
        ("E3 中分域", "$2.5<\\delta\\leq 5$ m"),
        ("E4 宏观域", "$5<\\delta\\leq 30$ m"),
    ]
    for i, (ename, erange) in enumerate(experts):
        ex = 2.8 + i * 26.2
        cv.block(ex, 28.0, 24.4, 10.2, ename, [erange, "输出 $(\\mu_k, \\sigma_k)$"], style="fusion")

    cv.block(
        108.5, 28.0, 34.5, 10.2,
        "五元联合知识门控",
        ["输入 $\\{\\theta, \\varphi_{1..4}, \\varphi_{\\mathrm{phys}}, H\\}$"],
        style="gate",
    )
    cv.operator(147.8, 33.1, op="softmax")
    cv.token_strip(152.2, 31.3, 9.4, 3.6, n_cells=4, color="#C26428", cls_color=None, label="$w_{1..4}$")
    cv.wire([(143.2, 33.1), (145.5, 33.1)], kind="flow")
    cv.wire([(150.1, 33.1), (152.0, 33.1)], kind="flow")

    cv.wire([(40.5, 47.8), (40.5, 45.2)], kind="flow")
    cv.wire([(125.5, 47.8), (125.5, 45.2)], kind="flow")

    # ---------------- Row 4: Gaussian Mixture Fusion & Diagnostics (y = 9.2..23.5) ----------------
    cv.zone(0.0, 9.2, 164.0, 14.2, "", style="attention", dashed=True, header_h=0.0)
    cv.operator(7.0, 16.3, op="mul")
    cv.block(
        12.2, 11.0, 62.0, 10.6,
        "S5 · 对数空间异方差高斯混合",
        [
            "$\\mu_{\\mathrm{mix}} = \\sum_k w_k \\mu_k, \\quad \\sigma^2_{\\mathrm{mix}} = \\sum_k w_k [\\sigma^2_k + (\\mu_k - \\mu_{\\mathrm{mix}})^2]$",
        ],
        style="attention", align="left",
    )
    cv.thumbnail(77.8, 11.0, 15.5, 10.6, kind="gaussian_align", border_color="#6345A8")
    cv.thumbnail(96.5, 11.0, 10.6, 10.6, kind="heatmap", border_color="#B83B4A")
    cv.block(
        110.2, 11.0, 30.5, 10.6,
        "连续估计与拒识",
        ["$\\hat{g}=e^{\\mu_{\\mathrm{mix}}}$, $\\sigma_{\\mathrm{mix}}>\\tau$ 拒识"],
        style="attention",
    )
    cv.loss_flag(143.2, 13.2, 18.4, 6.2, "$\\mathcal{L}_{\\mathrm{NLL}} + \\mathcal{L}_{\\mathrm{ent}}$", tag="L")

    cv.wire([(54.0, 26.0), (54.0, 24.8), (6.0, 24.8), (6.0, 18.5)], kind="flow")
    cv.wire([(156.9, 31.0), (156.9, 23.8), (8.0, 23.8), (8.0, 18.5)], kind="skip")
    cv.wire([(9.3, 16.3), (12.0, 16.3)], kind="flow")
    cv.wire([(74.4, 16.3), (77.5, 16.3)], kind="flow")
    cv.wire([(93.5, 16.3), (96.2, 16.3)], kind="flow")
    cv.wire([(107.3, 16.3), (110.0, 16.3)], kind="flow")
    cv.wire([(140.9, 16.3), (143.0, 16.3)], kind="loss")

    # ---------------- Bottom Legend Bar (y = 0.5..7.3) ----------------
    cv.legend_bar(
        0.0, 0.5, 164.0, 6.8,
        title="Legend",
        items=[
            ("cuboid", "多尺度视觉特征体"),
            ("matrix", "标尺注意力矩阵"),
            ("token", "特征/权重向量"),
            ("concat", "双路物理拼接"),
            ("softmax", "门控软路由"),
            ("mul", "专家加权融合"),
            ("flow", "前向数据流"),
            ("loss", "异方差损失监督"),
        ],
    )

    plate.neatline(offset=3.0)
    rep = audit_dl_plate(plate)
    print(rep.text())

    png_p = OUT / "05_dl_physics_moe_j6.png"
    pdf_p = OUT / "05_dl_physics_moe_j6.pdf"
    svg_p = OUT / "05_dl_physics_moe_j6.svg"
    plate.save(png_p, dpi=300)
    plate.save(pdf_p)
    matplotlib.rcParams["svg.fonttype"] = "none"
    plate.save(svg_p)
    sanitize_svg_for_figma(svg_p)
    plt.close(plate.fig)
    print("saved", png_p)


if __name__ == "__main__":
    main()
