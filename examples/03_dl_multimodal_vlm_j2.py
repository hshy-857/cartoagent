"""Plate 13 - Archetype J2: Multimodal RS Foundation / VLM + Frozen Backbone & LoRA (ISPRS JPRS edition)."""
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
        kicker="DEEP LEARNING ARCHITECTURE · ARCHETYPE J2 · MULTIMODAL FOUNDATION VLM & LORA",
        title="GeoPerceiver-VLM 多模态遥感基础模型微调架构",
        subtitle="冻结视觉/语言骨干 × 空谱适配器 × 低秩 LoRA 与环形对比对齐 | Frozen VLM + Adapter & LoRA",
        caption=(
            "图 13  GeoPerceiver-VLM 多模态遥感解译架构。(a) 冻结视觉骨干配合可训练多源适配器提取光学/SAR/DEM 表征，经感知重采样输入挂载 LoRA 的大语言模型；"
            "(b) MoE 交叉注意力与低秩分解支路（ΔW = BA）；(c) 视觉—语义环形对比优化空间。"
        ),
        source="参考原型：ISPRS JPRS 2025 (06.003 / 05.028 / 07.002) ｜ 引擎：cartoagent.dl_arch ｜ 状态图标：雪花=冻结，火焰=可训练",
        width_mm=180.0,
        canvas_h_mm=114.0,
        theme="atlas",
    )

    #Stage Banner at top (y = 108.0..113.2)
    cv.stage_chevrons(
        0.0, 108.0, 164.0, 5.2,
        [
            ("Stage I · 多源遥感冻结编码 + 轻量适配", "frozen"),
            ("Stage II · 潜在查询重采样与对比对齐", "attention"),
            ("Stage III · LoRA 语言大模型推理与掩膜解码", "fusion"),
        ],
    )

    # Zoom-in projection from LLM LoRA block in (a) down to (b)
    cv.zoom_projection((106.5, 70.0, 22.5, 11.2), (0.0, 9.0, 104.0, 38.0), color="#C26428", direction="down")

    # ---------------- Macro Pipeline (a) (y = 51.5..106.2) ----------------
    cv.zone(0.0, 51.5, 164.0, 54.7, "(a) 多模态遥感视觉—语言基础模型总体流水线", "MULTIMODAL VLM PIPELINE", style="encoder", header_h=5.8)

    # Left Multimodal Thumbnails (Optical RGB, SAR, DEM + Text Prompt)
    cv.thumbnail(3.2, 85.8, 9.5, 9.5, kind="rs_rgb", label="光学 RGB", seed=33)
    cv.thumbnail(15.5, 85.8, 9.5, 9.5, kind="sar_speckle", label="SAR 后向散射", seed=33)
    cv.thumbnail(3.2, 68.8, 9.5, 9.5, kind="dem_relief", label="DEM 地形")
    cv.block(15.2, 68.8, 12.2, 9.5, "Prompt", ["地物指令", "Tokens"], style="attention")

    # Sub-zone: Frozen Vision Encoder + Trainable Adapter (x = 31.5..68.5)
    cv.zone(31.5, 65.5, 36.5, 33.2, "SigLIP-L/14", style="frozen", header_h=5.2, status="frozen")
    cv.cuboid(34.5, 80.2, 5.0, 8.2, depth=2.0, color="#526273", slices=3, label="$V_f$", dim="$N\\times 1024$")
    cv.block(43.8, 80.0, 22.0, 8.8, "ViT Blocks ×24", ["预训练权重冻结"], style="frozen", status="frozen")
    cv.block(34.5, 67.8, 30.5, 9.0, "Multi-Modal Adapter", ["空谱跨模态校准"], style="physics", status="trainable")
    cv.operator(50.0, 58.6, op="add", r=1.95)

    # Vision-Geo Perceiver Resampler (x = 72.5..101.5)
    cv.zone(72.0, 65.5, 29.5, 33.2, "Geo-Perceiver", style="attention", header_h=5.2, status="trainable")
    cv.token_strip(75.2, 84.5, 23.0, 3.6, n_cells=6, color="#6345A8", cls_color="#C26428", label="Queries $Q_l$ ($64\\times D$)")
    cv.block(75.0, 68.5, 23.5, 10.6, "Cross-Attn ×6", ["MoE 动态视觉压缩"], style="attention", status="trainable")

    # Frozen LLM + Trainable LoRA (x = 105.0..133.5)
    cv.zone(104.8, 65.5, 26.2, 33.2, "LLaMA-3 8B", style="fusion", header_h=5.2, status="frozen")
    cv.token_strip(107.6, 85.2, 20.6, 3.5, n_cells=7, color="#2B6CB0", cls_color="#277953", label="Fused Tokens")
    cv.block(107.2, 70.6, 21.2, 10.0, "LLM + LoRA", ["$W_0 + \\Delta W$"], style="fusion", status="trainable")

    # Right Dual Outputs: Reasoning Text Card + Pixel Mask Head
    cv.block(
        134.8, 82.2, 26.2, 16.2,
        "地物推理解译输出",
        ["\"识别出密集建筑群", "与河岸绿地过渡带\""],
        style="encoder", align="left",
    )
    cv.thumbnail(135.2, 62.5, 10.2, 10.2, kind="seg_mask", label="掩膜解码", dim="$H\\times W$")
    cv.loss_flag(147.2, 64.2, 14.8, 6.8, "$\\mathcal{L}_{\\mathrm{LLM}}+\\mathcal{L}_{\\mathrm{mask}}$")

    # Bottom bar inside (a): Prompt token strip wire
    cv.token_strip(73.5, 55.4, 26.5, 3.4, n_cells=7, color="#526273", cls_color="#B83B4A", label="Text Embeddings", dim="$L\\times D$")

    # Macro wires
    cv.wire([(25.3, 90.5), (31.2, 90.5)], kind="flow")
    cv.wire([(13.0, 73.5), (14.9, 73.5)], kind="flow")
    cv.wire([(27.6, 73.5), (29.5, 73.5), (29.5, 57.1), (73.2, 57.1)], kind="aux")
    cv.wire([(41.2, 84.4), (43.6, 84.4)], kind="flow")
    cv.wire([(55.0, 79.8), (55.0, 77.0)], kind="flow")
    cv.wire([(50.0, 67.6), (50.0, 60.8)], kind="flow")
    cv.wire([(38.0, 80.0), (38.0, 58.6), (47.8, 58.6)], kind="skip")
    cv.wire([(52.2, 58.6), (70.0, 58.6), (70.0, 73.8), (74.8, 73.8)], kind="flow")
    cv.wire([(86.7, 84.2), (86.7, 79.3)], kind="flow")
    cv.wire([(98.7, 75.5), (103.0, 75.5), (103.0, 87.0), (107.3, 87.0)], kind="flow")
    cv.wire([(100.3, 57.1), (117.8, 57.1), (117.8, 70.4)], kind="aux")
    cv.wire([(117.8, 85.0), (117.8, 80.8)], kind="flow")
    cv.wire([(128.6, 77.5), (132.5, 77.5), (132.5, 90.0), (134.5, 90.0)], kind="flow")
    cv.wire([(128.6, 73.5), (132.2, 73.5), (132.2, 67.6), (135.0, 67.6)], kind="flow")
    cv.wire([(145.6, 67.6), (147.0, 67.6)], kind="loss")

    # ---------------- Bottom-Left Micro Zone (b): LoRA & MoE Attention (y = 9.0..47.0) ----------------
    cv.zone(0.0, 9.0, 104.0, 38.0, "(b) 低秩 LoRA 线性层与稀疏专家路由", "MICRO FINE-TUNING", style="fusion", dashed=True, header_h=5.6)

    cv.token_strip(3.4, 21.0, 3.2, 11.5, n_cells=5, vertical=True, color="#2B6CB0", dim="$h_{\\mathrm{in}}$")
    # Upper frozen pretrained weight W0
    cv.block(14.5, 31.0, 25.0, 7.8, "Pretrained $W_0$", ["$d\\times d$ (无梯度)"], style="frozen", status="frozen")
    # Lower trainable LoRA A -> r -> LoRA B frustums
    cv.frustum(15.0, 14.8, 8.8, 8.2, 3.6, color="#C26428", label="LoRA $A$", sublabel="$r \\ll d$")
    cv.status_badge(28.2, 18.9, kind="trainable", r=1.55)
    cv.frustum(32.5, 14.8, 8.8, 3.6, 8.2, color="#C26428", label="LoRA $B$", sublabel="$\\Delta W = BA$")
    cv.operator(47.8, 26.8, op="add", r=2.0)

    # Right half of (b): Top-K MoE FFN Router
    cv.block(52.4, 23.4, 17.6, 6.8, "MoE Router", ["Top-$K$ Gate"], style="gate", status="trainable")
    cv.operator(73.6, 26.8, op="softmax", r=1.85)
    cv.block(78.5, 32.2, 16.0, 5.8, "Expert FFN 1", style="physics")
    cv.block(78.5, 24.0, 16.0, 5.8, "Expert FFN 2", style="physics")
    cv.block(78.5, 15.8, 16.0, 5.8, "Expert FFN $M$", style="frozen", dashed=True)
    cv.operator(99.2, 26.8, op="add", r=1.95)

    cv.wire([(6.8, 26.8), (11.0, 26.8), (11.0, 34.9), (14.2, 34.9)], kind="flow")
    cv.wire([(6.8, 26.8), (11.0, 26.8), (11.0, 18.9), (14.8, 18.9)], kind="skip")
    cv.wire([(24.8, 18.9), (26.4, 18.9)], kind="skip", arrow=False)
    cv.wire([(30.0, 18.9), (32.2, 18.9)], kind="skip")
    cv.wire([(39.7, 34.9), (47.8, 34.9), (47.8, 29.0)], kind="flow")
    cv.wire([(42.2, 18.9), (47.8, 18.9), (47.8, 24.6)], kind="skip")
    cv.wire([(50.0, 26.8), (52.2, 26.8)], kind="flow")
    cv.wire([(70.2, 26.8), (71.5, 26.8)], kind="flow")
    cv.wire([(75.6, 26.8), (76.8, 26.8), (76.8, 35.1), (78.3, 35.1)], kind="flow")
    cv.wire([(75.6, 26.8), (78.3, 26.8)], kind="flow")
    cv.wire([(75.6, 26.8), (76.8, 26.8), (76.8, 18.7), (78.3, 18.7)], kind="loss")
    cv.wire([(94.7, 35.1), (99.2, 35.1), (99.2, 29.0)], kind="flow")
    cv.wire([(94.7, 26.8), (97.0, 26.8)], kind="flow")

    # ---------------- Bottom-Right Zone (c): Contrastive Alignment (y = 9.0..47.0) ----------------
    cv.zone(108.0, 9.0, 56.0, 38.0, "(c) 视觉—语义环形对比优化", "CONTRASTIVE SPACE", style="loss", dashed=True, header_h=5.6)
    cv.thumbnail(111.5, 17.5, 19.5, 19.5, kind="radial_embed", label="单位超球面对齐", dim="$\\cos(v_i, t_i)/\\tau$", border_color="#B83B4A")
    cv.block(
        134.2, 25.5, 26.8, 12.2,
        "跨模态对比目标",
        ["拉近同源遥感与文本", "推远异类地物负样本"],
        style="loss", align="left",
    )
    cv.loss_flag(134.2, 15.5, 26.8, 6.8, "$\\mathcal{L}_{\\mathrm{InfoNCE}}$", tag="C")
    cv.wire([(131.3, 27.2), (134.0, 27.2)], kind="flow")
    cv.wire([(147.6, 25.2), (147.6, 22.6)], kind="loss")

    # ---------------- Bottom Legend Bar ----------------
    cv.legend_bar(
        0.0, 0.5, 164.0, 6.8,
        title="Legend",
        items=[
            ("frozen", "冻结参数 (Frozen)"),
            ("trainable", "可训练 (Trainable)"),
            ("token", "多模态 Token 序列"),
            ("frustum", "LoRA 低秩映射"),
            ("add", "旁路残差相加"),
            ("softmax", "MoE 稀疏路由"),
            ("flow", "主特征流"),
            ("loss", "对比/生成损失"),
        ],
    )

    plate.neatline(offset=3.0)
    rep = audit_dl_plate(plate)
    print(rep.text())

    png_p = OUT / "03_dl_multimodal_vlm_j2.png"
    pdf_p = OUT / "03_dl_multimodal_vlm_j2.pdf"
    svg_p = OUT / "03_dl_multimodal_vlm_j2.svg"
    plate.save(png_p, dpi=300)
    plate.save(pdf_p)
    matplotlib.rcParams["svg.fonttype"] = "none"
    plate.save(svg_p)
    sanitize_svg_for_figma(svg_p)
    plt.close(plate.fig)
    print("saved", png_p)


if __name__ == "__main__":
    main()
