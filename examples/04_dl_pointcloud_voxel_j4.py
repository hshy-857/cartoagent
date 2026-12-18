"""Plate 14 - Archetype J3/J4: 3D Point-Cloud & Spatio-Temporal Voxel Graph Fusion (ISPRS JPRS edition)."""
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
        kicker="DEEP LEARNING ARCHITECTURE · ARCHETYPE J3 / J4 · 3D POINT-CLOUD & 4D VOXEL FUSION",
        title="TopoVoxel-3DNet 三维点云与多时相体素图融合网络",
        subtitle="局部 K-NN 几何图卷积 × 四维魔方体素双向校准 × 双模优化 | 3D Point-Graph & 4D Voxel Fusion",
        caption=(
            "图 14  TopoVoxel-3DNet 网络架构。(a) 三维点云经最远点采样与局部 K-NN 几何图提取拓扑不变特征；"
            "(b) 多时相遥感序列构建魔方体素张量并与点云几何流跨层双向注意力校准；(c) 训练期高斯分布对齐监督与推理期轻量化直通解码。"
        ),
        source="参考原型：ISPRS JPRS 2025 (07.014 / 07.036 / 07.041 / 08.010) ｜ 引擎：cartoagent.dl_arch ｜ 实线=训练流，绿虚线=推理直通",
        width_mm=180.0,
        canvas_h_mm=114.0,
        theme="atlas",
    )

    # ---------------- Panel (a): Top-Left 3D Point-Cloud Geometry Stream (x = 0..108, y = 63..113) ----------------
    cv.zone(0.0, 63.0, 108.0, 50.2, "(a) 三维点云局部几何建图流 · 3D Point-Cloud Topology Stream", "GEOMETRY STREAM", style="physics", header_h=5.8)

    cv.thumbnail(3.4, 77.5, 13.5, 13.5, kind="point_cloud", label="LiDAR 点云 $P$", dim="$N\\times 3$ (K-NN)", border_color="#277953", seed=19)
    cv.frustum(22.2, 79.8, 8.2, 9.8, 6.4, color="#277953", label="FPS", sublabel="$N_s\\times K\\times 3$")
    cv.block(35.0, 79.2, 20.0, 10.2, "EdgeConv ×2", ["局部相对几何编码", "$\\Delta p_{ij}, \\|p_i-p_j\\|$"], style="physics")
    cv.token_strip(59.8, 78.2, 3.4, 12.2, n_cells=6, vertical=True, color="#277953", dim="$(N_s, 128)$")
    cv.frustum(68.0, 79.8, 8.0, 6.4, 9.6, color="#277953", label="EConv", sublabel="256d")
    cv.cuboid(80.8, 79.5, 6.0, 8.8, depth=2.2, color="#277953", slices=4, label="$G_p$", dim="$N_s\\times 256$", dim_pos="top")
    cv.block(91.8, 80.2, 13.2, 8.2, "GeM", ["Pool"], style="physics")

    # Bottom mini geometric explanation strip inside (a)
    cv.block(
        3.4, 65.4, 49.5, 7.6,
        "旋转不变几何描述子 (RIF)：极角与欧氏距离编码",
        style="physics", align="left",
    )
    cv.token_strip(56.0, 67.4, 24.5, 3.5, n_cells=8, color="#277953", cls_color="#B7811E", label="Global Geo-Code $z_g$")
    cv.wire([(98.4, 80.0), (98.4, 69.1), (80.8, 69.1)], kind="flow")

    cv.wire([(17.2, 84.3), (22.0, 84.3)], kind="flow")
    cv.wire([(31.4, 84.3), (34.8, 84.3)], kind="flow")
    cv.wire([(55.2, 84.3), (59.5, 84.3)], kind="flow")
    cv.wire([(63.5, 84.3), (67.8, 84.3)], kind="flow")
    cv.wire([(77.0, 84.3), (80.5, 84.3)], kind="flow")
    cv.wire([(88.6, 84.3), (91.5, 84.3)], kind="flow")

    # ---------------- Panel (b): Bottom-Left 4D Spatio-Temporal Voxel & Cross-Fusion (x = 0..108, y = 9..59) ----------------
    cv.zone(0.0, 9.0, 108.0, 50.2, "(b) 多时相魔方体素与跨模态交互流 · 4D Voxel & Cross-Modal Fusion", "VOXEL-GRAPH FUSION", style="encoder", header_h=5.8)

    cv.thumbnail(3.4, 25.5, 11.2, 11.2, kind="rs_rgb", stack=3, label="时序影像 $t_{1..S}$", dim="$S\\times H\\times W$", seed=55)
    cv.voxel_cube(21.5, 25.2, size=10.2, n=3, palette_name="dl_attention", label="4D 体素 $\\mathcal{V}$", dim="$\\mathbb{R}^{H\\times W\\times S}$")
    cv.block(39.5, 26.2, 18.5, 10.2, "Conv3D Stem", ["空谱-时序体素编码"], style="encoder")

    # Cross-branch iterative interaction zone inside (b)
    cv.matrix_grid(63.2, 26.2, size=9.8, n=5, palette_name="dl_attention", label="亲和矩阵 $W_{gv}$", dim="$N_s\\times M$")
    cv.operator(79.0, 31.1, op="mul", r=2.0)
    cv.cuboid(84.8, 26.8, 6.2, 8.2, depth=2.3, color="#2B6CB0", slices=4, label="$F_{gv}$", dim="$H/8\\cdot 256$")
    cv.operator(98.5, 31.1, op="add", r=2.0)

    # Bottom iterative note & residual bypass inside (b)
    cv.block(3.4, 11.4, 56.5, 7.2, "双向跨模态注意力校准 × $L$ 层（几何引导体素边界）", style="attention", align="left")
    cv.wire([(48.8, 26.0), (48.8, 21.5), (98.5, 21.5), (98.5, 28.9)], kind="skip", label="Voxel Residual", label_pos=(74.0, 19.8))

    cv.wire([(17.2, 31.1), (21.2, 31.1)], kind="flow")
    cv.wire([(34.6, 31.1), (39.2, 31.1)], kind="flow")
    cv.wire([(58.2, 31.1), (62.9, 31.1)], kind="flow")
    cv.wire([(73.3, 31.1), (76.8, 31.1)], kind="flow")
    cv.wire([(81.2, 31.1), (84.5, 31.1)], kind="flow")
    cv.wire([(93.0, 31.1), (96.3, 31.1)], kind="flow")

    # Cross-panel interaction wire from Panel (a) Point-Cloud features down into Panel (b) Affinity Matrix W_gv!
    cv.wire([(84.5, 76.2), (84.5, 61.0), (68.1, 61.0), (68.1, 39.8)], kind="skip", label="Cross-Modal $G_p$", label_pos=(76.5, 61.2))

    # ---------------- Panel (c): Right Full-Height Dual-Mode Training vs Inference (x = 112..164, y = 9..113) ----------------
    cv.zone(112.0, 9.0, 52.0, 104.2, "(c) 双模优化与推理", "TRAIN / INFER", style="fusion", header_h=5.8)

    # Top Sub-box: Training-only Structural & Gaussian Alignment (y = 63..104)
    cv.zone(114.8, 62.5, 46.4, 42.5, "训练期分布对齐监督", style="loss", dashed=True, header_h=5.0)
    cv.thumbnail(118.0, 81.5, 18.0, 12.2, kind="gaussian_align", label="几何—体素高斯对齐", border_color="#B83B4A")
    cv.loss_flag(138.2, 84.5, 20.5, 6.6, "$\\mathcal{L}_{\\mathrm{KL}}(\\mathcal{N}_g \\| \\mathcal{N}_v)$")
    cv.block(
        118.0, 65.5, 40.5, 11.2,
        "多任务联合损失函数",
        ["$\\mathcal{L} = \\mathcal{L}_{\\mathrm{ce}} + \\alpha\\mathcal{L}_{\\mathrm{geo}} + \\beta\\mathcal{L}_{\\mathrm{KL}}$"],
        style="loss",
    )

    # Bottom Sub-box: Fast Inference Head (y = 12..58)
    cv.zone(114.8, 12.0, 46.4, 46.5, "推理期三维语义与地块输出", style="physics", dashed=True, header_h=5.0)
    cv.operator(122.0, 44.5, op="concat", r=2.0)
    cv.block(128.0, 40.5, 30.2, 8.0, "MLP Seg-Head", ["零额外对齐开销"], style="fusion")
    cv.thumbnail(118.5, 17.5, 13.5, 13.5, kind="seg_mask", label="三维地块预测", dim="$\\hat{Y} \\in \\{1..K\\}$")
    cv.thumbnail(136.5, 17.5, 13.5, 13.5, kind="dem_relief", label="高程拓扑叠加", dim="DEM + Parcel")

    # Wires entering Panel (c): Solid Training vs Dashed Green Inference
    cv.wire([(68.2, 65.4), (68.2, 63.8), (110.2, 63.8), (110.2, 87.6), (117.7, 87.6)], kind="loss")
    cv.wire([(136.3, 87.8), (138.0, 87.8)], kind="loss")
    cv.wire([(138.2, 81.2), (138.2, 77.0)], kind="loss")

    # Dashed green inference shortcut from (a) & (b) directly into Concat in (c)
    cv.wire([(105.2, 84.3), (110.2, 84.3), (110.2, 48.5), (122.0, 48.5), (122.0, 46.7)], kind="inference", label="Infer", label_pos=(116.0, 50.2))
    cv.wire([(100.7, 31.1), (122.0, 31.1), (122.0, 42.3)], kind="inference")
    cv.wire([(124.2, 44.5), (127.8, 44.5)], kind="inference")
    cv.wire([(143.2, 40.2), (143.2, 35.8), (125.2, 35.8), (125.2, 34.5)], kind="inference")
    cv.wire([(143.2, 35.8), (143.2, 34.5)], kind="inference")

    # ---------------- Bottom Legend Bar ----------------
    cv.legend_bar(
        0.0, 0.5, 164.0, 6.8,
        title="Legend",
        items=[
            ("voxel", "4D 时空体素"),
            ("cuboid", "深层几何特征"),
            ("frustum", "FPS / EdgeConv"),
            ("matrix", "跨模态亲和矩阵"),
            ("mul", "亲和加权"),
            ("concat", "特征拼接"),
            ("loss", "训练监督路径"),
            ("inference", "推理直通路径"),
        ],
    )

    plate.neatline(offset=3.0)
    rep = audit_dl_plate(plate)
    print(rep.text())

    png_p = OUT / "04_dl_pointcloud_voxel_j4.png"
    pdf_p = OUT / "04_dl_pointcloud_voxel_j4.pdf"
    svg_p = OUT / "04_dl_pointcloud_voxel_j4.svg"
    plate.save(png_p, dpi=300)
    plate.save(pdf_p)
    matplotlib.rcParams["svg.fonttype"] = "none"
    plate.save(svg_p)
    sanitize_svg_for_figma(svg_p)
    plt.close(plate.fig)
    print("saved", png_p)


if __name__ == "__main__":
    main()
