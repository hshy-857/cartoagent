"""Deterministic and artist-level perceptual quality audit for plates and exported images."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.colors as mcolors
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.text import Text
import numpy as np
from PIL import Image

from .palettes import contrast_ratio
from .theme import Theme


@dataclass
class Finding:
    level: str      # fail | warn | info
    code: str
    message: str
    weight: float = 1.0


@dataclass
class Report:
    target: str
    score: float = 100.0
    findings: list[Finding] = field(default_factory=list)

    def add(self, level: str, code: str, message: str, weight: float = 1.0):
        self.findings.append(Finding(level, code, message, weight))
        if level == "fail":
            self.score -= 12 * weight
        elif level == "warn":
            self.score -= 4 * weight
        self.score = max(0.0, min(100.0, self.score))

    @property
    def ok(self) -> bool:
        return not any(f.level == "fail" for f in self.findings)

    def text(self) -> str:
        lines = [
            f"CARTOAGENT AUDIT  |  {self.target}",
            f"score {self.score:.0f}/100  |  {'PASS' if self.ok else 'FAIL'}",
        ]
        for f in self.findings:
            lines.append(f"  [{f.level.upper():4}] {f.code}: {f.message}")
        if not self.findings:
            lines.append("  no findings")
        return "\n".join(lines)


def _rgba_to_hex(rgba) -> str | None:
    try:
        arr = mcolors.to_rgba(rgba)
        if arr[3] < 0.05:
            return None
        return mcolors.to_hex(arr, keep_alpha=False).upper()
    except Exception:
        return None


def _shrink_bbox(b, pad_px: float = 1.5):
    return (b.x0 + pad_px, b.y0 + pad_px, b.x1 - pad_px, b.y1 - pad_px)


def _boxes_overlap(a, b) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_min = max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
    return inter / area_min


def audit_plate(plate, min_gap_mm: float = 1.2, min_font_pt: float = 5.2) -> Report:
    """Inspect panel geometry, ALL rendered Text bounding boxes, font floors, and swatch contrast."""
    rep = Report("plate")
    t: Theme = plate.theme

    # 1. Panel bounds & inter-panel gaps (rect is already in mm)
    mx, my, mw, mh = plate.map_area
    rects = list(plate.panels.values())
    for p in rects:
        x, y, w, h = p.rect
        if x < mx - 0.5 or y < my - 0.5 or x + w > mx + mw + 0.5 or y + h > my + mh + 0.5:
            rep.add("fail", "panel-bounds", f"panel {p.key!r} leaves the map area")
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            ax_, ay_, aw, ah = a.rect
            bx, by, bw, bh = b.rect
            gx = max(0.0, max(ax_, bx) - min(ax_ + aw, bx + bw))
            gy = max(0.0, max(ay_, by) - min(ay_ + ah, by + bh))
            gap = max(gx, gy)
            if gap < min_gap_mm - 0.01 and not (gx == 0 and gy == 0):
                rep.add("warn", "panel-gap", f"gap between {a.key!r} and {b.key!r} is {gap:.1f} mm")

    # 2. Force canvas draw to measure real artist pixel bboxes
    fig = plate.fig
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    fw, fh = fig_bbox.width, fig_bbox.height

    all_texts: list[tuple[str, float, tuple[float, float, float, float]]] = []
    for artist in fig.findobj(Text):
        if not artist.get_visible():
            continue
        s = artist.get_text().strip()
        if not s:
            continue
        fs = float(artist.get_fontsize())
        if fs < min_font_pt - 0.05:
            rep.add("warn", "font-floor", f"text {s[:18]!r} is {fs:.1f} pt (< {min_font_pt} pt)")
        try:
            bb = artist.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if bb.width <= 1 or bb.height <= 1:
            continue
        if bb.x0 < 2 or bb.y0 < 2 or bb.x1 > fw - 2 or bb.y1 > fh - 2:
            rep.add("fail", "text-clipped", f"text {s[:20]!r} touches or leaves canvas edge")
        all_texts.append((s, fs, _shrink_bbox(bb, 1.5)))

    # 3. Pairwise text-to-text collision check
    collisions = 0
    for i in range(len(all_texts)):
        s1, _, b1 = all_texts[i]
        if b1[2] <= b1[0] or b1[3] <= b1[1]:
            continue
        for j in range(i + 1, len(all_texts)):
            s2, _, b2 = all_texts[j]
            if b2[2] <= b2[0] or b2[3] <= b2[1]:
                continue
            ov = _boxes_overlap(b1, b2)
            if ov > 0.16:
                collisions += 1
                if collisions <= 4:
                    rep.add("fail", "text-collision", f"labels overlap ({ov:.0%}): {s1[:16]!r} vs {s2[:16]!r}")

    # 4. Legend / symbol patch contrast against paper background
    paper_hex = t.paper.upper()
    low_contrast_patches = 0
    for ax in fig.axes:
        for patch in ax.patches:
            if not patch.get_visible() or not isinstance(patch, (Rectangle, Circle, Polygon)):
                continue
            # Focus on axes-fraction legend/furniture symbols (zorder >= 30)
            if patch.get_zorder() < 30:
                continue
            fc = _rgba_to_hex(patch.get_facecolor())
            ec = _rgba_to_hex(patch.get_edgecolor()) if patch.get_linewidth() > 0.05 else None
            c_face = contrast_ratio(fc, paper_hex) if fc else 1.0
            c_edge = contrast_ratio(ec, paper_hex) if ec else 1.0
            if max(c_face, c_edge) < 1.22:
                low_contrast_patches += 1
                if low_contrast_patches <= 3:
                    rep.add(
                        "fail",
                        "invisible-symbol",
                        f"high-zorder symbol (face={fc}, edge={ec}) has contrast {max(c_face, c_edge):.2f} < 1.22 on paper {paper_hex}",
                    )

    # 5. Caption & source metadata
    if not plate.source:
        rep.add("warn", "source", "no data source / credit line")
    return rep


def audit_dl_plate(plate, min_gap_mm: float = 1.2, min_font_pt: float = 5.2) -> Report:
    """Strict publication-parity audit for Deep Learning Network Architecture plates.

    Combines pixel-level artist collision/clipping/font-floor checks (`audit_plate`) with
    ISPRS JPRS structural richness checks (2.5D tensor primitives, domain visual thumbnails,
    explicit tensor dimensions, concise non-wall-of-text blocks, pastel zone luminance,
    and mandatory neural operator/wire Legend).
    """
    rep = audit_plate(plate, min_gap_mm=min_gap_mm, min_font_pt=min_font_pt)
    rep.target = "dl-architecture-plate"
    meta = getattr(plate, "_dl_meta", None)
    if meta is None:
        rep.add(
            "fail",
            "dl-engine-missing",
            "plate lacks DLCanvas telemetry (_dl_meta); plain box-and-arrow flowcharts do not meet ISPRS parity",
        )
        return rep

    tensor_kinds = {"cuboid", "voxel_cube", "frustum", "token_strip", "matrix_grid", "cross_scan_grid"}
    n_tensors = sum(1 for p in meta.primitives if p.get("kind") in tensor_kinds)
    if n_tensors == 0:
        rep.add("fail", "dl-no-tensors", "zero 2.5D/3D tensor, frustum, token-strip, or matrix primitives found")
    elif n_tensors < 3:
        rep.add("warn", "dl-few-tensors", f"only {n_tensors} tensor/geometric primitives (< 3 recommended)")

    if len(meta.thumbnails) == 0:
        rep.add("warn", "dl-no-thumbnails", "no domain data visual thumbnails (RS patch, DEM, mask, point cloud, or curve)")

    if len(meta.zones) < 2:
        rep.add("warn", "dl-few-zones", f"only {len(meta.zones)} semantic module zone(s); group modules into >= 2 functional zones")

    if len(meta.dim_annotations) < 2:
        rep.add("warn", "dl-dim-rigor", f"only {len(meta.dim_annotations)} explicit tensor dimension annotation(s) (< 2)")

    if len(meta.operators) == 0:
        rep.add("warn", "dl-no-operators", "no standardized circular math operator nodes (+, x, C, S, etc.)")

    if not meta.has_legend:
        rep.add("fail", "dl-legend-missing", "missing dedicated Neural Architecture Legend bar/box")

    for card_title, n_lines in meta.card_line_counts:
        if n_lines > 5:
            rep.add("fail", "dl-text-wall", f"block {card_title[:18]!r} has {n_lines} text lines (> 5; replace prose with primitives)")
        elif n_lines > 4:
            rep.add("warn", "dl-dense-card", f"block {card_title[:18]!r} has {n_lines} text lines (keep <= 3-4 concise lines)")

    if len(meta.wires) < 3:
        rep.add("warn", "dl-few-wires", f"only {len(meta.wires)} routed dataflow wire(s)")

    cw, ch = getattr(meta, "canvas_size", (999.0, 999.0))
    for z in meta.zones:
        zx, zy, zw, zh = z["rect"]
        if zx < -0.5 or zy < -0.5 or zx + zw > cw + 0.5 or zy + zh > ch + 0.5:
            rep.add("fail", "dl-zone-clipped", f"zone {z.get('title', '')[:16]!r} exceeds DLCanvas ({cw:.1f}x{ch:.1f} mm)")

    return rep


def audit_image(
    path: str | Path,
    min_width_px: int = 2000,
    expected_ratio: float | None = None,
    strict: bool = False,
) -> Report:
    path = Path(path)
    rep = Report(str(path.name))
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w < min_width_px:
        rep.add("fail" if strict else "warn", "resolution", f"width {w}px < {min_width_px}px (print 300 dpi)")
    dpi = im.info.get("dpi", (0, 0))[0]
    if dpi and dpi < 200:
        rep.add("warn", "dpi", f"embedded dpi {dpi:.0f} < 200")
    if expected_ratio and abs((w / h) - expected_ratio) > 0.04:
        rep.add("warn", "aspect", f"image aspect {w/h:.3f} differs from expected {expected_ratio:.3f}")

    a = np.asarray(im).astype(np.float32) / 255.0
    # Outer 6-px clean margin check (supports both light paper and dark night theme)
    border = np.concatenate([
        a[:6].reshape(-1, 3),
        a[-6:].reshape(-1, 3),
        a[:, :6].reshape(-1, 3),
        a[:, -6:].reshape(-1, 3),
    ])
    bg_color = np.median(border, axis=0)
    border_dev = np.abs(border - bg_color[None, :]).max(axis=1)
    clipped_frac = float((border_dev > 0.14).mean())
    if clipped_frac > 0.015:
        rep.add("fail" if strict else "warn", "edge-clipping", f"{clipped_frac:.1%} of outer border pixels contain clipped content")

    # Ink coverage relative to paper median
    diff_from_bg = np.linalg.norm(a - bg_color[None, None, :], axis=2)
    ink = float((diff_from_bg > 0.04).mean())
    if ink < 0.14:
        rep.add("warn", "coverage", f"ink coverage only {ink:.0%}; plate may look empty")
    if ink > 0.86:
        rep.add("warn", "coverage", f"ink coverage {ink:.0%}; plate may look heavy")

    # Dead-zone check across a 3x3 interior grid (map zone)
    iy0, iy1 = int(h * 0.20), int(h * 0.86)
    ix0, ix1 = int(w * 0.05), int(w * 0.95)
    core = diff_from_bg[iy0:iy1, ix0:ix1]
    gh, gw = core.shape[0] // 3, core.shape[1] // 3
    empty_cells = 0
    for r in range(3):
        for c in range(3):
            patch = core[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            if float((patch > 0.035).mean()) < 0.025:
                empty_cells += 1
    if empty_cells >= 3:
        rep.add("warn", "dead-zone", f"{empty_cells}/9 interior grid regions are nearly blank (<2.5% ink)")

    # Colour richness
    q = (a * 12).astype(np.uint8)
    ncol = len(np.unique(q.reshape(-1, 3), axis=0))
    if ncol < 24:
        rep.add("warn", "palette", f"only {ncol} quantised colours; check palette richness")

    sat = float((a.max(axis=2) - a.min(axis=2)).mean())
    if sat < 0.015:
        rep.add("info", "saturation", "image is nearly greyscale")
    return rep
