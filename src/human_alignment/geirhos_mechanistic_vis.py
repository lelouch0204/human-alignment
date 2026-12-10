"""Pillow-based progression visualizations for Geirhos mechanistic layer & region analyses."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont

FONT_REG_PATH = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"

SCALE = 2
VARIANT_ORDER = ("base", "unalignet", "alignet")
VARIANT_LABELS = {"base": "Base", "unalignet": "UnAligNet", "alignet": "AligNet"}
VARIANT_COLORS = {
    "base": (100, 116, 139),       # slate
    "unalignet": (217, 119, 6),    # amber
    "alignet": (37, 99, 235),      # blue
}
VARIANT_MARKERS = {"base": "circle", "unalignet": "square", "alignet": "diamond"}

REGION_ORDER = ("boundary", "interior", "background")
REGION_LABELS = {
    "boundary": "Boundary (1-patch contour)",
    "interior": "Interior (eroded foreground)",
    "background": "Background (outside object)",
}
REGION_COLORS = {
    "boundary": (15, 118, 110),    # teal
    "interior": (217, 119, 6),     # amber
    "background": (100, 116, 139), # slate
}
REGION_MARKERS = {"boundary": "circle", "interior": "square", "background": "diamond"}

FAMILY_TITLES = {
    "dino": "DINOv2-B (CLS -> pre_logits)",
    "siglip": "SigLIP-B (mean_patch -> pre_logits)",
}
FAMILY_SHORT = {"dino": "DINOv2-B", "siglip": "SigLIP-B"}

TEXT_DARK = (24, 24, 27)
TEXT_MUTED = (82, 82, 91)
GRID_LINE = (228, 228, 231)
AXIS_LINE = (113, 113, 122)
HUMAN_COLOR = (13, 148, 136)
HEAD_SHADE = (239, 246, 255)
PANEL_BG = (255, 255, 255)
CANVAS_BG = (250, 250, 252)


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path(FONT_BOLD_PATH if bold else FONT_REG_PATH)
    if path.is_file():
        return ImageFont.truetype(str(path), size * SCALE)
    return ImageFont.load_default()


def _text_size(text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> tuple[int, int]:
    left, top, right, bottom = font.getbbox(text)
    return int(right - left), int(bottom - top)


def _draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int] = TEXT_DARK,
    anchor: str = "la",
) -> None:
    w, h = _text_size(text, font)
    left, top, _, _ = font.getbbox(text)
    x, y = xy[0] * SCALE, xy[1] * SCALE
    if anchor[0] == "m":
        x -= w / 2
    elif anchor[0] == "r":
        x -= w
    if anchor[1] == "m":
        y -= h / 2
    elif anchor[1] == "d":
        y -= h
    draw.text((x - left, y - top), text, font=font, fill=fill)


def _draw_dashed_segment(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    fill: tuple[int, int, int],
    width: float = 1.5,
    dash: float = 7.0,
    gap: float = 5.0,
) -> None:
    dx, dy = x1 - x0, y1 - y0
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line(
            [
                ((x0 + ux * pos) * SCALE, (y0 + uy * pos) * SCALE),
                ((x0 + ux * end) * SCALE, (y0 + uy * end) * SCALE),
            ],
            fill=fill,
            width=max(1, round(width * SCALE)),
        )
        pos += dash + gap


def _draw_marker(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    kind: str,
    radius: float,
    fill: tuple[int, int, int],
) -> None:
    cx, cy = x * SCALE, y * SCALE
    r = radius * SCALE
    outline = (255, 255, 255)
    ow = max(1, round(1.5 * SCALE))
    if kind == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=ow)
    elif kind == "diamond":
        pts = [(cx, cy - r * 1.2), (cx + r * 1.2, cy), (cx, cy + r * 1.2), (cx - r * 1.2, cy)]
        draw.polygon(pts, fill=fill, outline=outline, width=ow)
    else:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=ow)


def _draw_series(
    draw: ImageDraw.ImageDraw,
    xs: list[float],
    ys: list[float],
    color: tuple[int, int, int],
    marker: str,
    dashed: bool = False,
    width: float = 2.6,
    radius: float = 4.2,
) -> None:
    if len(xs) >= 2:
        for i in range(len(xs) - 1):
            if dashed:
                _draw_dashed_segment(draw, xs[i], ys[i], xs[i + 1], ys[i + 1], color, width=width, dash=6, gap=4)
            else:
                draw.line(
                    [(xs[i] * SCALE, ys[i] * SCALE), (xs[i + 1] * SCALE, ys[i + 1] * SCALE)],
                    fill=color,
                    width=max(1, round(width * SCALE)),
                )
    for x, y in zip(xs, ys):
        _draw_marker(draw, x, y, marker, radius, color)


def _map_y(val: float, ymin: float, ymax: float, top: float, bottom: float) -> float:
    frac = (val - ymin) / (ymax - ymin)
    return bottom - frac * (bottom - top)


def _extract_layer_series(report: dict, family: str, variant: str, metric_key: str) -> list[float]:
    pool = "cls" if family == "dino" else "mean_patch"
    layers_dict = report["families"][family]["models"][variant]["layers"]
    vals: list[float] = []
    for layer_key in [*[f"layer_{i}" for i in range(12)], "pre_logits"]:
        pkey = "pre_logits" if layer_key == "pre_logits" else pool
        entry = layers_dict[layer_key][pkey]
        if metric_key == "clean_cv":
            vals.append(float(entry["nearest_centroid"]["clean_cv"]["macro_acc"]) * 100.0)
        elif metric_key == "silhouette":
            vals.append(float(entry["nearest_centroid"]["silhouette"]["macro_acc"]) * 100.0)
        elif metric_key == "edge":
            vals.append(float(entry["nearest_centroid"]["edge"]["macro_acc"]) * 100.0)
        elif metric_key == "shape_bias":
            vals.append(float(entry["nearest_centroid"]["cue-conflict"]["shape_bias"]) * 100.0)
        elif metric_key == "rsa_s_minus_t":
            vals.append(float(entry["rsa"]["cross_source"]["shape_minus_texture"]))
        else:
            raise ValueError(f"Unknown metric key: {metric_key}")
    return vals


def plot_layer_progression(report: dict, out_path: Path) -> Path:
    """Plot 2x5 layer-by-layer progression across L0..L11 and pre_logits."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    w_1x, h_1x = 2260, 965
    img = Image.new("RGB", (w_1x * SCALE, h_1x * SCALE), CANVAS_BG)
    draw = ImageDraw.Draw(img)

    _draw_text(
        draw,
        (w_1x / 2, 24),
        "Layer-by-Layer Mechanistic Progression Across Depth",
        _font(26, bold=True),
        anchor="ma",
    )
    _draw_text(
        draw,
        (w_1x / 2, 60),
        "Clean nearest-centroid readout & cross-source cue-conflict RSA across transformer blocks (L0–L11) and final head (Pre)",
        _font(15),
        fill=TEXT_MUTED,
        anchor="ma",
    )

    # Top legend
    legend_items = [
        ("Base", VARIANT_COLORS["base"], "circle", False),
        ("UnAligNet", VARIANT_COLORS["unalignet"], "square", False),
        ("AligNet", VARIANT_COLORS["alignet"], "diamond", False),
        ("Human baseline", HUMAN_COLOR, None, True),
        ("Head transition (L11 -> Pre)", AXIS_LINE, None, True),
    ]
    lx = 470.0
    ly = 96.0
    for label, color, marker, is_dashed in legend_items:
        if is_dashed:
            _draw_dashed_segment(draw, lx, ly, lx + 28, ly, color, width=2.2, dash=6, gap=4)
        else:
            draw.line([(lx * SCALE, ly * SCALE), ((lx + 28) * SCALE, ly * SCALE)], fill=color, width=round(2.6 * SCALE))
        if marker is not None:
            _draw_marker(draw, lx + 14, ly, marker, 4.2, color)
        _draw_text(draw, (lx + 36, ly), label, _font(14, bold=(marker is not None)), anchor="lm")
        tw, _ = _text_size(label, _font(14, bold=(marker is not None)))
        lx += 36 + tw / SCALE + 36

    h_base = report["human_baselines"]
    cols = [
        {
            "key": "clean_cv",
            "title": "Clean CV Accuracy (%)",
            "ymin": 0.0,
            "ymax": 100.0,
            "yticks": [0, 25, 50, 75, 100],
            "human": None,
            "ref50": False,
        },
        {
            "key": "silhouette",
            "title": "Silhouette Accuracy (%)",
            "ymin": 0.0,
            "ymax": 100.0,
            "yticks": [0, 25, 50, 75, 100],
            "human": float(h_base["silhouette"]["accuracy"]) * 100.0,
            "ref50": False,
        },
        {
            "key": "edge",
            "title": "Edge Accuracy (%)",
            "ymin": 0.0,
            "ymax": 100.0,
            "yticks": [0, 25, 50, 75, 100],
            "human": float(h_base["edge"]["accuracy"]) * 100.0,
            "ref50": False,
        },
        {
            "key": "shape_bias",
            "title": "Cue-Conflict Shape Bias (%)",
            "ymin": 0.0,
            "ymax": 100.0,
            "yticks": [0, 25, 50, 75, 100],
            "human": float(h_base["cue-conflict"]["shape_bias"]) * 100.0,
            "ref50": True,
        },
        {
            "key": "rsa_s_minus_t",
            "title": "Cross-Source RSA (Shape - Tex)",
            "ymin": -0.20,
            "ymax": 0.02,
            "yticks": [-0.20, -0.15, -0.10, -0.05, 0.00],
            "human": None,
            "ref50": False,
        },
    ]

    left_margin = 108.0
    col_w = 380.0
    col_gap = 46.0
    col_header_y = 148.0
    row_tops = [192.0, 568.0]
    panel_h = 305.0
    x_ticks_idx = {0: "L0", 3: "L3", 6: "L6", 9: "L9", 11: "L11", 12: "Pre"}

    for r_idx, family in enumerate(("dino", "siglip")):
        top = row_tops[r_idx]
        bottom = top + panel_h
        _draw_text(
            draw,
            (left_margin, top - 28),
            FAMILY_TITLES[family],
            _font(17, bold=True),
            anchor="la",
        )

        for c_idx, col in enumerate(cols):
            left = left_margin + c_idx * (col_w + col_gap)
            right = left + col_w
            pad_x = 18.0
            xs = [left + pad_x + i * (col_w - 2 * pad_x) / 12.0 for i in range(13)]
            head_x = 0.5 * (xs[11] + xs[12])

            # Panel background + subtle Pre head band
            draw.rectangle(
                [left * SCALE, top * SCALE, right * SCALE, bottom * SCALE],
                fill=PANEL_BG,
                outline=GRID_LINE,
                width=SCALE,
            )
            draw.rectangle(
                [head_x * SCALE, (top + 1) * SCALE, (right - 1) * SCALE, (bottom - 1) * SCALE],
                fill=HEAD_SHADE,
            )

            # Column title above row header
            if r_idx == 0:
                _draw_text(draw, ((left + right) / 2, col_header_y), col["title"], _font(14, bold=True), anchor="md")

            # Horizontal grid & Y ticks
            ymin, ymax = col["ymin"], col["ymax"]
            for yt in col["yticks"]:
                yy = _map_y(float(yt), ymin, ymax, top + 12, bottom - 12)
                draw.line([(left * SCALE, yy * SCALE), (right * SCALE, yy * SCALE)], fill=GRID_LINE, width=SCALE)
                if c_idx == 0 or col["key"] == "rsa_s_minus_t":
                    lbl = f"{yt:.2f}" if col["key"] == "rsa_s_minus_t" else f"{int(yt)}"
                    _draw_text(draw, (left - 8, yy), lbl, _font(12), fill=TEXT_MUTED, anchor="rm")

            # Zero line for RSA or 50% line for Shape Bias
            if col["key"] == "rsa_s_minus_t":
                y0 = _map_y(0.0, ymin, ymax, top + 12, bottom - 12)
                _draw_dashed_segment(draw, left, y0, right, y0, AXIS_LINE, width=1.4, dash=5, gap=4)
            elif col["ref50"]:
                y50 = _map_y(50.0, ymin, ymax, top + 12, bottom - 12)
                _draw_dashed_segment(draw, left, y50, right, y50, AXIS_LINE, width=1.2, dash=4, gap=5)

            # Vertical head transition line
            _draw_dashed_segment(draw, head_x, top + 2, head_x, bottom - 2, AXIS_LINE, width=1.4, dash=5, gap=4)

            # Human baseline
            if col["human"] is not None:
                yh = _map_y(col["human"], ymin, ymax, top + 12, bottom - 12)
                _draw_dashed_segment(draw, left, yh, right, yh, HUMAN_COLOR, width=2.0, dash=7, gap=5)
                if col["human"] > 92.0:
                    _draw_text(
                        draw,
                        (left + 8, yh + 5),
                        f"Human {col['human']:.1f}%",
                        _font(12, bold=True),
                        fill=HUMAN_COLOR,
                        anchor="la",
                    )
                else:
                    _draw_text(
                        draw,
                        (left + 8, yh - 4),
                        f"Human {col['human']:.1f}%",
                        _font(12, bold=True),
                        fill=HUMAN_COLOR,
                        anchor="ld",
                    )

            # Plot variant curves
            for var in VARIANT_ORDER:
                vals = _extract_layer_series(report, family, var, col["key"])
                ys = [_map_y(v, ymin, ymax, top + 12, bottom - 12) for v in vals]
                _draw_series(
                    draw,
                    xs,
                    ys,
                    color=VARIANT_COLORS[var],
                    marker=VARIANT_MARKERS[var],
                    dashed=False,
                    width=2.4,
                    radius=3.8,
                )

            # Axes border & X ticks
            draw.line([(left * SCALE, bottom * SCALE), (right * SCALE, bottom * SCALE)], fill=AXIS_LINE, width=round(1.5 * SCALE))
            draw.line([(left * SCALE, top * SCALE), (left * SCALE, bottom * SCALE)], fill=AXIS_LINE, width=round(1.5 * SCALE))
            for idx, tlabel in x_ticks_idx.items():
                tx = xs[idx]
                draw.line([(tx * SCALE, bottom * SCALE), (tx * SCALE, (bottom + 5) * SCALE)], fill=AXIS_LINE, width=SCALE)
                _draw_text(
                    draw,
                    (tx, bottom + 9),
                    tlabel,
                    _font(12, bold=(tlabel == "Pre")),
                    fill=(VARIANT_COLORS["alignet"] if tlabel == "Pre" else TEXT_MUTED),
                    anchor="ma",
                )

    out_img = img.resize((w_1x, h_1x), Image.Resampling.LANCZOS)
    out_img.save(out_path, format="PNG")
    return out_path


def plot_region_progression(report: dict, out_path: Path) -> Path:
    """Plot 2x3 spatial patch-region progression (Boundary vs Interior vs Background)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    w_1x, h_1x = 1560, 880
    img = Image.new("RGB", (w_1x * SCALE, h_1x * SCALE), CANVAS_BG)
    draw = ImageDraw.Draw(img)

    _draw_text(
        draw,
        (w_1x / 2, 24),
        "Spatial Patch-Region Cue-Conflict Shape Bias Across Depth",
        _font(24, bold=True),
        anchor="ma",
    )
    _draw_text(
        draw,
        (w_1x / 2, 58),
        "Clean mean_patch nearest-centroid Shape Bias (%) on boundary, eroded interior, and background patches (L3, L6, L9, L11)",
        _font(14),
        fill=TEXT_MUTED,
        anchor="ma",
    )

    lx = 340.0
    ly = 94.0
    for reg in REGION_ORDER:
        label = REGION_LABELS[reg]
        color = REGION_COLORS[reg]
        is_dashed = reg == "background"
        if is_dashed:
            _draw_dashed_segment(draw, lx, ly, lx + 28, ly, color, width=2.4, dash=6, gap=4)
        else:
            draw.line([(lx * SCALE, ly * SCALE), ((lx + 28) * SCALE, ly * SCALE)], fill=color, width=round(2.6 * SCALE))
        _draw_marker(draw, lx + 14, ly, REGION_MARKERS[reg], 4.2, color)
        _draw_text(draw, (lx + 36, ly), label, _font(14, bold=True), anchor="lm")
        tw, _ = _text_size(label, _font(14, bold=True))
        lx += 36 + tw / SCALE + 34

    left_margin = 108.0
    col_w = 420.0
    col_gap = 56.0
    col_header_y = 144.0
    row_tops = [184.0, 532.0]
    panel_h = 275.0
    region_layers = ("layer_3", "layer_6", "layer_9", "layer_11")
    layer_labels = ("L3", "L6", "L9", "L11")
    ymin, ymax = 0.0, 65.0
    yticks = [0, 15, 30, 45, 60]

    for r_idx, family in enumerate(("dino", "siglip")):
        top = row_tops[r_idx]
        bottom = top + panel_h
        _draw_text(draw, (left_margin, top - 28), FAMILY_SHORT[family], _font(17, bold=True), anchor="la")

        for c_idx, var in enumerate(VARIANT_ORDER):
            left = left_margin + c_idx * (col_w + col_gap)
            right = left + col_w
            pad_x = 36.0
            xs = [left + pad_x + i * (col_w - 2 * pad_x) / 3.0 for i in range(4)]

            draw.rectangle(
                [left * SCALE, top * SCALE, right * SCALE, bottom * SCALE],
                fill=PANEL_BG,
                outline=GRID_LINE,
                width=SCALE,
            )
            if r_idx == 0:
                _draw_text(draw, ((left + right) / 2, col_header_y), VARIANT_LABELS[var], _font(15, bold=True), anchor="md")

            for yt in yticks:
                yy = _map_y(float(yt), ymin, ymax, top + 12, bottom - 12)
                draw.line([(left * SCALE, yy * SCALE), (right * SCALE, yy * SCALE)], fill=GRID_LINE, width=SCALE)
                if c_idx == 0:
                    _draw_text(draw, (left - 8, yy), f"{yt}%", _font(12), fill=TEXT_MUTED, anchor="rm")

            y50 = _map_y(50.0, ymin, ymax, top + 12, bottom - 12)
            _draw_dashed_segment(draw, left, y50, right, y50, AXIS_LINE, width=1.2, dash=4, gap=5)

            reg_dict = report["families"][family]["models"][var]["regions"]
            for reg in REGION_ORDER:
                vals = [
                    float(reg_dict[lk][reg]["nearest_centroid"]["cue-conflict"]["shape_bias"]) * 100.0
                    for lk in region_layers
                ]
                ys = [_map_y(v, ymin, ymax, top + 12, bottom - 12) for v in vals]
                _draw_series(
                    draw,
                    xs,
                    ys,
                    color=REGION_COLORS[reg],
                    marker=REGION_MARKERS[reg],
                    dashed=(reg == "background"),
                    width=2.5,
                    radius=4.5,
                )

            draw.line([(left * SCALE, bottom * SCALE), (right * SCALE, bottom * SCALE)], fill=AXIS_LINE, width=round(1.5 * SCALE))
            draw.line([(left * SCALE, top * SCALE), (left * SCALE, bottom * SCALE)], fill=AXIS_LINE, width=round(1.5 * SCALE))
            for idx, tlabel in enumerate(layer_labels):
                tx = xs[idx]
                draw.line([(tx * SCALE, bottom * SCALE), (tx * SCALE, (bottom + 5) * SCALE)], fill=AXIS_LINE, width=SCALE)
                _draw_text(draw, (tx, bottom + 9), tlabel, _font(13), fill=TEXT_MUTED, anchor="ma")

    out_img = img.resize((w_1x, h_1x), Image.Resampling.LANCZOS)
    out_img.save(out_path, format="PNG")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("outputs/geirhos_mechanistic/report.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/geirhos_mechanistic/figures"))
    parser.add_argument("--also-copy-to", type=Path, default=None)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    layer_png = plot_layer_progression(report, args.out / "geirhos_layer_progression.png")
    region_png = plot_region_progression(report, args.out / "geirhos_region_progression.png")
    print(f"Wrote {layer_png} and {region_png}")

    if args.also_copy_to is not None:
        args.also_copy_to.mkdir(parents=True, exist_ok=True)
        for src in (layer_png, region_png):
            dst = args.also_copy_to / src.name
            shutil.copy2(src, dst)
            print(f"Copied to {dst}")


if __name__ == "__main__":
    main()
