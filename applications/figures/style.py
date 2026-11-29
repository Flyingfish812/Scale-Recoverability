#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
style.py — one publication style for every data figure of the paper.

The style is tied to the print template, not chosen per figure. The paper is
built with ``elsarticle`` (``preprint, 12pt, numbers, a4paper``, single column),
whose text block is 390.0 x 592.0 pt. A figure is drawn at the width it is
printed at (``width=\\linewidth`` in the .tex, or a fraction of it), so one
point in the canvas is one point on the page and every font size below is the
size the reader sees. Nothing is shrunk behind our back.

Design rules:
  1. canvas width = fraction * TEXT_WIDTH_PT, so the embedded scale is 1.00;
     ``save`` measures the written PDF and reports the scale it achieved;
  2. fonts are final sizes: ticks 7.5 pt, axis labels 8.5 pt, legend 7 pt,
     panel label 10 pt — all at or above the 7 pt floor for figure text;
  3. one font family (Times-like, matching the body font of the paper);
  4. shared axis lines, line widths and markers, sized for 1:1 printing;
  5. shared colours for MLP / VCNN / Ridge / Gappy / Oracle and bands A4..W1;
  6. every figure must stay readable in greyscale (Okabe-Ito palette,
     distinct luminance);
  7. vector PDF output only (lossless), no PNG;
  8. figures show data only; conclusions stay in the caption, titles short.

Usage:
    import style as ps
    ps.apply()                       # once, before drawing
    fig = ps.canvas(2.4)             # blank canvas, full text width
    fig, axes = ps.figure(1.0, 3.2, nrows=2, ncols=2)   # 1.0 = full text width
    ps.save(fig, out_dir, "figXX_...")   # writes the PDF and reports its scale
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Print template: elsarticle, preprint, 12 pt, A4, single column.
#   \textwidth = \columnwidth = 390.0 pt,  \textheight = 592.0 pt
# Figures included with width=\linewidth: canvas width = 390.0 pt = 5.4167 in.
# ---------------------------------------------------------------------------
TEXT_WIDTH_PT = 390.0
TEXT_HEIGHT_PT = 592.0
PT_PER_IN = 72.0


def width_in(fraction: float = 1.0) -> float:
    """Canvas width, in inches, of a figure printed at `fraction` of \\linewidth.

    The fraction refers to the *printed* width. The canvas may have to be wider
    than that, because the tight bounding box crops the empty margins around the
    axes: a canvas of exactly \\textwidth writes a PDF a few per cent narrower,
    which LaTeX then scales back up and every font comes out too large. `save`
    prints the scale it achieved; the fractions in the scripts are calibrated so
    that it is 1.000.
    """
    if not 0.05 <= fraction <= 1.8:
        raise ValueError(f"figure width fraction {fraction} outside [0.05, 1.8]")
    return fraction * TEXT_WIDTH_PT / PT_PER_IN


# ---------------------------------------------------------------------------
# Fonts — final point sizes on the page (no shrink anywhere below)
# ---------------------------------------------------------------------------
FONT_FAMILY = "Liberation Serif"      # Times-like, matches TeX Gyre Termes
MATHTEXT_FONT = "stix"                # Times-style math

FS_TICK = 8.0        # tick labels
FS_LABEL = 9.0       # axis labels
FS_LEGEND = 8.0      # legend entries -- read at arm's length on paper
FS_ANNOT = 7.5       # in-axes annotations
FS_TITLE = 9.0       # panel titles (keep short, conclusions in the caption)
FS_PANEL = 10.5      # (a)(b)(c) panel labels, bold

# Narrow panels (four across the text width) keep the same floor
FS_TICK_NARROW = 7.5

# Backwards-compatible aliases: older scripts express sizes as BASE_FONT +/- d,
# which is meaningless once nothing is shrunk. New code uses the names above.
BASE_FONT = FS_LABEL

# Line widths sized for 1:1 printing (they were tuned for a 0.68 shrink)
LW_DATA = 1.1
LW_AXIS = 0.6
LW_GRID = 0.4
MARKER_SIZE = 3.6


def apply() -> None:
    """Apply the shared figure style (call once before drawing)."""
    plt.rcParams.update({
        # fonts
        "font.family": "serif",
        "font.serif": [FONT_FAMILY, "Liberation Serif", "Nimbus Roman",
                       "DejaVu Serif"],
        "mathtext.fontset": MATHTEXT_FONT,
        "font.size": FS_TICK,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_TITLE,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        # axes: light grey, top/right spines removed (open journal frame)
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": LW_AXIS,
        "axes.edgecolor": "#333333",
        "axes.labelpad": 2.0,
        "axes.titlepad": 3.0,
        "xtick.major.width": LW_AXIS,
        "ytick.major.width": LW_AXIS,
        "xtick.minor.width": LW_AXIS * 0.8,
        "ytick.minor.width": LW_AXIS * 0.8,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        # line widths / markers
        "lines.linewidth": LW_DATA,
        "lines.markersize": MARKER_SIZE,
        # grid
        "axes.grid": True,
        "grid.color": "#CCCCCC",
        "grid.linewidth": LW_GRID,
        "grid.alpha": 0.7,
        # legend
        "legend.frameon": False,
        "legend.fancybox": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.4,
        "legend.labelspacing": 0.25,
        "legend.borderaxespad": 0.3,
        "legend.columnspacing": 0.8,
        # output
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,          # embed TrueType so glyphs stay vector
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.012,
    })


# ---------------------------------------------------------------------------
# Colour maps — Okabe-Ito palette (colour-blind safe, greyscale separable)
# Models: blue(MLP) / purple(VCNN) / vermillion(Ridge) / green(Gappy) / black(Oracle)
# ---------------------------------------------------------------------------
MODEL_COLORS = {
    "MLP":    "#0072B2",   # blue            (grey ~0.36)
    "VCNN":   "#CC79A7",   # reddish purple  (grey ~0.55)
    "Ridge":  "#D55E00",   # vermillion      (grey ~0.42)
    "Gappy":  "#009E73",   # bluish green    (grey ~0.57)
    "Oracle": "#000000",   # black           (grey ~0.00)
}
MODEL_MARKERS = {
    "MLP": "o",
    "VCNN": "s",
    "Ridge": "^",
    "Gappy": "D",
    "Oracle": "*",
}

# Bands: A4(coarsest) -> W1(finest), 5 colours with distinct luminance
BAND_COLORS = {
    "A4": "#1F3864",   # deep navy   (grey 0.16)
    "W4": "#2E75B6",   # blue        (0.35)
    "W3": "#5B9BD5",   # light blue  (0.52)
    "W2": "#A9C4E5",   # pale blue   (0.71)
    "W1": "#E7EEF7",   # near white  (0.91)
}
BAND_MARKERS = {"A4": "o", "W4": "s", "W3": "^", "W2": "D", "W1": "v"}

# Noise level σ: single-hue ramp (blue -> dark blue)
SIGMA_COLORS = {0.0: "#56B4E9", 0.001: "#3D8FC4", 0.01: "#2C6FA3", 0.1: "#1B4F82"}
SIGMA_MARKERS = {0.0: "o", 0.001: "s", 0.01: "^", 0.1: "D"}

# Threshold / accents
TAU_COLOR = "#C00000"      # threshold line (red)
ACCENT = "#C00000"         # accent (red circle / first-fail marker)
GRAY = "#777777"

BANDS = ["A4", "W4", "W3", "W2", "W1"]
TAU = 0.05


# ---------------------------------------------------------------------------
# Canvas helpers — the first argument is always a fraction of \linewidth
# ---------------------------------------------------------------------------
def _tag(fig, fraction: float):
    """Record the print width on the figure so `save` can report the scale."""
    fig._luna_target_pt = fraction * TEXT_WIDTH_PT
    return fig


def canvas(height_in: float, fraction: float = 1.0, **kwargs):
    """Blank canvas of the print width, for layouts built with add_gridspec."""
    fig = plt.figure(figsize=(width_in(fraction), height_in), **kwargs)
    return _tag(fig, fraction)


def figure(fraction: float, height_in: float, nrows: int = 1, ncols: int = 1,
           **kwargs):
    """Create a figure of the shared width and return (fig, ax).

    `fraction` is the share of \\linewidth the figure is printed at: 1.0 for a
    full-width figure, 0.94 when the .tex says width=0.94\\linewidth. With
    nrows = ncols = 1 the returned ax is a single Axes.
    """
    fig, ax = plt.subplots(nrows, ncols, figsize=(width_in(fraction), height_in),
                           **kwargs)
    # The default margins of subplots leave a fifth of the canvas empty, and the
    # tight bounding box crops it, so the printed figure would come out narrower
    # than the text block and LaTeX would scale it up (fonts included). The house
    # margins give the axes almost the whole canvas; a script that needs different
    # ones calls subplots_adjust itself and replaces these keys.
    fig.subplots_adjust(left=0.095, right=0.995, bottom=0.145, top=0.945)
    _tag(fig, fraction)
    if nrows == 1 and ncols == 1:
        return fig, ax
    return fig, ax


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.02,
                fontsize: float = FS_PANEL) -> None:
    """Shared (a)/(b)/(c) panel label: 10 pt bold, top left, inside the figure."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="bottom", ha="left")


def tidy_ticks(ax, nbins: int = 5, axis: str = "both") -> None:
    """Cap the number of major ticks so labels stay apart at the final size."""
    from matplotlib.ticker import MaxNLocator

    if axis in ("x", "both"):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    if axis in ("y", "both"):
        ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))


def style_axis(ax, xlabel: str | None = None, ylabel: str | None = None,
               legend: bool = False, legend_kw: dict | None = None,
               grid_axis: str = "both") -> None:
    """Apply the shared axis style."""
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL)
    ax.grid(True, axis=grid_axis, which="major")
    if legend:
        kw = {"frameon": False, "fontsize": FS_LEGEND, "loc": "best"}
        if legend_kw:
            kw.update(legend_kw)
        ax.legend(**kw)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
_MEDIABOX = re.compile(
    rb"/MediaBox\s*\[\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*\]")


def pdf_size(path) -> tuple[float, float]:
    """Width and height of the first page, in points, read from the PDF itself."""
    match = _MEDIABOX.search(open(path, "rb").read())
    if match is None:
        raise RuntimeError(f"no MediaBox in {path}")
    x0, y0, x1, y1 = (float(group) for group in match.groups())
    return x1 - x0, y1 - y0


def save(fig, out_dir, stem: str, dpi: int = 300, tol: float = 0.02) -> None:
    """Write the vector PDF the paper includes, and report its print scale.

    The creation timestamp is omitted so the file is deterministic: a
    regenerated figure can be compared with the published one directly, and no
    diff appears when the drawing has not changed.

    The canvas is drawn at the printed width, so the scale reported here must be
    1.000. A warning means an artist (an annotation, a panel label, a legend
    below the axes) reached outside the canvas and the tight bounding box grew;
    the figure then gets shrunk by LaTeX and every font is smaller than intended.
    Move the artist inside, or widen/shorten the layout, until the scale is 1.
    """
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.pdf"
    fig.savefig(path, format="pdf", bbox_inches="tight", dpi=dpi,
                metadata={"CreationDate": None})
    target = getattr(fig, "_luna_target_pt", None)
    print(f"  [pdf] {path}")
    if target is not None:
        width_pt, height_pt = pdf_size(path)
        scale = target / width_pt
        line = (f"        {width_pt:.1f} x {height_pt:.1f} pt  ->  printed "
                f"{target:.1f} x {height_pt * scale:.1f} pt   scale {scale:.3f}")
        if abs(scale - 1.0) > tol:
            line += ("   [!] bbox overflow: an artist sits outside the canvas"
                     if scale < 1.0 else
                     f"   [!] canvas wider than its content, LaTeX will scale it "
                     f"up by {100 * (scale - 1):.0f}%")
        print(line)
    plt.close(fig)


def close(fig) -> None:
    plt.close(fig)
