#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig01_object.py — what is observed, on which fields, and how it is scored.

Why this figure exists
    Chapters 3-5 quote errors on two flows and a handful of tasks. A reader who has
    not seen the fields cannot tell what a "80 x 160 wake crop" or an "interior
    window" is, so the first figure shows the objects themselves at the scale the
    numbers are computed on.

Panels
    (a) one wake snapshot, streamwise component, with the sparse sensor locations of
        the 20-sensor mask and the cylinder section drawn as a locator
    (b) the same snapshot, transverse component: the vortex street is a
        sign-changing pattern here, and the streamwise component alone reads as a
        nearly uniform inflow
    (c) one dam-break depth snapshot with the interior integration window drawn
    (d) the observation model and the analysis chain, drawn rather than described

    The snapshot of (a) is the one the physical case of Fig. 4 uses, so a reader can
    move between the two figures without changing frames.

Data
    data/cylinder2d_q1.npy, data/rdb_h5.npy, masks2/cylinder2d_80x160_random_inc_n020.csv
Output
    artifacts/figures/fig01_object.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.fig01_object
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

DATA = _ROOT / "data"
OUT_DIR = _ROOT / "artifacts" / "figures"
SNAPSHOT = 71           # the frame the physical case uses
RDB_FRAME = 1000
SENSORS = 20
BODY = (39.5, 39.5, 4.6)   # row, column, radius in grid units (locator only)
RDB_WINDOW = (12, 115, 13, 114)   # rows 12-115, cols 13-114 inclusive

# ``--lang zh`` writes a second file holding a Chinese version of the workflow
# strip, and keeps the English labels of the data panels. The English file is
# not replaced, so the figure used by the paper stays untouched.
CHAIN = {
    "en": {
        "boxes": ("field\n$\\mathbf{q}(\\mathbf{x},t)$",
                  "sparse observations\n$\\mathbf{y}=C_M\\mathbf{q}+\\epsilon$",
                  "estimate\n$\\widehat{\\mathbf{q}}$",
                  "tasks\n$J(\\widehat{\\mathbf{q}})$ vs $J(\\mathbf{q})$"),
        "levels": ("scored at three levels:  field (GER, band errors) "
                   "$\\cdot$  $S_{\\rm full}$ (scale count) "
                   "$\\cdot$  task error in units of $s_J$"),
        "note": "$C_M$: $M$ point samples    $\\epsilon$: observation noise",
        "font": ps.BASE_FONT,
        "levels_font": ps.BASE_FONT,
        "note_font": ps.FS_TICK,
        "family": None,
        "levels_y": 0.30,
        "note_y": 0.09,
        "strip_ratio": 0.30,
        "row_hspace": 0.34,
        "box_bottom": 0.435,
        "box_h": 0.47,
    },
    "zh": {
        "boxes": ("物理场\n$\\mathbf{q}(\\mathbf{x},t)$",
                  "稀疏观测\n$\\mathbf{y}=C_M\\mathbf{q}+\\epsilon$",
                  "系数估计\n$\\widehat{\\mathbf{q}}$",
                  "任务评价\n$J(\\widehat{\\mathbf{q}})$ 与 $J(\\mathbf{q})$"),
        "levels": "评价层次：全场误差（GER、波带误差）"
                  "$\\cdot$ 连续恢复带数 $S_{\\rm full}$"
                  "$\\cdot$ 任务误差（以 $s_J$ 计）",
        "note": "$C_M$：$M$ 个测点；$\\epsilon$：观测噪声",
        "font": ps.BASE_FONT + 0.6,
        # The Chinese line carries four clauses, so it is set a little smaller
        # than the box labels to stay inside the strip width. The note under it
        # is set at the same size: at tick size it read as a footnote of the
        # figure rather than as part of the strip.
        "levels_font": ps.BASE_FONT - 0.2,
        "note_font": ps.BASE_FONT - 0.2,
        "family": "Noto Sans CJK JP",
        # The Chinese strip carries the same three text rows as the English one
        # but its labels are two full lines of CJK, so it needs a taller row and
        # a smaller gap under the colourbars. Without both, the box frames sat
        # on top of their labels.
        "fit_boxes": True,
        "levels_y": 0.44,
        "note_y": 0.19,
        "strip_ratio": 0.546,
        "row_hspace": 0.34,
        "box_bottom": 0.475,
        "box_h": 0.52,
    },
}
LANG = "en"
# "round,pad" of the flow-chart frames, in the strip's data units.
CHAIN_PAD = 0.07


def sensor_locations() -> np.ndarray:
    table = np.loadtxt(DATA.parent / "masks2"
                       / f"cylinder2d_80x160_random_inc_n{SENSORS:03d}.csv",
                       delimiter=",", skiprows=1)
    return table.astype(int)


def draw_chain(ax) -> None:
    """The observation model and the three quantities the paper scores.

    The chain runs left to right on one line. It used to loop back on two rows,
    which left a wide band of empty canvas above and below the boxes and made a
    four-step arrow read as a cycle; a single strip keeps the reading direction
    the same as the arrowheads and uses the full figure width.
    """
    ax.set_axis_off()
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 1)

    text_spec = CHAIN[LANG]

    bottom, height = text_spec["box_bottom"], text_spec["box_h"]
    mid = bottom + 0.5 * height

    boxes = []

    def box(x, w, text, colour="#F2F2F2"):
        # The label is placed first and the frame is drawn afterwards, because
        # the frame height has to follow the drawn text: with a fixed height the
        # accent-wearing math on the second line pushed the top of the label out
        # of the rounded box.
        label = ax.text(x + w / 2, mid, text, ha="center", va="center",
                        zorder=3, fontsize=text_spec["font"], linespacing=1.35,
                        fontfamily=text_spec["family"])
        boxes.append((x, w, colour, label))

    def arrow(x0, x1):
        ax.add_patch(FancyArrowPatch((x0, mid), (x1, mid), arrowstyle="-|>",
                                     mutation_scale=7, linewidth=0.8,
                                     color="#333333"))

    labels = text_spec["boxes"]
    box(0.10, 2.10, labels[0])
    box(2.90, 3.60, labels[1], "#E8EEF7")
    box(7.20, 2.10, labels[2], "#E8EEF7")
    box(10.00, 2.90, labels[3], "#F7EEE8")

    half = 0.5 * height
    if text_spec.get("fit_boxes"):
        # Measure the labels once and make the frame wrap the tallest one. The
        # "round,pad" of FancyBboxPatch is in data units here, so it is taken
        # off the measured half height to keep the frame where the layout puts
        # it (the accent-wearing math used to poke out of the top edge).
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        drawn = [label.get_window_extent(renderer)
                 .transformed(ax.transData.inverted()).height
                 for *_, label in boxes]
        half = 0.5 * max(drawn) + 0.026 - CHAIN_PAD
    for x, w, colour, _label in boxes:
        ax.add_patch(FancyBboxPatch((x, mid - half), w, 2 * half,
                                    boxstyle=f"round,pad={CHAIN_PAD}",
                                    linewidth=0.7, edgecolor="#333333",
                                    facecolor=colour, zorder=2))
    arrow(2.25, 2.85)
    arrow(6.55, 7.15)
    arrow(9.35, 9.95)

    ax.text(0.10, text_spec["levels_y"], text_spec["levels"],
            fontsize=text_spec["levels_font"], va="top",
            fontfamily=text_spec["family"])
    ax.text(0.10, text_spec["note_y"], text_spec["note"],
            fontsize=text_spec["note_font"], va="top", color=ps.GRAY,
            fontfamily=text_spec["family"])


def main(argv: list[str] | None = None) -> int:
    global LANG
    import argparse

    parser = argparse.ArgumentParser(description="draw Figure 1 (object + chain)")
    parser.add_argument("--lang", choices=sorted(CHAIN), default="en",
                        help="language of the workflow strip (default: en)")
    args = parser.parse_args(argv)
    LANG = args.lang

    wake = np.load(DATA / "cylinder2d_q1.npy", mmap_mode="r")
    depth = np.load(DATA / "rdb_h5.npy", mmap_mode="r")
    field = np.asarray(wake[SNAPSHOT], dtype=float)
    water = np.asarray(depth[RDB_FRAME, :, :, 0], dtype=float)
    sensors = sensor_locations()

    ps.apply()
    # Three panels on one row, the chain underneath: the two fields are 80 x 160
    # (2:1) and the dam break is 128 x 128, so the square panel sets the row
    # height and the wide panels are width-limited. Colorbars go under each
    # panel instead of beside it -- a vertical bar next to a 2:1 image is mostly
    # whitespace.
    # The square panel is half the width of a field panel, so at the same row
    # height all three images come out the same height and one vertical centre
    # lines them up. The row is only as tall as that shared image height plus the
    # bar, which is what removes the empty band above and below the fields.
    fig = ps.canvas(2.80 if LANG == "zh" else 2.62)
    outer = fig.add_gridspec(2, 1,
                             height_ratios=[1.0, CHAIN[LANG]["strip_ratio"]],
                             left=0.050,
                             right=0.988, top=0.945, bottom=0.02,
                             hspace=CHAIN[LANG]["row_hspace"])
    # Row 1 of the top block is the colourbar, in its own cell: a bar drawn inside
    # the image axes (or reserved out of it by fig.colorbar) either collides with
    # the x label or steals height unevenly from a 2:1 and a 1:1 panel, which is
    # what pushed the square panel out of line with its neighbours.
    top = outer[0, 0].subgridspec(2, 3, width_ratios=[1.0, 1.0, 0.50],
                                  height_ratios=[1.0, 0.055], hspace=0.66,
                                  wspace=0.26)
    axes = [fig.add_subplot(top[0, index]) for index in range(3)]
    bars = [fig.add_subplot(top[1, index]) for index in range(3)]
    strip = fig.add_subplot(outer[1, 0])

    ax = axes[0]
    image = ax.imshow(field[:, :, 0], origin="lower", cmap="RdBu_r",
                      vmin=0.2, vmax=1.4, aspect="equal",
                      interpolation="nearest")
    ax.plot(sensors[:, 1], sensors[:, 0], linestyle="none", marker="o",
            markersize=2.4, markerfacecolor="none", markeredgecolor="black",
            markeredgewidth=0.6)
    ax.add_patch(Circle((BODY[1], BODY[0]), BODY[2], facecolor="#BBBBBB",
                        edgecolor="#333333", linewidth=0.6, zorder=4))
    ax.set_xlim(0, 159)
    ax.set_ylim(0, 79)
    # 160 columns and 80 rows: the ticks are read in grid units, so they step by
    # 40 in column and by 40 in row rather than at whatever round numbers a
    # default locator lands on.
    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks([0, 40])
    ps.style_axis(ax, xlabel="column", ylabel="row", grid_axis="both")
    ax.set_title(f"frame {SNAPSHOT}: $u$", fontsize=ps.FS_TITLE)
    ps.panel_label(ax, "a", x=-0.035, y=1.02)
    bar = fig.colorbar(image, cax=bars[0], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.FS_LEGEND, length=2, pad=1.5)
    bar.set_label("$u$", fontsize=ps.FS_TICK, labelpad=0.5)

    ax = axes[1]
    transverse = ax.imshow(field[:, :, 1], origin="lower", cmap="RdBu_r",
                           vmin=-0.4, vmax=0.4, aspect="equal",
                           interpolation="nearest")
    ax.plot(sensors[:, 1], sensors[:, 0], linestyle="none", marker="o",
            markersize=2.4, markerfacecolor="none", markeredgecolor="black",
            markeredgewidth=0.6)
    ax.add_patch(Circle((BODY[1], BODY[0]), BODY[2], facecolor="#BBBBBB",
                        edgecolor="#333333", linewidth=0.6, zorder=4))
    ax.set_xlim(0, 159)
    ax.set_ylim(0, 79)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks([0, 40])
    ax.set_title(f"frame {SNAPSHOT}: $v$", fontsize=ps.FS_TITLE)
    ps.style_axis(ax, xlabel="column", ylabel="row", grid_axis="both")
    ps.panel_label(ax, "b", x=-0.035, y=1.02)
    bar = fig.colorbar(transverse, cax=bars[1], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.FS_LEGEND, length=2, pad=1.5)
    bar.set_label("$v$", fontsize=ps.FS_TICK, labelpad=0.5)

    ax = axes[2]
    image = ax.imshow(water, origin="lower", cmap="viridis", aspect="equal",
                      interpolation="nearest")
    r0, r1, c0, c1 = RDB_WINDOW
    ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1,
                           fill=False, edgecolor=ps.ACCENT, linewidth=0.9,
                           linestyle="--"))
    ax.set_xticks([0, 64])
    ax.set_yticks([0, 64])
    ps.style_axis(ax, xlabel="column", ylabel="row", grid_axis="both")
    # Two lines: one line was wider than the square panel and ran into its letter.
    ax.set_title(f"dam break\nframe {RDB_FRAME}", fontsize=ps.FS_ANNOT,
                 linespacing=1.05, pad=2.5)
    # The letter sits in the gutter, not on top of the two-line title
    ps.panel_label(ax, "c", x=-0.16, y=1.02)
    bar = fig.colorbar(image, cax=bars[2], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.FS_LEGEND, length=2, pad=1.5)
    bar.set_label("depth", fontsize=ps.FS_TICK, labelpad=0.5)
    ax.text(c0 + 4, r0 + 5, "interior window\nrows 12-115\ncols 13-114",
            fontsize=ps.FS_ANNOT, color="#222222", va="bottom",
            linespacing=1.25,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white",
                  "edgecolor": "none", "alpha": 0.78})

    draw_chain(strip)
    ps.panel_label(strip, "d", x=0.0, y=1.02)

    stem = "fig01_object" if LANG == "en" else f"fig01_object_{LANG}"
    ps.save(fig, OUT_DIR, stem)
    print(f"  sensors drawn: {sensors.shape[0]}, snapshot {SNAPSHOT}, "
          f"dam-break frame {RDB_FRAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
