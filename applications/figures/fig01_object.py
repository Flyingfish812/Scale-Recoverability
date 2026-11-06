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

    def box(x, w, text, colour="#F2F2F2"):
        ax.add_patch(FancyBboxPatch((x, 0.47), w, 0.40,
                                    boxstyle="round,pad=0.08",
                                    linewidth=0.7, edgecolor="#333333",
                                    facecolor=colour))
        ax.text(x + w / 2, 0.67, text, ha="center", va="center",
                fontsize=ps.BASE_FONT, linespacing=1.35)

    def arrow(x0, x1):
        ax.add_patch(FancyArrowPatch((x0, 0.67), (x1, 0.67), arrowstyle="-|>",
                                     mutation_scale=7, linewidth=0.8,
                                     color="#333333"))

    box(0.10, 2.10, "field\n$\\mathbf{q}(\\mathbf{x},t)$")
    box(2.90, 3.60, "sparse observations\n$\\mathbf{y}=C_M\\mathbf{q}+\\epsilon$", "#E8EEF7")
    box(7.20, 2.10, "estimate\n$\\widehat{\\mathbf{q}}$", "#E8EEF7")
    box(10.00, 2.90, "tasks\n$J(\\widehat{\\mathbf{q}})$ vs $J(\\mathbf{q})$", "#F7EEE8")
    arrow(2.25, 2.85)
    arrow(6.55, 7.15)
    arrow(9.35, 9.95)

    ax.text(0.10, 0.30,
            "scored at three levels:  field (GER, band errors) "
            "$\\cdot$  $S_{\\rm full}$ (scale count) "
            "$\\cdot$  task error in units of $s_J$",
            fontsize=ps.BASE_FONT, va="top")
    ax.text(0.10, 0.09,
            "$C_M$: $M$ point samples    $\\epsilon$: observation noise",
            fontsize=ps.BASE_FONT - 0.5, va="top", color=ps.GRAY)


def main() -> int:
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
    fig = plt.figure(figsize=(7.0, 2.62))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.30], left=0.050,
                             right=0.988, top=0.945, bottom=0.02, hspace=0.34)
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
    ax.set_title(f"frame {SNAPSHOT}: $u$", fontsize=ps.TITLE_FONT - 0.6)
    ps.panel_label(ax, "a", x=-0.035, y=1.02)
    bar = fig.colorbar(image, cax=bars[0], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.BASE_FONT - 1.5, length=2, pad=1.5)
    bar.set_label("$u$", fontsize=ps.BASE_FONT - 0.5, labelpad=0.5)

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
    ax.set_title(f"frame {SNAPSHOT}: $v$", fontsize=ps.TITLE_FONT - 0.6)
    ps.style_axis(ax, xlabel="column", ylabel="row", grid_axis="both")
    ps.panel_label(ax, "b", x=-0.035, y=1.02)
    bar = fig.colorbar(transverse, cax=bars[1], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.BASE_FONT - 1.5, length=2, pad=1.5)
    bar.set_label("$v$", fontsize=ps.BASE_FONT - 0.5, labelpad=0.5)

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
    ax.set_title(f"dam break, frame {RDB_FRAME}", fontsize=ps.TITLE_FONT - 2.4)
    ps.panel_label(ax, "c", x=-0.05, y=1.02)
    bar = fig.colorbar(image, cax=bars[2], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.BASE_FONT - 1.5, length=2, pad=1.5)
    bar.set_label("depth", fontsize=ps.BASE_FONT - 0.5, labelpad=0.5)
    ax.text(c0 + 4, r0 + 5, "interior window\nrows 12-115\ncols 13-114",
            fontsize=ps.BASE_FONT - 2.4, color="#222222", va="bottom",
            linespacing=1.25,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white",
                  "edgecolor": "none", "alpha": 0.78})

    draw_chain(strip)
    ps.panel_label(strip, "d", x=0.0, y=1.02)

    ps.save(fig, OUT_DIR, "fig01_object")
    print(f"  sensors drawn: {sensors.shape[0]}, snapshot {SNAPSHOT}, "
          f"dam-break frame {RDB_FRAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
