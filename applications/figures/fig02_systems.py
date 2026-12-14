#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig02_systems.py — the two flows and the variables reconstructed from them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

DATA = _ROOT / "data"
OUT_DIR = _ROOT / "artifacts" / "figures"
SNAPSHOT = 71
RDB_FRAME = 1000
BODY = (39.5, 39.5, 4.6)


def main() -> int:
    wake = np.load(DATA / "cylinder2d_q1.npy", mmap_mode="r")
    depth = np.load(DATA / "rdb_h5.npy", mmap_mode="r")
    field = np.asarray(wake[SNAPSHOT], dtype=float)
    water = np.asarray(depth[RDB_FRAME, :, :, 0], dtype=float)

    ps.apply()
    # Colours stay here: the fields are the one place where a diverging map carries
    # the physical structure (sign-changing vorticity, a spreading front).
    fig = ps.canvas(2.35)
    outer = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.62],
                             left=0.055, right=0.990, top=0.880, bottom=0.14,
                             wspace=0.32)
    grid = outer[0, :].subgridspec(2, 3, height_ratios=[1.0, 0.05], hspace=0.30,
                                   width_ratios=[1.0, 1.0, 0.62], wspace=0.32)
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    bars = [fig.add_subplot(grid[1, index]) for index in range(3)]

    ax = axes[0]
    image = ax.imshow(field[:, :, 0], origin="lower", cmap="RdBu_r",
                      vmin=0.2, vmax=1.4, aspect="equal", interpolation="nearest")
    ax.add_patch(Circle((BODY[1], BODY[0]), BODY[2], facecolor="#BBBBBB",
                        edgecolor="#333333", linewidth=0.6, zorder=4))
    ax.set_xlim(0, 159)
    ax.set_ylim(0, 79)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks([0, 40])
    ax.set_title("Cylinder wake, $u$", fontsize=ps.FS_TITLE)
    ps.style_axis(ax, xlabel="column", ylabel="row", grid_axis="both")
    ps.panel_label(ax, "a", x=-0.045, y=1.02)
    bar = fig.colorbar(image, cax=bars[0], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.FS_LEGEND, length=2, pad=1.5)
    bar.set_label("$u$", fontsize=ps.FS_TICK, labelpad=0.5)

    ax = axes[1]
    transverse = ax.imshow(field[:, :, 1], origin="lower", cmap="RdBu_r",
                           vmin=-0.4, vmax=0.4, aspect="equal",
                           interpolation="nearest")
    ax.add_patch(Circle((BODY[1], BODY[0]), BODY[2], facecolor="#BBBBBB",
                        edgecolor="#333333", linewidth=0.6, zorder=4))
    ax.set_xlim(0, 159)
    ax.set_ylim(0, 79)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks([0, 40])
    ax.set_title("Cylinder wake, $v$", fontsize=ps.FS_TITLE)
    ps.style_axis(ax, xlabel="column", ylabel="row", grid_axis="both")
    ps.panel_label(ax, "b", x=-0.045, y=1.02)
    bar = fig.colorbar(transverse, cax=bars[1], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.FS_LEGEND, length=2, pad=1.5)
    bar.set_label("$v$", fontsize=ps.FS_TICK, labelpad=0.5)

    ax = axes[2]
    image = ax.imshow(water, origin="lower", cmap="viridis", aspect="equal",
                      interpolation="nearest")
    ax.set_xticks([0, 64])
    ax.set_yticks([0, 64])
    ps.style_axis(ax, xlabel="column", ylabel="row", grid_axis="both")
    # the third panel is narrower than the first two, so its title is set one size
    # down to stay inside the panel width
    ax.set_title("Radial dam break, $h$", fontsize=ps.FS_ANNOT + 0.5, pad=3.0)
    ps.panel_label(ax, "c", x=-0.20, y=1.02)
    bar = fig.colorbar(image, cax=bars[2], orientation="horizontal")
    bar.ax.tick_params(labelsize=ps.FS_LEGEND, length=2, pad=1.5)
    bar.set_label("depth", fontsize=ps.FS_TICK, labelpad=0.5)

    ps.save(fig, OUT_DIR, "fig02_systems")
    print(f"  snapshot {SNAPSHOT}, dam-break frame {RDB_FRAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
