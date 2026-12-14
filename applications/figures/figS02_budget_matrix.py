#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS02_budget_matrix.py — the sensor-by-noise budget, read as a matrix."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
BANDS = ("A4", "W4", "W3", "W2", "W1")
MODELS = ("mlp", "ridge", "gappy")
MODEL_LABEL = {"mlp": "MLP", "vcnn": "VCNN", "ridge": "Ridge", "gappy": "Gappy"}
QUIET, NOISY = 0.0, 0.1
#: The per-band tolerance the scale count is defined against; the same 5 % used by
#: the truncation and rank panels, drawn here so crossing it is visible.
TOLERANCE = 0.05


def load_cells() -> dict:
    """Per-cell means, from the statistics layer."""
    payload = json.loads((STATS / "budget_cells.json").read_text(encoding="utf-8"))
    return {(row["model"], row["sensors"], row["sigma"]):
            {"ger": row["ger"], "s_full": row["s_full"], "bands": row["bands"]}
            for row in payload["cells"]}


def main() -> int:
    cells = load_cells()
    sensors = sorted({key[1] for key in cells})

    ps.apply()
    ps.mono()
    # (a) and (b) on the first row, the five-band bar chart across the second: three
    # panels on one row squeezed (c) into a third of the width.
    fig = ps.canvas(4.55)
    outer = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], left=0.115,
                             right=0.995, top=0.950, bottom=0.250,
                             wspace=0.32, hspace=0.95)
    axes = [fig.add_subplot(outer[0, 0]), fig.add_subplot(outer[0, 1]),
            fig.add_subplot(outer[1, 0:2])]

    for sigma, linestyle, tag in ((QUIET, "-", "0"), (NOISY, "--", f"{NOISY:g}")):
        for model in MODELS:
            xs = [m for m in sensors if (model, m, sigma) in cells]
            if not xs:
                continue
            marker = ps.MODEL_STYLES[MODEL_LABEL[model]][1]
            axes[0].plot(xs, [cells[(model, m, sigma)]["s_full"] for m in xs],
                         marker=marker, markersize=3, linewidth=1.2, linestyle=linestyle,
                         color=ps.MODEL_COLORS[MODEL_LABEL[model]])
            axes[1].plot(xs, [cells[(model, m, sigma)]["ger"] for m in xs],
                         marker=marker, markersize=3, linewidth=1.2, linestyle=linestyle,
                         color=ps.MODEL_COLORS[MODEL_LABEL[model]])

    ps.style_axis(axes[0], xlabel="sensor count", ylabel="mean scale count $S_{\\rm full}$")
    ps.panel_label(axes[0], "a", x=-0.10, y=1.06)
    # One figure-level legend: eight entries are too many to place inside a panel
    # without covering a curve.
    handles, labels = [], []
    for model in MODELS:
        for sigma, linestyle in ((QUIET, "-"), (NOISY, "--")):
            handles.append(plt.Line2D([], [], color=ps.MODEL_COLORS[MODEL_LABEL[model]],
                                      linewidth=1.3, linestyle=linestyle,
                                      marker=ps.MODEL_STYLES[MODEL_LABEL[model]][1],
                                      markersize=2.8))
            labels.append(f"{MODEL_LABEL[model]} {sigma:g}")
    line_legend = {"ncol": 3, "frameon": False,
                   "fontsize": ps.FS_LEGEND - 0.5, "columnspacing": 0.9,
                   "handlelength": 1.3, "labelspacing": 0.22,
                   "loc": "upper center", "borderaxespad": 0.0}
    axes[0].legend(handles, labels, bbox_to_anchor=(0.5, -0.30),
                   **line_legend)
    axes[1].legend(handles, labels, bbox_to_anchor=(0.5, -0.30),
                   **line_legend)

    ps.style_axis(axes[1], xlabel="sensor count", ylabel="mean global error")
    axes[1].set_yscale("log")
    ps.panel_label(axes[1], "b", x=-0.10, y=1.06)
    top = sensors[-1]

    # (c) absolute per-band error with and without noise, at the largest budget.
    ax = axes[2]
    width = 0.20
    fills = ({"facecolor": "white", "hatch": None},
             {"facecolor": "0.75", "hatch": None},
             {"facecolor": "white", "hatch": "///"})
    for index, model in enumerate(MODELS):
        quiet = cells.get((model, top, QUIET))
        noisy = cells.get((model, top, NOISY))
        if not quiet or not noisy:
            continue
        positions = np.arange(len(BANDS)) + (index - 1.0) * width
        values = [noisy["bands"][band] for band in BANDS]
        ax.bar(positions, values, width=width * 0.92,
               edgecolor="black", linewidth=0.4,
               facecolor=fills[index]["facecolor"], hatch=fills[index]["hatch"],
               label=MODEL_LABEL[model])
        ax.plot(positions, [quiet["bands"][band] for band in BANDS],
                linestyle="none", marker="_", markersize=9, markeredgewidth=1.4,
                color="black", zorder=4)
    # The tolerance is a legend entry rather than floating text: at 8 pt the label
    # landed on the bars it is supposed to mark.
    ax.axhline(TOLERANCE, color=ps.TAU_COLOR, linestyle="--", linewidth=0.9,
               label=f"{TOLERANCE:.0%} tolerance")
    ax.set_yscale("log")
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels(BANDS)
    ps.style_axis(ax, xlabel="band", ylabel="band error, bar $\\sigma$=0.1")
    ax.yaxis.labelpad = 1.0
    # (c) spans both columns, so its letter needs a smaller axes fraction to land on
    # the same figure x as the letters of the half-width panels above it.
    ps.panel_label(ax, "c", x=-0.043, y=1.06)
    # The tallest bars sit in the fine bands, so the coarse-band corner is empty.
    ax.legend(frameon=False, fontsize=ps.FS_LEGEND, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.26),
              columnspacing=1.2, handlelength=1.0,
              labelspacing=0.22, borderaxespad=0.0)
    ax.set_title(f"$M$={top}", fontsize=ps.FS_TITLE)

    ps.save(fig, OUT_DIR, "figS02_budget_matrix")
    print(f"  cells drawn: {len(cells)}, sensor counts {sensors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
