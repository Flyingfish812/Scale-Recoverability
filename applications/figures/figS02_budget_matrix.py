#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS02_budget_matrix.py — the sensor-by-noise budget, read as a matrix.

Why this figure exists
    The body text quotes the budget grid as numbers. Drawn, the grid shows why the
    two coordinates cannot be collapsed: sensor count moves the global error while
    noise moves the finest bands, so a configuration can improve in one coordinate and
    stall in the other. The figure carries the whole grid, which is what makes it a
    supplement rather than a body figure.

Panels
    (a) mean scale count against sensor count, one line per estimator at zero noise
        (solid) and at the noisiest level (dashed)
    (b) mean global error against sensor count, same encoding; the finest-band error
        at the largest budget is printed beside each line because a global error
        alone hides where the loss sits
    (c) the ratio of the per-band error at the noisiest level to the error at zero
        noise, at the largest budget: which bands the noise actually costs

Data
    artifacts/statistics/band_error_records.json
Output
    artifacts/figures/figS02_budget_matrix.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.figS02_budget_matrix
"""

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
MODELS = ("mlp", "vcnn", "ridge", "gappy")
MODEL_LABEL = {"mlp": "MLP", "vcnn": "VCNN", "ridge": "Ridge", "gappy": "Gappy"}
QUIET, NOISY = 0.0, 0.1
#: The per-band tolerance the scale count is defined against; the same 5 % used by
#: the truncation and rank panels, drawn here so crossing it is visible.
TOLERANCE = 0.05


def load_cells() -> dict:
    """Per-cell means, from the statistics layer.

    Averaging the records of one (estimator, sensor count, noise level) cell is a
    statistic, so this script reads what ``applications.statistics.budget_cells``
    wrote instead of re-reading the 37 MB record file; the figure only draws.
    """
    payload = json.loads((STATS / "budget_cells.json").read_text(encoding="utf-8"))
    return {(row["model"], row["sensors"], row["sigma"]):
            {"ger": row["ger"], "s_full": row["s_full"], "bands": row["bands"]}
            for row in payload["cells"]}


def main() -> int:
    cells = load_cells()
    sensors = sorted({key[1] for key in cells})

    ps.apply()
    # (a) and (b) on the first row, the five-band bar chart across the second: three
    # panels on one row squeezed (c) into a third of the width.
    fig = ps.canvas(4.55)
    outer = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], left=0.115,
                             right=0.995, top=0.950, bottom=0.185,
                             wspace=0.32, hspace=0.50)
    axes = [fig.add_subplot(outer[0, 0]), fig.add_subplot(outer[0, 1]),
            fig.add_subplot(outer[1, 0:2])]

    for sigma, linestyle, tag in ((QUIET, "-", "0"), (NOISY, "--", f"{NOISY:g}")):
        for model in MODELS:
            xs = [m for m in sensors if (model, m, sigma) in cells]
            if not xs:
                continue
            axes[0].plot(xs, [cells[(model, m, sigma)]["s_full"] for m in xs],
                         marker="o", markersize=3, linewidth=1.2, linestyle=linestyle,
                         color=ps.MODEL_COLORS[MODEL_LABEL[model]])
            axes[1].plot(xs, [cells[(model, m, sigma)]["ger"] for m in xs],
                         marker="o", markersize=3, linewidth=1.2, linestyle=linestyle,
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
                                      marker="o", markersize=2.5))
            labels.append(f"{MODEL_LABEL[model]} {sigma:g}")
    # Two rows of four, right under panel (c): eight entries in one row were wider
    # than the figure and their labels touched.
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.004),
               ncol=4, frameon=False, fontsize=ps.FS_LEGEND, columnspacing=1.0,
               handlelength=1.4, labelspacing=0.25)

    ps.style_axis(axes[1], xlabel="sensor count", ylabel="mean global error")
    axes[1].set_yscale("log")
    ps.panel_label(axes[1], "b", x=-0.10, y=1.06)
    top = sensors[-1]
    # The per-estimator W1 error at the top budget used to be written into this
    # panel. Panel (c) already draws exactly those numbers as the noise-free marks
    # of the W1 group, so the four labels only crowded the curves.

    # (c) absolute per-band error with and without noise, at the largest budget.
    # This used to plot the noisy/quiet *ratio* only, and that ratio says nothing
    # about which band fails: on this grid it is largest in the coarse band and
    # falls towards W1 for every estimator (the article used to read it the other
    # way round). What decides the scale count is the absolute error against the
    # 5 % tolerance, so the bars are the noisy errors, the dashes are the same
    # cells without noise, and the tolerance line shows which bands crossed it.
    ax = axes[2]
    width = 0.20
    for index, model in enumerate(MODELS):
        quiet = cells.get((model, top, QUIET))
        noisy = cells.get((model, top, NOISY))
        if not quiet or not noisy:
            continue
        positions = np.arange(len(BANDS)) + (index - 1.5) * width
        values = [noisy["bands"][band] for band in BANDS]
        ax.bar(positions, values, width=width * 0.92,
               color=ps.MODEL_COLORS[MODEL_LABEL[model]],
               label=MODEL_LABEL[model], linewidth=0)
        ax.plot(positions, [quiet["bands"][band] for band in BANDS],
                linestyle="none", marker="_", markersize=9, markeredgewidth=1.4,
                color=ps.MODEL_COLORS[MODEL_LABEL[model]], zorder=4)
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
    ax.legend(frameon=False, fontsize=ps.FS_LEGEND, ncol=1,
              loc="upper left", columnspacing=0.5, handlelength=0.9,
              labelspacing=0.22, borderaxespad=0.15)
    ax.set_title(f"$M$={top}", fontsize=ps.FS_TITLE)

    ps.save(fig, OUT_DIR, "figS02_budget_matrix")
    print(f"  cells drawn: {len(cells)}, sensor counts {sensors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
