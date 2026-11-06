#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS06_budget_matrix.py — the sensor-by-noise budget, read as a matrix.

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
    artifacts/figures/figS06_budget_matrix.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.figS06_budget_matrix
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


def aggregate() -> dict:
    """Mean global error, mean scale count and per-band errors per cell."""
    records = json.loads((STATS / "band_error_records.json").read_text(
        encoding="utf-8"))["records"]
    cells = defaultdict(lambda: {"ger": [], "s_full": [], "bands": defaultdict(list)})
    for row in records:
        key = (row["model"], row["sensor_count"], row["noise_sigma"])
        cells[key]["ger"].append(row["global_error"])
        cells[key]["s_full"].append(row["s_full"])
        for band in BANDS:
            cells[key]["bands"][band].append(row["band_errors"][band]["total"])
    out = {}
    for key, cell in cells.items():
        out[key] = {"ger": float(np.mean(cell["ger"])),
                    "s_full": float(np.mean(cell["s_full"])),
                    "bands": {band: float(np.mean(values))
                              for band, values in cell["bands"].items()}}
    return out


def main() -> int:
    cells = aggregate()
    sensors = sorted({key[1] for key in cells})

    ps.apply()
    fig, axes = ps.figure(7.2, 2.95, nrows=1, ncols=3,
                          gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    fig.subplots_adjust(wspace=0.52, bottom=0.30)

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
    ps.panel_label(axes[0], "a", x=-0.30)
    # One figure-level legend: eight entries are too many to place inside a panel
    # without covering a curve.
    handles, labels = [], []
    for model in MODELS:
        for sigma, linestyle in ((QUIET, "-"), (NOISY, "--")):
            handles.append(plt.Line2D([], [], color=ps.MODEL_COLORS[MODEL_LABEL[model]],
                                      linewidth=1.3, linestyle=linestyle,
                                      marker="o", markersize=2.5))
            labels.append(f"{MODEL_LABEL[model]} {sigma:g}")
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False,
               fontsize=ps.BASE_FONT - 3.5, columnspacing=1.0,
               handlelength=1.6)

    ps.style_axis(axes[1], xlabel="sensor count", ylabel="mean global error")
    axes[1].set_yscale("log")
    ps.panel_label(axes[1], "b", x=-0.30)
    top = sensors[-1]
    for index, model in enumerate(MODELS):
        cell = cells.get((model, top, QUIET))
        if not cell:
            continue
        axes[1].annotate(f"{MODEL_LABEL[model]}  W1 {cell['bands']['W1']:.3f}",
                         (top, cell["ger"]), textcoords="offset points",
                         xytext=(3, -1 - 3 * (index % 2)), fontsize=ps.BASE_FONT - 3.5,
                         color=ps.MODEL_COLORS[MODEL_LABEL[model]])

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
    ax.axhline(TOLERANCE, color=ps.TAU_COLOR, linestyle="--", linewidth=0.9)
    ax.text(0.02, TOLERANCE * 1.15, "5 %", color=ps.TAU_COLOR,
            fontsize=ps.BASE_FONT - 2, va="bottom",
            transform=ax.get_yaxis_transform())
    ax.set_yscale("log")
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels(BANDS)
    ps.style_axis(ax, xlabel="band", ylabel="band error, bar $\\sigma$=0.1")
    ax.yaxis.labelpad = 1.0
    ps.panel_label(ax, "c", x=-0.22)
    # The tallest bars sit in the fine bands, so the coarse-band corner is empty.
    ax.legend(frameon=False, fontsize=ps.BASE_FONT - 3, ncol=1,
              loc="upper left", columnspacing=0.5, handlelength=0.9,
              title="dash: $\\sigma$=0", title_fontsize=ps.BASE_FONT - 3.5)
    ax.set_title(f"$M$={top}", fontsize=ps.TITLE_FONT - 1)

    # The noise paragraph in Section 4.3.2 quotes these numbers per estimator, so
    # they are stored next to the drawing instead of being typed into the prose.
    summary = {"description": "per-band error with and without the noisiest level, "
                             "at the largest sensor budget",
               "sensor_count": top, "quiet_sigma": QUIET, "noisy_sigma": NOISY,
               "tolerance": TOLERANCE, "models": {}}
    for model in MODELS:
        quiet = cells.get((model, top, QUIET))
        noisy = cells.get((model, top, NOISY))
        if not quiet or not noisy:
            continue
        entry = {"noisy": {}, "quiet": {}, "ratio": {}}
        for band in BANDS:
            entry["noisy"][band] = float(noisy["bands"][band])
            entry["quiet"][band] = float(quiet["bands"][band])
            entry["ratio"][band] = (float(noisy["bands"][band])
                                    / max(float(quiet["bands"][band]), 1e-30))
        entry["n_bands_over_tolerance"] = int(sum(
            1 for band in BANDS if entry["noisy"][band] > TOLERANCE))
        summary["models"][MODEL_LABEL[model]] = entry
    (STATS / "noise_band_summary.json").write_text(json.dumps(summary, indent=1),
                                                   encoding="utf-8")

    ps.save(fig, OUT_DIR, "figS06_budget_matrix")
    print(f"  cells drawn: {len(cells)}, sensor counts {sensors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
