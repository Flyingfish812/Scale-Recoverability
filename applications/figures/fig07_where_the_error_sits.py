#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig07_where_the_error_sits.py — which band carries the task error, and what one
more band buys.

Why this figure exists
    Chapters 5.3 and 5.4 explain a difference the earlier chapters only measured. A
    linear task can be split band by band, so the question "where does the task error
    come from" has an exact answer, and the answer is not the same as "which band is
    largest": the contributions cancel. The same figure carries the marginal value of
    one more band, and the reference-versus-reconstruction comparison that decides
    whether a stopping level chosen on the true field transfers to a reconstruction.

Panels
    (a) the signed per-band contribution to the task error, drawn as one exact
        record per linear task: the five bars of a row sum to +-1 because they are
        divided by that frame's |Delta J|, and the black diamond is that sum. The
        frame is stored in the artifact (the one closest to the median |Delta J|),
        so the reader can check the identity on the same numbers the table means
        summarise
    (b) the task risk of the scored reconstruction at each cumulative level, with the
        moving-block interval, and the first band's gain with its own interval
    (c) the same quantity on the reference field beside the reconstruction of the
        same frames, for the four wake tasks in a 2x2 block, on a logarithmic
        axis in each case: the reference falls by orders of magnitude and the
        reconstruction does not, the residual level differing by task

Data
    artifacts/statistics/linear_band_attribution.json (panel a)
    artifacts/statistics/marginal_gain_audit.json (panel b)
    artifacts/statistics/truncation_truth_vs_pred.json (panel c)
Output
    artifacts/figures/fig07_where_the_error_sits.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.fig07_where_the_error_sits
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(os.environ.get("LUNA_ROOT", "/home/wyr/projects/Luna")).resolve()
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "applications" / "figures"))

import style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = Path(os.environ.get("FIG_OUT", str(_ROOT / "artifacts" / "figures")))
BANDS = ("A4", "W4", "W3", "W2", "W1")
LEVEL_SHORT = ("A4", "+W4", "+W3", "+W2", "+W1")
TASK_LABEL = {"deficit": "wake deficit", "circulation": "wake circulation",
              "volume": "dam-break volume",
              "radial_moment": "dam-break radial moment"}
MARGINAL_CELL = (30, 0.01)     # sensors, sigma: the cell Section 5.4.1 quotes


def panel_attribution(ax) -> None:
    """One exact record per task: the five contributions sum to Delta J's sign.

    The artifact also carries the per-band *means*, and the earlier version of this
    panel stacked those means after dividing by |sum of the means|. That is not the
    quantity the text defines: the sum of the per-band means is the mean of Delta J,
    which on a cancelling task is close to zero, so dividing by it inflated every
    bar by an order of magnitude and the stack no longer ended at any frame's task
    error. The panel therefore draws the representative frame the artifact stores —
    the one whose |Delta J| is closest to the median — on which
    sum_b c_b / |Delta J| = sign(Delta J) holds to round-off, and the black diamond
    is that exact total. The mean-level summary stays in the table.
    """
    payload = json.loads((STATS / "linear_band_attribution.json").read_text(
        encoding="utf-8"))
    tasks = []
    for dataset, block in payload["datasets"].items():
        for name, entry in block["tasks"].items():
            tasks.append((dataset, name, entry))

    labels, rows = [], []
    for row, (dataset, name, entry) in enumerate(tasks):
        representative = entry["representative"]
        values = [representative["normalised"][band] for band in BANDS]
        total = float(sum(values))
        running = 0.0
        for index, band in enumerate(BANDS):
            value = values[index]
            ax.barh(row, value, left=running, height=0.55,
                    color=ps.BAND_COLORS[band], edgecolor="white", linewidth=0.4,
                    label=band if row == 0 else None)
            running += value
        ax.plot([total], [row], marker="D", markersize=4.5, color="black",
                markeredgecolor="white", markeredgewidth=0.6, zorder=5)
        # The diamond is the stack end by construction; the annotation states the
        # frame, the task error it corresponds to, and the cancellation measured on
        # that same frame — never a dataset-level median.
        ax.annotate(f"frame {representative['frame_position']}"
                    f"  $\\Delta J$={representative['delta']:+.2e}"
                    f"  $\\kappa$={representative['kappa']:.2f}",
                    (0.02, row - 0.40), xycoords=("axes fraction", "data"),
                    ha="left", va="top", fontsize=ps.BASE_FONT - 1.5,
                    color=ps.GRAY)
        labels.append(TASK_LABEL.get(name, name))
        rows.append(row)
    ax.set_yticks(rows)
    ax.set_yticklabels(labels, fontsize=ps.BASE_FONT - 1)
    ax.axvline(0.0, color="#333333", linewidth=0.7)
    ax.set_xlim(-1.45, 1.75)
    ax.set_ylim(-0.78, len(tasks) - 0.42)
    ps.style_axis(ax, xlabel="signed contribution in units of $|\\Delta J|$, one frame per task",
                  legend=True,
                  legend_kw={"loc": "upper left", "ncol": 5,
                             "bbox_to_anchor": (0.0, -0.21),
                             "fontsize": ps.BASE_FONT - 1.5,
                             "columnspacing": 0.7, "handlelength": 0.9,
                             "handletextpad": 0.4, "frameon": False})
    ps.panel_label(ax, "a", x=-0.34)


def panel_marginal(ax) -> None:
    rows = json.loads((STATS / "marginal_gain_audit.json").read_text(
        encoding="utf-8"))["rows"]
    sensors, sigma = MARGINAL_CELL
    row = next(r for r in rows
               if r["estimator"] == "learned" and r["sensor_count"] == sensors
               and abs(r["sigma"] - sigma) < 1e-12 and r["task"] == "deficit")
    risk = np.array(row["risk"])
    low = np.array([band[0] for band in row["risk_ci"]])
    high = np.array([band[1] for band in row["risk_ci"]])
    x = np.arange(len(risk))
    ax.plot(x, risk, marker="o", markersize=3.5, linewidth=1.3,
            color=ps.MODEL_COLORS["MLP"], label="task risk")
    ax.fill_between(x, low, high, color=ps.MODEL_COLORS["MLP"], alpha=0.18,
                    linewidth=0)
    gain = row["gain"][0]
    gain_low, gain_high = row["gain_ci"][0]
    ax.annotate(f"risk reduction\nfrom $W_4$: {gain:.4f}\n"
                f"[{gain_low:.4f}, {gain_high:.4f}]",
                (0.99, 0.93), xycoords="axes fraction", ha="right", va="top",
                fontsize=ps.BASE_FONT - 2, color=ps.GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_SHORT, fontsize=ps.BASE_FONT - 1)
    ps.style_axis(ax, xlabel="cumulative levels kept", ylabel="task risk")
    ax.set_title(f"wake deficit, $M$={sensors}, $\\sigma$={sigma:g}",
                 fontsize=ps.TITLE_FONT - 1)
    ps.panel_label(ax, "b", x=-0.28)


FOUR_TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
FOUR_LABEL = {"deficit": "wake deficit", "circulation": "wake circulation",
              "momentum_flux": "flux-related integral",
              "enstrophy": "enstrophy surrogate"}
LEVEL_KEYS = ("A4", "A4+W4", "A4+W4+W3", "A4+W4+W3+W2", "all")


def panel_truth_pred(panels) -> None:
    payload = json.loads((STATS / "truncation_truth_vs_pred.json").read_text(
        encoding="utf-8"))
    x = np.arange(len(LEVEL_KEYS))
    floor = 1e-7
    for ax, name in zip(panels, FOUR_TASKS):
        entry = payload["tasks"][name]["levels"]
        truth = np.array([entry[key]["truth"]["mean"] for key in LEVEL_KEYS])
        pred = np.array([entry[key]["prediction"]["mean"] for key in LEVEL_KEYS])
        ax.semilogy(x, np.maximum(truth, floor), marker="s", markersize=3.0,
                    linewidth=1.1, color=ps.BAND_COLORS["A4"],
                    label="reference field")
        ax.semilogy(x, np.maximum(pred, floor), marker="o", markersize=3.0,
                    linewidth=1.1, color=ps.MODEL_COLORS["MLP"],
                    label="reconstruction")
        visible = np.concatenate([pred[pred > 0], truth[truth > 0]])
        top = float(np.max(visible)) if visible.size else 1.0
        ax.set_ylim(floor * 0.8, top * 30.0)
        ax.set_xlim(-0.3, len(LEVEL_KEYS) - 0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k + 1) for k in range(len(LEVEL_KEYS))],
                           fontsize=ps.BASE_FONT - 1.5)
        ax.set_title(FOUR_LABEL[name], fontsize=ps.TITLE_FONT - 1.5, pad=2.0)
        ps.style_axis(ax, xlabel=None, ylabel=None)
        ax.set_xlabel("cumulative bands kept", fontsize=ps.BASE_FONT - 1.8,
                      labelpad=1.0)
        ax.set_ylabel("task risk $R_J$", fontsize=ps.BASE_FONT - 1.8,
                      labelpad=1.5)
        if name == FOUR_TASKS[0]:
            ax.legend(frameon=False, fontsize=ps.BASE_FONT - 3.0, loc="lower left",
                      handlelength=1.6, borderpad=0.1, labelspacing=0.3)
    ps.panel_label(panels[0], "c", x=-0.34, y=1.20)


def main() -> int:
    ps.apply()
    fig = plt.figure(figsize=(7.3, 4.60))
    grid_all = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.98],
                                left=0.075, right=0.985, bottom=0.075, top=0.935,
                                wspace=0.55, hspace=0.60)
    ax_a = fig.add_subplot(grid_all[0, 0:2])
    ax_b = fig.add_subplot(grid_all[0, 2:4])
    panels = [fig.add_subplot(grid_all[1, j]) for j in range(4)]

    panel_attribution(ax_a)
    panel_marginal(ax_b)
    panel_truth_pred(panels)

    ps.save(fig, OUT_DIR, "fig07_where_the_error_sits")
    print("  panels: attribution (4 linear tasks, one exact frame each), marginal gain "
          f"(deficit, M={MARGINAL_CELL[0]} sigma={MARGINAL_CELL[1]}), "
          "truth vs prediction for four wake tasks (full-width row)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
