#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig09_field_vs_task.py — band errors add information the global error lacks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
TASK_TOLERANCE = 0.02
# Triple of fills, light to dark: the rule that keeps the most records is the
# lightest, so a reader scans each group from permissive to strict.
FILLS = ("#D9D9D9", "#7F9DB9", "#1F3864")
EDGE = "#333333"
ACCENT_BLUE = "#2E75B6"

NO_CASES_BRACKET = ((0.3560, 0.4545), (0.4060, 0.4545))   # foot: left, right
NO_CASES_BRACKET_ARM = 0.0125     # how far each end rises, same units
NO_CASES_COLOR = "#7F7F7F"
NO_CASES_LW = 0.8
NO_CASES_LABEL = (0.3560, 0.4685)
NO_CASES_LABEL_HA = "left"

CONDITIONS = (("global_only", "Global only"),
              ("all_bands_within_0.1", "+ Bands $\\leq$ 10%"),
              ("all_bands_within_0.05", "+ Bands $\\leq$ 5%"))
SCORES = (("auc_global", "Global error"),
          ("auc_capacity_matched", "GER logistic"),
          ("auc_bands", "GER + bands"))


def main() -> int:
    conditioned = json.loads((STATS / "scale_conditioned_failure.json")
                             .read_text(encoding="utf-8"))["datasets"]
    protocol = json.loads((STATS / "failure_protocol.json")
                          .read_text(encoding="utf-8"))["datasets"]

    thresholds = {}
    for dataset in ("nc", "rdb"):
        for name, cell in protocol[dataset]["targets"].items():
            if cell.get("acceptance_threshold") is not None:
                thresholds[name] = cell["acceptance_threshold"]

    ps.apply()
    fig = ps.canvas(2.75)
    grid = fig.add_gridspec(1, 2, left=0.060, right=0.995, top=0.905,
                            bottom=0.435, wspace=0.30)
    ax = fig.add_subplot(grid[0, 0])

    tasks = [("nc", "momentum_deficit"), ("nc", "upper_circulation"),
             ("rdb", "volume")]
    short = {"momentum_deficit": "Velocity\ndeficit",
             "upper_circulation": "Upper\ncirculation",
             "volume": "Interior\nvolume"}
    width = 0.26
    for offset, ((field, _legend), fill) in enumerate(zip(CONDITIONS, FILLS)):
        heights = []
        for dataset, name in tasks:
            key = f"tol={TASK_TOLERANCE},ger<={thresholds[name]}"
            cell = conditioned[dataset]["targets"][name][key][field]
            rate = cell.get("failure_rate")
            # An empty acceptance set is not a zero: leave the slot blank and
            # say so once, in words, beside the group.
            valid = rate is not None and bool(cell.get("n"))
            heights.append(100 * rate if valid else np.nan)
        positions = np.arange(len(tasks)) + (offset - 1) * width
        ax.bar(positions, heights, width=width * 0.94, label=_legend, color=fill,
               edgecolor=EDGE, linewidth=0.45, zorder=3)
    ax.text(NO_CASES_LABEL[0], NO_CASES_LABEL[1], "No accepted\ncases",
            transform=fig.transFigure, ha=NO_CASES_LABEL_HA, va="bottom",
            fontsize=ps.FS_ANNOT - 0.5, color=EDGE, linespacing=1.05, zorder=5)
    (bx0, by), (bx1, _) = NO_CASES_BRACKET
    ax.plot([bx0, bx0, bx1, bx1],
            [by + NO_CASES_BRACKET_ARM, by, by, by + NO_CASES_BRACKET_ARM],
            transform=fig.transFigure, color=NO_CASES_COLOR,
            linewidth=NO_CASES_LW, solid_capstyle="butt",
            solid_joinstyle="miter", clip_on=False, zorder=9)
    ax.set_xticks(np.arange(len(tasks)))
    # The cutoff is set in math mode: at the printed width the text-mode version
    # is wider than the spacing between neighbouring groups and the labels touch.
    ax.set_xticklabels([f"{short[name]}\n" + rf"$\mathrm{{GER}}\leq{thresholds[name]:g}$"
                        for _, name in tasks], fontsize=ps.FS_TICK,
                       linespacing=1.15)
    ax.set_xlim(-0.60, len(tasks) - 0.08)
    ax.set_ylim(0.0, 5.0)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ps.style_axis(ax, ylabel="Task failure rate (%)", grid_axis="y")
    ax.set_title("Failure rate after screening", fontsize=ps.FS_TITLE, pad=3.0)
    # Square swatches, not the bar containers: a container legend paints a wide
    # block whose width suggests a bar of that width.
    handles = [Patch(facecolor=fill, edgecolor=EDGE, linewidth=0.45, label=label)
               for (_, label), fill in zip(CONDITIONS, FILLS)]
    ax.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
              fontsize=ps.FS_ANNOT - 0.5, bbox_to_anchor=(0.5, -0.395),
              handlelength=1.0, handleheight=0.8, handletextpad=0.4,
              columnspacing=0.9, labelspacing=0.2, borderaxespad=0.0)
    ps.panel_label(ax, "a", x=-0.135, y=1.02)

    # ── (b) three scores and the increment over the matched baseline ──
    ax = fig.add_subplot(grid[0, 1])
    cells = {}
    for name in ("momentum_deficit", "upper_circulation", "volume"):
        for dataset in ("nc", "rdb"):
            cell = protocol[dataset]["targets"].get(name)
            if cell and np.isfinite(cell.get("auc_bands", np.nan)):
                cells[name] = cell
    usable = list(cells)
    for offset, ((field, label), fill) in enumerate(zip(SCORES, FILLS)):
        values = [cells[name][field] for name in usable]
        positions = np.arange(len(usable)) + (offset - 1) * width
        ax.bar(positions, values, width=width * 0.94, label=label, color=fill,
               edgecolor=EDGE, linewidth=0.45, zorder=3)
    ax.set_xticks(np.arange(len(usable)))
    ax.set_xticklabels([short[name] for name in usable], fontsize=ps.FS_TICK,
                       linespacing=1.15)
    ax.set_xlim(-0.60, len(usable) - 0.08)
    ax.set_ylim(0.0, 1.14)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ps.style_axis(ax, ylabel="ROC AUC", grid_axis="y")
    ax.set_title("Discrimination after screening", fontsize=ps.FS_TITLE, pad=3.0)
    for position, name in zip(np.arange(len(usable)), usable):
        cell = cells[name]
        base = cell["auc_capacity_matched"]
        bands = cell["auc_bands"]
        y_bar = max(base, bands) + 0.055
        ax.plot([position - 0.02, position - 0.02, position + width + 0.02,
                 position + width + 0.02],
                [y_bar - 0.035, y_bar, y_bar, y_bar - 0.035],
                color=ACCENT_BLUE, linewidth=0.6, solid_capstyle="butt",
                zorder=4)
        ax.text(position + 0.5 * width, y_bar + 0.012, f"${bands - base:+.3f}$",
                ha="center", va="bottom", fontsize=ps.FS_ANNOT - 0.3,
                color=ACCENT_BLUE, zorder=5)
    handles = [Patch(facecolor=fill, edgecolor=EDGE, linewidth=0.45, label=label)
               for (_, label), fill in zip(SCORES, FILLS)]
    ax.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
              fontsize=ps.FS_ANNOT - 0.5, bbox_to_anchor=(0.5, -0.395),
              handlelength=1.0, handleheight=0.8, handletextpad=0.4,
              columnspacing=0.9, labelspacing=0.2, borderaxespad=0.0)
    ps.panel_label(ax, "b", x=-0.135, y=1.02)

    ps.save(fig, OUT_DIR, "fig09_field_vs_task")
    print("  targets with AUC:", usable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
