#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS01_analytical_anchor.py — the constructed field that the scale count is
checked against.

Why this figure exists
    The scale count is a statistic, so before it is applied to measured flows it is
    applied to a field whose answer is known by construction: five carriers at chosen
    wavenumbers, removed one at a time. If the count reproduces the designed number
    there, a disagreement on the wake is about the flow rather than about the stat.

Panels
    (a) per-band direct error of every constructed case, which is what the count acts
        on: removing a carrier is visible as one band crossing the tolerance
    (b) the scale count the stat reports against the count the construction promised
    (c) the two cases built to share a global error and differ in the count: the
        global error is the same to three digits while the band pattern is not, which
        is the construction the wake experiment imitates

Data
    artifacts/statistics/analytical_benchmark.json
Output
    artifacts/figures/figS01_analytical_anchor.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.figS01_analytical_anchor
"""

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

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
BANDS = ("A4", "W4", "W3", "W2", "W1")
SHORT = {"A_full": "full", "B_del_W1": "no W1", "C_del_W1W2": "no W1,W2",
         "D_del_W3": "no W3", "E1_del_W1_only": "no W1 only",
         "E2_partial_W3": "partial W3"}


def main() -> int:
    payload = json.loads((STATS / "analytical_benchmark.json").read_text(
        encoding="utf-8"))
    cases = payload["cases"]
    names = [name for name in cases if name in SHORT]
    tolerance = float(payload["meta"].get("tau", 0.05))

    ps.apply()
    # (a) gets the whole first row; (b) and (c) share the second. Three panels on
    # one row left the two dense ones about 1.2 in wide.
    fig = ps.canvas(3.55)
    # The two-line point labels of (b) no longer reach past the axes, so the
    # margins give the panels the width the canvas expects instead.
    outer = fig.add_gridspec(2, 2, left=0.085, right=1.0, top=0.945,
                             bottom=0.115, wspace=0.30, hspace=0.62)
    axes = [fig.add_subplot(outer[0, 0:2]), fig.add_subplot(outer[1, 0]),
            fig.add_subplot(outer[1, 1])]

    # ── (a) per-band direct error of each case ──
    ax = axes[0]
    width = 0.16
    for index, band in enumerate(BANDS):
        heights = [max(cases[name]["E_direct_mean"][band], 1e-5)
                  for name in names]
        ax.bar(np.arange(len(names)) + (index - 2) * width, heights,
               width=width * 0.92, color=ps.BAND_COLORS[band], label=band,
               linewidth=0)
    ax.set_yscale("log")
    ax.set_ylim(6e-6, 1.0)
    ax.axhline(tolerance, color=ps.TAU_COLOR, linestyle="--", linewidth=0.9)
    ax.text(len(names) - 0.45, tolerance * 1.25, f"{tolerance:.0%} tolerance",
            color=ps.TAU_COLOR, fontsize=ps.FS_ANNOT, ha="right")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([SHORT[name] for name in names], fontsize=ps.FS_ANNOT,
                       rotation=28, ha="right")
    ps.style_axis(ax, ylabel="per-band direct error", legend=True,
                  legend_kw={"loc": "upper left", "ncol": 5,
                             "fontsize": ps.FS_LEGEND,
                             "columnspacing": 0.6, "handlelength": 0.9})
    ps.panel_label(ax, "a", x=-0.02, y=1.06)

    # ── (b) reported count against the designed count ──
    ax = axes[1]
    expected = [cases[name]["expected_S_full"] for name in names]
    reported = [cases[name]["S_full_mean"] for name in names]
    ax.plot([0, 5.4], [0, 5.4], color=ps.GRAY, linewidth=0.8, linestyle=":")
    ax.plot(expected, reported, linestyle="none", marker="o", markersize=5,
            color=ps.MODEL_COLORS["MLP"], markeredgecolor="white",
            markeredgewidth=0.6)
    # Three points carry six names: (2,2) and (4,4) each hold two cases. Stacking
    # the pairs one above the other left the two long names touching at the printed
    # width, so names that share a point are set as one two-line label and each
    # point sends its label into an empty quadrant (below-right on the lower two,
    # left on the upper two) instead of along the identity line.
    grouped: dict[tuple, list[str]] = {}
    for name, x, y in zip(names, expected, reported):
        grouped.setdefault((round(x, 3), round(y, 3)), []).append(SHORT[name])
    anchor = {(2.0, 2.0): (8, -10, "left", "top"),
              (3.0, 3.0): (0, -11, "center", "top"),
              (4.0, 4.0): (-8, 0, "right", "center"),
              (5.0, 5.0): (-8, 5, "right", "bottom")}
    for (x, y), labels in grouped.items():
        dx, dy, ha, va = anchor.get((x, y), (6, 0, "left", "center"))
        ax.annotate("\n".join(labels), (x, y), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, va=va, linespacing=1.15,
                    fontsize=ps.FS_LEGEND, color=ps.GRAY)
    ax.set_xlim(0, 5.4)
    ax.set_ylim(0, 5.4)
    ps.style_axis(ax, xlabel="designed scale count", ylabel="reported scale count")
    ps.panel_label(ax, "b", x=-0.12, y=1.06)

    # ── (c) the equal-error pair ──
    ax = axes[2]
    for name, colour, label in (("E1_del_W1_only", ps.BAND_COLORS["W4"], "no W1 only"),
                                ("E2_partial_W3", ps.MODEL_COLORS["Ridge"],
                                 "partial W3")):
        errors = [cases[name]["E_direct_mean"][band] for band in BANDS]
        ax.plot(range(len(BANDS)), errors, marker="o", markersize=3.5,
                linewidth=1.2, color=colour,
                label=f"{label}\nGER {cases[name]['GER_mean']:.3f}, "
                      f"$S$={cases[name]['S_full_mean']:.0f}")
    ax.axhline(tolerance, color=ps.TAU_COLOR, linestyle="--", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels(BANDS)
    ps.style_axis(ax, xlabel="band", ylabel="per-band direct error", legend=True,
                  legend_kw={"loc": "lower right", "fontsize": ps.FS_LEGEND,
                             "labelspacing": 0.35, "handlelength": 1.2})
    ps.panel_label(ax, "c", x=-0.12, y=1.06)

    ps.save(fig, OUT_DIR, "figS01_analytical_anchor")
    print(f"  cases drawn: {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
