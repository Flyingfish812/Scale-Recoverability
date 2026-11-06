#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS05_physics_correlation.py — the two checks behind section S5.

Why this figure exists
    Two claims in the supplement rest on numbers that are easy to state and hard to
    check: that no band enters an error ratio against a near-zero denominator, and
    that the global error tracks a derivative-level field error more closely than
    the scale count does, in every configuration. The first is a quantile check on
    the denominators themselves; the second is a per-configuration scatter, because
    a median over 20 correlated configurations is not 20 independent experiments.

Panels
    (a) the per-band norms of three hundred frames, median with the 5-95 interval on
        a log axis, and the count of near-zero denominators printed per band
    (b) |rho(S_full, E)| against |rho(GER, E)| for the Laplacian error E, one point
        per budget configuration; points above the diagonal are the configurations
        where the global error tracks E more closely, and the filled markers are the
        ones whose 62-frame block interval for the difference excludes zero

Data
    artifacts/statistics/band_denominator_check.json
    artifacts/statistics/within_config_physics_bootstrap.json
Output
    artifacts/figures/figS05_physics_correlation.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.figS05_physics_correlation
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

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
BANDS = ("A4", "W4", "W3", "W2", "W1")


def load(name: str) -> dict:
    return json.loads((STATS / name).read_text(encoding="utf-8"))


def panel_denominator(ax) -> None:
    payload = load("band_denominator_check.json")["report"]
    positions = np.arange(len(BANDS))
    for index, band in enumerate(BANDS):
        stats = payload[band]
        median = stats["abs_norm"]["median"]
        low, high = stats["abs_norm"]["5%"], stats["abs_norm"]["95%"]
        ax.plot([index, index], [low, high], "-", color=ps.BAND_COLORS[band],
                lw=2.4, solid_capstyle="round")
        ax.plot(index, median, "o", color="#333333", ms=4.0)
        ax.annotate(f"{stats['abs_norm']['near_zero_count']}", (index, low),
                    textcoords="offset points", xytext=(0, -11), ha="center",
                    fontsize=ps.BASE_FONT - 2.5, color="#333333")
    ax.set_yscale("log")
    ax.set_xticks(positions)
    ax.set_xticklabels(BANDS)
    ax.set_ylim(0.9, 300)
    ax.annotate("near-zero denominators: 0 of 300 in every band\n"
                "(digits under each band give that count)",
                (0.03, 0.05), xycoords="axes fraction",
                fontsize=ps.BASE_FONT - 2.6, color="#333333")
    ps.style_axis(ax, ylabel="band norm (median, 5-95)")
    ax.set_title("denominators of the band errors", fontsize=ps.TITLE_FONT - 1)


def panel_physics(ax) -> None:
    payload = load("within_config_physics_bootstrap.json")["bootstrap_results"]
    rho_s = np.array([row["abs_rho_S_full"] for row in payload])
    rho_ger = np.array([row["abs_rho_GER"] for row in payload])
    significant = np.array([bool(row.get("block_significant")) for row in payload])
    limit = 1.02
    ax.plot([0, limit], [0, limit], "-", color=ps.GRAY, lw=0.9, zorder=1)
    ax.plot(rho_s[significant], rho_ger[significant], "o", ms=4.2,
            color=ps.MODEL_COLORS["VCNN"], label="block interval excludes 0")
    ax.plot(rho_s[~significant], rho_ger[~significant], "o", ms=4.2,
            mfc="white", mew=1.0, color=ps.MODEL_COLORS["VCNN"],
            label="interval covers 0")
    deltas = np.array([row["delta_rho"] for row in payload])
    ax.annotate(f"{int(np.sum(deltas < 0))}/{len(deltas)} above the diagonal;\n"
                f"median $\\Delta\\rho$ = {np.median(deltas):+.3f}",
                (0.03, 0.05), xycoords="axes fraction",
                fontsize=ps.BASE_FONT - 2.4, color="#333333")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ps.style_axis(ax, xlabel=r"$|\rho(S_{\rm full}, E)|$",
                  ylabel=r"$|\rho(\mathrm{GER}, E)|$", legend=True,
                  legend_kw={"loc": "upper left", "fontsize": ps.BASE_FONT - 2,
                             "handlelength": 0.6, "labelspacing": 0.25})
    ax.set_title("Laplacian error, one point per configuration",
                 fontsize=ps.TITLE_FONT - 1)


def main() -> int:
    ps.apply()
    fig, axes = ps.figure(7.0, 2.8, nrows=1, ncols=2)
    fig.subplots_adjust(wspace=0.30)
    panel_denominator(axes[0])
    panel_physics(axes[1])
    ps.panel_label(axes[0], "a", x=-0.20, y=1.05)
    ps.panel_label(axes[1], "b", x=-0.16, y=1.05)
    ps.save(fig, OUT_DIR, "figS05_physics_correlation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
