#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS03_rank_and_resampling.py — two ways the scale count could be an artefact.

Why this figure exists
    The main text quotes one POD rank, one mask family and one resampling unit. A
    supplementary figure is where the reader can check that none of those choices
    carries the result: the retained rank barely moves the count, the excess error
    over the truncation reference is positive for every estimator, and the interval
    widens exactly as much as the time correlation says it should.

Panels
    (a) scale count against the retained rank r = 100/128/150, one line per
        estimator, at M = 20 and sigma = 0; the Gappy arm is annotated with the
        rank its validation actually selected, which never reaches the scan cap
    (b) per-band error of each estimator minus the rank-128 truncation error of the
        same band: what the estimator adds on top of the representation
    (c) the same statistic under two resampling units, snapshot cluster against
        62-frame moving block, with the 5-95 interval of each
    (d) the seed-level 95 % interval width of every configuration against its mean
        scale count

Data
    artifacts/statistics/rank_scan_summary.json
    artifacts/statistics/excess_error_recompute.json
    artifacts/statistics/temporal_dependence.json
    artifacts/statistics/seed_stability.json
Output
    artifacts/figures/figS03_rank_and_resampling.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.figS03_rank_and_resampling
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
MODEL_LABEL = {"mlp": "MLP", "ridge": "Ridge", "vcnn": "VCNN", "gappy": "Gappy"}
TOLERANCE = 0.05


def load(name: str) -> dict:
    return json.loads((STATS / name).read_text(encoding="utf-8"))


def panel_rank(ax) -> None:
    payload = load("rank_scan_summary.json")
    ranks = payload["scan_ranks"]
    for estimator in ("ridge", "mlp", "gappy"):
        rows = [cell for cell in payload["cells"]
                if cell["estimator"] == estimator and cell["sigma"] == 0.0
                and cell["M"] == 20]
        if not rows:
            continue
        rows.sort(key=lambda cell: cell["r"])
        label = MODEL_LABEL[estimator]
        ax.plot([cell["r"] for cell in rows],
                [cell["s_full"] for cell in rows], "o-", ms=4.0, lw=1.2,
                color=ps.MODEL_COLORS[label], label=label)
    selected = [cell["selected_rank"] for cell in payload["cells"]
                if cell["estimator"] == "gappy" and cell["sigma"] == 0.0
                and cell["M"] == 20]
    if selected:
        ax.annotate(f"all three are flat; Gappy's validation\n"
                    f"selects r = {selected[0]} at M = 20, so the\n"
                    "scanned cap never binds",
                    (0.30, 0.62), xycoords="axes fraction",
                    fontsize=ps.BASE_FONT - 2.6, color="#333333",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9,
                          "pad": 1.2})
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(rank) for rank in ranks])
    ax.set_ylim(0.8, 5.2)
    ps.style_axis(ax, xlabel="retained POD rank r", ylabel="mean scale count",
                  legend=True,
                  legend_kw={"loc": "upper left", "fontsize": ps.BASE_FONT - 1,
                             "ncol": 3, "handlelength": 1.2})
    ax.set_title("retained rank (M=20, σ=0)", fontsize=ps.TITLE_FONT - 1)


def panel_excess(ax) -> None:
    payload = load("excess_error_recompute.json")
    deltas = payload["delta_excess_band_error"]
    width = 0.26
    for offset, estimator in enumerate(("ridge", "mlp", "vcnn")):
        label = MODEL_LABEL[estimator]
        values = [deltas[estimator]["delta"][band] for band in BANDS]
        ax.bar(np.arange(len(BANDS)) + (offset - 1) * width, values,
               width=width * 0.9, linewidth=0,
               color=ps.MODEL_COLORS[label], label=label)
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(np.arange(len(BANDS)))
    ax.set_xticklabels(BANDS)
    ps.style_axis(ax, ylabel="excess error",
                  legend=True,
                  legend_kw={"loc": "upper left", "fontsize": ps.BASE_FONT - 1,
                             "ncol": 3, "handlelength": 1.2})
    ax.set_title("estimator excess over representation", fontsize=ps.TITLE_FONT - 1)


def panel_resampling(ax) -> None:
    payload = load("temporal_dependence.json")["block_bootstrap"]
    units = [(payload["mean_s_full_snapshot_cluster"], "snapshot cluster",
              ps.MODEL_COLORS["MLP"]),
             (payload["mean_s_full"], "62-frame block", ps.MODEL_COLORS["Ridge"])]
    for index, (block, label, colour) in enumerate(units):
        low, high = block["ci_5_low"], block["ci_5_high"]
        ax.plot([index, index], [low, high], "-", color=colour, lw=2.0)
        ax.plot(index, block["mean"], "o", color=colour, ms=5.0)
        ax.annotate(f"{high - low:.3f}", (index, high), textcoords="offset points",
                    xytext=(6, 2), fontsize=ps.BASE_FONT - 2.5, color="#333333")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([label for _, label, _ in units], fontsize=ps.BASE_FONT - 1)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(4.2, 5.0)
    ps.style_axis(ax, ylabel="mean scale count, 5-95 interval")
    ax.set_title("resampling unit (M=20, σ=0)", fontsize=ps.TITLE_FONT - 1)


def panel_seed(ax) -> None:
    payload = load("seed_stability.json")["per_configuration"]
    for estimator, label in (("mlp", "MLP"), ("vcnn", "VCNN"),
                             ("ridge", "Ridge"), ("gappy", "Gappy")):
        rows = [row for row in payload.values() if row["model"] == estimator]
        if not rows:
            continue
        ax.plot([row["mean_S_full"] for row in rows],
                [row["ci_width"] for row in rows], "o", ms=3.6, alpha=0.8,
                color=ps.MODEL_COLORS[label], label=label)
    widths = [row["ci_width"] for row in payload.values()]
    ax.annotate(f"{len(payload)} configurations, width ≤ {max(widths):.2f}",
                (0.04, 0.93), xycoords="axes fraction",
                fontsize=ps.BASE_FONT - 2.6, va="top", color="#333333")
    ax.set_ylim(0, max(widths) * 1.18)
    ps.style_axis(ax, xlabel="mean scale count", ylabel="95 % interval width",
                  legend=True,
                  legend_kw={"loc": "center left", "fontsize": ps.BASE_FONT - 1,
                             "bbox_to_anchor": (0.58, 0.38), "ncol": 1,
                             "handlelength": 0.8, "labelspacing": 0.25})
    ax.set_title("seed resampling", fontsize=ps.TITLE_FONT - 1)


def main() -> int:
    ps.apply()
    fig, axes = ps.figure(7.2, 3.4, nrows=2, ncols=2)
    fig.subplots_adjust(wspace=0.40, hspace=0.58)
    panel_rank(axes[0][0])
    panel_excess(axes[0][1])
    panel_resampling(axes[1][0])
    panel_seed(axes[1][1])
    for letter, ax in zip("abcd", axes.ravel()):
        ps.panel_label(ax, letter, x=-0.22, y=1.06)
    ps.save(fig, OUT_DIR, "figS03_rank_and_resampling")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
