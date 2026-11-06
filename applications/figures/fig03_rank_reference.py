#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig03_rank_reference.py — how much of each band a rank-r POD representation keeps.

Why this figure exists
    Chapter 3 asks what the representation can carry before any estimator is involved.
    The answer is a per-band curve against rank: a band whose error is already over the
    tolerance at the reference rank cannot be recovered by any estimator built on that
    basis, and a band that is well below it leaves room for the estimator to be the
    limiting factor.

Panels
    (a) wake, mean per-band relative error against rank, with the 5 % tolerance
    (b) wake, 95th percentile
    (c) dam break, mean        (d) dam break, 95th percentile

    Mean and percentile are separated because a band can sit at 4 % on average while one
    frame in twenty is at 20 %: the paper's stopping-level statements use the mean, the
    tail belongs in the same picture so a reader can see how thin that margin is.

Data
    artifacts/statistics/rank_reference_estimator_frames.json
Output
    artifacts/figures/fig03_rank_reference.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.fig03_rank_reference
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
DATASETS = (("nc", "wake"), ("rdb_h5", "dam break"))
STATISTICS = (("mean", "mean"), ("q95", "95th percentile"))
TOLERANCE = 0.05


def load() -> dict:
    return json.loads((STATS / "rank_reference_estimator_frames.json").read_text(
        encoding="utf-8"))["datasets"]


def main() -> int:
    data = load()
    ps.apply()
    fig, axes = ps.figure(6.6, 4.3, nrows=2, ncols=2)
    fig.subplots_adjust(wspace=0.28, hspace=0.40)

    for row, (key, label) in enumerate(STATISTICS):
        for column, (dataset, dataset_label) in enumerate(DATASETS):
            axis = axes[row, column]
            block = data.get(dataset)
            if not block:
                continue
            ranks = sorted((int(r) for r in block["ranks"]))
            positions = np.arange(len(ranks))
            for band in BANDS:
                values = [block["ranks"][str(rank)]["bands"][band][key]
                          for rank in ranks]
                # Categorical x: a log axis on four ranks also draws its minor ticks,
                # which collided with the rank labels.
                axis.semilogy(positions, values, marker="o", markersize=3,
                              color=ps.BAND_COLORS[band], linewidth=1.2,
                              label=band)
            # The block-based reference at rank 128 is the number Section 3.4.1
            # quotes (0.0051 wake, 0.0870 dam break). It used to live only in the
            # text, so the figure that carries its caption showed a different frame
            # set without saying so. Drawing it as one open marker per band on the
            # rank-128 column makes the two frame sets distinguishable at a glance.
            # The block reference is a mean, so it belongs on the mean row only.
            block_bands = ((block.get("block_reference") or {}).get("bands") or {}
                           if key == "mean" else {})
            # Offset in x so the open marker does not sit on top of the last
            # filled one; the two values are close by construction.
            last = positions[-1] + 0.16
            for band in BANDS:
                if band not in block_bands:
                    continue
                axis.plot([last], [block_bands[band]], marker="o",
                          markersize=3.4, markerfacecolor="none",
                          markeredgecolor=ps.BAND_COLORS[band],
                          markeredgewidth=1.0, linestyle="none", zorder=6,
                          label="block ref." if band == BANDS[0] else None)
            axis.axhline(TOLERANCE, color=ps.TAU_COLOR, linewidth=0.9,
                         linestyle="--")
            axis.text(-0.42, TOLERANCE * 1.08, "5 %", color=ps.TAU_COLOR,
                      fontsize=ps.BASE_FONT - 1, va="bottom")
            axis.set_xticks(positions)
            axis.set_xticklabels([str(rank) for rank in ranks])
            axis.set_xlim(-0.5, len(ranks) - 0.5 + (0.32 if block_bands else 0.0))
            axis.set_xlabel("POD rank")
            ps.style_axis(axis, ylabel="relative band error", grid_axis="both")
            axis.set_title(f"{dataset_label}: {label}", fontsize=ps.TITLE_FONT)
            if row == 0 and column == 0:
                # One extra entry: the open circle at the last rank is the
                # contiguous-block reference, i.e. the other frame set.
                handles, texts = axis.get_legend_handles_labels()
                axis.legend(handles, texts, frameon=False,
                            fontsize=ps.BASE_FONT - 1.5, ncol=2, loc="lower left")
            ps.panel_label(axis, "abcd"[row * 2 + column], x=-0.30, y=1.02)

    ps.save(fig, OUT_DIR, "fig03_rank_reference")
    wake = data["nc"]
    for rank in ("16", "128"):
        w1 = wake["ranks"][rank]["bands"]["W1"]["mean"]
        print(f"  wake rank {rank}: W1 mean {w1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
