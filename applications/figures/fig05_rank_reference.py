#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig05_rank_reference.py — how much of each band a rank-r POD representation keeps."""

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
    fig, axes = ps.figure(1.0, 3.4, nrows=2, ncols=2)
    fig.subplots_adjust(wspace=0.30, hspace=0.62, bottom=0.175, top=0.925,
                        left=0.079, right=1.0)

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
                axis.semilogy(positions, values,
                              marker=ps.BAND_MARKERS[band], markersize=3,
                              color=ps.BAND_COLORS_VIVID[band], linestyle="-",
                              linewidth=1.1,
                              markerfacecolor=ps.BAND_COLORS_VIVID[band],
                              markeredgecolor=ps.BAND_COLORS_VIVID[band],
                              label=band)
            block_bands = ((block.get("block_reference") or {}).get("bands") or {}
                           if key == "mean" else {})
            # Offset in x so the open marker does not sit on top of the last
            # filled one; the two values are close by construction.
            last = positions[-1] + 0.16
            for band in BANDS:
                if band not in block_bands:
                    continue
                axis.plot([last], [block_bands[band]], marker="o",
                          markersize=4.0, markerfacecolor="none",
                          markeredgecolor=ps.BAND_COLORS_VIVID[band],
                          markeredgewidth=0.9, linestyle="none", zorder=6)
            axis.axhline(TOLERANCE, color=ps.GRAY, linewidth=0.9,
                         linestyle="--", zorder=1)
            axis.set_xticks(positions)
            axis.set_xticklabels([str(rank) for rank in ranks])
            axis.set_xlim(-0.5, len(ranks) - 0.5 + (0.32 if block_bands else 0.0))
            axis.set_xlabel("POD rank, $r$")
            ps.style_axis(axis, ylabel="Relative band error", grid_axis="both")
            # The panel letter travels with the title: placed outside the axes it
            # landed on the y tick labels at this panel width.
            axis.set_title(f"({'abcd'[row * 2 + column]}) "
                           f"{dataset_label.capitalize()}: {label}",
                           fontsize=ps.FS_TITLE, loc="left")

    handles, texts = axes[0, 0].get_legend_handles_labels()
    # the tolerance line and the block reference belong in the same legend: both are
    # annotations shared by the four panels
    handles.append(plt.Line2D([], [], color=ps.GRAY, linestyle="--", linewidth=0.9))
    texts.append(r"$\tau=0.05$")
    handles.append(plt.Line2D([], [], color="black", marker="o", markersize=4.0,
                              markerfacecolor="none", linestyle="none",
                              linewidth=0.9))
    texts.append("Contiguous evaluation, same basis")
    fig.legend(handles, texts, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=7, frameon=False, fontsize=ps.FS_LEGEND - 0.9,
               handlelength=1.5, handletextpad=0.35, columnspacing=0.9,
               labelspacing=0.3)

    ps.save(fig, OUT_DIR, "fig05_rank_reference")
    wake = data["nc"]
    for rank in ("16", "128"):
        w1 = wake["ranks"][rank]["bands"]["W1"]["mean"]
        print(f"  wake rank {rank}: W1 mean {w1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
