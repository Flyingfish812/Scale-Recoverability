#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig08_attribution.py — where the task error sits, band by band."""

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
TASK_LABEL = {"deficit": "wake deficit", "circulation": "wake circulation",
              "volume": "dam-break volume",
              "radial_moment": "dam-break radial moment"}


def main() -> int:
    payload = json.loads((STATS / "linear_band_attribution.json")
                         .read_text(encoding="utf-8"))
    tasks = []
    for dataset, block in payload["datasets"].items():
        for name, entry in block["tasks"].items():
            tasks.append((dataset, name, entry))

    ps.apply()
    ps.mono()
    fig, ax = ps.figure(1.0, 1.95)
    fig.subplots_adjust(left=0.245, right=0.945, top=0.915, bottom=0.255)
    widest = 0.0

    for row, (dataset, name, entry) in enumerate(tasks):
        representative = entry["representative"]
        values = [representative["normalised"][band] for band in BANDS]
        positive = negative = 0.0
        for index, band in enumerate(BANDS):
            value = values[index]
            # White bars with a hatch per band: a dark fill hid the band edges
            # and made the small contributions unreadable.
            if value >= 0.0:
                ax.barh(row, value, left=positive, height=0.55,
                        edgecolor="black", linewidth=0.45,
                        label=band if row == 0 else None,
                        **ps.BAND_FILLS[band])
                positive += value
            else:
                ax.barh(row, value, left=negative, height=0.55,
                        edgecolor="black", linewidth=0.45,
                        label=band if row == 0 else None,
                        **ps.BAND_FILLS[band])
                negative += value
        net = float(np.sum(values))
        ax.plot([net], [row], marker="D", markersize=3.4, color="black",
                markeredgecolor="white", markeredgewidth=0.6, zorder=5)
        ax.annotate(f"$\\kappa$={representative['kappa']:.2f}",
                    (1.012, row), xycoords=("axes fraction", "data"),
                    ha="left", va="center", fontsize=ps.FS_ANNOT,
                    color=ps.GRAY, annotation_clip=False)
        ax.annotate(TASK_LABEL.get(name, name), (0.0, row),
                    xycoords=("axes fraction", "data"), xytext=(-6, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=ps.FS_TICK, annotation_clip=False)
        widest = max(widest, positive, -negative)

    ax.set_yticks([])
    ax.axvline(0.0, color="black", linewidth=0.6)
    limit = 1.05 * widest
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.62, len(tasks) - 0.38)
    ax.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.grid(True, axis="x", which="major")
    ax.grid(False, axis="y")
    ps.style_axis(ax, xlabel="signed contribution in units of $|\\Delta J|$")
    ax.legend(fontsize=ps.FS_LEGEND, loc="upper left", ncol=5, frameon=False,
              bbox_to_anchor=(0.0, -0.33), handlelength=0.9, handletextpad=0.35,
              columnspacing=0.8, borderpad=0.0)

    ps.save(fig, OUT_DIR, "fig08_attribution")
    print(f"  tasks drawn: {[name for _, name, _ in tasks]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
