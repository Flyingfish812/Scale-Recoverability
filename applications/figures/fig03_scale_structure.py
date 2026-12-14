#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig03_scale_structure.py — what the bands actually look like."""

from __future__ import annotations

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
PANELS = STATS / "band_structure_panels.npz"
BORDER = 8
LIMIT = 0.02          # own colour scale of W1


def main() -> int:
    with np.load(PANELS) as bundle:
        payload = {name: bundle[name] for name in bundle.files}
    snapshot = int(payload["snapshot"])
    fluctuation = payload["fluctuation"]
    components = {band: payload[f"band_{band}"] for band in ("A4", "W4", "W1")}

    ps.apply()
    # Colour stays: the point of the figure is the sign structure of the bands, and a
    # greyscale map of a zero-mean field reads as grey on grey.
    fig = ps.canvas(3.55)
    grid = fig.add_gridspec(2, 2, left=0.028, right=0.998, top=0.935,
                            bottom=0.040, wspace=0.12, hspace=0.26)
    items = (("a", fluctuation, r"$u-\bar u$"),
             ("b", components["A4"], r"$P_{A_4}(u-\bar u)$"),
             ("c", components["W4"], r"$P_{W_4}(u-\bar u)$"),
             ("d", components["W1"], r"$P_{W_1}(u-\bar u)$"))
    for index, (letter, field, title) in enumerate(items):
        axis = fig.add_subplot(grid[index // 2, index % 2])
        scale = float(np.quantile(np.abs(field), 0.999))
        image = axis.imshow(field, cmap="RdBu_r", vmin=-scale, vmax=scale,
                            aspect="equal", interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(title, fontsize=ps.FS_TITLE, pad=2.5)
        ps.panel_label(axis, letter, x=-0.02, y=1.01)
        if letter == "d":
            axis.add_patch(plt.Rectangle((BORDER - 0.5, BORDER - 0.5),
                                         field.shape[1] - 2 * BORDER,
                                         field.shape[0] - 2 * BORDER,
                                         fill=False, edgecolor="black",
                                         linewidth=0.7, linestyle="--"))
        bar = plt.colorbar(image, ax=axis, orientation="horizontal",
                           fraction=0.045, pad=0.035, aspect=32,
                           ticks=[-scale, 0.0, scale])
        bar.ax.set_xticklabels([f"{-scale:.2f}", "0", f"{scale:.2f}"])
        bar.ax.tick_params(labelsize=ps.FS_LEGEND, length=2, pad=1.5)

    ps.save(fig, OUT_DIR, "fig03_scale_structure")
    print(f"  snapshot {snapshot}; per-panel scale from the 99.9th percentile")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
