#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig10_risk.py — the risk of keeping bands, on the true field and on a reconstruction."""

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
from matplotlib.ticker import LogLocator  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
FOUR_TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
FOUR_LABEL = {"deficit": "Velocity deficit",
              "circulation": "Upper circulation",
              "momentum_flux": "Flux-related integral",
              "enstrophy": "Enstrophy surrogate"}
LEVEL_KEYS = ("A4", "A4+W4", "A4+W4+W3", "A4+W4+W3+W2", "all")
FLOOR = 1e-7
KEEP = 4                     # levels at which the reference field is nonzero
REC_COLOR = "#1F3864"        # navy: the reconstruction
REF_COLOR = "#8C8C8C"        # grey: the reference field

MARK_START = (0.2770, 0.8000)   # lower end of the stroke
MARK_END = (0.2760, 0.8170)     # upper end of the stroke
MARK_COLOR = REC_COLOR          # same navy as the reconstruction curve
MARK_LW = 1.4                   # stroke width in pt (the curve itself is 1.2)
MARK_LABEL = (0.2850, 0.8230)   # label anchor, same layer coordinates
MARK_LABEL_TEXT = "$+{rise:.0f}\\%$ on adding $W_2$"
MARK_LEVELS = (3, 4)            # only used to compute the percentage above


def main() -> int:
    payload = json.loads((STATS / "truncation_truth_vs_pred.json")
                         .read_text(encoding="utf-8"))
    x = np.arange(len(LEVEL_KEYS))

    ps.apply()
    fig = ps.canvas(3.98)
    fig.subplots_adjust(left=0.098, right=1.0, top=0.925, bottom=0.152,
                        wspace=0.42, hspace=0.40)
    grid = fig.add_gridspec(2, 2)
    panels = [fig.add_subplot(grid[index // 2, index % 2]) for index in range(4)]

    for index, (ax, name) in enumerate(zip(panels, FOUR_TASKS)):
        entry = payload["tasks"][name]["levels"]
        truth = np.array([entry[key]["truth"]["mean"] for key in LEVEL_KEYS])
        pred = np.array([entry[key]["prediction"]["mean"] for key in LEVEL_KEYS])
        ax.semilogy(x[:KEEP], np.maximum(truth[:KEEP], FLOOR), linestyle="--",
                    marker="s", markersize=3.0, linewidth=1.0, color=REF_COLOR,
                    markerfacecolor="white", markeredgecolor=REF_COLOR,
                    markeredgewidth=0.7, label="Reference field")
        ax.semilogy(x, np.maximum(pred, FLOOR), linestyle="-", marker="o",
                    markersize=3.0, linewidth=1.2, color=REC_COLOR,
                    markerfacecolor=REC_COLOR, markeredgecolor=REC_COLOR,
                    markeredgewidth=0.5, label="Reconstructed field")
        low = float(np.min(np.concatenate([pred, truth[:KEEP]])))
        top = float(np.max(np.concatenate([pred, truth[:KEEP]])))
        y_zero = low / 8.0
        ax.semilogy([x[KEEP]], [y_zero], linestyle="none", marker="v",
                    markersize=4.0, markerfacecolor="white",
                    markeredgecolor=REF_COLOR, markeredgewidth=0.7,
                    label=r"$R_J^{\rm ref}(5)=0$")
        ax.set_ylim(y_zero / 3.0, top * 8.0)
        ax.set_xlim(0.62, 5.38)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k + 1) for k in range(len(LEVEL_KEYS))])
        ax.set_title(FOUR_LABEL[name], fontsize=ps.FS_TITLE, pad=3.0)
        ps.panel_label(ax, "abcd"[index], x=-0.150, y=1.045)
        ps.style_axis(ax, xlabel="$k$", ylabel="$R_J(k)$", grid_axis="y")
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax.yaxis.set_label_coords(-0.180, 0.5)

    entry = payload["tasks"]["deficit"]["levels"]
    pred_a = np.array([entry[key]["prediction"]["mean"] for key in LEVEL_KEYS])
    k0, k1 = MARK_LEVELS
    rise = 100.0 * (float(pred_a[k1 - 1]) / float(pred_a[k0 - 1]) - 1.0)

    overlay = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, zorder=10)
    overlay.set_axis_off()
    overlay.patch.set_alpha(0.0)
    overlay.plot([MARK_START[0], MARK_END[0]], [MARK_START[1], MARK_END[1]],
                 transform=fig.transFigure, color=MARK_COLOR,
                 linewidth=MARK_LW, solid_capstyle="butt", clip_on=False,
                 zorder=10)
    overlay.text(MARK_LABEL[0], MARK_LABEL[1],
                 MARK_LABEL_TEXT.format(rise=rise),
                 transform=fig.transFigure, fontsize=ps.FS_ANNOT,
                 ha="center", va="bottom", zorder=11)

    handles, labels = panels[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.55, -0.012),
               ncol=3, frameon=False, fontsize=ps.FS_LEGEND, handlelength=2.0,
               handletextpad=0.5, columnspacing=1.8)

    ps.save(fig, OUT_DIR, "fig10_risk")
    deficit = payload["tasks"]["deficit"]["levels"]
    print(f"  deficit: reference {deficit['A4+W4+W3']['truth']['mean']:.2e} -> "
          f"{deficit['A4+W4+W3+W2']['truth']['mean']:.2e}, reconstruction "
          f"{deficit['A4+W4+W3']['prediction']['mean']:.2e} -> "
          f"{deficit['A4+W4+W3+W2']['prediction']['mean']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
