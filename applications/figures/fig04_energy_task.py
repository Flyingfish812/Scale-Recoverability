#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig04_energy_task.py — field energy is coarse, task requirements are not."""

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
FLOOR = 1e-5
SHARE_COLOR = ps.BAND_COLORS_VIVID["A4"]
TASK_LABEL = {"deficit": "Velocity deficit", "circulation": "Upper circulation",
              "momentum_flux": "Flux integral", "enstrophy": "Enstrophy",
              "volume": "Interior volume", "radial_moment": "Radial moment"}
TASK_ORDER = ("deficit", "momentum_flux", "circulation", "enstrophy")
RDB_ORDER = ("volume", "radial_moment")


def panel_title(axis, letter: str, text: str) -> None:
    axis.text(0.0, 1.015, f"({letter})", transform=axis.transAxes,
              fontsize=ps.FS_LABEL - 0.5, fontweight="bold", va="bottom",
              ha="left", clip_on=False)
    axis.text(0.150, 1.015, text, transform=axis.transAxes, fontsize=8.5,
              va="bottom", ha="left", clip_on=False)


def draw_shares(axis, series, letter, title) -> None:
    """Band energy shares as markers with quantile whiskers."""
    positions = np.arange(len(BANDS))
    for index, (label, values, low, high, marker, filled) in enumerate(series):
        offset = 0.0 if len(series) == 1 else (-0.10 if index == 0 else 0.10)
        axis.errorbar(positions + offset, values,
                      yerr=[np.array(values) - np.array(low),
                            np.array(high) - np.array(values)],
                      fmt=marker, markersize=3.4, color=SHARE_COLOR,
                      markerfacecolor=SHARE_COLOR if filled else "white",
                      markeredgecolor=SHARE_COLOR, markeredgewidth=0.7,
                      elinewidth=0.7, capsize=2.0, capthick=0.7, zorder=3,
                      label=label)
    axis.set_yscale("log")
    axis.set_xticks(positions)
    axis.set_xticklabels(BANDS)
    # headroom above the coarsest point, so the legend never sits on a whisker
    axis.set_ylim(1e-5, 40.0)
    ps.style_axis(axis, xlabel="Wavelet band", ylabel="Band energy share",
                  grid_axis="y")
    panel_title(axis, letter, title)


def draw_truncation(axis, curves: dict, order, letter: str, title: str,
                    legend_kwargs: dict) -> None:
    levels = range(1, 5)
    for task in order:
        block = curves[task]
        rows = {row["k"]: row for row in block["levels"]}
        median = np.array([max(rows[k]["e_normalised_quantiles"]["median"], FLOOR)
                           for k in levels])
        low = np.array([max(rows[k]["e_normalised_quantiles"]["q25"], FLOOR)
                        for k in levels])
        high = np.array([max(rows[k]["e_normalised_quantiles"]["q75"], FLOOR)
                         for k in levels])
        colour = ps.TASK_COLORS.get(task, "#000000")
        _, marker = ps.TASK_STYLES.get(task, ("-", "o"))
        axis.plot(list(levels), median, color=colour, linewidth=1.1, zorder=4)
        axis.fill_between(list(levels), low, high, color=colour, alpha=0.16,
                          linewidth=0, zorder=1)
        # A point at the axis floor is a zero, and says so with a triangle.
        for k, value in zip(levels, median):
            at_floor = value <= FLOOR * 1.0001
            axis.plot([k], [value], marker="^" if at_floor else marker,
                      markersize=3.6, color=colour, linestyle="none",
                      markerfacecolor="white" if at_floor else colour,
                      markeredgecolor=colour, markeredgewidth=0.8, zorder=5)
        axis.plot([], [], color=colour, marker=marker, markersize=3.6,
                  linewidth=1.1, label=TASK_LABEL.get(task, task))

    # At k = 5 every task is exact, so one marker stands for all of them.
    axis.plot([5], [FLOOR], marker="D", markersize=4.0, linestyle="none",
              markerfacecolor="white", markeredgecolor="black",
              markeredgewidth=0.9, zorder=5)
    axis.text(5.0, FLOOR * 0.62, "0", fontsize=ps.FS_TICK - 0.5, ha="center",
              va="top", clip_on=False)

    axis.set_yscale("log")
    axis.axhline(0.05, color=ps.GRAY, linewidth=0.8, linestyle="--", zorder=2)
    axis.text(0.97, 0.058, r"$\epsilon_J=0.05$", fontsize=ps.FS_TICK,
              color=ps.GRAY, va="bottom", ha="right",
              transform=axis.get_yaxis_transform())
    axis.set_xlim(0.7, 5.35)
    axis.set_xticks(range(1, 6))
    axis.set_ylim(FLOOR * 0.45, 60)
    ps.style_axis(axis, xlabel="Number of retained bands, $k$",
                  ylabel=r"Task error $E_J^{\rm ref}(k)$", grid_axis="y")
    axis.legend(fontsize=ps.FS_ANNOT, frameon=False, handlelength=1.6,
                handletextpad=0.4, labelspacing=0.2, borderpad=0.0,
                borderaxespad=0.1, **legend_kwargs)
    panel_title(axis, letter, title)


def main() -> int:
    shares = json.loads((STATS / "band_energy_quantiles.json").read_text(
        encoding="utf-8"))
    curves = json.loads((STATS / "task_truncation_curves.json").read_text(
        encoding="utf-8"))["datasets"]

    ps.apply()
    fig = ps.canvas(4.35)
    grid = fig.add_gridspec(2, 2, left=0.090, right=0.995, top=0.930,
                            bottom=0.115, wspace=0.34, hspace=0.52)
    axes = np.array([[fig.add_subplot(grid[row, column]) for column in range(2)]
                     for row in range(2)])

    nc = shares["datasets"]["nc"]["per_band"]
    rdb = shares["datasets"]["rdb"]["per_band"]
    # The fluctuation shares are measured for the wake only; the producer stores
    # them under the modal-coverage denominator, which is the same quantity.
    fluct = shares["datasets"]["nc"]["fluctuation_per_band"]

    draw_shares(axes[0, 0], [
        (r"Reference $u$", [nc[b]["q50"] for b in BANDS],
         [nc[b]["q05"] for b in BANDS], [nc[b]["q95"] for b in BANDS], "o", True),
        (r"Fluctuation $u-\bar u$", [fluct[b]["q50"] for b in BANDS],
         [fluct[b]["q05"] for b in BANDS], [fluct[b]["q95"] for b in BANDS],
         "s", False),
    ], "a", "Wake: band energy")
    axes[0, 0].legend(fontsize=ps.FS_ANNOT, loc="upper right", frameon=False,
                      handlelength=1.2, labelspacing=0.25, borderpad=0.0)

    draw_shares(axes[0, 1], [
        (r"Reference $h$", [rdb[b]["q50"] for b in BANDS],
         [rdb[b]["q05"] for b in BANDS], [rdb[b]["q95"] for b in BANDS], "o", True),
    ], "b", "Dam break: band energy")

    draw_truncation(axes[1, 0], curves["nc"]["curves"], TASK_ORDER, "c",
                    "Wake: task error", {"loc": "lower left"})
    draw_truncation(axes[1, 1], curves["rdb"]["curves"], RDB_ORDER, "d",
                    "Dam break: task error", {"loc": "upper right"})

    ps.save(fig, OUT_DIR, "fig04_energy_task")
    print(f"  wake A4 median {nc['A4']['q50']:.4f}, "
          f"fluctuation A4 median {fluct['A4']['q50']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
