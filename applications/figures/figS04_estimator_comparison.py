#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS04_estimator_comparison.py — what changes when the estimator changes.

Why this figure exists
    The main text compares two estimators on the same inputs and then uses the
    phase diagram only in words. Section S4 needs the picture: the paired
    difference with its interval, the sensor/noise phase of every estimator, the
    band errors of one noisy high-budget cell, and how much of the low-error half
    still recovers fewer than three bands.

Panels
    (a) paired MLP - VCNN difference on identical inputs, one row per metric, with
        the interval of the paired mean and the share of pairs the first estimator
        wins; the vertical line is zero
    (b)-(d) sensor-count / noise phase diagram of the mean scale count, one panel
        per estimator, one representative seed per cell
    (e) mean per-band error of the noisiest high-budget cell, with the 5 % line
    (f) share of the low-GER half whose scale count is below three, one bar per
        estimator

Data
    artifacts/statistics/paired_model_comparison.json
    artifacts/statistics/sensor_noise_phase.json
    artifacts/statistics/band_error_records.json
    artifacts/statistics/low_ger_analysis.json
Output
    artifacts/figures/figS04_estimator_comparison.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.figS04_estimator_comparison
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
TOLERANCE = 0.05
MODEL_LABEL = {"mlp": "MLP", "vcnn": "VCNN", "ridge": "Ridge", "gappy": "Gappy"}
METRIC_LABEL = {"GER": "GER", "S_full": r"$S_{\rm full}$", "S_coh": r"$S_{\rm coh}$",
                "W1": r"$W_1$ error", "vorticity_RMSE": "vorticity",
                "gradient_RMSE": "gradient"}


def load(name: str) -> dict:
    return json.loads((STATS / name).read_text(encoding="utf-8"))


def panel_paired(ax) -> None:
    payload = load("paired_model_comparison.json")["metrics"]
    keys = ["GER", "S_full", "S_coh", "W1", "vorticity_RMSE", "gradient_RMSE"]
    positions = np.arange(len(keys))
    for index, key in enumerate(keys):
        row = payload[key]
        low, high = row["ci_low"], row["ci_high"]
        crosses = low <= 0.0 <= high
        colour = ps.GRAY if crosses else ps.MODEL_COLORS["MLP"]
        ax.plot([low, high], [index, index], "-", color=colour, lw=2.0)
        ax.plot(row["mean_diff"], index, "o", color=colour, ms=4.5)
        ax.annotate(f"{row['mean_diff']:+.3f}", (high, index),
                    textcoords="offset points", xytext=(5, -2),
                    fontsize=ps.BASE_FONT - 2.6, color="#333333")
    ax.axvline(0.0, color="#333333", lw=0.8)
    ax.set_yticks(positions)
    ax.set_yticklabels([METRIC_LABEL[key] for key in keys],
                       fontsize=ps.BASE_FONT - 1)
    ax.invert_yaxis()
    ax.annotate("grey: interval covers zero", (0.98, 0.42),
                xycoords="axes fraction", fontsize=ps.BASE_FONT - 2.6,
                ha="right", color=ps.GRAY)
    ps.style_axis(ax, xlabel="paired difference MLP − VCNN",
                  grid_axis="x")
    ax.set_title("paired difference (18 000 pairs)", fontsize=ps.TITLE_FONT - 1)


def panel_phase(ax, estimator: str, letter: str) -> None:
    payload = load("sensor_noise_phase.json")
    summary = payload["phase_summary"][estimator]
    sensors = [10, 15, 20, 30, 50]
    sigmas = [0.0, 0.001, 0.01, 0.1]
    grid = np.full((len(sigmas), len(sensors)), np.nan)
    for row, sigma in enumerate(sigmas):
        for column, sensor in enumerate(sensors):
            cell = summary.get(str(sensor), {}).get(f"{sigma:g}")
            if cell:
                grid[row, column] = cell["mean_S_full"]
    image = ax.imshow(grid, origin="lower", cmap="Blues", vmin=0.0, vmax=5.0,
                      aspect="auto")
    for row in range(len(sigmas)):
        for column in range(len(sensors)):
            value = grid[row, column]
            if np.isnan(value):
                continue
            ax.text(column, row, f"{value:.1f}", ha="center", va="center",
                    fontsize=ps.BASE_FONT - 2.5,
                    color="white" if value > 3.0 else "#333333")
    ax.set_xticks(range(len(sensors)))
    ax.set_xticklabels([str(s) for s in sensors], fontsize=ps.BASE_FONT - 1)
    ax.set_yticks(range(len(sigmas)))
    ax.set_yticklabels([f"{s:g}" for s in sigmas], fontsize=ps.BASE_FONT - 1)
    ax.grid(False)
    ps.style_axis(ax, xlabel="sensors M", ylabel="noise σ")
    ax.set_title(f"{MODEL_LABEL[estimator]} scale count", fontsize=ps.TITLE_FONT - 1)
    ps.panel_label(ax, letter, x=-0.26, y=1.06)
    return image


def panel_band_error(ax) -> None:
    payload = load("band_error_records.json")
    rows = [row for row in payload["records"]
            if row["model"] == "mlp" and row["sensor_count"] == 50
            and abs(row["noise_sigma"] - 0.01) < 1e-12]
    means, shares = [], []
    for band in BANDS:
        values = [row["band_errors"][band]["total"] for row in rows]
        means.append(float(np.mean(values)))
        shares.append(float(np.mean([value > TOLERANCE for value in values])))
    ger = float(np.mean([row["global_error"] for row in rows]))
    ax.bar(np.arange(len(BANDS)), means, width=0.6,
           color=[ps.BAND_COLORS[band] for band in BANDS],
           edgecolor="#333333", linewidth=0.6)
    ax.axhline(TOLERANCE, color=ps.TAU_COLOR, lw=1.0, ls="--")
    ax.annotate("5 %", (-0.42, TOLERANCE), textcoords="offset points",
                xytext=(0, 3), fontsize=ps.BASE_FONT - 2.5, color=ps.TAU_COLOR)
    for index, share in enumerate(shares):
        ax.annotate(f"{100 * share:.0f}%", (index, means[index]),
                    textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=ps.BASE_FONT - 2.6, color="#333333", zorder=6,
                    bbox={"boxstyle": "square,pad=0.06", "fc": "white",
                          "ec": "none"})
    ax.set_xticks(np.arange(len(BANDS)))
    ax.set_xticklabels(BANDS)
    ax.set_ylim(0, max(0.12, max(means) * 1.35))
    ps.style_axis(ax, ylabel="mean band error")
    ax.annotate(f"mean GER {ger:.4f}", (0.03, 0.94), xycoords="axes fraction",
                fontsize=ps.BASE_FONT - 2.6, va="top", color="#333333")
    ax.set_title(f"MLP, M=50, σ=0.01 (n={len(rows)})",
                 fontsize=ps.TITLE_FONT - 1)


def panel_low_ger(ax) -> None:
    payload = load("low_ger_analysis.json")
    keys = [key for key in ("ridge", "mlp", "vcnn", "all") if key in payload]
    values = [payload[key]["pct"] for key in keys]
    labels = ["all" if key == "all" else MODEL_LABEL[key] for key in keys]
    colours = [ps.GRAY if key == "all" else ps.MODEL_COLORS[MODEL_LABEL[key]]
               for key in keys]
    ax.bar(np.arange(len(keys)), values, width=0.6, linewidth=0,
           color=colours)
    for index, value in enumerate(values):
        ax.annotate(f"{value:.1f}", (index, value), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=ps.BASE_FONT - 2.5)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(labels, fontsize=ps.BASE_FONT - 1)
    ax.set_ylim(0, 105)
    ps.style_axis(ax, ylabel="share with $S_{\\rm full}<3$ (%)")
    ax.set_title("low-GER half", fontsize=ps.TITLE_FONT - 1)


def main() -> int:
    ps.apply()
    fig, axes = ps.figure(7.2, 4.3, nrows=2, ncols=3)
    fig.subplots_adjust(wspace=0.42, hspace=0.62)
    panel_paired(axes[0][0])
    ps.panel_label(axes[0][0], "a", x=-0.34, y=1.06)
    panel_phase(axes[0][1], "mlp", "b")
    panel_phase(axes[0][2], "vcnn", "c")
    panel_phase(axes[1][0], "ridge", "d")
    panel_band_error(axes[1][1])
    ps.panel_label(axes[1][1], "e", x=-0.30, y=1.06)
    panel_low_ger(axes[1][2])
    ps.panel_label(axes[1][2], "f", x=-0.30, y=1.06)
    ps.save(fig, OUT_DIR, "figS04_estimator_comparison")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
