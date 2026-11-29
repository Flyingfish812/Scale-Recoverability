#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig05_three_paths.py — representation, observation and reconstruction risk on one axis.

Why this figure exists
    Three numbers in this paper look alike and are not: the risk of an ideal field
    truncated at a band (representation), the risk of estimating the task from the
    observations alone (observation-limited), and the risk of a trained reconstruction.
    Reading any of them as a bound on the others is the mistake the caption forbids.

Panels
    (a),(b)  task risk against sensor count at zero noise: the closed-form LMMSE risk of
             the task and the risk of the trained reconstruction, one panel per task
    (c),(d)  the same budget against truncation level: the ideal field J(P_k u) and the
             reconstruction J(P_k u_hat), which is why the two are not the same object

    The LMMSE line is the model-free baseline: it involves no reconstructor and no
    network. It is *not* a floor for the trained arm, and at zero noise with many
    sensors it begins to degenerate, which is a property of the estimate and not of
    the task.

Data
    artifacts/statistics/three_paths_audit.json  (path_A = J(P_k u), path_B = J(P_k u_hat),
    path_C = J_hat(y), all divided by the temporal standard deviation of the task)
Output
    artifacts/figures/fig05_three_paths.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.fig05_three_paths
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

TASKS = ("deficit", "circulation")
TASK_LABEL = {"deficit": "velocity deficit", "circulation": "upper circulation",
              "momentum_flux": "flux integral", "enstrophy": "enstrophy"}
BANDS = ("A4", "W4", "W3", "W2", "W1")
#: The zero-noise slice; the noisy slice is quoted as a number in the text instead of a
#: second row of panels, because it only shifts the curves.
SIGMA = 0.0
#: The budget the truncation panels use.
PROFILE_BUDGET = 50


def load_rows() -> list[dict]:
    return json.loads((STATS / "three_paths_audit.json").read_text(
        encoding="utf-8"))["rows"]


def by_budget(rows: list[dict], task: str):
    """Risk against sensor count, plus the representation reference as one number.

    The artifact stores both a root mean square (``path_*``) and its square (``risk_*``).
    Every risk statement in the paper, and every axis in this figure, uses the mean
    square; plotting the root against an axis labelled "risk" is what made this figure
    look inconsistent with the risk table by a factor of eight.
    """
    selected = sorted((row for row in rows
                       if row["task"] == task and abs(row["sigma"] - SIGMA) < 1e-12),
                      key=lambda row: row["sensor_count"])
    sensors = np.array([row["sensor_count"] for row in selected], dtype=float)
    lmmse = np.array([row["risk_C_lmmse_field"] for row in selected])
    learned = np.array([row["risk_B_full_learned"] for row in selected])
    ideal = float(selected[0]["risk_A"][0])
    return sensors, lmmse, learned, ideal


def profile(rows: list[dict], task: str) -> tuple[list[float], list[float]] | None:
    for row in rows:
        if (row["task"] == task and abs(row["sigma"] - SIGMA) < 1e-12
                and row["sensor_count"] == PROFILE_BUDGET):
            return row["path_A"], row["path_B"]
    return None


def main() -> int:
    rows = load_rows()
    ps.apply()
    fig, axes = ps.figure(1.0, 2.6, nrows=1, ncols=2)
    fig.subplots_adjust(wspace=0.28)

    colours = {"lmmse": ps.MODEL_COLORS["Gappy"], "learned": ps.MODEL_COLORS["MLP"],
               "ideal": ps.BAND_COLORS["A4"]}

    for column, task in enumerate(TASKS):
        axis = axes[column]
        sensors, lmmse, learned, ideal = by_budget(rows, task)
        axis.plot(sensors, learned, marker="o", markersize=5.0, zorder=3,
                  color=colours["learned"], linewidth=1.8,
                  label="trained reconstruction (MLP)")
        axis.plot(sensors, lmmse, marker="D", markersize=4.4, zorder=4,
                  color=colours["lmmse"], linewidth=1.3, linestyle=(0, (5, 2)),
                  label="LMMSE estimator")
        # The representation reference is one number per task, not a curve: cutting the
        # reference field at A4 costs this much whatever the sensors do.
        axis.axhline(ideal, color=colours["ideal"], linewidth=1.1, linestyle="--",
                     label="reference field truncated to $A_4$")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(7.5, 68.0)
        axis.set_ylim(top=axis.get_ylim()[1] * 2.6)
        axis.set_xticks([10, 20, 50])
        axis.set_xticklabels(["10", "20", "50"])
        axis.xaxis.set_minor_locator(plt.NullLocator())
        axis.set_xlabel("sensor count")
        ps.style_axis(axis, ylabel="task MSE / " + r"$s_J^2$", grid_axis="both")
        axis.set_title(TASK_LABEL[task] + r", $\sigma$ = 0", fontsize=ps.FS_TITLE)
        # 参考截断线横贯整个坐标区，图例必须用不透明底遮住它，否则虚线会穿过图例文字。
        axis.legend(frameon=True, framealpha=1.0, facecolor="white",
                    edgecolor="none", fontsize=ps.FS_ANNOT, loc="upper right",
                    handlelength=2.0, borderaxespad=0.15)
        ps.panel_label(axis, "ab"[column], x=-0.26, y=1.02)

    ps.save(fig, OUT_DIR, "fig05_three_paths")
    for task in TASKS:
        sensors, lmmse, learned, _ = by_budget(rows, task)
        print(f"  {task}: M={int(sensors[0])} LMMSE {lmmse[0]:.5f} vs learned "
              f"{learned[0]:.5f}; M=50 {lmmse[-1]:.5f} vs {learned[-1]:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
