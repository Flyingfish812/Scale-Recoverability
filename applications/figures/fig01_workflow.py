#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig01_workflow.py — one snapshot, its measurements and its reconstruction."""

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
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
PANELS = STATS / "physical_case_panels.npz"
RECORD = STATS / "physical_case_record.json"
MASK = _ROOT / "masks2" / "cylinder2d_80x160_random_inc_n020.csv"

FIG_W, FIG_H = 5.42, 1.92
FIELD_W = 1.16
FIELD_H = FIELD_W / 2.0
FIELD_Y = 0.66
BOX_W = 0.70
GAP = 0.30                       # between panels 1-2 and 3-4
GAP_MID = 0.52                   # carries the "Centering" label
X = (0.05, 0.05 + FIELD_W + GAP,
     0.05 + 2 * FIELD_W + GAP + GAP_MID,
     0.05 + 2 * FIELD_W + 2 * GAP + GAP_MID + BOX_W)
VAR_MIN, VAR_MAX, VAR_MID = -0.8, 1.45, 1.0
BODY = (39.5, 39.5, 4.6)

TITLES = ("Reference field", "Sparse observations",
          "POD coefficient estimation", "Reconstructed field")
BELOW = (r"$\boldsymbol{q}$",
         r"$\boldsymbol{y}=C_M\boldsymbol{q}+\boldsymbol{\varepsilon}$",
         r"$\boldsymbol{z}=\boldsymbol{y}-C_M\bar{\boldsymbol{q}}$",
         r"$\widehat{\boldsymbol{q}}=\bar{\boldsymbol{q}}+\Phi_r\widehat{\boldsymbol{a}}$")


def frame() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(PANELS) as bundle:
        reference = bundle["u_ref"][0]
        reconstruction = bundle["u_a"][0]
    sensors = np.loadtxt(MASK, delimiter=",", skiprows=1).astype(int)
    return reference, reconstruction, sensors


def main() -> int:
    reference, reconstruction, sensors = frame()
    record = json.loads(RECORD.read_text(encoding="utf-8"))["a"]

    ps.apply()
    fig = ps.canvas(FIG_H)
    norm = TwoSlopeNorm(vmin=VAR_MIN, vcenter=VAR_MID, vmax=VAR_MAX)
    cmap = "RdBu_r"

    def field_axes(x: float, width: float) -> plt.Axes:
        axis = fig.add_axes([x / FIG_W, FIELD_Y / FIG_H,
                             width / FIG_W, FIELD_H / FIG_H])
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#333333")
            spine.set_linewidth(0.6)
        return axis

    # ── (a) reference field with the sensor positions ──
    ax_ref = field_axes(X[0], FIELD_W)
    ax_ref.imshow(reference, origin="lower", cmap=cmap, norm=norm,
                  aspect="equal", interpolation="nearest")
    # The positions are smaller than the values they will carry: in the second
    # panel the same dot becomes a data point and has to be legible as one.
    ax_ref.scatter(sensors[:, 1], sensors[:, 0], s=11, facecolors="none",
                   edgecolors="black", linewidths=0.5, zorder=4)
    ax_ref.add_patch(Circle((BODY[1], BODY[0]), BODY[2], facecolor="#BBBBBB",
                            edgecolor="#333333", linewidth=0.5, zorder=3))
    ax_ref.set_xticks([])
    ax_ref.set_yticks([])

    # ── (b) the observations: same positions, filled with the measured value ──
    ax_obs = field_axes(X[1], FIELD_W)
    ax_obs.set_facecolor("white")
    values = reference[sensors[:, 0], sensors[:, 1]]
    ax_obs.scatter(sensors[:, 1], sensors[:, 0], c=values, cmap=cmap, norm=norm,
                   s=19, edgecolors="black", linewidths=0.55, zorder=4)
    ax_obs.add_patch(Circle((BODY[1], BODY[0]), BODY[2], facecolor="#E4E4E4",
                            edgecolor="#555555", linewidth=0.5, zorder=3))
    ax_obs.set_xlim(-0.5, reference.shape[1] - 0.5)
    ax_obs.set_ylim(-0.5, reference.shape[0] - 0.5)
    ax_obs.set_xticks([])
    ax_obs.set_yticks([])

    # ── (c) coefficient estimation: a box, because no field lives here ──
    ax_box = fig.add_axes([X[2] / FIG_W, FIELD_Y / FIG_H,
                           BOX_W / FIG_W, FIELD_H / FIG_H])
    ax_box.set_xticks([])
    ax_box.set_yticks([])
    ax_box.set_facecolor("#EDF3FA")
    ax_box.grid(False)
    for spine in ax_box.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#7C9CBF")
        spine.set_linewidth(0.8)
    ax_box.text(0.5, 0.55, r"$\widehat{\boldsymbol{a}}=g_{M,r}(\boldsymbol{z})$",
                transform=ax_box.transAxes, ha="center", va="center",
                fontsize=ps.FS_LABEL + 0.5)

    # ── (d) the reconstructed field ──
    ax_rec = field_axes(X[3], FIELD_W)
    ax_rec.imshow(reconstruction, origin="lower", cmap=cmap, norm=norm,
                  aspect="equal", interpolation="nearest")
    ax_rec.add_patch(Circle((BODY[1], BODY[0]), BODY[2], facecolor="#BBBBBB",
                            edgecolor="#333333", linewidth=0.5, zorder=3))
    ax_rec.set_xticks([])
    ax_rec.set_yticks([])

    # ── titles and the expressions that define each object ──
    for index, (x, title, below) in enumerate(zip(X, TITLES, BELOW)):
        width = BOX_W if index == 2 else FIELD_W
        fig.text((x + 0.5 * width) / FIG_W, (FIELD_Y + FIELD_H + 0.10) / FIG_H,
                 title, ha="center", va="bottom", fontsize=ps.FS_LEGEND + 0.3,
                 fontweight="bold")
        fig.text((x + 0.5 * width) / FIG_W, (FIELD_Y - 0.10) / FIG_H, below,
                 ha="center", va="top", fontsize=ps.FS_LEGEND + 0.5)

    # ── arrows, in a full-figure overlay so they cannot move a panel ──
    overlay = fig.add_axes([0, 0, 1, 1], frameon=False, zorder=10)
    overlay.set_xticks([])
    overlay.set_yticks([])
    arrow_y = (FIELD_Y + 0.5 * FIELD_H) / FIG_H
    pairs = ((X[0] + FIELD_W, X[1]), (X[1] + FIELD_W, X[2]),
             (X[2] + BOX_W, X[3]))
    for index, (start, end) in enumerate(pairs):
        overlay.add_patch(FancyArrowPatch(
            (start / FIG_W, arrow_y), (end / FIG_W, arrow_y),
            transform=overlay.transAxes, arrowstyle="-|>", mutation_scale=7,
            linewidth=0.8, color="black", shrinkA=1.5, shrinkB=1.5))
        if index == 1:
            overlay.text(0.5 * (start + end) / FIG_W, arrow_y + 0.055,
                         "Centering", transform=overlay.transAxes,
                         ha="center", va="bottom", fontsize=ps.FS_ANNOT - 0.5,
                         color=ps.GRAY)

    # ── one colour bar for both fields and the observations ──
    bar_w = 2.40
    bar_left = 0.5 * (X[0] + X[3] + FIELD_W) - 0.5 * bar_w
    bar = fig.add_axes([bar_left / FIG_W, 0.30 / FIG_H,
                        bar_w / FIG_W, 0.070 / FIG_H])
    bar_handle = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=bar,
                              orientation="horizontal",
                              ticks=[-0.5, 0.0, 0.5, 1.0, VAR_MAX])
    bar_handle.ax.set_xticklabels(["-0.5", "0", "0.5", "1", f"{VAR_MAX:.1f}"])
    bar_handle.ax.tick_params(labelsize=ps.FS_LEGEND, length=2, pad=1.5)
    bar_handle.set_label("streamwise velocity $u$  (white: free stream, "
                         "blue: deficit)", fontsize=ps.FS_ANNOT, labelpad=3.0)

    ps.save(fig, OUT_DIR, "fig01_workflow")
    print(f"  {record['tag']}, {sensors.shape[0]} sensors, "
          f"observed range {values.min():.2f}-{values.max():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
