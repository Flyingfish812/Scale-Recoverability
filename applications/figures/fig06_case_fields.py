#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig06_case_fields.py — one reference field, two reconstructions, two error fields."""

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
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
RECORD = STATS / "physical_case_record.json"
PANELS = STATS / "physical_case_panels.npz"

FIG_W = 5.42
FIG_H = 2.70

PANEL_W = 1.55                   # one width for all three columns
PANEL_H = PANEL_W / 2.0          # the fields are 2:1
COL_X = (0.10, 1.94, 3.78)
ROW_A = 1.665                    # lower edge of the upper row
ROW_B = 0.510                    # lower edge of the lower row
REF_Y = 1.0875                   # reference field, centred between the rows
HEADER_Y = 2.56

#: One circle, same place in both error fields: the wake region in which the two
#: errors differ in how broad their structures are.
CIRCLE_ROW = 41.0
CIRCLE_COL = 82.0
CIRCLE_RADIUS = 22.0

NAME = {"ridge": "Ridge", "gappy": "Gappy POD"}

ARROW = {"arrowstyle": "-|>", "linewidth": 0.6, "color": "black",
         "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5}


def rect(x, y, w, h):
    return [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]


def main() -> int:
    record, panels = load_case()
    u_ref, u_a, u_b = panels["u_ref"][0], panels["u_a"][0], panels["u_b"][0]

    ps.apply()
    ps.mono()
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    limits_u = (min(u_ref.min(), u_a.min(), u_b.min()),
                max(u_ref.max(), u_a.max(), u_b.max()))
    limits_e = max(np.abs(u_a - u_ref).max(), np.abs(u_b - u_ref).max())

    def field(x, y, w, h, data, limits, cmap, letter):
        axis = fig.add_axes(rect(x, y, w, h))
        axis.imshow(data, cmap=cmap, vmin=limits[0], vmax=limits[1],
                    aspect="auto", interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_linewidth(0.35)
        # The letter sits outside the panel, above its left corner.
        axis.text(0.0, 1.0, f"({letter})", transform=axis.transAxes,
                  ha="left", va="bottom", fontsize=ps.FS_TITLE,
                  fontweight="bold")
        return axis

    field(COL_X[0], REF_Y, PANEL_W, PANEL_H, u_ref, limits_u, "RdBu_r", "a")
    field(COL_X[1], ROW_A, PANEL_W, PANEL_H, u_a, limits_u, "RdBu_r", "b")
    field(COL_X[1], ROW_B, PANEL_W, PANEL_H, u_b, limits_u, "RdBu_r", "c")
    error_a = field(COL_X[2], ROW_A, PANEL_W, PANEL_H, u_a - u_ref,
                    (-limits_e, limits_e), "PuOr_r", "d")
    error_b = field(COL_X[2], ROW_B, PANEL_W, PANEL_H, u_b - u_ref,
                    (-limits_e, limits_e), "PuOr_r", "e")

    # The same region circled in both error fields: the comparison the arrows
    # below point at.
    for axis in (error_a, error_b):
        axis.add_patch(Circle((CIRCLE_COL, CIRCLE_ROW), CIRCLE_RADIUS,
                              fill=False, edgecolor="black", linewidth=0.8,
                              zorder=5))

    # ── shared colourbars, in the first column under the reference field ──
    def colourbar(y, limits, cmap, ticks, label, text_y):
        width = 1.00
        x = COL_X[0] + 0.5 * (PANEL_W - width)
        bar = fig.add_axes(rect(x, y, width, 0.045))
        mappable = ScalarMappable(norm=Normalize(*limits), cmap=cmap)
        mappable.set_array([])
        other = fig.colorbar(mappable, cax=bar, orientation="horizontal",
                             ticks=ticks)
        other.outline.set_linewidth(0.35)
        other.ax.tick_params(labelsize=ps.FS_ANNOT - 1.0, length=1.4, pad=1.0,
                             width=0.35)
        fig.text((COL_X[0] + 0.5 * PANEL_W) / FIG_W, text_y / FIG_H, label,
                 ha="center", va="top", fontsize=ps.FS_ANNOT)

    colourbar(0.975, limits_u, "RdBu_r", (-0.5, 0.0, 0.5, 1.0),
              r"velocity $u$", 0.840)
    colourbar(0.635, (-limits_e, limits_e), "PuOr_r", (-0.05, 0.0, 0.05),
              r"error $\widehat{u}-u$", 0.500)

    # ── column headers and row conditions ──
    for x, w, text in zip(COL_X, (PANEL_W,) * 3, ("Reference", "Reconstruction",
                                         "Reconstruction error")):
        fig.text((x + 0.5 * w) / FIG_W, HEADER_Y / FIG_H, text, ha="center",
                 va="bottom", fontsize=ps.FS_TITLE)

    for row_y, key in ((ROW_A, "a"), (ROW_B, "b")):
        arm = record[key]
        name = "A" if key == "a" else "B"
        x = COL_X[1]
        fig.text(x / FIG_W, (row_y - 0.075) / FIG_H,
                 f"{name} $\\cdot$ {NAME[arm['model']]}",
                 ha="left", va="top", fontsize=ps.FS_ANNOT)
        fig.text(x / FIG_W, (row_y - 0.175) / FIG_H,
                 f"{arm['sensors']} sensors", ha="left", va="top",
                 fontsize=ps.FS_ANNOT)
        fig.text((x + PANEL_W) / FIG_W, (row_y - 0.075) / FIG_H,
                 f"$\\mathrm{{GER}}_{{\\rm full}}$ = {arm['ger']:.3f}",
                 ha="right", va="top", fontsize=ps.FS_ANNOT)

    callouts = (("Broader error structures", ROW_A),
                ("Finer error variations", ROW_B))
    for text, row_y in callouts:
        fig.text((COL_X[2] + 0.5 * PANEL_W) / FIG_W, (row_y - 0.135) / FIG_H,
                 text, ha="center", va="top", fontsize=ps.FS_ANNOT)

    # ── overlay layer: every arrow, above every panel ──
    overlay = fig.add_axes([0, 0, 1, 1], frameon=False, zorder=10)
    overlay.set_axis_off()
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)

    def unit(x_in, y_in):
        """Inches -> figure fraction."""
        return x_in / FIG_W, y_in / FIG_H

    def pixel(x_in, y_in, w, h, row, col):
        """Figure fraction of pixel centre (row, col) of a panel in inches."""
        return unit(x_in + (col + 0.5) / 160.0 * w,
                    y_in + (1.0 - (row + 0.5) / 80.0) * h)

    def arrow(start, end):
        overlay.annotate("", xy=end, xytext=start, xycoords="axes fraction",
                         textcoords="axes fraction", arrowprops=ARROW)

    def line(start, end):
        overlay.plot([start[0], end[0]], [start[1], end[1]], color="black",
                     linewidth=0.6, solid_capstyle="butt",
                     transform=overlay.transAxes)

    # The reference branches to the two reconstructions.
    y_mid = 0.5 * (ROW_A + ROW_B) + 0.5 * PANEL_H
    x_branch = COL_X[0] + PANEL_W + 0.155
    line(unit(COL_X[0] + PANEL_W, y_mid), unit(x_branch, y_mid))
    line(unit(x_branch, ROW_A + 0.5 * PANEL_H), unit(x_branch, ROW_B + 0.5 * PANEL_H))
    for row_y in (ROW_A, ROW_B):
        arrow(unit(x_branch, row_y + 0.5 * PANEL_H),
              unit(COL_X[1], row_y + 0.5 * PANEL_H))

    # Each reconstruction points at its own error field, in the same row.
    for row_y in (ROW_A, ROW_B):
        arrow(unit(COL_X[1] + PANEL_W, row_y + 0.5 * PANEL_H),
              unit(COL_X[2], row_y + 0.5 * PANEL_H))

    # The two local labels point at their circles.
    for text, row_y in callouts:
        arrow(unit(COL_X[2] + 0.5 * PANEL_W, row_y - 0.115),
              pixel(COL_X[2], row_y, PANEL_W, PANEL_H,
                    CIRCLE_ROW + CIRCLE_RADIUS, CIRCLE_COL))

    ps.save(fig, OUT_DIR, "fig06_case_fields")
    print(f"[OK] snapshot {record['frame_selection']['snapshot']}: "
          f"{record['a']['tag']} vs {record['b']['tag']}")
    return 0


def load_case() -> tuple[dict, dict]:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    with np.load(PANELS) as bundle:
        panels = {name: bundle[name] for name in bundle.files}
    return record, panels


if __name__ == "__main__":
    raise SystemExit(main())
