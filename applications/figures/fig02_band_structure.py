#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig02_band_structure.py — what the five bands actually look like in the flow.

Figure 2 has to show which spatial structures $A_4$, $W_4$, $W_3$, $W_2$, $W_1$
correspond to in a real wake, not only how energy is distributed across them. A share
of 96.6 % in A4 means nothing to a reader who has not seen the field that carries it,
and it is misleading if most of that share is the mean flow.

Panels
    (a) per-band energy share, quantile band over frames, both datasets
    (b) the same shares computed on the fluctuation field, beside the full field
    (c) E_J(k) / s_J for every live task, one line per task, both datasets
    (d) reference fluctuation u' of one wake snapshot
    (e) its A4 component            (f) its W4 component
    (g) its W1 component            (h) radially averaged spectra of those fields

Reading
    (b) is the diagnostic: the full-field A4 share is dominated by the mean flow, while
    on the fluctuation field the coarse band carries roughly two thirds and the first
    detail band another quarter. (d)-(g) show that the coarse component is the wake
    envelope and the two detail bands are the vortex structures themselves. (h) shows
    the band-pass support of each component, so "A4" and "W1" are identified by
    wavenumber rather than by a colour.

Output
    artifacts/figures/fig02_band_structure.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.fig02_band_structure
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
#: Fields and spectra, written by applications.statistics.band_structure_panels.
PANELS = STATS / "band_structure_panels.npz"

BANDS = ("A4", "W4", "W3", "W2", "W1")
#: Display floor for the log axis of panel (c): the reference field's truncation error
#: at k = 5 is exactly zero, so the point is drawn at this value and labelled.
FLOOR = 1e-6
#: Width of the border strip used to test whether the finest band is a boundary
#: artefact of the periodised transform.
BORDER = 8
TASK_LABEL = {"deficit": "deficit", "circulation": "circulation",
              "momentum_flux": "flux integral", "enstrophy": "enstrophy",
              "volume": "volume", "radial_moment": "radial moment"}
DATASET_LABEL = {"nc": "wake", "rdb": "dam break"}


def panel_title(axis, letter: str, text: str) -> None:
    """Panel letter and title share one anchor line above the axes.

    The nine panels mix bar charts, line plots and images. A separate ``(x)``
    label object landed outside the axes for the charts but inside the image for
    the fields, at two different heights, so the nine letters read as nine
    different conventions. Here the letter is a bold run at the axes' top-left
    corner and the title starts at a fixed offset from it; every column is the
    same width, so the nine titles start on the same vertical line and the nine
    letters sit on the same corner.
    """
    axis.text(0.0, 1.015, f"({letter})", transform=axis.transAxes,
              fontsize=ps.FS_LABEL - 0.5, fontweight="bold", va="bottom",
              ha="left", clip_on=False)
    axis.text(0.140, 1.015, text, transform=axis.transAxes,
              fontsize=8.5, va="bottom", ha="left",
              clip_on=False)


def band_shares(payload: dict, dataset: str) -> dict:
    return payload["datasets"][dataset]["per_band"]


def draw_shares(axis, shares: dict, dataset: str, *, fluctuation: bool,
                letter: str) -> None:
    positions = np.arange(len(BANDS))
    values = [shares[band]["mean"] for band in BANDS]
    low = [shares[band].get("q05", shares[band]["mean"]) for band in BANDS]
    high = [shares[band].get("q95", shares[band]["mean"]) for band in BANDS]
    axis.bar(positions, values, 0.62,
             color=[ps.BAND_COLORS[band] for band in BANDS],
             edgecolor="black", linewidth=0.4)
    axis.errorbar(positions, values,
                  yerr=[np.array(values) - np.array(low),
                        np.array(high) - np.array(values)],
                  fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
    axis.set_yscale("log")
    axis.set_xticks(positions)
    axis.set_xticklabels(BANDS)
    ps.style_axis(axis, ylabel="energy share", grid_axis="y")
    title = "$u'$" if fluctuation else "full field"
    panel_title(axis, letter, f"{DATASET_LABEL.get(dataset, dataset)}: {title}")


def draw_truncation(axis, curves: dict, dataset: str, colour_map: dict,
                    letter: str) -> None:
    for task, block in curves.items():
        levels = block["levels"]
        k = [row["k"] for row in levels]
        # The last level is zero by construction on the reference field, which a log
        # axis cannot draw. Clipping to a stated floor keeps k = 5 visible instead of
        # hiding the band the discussion turns on.
        mean = [max(row["e_normalised"]["mean"], FLOOR) for row in levels]
        low = [max(row["e_normalised"]["low"], FLOOR) for row in levels]
        high = [max(row["e_normalised"]["high"], FLOOR) for row in levels]
        axis.fill_between(k, low, high, color=colour_map[task], alpha=0.15,
                          linewidth=0)
        axis.plot(k, mean, color=colour_map[task], linewidth=1.3,
                  label=TASK_LABEL.get(task, task))
    axis.set_yscale("log")
    axis.axhline(0.05, color=ps.TAU_COLOR, linewidth=0.9, linestyle="--")
    # The curves cross the space under the tolerance line, so the label sits on
    # a light patch rather than on top of a curve.
    axis.text(0.03, 0.030, r"$0.05\,s_J$ tolerance", color=ps.TAU_COLOR,
              fontsize=ps.FS_TICK, va="top", ha="left",
              transform=axis.get_yaxis_transform(),
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                        pad=0.8))
    axis.set_xlim(0.6, 5.4)
    axis.set_xticks(range(1, 6))
    axis.set_xticklabels([f"+{band}" if band != "A4" else "A4" for band in BANDS],
                         rotation=45, ha="right")
    axis.axhline(FLOOR, color=ps.GRAY, linewidth=0.7, linestyle=":")
    # Left end of the floor line: the curves leave that corner empty, whereas at
    # the right end they fall through the note.
    axis.text(0.03, FLOOR * 1.6, "$k$=5 is zero,\ndrawn at $10^{%d}$"
              % int(round(np.log10(FLOOR))),
              transform=axis.get_yaxis_transform(), ha="left", va="bottom",
              fontsize=ps.FS_ANNOT, color=ps.GRAY, linespacing=1.15)
    ps.style_axis(axis, ylabel=r"$E_J(k)$ in $s_J$", grid_axis="y")
    axis.set_xlabel("cumulative bands", fontsize=ps.BASE_FONT)
    panel_title(axis, letter,
                f"{DATASET_LABEL.get(dataset, dataset)}: task need")
    # Headroom above the curves gives the legend a place that touches neither the
    # curves (they start at 1 and only fall) nor the note about the display floor
    # at the bottom.
    axis.set_ylim(FLOOR * 0.7, 400)
    # The curves cross the legend corner in this panel, so the legend carries a
    # light patch; a frame-less legend put the entry text on top of the navy
    # curve.
    axis.legend(fontsize=ps.FS_TICK, loc="upper right", handlelength=1.1,
                labelspacing=0.2, frameon=True, framealpha=0.9,
                edgecolor="none", facecolor="white", borderpad=0.25,
                handletextpad=0.5)


def load_panels() -> dict:
    """The fluctuation field, the three band fields and their spectra.

    Decomposing the snapshot is a statistic, so this script does not do it: it
    reads what ``applications.statistics.band_structure_panels`` wrote. A layout
    change therefore cannot change a single pixel of the panels.
    """
    with np.load(PANELS) as bundle:
        return {name: bundle[name] for name in bundle.files}


def main() -> int:
    shares_payload = json.loads(
        (STATS / "band_energy_quantiles.json").read_text(encoding="utf-8"))
    modal = json.loads((STATS / "mode_scale_energy.json").read_text(encoding="utf-8"))
    measured = modal["coverage_denominator"]["measured"]
    truncation = json.loads(
        (STATS / "task_truncation_curves.json").read_text(encoding="utf-8"))

    # Fluctuation shares live in one place and are not per-dataset; only the wake is
    # measured, so the dam-break bars are the full-field ones with an explicit note.
    fluct = measured["fluctuation_band_share"]

    panels_payload = load_panels()
    SNAPSHOT = int(panels_payload["snapshot"])
    fluctuation = panels_payload["fluctuation"]
    # only the three bands the figure draws are stored
    components = {band: panels_payload[f"band_{band}"]
                  for band in ("A4", "W4", "W1")}

    ps.apply()
    # The two field rows are short on purpose: a 2:1 image in a third of the text
    # width is only about 1 in tall, so giving them the same row height as the
    # bar charts left a band of empty canvas above and below every field panel.
    fig = ps.canvas(5.55)
    grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 0.54, 0.54],
                            left=0.085, right=0.998, top=0.948, bottom=0.035,
                            wspace=0.55, hspace=0.80)
    axes = np.array([[fig.add_subplot(grid[row, column])
                      for column in range(3)] for row in range(3)])

    draw_shares(axes[0, 0], band_shares(shares_payload, "nc"), "nc",
                fluctuation=False, letter="a")

    # (b) full field against fluctuation field, wake only
    axis = axes[0, 1]
    positions = np.arange(len(BANDS))
    full = [band_shares(shares_payload, "nc")[band]["mean"] for band in BANDS]
    axis.bar(positions - 0.19, full, 0.36, color=ps.GRAY, label="full field")
    axis.bar(positions + 0.19, [fluct[band] for band in BANDS], 0.36,
             color=ps.MODEL_COLORS["MLP"], label="fluctuation $u-\\bar u$")
    axis.set_yscale("log")
    axis.set_xticks(positions)
    axis.set_xticklabels(BANDS)
    ps.style_axis(axis, ylabel="energy share", grid_axis="y")
    axis.legend(frameon=False, fontsize=ps.FS_LEGEND, loc="upper right")
    panel_title(axis, "b", "full field vs $u'$")

    colour_map = {"deficit": ps.MODEL_COLORS["MLP"],
                  "circulation": ps.MODEL_COLORS["Ridge"],
                  "momentum_flux": ps.MODEL_COLORS["Gappy"],
                  "enstrophy": ps.BAND_COLORS["A4"],
                  "volume": ps.MODEL_COLORS["MLP"],
                  "radial_moment": ps.MODEL_COLORS["Ridge"]}
    draw_truncation(axes[0, 2], truncation["datasets"]["nc"]["curves"], "nc",
                    colour_map, letter="c")

    # (d)-(g) the coarse band and the two detail bands, same colour scale as u'
    panels = [(fluctuation, r"$u-\bar u$ (snapshot %d)" % SNAPSHOT, None),
              (components["A4"], "A4 (coarse)", None),
              (components["W4"], "W4", None),
              (components["W1"], "W1 (finest, own scale)", 0.02)]
    letters = ["d", "e", "f", "g"]
    slots = [(1, 0), (1, 1), (1, 2), (2, 0)]
    for (field, title, own_limit), letter, (row, column) in zip(panels, letters,
                                                              slots):
        axis = axes[row, column]
        limit = own_limit if own_limit else float(np.abs(fluctuation).max())
        image = axis.imshow(field, cmap="RdBu_r", vmin=-limit, vmax=limit,
                            aspect="equal", interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        # A 2:1 image inside a cell is shorter than the cell; anchored to the
        # centre its top drops below the chart panels of the same row, so (g)
        # sat lower than (h) and (i). Anchoring north puts all nine axes tops on
        # one line.
        panel_title(axis, letter, title)
        colorbar = plt.colorbar(image, ax=axis, orientation="horizontal",
                                fraction=0.055, pad=0.06, aspect=26)
        colorbar.ax.tick_params(labelsize=ps.FS_TICK, length=2)
        # After the bar has taken its space: anchoring north puts the shrunk
        # image box at the top of the cell, so (g) lines up with (h) and (i).
        axis.set_anchor("N")


    # (h) spectral support: each component is a band pass, so the names mean something
    axis = axes[2, 1]
    spectra = {"fluctuation": fluctuation}
    spectra.update({band: components[band] for band in ("A4", "W4", "W1")})
    for name, field in spectra.items():
        k = panels_payload[f"spectrum_k_{name}"]
        power = panels_payload[f"spectrum_power_{name}"]
        keep = power > 0
        colour = "black" if name == "fluctuation" else ps.BAND_COLORS[name]
        label = r"$u-\bar u$" if name == "fluctuation" else name
        axis.loglog(k[keep], power[keep] / power.max(), color=colour,
                    linewidth=1.7 if name == "fluctuation" else 1.4,
                    label=label)
    axis.set_ylim(1e-8, 3)
    axis.set_xlabel(r"$|k|$ (cycles per grid point)")
    ps.style_axis(axis, grid_axis="both")
    # Same reason as (c): the four spectra run through the legend corner.
    legend = axis.legend(fontsize=ps.FS_LEGEND, loc="lower left", frameon=True,
                         framealpha=1.0, edgecolor="0.75", facecolor="white",
                         borderpad=0.2, handletextpad=0.4, handlelength=1.3,
                         labelspacing=0.18)
    legend.set_zorder(20)
    panel_title(axis, "h", "spectral support")

    # (i) the same for the dam break, where A4 already satisfies the task tolerance
    draw_shares(axes[2, 2], band_shares(shares_payload, "rdb"), "rdb",
                fluctuation=False, letter="i")

    w1 = components["W1"]
    for axis, field in ((axes[1, 2], components["W4"]), (axes[2, 0], w1)):
        axis.add_patch(plt.Rectangle((BORDER - 0.5, BORDER - 0.5),
                                     field.shape[1] - 2 * BORDER,
                                     field.shape[0] - 2 * BORDER,
                                     fill=False, edgecolor="black",
                                     linewidth=0.8, linestyle="--"))
    ps.save(fig, OUT_DIR, "fig02_band_structure")
    print(f"  snapshot {SNAPSHOT}, fluctuation share A4 = {fluct['A4']:.4f}, "
          f"W4 = {fluct['W4']:.4f}, W1 = {fluct['W1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
