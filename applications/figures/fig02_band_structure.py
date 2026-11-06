#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig02_band_structure.py — what the five bands actually look like in the flow.

Why this figure exists
    The first version of Figure 2 answered "how much energy sits in each band" and
    "how much scale does each task need" with curves. The referee's objection was
    about something else: which spatial structures A4, W4, W3, W2, W1 correspond to
    in a real wake. A share of 96.6 % in A4 means nothing to a reader who has not seen
    the field that carries it, and it is actively misleading if most of that share is
    the mean flow.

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

from applications.statistics.mode_scale_energy import _band_components  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
POD_BUNDLE = _ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz"
SOURCE = _ROOT / "data" / "cylinder2d_q1.npy"

BANDS = ("A4", "W4", "W3", "W2", "W1")
#: The frame Figure 4 uses, so the two figures describe the same snapshot.
SNAPSHOT = 71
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
              fontsize=ps.LABEL_FONT - 0.5, fontweight="bold", va="bottom",
              ha="left", clip_on=False)
    axis.text(0.140, 1.015, text, transform=axis.transAxes,
              fontsize=ps.TITLE_FONT - 1.0, va="bottom", ha="left",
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
    title = "fluctuation field" if fluctuation else "full field"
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
    axis.text(0.98, 0.062, r"tolerance $0.05\,s_J$", color=ps.TAU_COLOR,
              fontsize=ps.BASE_FONT - 1,
              va="bottom", ha="right", transform=axis.get_yaxis_transform())
    axis.set_xlim(0.6, 5.4)
    axis.set_xticks(range(1, 6))
    axis.set_xticklabels([f"+{band}" if band != "A4" else "A4" for band in BANDS],
                         rotation=45, ha="right")
    axis.axhline(FLOOR, color=ps.GRAY, linewidth=0.7, linestyle=":")
    axis.text(0.98, FLOOR * 1.6, f"$k$=5 is zero, drawn at {FLOOR:g}",
              transform=axis.get_yaxis_transform(), ha="right", va="bottom",
              fontsize=ps.BASE_FONT - 1.9, color=ps.GRAY)
    ps.style_axis(axis, ylabel=r"$E_J(k)$ in $s_J$", grid_axis="y")
    axis.set_xlabel("cumulative bands", fontsize=ps.BASE_FONT)
    panel_title(axis, letter,
                f"{DATASET_LABEL.get(dataset, dataset)}: task need")
    # Headroom above the curves gives the legend a place that touches neither the
    # curves (they start at 1 and only fall) nor the note about the display floor
    # at the bottom.
    axis.set_ylim(FLOOR * 0.7, 400)
    axis.legend(frameon=False, fontsize=ps.BASE_FONT - 1.8, loc="upper right",
                handlelength=1.1, labelspacing=0.2)


def radial_spectrum(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    power = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
    rows, columns = field.shape
    ky = np.fft.fftshift(np.fft.fftfreq(rows))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(columns))[None, :]
    radius = np.hypot(ky, kx)
    bins = np.arange(0.0, radius.max() + 0.02, 0.02)
    index = np.digitize(radius.ravel(), bins) - 1
    total = np.zeros(bins.size - 1)
    counts = np.zeros(bins.size - 1)
    np.add.at(total, index, power.ravel())
    np.add.at(counts, index, 1.0)
    keep = counts > 0
    return bins[:-1][keep], total[keep] / counts[keep]


def band_diagnostics(fluctuation: np.ndarray, components: dict) -> dict:
    """Where each band's energy sits, and whether the finest band is a seam.

    The transform is periodised, so whatever the field does at the outflow edge is
    wrapped onto the inflow edge and appears as a thin high-frequency strip. Before
    the W1 panel can be read as fine-scale wake physics, that strip has to be
    measured: per band, the share of energy inside a border frame, split into the
    four edges, plus the share of the strongest pixels that fall in the border.
    """
    mask = np.zeros(fluctuation.shape, dtype=bool)
    mask[BORDER:-BORDER, BORDER:-BORDER] = True
    bands = {}
    for band, field in components.items():
        power = field ** 2
        total = float(power.sum())
        edge = {
            "left": float(power[:, :BORDER].sum()),
            "right": float(power[:, -BORDER:].sum()),
            "top": float(power[:BORDER, :].sum()),
            "bottom": float(power[-BORDER:, :].sum()),
        }
        amplitude = np.abs(field)
        strong = amplitude >= np.quantile(amplitude, 0.90)
        bands[band] = {
            "border_share": float(power[~mask].sum() / total),
            "border_area_share": float((~mask).sum() / mask.size),
            "left_edge_share": edge["left"] / total,
            "right_edge_share": edge["right"] / total,
            "top_edge_share": edge["top"] / total,
            "bottom_edge_share": edge["bottom"] / total,
            "strongest_pixels_in_border_share": float((strong & ~mask).sum()
                                                      / strong.sum()),
        }
    return {
        "description": "where each band of one fluctuation field carries its energy; "
                       "used to decide whether the finest-band edge strip may be read "
                       "as wake physics",
        "config": {"snapshot": SNAPSHOT, "border_width_px": BORDER,
                   "wavelet": "db2", "level": 4, "mode": "periodization",
                   "definition": "border = the outer BORDER rows and columns; shares "
                                 "are fractions of that band's total energy"},
        "bands": bands,
    }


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

    bundle = np.load(str(POD_BUNDLE), allow_pickle=True)
    mean_field = np.asarray(bundle["mean_field"], dtype=np.float64)
    fields = np.load(str(SOURCE), allow_pickle=True)
    frame = np.asarray(fields, dtype=np.float64)[SNAPSHOT]
    fluctuation = frame[:, :, 0] - mean_field[:, :, 0]
    components = {band: _band_components(fluctuation)[band] for band in BANDS}

    ps.apply()
    # The two field rows are short on purpose: a 2:1 image in a third of the text
    # width is only about 1 in tall, so giving them the same row height as the
    # bar charts left a band of empty canvas above and below every field panel.
    fig = plt.figure(figsize=(7.0, 6.0))
    grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 0.54, 0.54],
                            wspace=0.52, hspace=0.62)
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
    axis.legend(frameon=False, fontsize=ps.BASE_FONT - 1.5, loc="upper right")
    panel_title(axis, "b", "wake: full field vs fluctuation")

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
        colorbar.ax.tick_params(labelsize=ps.BASE_FONT - 1.0, length=2)
        # After the bar has taken its space: anchoring north puts the shrunk
        # image box at the top of the cell, so (g) lines up with (h) and (i).
        axis.set_anchor("N")


    # (h) spectral support: each component is a band pass, so the names mean something
    axis = axes[2, 1]
    k, power = radial_spectrum(fluctuation)
    keep = power > 0
    axis.loglog(k[keep], power[keep] / power.max(), color="black", linewidth=1.3,
                label=r"$u-\bar u$")
    for band in ("A4", "W4", "W1"):
        k, power = radial_spectrum(components[band])
        keep = power > 0
        axis.loglog(k[keep], power[keep] / power.max(), color=ps.BAND_COLORS[band],
                    linewidth=1.1, label=band)
    axis.set_ylim(1e-8, 3)
    axis.set_xlabel(r"$|k|$ (cycles per grid point)")
    ps.style_axis(axis, grid_axis="both")
    axis.legend(frameon=False, fontsize=ps.BASE_FONT - 1.5, loc="lower left")
    panel_title(axis, "h", "spectral support (each normalised)")

    # (i) the same for the dam break, where A4 already satisfies the task tolerance
    draw_shares(axes[2, 2], band_shares(shares_payload, "rdb"), "rdb",
                fluctuation=False, letter="i")

    w1 = components["W1"]
    diagnostics = band_diagnostics(fluctuation, components)
    for axis, field in ((axes[1, 2], components["W4"]), (axes[2, 0], w1)):
        axis.add_patch(plt.Rectangle((BORDER - 0.5, BORDER - 0.5),
                                     field.shape[1] - 2 * BORDER,
                                     field.shape[0] - 2 * BORDER,
                                     fill=False, edgecolor="black",
                                     linewidth=0.8, linestyle="--"))
    ps.save(fig, OUT_DIR, "fig02_band_structure")
    (STATS / "band_structure_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=1), encoding="utf-8")
    print(f"  W1: {diagnostics['bands']['W1']['border_share']:.3f} of its energy in "
          f"the {BORDER}-pixel border, of which the right edge holds "
          f"{diagnostics['bands']['W1']['right_edge_share']:.3f}")
    print(f"  snapshot {SNAPSHOT}, fluctuation share A4 = {fluct['A4']:.4f}, "
          f"W4 = {fluct['W4']:.4f}, W1 = {fluct['W1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
