#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig04_physical_case.py — the one figure that shows the fields, not the curves.

Why this figure exists
    Every other figure in the paper plots a summary statistic against a budget. A
    reader who does not trust the statistics has nothing to look at. This one shows
    the object the statistics describe: two reconstructions of the same frame whose
    global errors are within one percentage point of each other, and whose task
    errors are not.

Selection rule, fixed before the data were looked at
    1. Pool: noise-free arms only (sigma = 0), all four estimators, all three sensor
       counts, both seeds.
    2. Frame: the test frame with the median global relative error of the
       ridge/50-sensor arm. The reference arm and the statistic are fixed, so the
       frame is not chosen for its appearance or for the size of any difference.
    3. Pair: among all arm pairs on that frame with |GER_i - GER_j| <= 0.01, the
       pair with the largest |J_i - J_j| for the wake velocity deficit. Ties are
       broken by the smaller sum of the two global errors.
    No frame shopping: if no pair satisfies the GER band, the figure shows the
    closest pair and says so in the JSON record.

Panels
    (a) reference u        (b) reconstruction A       (c) reconstruction B
    (d) reference vorticity (e) A's vorticity         (f) B's vorticity
    (g) u_A - u            (h) u_B - u                (i) error spectra

Output
    artifacts/figures/fig04_physical_case.pdf
    artifacts/statistics/physical_case_record.json   (the pair, its numbers, the rule)

Usage
    conda run --no-capture-output -n sana python -m applications.figures.fig04_physical_case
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
from matplotlib.transforms import offset_copy  # noqa: E402

BANDS = ("A4", "W4", "W3", "W2", "W1")
OUT_DIR = _ROOT / "artifacts" / "figures"
STATS_DIR = _ROOT / "artifacts" / "statistics"
RECORD = STATS_DIR / "physical_case_record.json"
SPECTRUM = STATS_DIR / "physical_case_spectrum.json"
PANELS = STATS_DIR / "physical_case_panels.npz"

def load_case() -> tuple[dict, dict, dict]:
    """The selection record, the error-power summary and the arrays to draw.

    All three are written by ``applications.statistics.physical_case_panels``:
    the pair of arms is a statistic, so this script neither opens a run nor
    computes a spectrum, and a layout change cannot change the case.
    """
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    summary = json.loads(SPECTRUM.read_text(encoding="utf-8"))
    with np.load(PANELS) as bundle:
        panels = {name: bundle[name] for name in bundle.files}
    return record, summary, panels


def draw(record: dict, summary: dict, panels: dict) -> None:
    snapshot = record["frame_selection"]["snapshot"]
    u_ref, u_a, u_b = panels["u_ref"], panels["u_a"], panels["u_b"]
    w_ref, w_a, w_b = panels["w_ref"], panels["w_a"], panels["w_b"]
    station = int(panels["station"])
    rows_span = tuple(int(value) for value in panels["rows"])

    def panel_title(axis, letter: str, text: str) -> None:
        """Panel letter and title on one anchor line above the axes.

        The eight field panels carried "(x)" inside a white box on the image,
        the four curve panels carried it outside the axes; two conventions at
        two heights. Both now share the top-left corner: a bold letter at the
        axes' left edge and the title at a fixed offset from it. Anchoring both
        by their bottom edge keeps every letter on one line even when a title
        runs to two lines.
        """
        axis.text(0.0, 1.012, f"({letter})", transform=axis.transAxes,
                  fontsize=ps.FS_LABEL - 0.5, fontweight="bold", va="bottom",
                  ha="left", clip_on=False)
        # Gap in points, not in axes fractions: the field panels are barely half
        # the width of the curve panels, so one fraction gave "(a)reference" on
        # the images and a proper gap on the charts.
        shift = offset_copy(axis.transAxes, fig=axis.figure, x=12.5, y=0,
                            units="points")
        axis.text(0.0, 1.012, text, transform=shift,
                  fontsize=ps.FS_TITLE, va="bottom", ha="left",
                  clip_on=False)

    ps.apply()
    fig, axes = ps.figure(1.0, 4.95, nrows=4, ncols=3)
    # The vertical colourbar of one column was touching the y tick labels of the
    # next; a little more space between columns separates them. The rows are tighter
    # because the bars no longer run the full height of a cell: a bar taller than the
    # 2:1 image it annotates set a minimum cell height of its own.
    fig.subplots_adjust(left=0.105, wspace=0.66, hspace=0.32, bottom=0.155,
                        top=0.965)

    u_limits = (min(u_ref[0].min(), u_a[0].min(), u_b[0].min()),
                max(u_ref[0].max(), u_a[0].max(), u_b[0].max()))
    w_limits = (min(w_ref.min(), w_a.min(), w_b.min()),
                max(w_ref.max(), w_a.max(), w_b.max()))
    error_limit = max(np.abs(u_a[0] - u_ref[0]).max(),
                      np.abs(u_b[0] - u_ref[0]).max())

    # The 5th slot is a one-line note printed under the panel: the global error
    # belongs with its reconstruction, but putting it in the title pushed the
    # title over the colourbar.
    fields = [
        [(u_ref[0], u_limits, "RdBu_r", r"reference $u$", None),
         (u_a[0], u_limits, "RdBu_r",
          f"A: {record['a']['model'].upper()}, {record['a']['sensors']} sensors",
          f"GER {record['a']['ger']:.3f}"),
         (u_b[0], u_limits, "RdBu_r",
          f"B: {record['b']['model'].upper()}, {record['b']['sensors']} sensors",
          f"GER {record['b']['ger']:.3f}")],
        [(w_ref, w_limits, "RdBu_r", r"reference $\omega$", None),
         (w_a, w_limits, "RdBu_r", "A: vorticity", None),
         (w_b, w_limits, "RdBu_r", "B: vorticity", None)],
        [(u_a[0] - u_ref[0], (-error_limit, error_limit), "PuOr_r",
          r"$\hat u_A - u$ (line = section)", None),
         (u_b[0] - u_ref[0], (-error_limit, error_limit), "PuOr_r",
          r"$\hat u_B - u$ (line = section)", None),
         None],
    ]

    # The bars are placed in a second pass, below, once the aspect-limited image
    # boxes are known: a bar of full cell height is taller than the 2:1 image it
    # annotates, which both looked wrong and kept every row taller than its image.
    bars = []
    for row_index, items in enumerate(fields):
        for column, item in enumerate(items):
            axis = axes[row_index, column]
            if item is None:
                continue
            field, limits, cmap, title, note = item
            image = axis.imshow(field, cmap=cmap, vmin=limits[0], vmax=limits[1],
                                aspect="equal", interpolation="nearest")
            panel_title(axis, "abcdefgh"[row_index * 3 + column], title)
            if note:
                axis.set_xlabel(note, fontsize=ps.FS_TICK, labelpad=2,
                                color="#333333")
            axis.set_xticks([])
            axis.set_yticks([])
            bars.append((axis, image))
            # Anchored north *after* the bar has taken its space: a 2:1 image is
            # shorter than its cell, and centred it would drop below the chart
            # panel of the same row, taking its letter with it.
            axis.set_anchor("C")
            if row_index == 2:      # the errors carry the task section
                axis.axvline(station, color="black", linewidth=0.9)
                axis.plot([station] * 2, [rows_span[0], rows_span[1]],
                          color=ps.ACCENT, linewidth=2.6,
                          solid_capstyle="butt")


    fig.canvas.draw()
    for axis, image in bars:
        box = axis.get_position()
        bar_axis = fig.add_axes([box.x1 + 0.008, box.y0 + 0.12 * box.height,
                                 0.0135, 0.76 * box.height])
        colorbar = fig.colorbar(image, cax=bar_axis)
        colorbar.ax.tick_params(labelsize=ps.FS_TICK, length=2, pad=1.5)

    # (i) absolute error power spectra, on one shared axis. Not normalised: the
    # claim the panel supports is that the two error fields carry almost the same
    # power, and dividing each curve by its own total would make that true by
    # construction. The total-power ratio is printed on the panel so the reader can
    # see how close "almost" is, and compare it with the task errors in (j)-(l).
    spectrum_axis = axes[2, 2]
    colours = {0: ps.MODEL_COLORS["MLP"], 1: ps.MODEL_COLORS["Ridge"]}
    for index, key in enumerate(("a", "b")):
        k = panels[f"spectrum_k_{key}"]
        power = panels[f"spectrum_power_{key}"]
        keep = k > 0
        spectrum_axis.loglog(k[keep], power[keep], color=colours[index],
                             label=f"{key.upper()}, "
                                   f"{record[key]['sensors']} sensors")
    # The two totals are quoted in the caption and in the provenance appendix, so
    # the producer writes them out (physical_case_spectrum.json) rather than
    # leaving them inside the drawing: a hand-typed "B/A = 0.94" in the prose
    # would not follow a change of pair.
    ps.style_axis(spectrum_axis, grid_axis="both")
    spectrum_axis.legend(frameon=False, fontsize=ps.FS_LEGEND,
                         loc="lower left")
    panel_title(spectrum_axis, "i", r"$|\hat u-u|^2$ vs $|k|$")
    # The curves leave the lower-left corner empty; the top-right one carried the
    # error spectra.
    # The curves run from the top left to the bottom right, so the upper-right
    # corner is the only place in this panel that holds no data.
    spectrum_axis.text(0.97, 0.95, f"B/A = {summary['ratio_b_over_a']:.2f}",
                       transform=spectrum_axis.transAxes, ha="right", va="top",
                       fontsize=ps.FS_ANNOT, color=ps.GRAY)

    # (j) the signed error along the station, which is what the task integrates
    section_axis = axes[3, 0]
    rows_index = panels["section_rows"]
    delta_a = panels["delta_a"]
    delta_b = panels["delta_b"]
    section_axis.axhline(0.0, color=ps.GRAY, linewidth=0.8)
    section_axis.plot(rows_index, delta_a, color=colours[0], linewidth=1.8,
                      label=f"A: $\\sum$ = {delta_a.sum():+.2f}")
    section_axis.plot(rows_index, delta_b, color=colours[1], linewidth=1.8,
                      label=f"B: $\\sum$ = {delta_b.sum():+.2f}")
    ps.style_axis(section_axis, xlabel="row $y$",
                  ylabel=r"$(\hat u-u)(%d,y)$" % station)
    # Stacked in one column: side by side the two entries were wider than the
    # panel, and the handle of the first one stuck out over the ordinate.
    section_axis.set_ylim(-0.055, 0.105)
    section_axis.legend(frameon=False, fontsize=ps.FS_LEGEND, loc="upper left",
                        ncol=1, handlelength=1.1, labelspacing=0.15,
                        borderaxespad=0.25)
    panel_title(section_axis, "j", "error on the task section")

    # (k) five band errors, and the contiguous scale count each arm reaches
    band_axis = axes[3, 1]
    positions = np.arange(len(BANDS))
    width = 0.36
    band_axis.bar(positions - width / 2,
                  [record["a"]["bands"][band] for band in BANDS], width,
                  color=colours[0], label=f"A: $S_{{\\rm full}}$="
                                          f"{record['a']['s_full_at_0.05']}")
    band_axis.bar(positions + width / 2,
                  [record["b"]["bands"][band] for band in BANDS], width,
                  color=colours[1], label=f"B: $S_{{\\rm full}}$="
                                          f"{record['b']['s_full_at_0.05']}")
    band_axis.axhline(0.05, color=ps.TAU_COLOR, linewidth=1.1, linestyle="--")
    # The panel is a third of the text width and its tallest bar leaves only a
    # tenth of the axis free, so the three entries of the old legend either ran
    # over the last bar or past the right spine. The tolerance line is labelled
    # in place and the two scale counts share one legend row.
    band_axis.text(0.03, 0.055, r"$\tau$ = 0.05", color=ps.TAU_COLOR,
                   fontsize=7.5, va="bottom", ha="left")
    band_axis.set_xticks(positions)
    band_axis.set_xticklabels(BANDS)
    ps.style_axis(band_axis, ylabel=r"$E_b$", grid_axis="y")
    band_axis.set_ylim(0, 1.45 * max(max(record["a"]["bands"].values()),
                                    max(record["b"]["bands"].values())))
    # Two columns keep the block inside the strip above the tallest bar; one
    # column of three entries reached down onto the W1 bars.
    # This panel is a third of the text width and carries three entries; at the
    # 8 pt used elsewhere the legend ran past the right spine, so it keeps a
    # slightly smaller face and tighter handles instead.
    band_axis.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2,
                     handlelength=0.85, handletextpad=0.2, columnspacing=0.4,
                     borderaxespad=0.05)
    panel_title(band_axis, "k", "band errors, scale count at 5 %")

    # (l) the integral that the task is: cumulative sum along y
    integral_axis = axes[3, 2]
    integral_axis.axhline(0.0, color=ps.GRAY, linewidth=0.8)
    integral_axis.plot(rows_index, -np.cumsum(delta_a), color=colours[0],
                       linewidth=1.8)
    integral_axis.plot(rows_index, -np.cumsum(delta_b), color=colours[1],
                       linewidth=1.8)
    integral_axis.set_ylim(-max(abs(delta_a.sum()), abs(delta_b.sum())) * 1.25,
                           max(abs(delta_a.sum()), abs(delta_b.sum())) * 1.25)
    ps.style_axis(integral_axis, xlabel="row $y$",
                  ylabel=r"$-\Sigma\,(\hat u-u)$")
    panel_title(integral_axis, "l", r"accumulated $\Delta J_{\rm def}/s_J$")

    target = (f"snapshot {snapshot}: the two global errors differ by "
              f"{abs(record['a']['ger'] - record['b']['ger']):.4f}, the task errors "
              f"by {abs(record['a']['task_error'] - record['b']['task_error']):.4f} "
              f"$s_J$")
    fig.text(0.5, 0.035, target, ha="center", va="bottom",
             fontsize=ps.FS_TICK, color=ps.GRAY)
    ps.save(fig, OUT_DIR, "fig04_physical_case")



def main() -> int:
    record, summary, panels = load_case()
    draw(record, summary, panels)
    print(f"[OK] snapshot {record['frame_selection']['snapshot']}: "
          f"{record['a']['tag']} (GER {record['a']['ger']:.3f}, task "
          f"{record['a']['task_error']:.3f}) vs {record['b']['tag']} "
          f"(GER {record['b']['ger']:.3f}, task {record['b']['task_error']:.3f}), "
          f"rule met: {record['pair_rule']['rule_met']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
