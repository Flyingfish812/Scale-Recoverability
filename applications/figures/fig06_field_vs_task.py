#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig06_field_vs_task.py — does a field tolerance imply a task tolerance?

Why this figure exists
    Chapter 5 asks two questions that are easy to conflate. The first is conditional:
    among reconstructions whose field error clears an acceptance threshold, how many
    still miss the task tolerance, and how many of those survive a condition on all
    five band errors? The second is diagnostic: does the five-band error vector add
    discriminative information over a logistic baseline fed the global error
    field error? Both statements are offline, computed with reference band errors;
    the caption says so, because an online predictor is a different claim.

Panels
    (a) failure rate under three conditions of the same accepted set: global error
        only, plus all five bands within 10 %, plus all five bands within 5 %. The
        accepted count is printed on each bar, because a rate over 1800 rows and a
        rate over 6200 rows are not the same evidence
    (b) the three areas under the failure curve and the increment against the
        capacity-matched re-encoding, annotated with the 62-frame block-cross-
        validation interval where one exists. The permutation null is not drawn:
        the null permutes labels inside a snapshot across estimator arms, which
        does not establish exchangeability, so it is a descriptive number in the
        contract and not a significance statement this panel may make
    (c) the correlation matrix of the five band errors and the share of variance on
        the first component. The correlation is what forbids reading the increment as
        five independent directions; it is not evidence that a single summary is
        better, and the caption keeps that distinction

Data
    artifacts/statistics/scale_conditioned_failure.json (panel a)
    artifacts/statistics/failure_protocol.json (panel b)
    artifacts/statistics/band_error_records.json (panel c; summarised into
    artifacts/statistics/band_error_correlation.json so the matrix can be checked
    without re-reading the 37 MB record file)
Output
    artifacts/figures/fig06_field_vs_task.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.fig06_field_vs_task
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
DIAGNOSTIC = STATS / "band_error_correlation.json"
BANDS = ("A4", "W4", "W3", "W2", "W1")
TASK_TOLERANCE = 0.02
GER_THRESHOLD = 0.005
LABELS = {"momentum_deficit": "wake\ndeficit",
          "upper_circulation": "wake\ncirculation",
          "enstrophy": "wake\nenstrophy",
          "volume": "dam break\nvolume"}
CONDITIONS = (("global_only", "global error only"),
              ("all_bands_within_0.1", "bands within 10 %"),
              ("all_bands_within_0.05", "bands within 5 %"))
CONDITION_COLOURS = (ps.GRAY, ps.MODEL_COLORS["Ridge"], ps.MODEL_COLORS["MLP"])


def load_correlation() -> dict:
    """The correlation summary of the five band errors, from the statistics layer.

    Correlating the bands of 48000 reconstructions is a statistic, so this script
    reads what ``applications.statistics.band_error_correlation`` wrote instead of
    re-deriving it; the figure only draws the matrix and its eigen-decomposition.
    """
    return json.loads(DIAGNOSTIC.read_text(encoding="utf-8"))


def main() -> int:
    conditioned = json.loads((STATS / "scale_conditioned_failure.json").read_text(
        encoding="utf-8"))["datasets"]
    protocol = json.loads((STATS / "failure_protocol.json").read_text(
        encoding="utf-8"))["datasets"]
    # The uncertainty this panel may state is the 62-frame block interval from the
    # statistical-unit audit, not the permutation null: 25 whole blocks resampled
    # with replacement. Targets without a block rule get no interval.
    audit_path = STATS / "statistical_unit_audit.json"
    block_intervals: dict[str, tuple[float, float]] = {}
    # The point estimate belonging to that interval is the blocked-CV increment, not
    # the snapshot-grouped one the bars are built from; the panel names both.
    block_increments: dict[str, float] = {}
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        for name, row in (audit.get("datasets", {}).get("nc", {})
                          .get("targets", {})).items():
            block = (row or {}).get("block_bootstrap") or {}
            if block.get("ci_low") is not None and block.get("ci_high") is not None:
                block_intervals[name] = (float(block["ci_low"]), float(block["ci_high"]))
                increment = ((row or {}).get("block_rule") or {}).get(
                    "auc_increment_observed")
                if increment is not None and np.isfinite(increment):
                    block_increments[name] = float(increment)
    correlation = load_correlation()

    ps.apply()
    fig = ps.canvas(4.95)
    # Two panels per row. A bar chart squeezed into a third of the text width is
    # taller than it is wide, and every label inside it collides; at half width the
    # bars and their tick labels keep their proportions.
    outer = fig.add_gridspec(2, 2, height_ratios=[1.42, 1.0],
                             left=0.115, right=0.995, top=0.950, bottom=0.245,
                             wspace=0.34, hspace=0.92)
    # Panel (c) is two short panels side by side: how much of the five-band error
    # vector sits on one direction, and the ten band-pair correlations. The
    # earlier version was a single 5 x 5 heatmap whose cells were all one shade,
    # so the only content was the numbers printed inside them.
    axes = [fig.add_subplot(outer[0, 0]), fig.add_subplot(outer[0, 1]),
            fig.add_subplot(outer[1, 0])]
    pair_axis = fig.add_subplot(outer[1, 1])

    # ── (a) the same accepted set under three conditions ──
    ax = axes[0]
    # Enstrophy is left out of the picture: it has three failing reconstructions in
    # total, so its rate is not estimable and the text says so instead of drawing it.
    tasks = [("nc", "momentum_deficit"), ("nc", "upper_circulation"),
             ("rdb", "volume")]
    short = {"momentum_deficit": "deficit", "upper_circulation": "circulation",
             "volume": "volume"}
    # Each target is shown at the acceptance threshold the failure protocol registers
    # for it, so every group has a non-degenerate accepted set; using one threshold
    # for all of them would leave two of the three groups with no failures at all.
    thresholds = {}
    for dataset in ("nc", "rdb"):
        for name, cell in protocol[dataset]["targets"].items():
            if cell.get("acceptance_threshold") is not None:
                thresholds[name] = cell["acceptance_threshold"]
    width = 0.26
    empty_positions: dict[int, list[float]] = {}
    for offset, (field, legend) in enumerate(CONDITIONS):
        heights, empty = [], []
        for dataset, name in tasks:
            key = f"tol={TASK_TOLERANCE},ger<={thresholds[name]}"
            cell = conditioned[dataset]["targets"][name][key][field]
            # The dam-break target has no reconstruction with all five bands inside
            # the tolerance; that is a result, not a zero, so the cell is labelled.
            rate = cell.get("failure_rate")
            empty.append(rate is None or not cell.get("n"))
            heights.append(0.0 if empty[-1] else 100 * rate)
        positions = np.arange(len(tasks)) + (offset - 1) * width
        ax.bar(positions, heights, width=width * 0.9,
               color=CONDITION_COLOURS[offset], label=legend, linewidth=0)
        for group, (position, is_empty) in enumerate(zip(positions, empty)):
            if is_empty:
                empty_positions.setdefault(group, []).append(float(position))
    # The accepted count per cell is in Table 2; three four-digit numbers inside a
    # 0.23-wide bar pitch only collided with each other here. What the panel must
    # not lose is the empty cell: a missing bar has to read as "none" rather than
    # as a rate of zero, so one label covers all empty conditions of that group.
    for group, places in empty_positions.items():
            # The caption defines "none"; spelling it out ran into the legend.
        ax.annotate("none",
                    (float(np.mean(places)), 0.25), textcoords="offset points",
                    xytext=(0, 2), ha="center", va="bottom", rotation=90,
                    fontsize=ps.FS_LEGEND, color=ps.ACCENT)
    ax.set_xticks(np.arange(len(tasks)))
    ax.set_xticklabels([short[name] for _, name in tasks], fontsize=ps.FS_TICK)
    # The group labels sit below the per-target threshold labels; at -0.22 they read
    # "wake" on top of "GER<=0.005".
    ax.text(0.00, -0.285, "wake", transform=ax.transAxes, fontsize=ps.FS_LEGEND,
            color=ps.GRAY)
    ax.text(0.62, -0.285, "dam break", transform=ax.transAxes,
            fontsize=ps.FS_LEGEND, color=ps.GRAY)
    ps.style_axis(ax, ylabel="task failure rate (%)", legend=True,
                  legend_kw={"loc": "upper right", "fontsize": ps.FS_LEGEND,
                             "handlelength": 1.0, "labelspacing": 0.2})
    ax.set_title(rf"task tolerance ${TASK_TOLERANCE:g}\,s_J$",
                 fontsize=ps.FS_TITLE, pad=3.0)
    # The cutoff is printed under each task name at the tick size instead of in a
    # second annotation row: three "GER<=..." labels of the old size touched each
    # other across a 1.55 in column.
    ax.set_xticklabels([f"{short[name]}\n$\\leq${thresholds[name]:g}"
                        for _, name in tasks], fontsize=ps.FS_TICK,
                       linespacing=1.15)
    # One "GER" heads the threshold row: writing it under all three ticks made the
    # three labels touch at the printed width.
    ax.annotate("GER", (0.0, 0.0), xycoords="axes fraction",
                textcoords="offset points", xytext=(-11, -17), ha="right",
                fontsize=ps.FS_TICK, color=ps.GRAY, annotation_clip=False)
    ps.panel_label(ax, "a", x=-0.16, y=1.06)

    # ── (b) the three AUCs, the increment and its null ──
    ax = axes[1]
    cells = {}
    for name in ("momentum_deficit", "upper_circulation", "volume"):
        for dataset in ("nc", "rdb"):
            cell = protocol[dataset]["targets"].get(name)
            if cell and np.isfinite(cell.get("auc_bands", np.nan)):
                cells[name] = cell
    usable = list(cells)
    fields = (("auc_global", "global error", ps.GRAY),
              ("auc_capacity_matched", "global-error logistic", ps.MODEL_COLORS["Ridge"]),
              ("auc_bands", "global error + five bands", ps.MODEL_COLORS["MLP"]))
    for offset, (field, label, colour) in enumerate(fields):
        values = [cells[name][field] for name in usable]
        positions = np.arange(len(usable)) + (offset - 1) * width
        ax.bar(positions, values, width=width * 0.9, color=colour, label=label,
               linewidth=0)
    ax.set_xticks(np.arange(len(usable)))
    ax.set_xticklabels([short[name] for name in usable], fontsize=ps.FS_TICK)
    # Same convention as panel (a): one entry per line, in the empty band above the
    # bars. Three entries side by side were wider than the panel and ran into the
    # duplicate-detection note.
    # An AUC lives on [0, 1]; the headroom that carried the legend stretched the
    # ordinate to 1.72 and flattened the differences this panel exists to show. The
    # legend goes under the axes instead.
    ax.set_ylim(0.0, 1.05)
    ps.style_axis(ax, ylabel="ROC AUC of the failure split", legend=True,
                  legend_kw={"loc": "upper center", "ncol": 2,
                             "bbox_to_anchor": (0.5, -0.13),
                             "fontsize": ps.FS_LEGEND, "handlelength": 1.0,
                             "columnspacing": 1.1, "borderaxespad": 0.0})
    ps.panel_label(ax, "b", x=-0.16, y=1.06)
    for position, name in zip(np.arange(len(usable)), usable):
        cell = cells[name]
        ax.annotate(f"$\\Delta$={cell['increment_over_capacity_matched']:+.3f}",
                    (position, 1.01), ha="center", va="bottom",
                    fontsize=ps.FS_LEGEND)
    # Two protocols share this panel, so the note has to name both: the bars are the
    # grouped five-fold split, the interval below is the independent 62-frame block
    # re-check of the same increment. The grouping unit is not uniform across the
    # three bars -- wake folds follow the frame, the dam-break folds follow the
    # trajectory -- so the label says "grouped" and names the two units; calling it
    # a snapshot grouping was wrong for the third bar. A per-group note does not fit
    # the panel width, hence one line per protocol, and the groups appear in the same
    # order as the ticks above.
    # Each blocked-CV interval now carries its own task name: reading them off the
    # bar order alone was reported as a legibility problem, and the two numbers are
    # close enough that a reader could swap them.
    # Two protocols share this panel, so the footnote names both: the bars are the
    # grouped five-fold split, the numbers are the independent 62-frame block
    # re-check of the same increment. The grouping unit is not uniform across the
    # three tasks -- wake folds follow the frame, dam-break folds follow the
    # trajectory -- so the note says so. Printed inside the panel these three
    # numbers would need three lines of a 1.5 in column; as a footnote they fit on
    # one line at the same size.
    blocked = [name for name in usable
               if name in block_intervals and name in block_increments]
    blocked_note = "; ".join(
        f"{short[name]} {block_increments[name]:+.3f} "
        f"[{block_intervals[name][0]:+.3f}, {block_intervals[name][1]:+.3f}]"
        for name in blocked)

    # ── (c) the five band errors are one direction, not five ──
    # What the panel has to carry is not the individual matrix entries but two
    # facts: nearly all of the variance sits on one direction, and every pair of
    # bands moves together. A near-uniform heatmap showed neither, so both are
    # drawn directly here.
    matrix = np.array(correlation["pearson"])
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    shares = [100 * value / sum(correlation["eigenvalues"])
              for value in correlation["eigenvalues"]]

    ax = axes[2]
    ax.bar(np.arange(5), shares, 0.62, color=ps.BAND_COLORS["A4"], linewidth=0)
    for index, value in enumerate(shares):
        ax.annotate(f"{value:.1f}", (index, value), ha="center", va="bottom",
                    textcoords="offset points", xytext=(0, 1.5),
                    fontsize=ps.FS_LEGEND)
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels([f"PC{i + 1}" for i in range(5)], fontsize=ps.FS_TICK)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 50, 100])
    ps.style_axis(ax, ylabel="variance share (%)", grid_axis="y")
    ax.set_title(f"PC1 explains {shares[0]:.1f}%",
                 fontsize=ps.FS_TITLE, pad=3)
    ps.panel_label(ax, "c", x=-0.30, y=1.10)

    # The ten pairs, each a dot; a shared axis with the first panel would tempt
    # the reader to compare a correlation with a share, so the scale is stated in
    # the label instead.
    # The pairs are sorted by correlation, so the ordinate carries which pair a dot
    # belongs to; without tick labels and an axis name the panel showed ten
    # anonymous dots.
    named = sorted((matrix[i, j], f"{BANDS[i]}\u2013{BANDS[j]}")
                   for i, j in pairs)
    values = np.array([value for value, _ in named])
    pair_axis.plot(values, np.arange(values.size), linestyle="none", marker="o",
                   markersize=3.6, color=ps.MODEL_COLORS["MLP"])
    pair_axis.axvline(values[0], color=ps.GRAY, linewidth=0.8, linestyle=":")
    pair_axis.annotate(f"min {values[0]:.2f}", (0.995, 1.2),
                       fontsize=ps.FS_LEGEND, color=ps.GRAY, ha="right",
                       va="center")
    pair_axis.set_xlim(0.80, 1.005)
    pair_axis.set_ylim(-0.7, values.size - 0.3)
    pair_axis.set_yticks(np.arange(values.size))
    pair_axis.set_yticklabels([name for _, name in named], fontsize=ps.FS_LEGEND)
    ps.style_axis(pair_axis, xlabel="band-pair correlation $r$",
                  ylabel="band pair", grid_axis="x")
    pair_axis.set_title(f"all {values.size} pairs", fontsize=ps.FS_TITLE,
                        pad=3)

    per_cell = correlation["spearman_per_cell"]
    # Two statistics, both stated: the bars and dots are pooled over every scored
    # row, while the protocol statistic is a rank correlation computed inside each
    # (model, sensor count, noise) cell. A reader must not take the pooled share
    # as a property of one fixed configuration. Both go on the footnote line: at
    # the printed width they would not fit under the 1.2 in panel.
    pooled_note = (f"pooled Pearson over every scored reconstruction "
                   f"($n$={correlation['n_rows']}, "
                   f"{correlation['n_cells']} cells); per-cell Spearman median "
                   f"{per_cell['median']:.2f} "
                   f"[{per_cell['q05']:.2f}, {per_cell['q95']:.2f}]")

    # One note block per panel: the second line is a continuation and is indented
    # rather than relabelled, so the block no longer reads "(b) (b) (c)".
    fig.text(0.006, 0.132,
             "(b) Bars: grouped five-fold CV, wake folds by frame and dam-break "
             "folds by trajectory.",
             fontsize=ps.FS_LEGEND, color="#333333", ha="left", va="baseline")
    fig.text(0.022, 0.082,
             "Blocked CV, $\\Delta$AUC with 95\\% interval: " + blocked_note,
             fontsize=ps.FS_LEGEND, color="#333333", ha="left", va="baseline")
    fig.text(0.006, 0.032, "(c) " + pooled_note,
             fontsize=ps.FS_LEGEND, color="#333333", ha="left", va="baseline")

    ps.save(fig, OUT_DIR, "fig06_field_vs_task")
    print(f"  {DIAGNOSTIC.name}: min off-diagonal "
          f"{correlation['min_offdiagonal']:.3f}, "
          f"PC1 {correlation['pc1_share']:.3f}, n={correlation['n_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
