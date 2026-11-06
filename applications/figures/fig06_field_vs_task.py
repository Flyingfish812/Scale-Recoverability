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


def band_correlation() -> dict:
    """Pooled Pearson correlation of the five band errors, plus the per-cell one.

    Pooling every scored reconstruction mixes models, budgets and noise levels, so
    the matrix says "these five errors move together across the whole sweep", not
    "inside one configuration". The E-CORR protocol asks the second question, which
    is a rank correlation computed cell by cell; both are stored so the figure can
    label which is which instead of letting the pooled number speak for both.
    """
    from scipy.stats import spearmanr

    records = json.loads((STATS / "band_error_records.json").read_text(
        encoding="utf-8"))["records"]
    values = np.array([[row["band_errors"][band]["total"] for band in BANDS]
                       for row in records])
    values = values[np.all(np.isfinite(values), axis=1)]
    correlation = np.corrcoef(values, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(correlation)[::-1]

    cells: dict[tuple, list] = {}
    for row in records:
        key = (row["model"], row["sensor_count"], row["noise_sigma"])
        cells.setdefault(key, []).append(
            [row["band_errors"][band]["total"] for band in BANDS])
    rhos = []
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    for rows in cells.values():
        block = np.asarray(rows, dtype=float)
        if not np.all(np.isfinite(block)):
            continue
        for i, j in pairs:
            rho = float(spearmanr(block[:, i], block[:, j]).statistic)
            if np.isfinite(rho):
                rhos.append(rho)
    payload = {"description": "correlation of the five band errors over every "
                             "scored wake reconstruction of the sweep",
               "n_rows": int(values.shape[0]),
               "bands": list(BANDS),
               "pearson": correlation.round(6).tolist(),
               "pc1_share": float(eigenvalues[0] / eigenvalues.sum()),
               "eigenvalues": eigenvalues.round(6).tolist(),
               "min_offdiagonal": float(correlation[np.triu_indices(5, 1)].min()),
               "pooled_or_per_cell": (
                   "pearson is pooled over all rows (descriptive); spearman is "
                   "computed inside each (model, sensor count, noise) cell and "
                   "summarised, and it is a *between-band* statistic: the pair is "
                   "(band i, band j) of the same reconstruction. E-CORR is a "
                   "different quantity -- each band error against the global error, "
                   "in ger_band_correlation.json"),
               "n_cells": len(cells),
               "spearman_per_cell": {
                   "median": float(np.median(rhos)), "q05": float(np.percentile(rhos, 5)),
                   "q95": float(np.percentile(rhos, 95)), "n_pairs": len(rhos)}}
    DIAGNOSTIC.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return payload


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
    correlation = band_correlation()

    ps.apply()
    fig = plt.figure(figsize=(7.2, 2.95))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1.0],
                             left=0.065, right=0.99, top=0.88, bottom=0.31,
                             wspace=0.44)
    # Panel (c) is two short panels stacked: how much of the five-band error
    # vector sits on one direction, and the ten band-pair correlations. The
    # earlier version was a single 5 x 5 heatmap whose cells were all one shade,
    # so the only content was the numbers printed inside them.
    inner = outer[0, 2].subgridspec(2, 1, height_ratios=[1.0, 0.80], hspace=1.0)
    axes = [fig.add_subplot(outer[0, 0]), fig.add_subplot(outer[0, 1]),
            fig.add_subplot(inner[0, 0])]
    pair_axis = fig.add_subplot(inner[1, 0])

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
        ax.annotate("none" if len(places) == 1 else "none (all conditions)",
                    (float(np.mean(places)), 0.25), textcoords="offset points",
                    xytext=(0, 2), ha="center", va="bottom", rotation=90,
                    fontsize=ps.BASE_FONT - 1.5, color=ps.ACCENT)
    ax.set_xticks(np.arange(len(tasks)))
    ax.set_xticklabels([short[name] for _, name in tasks],
                       fontsize=ps.BASE_FONT)
    # The group labels sit below the per-target threshold labels; at -0.22 they read
    # "wake" on top of "GER<=0.005".
    ax.text(0.02, -0.34, "wake", transform=ax.transAxes, fontsize=ps.BASE_FONT - 2,
            color=ps.GRAY)
    ax.text(0.72, -0.34, "dam break", transform=ax.transAxes,
            fontsize=ps.BASE_FONT - 2, color=ps.GRAY)
    ps.style_axis(ax, ylabel="task failure rate (%)", legend=True,
                  legend_kw={"loc": "upper right", "fontsize": ps.BASE_FONT - 2})
    ax.set_title(rf"task tolerance ${TASK_TOLERANCE:g}\,s_J$",
                 fontsize=ps.TITLE_FONT - 0.5)
    for position, (_, name) in enumerate(tasks):
        ax.annotate(f"GER$\\leq${thresholds[name]:g}", (position, 0),
                    textcoords="offset points", xytext=(0, -28), ha="center",
                    fontsize=ps.BASE_FONT - 1.5, color=ps.GRAY)
    ps.panel_label(ax, "a", x=-0.24)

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
              ("auc_bands", "five bands", ps.MODEL_COLORS["MLP"]))
    for offset, (field, label, colour) in enumerate(fields):
        values = [cells[name][field] for name in usable]
        positions = np.arange(len(usable)) + (offset - 1) * width
        ax.bar(positions, values, width=width * 0.9, color=colour, label=label,
               linewidth=0)
    ax.set_xticks(np.arange(len(usable)))
    ax.set_xticklabels([short[name] for name in usable], fontsize=ps.BASE_FONT)
    ax.set_ylim(0.45, 1.06)
    ps.style_axis(ax, ylabel="ROC AUC of the failure split", legend=True,
                  legend_kw={"loc": "upper center", "ncol": 3,
                             "bbox_to_anchor": (0.5, 1.20),
                             "fontsize": ps.BASE_FONT - 2})
    ps.panel_label(ax, "b", x=-0.20)
    for position, name in zip(np.arange(len(usable)), usable):
        cell = cells[name]
        ax.annotate(f"$\\Delta$={cell['increment_over_capacity_matched']:+.3f}",
                    (position, 1.015), ha="center", va="bottom",
                    fontsize=ps.BASE_FONT - 1.5)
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
    notes = [f"$\\Delta$AUC {block_increments[name]:+.3f} "
             f"[{block_intervals[name][0]:+.3f},{block_intervals[name][1]:+.3f}]"
             for name in usable
             if name in block_intervals and name in block_increments]
    if notes:
        ax.annotate("bars: grouped CV  (wake: frame, dam break: trajectory)\n"
                    "blocked CV ($\\Delta$AUC, 95\\% interval)\n"
                    "  deficit: " + notes[0] + ("\n  circulation: " + notes[1]
                                               if len(notes) > 1 else ""),
                    (0.5, 0), xycoords="axes fraction", textcoords="offset points",
                    xytext=(0, -15), ha="center", va="top", linespacing=1.35,
                    fontsize=ps.BASE_FONT - 2, color="#333333")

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
                    fontsize=ps.BASE_FONT - 1.5)
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels([f"PC{i + 1}" for i in range(5)])
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 50, 100])
    ps.style_axis(ax, ylabel="variance share (%)", grid_axis="y")
    ax.set_title(f"PC1 explains {shares[0]:.1f}%",
                 fontsize=ps.TITLE_FONT - 1.2, pad=3)
    ps.panel_label(ax, "c", x=-0.40, y=1.16)

    # The ten pairs, each a dot; a shared axis with the first panel would tempt
    # the reader to compare a correlation with a share, so the scale is stated in
    # the label instead.
    values = np.array(sorted(matrix[i, j] for i, j in pairs))
    pair_axis.plot(values, np.arange(values.size), linestyle="none", marker="o",
                   markersize=3.6, color=ps.MODEL_COLORS["MLP"])
    pair_axis.axvline(values[0], color=ps.GRAY, linewidth=0.8, linestyle=":")
    pair_axis.annotate(f"min {values[0]:.2f}", (0.805, values.size - 1.4),
                       fontsize=ps.BASE_FONT - 1.5, color=ps.GRAY, ha="left",
                       va="top")
    pair_axis.set_xlim(0.80, 1.005)
    pair_axis.set_ylim(-0.8, values.size - 0.2)
    pair_axis.set_yticks([])
    ps.style_axis(pair_axis, xlabel="band-pair correlation $r$", grid_axis="x")
    pair_axis.set_title(f"all {values.size} pairs", fontsize=ps.TITLE_FONT - 1.6,
                        pad=3)

    per_cell = correlation["spearman_per_cell"]
    # Two statistics, both stated: the bars and dots are pooled over every scored
    # row, while the protocol statistic is a rank correlation computed inside each
    # (model, sensor count, noise) cell. A reader must not take the pooled share
    # as a property of one fixed configuration.
    pair_axis.text(0.0, -0.86,
                   f"pooled Pearson, $n$={correlation['n_rows']}, "
                   f"{correlation['n_cells']} cells",
                   transform=pair_axis.transAxes,
                   fontsize=ps.BASE_FONT - 1.5, color=ps.GRAY)
    pair_axis.text(0.0, -1.16,
                   f"per-cell Spearman median {per_cell['median']:.2f} "
                   f"[{per_cell['q05']:.2f}, {per_cell['q95']:.2f}]",
                   transform=pair_axis.transAxes,
                   fontsize=ps.BASE_FONT - 1.5, color=ps.GRAY)

    ps.save(fig, OUT_DIR, "fig06_field_vs_task")
    print(f"  correlation matrix written to {DIAGNOSTIC.name}: "
          f"min off-diagonal {correlation['min_offdiagonal']:.3f}, "
          f"PC1 {correlation['pc1_share']:.3f}, n={correlation['n_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
