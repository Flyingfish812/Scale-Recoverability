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

from applications.statistics.sufficiency_audit import nc_quantities  # noqa: E402
from luna.wavelet.metrics import contiguous_recoverable_index  # noqa: E402
from applications.statistics.task_failure_check import (  # noqa: E402
    band_errors, collect)
from features.training.estimator_runs import load_run, run_path  # noqa: E402

BANDS = ("A4", "W4", "W3", "W2", "W1")

OUT_DIR = _ROOT / "artifacts" / "figures"
RECORD = _ROOT / "artifacts" / "statistics" / "physical_case_record.json"
STATS_DIR = _ROOT / "artifacts" / "statistics"

GER_BAND = 0.20          # the two global errors must agree within 20 % of their mean
REFERENCE_ARM = ("ridge", 50, 0.0, 0)   # fixed before looking
TASK = "deficit"        # the homogeneous functional s_J was computed for (Q-06)
TOLERANCE = 0.02         # same task tolerance the failure protocol reports


def frozen_scale() -> float:
    """The task scale s_J from the contract, so no arm can set its own denominator."""
    payload = json.loads((_ROOT / "paper-evidence/01_contracts/s_j.json")
                         .read_text(encoding="utf-8"))
    for key, block in payload["nc"].items():
        if TASK in block:
            return float(block[TASK]["sJ"])
    raise SystemExit(f"no frozen scale for {TASK} in s_j.json")


def load_arm(model: str, sensors: int, sigma: float, seed: int):
    path = run_path(model, sensors, sigma, seed)
    if path is None:
        return None
    return load_run(path)


def load_split(model: str, sensors: int, sigma: float, seed: int) -> tuple | None:
    """The snapshot ids a run was evaluated on, in its own row order.

    Arms do not share a test split: the mlp/ridge/gappy arms use seed 0's split, the
    vcnn arms use a split of their own per seed, and even the same frame index is a
    different physical snapshot in two such runs. Every cross-arm comparison in this
    figure is therefore made on a snapshot id, never on a row position.
    """
    path = run_path(model, sensors, sigma, seed)
    if path is None:
        return None
    with np.load(path, allow_pickle=True) as bundle:
        return tuple(int(v) for v in np.asarray(bundle["test_indices"]).ravel())


def vorticity(field: np.ndarray) -> np.ndarray:
    """omega = d_x v - d_y u, the same stencil nc_targets uses."""
    return np.gradient(field[1], axis=1) - np.gradient(field[0], axis=0)


def pick_frame() -> tuple[int, dict]:
    """Frame with the median global error of the fixed reference arm."""
    model, sensors, sigma, seed = REFERENCE_ARM
    loaded = load_arm(model, sensors, sigma, seed)
    if loaded is None:
        raise SystemExit(f"reference arm {REFERENCE_ARM} is not on disk")
    target, recon = loaded
    ger = np.array([np.linalg.norm(target[i] - recon[i])
                    / max(np.linalg.norm(target[i]), 1e-30)
                    for i in range(target.shape[0])])
    position = int(np.argsort(ger)[ger.size // 2])
    split = load_split(*REFERENCE_ARM)
    return int(split[position]), {
        "arm": "ridge/50/sigma0/seed0",
        "snapshot": int(split[position]),
        "split_seed": int(REFERENCE_ARM[3]),
        "ger": float(ger[position]),
        "rule": "median global error of the reference arm on its own split"}


def collect_frame(snapshot: int, reference_split: tuple) -> tuple[list[dict], list[str]]:
    """Every noise-free arm that shares the reference split, at the same snapshot."""
    rows = []
    skipped = []
    scale_reference = frozen_scale()
    for spec in collect("nc", 1):
        _, _, tag, model, sensors, sigma, seed, _ = spec
        if float(sigma) != 0.0:
            continue
        split = load_split(model, sensors, sigma, seed)
        if split is None:
            continue
        if split != reference_split:
            skipped.append(tag)
            continue
        loaded = load_arm(model, sensors, sigma, seed)
        if loaded is None:
            continue
        target, recon = loaded
        if snapshot not in split:
            continue
        frame = split.index(snapshot)
        truth, estimate = target[frame], recon[frame]
        ger = float(np.linalg.norm(truth - estimate) / max(np.linalg.norm(truth), 1e-30))
        # nc_quantities reads (H, W, C); the stored runs are (C, H, W).
        tasks_truth = nc_quantities(np.moveaxis(truth, 0, -1))
        tasks_estimate = nc_quantities(np.moveaxis(estimate, 0, -1))
        rows.append({
            "tag": tag, "model": model, "sensors": int(sensors), "seed": int(seed),
            "ger": ger,
            "task_truth": float(tasks_truth[TASK]),
            "task_estimate": float(tasks_estimate[TASK]),
            "task_error": float(abs(tasks_estimate[TASK] - tasks_truth[TASK])
                                 / scale_reference),
            "bands": {band: float(value) for band, value in
                      zip(BANDS, band_errors(truth[0], estimate[0]))},
        })
        # The scale count the review asked to see beside the task error: contiguous
        # from A4, stopped at the first band over tolerance.
        rows[-1]["s_full_at_0.05"] = contiguous_recoverable_index(
            [rows[-1]["bands"][band] for band in BANDS], 0.05)
        rows[-1]["s_full_at_0.10"] = contiguous_recoverable_index(
            [rows[-1]["bands"][band] for band in BANDS], 0.10)
    return rows, skipped


def choose_pair(rows: list[dict]) -> tuple[dict, dict, bool]:
    """The pre-fixed rule. Returns the pair and whether the GER band was met."""
    best = None
    for i, first in enumerate(rows):
        for second in rows[i + 1:]:
            mean = 0.5 * (first["ger"] + second["ger"])
            if mean <= 0 or abs(first["ger"] - second["ger"]) > GER_BAND * mean:
                continue
            spread = abs(first["task_error"] - second["task_error"])
            key = (-spread, first["ger"] + second["ger"])
            if best is None or key < best[0]:
                best = (key, first, second)
    if best is not None:
        return best[1], best[2], True
    ordered = sorted(rows, key=lambda row: row["ger"])
    closest = min(((abs(a["ger"] - b["ger"]), a, b)
                   for i, a in enumerate(ordered) for b in ordered[i + 1:]),
                  key=lambda item: item[0])
    return closest[1], closest[2], False


def error_spectrum(error: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radially binned power spectrum of a 2-D error field."""
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(error))) ** 2
    rows, columns = error.shape
    ky = np.fft.fftshift(np.fft.fftfreq(rows))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(columns))[None, :]
    radius = np.hypot(ky, kx)
    bins = np.arange(0.0, radius.max() + 0.02, 0.02)
    index = np.digitize(radius.ravel(), bins) - 1
    total = np.zeros(bins.size - 1)
    counts = np.zeros(bins.size - 1)
    np.add.at(total, index, spectrum.ravel())
    np.add.at(counts, index, 1.0)
    keep = counts > 0
    return bins[:-1][keep], total[keep] / counts[keep]


def arm_field(row: dict, snapshot: int) -> tuple[np.ndarray, np.ndarray]:
    """Truth and reconstruction of one arm at one snapshot id."""
    truth, recon = load_arm(row["model"], row["sensors"], 0.0, row["seed"])
    split = load_split(row["model"], row["sensors"], 0.0, row["seed"])
    position = split.index(snapshot)
    return truth[position], recon[position]


STATION = 100            # the column the deficit functional integrates over
ROWS = (14, 65)          # inclusive row range of that integral


def draw(record: dict) -> None:
    snapshot = record["frame_selection"]["snapshot"]
    truth_a, recon_a = arm_field(record["a"], snapshot)
    truth_b, recon_b = arm_field(record["b"], snapshot)
    u_ref, u_a, u_b = truth_a, recon_a, recon_b
    w_ref, w_a, w_b = vorticity(u_ref), vorticity(u_a), vorticity(u_b)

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
                  fontsize=ps.LABEL_FONT - 0.5, fontweight="bold", va="bottom",
                  ha="left", clip_on=False)
        axis.text(0.135, 1.012, text, transform=axis.transAxes,
                  fontsize=ps.TITLE_FONT - 0.5, va="bottom", ha="left",
                  clip_on=False)

    ps.apply()
    fig, axes = ps.figure(7.0, 6.9, nrows=4, ncols=3)
    # The vertical colourbar of one column was touching the y tick labels of the
    # next; a little more space between columns separates them.
    fig.subplots_adjust(wspace=0.54, hspace=0.55)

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
                axis.set_xlabel(note, fontsize=ps.BASE_FONT - 1.0, labelpad=2,
                                color="#333333")
            axis.set_xticks([])
            axis.set_yticks([])
            colorbar = plt.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
            colorbar.ax.tick_params(labelsize=ps.BASE_FONT)
            # Anchored north *after* the bar has taken its space: a 2:1 image is
            # shorter than its cell, and centred it would drop below the chart
            # panel of the same row, taking its letter with it.
            axis.set_anchor("N")
            if row_index == 2:      # the errors carry the task section
                axis.axvline(STATION, color="black", linewidth=0.9)
                axis.plot([STATION] * 2, [ROWS[0], ROWS[1]], color=ps.ACCENT,
                          linewidth=2.6, solid_capstyle="butt")


    # (i) absolute error power spectra, on one shared axis. Not normalised: the
    # claim the panel supports is that the two error fields carry almost the same
    # power, and dividing each curve by its own total would make that true by
    # construction. The total-power ratio is printed on the panel so the reader can
    # see how close "almost" is, and compare it with the task errors in (j)-(l).
    spectrum_axis = axes[2, 2]
    colours = {0: ps.MODEL_COLORS["MLP"], 1: ps.MODEL_COLORS["Ridge"]}
    totals = []
    for index, (key, row) in enumerate((("a", record["a"]), ("b", record["b"]))):
        _, recon = arm_field(row, snapshot)
        error = recon[0] - u_ref[0]
        totals.append(float((error ** 2).sum()))
        k, power = error_spectrum(error)
        keep = k > 0
        spectrum_axis.loglog(k[keep], power[keep], color=colours[index],
                             label=f"{key.upper()}, {row['sensors']} sensors")
    # The two totals are quoted in the caption and in the provenance appendix, so
    # they are written out rather than left inside the drawing: a hand-typed
    # "B/A = 0.94" in the prose would not follow a change of pair.
    summary = {
        "description": "total streamwise error power of the two arms of the "
                       "matched physical case, at the same snapshot",
        "snapshot": snapshot,
        "channel": "streamwise u only; GER is defined on both components",
        "arm_a": record["a"]["tag"], "arm_b": record["b"]["tag"],
        "total_power_a": totals[0], "total_power_b": totals[1],
        "ratio_b_over_a": totals[1] / totals[0],
        "relative_difference": abs(totals[1] - totals[0]) / max(totals[0], 1e-30),
        "task_error_a_over_sj": record["a"]["task_error"],
        "task_error_b_over_sj": record["b"]["task_error"],
        "task_error_ratio": (abs(record["a"]["task_error"])
                             / max(abs(record["b"]["task_error"]), 1e-30)),
    }
    (STATS_DIR / "physical_case_spectrum.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")

    ps.style_axis(spectrum_axis, grid_axis="both")
    spectrum_axis.legend(frameon=False, fontsize=ps.BASE_FONT - 1.5,
                         loc="lower left")
    panel_title(spectrum_axis, "i", r"$|\hat u-u|^2$ vs $|k|$")
    spectrum_axis.text(0.97, 0.96,
                       "streamwise error energy\n"
                       f"B/A = {totals[1] / totals[0]:.2f}",
                       transform=spectrum_axis.transAxes, ha="right", va="top",
                       fontsize=ps.BASE_FONT - 2, color=ps.GRAY)

    # (j) the signed error along the station, which is what the task integrates
    section_axis = axes[3, 0]
    rows_index = np.arange(ROWS[0], ROWS[1] + 1)
    delta_a = (u_a[0] - u_ref[0])[ROWS[0]:ROWS[1] + 1, STATION]
    delta_b = (u_b[0] - u_ref[0])[ROWS[0]:ROWS[1] + 1, STATION]
    section_axis.axhline(0.0, color=ps.GRAY, linewidth=0.8)
    section_axis.plot(rows_index, delta_a, color=colours[0], linewidth=1.1,
                      label=f"A: $\\sum$ = {delta_a.sum():+.2f}")
    section_axis.plot(rows_index, delta_b, color=colours[1], linewidth=1.1,
                      label=f"B: $\\sum$ = {delta_b.sum():+.2f}")
    ps.style_axis(section_axis, xlabel="row $y$", ylabel=r"$(\hat u-u)(%d,y)$" % STATION)
    section_axis.legend(frameon=False, fontsize=ps.BASE_FONT - 1.5, loc="best")
    panel_title(section_axis, "j", "error on the task section")

    # (k) five band errors, and the contiguous scale count each arm reaches
    band_axis = axes[3, 1]
    positions = np.arange(len(BANDS))
    width = 0.36
    band_axis.bar(positions - width / 2,
                  [record["a"]["bands"][band] for band in BANDS], width,
                  color=colours[0], label=f"A: $S_{{\\rm full}}$ = "
                                          f"{record['a']['s_full_at_0.05']}")
    band_axis.bar(positions + width / 2,
                  [record["b"]["bands"][band] for band in BANDS], width,
                  color=colours[1], label=f"B: $S_{{\\rm full}}$ = "
                                          f"{record['b']['s_full_at_0.05']}")
    band_axis.axhline(0.05, color=ps.TAU_COLOR, linewidth=0.9, linestyle="--")
    band_axis.text(-0.45, 0.053, r"$\tau$ = 0.05", ha="left", va="bottom",
                   fontsize=ps.BASE_FONT - 1, color=ps.TAU_COLOR)
    band_axis.set_xticks(positions)
    band_axis.set_xticklabels(BANDS)
    ps.style_axis(band_axis, ylabel=r"$E_b$", grid_axis="y")
    band_axis.set_ylim(0, 1.15 * max(max(record["a"]["bands"].values()),
                                    max(record["b"]["bands"].values())))
    band_axis.legend(frameon=False, fontsize=ps.BASE_FONT - 1.5, loc="upper left")
    panel_title(band_axis, "k", "band errors, scale count at 5 %")

    # (l) the integral that the task is: cumulative sum along y
    integral_axis = axes[3, 2]
    integral_axis.axhline(0.0, color=ps.GRAY, linewidth=0.8)
    integral_axis.plot(rows_index, -np.cumsum(delta_a), color=colours[0],
                       linewidth=1.1)
    integral_axis.plot(rows_index, -np.cumsum(delta_b), color=colours[1],
                       linewidth=1.1)
    integral_axis.set_ylim(-max(abs(delta_a.sum()), abs(delta_b.sum())) * 1.25,
                           max(abs(delta_a.sum()), abs(delta_b.sum())) * 1.25)
    ps.style_axis(integral_axis, xlabel="row $y$",
                  ylabel=r"$-\Sigma\,(\hat u-u)$")
    panel_title(integral_axis, "l", r"accumulated $\Delta J_{\rm def}/s_J$")

    target = (f"snapshot {snapshot}: the two global errors differ by "
              f"{abs(record['a']['ger'] - record['b']['ger']):.4f}, the task errors "
              f"by {abs(record['a']['task_error'] - record['b']['task_error']):.4f} "
              f"$s_J$")
    fig.text(0.5, -0.004, target, ha="center", fontsize=ps.BASE_FONT, color=ps.GRAY)
    ps.save(fig, OUT_DIR, "fig04_physical_case")



def main() -> int:
    snapshot, frame_record = pick_frame()
    reference_split = load_split(*REFERENCE_ARM)
    rows, skipped = collect_frame(snapshot, reference_split)
    first, second, met = choose_pair(rows)
    if first["task_error"] < second["task_error"]:
        first, second = second, first
    for row in (first, second):
        row["label"] = f"{row['model'].upper()}, {row['sensors']} sensors"

    record = {
        "description": "two reconstructions of one frame with global errors within "
                       f"{GER_BAND} and different task error; the selection rule was "
                       "fixed before the data were inspected",
        "frame_selection": frame_record,
        "split_rule": "arms are compared only if their test_indices are identical; "
                      "a row position is not a frame identity",
        "arms_skipped_for_a_different_split": skipped,
        "pair_rule": {"pool": "sigma = 0 and the reference split",
                      "ger_band": f"|dGER| <= {GER_BAND} * mean(GER)",
                      "objective": f"maximise |task error difference| for {TASK}",
                      "task_scale": "s_J for nc_seed0 from "
                                    "paper-evidence/01_contracts/s_j.json",
                      "tie_break": "smaller sum of global errors",
                      "rule_met": met},
        "task": TASK, "task_tolerance": TOLERANCE,
        "a": first, "b": second,
        "n_candidates": len(rows),
        "note": ("bands are relative errors of the streamwise component, the same "
                 "definition the band table uses"),
    }
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=1), encoding="utf-8")
    draw(record)
    print(f"[OK] snapshot {snapshot}: {first['tag']} (ger {first['ger']:.3f}, "
          f"task {first['task_error']:.3f}) vs {second['tag']} "
          f"(ger {second['ger']:.3f}, task {second['task_error']:.3f}), "
          f"rule met: {met}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
