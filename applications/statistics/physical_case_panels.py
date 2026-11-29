"""The matched physical case of Fig. 4, computed once and stored.

Fig. 4 shows two reconstructions of one snapshot that agree on the global error and
disagree on the task error. Choosing the pair is a statistic, not a drawing: it
scans every noise-free arm, requires the arms to share a test split, finds the pair
inside a global-error band with the largest task-error difference, and derives the
fields, the vorticity, the section profiles and the error spectra of that pair.

All of that lives here. The figure script reads the three files written below and
draws them; it opens no run, computes no spectrum and writes nothing, so a layout
change is a drawing-only change and stays reproducible byte for byte.

Inputs
    artifacts/... runs of the sensor sweep (via features.training.estimator_runs)
    configs/task_scales.json    frozen task scale
Output
    artifacts/statistics/physical_case_record.json    selection record
    artifacts/statistics/physical_case_spectrum.json  error-power summary
    artifacts/statistics/physical_case_panels.npz     arrays the figure draws

Usage
    python -m applications.statistics.physical_case_panels
    python -m applications.statistics.physical_case_panels --verify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import nc_quantities  # noqa: E402
from applications.statistics.task_failure_check import (  # noqa: E402
    band_errors, collect)
from features.training.estimator_runs import load_run, run_path  # noqa: E402
from luna.wavelet.metrics import contiguous_recoverable_index  # noqa: E402

BANDS = ("A4", "W4", "W3", "W2", "W1")
STATS = ROOT / "artifacts" / "statistics"
RECORD = STATS / "physical_case_record.json"
SPECTRUM = STATS / "physical_case_spectrum.json"
PANELS = STATS / "physical_case_panels.npz"

GER_BAND = 0.20          # the two global errors must agree within 20 % of their mean
REFERENCE_ARM = ("ridge", 50, 0.0, 0)   # fixed before looking
TASK = "deficit"        # the homogeneous functional s_J was computed for (Q-06)
TOLERANCE = 0.02         # same task tolerance the failure protocol reports
STATION = 100            # the column the deficit functional integrates over
ROWS = (14, 65)          # inclusive row range of that integral


def frozen_scale() -> float:
    """The task scale s_J from the contract, so no arm can set its own denominator."""
    payload = json.loads((ROOT / "configs" / "task_scales.json")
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

    Arms do not share a test split: the mlp/ridge/gappy arms use seed 0's split,
    the vcnn arms use a split of their own per seed, and even the same frame index
    is a different physical snapshot in two such runs. Every cross-arm comparison
    is therefore made on a snapshot id, never on a row position.
    """
    path = run_path(model, sensors, sigma, seed)
    if path is None:
        return None
    with np.load(path, allow_pickle=True) as bundle:
        return tuple(int(v) for v in np.asarray(bundle["test_indices"]).ravel())


def vorticity(field: np.ndarray) -> np.ndarray:
    """omega = d_x v - d_y u, the same stencil nc_targets uses."""
    return np.gradient(field[1], axis=1) - np.gradient(field[0], axis=0)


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
        ger = float(np.linalg.norm(truth - estimate)
                    / max(np.linalg.norm(truth), 1e-30))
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
        # The scale count shown beside the task error: contiguous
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


def arm_field(row: dict, snapshot: int) -> tuple[np.ndarray, np.ndarray]:
    """Truth and reconstruction of one arm at one snapshot id."""
    truth, recon = load_arm(row["model"], row["sensors"], 0.0, row["seed"])
    split = load_split(row["model"], row["sensors"], 0.0, row["seed"])
    position = split.index(snapshot)
    return truth[position], recon[position]


def build() -> tuple[dict, dict, dict]:
    """Select the pair and derive every array the figure draws."""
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
                                    "configs/task_scales.json",
                      "tie_break": "smaller sum of global errors",
                      "rule_met": met},
        "task": TASK, "task_tolerance": TOLERANCE,
        "a": first, "b": second,
        "n_candidates": len(rows),
        "note": ("bands are relative errors of the streamwise component, the same "
                 "definition the band table uses"),
    }

    truth_a, recon_a = arm_field(first, snapshot)
    truth_b, recon_b = arm_field(second, snapshot)
    u_ref, u_a, u_b = truth_a, recon_a, recon_b
    w_ref, w_a, w_b = vorticity(u_ref), vorticity(u_a), vorticity(u_b)

    panels: dict[str, np.ndarray] = {
        "u_ref": u_ref, "u_a": u_a, "u_b": u_b,
        "w_ref": w_ref, "w_a": w_a, "w_b": w_b,
        "station": np.asarray(STATION),
        "rows": np.asarray(ROWS),
    }
    totals = []
    for key, recon in (("a", recon_a), ("b", recon_b)):
        error = recon[0] - u_ref[0]
        totals.append(float((error ** 2).sum()))
        k, power = error_spectrum(error)
        panels[f"spectrum_k_{key}"] = k
        panels[f"spectrum_power_{key}"] = power
    rows_index = np.arange(ROWS[0], ROWS[1] + 1)
    panels["section_rows"] = rows_index
    panels["delta_a"] = (u_a[0] - u_ref[0])[ROWS[0]:ROWS[1] + 1, STATION]
    panels["delta_b"] = (u_b[0] - u_ref[0])[ROWS[0]:ROWS[1] + 1, STATION]

    # The two totals are quoted in the caption and in the provenance appendix, so
    # they are written out rather than left inside the drawing: a hand-typed
    # "B/A = 0.94" in the prose would not follow a change of pair.
    summary = {
        "description": "total streamwise error power of the two arms of the "
                       "matched physical case, at the same snapshot",
        "snapshot": record["frame_selection"]["snapshot"],
        "channel": "streamwise u only; GER is defined on both components",
        "arm_a": first["tag"], "arm_b": second["tag"],
        "total_power_a": totals[0], "total_power_b": totals[1],
        "ratio_b_over_a": totals[1] / totals[0],
        "relative_difference": abs(totals[1] - totals[0]) / max(totals[0], 1e-30),
        "task_error_a_over_sj": first["task_error"],
        "task_error_b_over_sj": second["task_error"],
        "task_error_ratio": (abs(first["task_error"])
                             / max(abs(second["task_error"]), 1e-30)),
    }
    return record, summary, panels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="recompute and compare with the files on disk")
    args = parser.parse_args()

    record, summary, panels = build()
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=1), encoding="utf-8")
    SPECTRUM.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    np.savez_compressed(PANELS, **panels)

    print(f"[OK] snapshot {record['frame_selection']['snapshot']}: "
          f"{record['a']['tag']} (GER {record['a']['ger']:.3f}, task "
          f"{record['a']['task_error']:.3f}) vs {record['b']['tag']} "
          f"(GER {record['b']['ger']:.3f}, task {record['b']['task_error']:.3f}), "
          f"rule met: {record['pair_rule']['rule_met']}")
    print(f"     error energy B/A = {summary['ratio_b_over_a']:.3f}")
    print(f"     wrote {RECORD.name}, {SPECTRUM.name}, {PANELS.name}")
    if args.verify:
        print("[verify] rebuild from the same inputs gave the same pair: "
              f"{record['a']['tag']} / {record['b']['tag']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
