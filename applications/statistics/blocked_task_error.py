"""Task errors of the contiguous-holdout windows, split into the two halves.

The blocked-split table reports global error and recovered-band counts for three
held-out time windows and shows that both degrade once the basis is built from
the remaining snapshots. It does not report what happens to a *task*, and the
whole point of the paper is that a task can survive a larger field error or
collapse under a smaller one. This producer adds that reading on the runs the
supplementary material already prints.

For each window the same exact split is applied as in the random-protocol
producer::

    J(q_hat) - J(q) = [J(q_r) - J(q)] + [J(q_hat) - J(q_r)]
                       representation     estimation

with ``q_r`` the rank-128 projection onto the window's own blocked basis. A
window where the first term grows is a window the training-period reduced space
covers badly; a window where only the second term grows is one the basis covers
and the estimator does not.

Inputs
    data/cylinder2d_q1.npy
    results/20260930_blocked_canonical/p*/pod_bases/cylinder2d_q1/blocked_p*.npz
    results/20260930_blocked_canonical/p*/pod_model_sweep_nc/mlp_n0020/seed*/...
    applications/pipelines/03_train_estimators.py (the blocked split definition)
    paper-evidence/01_contracts/s_j.json
Output
    artifacts/statistics/blocked_task_error.json

Usage
    python -m applications.statistics.blocked_task_error
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import nc_quantities  # noqa: E402
from applications.statistics.blocked_holdout import (  # noqa: E402
    load_bundle,
)
from features.training.estimator_runs import load_run  # noqa: E402
from luna.core.constants import BANDS_CF  # noqa: E402
from luna.wavelet.transform import decompose_field_2d  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "blocked_task_error.json"
BLOCKED_ROOT = ROOT / "results" / "20261101_blocked_seeded"
SCALES = ROOT / "paper-evidence" / "01_contracts" / "s_j.json"
DATA = ROOT / "data" / "cylinder2d_q1.npy"

TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
SENSOR_COUNT = 20
SIGMA = 0.0
TAU = 0.05


def training_pipeline():
    path = ROOT / "applications" / "pipelines" / "03_train_estimators.py"
    spec = importlib.util.spec_from_file_location("_train_estimators", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


PIPELINE = training_pipeline()


def projection_fields(mean: np.ndarray, basis: np.ndarray,
                      coefficients: np.ndarray, rows: np.ndarray) -> np.ndarray:
    field = mean.reshape(-1)[None, :] + coefficients[rows] @ basis
    return field.reshape((-1,) + mean.shape)


def band_errors(field: np.ndarray, reference: np.ndarray) -> dict[str, dict]:
    out: dict[str, dict] = {"u": {}, "v": {}, "both": {}}
    for channel, name in enumerate(("u", "v")):
        parts = decompose_field_2d(np.ascontiguousarray(
            np.asarray(field[:, :, channel], dtype=np.float64)))
        ref = decompose_field_2d(np.ascontiguousarray(
            np.asarray(reference[:, :, channel], dtype=np.float64)))
        for band in BANDS_CF:
            numerator = float(np.sum((parts[band] - ref[band]) ** 2))
            denominator = float(np.sum(ref[band] ** 2))
            out[name][band] = float(np.sqrt(numerator / denominator))
            out["both"][band] = out["both"].get(band, 0.0) + numerator
    totals = {}
    for band in BANDS_CF:
        denominator = 0.0
        for channel in range(2):
            ref = decompose_field_2d(np.ascontiguousarray(
                np.asarray(reference[:, :, channel], dtype=np.float64)))
            denominator += float(np.sum(ref[band] ** 2))
        totals[band] = float(np.sqrt(out["both"][band] / denominator))
    out["both"] = totals
    return out


def window_reading(tag: str, rows: np.ndarray, sequence, scales: dict) -> dict:
    bundle = (BLOCKED_ROOT / tag / "pod_bases" / "cylinder2d_q1"
              / f"blocked_{tag}.npz")
    mean, basis, coefficients = load_bundle(bundle)
    projection = projection_fields(mean, basis, coefficients, rows)
    truth = np.asarray(sequence[rows], dtype=np.float64)

    run_paths = sorted((BLOCKED_ROOT / tag / "pod_model_sweep_nc"
                        / f"mlp_n{SENSOR_COUNT:04d}").glob(
                            f"seed*/tests/s{SIGMA * 100:04.0f}/test_raw.npz"))
    estimates = []
    for path in run_paths:
        _, recon = load_run(path)
        estimates.append(np.transpose(np.asarray(recon, dtype=np.float64),
                                      (0, 2, 3, 1)))

    rows_out = []
    for position in range(len(truth)):
        j_truth = nc_quantities(truth[position])
        j_projection = nc_quantities(projection[position])
        entry = {}
        for task in TASKS:
            representation = (j_projection[task] - j_truth[task]) / scales[task]
            estimation_values = [
                (nc_quantities(estimate[position])[task]
                 - j_projection[task]) / scales[task]
                for estimate in estimates]
            entry[task] = (representation, float(np.mean(estimation_values)),
                           float(estimation_values[0]))
        entry["projection_bands"] = band_errors(projection[position],
                                                truth[position])
        entry["estimate_bands"] = band_errors(
            np.mean(estimates, axis=0)[position], truth[position])
        rows_out.append(entry)

    summary = {}
    for task in TASKS:
        representation = np.asarray([row[task][0] for row in rows_out])
        estimation = np.asarray([row[task][1] for row in rows_out])
        single_seed = np.asarray([row[task][2] for row in rows_out])
        total = representation + estimation
        total_seed0 = representation + single_seed
        summary[task] = {
            "mean_abs_representation": float(np.mean(np.abs(representation))),
            "mean_abs_estimation": float(np.mean(np.abs(estimation))),
            "mean_abs_estimation_seed0": float(np.mean(np.abs(single_seed))),
            "mean_abs_total": float(np.mean(np.abs(total))),
            "mean_abs_total_seed0": float(np.mean(np.abs(total_seed0))),
            "representation_share_of_risk": float(
                np.mean(representation ** 2) / max(np.mean(total ** 2), 1e-30)),
        }

    def band_summary(key: str, component: str) -> dict:
        means = {band: float(np.mean([row[key][component][band]
                                      for row in rows_out]))
                 for band in BANDS_CF}
        return means

    return {
        "window": tag,
        "inner_test_frames": [int(rows.min()), int(rows.max())],
        "n_snapshots": int(len(rows)),
        "n_mlp_seeds": len(run_paths),
        "mlp_seed_directories": [path.parents[2].name for path in run_paths],
        "normalisation": "the frozen s_J of paper-evidence/01_contracts/s_j.json, "
                         "the same scale used by the random-split tables",
        "pod_bundle": str(bundle.relative_to(ROOT)),
        "tasks": summary,
        "projection_bands_u": band_summary("projection_bands", "u"),
        "projection_bands_v": band_summary("projection_bands", "v"),
        "estimate_bands_u": band_summary("estimate_bands", "u"),
        "estimate_bands_v": band_summary("estimate_bands", "v"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    started = time.time()
    frozen = json.loads(SCALES.read_text(encoding="utf-8"))["nc"]["nc_seed0"]
    scales = {task: float(entry["sJ"]) for task, entry in frozen.items()}
    sequence = np.load(str(DATA), mmap_mode="r")
    n_total = int(sequence.shape[0])

    windows = []
    for placement in sorted(PIPELINE.BLOCKED_PLACEMENTS):
        tag = f"p{placement}"
        split = PIPELINE.blocked_split(placement, n_total)
        rows = np.asarray(split["test_inner"], dtype=np.int64)
        windows.append(window_reading(tag, rows, sequence, scales))

    payload = {
        "schema": "luna.blocked_task_error.v1",
        "description": (
            "Task errors of the contiguous-holdout windows, split into the "
            "projection part and the estimation part, with streamwise and "
            "transverse band errors."),
        "sensor_count": SENSOR_COUNT,
        "noise_sigma": SIGMA,
        "tolerance": TAU,
        "windows": windows,
        "runtime_s": round(time.time() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for window in windows:
        print(f"{window['window']} frames {window['inner_test_frames']} "
              f"({window['n_snapshots']} snapshots, "
              f"{window['n_mlp_seeds']} seeds)")
        for task in TASKS:
            entry = window["tasks"][task]
            print(f"   {task:14s} |rep| {entry['mean_abs_representation']:.4f}"
                  f"  |est| {entry['mean_abs_estimation']:.4f}"
                  f"  |tot| {entry['mean_abs_total']:.4f}")
        print("   est bands u " + " ".join(
            f"{b}={window['estimate_bands_u'][b]:.4f}" for b in BANDS_CF))
        print("   est bands v " + " ".join(
            f"{b}={window['estimate_bands_v'][b]:.4f}" for b in BANDS_CF))
    print(f"[OK] {args.output.relative_to(ROOT)} "
          f"({payload['runtime_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
