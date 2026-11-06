"""Where the task error comes from: the reduced space or the estimator?

The manuscript separates "what the reduced space can represent" from "what the
observations can recover", and shows the second half in terms of band errors of
the streamwise velocity. Those band errors do not by themselves say how much of
a *task* error belongs to each half, nor do they cover the transverse velocity
that the vorticity tasks actually use. This producer closes both gaps on the
records the paper already reports.

For every test snapshot the rank-128 projection of the truth onto the same basis,
``q_r = mean + Phi Phi^T (q - mean)``, splits the task error exactly::

    J(q_hat) - J(q) = [J(q_r) - J(q)]  +  [J(q_hat) - J(q_r)]
                       representation      estimation

The two parts carry opposite signs on many records, so their mean squared risks
do not add; the cross term is reported rather than assumed away. The same pass
reports band errors of the transverse component and of the two-component state,
which is what the vorticity tasks see, alongside the streamwise numbers the paper
already quotes.

Inputs
    data/cylinder2d_q1.npy, artifacts/pod_bases/cylinder2d_q1/pod_base_bundle.npz
    artifacts/{pod_model_sweep_nc_seeded,ridge_closed_form_sweep_nc,
    gappy_closed_form_sweep_nc}/... test_raw.npz
    paper-evidence/01_contracts/s_j.json
Output
    artifacts/statistics/representation_task_error.json

Usage
    python -m applications.statistics.representation_task_error
"""

from __future__ import annotations

import argparse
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
from features.training.estimator_runs import load_run  # noqa: E402
from luna.core.constants import BANDS_CF  # noqa: E402
from luna.wavelet.transform import decompose_field_2d  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "representation_task_error.json"
BUNDLE = ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz"
SCALES = ROOT / "paper-evidence" / "01_contracts" / "s_j.json"

TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
TAU = 0.05

#: The arms whose task risks the main text reports, at the two ends of the
#: budget grid plus the two closed-form references.
ARMS = (
    ("mlp", 20, "artifacts/pod_model_sweep_nc_seeded/mlp_n{arm:04d}/seed000"
               "/tests/s0000/test_raw.npz"),
    ("mlp", 50, "artifacts/pod_model_sweep_nc_seeded/mlp_n{arm:04d}/seed000"
               "/tests/s0000/test_raw.npz"),
    ("ridge", 20, "artifacts/ridge_closed_form_sweep_nc/ridge_n{arm:04d}"
                 "/seed000/tests/s0000/test_raw.npz"),
    ("gappy", 50, "artifacts/gappy_closed_form_sweep_nc/gappy_n{arm:04d}"
                 "/seed000/tests/s0000/test_raw.npz"),
)


def band_errors(field: np.ndarray, reference: np.ndarray) -> dict[str, dict]:
    """Relative band errors of one component, the other, and both together.

    ``E_b = ||P_b (field - reference)|| / ||P_b reference||`` per component, plus
    the two-component version whose numerator and denominator are the sums of
    squares over channels. The wake tasks act on u, on the curl, and on the curl
    squared, so a streamwise-only band budget does not describe all of them.
    """
    out: dict[str, dict] = {"u": {}, "v": {}, "both": {}}
    for channel, name in enumerate(("u", "v")):
        parts = decompose_field_2d(np.ascontiguousarray(
            np.asarray(field[:, :, channel], dtype=np.float64)))
        ref = decompose_field_2d(np.ascontiguousarray(
            np.asarray(reference[:, :, channel], dtype=np.float64)))
        for band in BANDS_CF:
            numerator = np.sum((parts[band] - ref[band]) ** 2)
            denominator = np.sum(ref[band] ** 2)
            out[name][band] = float(np.sqrt(numerator / denominator))
            out["both"][band] = out["both"].get(band, 0.0) + float(numerator)
    total = {}
    for band in BANDS_CF:
        denominator = 0.0
        for channel in range(2):
            ref = decompose_field_2d(np.ascontiguousarray(
                np.asarray(reference[:, :, channel], dtype=np.float64)))
            denominator += float(np.sum(ref[band] ** 2))
        total[band] = float(np.sqrt(out["both"][band] / denominator))
    out["both"] = total
    return out


def within_tolerance(errors: dict[str, float], tau: float = TAU) -> int:
    count = 0
    for band in BANDS_CF:
        if errors[band] <= tau:
            count += 1
        else:
            break
    return count


def arm_reading(name: str, sensor_count: int, pattern: str, scales: dict,
                mean: np.ndarray, basis: np.ndarray,
                coefficients: np.ndarray) -> dict:
    path = ROOT / pattern.format(arm=sensor_count)
    target, recon = load_run(path)
    with np.load(path) as data:
        indices = np.asarray(data["test_indices"], dtype=np.int64)

    rows = []
    for position, index in enumerate(indices):
        truth = np.moveaxis(np.asarray(target[position], dtype=np.float64), 0, -1)
        estimate = np.moveaxis(np.asarray(recon[position], dtype=np.float64),
                               0, -1)
        projection = (mean.reshape(-1)[None, :]
                      + coefficients[index][None, :] @ basis).reshape(mean.shape)
        j_truth = nc_quantities(truth)
        j_projection = nc_quantities(projection)
        j_estimate = nc_quantities(estimate)
        row = {"index": int(index)}
        for task in TASKS:
            representation = (j_projection[task] - j_truth[task]) / scales[task]
            estimation = (j_estimate[task] - j_projection[task]) / scales[task]
            row[task] = (representation, estimation)
        projection_bands = band_errors(projection, truth)
        estimate_bands = band_errors(estimate, truth)
        row["projection_bands"] = projection_bands
        row["estimate_bands"] = estimate_bands
        rows.append(row)

    summary = {}
    for task in TASKS:
        representation = np.asarray([row[task][0] for row in rows])
        estimation = np.asarray([row[task][1] for row in rows])
        total = representation + estimation
        summary[task] = {
            "mean_abs_representation": float(np.mean(np.abs(representation))),
            "mean_abs_estimation": float(np.mean(np.abs(estimation))),
            "mean_abs_total": float(np.mean(np.abs(total))),
            "rms_representation": float(np.sqrt(np.mean(representation ** 2))),
            "rms_estimation": float(np.sqrt(np.mean(estimation ** 2))),
            "rms_total": float(np.sqrt(np.mean(total ** 2))),
            "risk_representation": float(np.mean(representation ** 2)),
            "risk_estimation": float(np.mean(estimation ** 2)),
            "risk_cross": float(2 * np.mean(representation * estimation)),
            "risk_total": float(np.mean(total ** 2)),
            "representation_share_of_risk": float(
                np.mean(representation ** 2) / max(np.mean(total ** 2), 1e-30)),
            "fraction_same_sign": float(np.mean(np.sign(representation)
                                                == np.sign(estimation))),
        }

    def band_summary(key: str) -> dict:
        entry = {}
        for component in ("u", "v", "both"):
            means = {band: float(np.mean([row[key][component][band]
                                          for row in rows]))
                     for band in BANDS_CF}
            entry[component] = {
                "band_errors": means,
                "mean_consecutive_within_tau": float(np.mean(
                    [within_tolerance(row[key][component]) for row in rows])),
            }
        return entry

    return {
        "arm": name, "sensor_count": int(sensor_count),
        "n_records": len(rows), "source": str(path.relative_to(ROOT)),
        "tasks": summary,
        "projection_bands": band_summary("projection_bands"),
        "estimate_bands": band_summary("estimate_bands"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    started = time.time()
    frozen = json.loads(SCALES.read_text(encoding="utf-8"))["nc"]["nc_seed0"]
    scales = {task: float(entry["sJ"]) for task, entry in frozen.items()}
    with np.load(BUNDLE) as data:
        mean = np.asarray(data["mean_field"], dtype=np.float64)
        basis = np.asarray(data["pod_basis"], dtype=np.float64).reshape(
            data["pod_basis"].shape[0], -1)
        coefficients = np.asarray(data["coefficients"], dtype=np.float64)

    arms = [arm_reading(name, m, pattern, scales, mean, basis, coefficients)
            for name, m, pattern in ARMS]
    payload = {
        "schema": "luna.representation_task_error.v1",
        "description": (
            "Exact split of each task error into the part produced by the "
            "rank-128 projection and the part produced by estimating the "
            "coefficients, with band errors of the transverse component and of "
            "the two-component state next to the streamwise ones."),
        "rank": int(coefficients.shape[1]),
        "tolerance": TAU,
        "pod_bundle": str(BUNDLE.relative_to(ROOT)),
        "arms": arms,
        "runtime_s": round(time.time() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for arm in arms:
        print(f"{arm['arm']:6s} M={arm['sensor_count']:2d}")
        for task in TASKS:
            entry = arm["tasks"][task]
            print(f"   {task:14s} |rep| {entry['mean_abs_representation']:.4f}"
                  f"  |est| {entry['mean_abs_estimation']:.4f}"
                  f"  |tot| {entry['mean_abs_total']:.4f}"
                  f"  rep share of risk {entry['representation_share_of_risk']:.2f}")
        bands = arm["estimate_bands"]
        print("   bands u   " + " ".join(f"{b}={bands['u']['band_errors'][b]:.4f}"
                                         for b in BANDS_CF))
        print("   bands v   " + " ".join(f"{b}={bands['v']['band_errors'][b]:.4f}"
                                         for b in BANDS_CF))
        print("   bands u+v " + " ".join(f"{b}={bands['both']['band_errors'][b]:.4f}"
                                         for b in BANDS_CF))
        print(f"   consecutive bands within {TAU}: u "
              f"{bands['u']['mean_consecutive_within_tau']:.2f}, v "
              f"{bands['v']['mean_consecutive_within_tau']:.2f}, u+v "
              f"{bands['both']['mean_consecutive_within_tau']:.2f}")
    print(f"[OK] {args.output.relative_to(ROOT)} "
          f"({payload['runtime_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
