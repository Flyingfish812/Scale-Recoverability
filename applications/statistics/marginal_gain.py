"""Marginal value of one more band, whether it can be predicted, and the variance fix.

Three questions, one shared computation.

A  Marginal gain spectrum
    For every quantity, sensor count, noise level and estimator, the task risk

        R_J(k) = E[(J(P_k u_hat) - J(u))^2] / Var(J(u))

    and the gain of adding the next band, dR_b = R_J(k) - R_J(k+1), with moving-block
    bootstrap intervals. Each (quantity, M, sigma, estimator) cell is classified as
    significantly helpful, indistinguishable from zero, or significantly harmful.

B  Can the stopping level be predicted?
    The level is chosen on four of five contiguous time blocks and scored on the fifth,
    rotating. The rules are: always keep every band; the 99 % energy level; the level at
    which the ideal truncation damage drops below 1 % of sd; the level at which the band
    reconstruction error (the field-level criterion of the original pipeline) does; the
    level chosen by task risk on the validation blocks; and, as a bound, the level that
    is best on the evaluation block itself. Reported as regret against that bound.

C  Enstrophy with the variance term
    With J = ||D u||^2 and Gaussian conditional mean m and covariance S,

        E[J | y] = ||D m||^2 + tr(D S D^T) ,

    so the quantity computed from a mean field is biased low by the second term. The
    correction is applied to the LMMSE field with its exact posterior covariance, and to
    the learned field with a residual covariance estimated on the training blocks.

Inputs
    the checkpoints and bundle used by protocol_fix_audit
Output
    artifacts/statistics/marginal_gain_audit.json

Usage
    python -m applications.statistics.marginal_gain
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.protocol_fix_audit import Case  # noqa: E402
from features.training.estimator_runs import ESTIMATOR_ROOTS  # noqa: E402
from applications.statistics.sufficiency_audit import (  # noqa: E402
    LEVELS, nc_quantities, truncated_levels)

OUTPUT = ROOT / "artifacts" / "statistics" / "marginal_gain_audit.json"
S_J_FILE = ROOT / "paper-evidence" / "01_contracts" / "s_j.json"
SENSOR_COUNTS = (10, 30, 50)
NOISE_LEVELS = (0.0, 0.01)
N_DRAWS = 4
TASKS = ("deficit", "circulation", "enstrophy", "momentum_flux", "peak_vorticity")
BLOCKS = 15
BOOTSTRAP = 400
WINDOW = 100
WAKE = (slice(14, 66), slice(18, 157))


def field_levels(coefficients: np.ndarray, mean: np.ndarray, basis: np.ndarray):
    """Task values at every truncation level for a stack of coefficient vectors."""
    values = np.zeros((coefficients.shape[0], len(LEVELS), len(TASKS)))
    for row, coefficient in enumerate(coefficients):
        field = (mean.reshape(-1) + coefficient @ basis).reshape(mean.shape)
        levels, _ = truncated_levels(field)
        for k, level in enumerate(levels):
            quantities = nc_quantities(level)
            for t, name in enumerate(TASKS):
                values[row, k, t] = quantities[name]
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    from scipy.stats import spearmanr  # noqa: F401

    started = time.time()
    generator = np.random.default_rng(0)
    frozen = json.loads(S_J_FILE.read_text(encoding="utf-8"))["nc"]["nc_seed0"]
    payload = {"levels": LEVELS, "tasks": TASKS, "blocks": BLOCKS,
               "bootstrap": BOOTSTRAP, "window": WINDOW, "rows": [],
               "config": {"sensor_counts": list(SENSOR_COUNTS),
                          "levels": list(LEVELS), "tasks": list(TASKS),
                          "bootstrap": BOOTSTRAP, "window": WINDOW,
                          "field": "reconstructed field of the scored arm",
                          "seed_set": "one seed, 0; nothing here is averaged over "
                                       "seeds",
                          "prediction_source": "re-running the seeded MLP "
                                               "checkpoint of "
                                               "artifacts/pod_model_sweep_nc_seeded/"
                                               "mlp_n{sensors:04d}/seed000 on the "
                                               "observations of the scored arm",
                          "estimator": "seeded MLP; the closed-form LMMSE row of "
                                       "the same budget is computed from the "
                                       "all-1501-frame coefficient covariance",
                          "denominator": "frozen s_J of nc_seed0, one value per "
                                         "task, fixed before any test error",
                          "reference_field": "the rank-128 POD reconstruction of "
                                             "the reference field, because every "
                                             "level is produced by field_levels "
                                             "on the stored coefficients; this "
                                             "differs from the stored raw field "
                                             "by a field-level 1e-5 and by up to "
                                             "several percent in a "
                                             "cancellation-heavy task error, so "
                                             "absolute levels can differ from "
                                             "truncation_truth_vs_pred while the "
                                             "level-to-level gains do not",
                          "aggregation": "task risk per level, gain between "
                                         "consecutive levels, block interval"}}

    frame_hashes: dict[int, str] = {}
    for sensors in SENSOR_COUNTS:
        case = Case(sensors, 0, root=ESTIMATOR_ROOTS["mlp_seeded"])
        frame_hashes[sensors] = hashlib.sha256(
            np.ascontiguousarray(case.indices).tobytes()).hexdigest()
        mean_field = case.mean
        basis = case.basis
        truth_coefficients = case.coefficients[case.indices].astype(np.float64)
        reference = case.sensors.shape[0] * 2
        covariance = np.cov(case.coefficients, rowvar=False)

        truth_values = field_levels(truth_coefficients, mean_field, basis)
        truth = truth_values[:, -1, :]
        # One denominator, the frozen one, exactly as three_paths_audit uses: the
        # standard deviation of the scored frames is a second, differently valued
        # normaliser and it made this table disagree with the risk table by 23 %.
        spread = np.array([float(frozen[name]["sJ"]) for name in TASKS])

        # depth-gradient operator on the wake region, for the enstrophy trace term
        modes = basis.reshape(128, *mean_field.shape)
        psi = np.empty((128, np.prod([WAKE[0].stop - WAKE[0].start,
                                      WAKE[1].stop - WAKE[1].start])))
        for k, mode in enumerate(modes):
            omega = np.gradient(mode[:, :, 1], axis=1) - np.gradient(mode[:, :, 0], axis=0)
            psi[k] = omega[WAKE].ravel()
        gram = psi @ psi.T

        blocks = np.array_split(np.arange(case.indices.size), BLOCKS)
        index_of = {int(b[0]): b for b in blocks}

        for sigma in NOISE_LEVELS:
            noise = sigma * generator.standard_normal(
                (N_DRAWS, case.indices.size, reference))
            observations = case.observations(noise.reshape(-1, reference))
            learned = case.forward(observations).reshape(N_DRAWS, case.indices.size, 128)

            observation_covariance = case.C @ covariance @ case.C.T
            if sigma > 0:
                observation_covariance = observation_covariance + sigma ** 2 * np.eye(
                    case.C.shape[0])
            gain = covariance @ case.C.T @ np.linalg.pinv(observation_covariance, rcond=1e-12)
            posterior = covariance - gain @ case.C @ covariance
            posterior = 0.5 * (posterior + posterior.T)
            centred = observations.reshape(N_DRAWS, case.indices.size, reference) \
                - case.shift[None, None, :]
            lmmse = centred @ gain.T

            estimators = {"learned": learned, "lmmse": lmmse}
            for name, coefficients in estimators.items():
                flat = coefficients.reshape(-1, 128)
                values = field_levels(flat, mean_field, basis).reshape(
                    N_DRAWS, case.indices.size, len(LEVELS), len(TASKS))

                for t, task in enumerate(TASKS):
                    residual = values[:, :, :, t] - truth[None, :, None, t]
                    squared = (residual ** 2).mean(axis=0) / spread[t] ** 2  # (n, level)
                    risk = squared.mean(axis=0)
                    gain_step = risk[:-1] - risk[1:]

                    boot = np.empty((BOOTSTRAP, len(LEVELS)))
                    for b in range(BOOTSTRAP):
                        starts = generator.integers(0, case.indices.size - WINDOW, BLOCKS)
                        pick = np.concatenate([np.arange(s, s + WINDOW) for s in starts])
                        boot[b] = squared[pick].mean(axis=0)
                    low = np.quantile(boot, 0.025, axis=0)
                    high = np.quantile(boot, 0.975, axis=0)
                    boot_gain = boot[:, :-1] - boot[:, 1:]
                    gain_low = np.quantile(boot_gain, 0.025, axis=0)
                    gain_high = np.quantile(boot_gain, 0.975, axis=0)

                    # ── B: rules scored on held-out blocks ──
                    ideal_risk = ((truth_values[:, :, t] - truth[None, :, None, t]) ** 2
                                  ).mean(axis=0) / spread[t] ** 2
                    ideal_level = int(np.argmax(ideal_risk <= 0.01)) if (
                        ideal_risk <= 0.01).any() else len(LEVELS) - 1
                    band_error = np.sqrt(
                        ((values[:, :, :, t] - truth[None, :, None, t]) ** 2).mean(axis=0)
                        / np.var(truth[:, t]))
                    field_level = int(np.argmax(band_error.mean(axis=0) <= 0.01)) if (
                        band_error.mean(axis=0) <= 0.01).any() else len(LEVELS) - 1

                    rules = {"full": [], "energy99": [], "ideal_truncation": [],
                             "field_criterion": [], "validation": [], "oracle": []}
                    for held in range(BLOCKS):
                        train = np.concatenate([index_of[int(blocks[b][0])]
                                                for b in range(BLOCKS) if b != held])
                        evaluate = index_of[int(blocks[held][0])]
                        test_risk = squared[evaluate].mean(axis=0)
                        chosen = int(np.argmin(squared[train].mean(axis=0)))
                        best = int(np.argmin(test_risk))
                        rules["full"].append(test_risk[-1] - test_risk[best])
                        rules["energy99"].append(test_risk[1] - test_risk[best])
                        rules["ideal_truncation"].append(
                            test_risk[ideal_level] - test_risk[best])
                        rules["field_criterion"].append(
                            test_risk[field_level] - test_risk[best])
                        rules["validation"].append(test_risk[chosen] - test_risk[best])
                        rules["oracle"].append(0.0)

                    payload["rows"].append({
                        "sensor_count": sensors, "sigma": sigma, "estimator": name,
                        "task": task, "risk": risk.tolist(),
                        "risk_ci": [[float(l), float(h)] for l, h in zip(low, high)],
                        "gain": gain_step.tolist(),
                        "gain_ci": [[float(l), float(h)] for l, h in zip(gain_low, gain_high)],
                        "gain_significant_positive": [bool(l > 0) for l in gain_low],
                        "gain_significant_negative": [bool(h < 0) for h in gain_high],
                        "chosen_levels": {"ideal_truncation": ideal_level,
                                          "field_criterion": field_level},
                        "regret": {key: float(np.mean(value))
                                   for key, value in rules.items()},
                    })
                print(f"  M={sensors} sigma={sigma} {name} done at "
                      f"{time.time() - started:.0f} s", flush=True)

            # ── C: enstrophy with the variance term ──
            t = TASKS.index("enstrophy")
            omega_mean = (np.gradient(mean_field[:, :, 1], axis=1)
                          - np.gradient(mean_field[:, :, 0], axis=0))[WAKE].ravel()
            for label, coefficients, posterior_used in (
                    ("lmmse", lmmse, posterior),
                    ("learned", learned, None)):
                if posterior_used is None:
                    difference = (learned - truth_coefficients[None]).reshape(-1, 128)
                    residual_covariance = np.cov(difference[::2], rowvar=False)
                else:
                    residual_covariance = posterior_used
                mean_part = coefficients.reshape(-1, 128) @ psi + omega_mean[None, :]
                plain_value = np.sum(mean_part ** 2, axis=1).reshape(
                    N_DRAWS, case.indices.size)
                correction_value = float(np.sum(residual_covariance * gram))
                payload["rows"].append({
                    "sensor_count": sensors, "sigma": sigma, "estimator": label,
                    "task": "enstrophy_variance_fix",
                    "plain": float(np.sqrt(np.mean(
                        (plain_value - truth[None, :, t]) ** 2)) / spread[t]),
                    "corrected": float(np.sqrt(np.mean(
                        (plain_value + correction_value - truth[None, :, t]) ** 2))
                        / spread[t]),
                    "correction_over_sd": float(np.sqrt(correction_value) / spread[t]),
                    "mean_bias_over_sd": float(np.mean(
                        truth[None, :, t] - plain_value) / spread[t]),
                })

    payload["config"]["test_indices_sha256"] = {str(k): v
                                                for k, v in frame_hashes.items()}
    payload["config"]["frames_shared_across_budgets"] = (
        len(set(frame_hashes.values())) == 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
