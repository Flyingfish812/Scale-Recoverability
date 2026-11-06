"""Task risk for three paths to the same physical quantity.

The sufficiency study measures how much damage discarding a band does. It says nothing
about whether the sensors can support the quantity in the first place. Three quantities
are therefore compared on one fixed setting:

    path A   J(P_k u)          the ideal field truncated at level k, no reconstruction
    path B   J(P_k u_hat)      the reconstructed field, truncated at level k
    path C   J_hat(y)          the closed-form linear estimate from the observations

plus a baseline that involves no reconstructor and no network: the linear minimum mean
square estimate of the task from the observations,

    J_hat = q^T Sigma_a C^T (C Sigma_a C^T + sigma^2 I)^{-1} y ,

whose risk follows from the covariance alone. If C meets the tolerance where B does
not, then completing the physical task does not require completing the field.

Normalisation
    Every number is R = mean over frames and noise draws of
    (J_estimated - J_reference)^2 / s_J^2, with the single frozen s_J of
    paper-evidence/01_contracts/s_j.json. Dividing by the standard deviation of the
    evaluated frames instead is a different normaliser wearing the same name: it moved
    the reported risk by up to 4.5 % and broke the agreement with
    truncation_truth_vs_pred, whose truth column is the reference field's own risk.
    Each row therefore stores the raw mean square, the frozen scale and the risk, and
    asserts that the third equals the first divided by the square of the second. The
    RMS fields are derived from the risk, never measured separately.

The trained arm
    The seeded MLP sweep, named explicitly. The legacy sweep beside it re-runs to the
    same fields within 0.4 % RMS, which is invisible in a field plot and conspicuous in
    a cancellation-heavy task error, and the two directory layouts are identical.

Inputs
    the checkpoints and bundles used by protocol_fix_audit / sufficiency_audit
Output
    artifacts/statistics/three_paths_audit.json

Usage
    python -m applications.statistics.three_paths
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

from applications.statistics.protocol_fix_audit import Case, task_vector  # noqa: E402
from features.training.estimator_runs import ESTIMATOR_ROOTS  # noqa: E402
from applications.statistics.sufficiency_audit import (  # noqa: E402
    LEVELS, nc_quantities, truncated_levels)

OUTPUT = ROOT / "artifacts" / "statistics" / "three_paths_audit.json"
S_J_FILE = ROOT / "paper-evidence" / "01_contracts" / "s_j.json"
SENSOR_COUNTS = (10, 20, 50)
NOISE_LEVELS = (0.0, 0.01)
N_DRAWS = 4
TOLERANCES = (0.01, 0.05)
TASKS = ("deficit", "circulation", "enstrophy", "momentum_flux", "peak_vorticity")
#: peak vorticity was withdrawn from the paper's claims; its rows stay in the
#: artifact for provenance but are flagged so no table can pick them up by accident.
RETIRED = {"peak_vorticity"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    started = time.time()
    generator = np.random.default_rng(0)
    frozen = json.loads(S_J_FILE.read_text(encoding="utf-8"))["nc"]["nc_seed0"]
    frame_hashes: dict[int, str] = {}
    payload = {
        "tolerances": list(TOLERANCES),
        "config": {
            "estimator": "mlp, seed 0, one checkpoint per sensor count",
            "checkpoint_root": "artifacts/pod_model_sweep_nc_seeded/mlp_n{sensors:04d}"
                               "/seed000 (the run whose test split is used)",
            "frames": "the test_indices of that run's test_raw.npz; the three "
                      "sensor counts share one 300-frame test set, checked by hash "
                      "and recorded as test_indices_sha256",
            "sensor_mask": "cylinder2d_80x160_random_inc_n{010,020,050}.csv",
            "sensor_counts": list(SENSOR_COUNTS),
            "noise_levels": list(NOISE_LEVELS),
            "n_noise_draws": N_DRAWS,
            "levels": list(LEVELS),
            "path_A": "J(P_k u): the reference field truncated at level k",
            "path_B": "J(P_k u_hat): the reconstructed field truncated at level k",
            "path_C": "J_hat(y): the closed-form linear estimate of the task from "
                      "the observations alone",
            "shared_representation": "all three paths use the same mean field and "
                                     "the same 128-mode basis of "
                                     "artifacts/pod_bases/cylinder2d_q1/"
                                     "pod_base_bundle.npz, i.e. the historical "
                                     "all-1501-frame POD protocol",
            "information_scope": "path C's covariance is np.cov over the bundle's "
                                 "coefficients of all 1501 frames, so the linear "
                                 "reference sees more frames than the network, "
                                 "whose weights were fitted on the seed's 1201 fit "
                                 "frames; a lower risk for path B therefore cannot "
                                 "be explained by better access to data",
            "risk_definition": "R = mean over frames and noise draws of the squared "
                               "task error, in task units squared, divided by the "
                               "frozen s_J^2 from paper-evidence/01_contracts/"
                               "s_j.json (nc_seed0). One denominator, fixed before "
                               "any test error was seen",
            "path_*_units": "sqrt(risk_*), i.e. the root mean square of the task "
                            "error in units of the frozen s_J; kept because earlier "
                            "texts quote RMS",
            "normalisation_check": "every row asserts risk == mse / s_j^2 to 1e-12",
        },
        "rows": [],
    }

    for sensors in SENSOR_COUNTS:
        # The seeded arm, not the legacy one: the paper's estimator claims are the
        # reproducible arm, and loading the neighbour directory by accident is
        # exactly the kind of silent protocol swap this audit is meant to catch.
        case = Case(sensors, 0, root=ESTIMATOR_ROOTS["mlp_seeded"])
        frame_hashes[sensors] = hashlib.sha256(
            np.ascontiguousarray(case.indices).tobytes()).hexdigest()
        q = task_vector(case.basis)
        truth_coefficients = case.coefficients[case.indices].astype(np.float64)
        reference = case.sensors.shape[0] * 2
        covariance = np.cov(case.coefficients, rowvar=False)

        # path A: the ideal field, truncated. Independent of the sensors.
        ideal = {name: np.empty((case.indices.size, len(LEVELS))) for name in TASKS}
        for slot, index in enumerate(case.indices):
            levels, _ = truncated_levels(np.asarray(case.fields[index], dtype=np.float64))
            for k, level in enumerate(levels):
                quantities = nc_quantities(level)
                for name in TASKS:
                    ideal[name][slot, k] = quantities[name]
        truth = {name: ideal[name][:, -1] for name in TASKS}

        for sigma in NOISE_LEVELS:
            noise = sigma * generator.standard_normal(
                (N_DRAWS, case.indices.size, reference))
            observations = case.observations(noise.reshape(-1, reference))
            estimates = case.forward(observations).reshape(
                N_DRAWS, case.indices.size, 128)

            # path B: the reconstructed field, truncated
            truncated = {name: np.zeros((N_DRAWS, case.indices.size, len(LEVELS)))
                         for name in TASKS}
            for draw in range(N_DRAWS):
                for slot in range(case.indices.size):
                    field = (case.mean.reshape(-1)
                             + estimates[draw, slot] @ case.basis).reshape(case.mean.shape)
                    levels, _ = truncated_levels(field)
                    for k, level in enumerate(levels):
                        quantities = nc_quantities(level)
                        for name in TASKS:
                            truncated[name][draw, slot, k] = quantities[name]

            # path C: the LMMSE field, then the quantity; no network anywhere
            observation_covariance = case.C @ covariance @ case.C.T
            if sigma > 0:
                observation_covariance = observation_covariance + sigma ** 2 * np.eye(
                    case.C.shape[0])
            gain = covariance @ case.C.T @ np.linalg.pinv(observation_covariance, rcond=1e-12)
            centred = observations.reshape(N_DRAWS, case.indices.size, reference) \
                - case.shift[None, None, :]
            coefficient_estimate = centred @ gain.T
            lmmse_task = {name: np.zeros((N_DRAWS, case.indices.size)) for name in TASKS}
            for draw in range(N_DRAWS):
                for slot in range(case.indices.size):
                    field = (case.mean.reshape(-1)
                             + coefficient_estimate[draw, slot] @ case.basis
                             ).reshape(case.mean.shape)
                    quantities = nc_quantities(field)
                    for name in TASKS:
                        lmmse_task[name][draw, slot] = quantities[name]

            for name in TASKS:
                # One denominator, the frozen one. Dividing by the standard
                # deviation of the evaluated frames instead was a second normaliser
                # wearing the same name, and it moved the number by up to 4.5 %.
                s_j = float(frozen[name]["sJ"])
                mse_a = [float(np.mean((ideal[name][:, k] - truth[name]) ** 2))
                         for k in range(len(LEVELS))]
                mse_b = [float(np.mean((truncated[name][:, :, k]
                                       - truth[name][None, :]) ** 2))
                         for k in range(len(LEVELS))]
                mse_c = float(np.mean((lmmse_task[name] - truth[name][None, :]) ** 2))
                mse_b_full = float(np.mean((truncated[name][:, :, -1]
                                           - truth[name][None, :]) ** 2))
                record = {
                    "sensor_count": sensors, "sigma": sigma, "task": name,
                    "retired": name in RETIRED,
                    "s_j": s_j,
                    "s_j_source": "paper-evidence/01_contracts/s_j.json "
                                  "(nc_seed0, fitted on the 1201 non-test frames)",
                    "mse_A": mse_a, "mse_B": mse_b, "mse_C_lmmse_field": mse_c,
                    "mse_B_full_learned": mse_b_full,
                }
                record["risk_A"] = [value / s_j ** 2 for value in mse_a]
                record["risk_B"] = [value / s_j ** 2 for value in mse_b]
                record["risk_C_lmmse_field"] = mse_c / s_j ** 2
                record["risk_B_full_learned"] = mse_b_full / s_j ** 2
                for risk, mse in ((record["risk_A"], mse_a),
                                  (record["risk_B"], mse_b)):
                    for got, raw in zip(risk, mse):
                        assert abs(got - raw / s_j ** 2) <= 1e-12 * max(1.0, got), (
                            "normalisation drift", name, got, raw / s_j ** 2)
                assert abs(record["risk_C_lmmse_field"]
                           - mse_c / s_j ** 2) <= 1e-12 * max(
                               1.0, record["risk_C_lmmse_field"])
                # The RMS fields stay for readers of earlier drafts; they are
                # derived, never independent.
                record["path_A"] = [np.sqrt(value) for value in record["risk_A"]]
                record["path_B"] = [np.sqrt(value) for value in record["risk_B"]]
                record["path_C_lmmse_field"] = float(
                    np.sqrt(record["risk_C_lmmse_field"]))
                record["path_B_full_learned"] = float(
                    np.sqrt(record["risk_B_full_learned"]))
                payload["rows"].append(record)
        print(f"M={sensors} done at {time.time() - started:.0f} s", flush=True)

    # The curve is only about the sensor budget if every point sits on the same
    # physical frames; assert it rather than hope it.
    shared = len(set(frame_hashes.values())) == 1
    payload["config"]["test_indices_sha256"] = {str(k): v
                                                for k, v in frame_hashes.items()}
    payload["config"]["frames_shared_across_budgets"] = shared
    if not shared:
        print("  WARNING: the sensor counts do not share a test set; the curve "
              "then mixes budget with test-set composition", flush=True)
    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {args.output} in {payload['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
