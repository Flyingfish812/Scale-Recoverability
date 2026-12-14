"""Why does one added band help one task and hurt another?"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "4")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_check import LEVELS, nc_quantities  # noqa: E402
from features.metrics.truncation import cumulative_bands  # noqa: E402
from features.training.estimator_runs import load_run, run_path, snapshot_indices  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "marginal_gain_mechanism.json"
TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
LINEAR = ("deficit", "circulation")
BLOCK = 62
BOOTSTRAP = 2000
SEED = 20260806
STEPS = tuple(f"{LEVELS[k]}->{LEVELS[k + 1]}" for k in range(len(LEVELS) - 1))


def quantities(field: np.ndarray) -> dict:
    return nc_quantities(np.asarray(field, dtype=np.float64))


def band_fields(field: np.ndarray) -> list[np.ndarray]:
    """P_b field for each of the five bands, coarsest first."""
    levels, _ = cumulative_bands(field)
    bands = []
    previous = np.zeros_like(levels[0])
    for level in levels:
        bands.append(level - previous)
        previous = level
    return bands


def bootstrap(series: np.ndarray, clusters: np.ndarray) -> dict:
    point = float(np.mean(series))
    unique = np.unique(clusters)
    if unique.size < 4:
        return {"mean": point, "low": None, "high": None}
    rng = np.random.default_rng(SEED)
    buckets = [series[clusters == block] for block in unique]
    draws = np.empty(BOOTSTRAP)
    for draw in range(BOOTSTRAP):
        pick = rng.integers(0, unique.size, unique.size)
        draws[draw] = np.mean(np.concatenate([buckets[p] for p in pick]))
    return {"mean": point, "low": float(np.quantile(draws, 0.025)),
            "high": float(np.quantile(draws, 0.975))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlp")
    parser.add_argument("--sensors", type=int, default=50)
    parser.add_argument("--sigma", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    started = time.time()
    path = run_path(args.model, args.sensors, args.sigma, args.seed)
    if path is None:
        raise SystemExit(f"no run for {args.model} M={args.sensors} sigma={args.sigma}")
    target, recon = load_run(path)
    frames = snapshot_indices(path)
    clusters = frames // BLOCK
    frozen = json.loads((ROOT / "configs" / "task_scales.json").read_text(encoding="utf-8"))
    scales = {name: float((frozen["nc"][f"nc_seed{args.seed}"].get(name) or {}).get("sJ") or 0.0)
              for name in TASKS}

    n_frames = target.shape[0]
    n_levels = len(LEVELS)
    n_steps = n_levels - 1
    ref_err = np.zeros((n_frames, n_levels, len(TASKS)))
    rec_err = np.zeros_like(ref_err)
    increment = np.zeros((n_frames, n_steps, len(TASKS)))
    estimate_value = np.zeros((n_frames, n_levels, len(TASKS)))
    truth_part = np.zeros((n_frames, n_steps, len(TASKS)))
    error_part = np.zeros((n_frames, n_steps, len(TASKS)))

    for frame in range(n_frames):
        truth = np.moveaxis(np.asarray(target[frame], dtype=np.float64), 0, -1)
        estimate = np.moveaxis(np.asarray(recon[frame], dtype=np.float64), 0, -1)
        difference = estimate - truth
        full_truth = quantities(truth)
        truth_levels, _ = cumulative_bands(truth)
        estimate_levels, _ = cumulative_bands(estimate)
        truth_bands = band_fields(truth)
        error_bands = band_fields(difference)
        for k in range(n_levels):
            truth_values = quantities(truth_levels[k])
            estimate_values = quantities(estimate_levels[k])
            for index, name in enumerate(TASKS):
                estimate_value[frame, k, index] = estimate_values[name]
                ref_err[frame, k, index] = truth_values[name] - full_truth[name]
                rec_err[frame, k, index] = estimate_values[name] - full_truth[name]
        for step in range(n_steps):
            band_truth = quantities(truth_bands[step + 1])
            band_error = quantities(error_bands[step + 1])
            for index, name in enumerate(TASKS):
                increment[frame, step, index] = (estimate_value[frame, step + 1, index]
                                                 - estimate_value[frame, step, index])
                if name in LINEAR:
                    truth_part[frame, step, index] = band_truth[name]
                    error_part[frame, step, index] = band_error[name]

    tasks = {}
    for index, name in enumerate(TASKS):
        scale = scales[name]
        if not scale:
            continue
        entry = {"s_J": scale, "levels": {}, "steps": {}}
        for k in range(n_levels):
            entry["levels"][LEVELS[k]] = {
                "R_ref": float(np.mean(ref_err[:, k, index] ** 2) / scale ** 2),
                "R_rec": float(np.mean(rec_err[:, k, index] ** 2) / scale ** 2),
                "D_J": float(np.mean((rec_err[:, k, index] - ref_err[:, k, index]) ** 2
                                     + 2 * ref_err[:, k, index]
                                     * (rec_err[:, k, index] - ref_err[:, k, index]))
                             / scale ** 2),
                "identity_residual_DJ": float(
                    np.mean(rec_err[:, k, index] ** 2 - ref_err[:, k, index] ** 2) / scale ** 2
                    - np.mean((rec_err[:, k, index] - ref_err[:, k, index]) ** 2
                              + 2 * ref_err[:, k, index]
                              * (rec_err[:, k, index] - ref_err[:, k, index])) / scale ** 2),
            }
        for step in range(n_steps):
            r = rec_err[:, step, index]
            d = increment[:, step, index]
            g_series = (r ** 2 - rec_err[:, step + 1, index] ** 2) / scale ** 2
            c_series = -2.0 * r * d / scale ** 2
            q_series = d ** 2 / scale ** 2
            row = {
                "G": bootstrap(g_series, clusters),
                "C": bootstrap(c_series, clusters),
                "Q": bootstrap(q_series, clusters),
                "mean_G": float(np.mean(g_series)),
                "mean_C": float(np.mean(c_series)),
                "mean_Q": float(np.mean(q_series)),
                "identity_residual": float(np.mean(g_series) - np.mean(c_series)
                                           + np.mean(q_series)),
                "mean_r": float(np.mean(r)),
                "mean_d": float(np.mean(d)),
                "rms_d": float(np.sqrt(np.mean(d ** 2))),
            }
            if name in LINEAR:
                a = truth_part[:, step, index]
                c = error_part[:, step, index]
                row["linear"] = {
                    "identity_residual_d_minus_a_minus_c": float(
                        np.max(np.abs(d - a - c))),
                    "C_truth": float(np.mean(-2.0 * r * a) / scale ** 2),
                    "C_error": float(np.mean(-2.0 * r * c) / scale ** 2),
                    "Q_truth": float(np.mean(a ** 2) / scale ** 2),
                    "Q_error": float(np.mean(c ** 2) / scale ** 2),
                    "Q_cross": float(np.mean(2.0 * a * c) / scale ** 2),
                    "rms_a": float(np.sqrt(np.mean(a ** 2))),
                    "rms_c": float(np.sqrt(np.mean(c ** 2))),
                    "corr_r_a": float(np.corrcoef(r, a)[0, 1]),
                    "corr_r_c": float(np.corrcoef(r, c)[0, 1]),
                }
            entry["steps"][STEPS[step]] = row
        tasks[name] = entry

    payload = {
        "description": "C/Q/G balance of the per-band marginal task gain, with the "
                       "linear truth/error split of the added band contribution",
        "config": {"run": str(path.relative_to(ROOT)), "model": args.model,
                   "sensor_count": args.sensors, "noise_sigma": args.sigma,
                   "seed": args.seed, "levels": list(LEVELS), "tasks": list(TASKS),
                   "denominator": f"frozen s_J of nc_seed{args.seed}",
                   "identity": "G = C - Q with G = R_rec(k)-R_rec(k+1), "
                               "C = -2E[r_k d]/sJ^2, Q = E[d^2]/sJ^2",
                   "interval": f"physical blocks floor(frame/{BLOCK}), "
                               f"{BOOTSTRAP} draws, seed {SEED}",
                   "frames": int(n_frames)},
        "tasks": tasks,
        "runtime_s": 0.0,
    }
    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    print("== per-band balance (velocity deficit)")
    for step in STEPS:
        row = tasks["deficit"]["steps"][step]
        print(f"  {step:<18s} G {row['mean_G']:+.3e}  C {row['mean_C']:+.3e}  "
              f"Q {row['mean_Q']:+.3e}  residual {row['identity_residual']:+.1e}")
    print(f"[OK] wrote {args.output} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
