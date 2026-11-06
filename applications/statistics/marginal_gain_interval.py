"""Paired moving-block intervals for the per-level change in task risk.

`marginal_gain_audit.json` stores a point estimate and an interval for each
step, but the two were produced by different estimators: on 5 of the 16
(task, step) cells of the M=50, sigma=0 arm the point estimate lies outside the
stored interval, always where the drop is small. This script removes that
inconsistency by computing the point estimate and the interval from the same
per-frame series:

    g_k^(f) = [ e_k^(f)^2 - e_{k+1}^(f)^2 ] / s_J^2 ,   e_k = J(P_{<=k} q) - J(q)

for the reference field, and the same expression with q replaced by the
reconstruction for the scored arm. The moving-block bootstrap is applied to the
per-frame series g_k^(f), so the reported mean is the statistic that was
resampled.

Output: artifacts/statistics/marginal_gain_interval.json
Usage:  LUNA_ROOT=/path/to/Luna python marginal_gain_interval.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("LUNA_ROOT", "/home/wyr/projects/Luna")).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import LEVELS, nc_quantities  # noqa: E402
from features.metrics.truncation import cumulative_bands  # noqa: E402
from features.statistics.block_bootstrap import block_bootstrap_ci  # noqa: E402
from features.training.estimator_runs import load_run, run_path  # noqa: E402

TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
BLOCK = 62
BOOTSTRAP = 2000
SEED = 20260806
STEP_LABELS = tuple(f"{LEVELS[k]}->{LEVELS[k + 1]}" for k in range(len(LEVELS) - 1))


def task_curve(field: np.ndarray) -> np.ndarray:
    levels, _ = cumulative_bands(field)
    values = np.empty((len(LEVELS), len(TASKS)))
    for k, level in enumerate(levels):
        quantities = nc_quantities(level)
        for t, name in enumerate(TASKS):
            values[k, t] = quantities[name]
    return values


def interval(series: np.ndarray) -> dict:
    mean = float(np.mean(series))
    if series.size < BLOCK * 2:
        return {"mean": mean, "low": None, "high": None, "excludes_zero": None}
    summary = block_bootstrap_ci(series, np.mean, block_len=BLOCK,
                                 n_resamples=BOOTSTRAP, seed=SEED)
    low, high = float(summary["ci_5_low"]), float(summary["ci_5_high"])
    return {"mean": mean, "low": low, "high": high,
            "excludes_zero": bool(low > 0.0 or high < 0.0),
            "contains_mean": bool(low <= mean <= high)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlp")
    parser.add_argument("--sensors", type=int, default=50)
    parser.add_argument("--sigma", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts" / "statistics" / "marginal_gain_interval.json")
    args = parser.parse_args()

    started = time.time()
    path = run_path(args.model, args.sensors, args.sigma, args.seed)
    if path is None:
        raise SystemExit(f"no run for {args.model} M={args.sensors} sigma={args.sigma}")
    target, recon = load_run(path)
    frozen = json.loads((ROOT / "paper-evidence" / "01_contracts" / "s_j.json").read_text(encoding="utf-8"))
    scales = frozen.get("nc", {}).get(f"nc_seed{args.seed}") or {}

    n_frames = target.shape[0]
    ref_err = np.zeros((n_frames, len(LEVELS), len(TASKS)))
    rec_err = np.zeros_like(ref_err)
    for frame in range(n_frames):
        truth = np.moveaxis(np.asarray(target[frame], dtype=np.float64), 0, -1)
        estimate = np.moveaxis(np.asarray(recon[frame], dtype=np.float64), 0, -1)
        full_truth = nc_quantities(truth)
        ref_values = task_curve(truth)
        rec_values = task_curve(estimate)
        for t, name in enumerate(TASKS):
            ref_err[frame, :, t] = ref_values[:, t] - full_truth[name]
            rec_err[frame, :, t] = rec_values[:, t] - full_truth[name]

    tasks = {}
    for t, name in enumerate(TASKS):
        scale = float((scales.get(name) or {}).get("sJ") or 0.0)
        if not scale:
            continue
        ref_sq = ref_err[:, :, t] ** 2 / scale ** 2
        rec_sq = rec_err[:, :, t] ** 2 / scale ** 2
        entry = {"s_J": scale, "steps": {}}
        for k in range(len(LEVELS) - 1):
            entry["steps"][STEP_LABELS[k]] = {
                "reference": interval(ref_sq[:, k] - ref_sq[:, k + 1]),
                "reconstruction": interval(rec_sq[:, k] - rec_sq[:, k + 1]),
            }
        entry["residual_reconstruction_risk"] = float(np.mean(rec_sq[:, -1]))
        tasks[name] = entry

    payload = {
        "description": "Per-level change of task risk, point estimate and moving-block "
                       "interval computed from the same per-frame series, for the "
                       "reference field and for the scored reconstruction.",
        "config": {"run": str(path.relative_to(ROOT)), "model": args.model,
                   "sensor_count": args.sensors, "noise_sigma": args.sigma,
                   "seed": args.seed, "levels": list(LEVELS), "tasks": list(TASKS),
                   "denominator": f"frozen s_J of nc_seed{args.seed}",
                   "interval": f"moving-block bootstrap on the per-frame series, block {BLOCK}, "
                               f"{BOOTSTRAP} draws", "frames": int(n_frames)},
        "tasks": tasks,
        "runtime_s": 0.0,
    }
    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    print("== per-level change, reconstruction risk (positive = risk falls)")
    for name, entry in tasks.items():
        for step, block in entry["steps"].items():
            rec = block["reconstruction"]
            flag = "excludes 0" if rec.get("excludes_zero") else "crosses 0"
            print(f"  {name:<14s} {step:<34s} {rec['mean']:+.3e} "
                  f"[{rec['low']:+.3e}, {rec['high']:+.3e}] {flag}")
    print(f"[OK] wrote {args.output} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
