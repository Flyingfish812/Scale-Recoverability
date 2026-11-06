"""The two truncation curves side by side: the field's, and the reconstruction's.

The marginal-gain table measures task risk on reconstructions, and the truncation
curve measures it on the reference field. Those are two different functions of k and
the paper was quoting one under the title of the other:

    R_true(k) = mean_frames [ (J(P_k u) - J(u))^2 ] / s_J^2      depends on the field
    R_pred(k) = mean_frames [ (J(P_k u_hat) - J(u))^2 ] / s_J^2  depends on the sensor
                                                                 budget and estimator

Both are computed here on the same test frames, the same five cumulative levels, the
same live tasks and the same frozen s_J, so the difference between them is the value
the reconstruction keeps at each level rather than a change of protocol.

Output: artifacts/statistics/truncation_truth_vs_pred.json
Usage:  python -m applications.statistics.truncation_truth_vs_pred
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import (  # noqa: E402
    LEVELS, nc_quantities)
from features.metrics.truncation import cumulative_bands  # noqa: E402
from features.statistics.block_bootstrap import block_bootstrap_ci  # noqa: E402
from features.training.estimator_runs import load_run, run_path  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "truncation_truth_vs_pred.json"
TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
BLOCK = 62
BOOTSTRAP = 2000
SEED = 20260806


def task_curve(field: np.ndarray) -> np.ndarray:
    """Task values at every cumulative level, for one field."""
    levels, _ = cumulative_bands(field)
    values = np.empty((len(LEVELS), len(TASKS)))
    for k, level in enumerate(levels):
        quantities = nc_quantities(level)
        for t, name in enumerate(TASKS):
            values[k, t] = quantities[name]
    return values


def interval(values: np.ndarray) -> dict:
    """Mean and moving-block interval of a per-frame series."""
    mean = float(np.mean(values))
    if values.size < BLOCK * 2:
        return {"mean": mean, "low": None, "high": None}
    summary = block_bootstrap_ci(values, np.mean, block_len=BLOCK,
                                 n_resamples=BOOTSTRAP, seed=SEED)
    return {"mean": mean, "low": float(summary["ci_5_low"]),
            "high": float(summary["ci_5_high"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", default="mlp")
    parser.add_argument("--sensors", type=int, default=30)
    parser.add_argument("--sigma", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    started = time.time()
    path = run_path(args.model, args.sensors, args.sigma, args.seed)
    if path is None:
        raise SystemExit(f"no run for {args.model} M={args.sensors} sigma={args.sigma}")
    target, recon = load_run(path)
    print(f"  {path.name}: {target.shape[0]} test frames")

    frozen = json.loads((ROOT / "paper-evidence" / "01_contracts" / "s_j.json")
                        .read_text(encoding="utf-8"))
    seed_key = f"nc_seed{args.seed}"
    scales = (frozen.get("nc", {}).get(seed_key) or {})

    n_frames = target.shape[0]
    truth_error = np.zeros((n_frames, len(LEVELS), len(TASKS)))
    pred_error = np.zeros_like(truth_error)
    for frame in range(n_frames):
        # load_run returns (frames, channels, rows, columns); the task functions
        # read (rows, columns, channels).
        true_field = np.moveaxis(np.asarray(target[frame], dtype=np.float64), 0, -1)
        estimate = np.moveaxis(np.asarray(recon[frame], dtype=np.float64), 0, -1)
        full_truth = nc_quantities(true_field)
        full_pred = nc_quantities(estimate)
        truth_values = task_curve(true_field)
        pred_values = task_curve(estimate)
        for t, name in enumerate(TASKS):
            truth_error[frame, :, t] = truth_values[:, t] - full_truth[name]
            pred_error[frame, :, t] = pred_values[:, t] - full_truth[name]

    tasks = {}
    for t, name in enumerate(TASKS):
        scale = float((scales.get(name) or {}).get("sJ") or 0.0)
        if not scale:
            continue
        entry = {"s_J": scale, "levels": {}}
        for k, level in enumerate(LEVELS):
            truth_risk = (truth_error[:, k, t] ** 2) / scale ** 2
            pred_risk = (pred_error[:, k, t] ** 2) / scale ** 2
            entry["levels"][level] = {
                "truth": interval(truth_risk),
                "prediction": interval(pred_risk),
                "ratio_prediction_over_truth": (float(np.mean(pred_risk))
                                                / float(np.mean(truth_risk))
                                                if np.mean(truth_risk) > 0 else None),
            }
        tasks[name] = entry

    payload = {
        "description": "task risk at each cumulative truncation, once on the reference "
                       "field and once on the reconstruction of the same frames",
        "config": {"run": str(path.relative_to(ROOT)), "model": args.model,
                   "sensor_count": args.sensors,
                   "noise_sigma": args.sigma, "seed": args.seed,
                   "levels": list(LEVELS), "tasks": list(TASKS),
                   "denominator": f"frozen s_J of nc_seed{args.seed}",
                   "interval": f"moving-block bootstrap, block {BLOCK}, {BOOTSTRAP} draws",
                   "frames": int(n_frames)},
        "tasks": tasks,
        "runtime_s": 0.0,
    }
    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    print("== truncation risk, reference field against reconstruction")
    for name, entry in tasks.items():
        first = entry["levels"][LEVELS[0]]
        print(f"  {name:<14s} k=1 truth {first['truth']['mean']:.4e} "
              f"pred {first['prediction']['mean']:.4e} "
              f"ratio {first['ratio_prediction_over_truth']:.3f}")
    print(f"[OK] wrote {args.output} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
