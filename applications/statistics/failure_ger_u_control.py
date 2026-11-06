"""Separate the component choice from the band decomposition in the failure AUC.

The reported discrimination increment compares a logistic model fed the five band
errors of the *streamwise* speed with the same model fed the *two-component*
global error.  Two differences are tangled in that comparison: the baseline uses
both velocity components, the band features use one, and only the second one is a
statement about spatial scales.

This module keeps the acceptance set, the fold rule, the logistic model and the
five band features exactly as the failure protocol defines them, and adds the
missing control: the streamwise global error ``GER_u``.  Three numbers then
separate the two effects on the same rows.

* ``ger_full`` -> ``ger_u``: what the component choice alone changes.
* ``ger_u`` -> ``ger_u`` plus the five band errors: what the band decomposition
  adds on top of the component-matched baseline.  This is the increment that can
  be attributed to scale information.
* ``ger_full`` plus the five band errors: the reported value, kept so that this
  module reproduces ``failure_protocol.json`` before any new number is quoted.

Only the wake is analysed: the dam-break state has a single channel, so there
``ger_u`` and ``ger_full`` are the same number.

Output
------
artifacts/statistics/failure_ger_u_control.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.failure_protocol import TOLERANCES  # noqa: E402
from applications.statistics.statistical_unit_check import (  # noqa: E402
    block_bootstrap_increment,
)
from applications.statistics.task_failure_check import (  # noqa: E402
    NC_BOX,
    NC_STATION,
    NC_UPPER,
    band_errors,
    build_table,
    collect,
    risk_coverage,
)
from features.training.estimator_runs import load_run, run_path  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "failure_ger_u_control.json"
#: Same tolerance ladder and acceptance floor as ``failure_protocol.py``.
THRESHOLDS = (0.005, 0.01, 0.02, 0.05)
MIN_ACCEPTED = 200
#: Any threshold above the largest residual accepts every subset row again; the
#: subset itself already encodes the protocol's acceptance set.
ACCEPT_ALL = float("inf")


def nc_targets(field: np.ndarray) -> dict[str, float]:
    """The two live wake targets of the failure analysis.

    ``field`` is ``(2, H, W)``: channel 0 streamwise, channel 1 transverse.  The
    deficit is measured against the free-stream level of the first ten columns,
    which differs from the paper's constant-free form by a constant and therefore
    leaves the reconstruction error unchanged.
    """
    u, v = field[0], field[1]
    rows, columns = NC_BOX
    upper_rows, upper_columns = NC_UPPER
    omega = np.gradient(v, axis=1) - np.gradient(u, axis=0)
    free_stream = float(np.mean(u[:, :10]))
    return {
        "momentum_deficit": float(np.sum(free_stream - u[rows, NC_STATION])),
        "upper_circulation": float(np.sum(omega[upper_rows, upper_columns])),
    }


def describe_run(spec: tuple) -> dict | None:
    """One arm, with both global errors and the streamwise band errors kept.

    Row construction follows ``task_failure_audit.describe_run``; the addition is
    ``ger_u``, the streamwise-only relative error of the same reconstruction.
    """
    dataset, _path, tag, model, sensors, sigma, seed, stride = spec
    if dataset != "nc":
        return None
    path = run_path(model, sensors, sigma, seed)
    if path is None:
        return None
    target, recon = load_run(Path(path))
    with np.load(Path(path), allow_pickle=True) as bundle:
        indices = np.asarray(bundle["test_indices"])

    rows = []
    for i in range(0, target.shape[0], stride):
        truth = target[i]
        estimate = recon[i]
        difference = truth - estimate
        ger = float(np.linalg.norm(difference) / max(np.linalg.norm(truth), 1e-30))
        ger_u = float(np.linalg.norm(difference[0])
                      / max(np.linalg.norm(truth[0]), 1e-30))
        rows.append({
            "ger": ger,
            "ger_u": ger_u,
            "bands": band_errors(truth[0], estimate[0]),
            "snapshot": int(indices[i]),
            "target_reference": nc_targets(truth),
            "target_estimate": nc_targets(estimate),
        })
    return {"dataset": dataset, "arm": tag, "model": model,
            "sensor_count": int(sensors), "noise_sigma": float(sigma),
            "rows": rows}


def with_error(runs: list[dict], key: str) -> list[dict]:
    """Same runs with ``ger`` replaced by the requested error, for build_table."""
    return [{**run, "rows": [{**row, "ger": row[key]} for row in run["rows"]]}
            for run in runs]


def accepted_table(table: dict, mask: np.ndarray, key: str) -> dict:
    """The accepted subset, with the requested error in the ``ger`` slot."""
    return {
        **{k: v for k, v in table.items()
           if k not in ("ger", "bands", "snapshot", "arm", "relative")},
        "ger": table[key][mask],
        "bands": table["bands"][mask],
        "snapshot": table["snapshot"][mask],
        "arm": table["arm"][mask],
        "relative": {name: values[mask]
                     for name, values in table["relative"].items()},
        "n": int(mask.sum()),
    }


def row_of(order: list[dict], tolerance: float, threshold: float) -> dict | None:
    for row in order:
        if abs(row["tolerance"] - tolerance) < 1e-12 \
                and (row["ger_threshold"] == threshold
                     or abs(row["ger_threshold"] - threshold) < 1e-12):
            return row
    return None


def select_protocol_row(block: dict) -> dict | None:
    """The row ``failure_protocol.py`` reports: the first one above the floor."""
    for row in block.get("groove") or []:
        if row.get("n_accepted", 0) >= MIN_ACCEPTED and "auc_scale_aware" in row:
            return row
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args(argv)

    started = time.time()
    specs = collect("nc", args.stride)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [r for r in pool.map(describe_run, specs) if r is not None]
    if not runs:
        print("[FAIL] no wake runs found")
        return 1

    table = build_table(runs, tolerance=max(TOLERANCES))
    # ``build_table`` reads ``row['ger']``; the streamwise error is carried in the
    # same slot for the second table so that every downstream statistic is the
    # same function of a different error.
    table["ger_u"] = np.array([row["ger_u"] for run in runs for row in run["rows"]])
    table_u = build_table(with_error(runs, "ger_u"), tolerance=max(TOLERANCES))
    # The two tables differ only in the ``ger`` slot; the streamwise error is
    # carried alongside so that ``accepted_table`` can switch between them.
    table_u["ger_u"] = table["ger_u"]
    table["ger_full"] = table["ger"]

    targets: dict[str, dict] = {}
    for name in table["failures"]:
        reference = risk_coverage(table, name, TOLERANCES, list(THRESHOLDS),
                                  dataset="nc")
        chosen = select_protocol_row(reference)
        if chosen is None:
            targets[name] = {"insufficient": True}
            continue
        mask = table["ger"] <= chosen["ger_threshold"]
        tolerance = chosen["tolerance"]

        variants: dict[str, dict] = {}
        for label, key in (("ger_full", "ger"), ("ger_u", "ger_u")):
            subset = accepted_table(table, mask, key)
            block = risk_coverage(subset, name, [tolerance], [ACCEPT_ALL],
                                  dataset="nc")
            row = row_of(block.get("groove") or [], tolerance, ACCEPT_ALL)
            if row is None:
                continue
            variants[label] = {
                "auc_rank": row["auc_global_error"],
                "auc_logistic": row.get("auc_ger_logistic"),
                "auc_logistic_plus_bands": row.get("auc_scale_aware"),
                "n_accepted": row["n_accepted"],
                "failure_rate": row["failure_rate"],
            }
            # Same rows, folds grouped by 62-frame physical time blocks: the
            # control has to survive the same check as the reported contrast.
            timed = risk_coverage(subset, name, [tolerance], [ACCEPT_ALL],
                                  dataset="nc", group_rule="block",
                                  return_scores=True)
            timed_row = row_of(timed.get("groove") or [], tolerance, ACCEPT_ALL)
            if timed_row is not None:
                variants[label]["block_auc_logistic"] = timed_row.get("auc_ger_logistic")
                variants[label]["block_auc_logistic_plus_bands"] = \
                    timed_row.get("auc_scale_aware")
                variants[label]["block_increment"] = \
                    timed_row.get("auc_increment_observed")
                if "scores" in timed:
                    variants[label]["block_bootstrap"] = block_bootstrap_increment(
                        timed["scores"])
        if len(variants) != 2:
            targets[name] = {"insufficient": True}
            continue

        full = variants["ger_full"]
        bare = variants["ger_u"]
        targets[name] = {
            "acceptance_threshold": chosen["ger_threshold"],
            "task_tolerance": tolerance,
            "n_accepted": chosen["n_accepted"],
            "n_failures": int(round(chosen["failure_rate"] * chosen["n_accepted"])),
            "auc_ger_full_rank": full["auc_rank"],
            "auc_ger_full_logistic": full["auc_logistic"],
            "auc_ger_full_plus_bands": full["auc_logistic_plus_bands"],
            "auc_ger_u_rank": bare["auc_rank"],
            "auc_ger_u_logistic": bare["auc_logistic"],
            "auc_ger_u_plus_bands": bare["auc_logistic_plus_bands"],
            "component_effect_baseline": bare["auc_logistic"]
                                      - full["auc_logistic"],
            "component_effect_plus_bands": bare["auc_logistic_plus_bands"]
                                        - full["auc_logistic_plus_bands"],
            "band_effect_after_component": bare["auc_logistic_plus_bands"]
                                           - bare["auc_logistic"],
            "reported_increment": full["auc_logistic_plus_bands"]
                                  - full["auc_logistic"],
            "block": {
                "auc_ger_full_logistic": full.get("block_auc_logistic"),
                "auc_ger_full_plus_bands": full.get("block_auc_logistic_plus_bands"),
                "increment_over_ger_full": full.get("block_increment"),
                "auc_ger_u_logistic": bare.get("block_auc_logistic"),
                "auc_ger_u_plus_bands": bare.get("block_auc_logistic_plus_bands"),
                "band_effect_after_component": bare.get("block_increment"),
                "band_effect_block_bootstrap": bare.get("block_bootstrap"),
            },
            "reproduction_of_protocol": {
                "auc_capacity_matched": full["auc_logistic"],
                "auc_bands": full["auc_logistic_plus_bands"],
            },
        }

    payload = {
        "description": (
            "component control for the conditional failure AUC: the same logistic "
            "model, folds and acceptance set with the streamwise global error"),
        "config": {
            "dataset": "nc",
            "acceptance_rule": "the reported row of failure_protocol.json "
                               "(smallest threshold above the acceptance floor)",
            "baseline": "same logistic model, one input: log of the global error",
            "features": "log(global error) plus the five streamwise band errors",
            "folds": "grouped by snapshot, 5 folds, cross-fitted scores",
            "stride": args.stride,
            "min_accepted": MIN_ACCEPTED,
        },
        "targets": targets,
        "runtime_s": round(time.time() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for name, block in targets.items():
        if block.get("insufficient"):
            print(f"  {name}: insufficient")
            continue
        print(f"  {name:20s} full {block['auc_ger_full_logistic']:.3f}"
              f"->{block['auc_ger_full_plus_bands']:.3f}  "
              f"u {block['auc_ger_u_logistic']:.3f}"
              f"->{block['auc_ger_u_plus_bands']:.3f}")
    print(f"[OK] wrote {args.output} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
