"""Failure rate conditioned on the reconstruction satisfying *every* band tolerance.

The failure paragraph so far conditioned on one thing: the global relative error is
below a threshold. A reader can reasonably answer "but you never asked the
reconstruction to be acceptable band by band, so of course some tasks fail". This
producer answers that directly: it keeps only the reconstructions whose five band
errors are all within the band tolerance, i.e. those with the contiguous scale count
S_full = 5, and recomputes the task failure rate on that subset.

No retraining and no re-reconstruction: the rows are the same ones the failure
protocol already builds, so the two numbers are comparable by construction.

    conda run --no-capture-output -n sana python -m \
        applications.statistics.scale_conditioned_failure
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from applications.statistics.task_failure_check import (  # noqa: E402
    build_table, collect, describe_run)
from luna.wavelet.metrics import BANDS_CF, contiguous_recoverable_index  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT = ROOT / "artifacts" / "statistics" / "scale_conditioned_failure.json"

#: Global-error acceptance thresholds, the same grid the failure protocol sweeps.
THRESHOLDS = (0.005, 0.01, 0.02, 0.05)
#: Band tolerances that define "every band is acceptable".
BAND_TOLERANCES = (0.05, 0.10)
#: Task tolerances for the failure label. The tightest one is the one the failure
#: protocol reports, so it has to be in the grid.
TASK_TOLERANCES = (0.02, 0.05, 0.10)
MIN_SUBSET = 30


def subset_rate(failure: np.ndarray, keep: np.ndarray) -> dict:
    n = int(keep.sum())
    if n < MIN_SUBSET:
        return {"n": n, "failure_rate": None, "n_failures": None,
                "note": f"fewer than {MIN_SUBSET} reconstructions survive; "
                        "the rate is not reported"}
    return {"n": n, "failure_rate": float(failure[keep].mean()),
            "n_failures": int(failure[keep].sum())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["nc", "rdb"],
                        choices=["nc", "rdb"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--rdb-stride", type=int, default=5)
    args = parser.parse_args()

    started = time.time()
    payload = {
        "description": "task failure rate among reconstructions whose global error "
                       "and every band error are both within tolerance",
        "config": {"thresholds": list(THRESHOLDS),
                   "band_tolerances": list(BAND_TOLERANCES),
                   "task_tolerances": list(TASK_TOLERANCES),
                   "scale_count_rule": "contiguous from A4; S_full = 5 means all "
                                       "five band errors are within the band "
                                       "tolerance",
                   "failure_rule": "|J_hat - J| / spread(J) > task_tolerance",
                   "spread": "root mean square of J over the evaluated frames, "
                             "identical to the failure protocol",
                   "stride": args.stride, "rdb_stride": args.rdb_stride},
        "datasets": {},
    }

    for dataset in args.datasets:
        stride = args.stride if dataset == "nc" else args.rdb_stride
        specs = collect(dataset, stride)
        if not specs:
            print(f"  {dataset}: no runs")
            continue
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            runs = [r for r in pool.map(describe_run, specs) if r is not None]
        targets = {}
        n_rows = 0
        n_arms = 0
        for task_tolerance in TASK_TOLERANCES:
            table = build_table(runs, tolerance=task_tolerance)
            n_rows, n_arms = table["n"], table["n_arms"]
            band_matrix = np.exp(table["bands"])      # build_table stores logs
            s_full = {band_tolerance: np.asarray([
                contiguous_recoverable_index(values, band_tolerance)
                for values in band_matrix])
                for band_tolerance in BAND_TOLERANCES}
            for name, failure in table["failures"].items():
                for threshold in THRESHOLDS:
                    accepted = table["ger"] <= threshold
                    row = {"global_only": subset_rate(failure, accepted)}
                    for band_tolerance in BAND_TOLERANCES:
                        keep = accepted & (s_full[band_tolerance] == len(BANDS_CF))
                        row[f"all_bands_within_{band_tolerance}"] = subset_rate(
                            failure, keep)
                    targets.setdefault(name, {})[
                        f"tol={task_tolerance},ger<={threshold}"] = row
        payload["datasets"][dataset] = {
            "n_samples": n_rows, "n_arms": n_arms, "targets": targets}
        print(f"  {dataset}: {n_rows} rows, {len(targets)} targets")

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[OK] wrote {args.output} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
