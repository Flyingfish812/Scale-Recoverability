"""The task-tolerance ladder: which tau_J does each reported failure rate belong to?

The review of v1.3 found the failure protocol's own brief still saying "failure means
the task error exceeds 10 % of s_J" while the paper, Table 2 and the abstract all quote
numbers that were computed at 2 %. A label that disagrees with the number it labels is
the one defect a reader cannot detect, so this producer measures the whole ladder and
checks the reported row against it.

For every target and every tolerance in (0.02, 0.05, 0.10) it reports:

  n_fail              failures over every evaluated (arm, snapshot) row
  n_accepted          rows accepted at the target's recorded GER threshold
  n_fail_accepted     failures inside that accepted set
  failure_rate        n_fail_accepted / n_accepted   (what the paper quotes)
  n_snapshots         distinct snapshots in the accepted set
  n_trajectories      distinct trajectories, dam break only (snapshot // 101)
  positives_per_fold  the same five folds the AUC uses

and then asserts that the failure rate recorded in failure_protocol.json equals the row
at the tolerance that file now names. If the two ever diverge, the build fails instead
of printing a number nobody can trace.

    conda run --no-capture-output -n sana python -m \
        applications.statistics.tolerance_ladder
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
    RDB_FRAMES_PER_TRAJECTORY, build_table, collect, describe_run)

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT = ROOT / "artifacts" / "statistics" / "tolerance_ladder.json"
PROTOCOL = ROOT / "artifacts" / "statistics" / "failure_protocol.json"

#: The tolerances the review asked to see side by side.
TOLERANCES = (0.02, 0.05, 0.10)


def fold_of_groups(groups: np.ndarray) -> np.ndarray:
    """The same fold rule the AUC uses: group id sorted, index modulo five."""
    unique = np.unique(groups)
    lookup = {group: index % 5 for index, group in enumerate(unique)}
    return np.asarray([lookup[group] for group in groups])


def describe(dataset: str, table: dict, name: str, tolerance: float) -> dict:
    failure = (table["relative"][name] > tolerance).astype(int)
    groups = table["snapshot"].copy()
    if dataset == "rdb":
        groups = groups // RDB_FRAMES_PER_TRAJECTORY
    folds = fold_of_groups(groups)
    return {
        "tolerance": tolerance,
        "n_rows": int(failure.size),
        "n_fail": int(failure.sum()),
        "failure_rate_all_rows": float(failure.mean()),
        "n_snapshots": int(np.unique(table["snapshot"]).size),
        "n_trajectories": (int(np.unique(groups).size) if dataset == "rdb" else None),
        "positives_per_fold": [int(failure[folds == fold].sum())
                               for fold in range(5)],
    }


def accepted_entry(dataset: str, table: dict, name: str, tolerance: float,
                   threshold: float) -> dict:
    accepted = table["ger"] <= threshold
    failure = (table["relative"][name] > tolerance).astype(int)
    groups = table["snapshot"][accepted].copy()
    if dataset == "rdb":
        groups = groups // RDB_FRAMES_PER_TRAJECTORY
    folds = fold_of_groups(groups)
    local = failure[accepted]
    return {
        "ger_threshold": threshold,
        "n_accepted": int(accepted.sum()),
        "n_fail_accepted": int(local.sum()),
        "failure_rate": float(local.mean()) if local.size else None,
        "n_snapshots_accepted": int(np.unique(table["snapshot"][accepted]).size),
        "n_trajectories_accepted": (int(np.unique(groups).size)
                                    if dataset == "rdb" else None),
        "positives_per_fold_accepted": [int(local[folds == fold].sum())
                                        for fold in range(5)],
        "rows_per_fold_accepted": [int((folds == fold).sum()) for fold in range(5)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["nc", "rdb"],
                        choices=["nc", "rdb"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--rdb-stride", type=int, default=5)
    args = parser.parse_args()

    started = time.time()
    recorded = {}
    if PROTOCOL.exists():
        payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        for dataset, block in payload.get("datasets", {}).items():
            for target, row in (block.get("targets") or {}).items():
                if isinstance(row, dict) and not row.get("insufficient"):
                    recorded[(dataset, target)] = row

    out = {
        "description": "every task failure rate the paper quotes, with the task "
                       "tolerance it belongs to, and the check that the recorded "
                       "row agrees",
        "config": {"tolerances": list(TOLERANCES),
                   "stride": args.stride, "rdb_stride": args.rdb_stride,
                   "spread": "root mean square of J over the evaluated rows",
                   "fold_rule": "group id sorted, index modulo five; the group is "
                                "the snapshot for the wake and snapshot // "
                                f"{RDB_FRAMES_PER_TRAJECTORY} for the dam break",
                   "checked_against": "artifacts/statistics/failure_protocol.json"},
        "datasets": {},
    }
    disagreements = []

    for dataset in args.datasets:
        stride = args.stride if dataset == "nc" else args.rdb_stride
        specs = collect(dataset, stride)
        if not specs:
            continue
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            runs = [r for r in pool.map(describe_run, specs) if r is not None]
        # build_table recomputes the relative errors; the tolerance argument only
        # sets the failure cut, and we recompute per tolerance ourselves.
        table = build_table(runs, tolerance=max(TOLERANCES))
        targets = {}
        for name in table["failures"]:
            row = recorded.get((dataset, name))
            entry = {"ladder": [describe(dataset, table, name, tau)
                                for tau in TOLERANCES]}
            if row:
                tolerance = float(row.get("tolerance_used_for_failure"))
                threshold = float(row["acceptance_threshold"])
                entry["recorded"] = {
                    "tolerance": tolerance,
                    "ger_threshold": threshold,
                    "failure_rate": row["failure_rate"],
                    "n_accepted": row["n_accepted"],
                    "n_fail": row.get("n_failures"),
                }
                recomputed = accepted_entry(dataset, table, name, tolerance,
                                            threshold)
                entry["recomputed_at_recorded_tolerance"] = recomputed
                if recomputed["failure_rate"] is None or \
                        abs(recomputed["failure_rate"] - row["failure_rate"]) > 1e-12:
                    disagreements.append((dataset, name, row["failure_rate"],
                                          recomputed["failure_rate"]))
                # For completeness: what the same row would read at 10 %, the value
                # the brief used to claim.
                for tau in TOLERANCES:
                    if abs(tau - tolerance) < 1e-12:
                        continue
                    entry.setdefault("same_threshold_other_tolerance", {})[
                        f"{tau:g}"] = accepted_entry(dataset, table, name, tau,
                                                     threshold)
            targets[name] = entry
        out["datasets"][dataset] = {"n_arms": len(runs),
                                    "n_rows": int(table["n"]), "targets": targets}
        print(f"  {dataset}: {len(runs)} arms, {table['n']} rows")

    out["agreement"] = {"disagreements": disagreements,
                        "ok": not disagreements}
    out["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[OK] wrote {args.output} ({out['runtime_s']} s)")
    if disagreements:
        print(f"[FAIL] {len(disagreements)} reported failure rates do not match the "
              f"tolerance they name: {disagreements}")
        return 1
    print("[OK] every reported failure rate reproduces at the tolerance it names")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
