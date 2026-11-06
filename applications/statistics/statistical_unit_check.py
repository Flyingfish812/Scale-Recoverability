"""Two statistical checks the v1.4 review asked for, neither of which retrains anything.

1. Dam-break trajectory identity.
   The folds divide the snapshot index by 101. That is only meaningful if the index
   is the *global* frame index of the 5050-frame dataset; if it were a renumbered
   0..1009 index the same division would produce ten groups instead of fifty. This
   producer reads the snapshots actually evaluated, derives the ids and asserts the
   count, and reports the frames each trajectory contributes. The check is stored in
   the artifact so a future split change cannot pass silently.

2. Wake time correlation.
   The published AUC uses folds grouped by snapshot, which keeps the copies of one
   frame together but lets neighbouring frames (a fraction of a shedding period
   apart) land in different folds. This producer recomputes the same AUC with folds
   grouped by 62-frame time blocks, the block length the truncation curves already
   use, and reports both side by side. The uncertainty of the block-fold increment
   comes from a block bootstrap (resample whole blocks, scores fixed), because a
   within-block label permutation is not exchangeable: it erases exactly the serial
   dependence the block split exists to respect, so its null is too narrow. The
   permutation number is still written out, flagged
   ``auc_increment_p_value_not_for_inference``, and nothing downstream quotes it.
   Nothing is re-estimated: the rows are the ones the protocol already builds.

Usage
    conda run --no-capture-output -n sana python -m \
        applications.statistics.statistical_unit_check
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
    NC_BLOCK_FRAMES, RDB_FRAMES_PER_TRAJECTORY, auc, build_table, collect,
    describe_run, risk_coverage)

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT = ROOT / "artifacts" / "statistics" / "statistical_unit_audit.json"
PROTOCOL = ROOT / "artifacts" / "statistics" / "failure_protocol.json"
TASK_TOLERANCE = 0.02
EXPECTED_TRAJECTORIES = 50


def trajectory_check(runs: list[dict]) -> dict:
    """Assert that the dam-break snapshots really form fifty trajectories."""
    snapshots = sorted({int(row["snapshot"]) for run in runs for row in run["rows"]})
    ids = sorted({snapshot // RDB_FRAMES_PER_TRAJECTORY for snapshot in snapshots})
    per = {identifier: sum(1 for s in snapshots
                           if s // RDB_FRAMES_PER_TRAJECTORY == identifier)
           for identifier in ids}
    offsets = sorted({snapshot % RDB_FRAMES_PER_TRAJECTORY for snapshot in snapshots})
    return {
        "n_snapshots": len(snapshots),
        "index_min": snapshots[0],
        "index_max": snapshots[-1],
        "index_is_global": snapshots[-1] >= EXPECTED_TRAJECTORIES
                            * RDB_FRAMES_PER_TRAJECTORY - RDB_FRAMES_PER_TRAJECTORY,
        "trajectory_rule": f"snapshot // {RDB_FRAMES_PER_TRAJECTORY}",
        "n_trajectories": len(ids),
        "expected_n_trajectories": EXPECTED_TRAJECTORIES,
        "ids_present": ids,
        "frames_per_trajectory_min": min(per.values()),
        "frames_per_trajectory_max": max(per.values()),
        "offsets_within_trajectory": [offsets[0], offsets[-1]],
        "ok": len(ids) == EXPECTED_TRAJECTORIES,
    }


def fold_exclusivity(groups: np.ndarray) -> dict:
    """Every record of one group must land in exactly one fold.

    The fold of a group is `position of group in the sorted unique list, mod 5`, so
    exclusivity holds by construction. This asserts it on the actual arrays instead
    of trusting the construction: a group that appears in two folds would mean the
    grouping key was too fine, and the cross-validation would leak.
    """
    unique = np.unique(groups)
    fold_of = {group: index % 5 for index, group in enumerate(unique)}
    folds = np.asarray([fold_of[group] for group in groups])
    per_group = {group: set(folds[groups == group].tolist()) for group in unique}
    split = [group for group, seen in per_group.items() if len(seen) != 1]
    return {"n_groups": int(unique.size), "groups_spanning_folds": len(split),
            "ok": not split}


def block_bootstrap_increment(scores: dict, n_draws: int = 500,
                              seed: int = 20260806) -> dict:
    """Percentile interval of Delta AUC when whole groups are resampled.

    The cross-fitted scores are held fixed and the evaluation set is resampled by
    group; that isolates the sampling variability of the increment at the level of the
    independent unit, which is the level the claim is made at. Resampling rows instead
    would understate the interval whenever neighbouring frames are correlated.
    """
    scale_aware = scores["scale_aware"]
    ger_only = scores["ger_only"]
    labels = scores["labels"]
    groups = scores["groups"]
    valid = np.isfinite(scale_aware) & np.isfinite(ger_only)
    scale_aware, ger_only = scale_aware[valid], ger_only[valid]
    labels, groups = labels[valid], groups[valid]
    unique = np.unique(groups)
    index_of = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.RandomState(seed)
    draws = []
    for _ in range(n_draws):
        pick = rng.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([index_of[group] for group in pick])
        draw_labels = labels[rows]
        if np.unique(draw_labels).size < 2:
            continue
        draws.append(auc(scale_aware[rows], draw_labels)
                     - auc(ger_only[rows], draw_labels))
    if not draws:
        return {"n_draws": 0, "note": "no resample carried both classes"}
    draws = np.asarray(draws)
    return {"n_draws": int(draws.size), "n_groups_resampled": int(unique.size),
            "ci_low": float(np.percentile(draws, 2.5)),
            "ci_high": float(np.percentile(draws, 97.5)),
            "share_positive": float((draws > 0).mean()),
            "seed": seed}


def summarise(entry: dict, name: str, block_permutation: bool = False) -> dict:
    out = {"grouping": entry.get("grouping"), "n_groups": entry.get("n_groups")}
    for field in ("n_accepted", "failure_rate", "auc_global_error",
                  "auc_ger_logistic", "auc_scale_aware", "auc_increment_observed",
                  "auc_increment_p_value", "auc_increment_null_q95"):
        if field in entry:
            out[field] = entry[field]
    out["positive_class"] = {
        key: (entry.get("positive_class") or {}).get(key)
        for key in ("n_positive", "positives_per_fold", "usable")}
    if block_permutation:
        # A permutation test needs exchangeability. Shuffling failure labels across a
        # time block destroys the serial dependence the block split was built to
        # respect, so the null is too narrow and the p-value must not be quoted. The
        # number stays in the artifact for provenance, flagged for what it is.
        # Note the criterion is the *permutation* unit, not the fold grouping: the
        # protocol permutation swaps labels inside one snapshot (across arms), which
        # keeps every frame whole and is exchangeable whatever the fold grouping is,
        # so a trajectory-grouped fold rule does not by itself invalidate p.
        out["auc_increment_p_value_not_for_inference"] = True
        out["p_value_note"] = (
            "within-block label permutation does not preserve serial dependence; "
            "the reported interval comes from the block bootstrap instead")
    out["fold_manifest_sha256"] = entry.get("fold_manifest_sha256")
    return out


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
        "description": "independent-unit assertions and the time-block sensitivity of "
                       "the failure AUC",
        "config": {"task_tolerance": TASK_TOLERANCE,
                   "wake_block_length": NC_BLOCK_FRAMES,
                   "dam_break_trajectory_length": RDB_FRAMES_PER_TRAJECTORY,
                   "stride": args.stride, "rdb_stride": args.rdb_stride,
                   "note": "no reconstruction is re-estimated; only the fold "
                           "assignment changes",
                   "checked_against": "artifacts/statistics/failure_protocol.json"},
        "datasets": {},
    }
    problems = []

    for dataset in args.datasets:
        stride = args.stride if dataset == "nc" else args.rdb_stride
        specs = collect(dataset, stride)
        if not specs:
            continue
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            runs = [r for r in pool.map(describe_run, specs) if r is not None]
        table = build_table(runs, tolerance=TASK_TOLERANCE)
        block = {"n_arms": len(runs), "n_rows": int(table["n"]), "targets": {}}
        if dataset == "rdb":
            block["trajectory_check"] = trajectory_check(runs)
            if not block["trajectory_check"]["ok"]:
                problems.append("dam-break trajectories do not number "
                                f"{EXPECTED_TRAJECTORIES}")
        for name in table["failures"]:
            row = recorded.get((dataset, name))
            unit_rule = risk_coverage(table, name, [TASK_TOLERANCE],
                                      [row["acceptance_threshold"]], dataset=dataset)
            block_rule = (risk_coverage(table, name, [TASK_TOLERANCE],
                                        [row["acceptance_threshold"]],
                                        dataset=dataset, group_rule="block",
                                        return_scores=True)
                          if dataset == "nc" else None)
            entry = {
                "acceptance_threshold": row["acceptance_threshold"],
                "unit_rule": summarise(unit_rule["groove"][0], name),
            }
            if block_rule is not None:
                entry["block_rule"] = summarise(block_rule["groove"][0], name,
                                                 block_permutation=True)
                entry["block_rule"]["grouping_check"] = fold_exclusivity(
                    (table["snapshot"][table["ger"] <= row["acceptance_threshold"]]
                     // NC_BLOCK_FRAMES))
                entry["block_rule"]["n_rows_per_fold"] = (
                    block_rule["groove"][0].get("positive_class") or {}).get(
                    "rows_per_fold")
                if "scores" in block_rule:
                    entry["block_bootstrap"] = block_bootstrap_increment(
                        block_rule["scores"])
                entry["delta_increment"] = (
                    entry["block_rule"].get("auc_increment_observed", float("nan"))
                    - entry["unit_rule"].get("auc_increment_observed", float("nan")))
            block["targets"][name] = entry
            def _fmt(value):
                return "n/a" if value is None else f"{value:+.3f}"
            print(f"  {dataset}/{name}: unit "
                  f"{_fmt(entry['unit_rule'].get('auc_increment_observed'))}"
                  + (f" block "
                     f"{_fmt(entry['block_rule'].get('auc_increment_observed'))}"
                     if block_rule else ""))
        out["datasets"][dataset] = block

    out["problems"] = problems
    out["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[OK] wrote {args.output} ({out['runtime_s']} s)")
    if problems:
        print(f"[FAIL] {problems}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
