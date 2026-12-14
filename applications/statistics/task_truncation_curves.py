"""Task truncation curves: E_J(k) and E_J(k)/s_J for every live task, with an interval."""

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
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_check import (  # noqa: E402
    DATASETS,
    TOLERANCES,
)
from features.metrics.truncation import (  # noqa: E402
    LEVELS,
    NEVER,
    first_level_within,
    level_task_matrix,
    normalised_damage,
    stable_level,
    task_scale,
)
from features.statistics.block_bootstrap import block_bootstrap  # noqa: E402
from luna.core.constants import (  # noqa: E402
    DEFAULT_LEVEL,
    DEFAULT_MODE,
    DEFAULT_WAVELET,
)
from luna.core.progress import track  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "task_truncation_curves.json"
CHECK = ROOT / "artifacts" / "statistics" / "sufficiency_check.json"
TEMPORAL = ROOT / "artifacts" / "statistics" / "temporal_dependence.json"
TASKS = ROOT / "configs" / "tasks.yaml"
SCALES = ROOT / "configs" / "task_scales.json"

NC_SCALE_SEED = "nc_seed0"

N_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260806
CI_LEVEL = 95.0

# : Registry role prefixes that may be quoted in a table.
LIVE_ROLES = ("primary", "secondary")


def live_tasks(dataset: str) -> tuple[list[str], list[dict]]:
    """Task names of one dataset split into live and excluded, by registry role."""
    registry = yaml.safe_load(TASKS.read_text())["tasks"]
    prefix = dataset.upper() + "_"
    live, excluded = [], []
    for entry in registry:
        task_id = entry["task_id"]
        if not task_id.startswith(prefix):
            continue
        name = task_id[len(prefix):].lower()
        role = str(entry.get("role", ""))
        if role.startswith(LIVE_ROLES):
            live.append(name)
        else:
            excluded.append({"task": name, "registry_id": task_id, "role": role})
    return live, excluded


def block_length(dataset: str, stride: int) -> tuple[int, str]:
    """Block length in rows, and where it came from."""
    if dataset != "nc":
        return 1, ("no period estimate for this dataset; a block of one snapshot "
                   "treats snapshots as exchangeable, which is the weaker interval")
    suggested = json.loads(TEMPORAL.read_text())["suggested_block_length"]
    rows = max(1, int(round(suggested["chosen_block_length"] / stride)))
    return rows, (f"{suggested['chosen_block_length']} snapshots from "
                  f"temporal_dependence.json ({suggested['method']}), "
                  f"{rows} rows at stride {stride}")


def interval(samples: np.ndarray, block_len: int) -> dict:
    """Percentile interval of the mean over snapshots."""
    distribution = block_bootstrap(
        samples.reshape(-1, 1), lambda rows: float(np.mean(rows[:, 0])),
        block_len=block_len, n_resamples=N_RESAMPLES, seed=BOOTSTRAP_SEED,
        method="moving_block")
    alpha = (100.0 - CI_LEVEL) / 2.0
    return {
        "mean": float(np.mean(samples)),
        "low": float(np.percentile(distribution, alpha)),
        "high": float(np.percentile(distribution, 100.0 - alpha)),
        "block_length": int(block_len),
        "n_resamples": int(N_RESAMPLES),
        "seed": int(BOOTSTRAP_SEED),
    }


def quantiles(samples: np.ndarray) -> dict:
    """Median and quartiles over snapshots, on the same per-level samples."""
    return {
        "median": float(np.median(samples)),
        "q25": float(np.quantile(samples, 0.25)),
        "q75": float(np.quantile(samples, 0.75)),
        "n_snapshots": int(samples.size),
    }


def frozen_scales(dataset: str, tasks: list[str]) -> tuple[dict[str, float], dict[str, list]]:
    """The contractual s_J per task, plus the spread across the NC fit sets."""
    payload = json.loads(SCALES.read_text())
    if dataset == "nc":
        scales = {task: float(payload["nc"][NC_SCALE_SEED][task]["sJ"]) for task in tasks}
        spread = {task: [float(payload["nc"][seed][task]["sJ"])
                         for seed in ("nc_seed0", "nc_seed101", "nc_seed202")]
                  for task in tasks}
        source = (f"configs/task_scales.json {NC_SCALE_SEED}: population std over the "
                  f"1201 fit frames, fixed before any test error is seen")
    else:
        scales = {task: float(payload["rdb"]["rdb_seed0"][task]["sJ"]) for task in tasks}
        spread = {task: [float(payload["rdb"]["rdb_seed0"][task]["sJ"])] for task in tasks}
        source = ("configs/task_scales.json rdb_seed0: population std over the 4040 "
                  "train+val frames stored with the checkpoint")
    return scales, {"source": source, "seed_spread": spread}


def dataset_curves(dataset: str, spec: dict) -> dict:
    fields = np.load(str(spec["data"]), mmap_mode="r")
    stride = int(spec["stride"])
    indices = list(range(0, fields.shape[0], stride))
    live, excluded = live_tasks(dataset)
    rows, _ = block_length(dataset, stride)

    values = None
    for position, index in enumerate(track(indices, label=f"{dataset} frames")):
        field = np.asarray(fields[index], dtype=np.float64)
        task_ids, matrix, _ = level_task_matrix(field, spec["quantities"])
        if values is None:
            keep = [task_ids.index(task) for task in live]
            names = [task_ids[k] for k in keep]
            values = np.empty((len(indices), len(LEVELS), len(names)))
        values[position] = matrix[:, keep]

    full = values[:, -1, :]
    local_scale = task_scale(full)
    scales, scale_note = frozen_scales(dataset, names)
    frozen = np.asarray([scales[task] for task in names], dtype=np.float64)
    damage = normalised_damage(values, frozen)
    damage_local = normalised_damage(values, local_scale)
    # |J_k - J_full| in physical units, for a reader who wants the raw error too.
    absolute = np.abs(values - full[:, None, :])

    curves = {}
    for column, task in enumerate(names):
        per_level = []
        for level_index, level in enumerate(LEVELS):
            per_level.append({
                "level": level,
                "k": level_index + 1,
                "e_absolute": interval(absolute[:, level_index, column], rows),
                "e_normalised": interval(damage[:, level_index, column], rows),
                "e_normalised_quantiles": quantiles(
                    damage[:, level_index, column]),
            })
        # k_first and k_stable describe a whole curve, snapshot by snapshot; they
        # are aggregated afterwards rather than being read off a single level.
        stopping = {}
        for tolerance in TOLERANCES:
            first = np.asarray([first_level_within(damage[snapshot, :, column], tolerance)
                                for snapshot in range(damage.shape[0])])
            stable = np.asarray([stable_level(damage[snapshot, :, column], tolerance)
                                 for snapshot in range(damage.shape[0])])
            stopping[f"tol{tolerance}"] = {
                "k_first_median": float(np.median(first)),
                "k_first_q90": float(np.quantile(first, 0.9)),
                "k_stable_median": float(np.median(stable)),
                "k_stable_q90": float(np.quantile(stable, 0.9)),
                "k_first_counts": {str(k): int((first == k).sum())
                                   for k in sorted(set(first.tolist()))},
                "k_stable_counts": {str(k): int((stable == k).sum())
                                    for k in sorted(set(stable.tolist()))},
                "fraction_never": float(np.mean(first == NEVER)),
                "fraction_first_differs_from_stable": float(np.mean(first != stable)),
            }
        curves[task] = {"s_J": float(frozen[column]),
                        "s_J_local": float(local_scale[column]),
                        "s_J_relative_difference": float(
                            abs(frozen[column] - local_scale[column])
                            / max(abs(frozen[column]), 1e-12)),
                        "levels": per_level,
                        "stopping_levels": stopping}
    return {
        "n_snapshots": int(values.shape[0]),
        "stride": stride,
        "block_length_rows": int(rows),
        "live_tasks": names,
        "excluded_tasks": excluded,
        "s_J": scale_note,
        "curves": curves,
        "_damage_local": damage_local,
    }


def cross_check(payload: dict) -> list[dict]:
    """Do the level means here agree with the check that stores them?"""
    if not CHECK.exists():
        return [{"dataset": "*", "status": "SKIP", "detail": "no sufficiency check to compare"}]
    check = json.loads(CHECK.read_text())["datasets"]
    rows = []
    for dataset, entry in payload["datasets"].items():
        reference = check.get(dataset, {}).get("sufficiency", {})
        damage_local = entry.pop("_damage_local", None)
        for task, curve in entry["curves"].items():
            stored = reference.get(task, {}).get(f"tol{TOLERANCES[0]}", {}).get("damage_by_level")
            if not stored:
                rows.append({"dataset": dataset, "task": task, "status": "SKIP",
                             "detail": "task absent from the check"})
                continue
            column = entry["live_tasks"].index(task)
            for level_index, level_entry in enumerate(curve["levels"]):
                if level_entry["level"] not in stored or damage_local is None:
                    continue
                mine = float(np.mean(damage_local[:, level_index, column]))
                difference = abs(mine - float(stored[level_entry["level"]]))
                rows.append({"dataset": dataset, "task": task, "level": level_entry["level"],
                             "status": "PASS" if difference < 1e-9 else "FAIL",
                             "detail": f"|difference| {difference:.3e}"})
            for tolerance in TOLERANCES:
                key = f"tol{tolerance}"
                reference_row = reference.get(task, {}).get(key, {})
                if "median_level" not in reference_row:
                    continue
                mine = curve["stopping_levels"][key]["k_first_median"]
                theirs = float(reference_row["median_level"])
                rows.append({"dataset": dataset, "task": task, "level": f"{key} median",
                             "status": "PASS" if abs(mine - theirs) < 1e-9 else "FAIL",
                             "detail": f"k_first median {mine:.3f} vs the stored table {theirs:.3f}"})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--datasets", nargs="+", default=["nc", "rdb"])
    args = parser.parse_args()

    started = time.time()
    print("== task truncation curves")
    print(f"  levels {LEVELS}, tolerances {TOLERANCES}, "
          f"{N_RESAMPLES} bootstrap resamples")

    payload = {
        "description": ("task value on every cumulative band truncation, in physical "
                        "units and divided by the frozen task scale s_J, with a "
                        "median and quartiles plus a percentile interval of the "
                        "mean over snapshots"),
        "config": {"wavelet": DEFAULT_WAVELET, "level": DEFAULT_LEVEL,
                   "mode": DEFAULT_MODE, "datasets": list(args.datasets),
                   "levels": list(LEVELS), "tolerances": list(TOLERANCES),
                   "aggregation": "task value per snapshot, then median and "
                                  "quartiles (e_normalised_quantiles) and the "
                                  "percentile interval of the mean "
                                  "(e_normalised)"},
        "convention": {
            "levels": list(LEVELS),
            "damage": "|J_k - J_full| / s_J, s_J = std of the task over snapshots "
                      "on the full field",
            "k_first": "smallest level whose damage is inside the tolerance",
            "k_stable": "smallest level from which every further level is inside",
            "monotonicity": "the task error is never forced monotone; the energy of "
                            "the reference field is the quantity that must be",
        },
        "datasets": {},
    }
    for dataset in args.datasets:
        spec = DATASETS[dataset]
        payload["datasets"][dataset] = dataset_curves(dataset, spec)
        entry = payload["datasets"][dataset]
        print(f"  {dataset}: {entry['n_snapshots']} snapshots, "
              f"{len(entry['live_tasks'])} live tasks, "
              f"{len(entry['excluded_tasks'])} excluded, "
              f"block {entry['block_length_rows']} rows")

    payload["cross_check"] = cross_check(payload)
    failures = [row for row in payload["cross_check"] if row["status"] == "FAIL"]
    payload["runtime_s"] = round(time.time() - started, 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    print("\n  k_first / k_stable (tol 0.05):")
    for dataset, entry in payload["datasets"].items():
        for task, curve in entry["curves"].items():
            stopping = curve["stopping_levels"]["tol0.05"]
            print(f"    {dataset:>4s} {task:<18s} s_J={curve['s_J']:>10.4f} "
                  f"k_first={stopping['k_first_median']:.1f} "
                  f"k_stable={stopping['k_stable_median']:.1f} "
                  f"differ={100 * stopping['fraction_first_differs_from_stable']:.0f}%")
    checked = sum(1 for row in payload["cross_check"] if row["status"] == "PASS")
    print(f"\n  cross-check against sufficiency_check: {checked} rows agree, "
          f"{len(failures)} disagree")
    if failures:
        for row in failures:
            print(f"    [FAIL] {row['dataset']} {row['task']} {row['level']}: {row['detail']}")
        return 1
    print(f"[OK] wrote {args.output.relative_to(ROOT)} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
