"""Same-snapshot, equal-GER pairs: how different are their *task* errors?"""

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

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_check import nc_quantities  # noqa: E402
from features.training.estimator_runs import load_run, run_path  # noqa: E402

RECORDS = ROOT / "artifacts" / "statistics" / "band_error_records.json"
OUTPUT = ROOT / "artifacts" / "statistics" / "paired_task_error.json"

TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
MODELS = (("mlp", (0, 101, 202)), ("ridge", (0,)), ("gappy", (0,)))
SENSORS = (10, 15, 20, 30, 50)
SIGMAS = (0.0, 0.001, 0.01, 0.1)
DEFAULT_TOLERANCE = 0.01
TASK_TOLERANCE = 0.02
BLOCK = 62
BOOTSTRAP = 2000
SEED = 20260806
ECD_GRID = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)


def load_scales(seed: int) -> dict:
    frozen = json.loads((ROOT / "configs" / "task_scales.json")
                        .read_text(encoding="utf-8"))
    entry = frozen.get("nc", {}).get(f"nc_seed{seed}") or {}
    return {name: float((entry.get(name) or {}).get("sJ") or 0.0)
            for name in TASKS}


def record_index(records: list[dict]) -> dict:
    """(model, M, sigma, seed, snapshot_index) -> (global_error, s_full)."""
    index = {}
    for record in records:
        if record["model"] not in {name for name, _ in MODELS}:
            continue
        key = (record["model"], int(record["sensor_count"]),
               float(record["noise_sigma"]), int(record["training_seed"]),
               int(record["snapshot_index"]))
        index[key] = (float(record["global_error"]), int(record["s_full"]))
    return index


def run_task_errors(path: Path, scales: dict) -> tuple[np.ndarray, np.ndarray]:
    """Absolute snapshot ids and per-frame task errors, in units of s_J."""
    target, recon = load_run(path)
    data = np.load(path, allow_pickle=True)
    frames = np.asarray(data["test_indices"], dtype=np.int64)
    errors = np.zeros((target.shape[0], len(TASKS)))
    for frame in range(target.shape[0]):
        truth = np.moveaxis(np.asarray(target[frame], dtype=np.float64), 0, -1)
        estimate = np.moveaxis(np.asarray(recon[frame], dtype=np.float64), 0, -1)
        truth_values = nc_quantities(truth)
        estimate_values = nc_quantities(estimate)
        for index, name in enumerate(TASKS):
            scale = scales[name]
            if not scale:
                errors[frame, index] = np.nan
                continue
            errors[frame, index] = (estimate_values[name] - truth_values[name]) / scale
    return frames, errors


def build_groups(index: dict, scales: dict) -> dict:
    """(seed, absolute snapshot) -> list of records with their task errors."""
    groups: dict = {}
    missing = []
    for model, seeds in MODELS:
        for sensors in SENSORS:
            for sigma in SIGMAS:
                for seed in seeds:
                    path = run_path(model, sensors, sigma, seed)
                    if path is None:
                        missing.append(f"{model}_M{sensors}_s{sigma}_seed{seed}")
                        continue
                    frames, errors = run_task_errors(path, scales)
                    for position, snapshot in enumerate(frames):
                        key = (model, sensors, sigma, seed, position)
                        if key not in index:
                            continue
                        ger, s_full = index[key]
                        groups.setdefault((seed, int(snapshot)), []).append(
                            {"model": model, "sensors": sensors,
                             "sigma": sigma, "ger": ger, "s_full": s_full,
                             "e": errors[position].copy()})
    if missing:
        print(f"  [warn] {len(missing)} runs absent, first: {missing[:4]}")
    return groups


def match_group(members: list[dict], tolerance: float) -> list[tuple]:
    """One-to-one pairs inside one snapshot, greedy by increasing GER gap."""
    n = len(members)
    if n < 2:
        return []
    ger = np.array([m["ger"] for m in members], dtype=np.float64)
    candidates = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            same_config = (members[i]["model"] == members[j]["model"]
                           and members[i]["sensors"] == members[j]["sensors"]
                           and members[i]["sigma"] == members[j]["sigma"])
            if same_config:
                continue
            gap = abs(ger[i] - ger[j])
            if gap <= tolerance * max(ger[i], ger[j]):
                candidates.append((gap, i, j))
    candidates.sort()
    used = set()
    pairs = []
    for gap, i, j in candidates:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        pairs.append((i, j))
    return pairs


def all_pairs(members: list[dict], tolerance: float) -> list[tuple]:
    """Every tolerated pair, with reuse -- the population denominator."""
    n = len(members)
    ger = np.array([m["ger"] for m in members], dtype=np.float64)
    pairs = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            if (members[i]["model"] == members[j]["model"]
                    and members[i]["sensors"] == members[j]["sensors"]
                    and members[i]["sigma"] == members[j]["sigma"]):
                continue
            gap = abs(ger[i] - ger[j])
            if gap <= tolerance * max(ger[i], ger[j]):
                pairs.append((i, j))
    return pairs


def summarise(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"n": 0}
    return {"n": int(values.size),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "q25": float(np.quantile(values, 0.25)),
            "q75": float(np.quantile(values, 0.75)),
            "q90": float(np.quantile(values, 0.90)),
            "q95": float(np.quantile(values, 0.95)),
            "max": float(np.max(values)),
            "share_above": {str(t): float(np.mean(values > t))
                            for t in (0.01, 0.02, 0.05, 0.10, 0.20)}}


def bootstrap(series: np.ndarray, clusters: np.ndarray, statistic) -> dict:
    point = float(statistic(series))
    unique = np.unique(clusters)
    if unique.size < 4:
        return {"point": point, "low": None, "high": None, "n_blocks": int(unique.size)}
    rng = np.random.default_rng(SEED)
    buckets = [series[clusters == block] for block in unique]
    draws = np.empty(BOOTSTRAP)
    for draw in range(BOOTSTRAP):
        pick = rng.integers(0, unique.size, unique.size)
        draws[draw] = statistic(np.concatenate([buckets[p] for p in pick]))
    return {"point": point,
            "low": float(np.quantile(draws, 0.025)),
            "high": float(np.quantile(draws, 0.975)),
            "n_blocks": int(unique.size)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--task-tolerance", type=float, default=TASK_TOLERANCE)
    args = parser.parse_args()

    started = time.time()
    records = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    index = record_index(records)
    print(f"  {len(index)} POD records of {len(records)} total")

    scales = {seed: load_scales(seed) for seed in (0, 101, 202)}
    groups = {}
    for seed in (0, 101, 202):
        print(f"  computing task errors for seed {seed}")
        groups.update(build_groups({k: v for k, v in index.items() if k[3] == seed},
                                   scales[seed]))

    population_pairs = 0
    population_differ = 0
    matched: list[tuple] = []
    for (seed, snapshot), members in groups.items():
        candidates = all_pairs(members, args.tolerance)
        population_pairs += len(candidates)
        population_differ += sum(1 for i, j in candidates
                                 if members[i]["s_full"] != members[j]["s_full"])
        for i, j in match_group(members, args.tolerance):
            matched.append((seed, snapshot, members[i], members[j]))
    print(f"  population {population_pairs} pairs, "
          f"{population_differ} with different S_full "
          f"({100.0 * population_differ / max(population_pairs, 1):.1f} %)")
    print(f"  one-to-one matched subset {len(matched)} pairs")

    clusters = np.array([snapshot // BLOCK for _, snapshot, _, _ in matched],
                        dtype=np.int64)
    tasks = {}
    for index_task, name in enumerate(TASKS):
        delta = np.array([abs(a["e"][index_task] - b["e"][index_task])
                          for _, _, a, b in matched], dtype=np.float64)
        delta = delta[np.isfinite(delta)]
        fail_a = np.array([abs(a["e"][index_task]) > args.task_tolerance
                           for _, _, a, b in matched])
        fail_b = np.array([abs(b["e"][index_task]) > args.task_tolerance
                           for _, _, a, b in matched])
        keep = np.isfinite([abs(a["e"][index_task] - b["e"][index_task])
                            for _, _, a, b in matched])
        discordant = (fail_a != fail_b)[keep].astype(np.float64)
        s_full_differ = np.array([a["s_full"] != b["s_full"]
                                  for _, _, a, b in matched])[keep]
        ecd = {str(t): float(np.mean(delta <= t)) for t in ECD_GRID}
        tasks[name] = {
            "delta": summarise(delta),
            "ecd": ecd,
            "pass_fail_discordance": float(np.mean(discordant)),
            "discordance_interval": bootstrap(discordant, clusters[keep], np.mean),
            "median_interval": bootstrap(delta, clusters[keep], np.median),
            "share_pairs_with_different_s_full": float(np.mean(s_full_differ)),
            "share_pairs_different_s_and_delta_above_tol": float(
                np.mean((s_full_differ > 0) & (delta > args.task_tolerance))),
        }
        print(f"  {name:<14s} median {np.median(delta):.4f}  q90 "
              f"{np.quantile(delta, 0.9):.4f}  discordance "
              f"{100 * np.mean(discordant):.1f} %")

    payload = {
        "description": "task-error difference inside equal-GER same-snapshot "
                       "pairs, POD estimators only",
        "config": {"tolerance": args.tolerance, "task_tolerance": args.task_tolerance,
                   "models": [name for name, _ in MODELS],
                   "seeds": {"mlp": [0, 101, 202], "ridge": [0], "gappy": [0]},
                   "sensors": list(SENSORS), "sigmas": list(SIGMAS),
                   "matched_metric": "global_error of band_error_records.json",
                   "grouping": "(training_seed, absolute snapshot id)",
                   "matching": "one-to-one greedy by GER gap, no reuse",
                   "tolerance_meaning": "|dGER| <= tolerance * max(GER)",
                   "denominator": "frozen s_J of nc_seed0/101/202 of that seed",
                   "interval": f"physical blocks floor(frame/{BLOCK}), "
                               f"{BOOTSTRAP} draws, seed {SEED}"},
        "population": {"n_pairs": int(population_pairs),
                       "n_differ_s_full": int(population_differ),
                       "rate_differ_s_full": (float(population_differ)
                                              / max(population_pairs, 1))},
        "matched": {"n_pairs": int(len(matched)),
                    "n_snapshots": int(len({s for _, s, _, _ in matched})),
                    "n_blocks": int(len(set(clusters.tolist())))},
        "tasks": tasks,
        "runtime_s": 0.0,
    }
    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[OK] wrote {args.output} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
