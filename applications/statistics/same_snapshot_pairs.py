"""Equal-GER pairs taken from the *same* target snapshot.

``equal_ger_pairs`` matched reconstructions of *different* snapshots that happened
to have the same global error. That establishes that the global error does not pin
down the scale-resolved error across a dataset, but it does not establish the
stronger statement the paper needs:

    for one and the same reference field, two reconstructions with the same global
    error can retain different spatial structures.

This producer builds exactly that comparison from the per-snapshot record set.
Records are grouped by (training seed, snapshot index), so both members of a pair
are reconstructions of the same ground truth that were evaluated on the same test
split. Inside a group, pairs must differ in at least one of (estimator, sensor
count, noise level), agree in GER within a relative tolerance, and differ by at
least one band in S_full. Matching is one-to-one without reuse, greedily by
increasing GER gap, so a single reconstruction cannot support many claims.

Inputs
    artifacts/statistics/band_error_records.json
Output
    artifacts/statistics/same_snapshot_pairs.json

Usage
    python -m applications.statistics.same_snapshot_pairs
    python -m applications.statistics.same_snapshot_pairs --tolerance 0.02 --min-gap 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luna.core.constants import BANDS_CF  # noqa: E402

RECORDS = ROOT / "artifacts" / "statistics" / "band_error_records.json"
OUTPUT = ROOT / "artifacts" / "statistics" / "same_snapshot_pairs.json"

DEFAULT_TOLERANCE = 0.01
DEFAULT_MIN_GAP = 1
MAX_PAIRS_STORED = 200


def absolute_snapshot_map(records: list[dict]) -> dict:
    """Map every (run, local index) to the absolute snapshot id of the run.

    ``snapshot_index`` in the record set is the position inside that run's test
    block. Two runs can hold the same *set* of snapshots in a different order --
    the convolutional runs are stored unsorted while the POD-coefficient runs are
    sorted -- so grouping by the local position would pair reconstructions of
    different fields. The absolute id is the only safe key.
    """
    from features.training.estimator_runs import run_path

    cache: dict[tuple, np.ndarray | None] = {}
    mapping: dict[tuple, int | None] = {}
    for record in records:
        key = (record["model"], record["sensor_count"], record["noise_sigma"],
               record["training_seed"])
        if key not in cache:
            path = run_path(*key)
            cache[key] = (np.asarray(np.load(path, allow_pickle=True)["test_indices"],
                                     dtype=np.int64) if path is not None else None)
        indices = cache[key]
        local = int(record["snapshot_index"])
        mapping[(key, local)] = (int(indices[local])
                                 if indices is not None and local < indices.size else None)
    return mapping


def wilcoxon_summary(low: np.ndarray, high: np.ndarray) -> dict:
    """Paired comparison of the low-S_full and high-S_full members."""
    from scipy.stats import wilcoxon

    difference = high - low
    result = {
        "n_pairs": int(low.size),
        "median_low": float(np.median(low)),
        "median_high": float(np.median(high)),
        "median_difference": float(np.median(difference)),
        "mean_difference": float(np.mean(difference)),
    }
    if low.size and np.any(difference != 0):
        test = wilcoxon(high, low)
        result["wilcoxon_statistic"] = float(test.statistic)
        result["wilcoxon_p_value"] = float(test.pvalue)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--min-gap", type=int, default=DEFAULT_MIN_GAP)
    args = parser.parse_args()

    started = time.time()
    payload = json.loads(args.records.read_text(encoding="utf-8"))
    records = payload["records"]
    print(f"{len(records)} records, tolerance {args.tolerance:.0%}, min S_full gap {args.min_gap}")

    groups: dict[tuple, list[dict]] = {}
    skipped = 0
    mapping = absolute_snapshot_map(records)
    for record in records:
        key = (record["model"], record["sensor_count"], record["noise_sigma"],
               record["training_seed"])
        absolute = mapping.get((key, int(record["snapshot_index"])))
        if absolute is None:
            skipped += 1
            continue
        groups.setdefault((record["training_seed"], absolute), []).append(record)
    print(f"{len(records)} records grouped by absolute snapshot ({skipped} skipped)")

    pairs: list[dict] = []
    n_candidates = 0
    # The scale filter below is what *makes* the matched pairs differ by a band, so it
    # cannot also measure how often that happens. Count the population first: every
    # GER-matched pair between two different configurations on one snapshot, with no
    # condition on the scale count.
    population = {"n_pairs": 0, "n_differ": 0, "n_same": 0}
    for (seed, snapshot), group in groups.items():
        n = len(group)
        if n < 2:
            continue
        ger = np.array([r["global_error"] for r in group])
        s_full = np.array([r["s_full"] for r in group])
        gap = np.abs(ger[:, None] - ger[None, :])
        scale = np.maximum(ger[:, None], ger[None, :])
        band_gap = np.abs(s_full[:, None] - s_full[None, :])
        matched_only = (gap <= args.tolerance * scale) \
            & np.triu(np.ones_like(gap, dtype=bool), k=1)
        for i, j in zip(*np.where(matched_only)):
            keys_i = (group[i]["model"], group[i]["sensor_count"], group[i]["noise_sigma"])
            keys_j = (group[j]["model"], group[j]["sensor_count"], group[j]["noise_sigma"])
            if keys_i == keys_j:
                continue
            population["n_pairs"] += 1
            if band_gap[i, j] >= 1:
                population["n_differ"] += 1
            else:
                population["n_same"] += 1
        candidate = (gap <= args.tolerance * scale) & (band_gap >= args.min_gap)
        candidate &= np.triu(np.ones_like(candidate, dtype=bool), k=1)
        for i, j in zip(*np.where(candidate)):
            keys_i = (group[i]["model"], group[i]["sensor_count"], group[i]["noise_sigma"])
            keys_j = (group[j]["model"], group[j]["sensor_count"], group[j]["noise_sigma"])
            if keys_i == keys_j:
                continue                                 # same configuration: no comparison
            n_candidates += 1
            pairs.append({
                "seed": int(seed), "snapshot": int(snapshot),
                "relative_gap": float(gap[i, j] / max(scale[i, j], 1e-30)),
                "i": i, "j": j, "_group": group,
            })

    pairs.sort(key=lambda item: item["relative_gap"])
    used: set[tuple[int, int, int]] = set()
    matched: list[dict] = []
    for pair in pairs:
        group = pair.pop("_group")
        left_id = (pair["seed"], pair["snapshot"], pair["i"])
        right_id = (pair["seed"], pair["snapshot"], pair["j"])
        if left_id in used or right_id in used:
            continue
        used.add(left_id)
        used.add(right_id)
        left, right = group[pair["i"]], group[pair["j"]]
        if left["s_full"] < right["s_full"]:
            low, high = left, right
        else:
            low, high = right, left
        matched.append({
            "seed": pair["seed"],
            "snapshot": pair["snapshot"],
            "relative_ger_gap": pair["relative_gap"],
            "low": {key: low[key] for key in ("model", "sensor_count", "noise_sigma",
                                              "global_error", "s_full")},
            "high": {key: high[key] for key in ("model", "sensor_count", "noise_sigma",
                                                "global_error", "s_full")},
            "band_total_low": {b: low["band_errors"][b]["total"] for b in BANDS_CF},
            "band_total_high": {b: high["band_errors"][b]["total"] for b in BANDS_CF},
            "band_truncation_low": {b: low["band_errors"][b]["truncation"] for b in BANDS_CF},
            "band_truncation_high": {b: high["band_errors"][b]["truncation"] for b in BANDS_CF},
        })

    population["rate_differ"] = (population["n_differ"] / population["n_pairs"]
                                  if population["n_pairs"] else None)
    population["definition"] = (
        "all GER-matched pairs (|dGER| <= tolerance * max(GER)) between two different "
        "configurations on the same snapshot, with NO condition on the scale count; "
        "this is the denominator the matched pairs themselves cannot provide")
    print(f"candidate pairs {n_candidates}, one-to-one matched {len(matched)}; "
          f"GER-matched population {population['n_pairs']} of which "
          f"{population['n_differ']} differ by >= 1 band "
          f"({population['rate_differ']:.3f})")
    if not matched:
        print("no same-snapshot pair satisfies the criteria")
        result = {
            "description": "equal-GER pairs on the same target snapshot",
            "config": {"tolerance": args.tolerance, "min_s_full_gap": args.min_gap},
            "n_candidates": n_candidates, "n_pairs": 0, "pairs": [],
            "scale_gap_population": population,
        }
        args.output.write_text(json.dumps(result), encoding="utf-8")
        return 1

    tests = {}
    for band in BANDS_CF:
        low = np.array([p["band_total_low"][band] for p in matched])
        high = np.array([p["band_total_high"][band] for p in matched])
        tests[f"{band}_total"] = wilcoxon_summary(low, high)
    for band in BANDS_CF:
        low = np.array([p["band_truncation_low"][band] for p in matched])
        high = np.array([p["band_truncation_high"][band] for p in matched])
        tests[f"{band}_truncation"] = wilcoxon_summary(low, high)

    composition = Counter(
        f"{p['low']['model']}-{p['high']['model']}" for p in matched)
    pair_gap = Counter(
        f"{p['low']['s_full']}->{p['high']['s_full']}" for p in matched)
    print("  model composition:", dict(composition.most_common(8)))
    print("  quoted for the paper:")
    for label in ("W1_total", "W3_total", "A4_total", "W1_truncation"):
        row = tests[label]
        print(f"    {label}: median low {row['median_low']:.4f} high {row['median_high']:.4f} "
              f"p={row.get('wilcoxon_p_value', float('nan')):.2e}")

    result = {
        "description": "equal-GER pairs matched within one target snapshot",
        "scale_gap_population": population,
        "config": {
            "tolerance": args.tolerance,
            "min_s_full_gap": args.min_gap,
            "one_to_one_no_reuse": True,
            "matched_metric": "global_error of band_error_records.json",
            "grouping": "(training_seed, absolute snapshot id)",
            "requirement": "different (model, sensor_count, noise_sigma)",
            "note": "absolute ids are recovered from each run's test_indices because the "
                    "convolutional runs store their test blocks unsorted",
        },
        "n_records": len(records),
        "n_groups": len(groups),
        "n_candidates": n_candidates,
        "n_pairs": len(matched),
        "model_composition": dict(composition),
        "s_full_transitions": dict(pair_gap),
        "tests": tests,
        "pairs": matched[:MAX_PAIRS_STORED],
        "runtime_s": round(time.time() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {args.output.relative_to(ROOT)} ({result['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
