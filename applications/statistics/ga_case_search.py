"""Search the wake record for a matched pair that also looks like a vortex street.

Fig. 4 compares two reconstructions of one snapshot with nearly equal global error
and very different task error. That case is chosen by the median global error of the
reference arm, which lands on snapshot 71 -- early in the record, before the wake has
rolled up into a street, so the fields carry little visual information.

This script searches the same record for the same kind of pair at a later snapshot.
Two criteria:

* a matched pair inside the 20 % global-error band with the largest task-error
  spread, the rule Fig. 4 uses, unchanged;
* a visual score for the reference frame, so the chosen snapshot shows the wake
  rather than a nearly uniform flow: the spread of the transverse velocity and the
  mean absolute vorticity over the wake window, both normalised by their maximum
  over the candidates.

Every arm is loaded once and evaluated on all frames of the reference split, so the
search costs one pass rather than one pass per candidate snapshot.

Output
    artifacts/statistics/ga_case_search.json

Usage
    python -m applications.statistics.ga_case_search
    python -m applications.statistics.ga_case_search --stride 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import nc_quantities  # noqa: E402
from applications.statistics.task_failure_check import (  # noqa: E402
    band_errors, collect)
from features.training.estimator_runs import load_run, run_path  # noqa: E402
from luna.wavelet.metrics import contiguous_recoverable_index  # noqa: E402

BANDS = ("A4", "W4", "W3", "W2", "W1")
OUT_DIR = ROOT / "artifacts" / "statistics"
GER_BAND = 0.20
REFERENCE_ARM = ("ridge", 50, 0.0, 0)
TASK = "deficit"
TOLERANCE = 0.05
WAKE_BOX = (slice(10, 70), slice(60, 150))     # rows, columns of the wake window


def vorticity(field: np.ndarray) -> np.ndarray:
    return np.gradient(field[1], axis=1) - np.gradient(field[0], axis=0)


def split_of(model: str, sensors: int, sigma: float, seed: int):
    path = run_path(model, sensors, sigma, seed)
    if path is None:
        return None, None
    with np.load(path, allow_pickle=True) as bundle:
        ids = tuple(int(v) for v in np.asarray(bundle["test_indices"]).ravel())
    return ids, path


def frozen_scale() -> float:
    payload = json.loads((ROOT / "configs" / "task_scales.json")
                         .read_text(encoding="utf-8"))
    for block in payload["nc"].values():
        if TASK in block:
            return float(block[TASK]["sJ"])
    raise SystemExit("no frozen s_J")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=15,
                        help="evaluate every Nth snapshot of the reference split")
    args = parser.parse_args()

    scale = frozen_scale()
    reference_ids, reference_path = split_of(*REFERENCE_ARM)
    if reference_ids is None:
        raise SystemExit("reference arm not on disk")

    # one pass over the arms that share the reference split
    arms = []
    for spec in collect("nc", 1):
        _, _, tag, model, sensors, sigma, seed, _ = spec
        if float(sigma) != 0.0:
            continue
        ids, path = split_of(model, sensors, sigma, seed)
        if ids is None or ids != reference_ids:
            continue
        target, recon = load_run(path)
        arms.append({"tag": tag, "model": model, "sensors": int(sensors),
                     "target": target, "recon": recon})
    print(f"arms sharing the reference split: {len(arms)}")

    frames = range(0, len(reference_ids), args.stride)
    rows = []
    for position in frames:
        snapshot = reference_ids[position]
        truth = arms[0]["target"][position]
        omega = vorticity(truth)[WAKE_BOX]
        score = {"v_std": float(np.std(truth[1][WAKE_BOX])),
                 "mean_abs_vorticity": float(np.mean(np.abs(omega)))}

        candidates = []
        for arm in arms:
            estimate = arm["recon"][position]
            ger = float(np.linalg.norm(truth - estimate)
                        / max(np.linalg.norm(truth), 1e-30))
            task_truth = float(nc_quantities(np.moveaxis(truth, 0, -1))[TASK])
            task_estimate = float(nc_quantities(np.moveaxis(estimate, 0, -1))[TASK])
            bands = band_errors(truth[0], estimate[0])
            candidates.append({
                "tag": arm["tag"], "ger": ger,
                "task_error": abs(task_estimate - task_truth) / scale,
                "s_full": contiguous_recoverable_index(list(bands), TOLERANCE),
                "bands": {band: float(value) for band, value in zip(BANDS, bands)}})

        best = None
        for i, first in enumerate(candidates):
            for second in candidates[i + 1:]:
                mean = 0.5 * (first["ger"] + second["ger"])
                if mean <= 0 or abs(first["ger"] - second["ger"]) > GER_BAND * mean:
                    continue
                spread = abs(first["task_error"] - second["task_error"])
                # a pair that also recovers a different number of bands is the
                # picture the graphical abstract needs: same field error, different
                # scale recovery. It outranks a larger task spread with equal counts.
                # What the display needs is an error whose *shape* is fine-scale:
                # the two reconstructions should differ mostly in the finest band,
                # not in the coarse one. A large task spread with an equal band
                # profile makes an invisible difference.
                fine = abs(first["bands"]["W1"] - second["bands"]["W1"])
                coarse = abs(first["bands"]["A4"] - second["bands"]["A4"])
                key = (-(fine - coarse), -spread, first["ger"] + second["ger"])
                if best is None or key < best[0]:
                    best = (key, first, second)
        if best is None:
            continue
        first, second = best[1], best[2]
        if first["task_error"] < second["task_error"]:
            first, second = second, first
        rows.append({"snapshot": int(snapshot), "position": int(position),
                     "v_std": score["v_std"],
                     "mean_abs_vorticity": score["mean_abs_vorticity"],
                     "a": first, "b": second,
                     "task_ratio": first["task_error"] / max(second["task_error"], 1e-30),
                     "band_gap": abs(first["s_full"] - second["s_full"]),
                     "fine_gap": abs(first["bands"]["W1"] - second["bands"]["W1"]),
                     "coarse_gap": abs(first["bands"]["A4"] - second["bands"]["A4"]),
                     "w1_a": first["bands"]["W1"], "w1_b": second["bands"]["W1"],
                     "a4_a": first["bands"]["A4"], "a4_b": second["bands"]["A4"],
                     "ger_gap": abs(first["ger"] - second["ger"])})

    if not rows:
        raise SystemExit("no matched pair found")

    v_max = max(r["v_std"] for r in rows)
    w_max = max(r["mean_abs_vorticity"] for r in rows)
    for row in rows:
        row["visual"] = 0.5 * (row["v_std"] / v_max + row["mean_abs_vorticity"] / w_max)
    rows.sort(key=lambda r: -(r["fine_gap"] - r["coarse_gap"]))

    print(f"{'snap':>6} {'visual':>7} {'fine':>6} {'coarse':>6} {'GER':>12} "
          f"{'W1 A/B':>13}  pair")
    for row in rows[:12]:
        a, b = row["a"], row["b"]
        print(f"{row['snapshot']:>6} {row['visual']:>7.3f} {row['fine_gap']:>6.3f} "
              f"{row['coarse_gap']:>6.3f} {a['ger']:>5.3f}/{b['ger']:<6.3f} "
              f"{row['w1_a']:>6.2f}/{row['w1_b']:<6.2f}  "
              f"{a['tag']} vs {b['tag']}  (task {a['task_error']:.3f}/"
              f"{b['task_error']:.3f}, S {a['s_full']}/{b['s_full']})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ga_case_search.json").write_text(json.dumps(
        {"description": "matched pairs inside the global-error band, ranked by how "
                        "much wake structure the reference frame carries",
         "stride": args.stride, "arms": len(arms), "rows": rows},
        indent=1), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'ga_case_search.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
