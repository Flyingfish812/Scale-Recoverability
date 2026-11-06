"""Band energy distribution of the reference fields: how much of the field sits where.

For every snapshot of a dataset the field is split into its five bands and each
band's share of that snapshot's energy is recorded,

    omega_b = ||P_b u||^2 / ||u||^2,

then summarised across snapshots. This is the number that says whether a scale
axis is even worth reporting: if the coarsest band holds 97 percent of the energy,
then a representation can look excellent while carrying none of the motion the
tasks are defined on.

The cumulative form is what a scale requirement is compared against, so both are
written: the per-band share (which sums to one over the five bands) and the
cumulative share of the first k bands (which is non-decreasing and ends at one).
Both invariants are asserted here rather than left to a reader.

Inputs
    data/{cylinder2d_q1,rdb_h5}.npy, via the frame specification in
    applications.statistics.sufficiency_audit.DATASETS
Output
    artifacts/statistics/band_energy_quantiles.json

Usage
    python -m applications.statistics.band_energy_quantiles
"""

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

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import DATASETS  # noqa: E402
from features.metrics.truncation import (  # noqa: E402
    BANDS,
    cumulative_bands,
    cumulative_energy_fraction,
)
from luna.core.constants import (  # noqa: E402
    DEFAULT_LEVEL,
    DEFAULT_MODE,
    DEFAULT_WAVELET,
)
from luna.core.progress import track  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "band_energy_quantiles.json"

# : Quantiles reported for every band. The median and the 5-95 band are what a
# : figure can show without hiding the spread.
QUANTILES = (5, 25, 50, 75, 95)


def summarise(values: np.ndarray) -> dict:
    """Order statistics of one series across snapshots."""
    values = np.asarray(values, dtype=np.float64)
    summary = {"mean": float(values.mean()), "std": float(values.std()),
               "min": float(values.min()), "max": float(values.max()),
               "n": int(values.size)}
    for q in QUANTILES:
        summary[f"q{q:02d}"] = float(np.percentile(values, q))
    return summary


def dataset_bands(dataset: str, spec: dict) -> dict:
    fields = np.load(str(spec["data"]), mmap_mode="r")
    stride = int(spec["stride"])
    indices = list(range(0, fields.shape[0], stride))

    per_band = np.empty((len(indices), len(BANDS)), dtype=np.float64)
    for position, index in enumerate(track(indices, label=f"{dataset} frames")):
        field = np.asarray(fields[index], dtype=np.float64)
        _, energies = cumulative_bands(field)
        total = float(energies.sum())
        per_band[position] = energies / total if total > 0 else np.nan

    cumulative = cumulative_energy_fraction(per_band)

    # The five shares are exclusive parts of one whole, so each snapshot must add
    # up to one; a violation here means a band was counted twice or dropped.
    row_sums = per_band.sum(axis=1)
    rows_ok = bool(np.allclose(row_sums, 1.0, atol=1e-9))
    monotone = bool(np.all(np.diff(cumulative, axis=1) >= -1e-12))
    ends_at_one = bool(np.allclose(cumulative[:, -1], 1.0, atol=1e-9))

    return {
        "n_snapshots": int(len(indices)),
        "stride": stride,
        "bands": list(BANDS),
        "per_band": {band: summarise(per_band[:, k]) for k, band in enumerate(BANDS)},
        "cumulative": {f"first_{k + 1}_bands": summarise(cumulative[:, k])
                       for k in range(len(BANDS))},
        "invariants": {
            "per_snapshot_shares_sum_to_one": rows_ok,
            "worst_row_sum_deviation": float(np.max(np.abs(row_sums - 1.0))),
            "cumulative_non_decreasing": monotone,
            "cumulative_ends_at_one": ends_at_one,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--datasets", nargs="+", default=["nc", "rdb"])
    args = parser.parse_args()

    started = time.time()
    print("== band energy distribution of the reference fields")
    payload = {
        "description": "share of the field energy carried by each band, per snapshot",
        "config": {"wavelet": DEFAULT_WAVELET, "level": DEFAULT_LEVEL,
                   "mode": DEFAULT_MODE, "datasets": list(args.datasets),
                   "aggregation": "per-snapshot share, then quantiles over frames"},
        "definition": ("omega_b = ||P_b u||^2 / ||u||^2 with P_b the db2 level-4 "
                       "periodised band projector; the cumulative entry is the share "
                       "of the first k bands"),
        "datasets": {},
    }
    failures = []
    for dataset in args.datasets:
        entry = dataset_bands(dataset, DATASETS[dataset])
        payload["datasets"][dataset] = entry
        marks = entry["invariants"]
        print(f"  {dataset}: {entry['n_snapshots']} snapshots")
        for band, summary in entry["per_band"].items():
            print(f"    {band:>3s} median {100 * summary['q50']:6.2f}% "
                  f"[{100 * summary['q05']:6.2f}, {100 * summary['q95']:6.2f}]")
        if not (marks["per_snapshot_shares_sum_to_one"]
                and marks["cumulative_non_decreasing"]
                and marks["cumulative_ends_at_one"]):
            failures.append(dataset)
            print(f"    [FAIL] invariants {marks}")

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    if failures:
        print(f"FAIL: invariants violated for {failures}")
        return 1
    print(f"[OK] wrote {args.output.relative_to(ROOT)} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
