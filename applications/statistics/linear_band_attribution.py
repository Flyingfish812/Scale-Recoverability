"""Signed per-band contributions to a linear task error, and how much they cancel.

For a linear functional J, the error of the task decomposes exactly over the bands:

    Delta J = J(u) - J(u_hat) = J(u - u_hat) = sum_b J(P_b (u - u_hat)) = sum_b c_b

That identity is the whole point: it turns "the field error is in the fine bands"
into "this band moved the task by this much, in this direction", and it can be
checked to round-off instead of argued about. It also gives the cancellation
coefficient

    kappa = |sum_b c_b| / sum_b |c_b|,

which is 1 when every band pushes the task the same way and near 0 when the bands
cancel. The submitted paper reported kappa near 0.61 on one wake task; it is a
post-hoc diagnostic of the error field, not a predictor.

Nonlinear tasks are excluded rather than approximated: for those, sum_b J(P_b e) is
not Delta J, and writing it as if it were would be the same class of error this
module exists to catch. They are listed in ``excluded`` with the reason.

Inputs
    one stored reconstruction per dataset (the budget cell named in ``CASES``)
Output
    artifacts/statistics/linear_band_attribution.json

Usage
    python -m applications.statistics.linear_band_attribution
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

from applications.statistics.sufficiency_audit import (  # noqa: E402
    nc_quantities,
    rdb_quantities,
)
from features.metrics.truncation import BANDS  # noqa: E402
from luna.core.constants import (  # noqa: E402
    DEFAULT_LEVEL,
    DEFAULT_MODE,
    DEFAULT_WAVELET,
)
from luna.core.progress import track  # noqa: E402
from luna.wavelet.transform import decompose_field_2d  # noqa: E402

# : The band projections come back as float32, so the identity holds to that
# : precision, the same 1e-6 the transform identities are held to elsewhere.
IDENTITY_TOLERANCE = 1e-6

OUTPUT = ROOT / "artifacts" / "statistics" / "linear_band_attribution.json"

# : Tasks whose functional is linear in the field, so the band decomposition is exact.
LINEAR = {
    "nc": ("deficit", "circulation"),
    "rdb": ("volume", "radial_moment"),
}

# : Why the others cannot be decomposed this way. Recorded in the artifact.
EXCLUDED = {
    "nc": {"enstrophy": "quadratic in the vorticity: sum_b J(P_b e) is not Delta J",
           "momentum_flux": "product of two field components: bilinear, not linear",
           "peak_vorticity": "maximum of a field: not additive over bands"},
    "rdb": {"front_radius": "retired under X-01; a threshold crossing, not a functional",
            "max_gradient": "appendix-only under X-03; a maximum of the gradient"},
}

# : One stored reconstruction per dataset, chosen as a mid-budget cell.
CASES = {
    "nc": {"data": ROOT / "data" / "cylinder2d_q1.npy",
           "payload": ROOT / "artifacts" / "pod_model_sweep_nc_seeded" / "mlp_n0020"
                      / "seed000" / "tests" / "s0000" / "test_raw.npz",
           "quantities": nc_quantities, "stride": 3, "arm": "mlp M=20 sigma=0 seed0"},
    "rdb": {"data": ROOT / "data" / "rdb_h5.npy",
            "payload": ROOT / "artifacts" / "pod_model_sweep_h5" / "mlp_n0020" / "seed000"
                       / "tests" / "s0000" / "test_raw.npz",
            "quantities": rdb_quantities, "stride": 5, "arm": "mlp M=20 sigma=0 seed0"},
}


def band_fields(error_field: np.ndarray) -> dict[str, np.ndarray]:
    """The band projections of a field, reassembled over the channels."""
    per_channel = [decompose_field_2d(np.ascontiguousarray(error_field[:, :, channel]))
                   for channel in range(error_field.shape[-1])]
    return {band: np.stack([np.asarray(per_channel[channel][band], dtype=np.float64)
                            for channel in range(error_field.shape[-1])], axis=-1)
            for band in BANDS}


def dataset_rows(dataset: str) -> dict:
    spec = CASES[dataset]
    target_all, prediction_all = load_fields(spec)
    quantities = spec["quantities"]
    linear = LINEAR[dataset]

    per_snapshot = {task: {"delta": [], "sum_c": [], "sum_abs": [], "residual": [],
                           "bands": {band: [] for band in BANDS}}
                    for task in linear}
    for position in track(range(target_all.shape[0]), label=f"{dataset} frames"):
        truth = target_all[position]
        estimate = prediction_all[position]
        error_field = truth - estimate
        truth_values = quantities(truth)
        estimate_values = quantities(estimate)
        bands = band_fields(error_field)
        contributions = {band: quantities(field) for band, field in bands.items()}
        for task in linear:
            delta = float(truth_values[task] - estimate_values[task])
            values = {band: float(contributions[band][task]) for band in BANDS}
            total = float(sum(values.values()))
            magnitude = float(sum(abs(value) for value in values.values()))
            per_snapshot[task]["delta"].append(delta)
            per_snapshot[task]["sum_c"].append(total)
            per_snapshot[task]["sum_abs"].append(magnitude)
            per_snapshot[task]["residual"].append(abs(total - delta))
            for band, value in values.items():
                per_snapshot[task]["bands"][band].append(value)

    rows = {}
    for task in linear:
        entry = per_snapshot[task]
        delta = np.asarray(entry["delta"])
        total = np.asarray(entry["sum_c"])
        magnitude = np.asarray(entry["sum_abs"])
        residual = np.asarray(entry["residual"])
        usable = magnitude > 1e-14
        kappa = np.where(usable, np.abs(total) / np.maximum(magnitude, 1e-30), np.nan)
        contribution = {band: float(np.mean(entry["bands"][band])) for band in BANDS}
        pooled = float(sum(abs(value) for value in contribution.values())) or 1.0
        # One frame, kept whole. The per-band means below are a population summary:
        # their sum is the mean of Delta J, not the Delta J of any frame, so a figure
        # that stacks them cannot claim the stack ends at a single task error. The
        # representative frame is the one whose |Delta J| is closest to the median,
        # and on it the five contributions sum to Delta J exactly.
        magnitude_delta = np.abs(delta)
        usable_delta = magnitude_delta > 1e-14
        candidate = np.where(usable_delta, magnitude_delta, np.inf)
        chosen = int(np.argmin(np.abs(candidate - np.median(candidate[np.isfinite(candidate)]))))
        values = {band: float(entry["bands"][band][chosen]) for band in BANDS}
        total = float(sum(values.values()))
        if abs(delta[chosen]) <= 0:
            raise SystemExit(f"{task}: the representative frame has a zero task error")
        normalised = {band: value / abs(delta[chosen]) for band, value in values.items()}
        frame_residual = abs(total - float(delta[chosen]))
        if frame_residual > IDENTITY_TOLERANCE:
            raise SystemExit(f"{task}: representative identity off by {frame_residual:.2e}")
        # The projections are float32, so the normalised sum is the sign to about
        # 1e-7 on a task error of 1e-2; the check is on that scale, not on 1e-9.
        if abs(sum(normalised.values()) - float(np.sign(delta[chosen]))) > 1e-5:
            raise SystemExit(f"{task}: normalised contributions do not sum to the sign")
        rows[task] = {
            "n_snapshots": int(delta.size),
            "identity_residual_max": float(residual.max()),
            "identity_residual_relative": float(residual.max()
                                                 / max(float(np.abs(delta).max()), 1e-30)),
            "kappa_median": float(np.nanmedian(kappa)),
            "kappa_q25": float(np.nanpercentile(kappa, 25)),
            "kappa_q75": float(np.nanpercentile(kappa, 75)),
            "mean_absolute_error": float(np.mean(np.abs(delta))),
            "band_share_of_absolute_contribution": {
                band: float(abs(value) / pooled) for band, value in contribution.items()},
            "mean_signed_contribution": contribution,
            "representative": {
                "frame_position": chosen,
                "delta": float(delta[chosen]),
                "contributions": values,
                "normalised": normalised,
                "identity_residual": frame_residual,
                "kappa": float(abs(total) / max(float(np.sum(np.abs(list(values.values())))), 1e-30)),
            },
        }
    return {"arm": spec["arm"], "stride": spec["stride"],
            "n_frames": int(target_all.shape[0]), "tasks": rows,
            "excluded": EXCLUDED[dataset]}


def load_fields(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Truth and reconstruction, in physical units and in the stored order.

    The payload stores channels first and the array on disk stores them last, so the
    reconstruction is transposed here; a silent broadcasting failure would otherwise
    subtract the wrong axes.
    """
    data = np.load(str(spec["data"]), mmap_mode="r")
    with np.load(spec["payload"], allow_pickle=True) as payload:
        indices = np.asarray(payload["test_indices"])
        prediction = np.asarray(payload["output_nchw"], dtype=np.float64)
    truth = np.asarray(data[indices], dtype=np.float64)
    # The stored payload is channels-first, the array on disk is channels-last. Both
    # have the same number of channels, so the test has to compare the grid axes,
    # not the channel count.
    if prediction.ndim == 4 and prediction.shape[2:] == truth.shape[1:3]:
        prediction = prediction.transpose(0, 2, 3, 1)
    if prediction.shape != truth.shape:
        raise ValueError(f"stored prediction {prediction.shape} does not match the field "
                         f"{truth.shape}; the channel axis is not where this code expects it")
    stride = spec["stride"]
    return truth[::stride], prediction[::stride]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    started = time.time()
    print("== signed per-band contributions to linear task errors")
    payload = {
        "description": ("c_b = J(P_b (u - u_hat)) for the linear tasks, with the identity "
                        "sum_b c_b = Delta J and the cancellation coefficient kappa"),
        "identity": "exact for a linear functional; the residual is asserted below",
        "config": {"wavelet": DEFAULT_WAVELET, "level": DEFAULT_LEVEL,
                   "mode": DEFAULT_MODE, "linear_tasks": sorted(LINEAR),
                   "excluded_tasks": sorted(EXCLUDED),
                   # The criterion is relative: the same absolute residual means
                   # different things for a task of size 1e-2 and one of size 1e2, so
                   # the gate divides by max |Delta J| before comparing.
                   "identity_tolerance_relative": IDENTITY_TOLERANCE,
                   "identity_tolerance_absolute": None,
                   "aggregation": "per-frame coefficient, then median and quartiles"},
        "datasets": {},
        "runtime_s": 0.0,
    }
    failures = []
    for dataset in CASES:
        entry = dataset_rows(dataset)
        payload["datasets"][dataset] = entry
        print(f"  {dataset}: {entry['n_frames']} frames, arm {entry['arm']}")
        for task, block in entry["tasks"].items():
            print(f"    {task:<14s} kappa {block['kappa_median']:.3f} "
                  f"[{block['kappa_q25']:.3f}, {block['kappa_q75']:.3f}]  "
                  f"identity residual {block['identity_residual_max']:.2e}")
            if block["identity_residual_relative"] > IDENTITY_TOLERANCE:
                failures.append((dataset, task, block["identity_residual_relative"]))

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    if failures:
        print(f"FAIL: identity residual above {IDENTITY_TOLERANCE:g} for {failures}")
        return 1
    print(f"[OK] wrote {args.output.relative_to(ROOT)} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
