"""Band errors and scale counts of the streamwise and transverse components, arm by arm."""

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

from applications.config import get_config  # noqa: E402
from features.metrics.truncation import BANDS  # noqa: E402
from features.training.estimator_runs import load_run, run_path, snapshot_indices  # noqa: E402
from luna.wavelet.metrics import compute_S_full  # noqa: E402
from luna.wavelet.transform import decompose_field_2d  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "component_contrast.json"
BUNDLE = ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz"
DATA = ROOT / "data" / "cylinder2d_q1.npy"

#: Arms of the table: name, estimator, sensor count, seed, noise level.
ARMS = (
    ("MLP, M=20", "mlp", 20, 0, 0.0),
    ("MLP, M=50", "mlp", 50, 0, 0.0),
    ("Ridge, M=20", "ridge", 20, 0, 0.0),
    ("Gappy POD, M=50", "gappy", 50, 0, 0.0),
)
COMPONENTS = ("streamwise", "transverse")
RANK = 128


def band_errors(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    """Relative error of every band of one two-dimensional field."""
    truth = decompose_field_2d(np.ascontiguousarray(reference))
    guess = decompose_field_2d(np.ascontiguousarray(estimate))
    errors = {}
    for band in BANDS:
        reference_band = np.asarray(truth[band], dtype=np.float64)
        difference = np.asarray(guess[band], dtype=np.float64) - reference_band
        errors[band] = float(np.linalg.norm(difference)
                             / max(float(np.linalg.norm(reference_band)), 1e-30))
    return errors


def summarise(truth: np.ndarray, recon: np.ndarray, cfg) -> dict[str, dict]:
    """Mean band errors and mean scale count of each component of a run."""
    summary = {}
    for channel, name in enumerate(COMPONENTS):
        per_band = {band: [] for band in BANDS}
        counts = []
        for frame in range(truth.shape[0]):
            reference = truth[frame, channel]
            estimate = recon[frame, channel]
            for band, value in band_errors(reference, estimate).items():
                per_band[band].append(value)
            counts.append(int(compute_S_full(reference, estimate, cfg.tau,
                                             cfg.wavelet_family, cfg.wavelet_level,
                                             cfg.wavelet_mode)))
        summary[name] = {
            "bands": {band: float(np.mean(values)) for band, values in per_band.items()},
            "mean_s_full": float(np.mean(counts)),
        }
    return summary


def projection_reference(indices: np.ndarray, cfg) -> dict[str, dict]:
    """The rank-128 projection of the same test snapshots."""
    bundle = np.load(str(BUNDLE), allow_pickle=True)
    mean = np.asarray(bundle["mean_field"], dtype=np.float64)
    basis = np.asarray(bundle["pod_basis"], dtype=np.float64)
    coefficients = np.asarray(bundle["coefficients"], dtype=np.float64)
    data = np.load(str(DATA), mmap_mode="r")
    truth = np.asarray(data[np.asarray(indices)], dtype=np.float64)
    rebuilt = np.empty_like(truth)
    for position, index in enumerate(indices):
        rebuilt[position] = mean + np.tensordot(coefficients[int(index), :RANK],
                                                basis[:RANK], axes=(0, 0))
    return summarise(truth.transpose(0, 3, 1, 2), rebuilt.transpose(0, 3, 1, 2), cfg)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    cfg = get_config()
    started = time.time()
    payload = {
        "description": ("relative band error and consecutive band count of the streamwise "
                        "and transverse components at the paper tolerance"),
        "config": {"dataset": "nc", "tau": cfg.tau, "wavelet": cfg.wavelet_family,
                   "level": cfg.wavelet_level, "mode": cfg.wavelet_mode,
                   "rank": RANK, "noise_sigma": 0.0, "seed": 0,
                   "aggregation": "per-frame relative band error, then mean over frames",
                   "count_component": "each component counted on its own field"},
        "arms": {},
        "runtime_s": 0.0,
    }

    first_path = run_path("mlp", 20, 0.0, 0)
    if first_path is None:
        raise SystemExit("missing run: mlp_n0020 seed000")
    payload["frame_set"] = [int(v) for v in snapshot_indices(first_path)]
    payload["arms"]["Rank-128 projection"] = projection_reference(
        np.asarray(payload["frame_set"]), cfg)
    for name, model, sensors, seed, sigma in ARMS:
        path = run_path(model, sensors, sigma, seed)
        if path is None:
            raise SystemExit(f"missing run: {model} n{sensors:04d} seed{seed:03d}")
        truth, recon = load_run(path)
        payload["arms"][name] = summarise(truth, recon, cfg)
        counts = " ".join(f"{component} {block['mean_s_full']:.2f}"
                          for component, block in payload["arms"][name].items())
        print(f"  {name:18s} {counts}")

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[OK] wrote {args.output.relative_to(ROOT)} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
