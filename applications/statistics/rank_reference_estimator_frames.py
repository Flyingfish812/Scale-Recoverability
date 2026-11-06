"""The rank-truncation reference recomputed on the frames the estimators are scored on.

The submitted Table 1 mixes two frame sets: the estimator rows come from each
arm's own 300-frame test split, while the POD reference row comes from the
contiguous block 1201-1500. That is I-02, and it means the reference row and the
estimator rows of one table are not measured on the same snapshots.

This producer removes the mismatch by computing the same quantity - per-band
truncation error at rank r, and the scale count it implies - on the estimator test
frames of a named split, and prints it beside the block-based reference so the size
of the mismatch is visible instead of being argued about.

Inputs
    artifacts/pod_bases/<dataset>/pod_base_bundle.npz,
    data/{cylinder2d_q1,rdb_h5}.npy,
    the frozen test indices of the estimator payload,
    artifacts/statistics/truncation_reference_audit.json (the block-based side)
Output
    artifacts/statistics/rank_reference_estimator_frames.json

Usage
    python -m applications.statistics.rank_reference_estimator_frames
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

from applications.config import get_config  # noqa: E402
from features.metrics.truncation import BANDS  # noqa: E402
from luna.core.constants import (  # noqa: E402
    DEFAULT_LEVEL,
    DEFAULT_MODE,
    DEFAULT_WAVELET,
)
from luna.core.progress import track  # noqa: E402
from luna.wavelet.metrics import compute_S_full  # noqa: E402
from luna.wavelet.transform import decompose_field_2d  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "rank_reference_estimator_frames.json"
AUDIT = ROOT / "artifacts" / "statistics" / "truncation_reference_audit.json"

# : Ranks quoted by the manuscript's rank audit.
RANKS = (16, 32, 64, 128)

# : The payload that defines "the frames the estimators are scored on", per dataset.
FROZEN_FRAMES = {
    "nc": ROOT / "artifacts" / "pod_model_sweep_nc_seeded" / "mlp_n0020" / "seed000"
          / "tests" / "s0000" / "test_raw.npz",
    "rdb_h5": ROOT / "artifacts" / "pod_model_sweep_h5" / "mlp_n0020" / "seed000"
              / "tests" / "s0000" / "test_raw.npz",
}

BUNDLES = {
    "nc": ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz",
    "rdb_h5": ROOT / "artifacts" / "pod_bases" / "rdb_h5" / "pod_base_bundle.npz",
}
DATA = {"nc": ROOT / "data" / "cylinder2d_q1.npy", "rdb_h5": ROOT / "data" / "rdb_h5.npy"}


def band_errors(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    """Relative error of each band, on the streamwise component."""
    truth = decompose_field_2d(np.ascontiguousarray(reference[:, :, 0]))
    guess = decompose_field_2d(np.ascontiguousarray(estimate[:, :, 0]))
    errors = {}
    for band in BANDS:
        reference_band = np.asarray(truth[band], dtype=np.float64)
        difference = np.asarray(guess[band], dtype=np.float64) - reference_band
        denominator = float(np.linalg.norm(reference_band))
        errors[band] = float(np.linalg.norm(difference) / max(denominator, 1e-30))
    return errors


def dataset_reference(dataset: str, cfg) -> dict:
    bundle = np.load(str(BUNDLES[dataset]), allow_pickle=True)
    mean = np.asarray(bundle["mean_field"], dtype=np.float64)
    basis = np.asarray(bundle["pod_basis"], dtype=np.float64)
    coefficients = np.asarray(bundle["coefficients"], dtype=np.float64)
    with np.load(FROZEN_FRAMES[dataset], allow_pickle=True) as payload:
        indices = np.asarray(payload["test_indices"])
    data = np.load(str(DATA[dataset]), mmap_mode="r")

    table = {}
    for rank in RANKS:
        per_band = {band: [] for band in BANDS}
        counts = []
        for index in track(indices, label=f"{dataset} r{rank}", min_interval=1.0):
            truth = np.asarray(data[int(index)], dtype=np.float64)
            rebuilt = mean + np.tensordot(coefficients[int(index), :rank],
                                          basis[:rank], axes=(0, 0))
            for band, value in band_errors(truth, rebuilt).items():
                per_band[band].append(value)
            counts.append(int(compute_S_full(truth[:, :, 0], rebuilt[:, :, 0], cfg.tau,
                                             cfg.wavelet_family, cfg.wavelet_level,
                                             cfg.wavelet_mode)))
        table[str(rank)] = {
            "bands": {band: {"mean": float(np.mean(values)), "q95": float(np.percentile(values, 95))}
                      for band, values in per_band.items()},
            "mean_s_full": float(np.mean(counts)),
            "all_bands_pass_mean": bool(all(np.mean(values) <= cfg.tau
                                            for values in per_band.values())),
        }
    return {"n_frames": int(indices.size),
            "frame_set": str(FROZEN_FRAMES[dataset].relative_to(ROOT)),
            "ranks": table}


def block_reference(dataset: str) -> dict | None:
    """The block-based numbers already published, for the side-by-side."""
    if not AUDIT.exists():
        return None
    payload = json.loads(AUDIT.read_text(encoding="utf-8"))
    for summary in payload.get("summaries", []):
        if summary.get("dataset") != dataset:
            continue
        table = summary.get("table") or {}
        if "128" not in table:
            return None
        return {"mean_s_full": table["128"].get("mean_s_full"),
                "bands": {band: block.get("mean")
                          for band, block in (table["128"].get("bands") or {}).items()
                          if isinstance(block, dict)}}
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--datasets", nargs="+", default=["nc", "rdb_h5"])
    args = parser.parse_args()

    cfg = get_config()
    started = time.time()
    print("== rank reference on the estimator frames")
    payload = {
        "description": ("per-band truncation error and scale count at four POD ranks, "
                        "computed on the frames the estimators are scored on"),
        "purpose": "removes the frame-set mismatch of I-02 from the Table 1 reference row",
        "reference_side": "block 1201-1500 for NC and 4040-4339 for RDB, from the audit",
        "config": {"wavelet": DEFAULT_WAVELET, "level": DEFAULT_LEVEL,
                   "mode": DEFAULT_MODE, "ranks": [8, 32, 128],
                   "frames": "the estimator test frames of the scored arm",
                   "aggregation": "per-band relative error per frame, then mean and q95"},
        "datasets": {},
        "runtime_s": 0.0,
    }
    for dataset in args.datasets:
        entry = dataset_reference(dataset, cfg)
        entry["block_reference"] = block_reference(dataset)
        payload["datasets"][dataset] = entry
        print(f"  {dataset}: {entry['n_frames']} estimator frames")
        for rank, block in entry["ranks"].items():
            moved = ""
            if entry["block_reference"] and rank == "128":
                old = entry["block_reference"]["mean_s_full"]
                new = block["mean_s_full"]
                if old is not None:
                    moved = f"  block reference {old:.3f} -> estimate {new:.3f}"
            print(f"    r={rank:>3s}  mean S_full {block['mean_s_full']:.3f}"
                  f"  W1 mean {block['bands']['W1']['mean']:.5f}{moved}")

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[OK] wrote {args.output.relative_to(ROOT)} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
