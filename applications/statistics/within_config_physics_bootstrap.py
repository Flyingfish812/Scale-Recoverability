"""Within-configuration correlation of the scale index and the global error with the Laplacian error.

For every sensor count and noise level of one representative convolutional run, the module correlates two per-snapshot diagnostics with the derivative error of the same reconstruction:

    S_full  the contiguous scale count the reconstruction recovers GER     the global relative error of the reconstruction

The reported quantity is the difference of the two absolute Spearman correlations,

    delta_rho = |rho(S_full, E)| - |rho(GER, E)|,

together with a 95% bootstrap interval and the fraction of resamples on the other side of zero. A negative value means that the global error is the stronger correlate of the physical error, which is what the paper reports. The same statistics are computed a second time against the gradient RMSE.

A snapshot is the cluster of the analysis: the first interval calls ``block_bootstrap`` with block length one, so each resample draws the run's snapshots with replacement. Because the wake is serially correlated, the same rows are also resampled in whole time blocks: the cluster of a row is the pre-registered 62-frame block of its physical snapshot index (read from ``temporal_dependence.json``), so the independent units are blocks rather than frames. The 300 evaluated frames are scattered over the 1501-frame sequence and fall into about 25 of those blocks, which is why the block interval is wider. The analysis keeps the fixed parameters of the paper -- one representative convolutional run, 10,000 resamples, derivatives taken on the streamwise component, bands and threshold taken from ``applications.config``.

Inputs
    the trained runs under artifacts/ (see applications/pipelines/03_train_estimators.py)
Output
    artifacts/statistics/within_config_physics_bootstrap.json

Usage
    python -m applications.statistics.within_config_physics_bootstrap
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.config import get_config  # noqa: E402
from features.statistics.block_bootstrap import block_bootstrap  # noqa: E402
from features.training.estimator_runs import load_run, run_path  # noqa: E402
from luna.core.constants import EPS  # noqa: E402
from luna.wavelet.metrics import compute_S_full  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "within_config_physics_bootstrap.json"

# : Estimator and training seed of the representative run reported in the paper.
MODEL = "vcnn"
TRAINING_SEED = 0
# : Channel carrying the streamwise component, on which the indices are defined.
COMPONENT = 0
# : Bootstrap settings reported in the paper.
N_RESAMPLES = 10000
BOOTSTRAP_SEED = 42
CI_LEVEL = 95.0
# : A correlation needs variation in both arguments; a configuration below this : many snapshots or with a constant argument is not reported.
MIN_SNAPSHOTS = 10

# : The diagnostics correlated with the physical error, in the order of the : feature matrix handed to the bootstrap.
PHYSICS_FIELDS = ("laplacian_rmse", "gradient_rmse")


def _laplacian_rmse(truth: np.ndarray, prediction: np.ndarray) -> float:
    """RMSE between the discrete Laplacians of two fields."""

    def laplacian(field: np.ndarray) -> np.ndarray:
        return (np.gradient(np.gradient(field, axis=0), axis=0)
                + np.gradient(np.gradient(field, axis=1), axis=1))

    return float(np.sqrt(np.mean((laplacian(truth) - laplacian(prediction)) ** 2)))


def _gradient_rmse(truth: np.ndarray, prediction: np.ndarray) -> float:
    """RMS of the gradient difference, with the two directions combined."""
    dy_truth, dx_truth = np.gradient(truth)
    dy_prediction, dx_prediction = np.gradient(prediction)
    return float(np.sqrt(np.mean((dx_truth - dx_prediction) ** 2)
                         + np.mean((dy_truth - dy_prediction) ** 2)))


def snapshot_diagnostics(target: np.ndarray, reconstruction: np.ndarray, cfg) -> dict:
    """
    Per-snapshot scale count, global error and derivative errors.
    ``target`` and ``reconstruction`` are the physical-unit fields of one run, shaped (snapshots, channels, rows, columns). The band errors behind ``S_full`` use the configuration's wavelet, level, boundary mode and threshold.
    """
    n_snapshots = target.shape[0]
    diagnostics = {
        "s_full": np.empty(n_snapshots, dtype=np.float64),
        "ger": np.empty(n_snapshots, dtype=np.float64),
        "laplacian_rmse": np.empty(n_snapshots, dtype=np.float64),
        "gradient_rmse": np.empty(n_snapshots, dtype=np.float64),
    }
    for index in range(n_snapshots):
        truth = target[index, COMPONENT]
        prediction = reconstruction[index, COMPONENT]
        diagnostics["ger"][index] = (
            np.linalg.norm((truth - prediction).ravel())
            / (np.linalg.norm(truth.ravel()) + EPS)
        )
        diagnostics["s_full"][index] = compute_S_full(
            truth, prediction, cfg.tau, cfg.wavelet_family,
            cfg.wavelet_level, cfg.wavelet_mode,
        )
        diagnostics["laplacian_rmse"][index] = _laplacian_rmse(truth, prediction)
        diagnostics["gradient_rmse"][index] = _gradient_rmse(truth, prediction)
    return diagnostics


def bootstrap_delta_rho(features: np.ndarray, n_resamples: int, seed: int,
                        block_len: int = 1,
                        cluster_ids: np.ndarray | None = None) -> np.ndarray:
    """Bootstrap distribution of the correlation difference.

    ``features`` holds one row per snapshot with the columns ``S_full``, ``GER``
    and the physical error. With ``block_len = 1`` and no clusters a resample
    draws single snapshots with replacement, which is the snapshot-cluster
    bootstrap of this analysis. With ``cluster_ids`` the resample draws whole
    clusters with replacement and keeps their rows together; the caller passes the
    pre-registered time block of each snapshot (``test index // 62``), so the
    serial dependence inside a block survives and the independent units are the
    blocks.

    A resample can be degenerate -- for the noisiest configurations ``S_full`` is
    binary, so a resample that happens to draw one value only has no rank
    variance. Such a resample carries no information and comes back as NaN; the
    caller decides whether to drop it (see ``correlation_row``).
    """
    def statistic(rows: np.ndarray) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho_scale, _ = sp_stats.spearmanr(rows[:, 0], rows[:, 2])
            rho_ger, _ = sp_stats.spearmanr(rows[:, 1], rows[:, 2])
        return abs(float(rho_scale)) - abs(float(rho_ger))

    return block_bootstrap(
        features, statistic, block_len=block_len, n_resamples=n_resamples,
        seed=seed, method="moving_block", cluster_ids=cluster_ids,
    )


def registered_block_length() -> int:
    """The pre-registered time-block length, read where the paper freezes it."""
    path = ROOT / "artifacts" / "statistics" / "temporal_dependence.json"
    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8"))
        block = value.get("suggested_block_length") or {}
        if isinstance(block, dict) and block.get("chosen_block_length"):
            return int(block["chosen_block_length"])
        if isinstance(block, (int, float)):
            return int(block)
    return 62


def run_snapshot_index(path: Path, n: int) -> np.ndarray:
    """Physical snapshot index of every evaluated row of one run."""
    with np.load(path, allow_pickle=True) as data:
        if "test_indices" in data.files:
            index = np.asarray(data["test_indices"], dtype=np.int64).reshape(-1)
            if index.size == n:
                return index
    return np.arange(n, dtype=np.int64)


def _interval(distribution: np.ndarray, delta_rho: float, ci_level: float = CI_LEVEL):
    """Percentile interval, zero-side probability and the significance flag."""
    defined = np.isfinite(distribution)
    n_undefined = int(distribution.size - int(defined.sum()))
    distribution = distribution[defined]
    if distribution.size == 0:
        return None
    alpha = (100.0 - ci_level) / 2.0
    ci_low = float(np.percentile(distribution, alpha))
    ci_high = float(np.percentile(distribution, 100.0 - alpha))
    p_value = float(np.mean(distribution <= 0) if delta_rho > 0
                    else np.mean(distribution >= 0))
    significant = bool((ci_low > 0 and ci_high > 0) or (ci_low < 0 and ci_high < 0))
    return ci_low, ci_high, n_undefined, p_value, significant


def correlation_row(sensor_count, sigma, diagnostics, physics_field,
                    n_resamples=N_RESAMPLES, seed=BOOTSTRAP_SEED,
                    snapshot_index=None):
    """One (sensor count, noise level) row, or ``None`` when it is degenerate."""
    scale = diagnostics["s_full"].astype(np.float64)
    ger = diagnostics["ger"].astype(np.float64)
    physics = diagnostics[physics_field].astype(np.float64)
    if scale.size < MIN_SNAPSHOTS or np.std(scale) < EPS or np.std(physics) < EPS:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho_scale, _ = sp_stats.spearmanr(scale, physics)
        rho_ger, _ = sp_stats.spearmanr(ger, physics)
    delta_rho = abs(float(rho_scale)) - abs(float(rho_ger))

    features = np.column_stack([scale, ger, physics])
    # Two intervals on the same rows. The first treats a snapshot as the unit
    # (block length one). The second resamples whole time blocks: the cluster of a
    # row is the pre-registered 62-frame block of its physical snapshot index, so
    # the rows of one block always travel together. The point estimate does not
    # depend on the scheme; the width and the "interval excludes zero" count do.
    distribution = bootstrap_delta_rho(features, n_resamples, seed)
    # A single degenerate resample (a constant draw) makes the whole interval NaN,
    # because ``np.percentile`` propagates one NaN through every quantile. Drop the
    # undefined resamples and record how many there were, so a configuration with a
    # large count can still be spotted in the artifact.
    frame_interval = _interval(distribution, delta_rho)
    if frame_interval is None:
        return None
    ci_low, ci_high, n_undefined, p_value, significant = frame_interval

    block_frames = registered_block_length()
    if snapshot_index is None:
        clusters = np.arange(scale.size) // block_frames
    else:
        # Blocks are defined on the physical frame index, not on the row index: the
        # test snapshots are sampled with a stride, so 62 rows are not 62 frames.
        clusters = np.asarray(snapshot_index, dtype=np.int64) // block_frames
    block_distribution = bootstrap_delta_rho(features, n_resamples, seed,
                                             cluster_ids=clusters)
    block_interval = _interval(block_distribution, delta_rho)
    block_ci_low, block_ci_high, n_undefined_block, _, block_significant = (
        block_interval if block_interval is not None
        else (float("nan"), float("nan"), int(block_distribution.size), False, False))
    n_blocks = int(len(set(int(value) for value in clusters)))

    return {
        "M": int(sensor_count),
        "sigma": float(sigma),
        "n_samples": int(scale.size),
        "rho_S_full": float(rho_scale),
        "rho_GER": float(rho_ger),
        "abs_rho_S_full": abs(float(rho_scale)),
        "abs_rho_GER": abs(float(rho_ger)),
        "delta_rho": delta_rho,
        "delta_rho_CI": [ci_low, ci_high],
        "n_undefined_resamples": n_undefined,
        "p_value": p_value,
        "significant": significant,
        "block_length": block_frames,
        "n_blocks": n_blocks,
        "delta_rho_block_CI": [block_ci_low, block_ci_high],
        "n_undefined_resamples_block": n_undefined_block,
        "block_significant": block_significant,
        "better_predictor": "S_full" if delta_rho > 0 else "GER",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    cfg = get_config()
    print("=" * 60)
    print(f"within-configuration physics correlation: {MODEL} seed {TRAINING_SEED}")
    print(f"  tau={cfg.tau}, wavelet={cfg.wavelet_family}, level={cfg.wavelet_level}, "
          f"{N_RESAMPLES} resamples")
    print("=" * 60 + "\n")

    rows: dict[str, list[dict]] = {field: [] for field in PHYSICS_FIELDS}
    n_total = 0
    for sensor_count in cfg.M_values:
        for sigma in cfg.sigma_values:
            path = run_path(MODEL, sensor_count, sigma, TRAINING_SEED)
            if path is None:
                print(f"  [SKIP] {MODEL} M={sensor_count} sigma={sigma}")
                continue
            target, reconstruction = load_run(path)
            snapshot_index = run_snapshot_index(path, target.shape[0])
            diagnostics = snapshot_diagnostics(target, reconstruction, cfg)
            if n_total == 0:
                n_total = int(target.shape[0])
            for field in PHYSICS_FIELDS:
                row = correlation_row(sensor_count, sigma, diagnostics, field,
                                      snapshot_index=snapshot_index)
                if row is None:
                    print(f"  [SKIP] {MODEL} M={sensor_count} sigma={sigma} ({field})")
                    continue
                rows[field].append(row)
                if field == PHYSICS_FIELDS[0]:
                    print(f"  M={sensor_count:>2} sigma={sigma:<6}: "
                          f"delta_rho={row['delta_rho']:+.4f} "
                          f"[{row['delta_rho_CI'][0]:+.4f}, "
                          f"{row['delta_rho_CI'][1]:+.4f}] "
                          f"-> {row['better_predictor']}")

    payload = {
        "method": f"full_bootstrap_{MODEL}_seed{TRAINING_SEED}",
        "description": (
            f"{MODEL} seed={TRAINING_SEED}, full {n_total} samples per configuration, "
            f"{N_RESAMPLES} bootstrap resamples; delta_rho = |rho(S_full, E)| - |rho(GER, E)| "
            "with E the Laplacian RMSE (bootstrap_results) or the gradient RMSE "
            "(gradient_results)"
        ),
        "n_total": n_total,
        "resampling": {
            "frame_level": "snapshots drawn with replacement (moving block, block length 1)",
            "block_level": (
                f"whole blocks of {registered_block_length()} physical frames "
                "(evaluated snapshot index // block length) drawn with replacement; "
                "rows of one block stay together"
            ),
            "note": (
                "the point estimate does not depend on the scheme; delta_rho_CI is "
                "the snapshot-cluster interval and delta_rho_block_CI resamples the "
                "pre-registered time blocks, so its units are blocks rather than frames"
            ),
        },
        "block_length": registered_block_length(),
        "bootstrap_results": rows["laplacian_rmse"],
        "gradient_results": rows["gradient_rmse"],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    reported = len(rows["laplacian_rmse"])
    winners = sum(1 for row in rows["laplacian_rmse"] if row["better_predictor"] == "GER")
    significant = sum(1 for row in rows["laplacian_rmse"] if row["significant"])
    block_significant = sum(1 for row in rows["laplacian_rmse"]
                            if row["block_significant"])
    print(f"\n  {reported} configurations reported, GER the stronger correlate in "
          f"{winners}, snapshot-level interval excluding zero in {significant}, "
          f"block-level interval excluding zero in {block_significant}")
    print(f"[OK] wrote {args.output.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
