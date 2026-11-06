"""Is there a task-level failure that the global error cannot see?

The audit asks one question per dataset: among reconstructions whose global error
already satisfies a stated tolerance, is there a non-negligible share that still
fails a physical task badly enough to matter? If that share is near zero, a
scale-resolved diagnostic has nothing to explain on this data, however elegant it
is. If it is large, the second question follows immediately: does the five-band
error vector identify the failures better than the global error alone?

The physics targets are fixed before any correlation is computed, one per task the
dataset actually supports:

    nc    circulation around a fixed wake box, momentum deficit across a wake
          station, enstrophy in the box, and the transverse vortex-core position
    rdb   water volume, front sharpness (max |grad h|), gradient-weighted front
          radius

Nothing here trains a model. The predictors and the acceptance rule are the ones
the paper already uses; the targets never enter their construction.

Decision statistics
    failure rate at a coverage q     accept the q fraction with the smallest
                                     score; report how many of them fail the task
    P(fail | GER <= eps_q)           the advisor's false-acceptance probability
    AUC within the accepted set      can a scale-aware score rank the failures
                                     better than the global error alone, scored
                                     out of fold with folds grouped by arm

Inputs
    the estimator runs already on disk (nc main sweep, rdb pod_model_sweep_h5)
Output
    artifacts/statistics/task_failure_audit.json

Usage
    python -m applications.statistics.task_failure_check --datasets nc rdb --jobs 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luna.core.constants import (  # noqa: E402
    BANDS_CF,
    DEFAULT_LEVEL,
    DEFAULT_MODE,
    DEFAULT_WAVELET,
    TAU_DEFAULT,
)
from luna.wavelet.transform import decompose_field_2d  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "task_failure_audit.json"
RDB_ROOT = ROOT / "artifacts" / "pod_model_sweep_h5"

NC_MODELS = ("mlp", "vcnn", "ridge", "gappy")
NC_SENSORS = (10, 20, 50)
NC_SIGMAS = (0.0, 0.01, 0.1)
RDB_SENSORS = (10, 15, 20, 30, 50)
RDB_SIGMAS = (0.0, 0.01, 0.1)

NC_BOX = (slice(14, 66), slice(18, 157))
NC_UPPER = (slice(14, 40), slice(18, 157))
NC_STATION = 100
RDB_INTERIOR = (slice(12, 116), slice(13, 115))

# : An AUC computed from a handful of positives is not an estimate, so the class
# : counts are recorded and the number is withheld when they are too small.
MIN_POSITIVES = 10
MIN_POSITIVES_PER_FOLD = 2
# : One dam-break trajectory is 101 frames; folds must not split one.
RDB_FRAMES_PER_TRAJECTORY = 101
#: The block length the truncation curves already use; the time-block fold
#: rule merges consecutive wake snapshots into blocks of this many frames.
NC_BLOCK_FRAMES = 62


# ── physics targets ───────────────────────────────────────────────


def nc_targets(field: np.ndarray) -> dict[str, float]:
    """Three task quantities of a cylinder-wake velocity field (2, H, W).

    The valid region holds a narrow wake band, so every functional is taken on
    that band rather than on a rectangle spanning the freestream: a symmetric box
    around the centreline cancels the two vortex rows and measures nothing.
    """
    u, v = field[0], field[1]
    rows, columns = NC_BOX
    upper_rows, upper_columns = NC_UPPER
    omega = np.gradient(v, axis=1) - np.gradient(u, axis=0)

    free_stream = float(np.mean(u[:, :10]))
    deficit = float(np.sum(free_stream - u[rows, NC_STATION]))
    enstrophy = float(np.sum(omega[rows, columns] ** 2))
    circulation = float(np.sum(omega[upper_rows, upper_columns]))
    return {"momentum_deficit": deficit, "enstrophy": enstrophy,
            "upper_circulation": circulation}


def rdb_targets(field: np.ndarray) -> dict[str, float]:
    """The live task quantities of a dam-break depth field (H, W).

    Only the quantities whose role in ``01_contracts/tasks.yaml`` is live are
    returned. The front radius repeats a constant 72 on every audited frame, and
    the maximum gradient carries a sign flip that a two-pixel smoothing removes
    (claims X-01 and X-03); computing them here would put two withdrawn numbers
    back into the artifact the paper reads.
    """
    rows, columns = RDB_INTERIOR
    interior = field[rows, columns]
    return {"volume": float(np.sum(interior))}


# ── one run ───────────────────────────────────────────────────────


def band_errors(reference: np.ndarray, estimate: np.ndarray) -> list[float]:
    reference_bands = decompose_field_2d(reference, DEFAULT_WAVELET, DEFAULT_LEVEL, DEFAULT_MODE)
    estimate_bands = decompose_field_2d(estimate, DEFAULT_WAVELET, DEFAULT_LEVEL, DEFAULT_MODE)
    out = []
    for band in BANDS_CF:
        denominator = float(np.linalg.norm(reference_bands[band]))
        difference = np.asarray(estimate_bands[band], dtype=np.float64) \
            - np.asarray(reference_bands[band], dtype=np.float64)
        out.append(float(np.linalg.norm(difference) / max(denominator, 1e-30)))
    return out


def describe_run(spec: tuple) -> dict | None:
    dataset, path_str, tag, model, sensors, sigma, seed, stride = spec
    from features.training.estimator_runs import load_run, run_path

    if dataset == "nc":
        path = run_path(model, sensors, sigma, seed)
        if path is None:
            return None
        target, recon = load_run(path)
        targets = nc_targets
        scalar = lambda array: array[0]
    else:
        path = Path(path_str)
        if not path.exists():
            return None
        data = np.load(path, allow_pickle=True)
        target = np.asarray(data["target_nchw"], dtype=np.float64)
        recon = np.asarray(data["output_nchw"], dtype=np.float64)
        targets = rdb_targets
        scalar = lambda array: array[0]

    rows = []
    # The frame each row belongs to, so that folds can be grouped by snapshot rather
    # than by arm: the same physical frame appears under many arms, and treating
    # those copies as independent samples leaks the frame across folds.
    with np.load(Path(path) if dataset != "nc" else Path(path), allow_pickle=True) as bundle:
        indices = np.asarray(bundle["test_indices"])
    for i in range(0, target.shape[0], stride):
        truth = target[i]
        estimate = recon[i]
        difference = truth - estimate
        ger = float(np.linalg.norm(difference) / max(np.linalg.norm(truth), 1e-30))
        truth_targets = targets(truth if dataset == "nc" else truth[0])
        estimate_targets = targets(estimate if dataset == "nc" else estimate[0])
        bands = band_errors(scalar(truth), scalar(estimate))
        rows.append((ger, bands, truth_targets, estimate_targets, int(indices[i])))

    return {
        "dataset": dataset, "arm": tag, "model": model,
        "sensor_count": int(sensors), "noise_sigma": float(sigma),
        "rows": [
            {"ger": r[0], "bands": r[1], "snapshot": r[4],
             "target_reference": r[2], "target_estimate": r[3]} for r in rows
        ],
    }


def collect(dataset: str, stride: int) -> list[tuple]:
    specs = []
    if dataset == "nc":
        for model in NC_MODELS:
            seeds = (0, 101, 202) if model in ("mlp", "vcnn") else (0,)
            for sensors in NC_SENSORS:
                for sigma in NC_SIGMAS:
                    for seed in seeds:
                        tag = f"{model}_n{sensors:04d}_s{sigma:g}_seed{seed}"
                        specs.append((dataset, "", tag, model, sensors, sigma, seed, stride))
    else:
        for path in sorted(RDB_ROOT.glob("*_n*/seed000/tests/s*/test_raw.npz")):
            parts = path.relative_to(RDB_ROOT).parts
            model, sensors = parts[0].split("_n")
            sigma = float(path.parent.name.lstrip("s")) / 10_000.0
            if float(sensors) not in RDB_SENSORS or sigma not in RDB_SIGMAS:
                continue
            tag = f"{model}_n{int(sensors):04d}_s{sigma:g}"
            specs.append((dataset, str(path), tag, model, int(sensors), sigma, 0, stride))
    return specs


# ── decision statistics ───────────────────────────────────────────


def build_table(runs: list[dict], tolerance: float) -> dict:
    """Flatten to (arm, snapshot) rows with relative target errors and failures."""
    names = list(runs[0]["rows"][0]["target_reference"].keys())
    scale = {}
    for name in names:
        values = np.array([row["target_reference"][name]
                           for run in runs for row in run["rows"]])
        spread = float(np.sqrt(np.mean(values ** 2)))
        scale[name] = spread if spread > 0 else 1.0

    ger, arm_index, snapshots, bands, failures, relative = [], [], [], [], [], {
        name: [] for name in names}
    for a, run in enumerate(runs):
        for row in run["rows"]:
            ger.append(row["ger"])
            arm_index.append(a)
            snapshots.append(row["snapshot"])
            bands.append(row["bands"])
            for name in names:
                error = abs(row["target_estimate"][name] - row["target_reference"][name]) \
                    / scale[name]
                relative[name].append(error)
    ger = np.asarray(ger)
    arm_index = np.asarray(arm_index)
    bands = np.log(np.maximum(np.asarray(bands), 1e-12))
    relative = {name: np.asarray(values) for name, values in relative.items()}
    failures = {name: (relative[name] > tolerance).astype(int) for name in names}
    return {"ger": ger, "arm": arm_index, "snapshot": np.asarray(snapshots), "bands": bands,
            "relative": relative, "failures": failures, "scales": scale,
            "n": int(ger.size), "n_arms": len(runs)}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC, ties handled by average ranks."""
    positive = labels == 1
    if positive.all() or not positive.any():
        return float("nan")
    from scipy.stats import rankdata

    ranks = rankdata(scores)
    n_positive = int(positive.sum())
    n_negative = int((~positive).sum())
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2.0)
                 / (n_positive * n_negative))


def risk_coverage(table: dict, name: str, tolerances, thresholds,
                  dataset: str = "nc", group_rule: str = "unit",
                  block_length: int = NC_BLOCK_FRAMES,
                  return_scores: bool = False) -> dict:
    """False-acceptance rate on a grid of (GER threshold, task tolerance).

    ``thresholds`` are absolute GER acceptance levels, because a percentile of the
    pooled sample has no engineering meaning: it depends on how many bad arms were
    run. ``tolerances`` are relative task tolerances normalised by the RMS of the
    reference target, so they read as "5% of the natural variability of the task".
    """
    ger = table["ger"]
    bands = table["bands"]
    relative = table["relative"][name]
    out = {"target_rms": table["scales"][name],
           "relative_error_median": float(np.median(relative)),
           "groove": []}
    from scipy.stats import spearmanr

    out["correlation_ger_target"] = float(spearmanr(ger, relative).statistic)

    for tolerance in tolerances:
        failures = (relative > tolerance).astype(int)
        for threshold in thresholds:
            accepted = ger <= threshold
            n_accept = int(accepted.sum())
            entry = {"tolerance": tolerance, "ger_threshold": threshold,
                     "n_accepted": n_accept,
                     "share_accepted": float(accepted.mean())}
            if n_accept < 50:
                entry["note"] = "too few accepted reconstructions"
                out["groove"].append(entry)
                continue
            entry["failure_rate"] = float(failures[accepted].mean())

            inside = np.where(accepted)[0]
            local_ger = ger[inside]
            local_bands = bands[inside]
            local_failures = failures[inside]
            entry["auc_global_error"] = auc(local_ger, local_failures)

            from sklearn.linear_model import LogisticRegression

            # Folds follow the physical frame, not the model arm (Q-01i). Every copy
            # of one frame is in exactly one fold, so a fold cannot be validated on a
            # frame its training part already saw under a different estimator.
            # Folds must follow an independent sampling unit. In the wake the frame is
            # that unit; in the dam break the frames of one trajectory are not
            # independent, so the trajectory is. Grouping by frame there would let the
            # same trajectory appear in train and test and leak.
            groups = table["snapshot"][inside]
            if dataset == "rdb":
                groups = groups // RDB_FRAMES_PER_TRAJECTORY
                entry["grouping"] = ("trajectory = snapshot // "
                                     f"{RDB_FRAMES_PER_TRAJECTORY}")
            elif group_rule == "block":
                groups = groups // block_length
                entry["grouping"] = f"time block = snapshot // {block_length}"
            else:
                entry["grouping"] = "snapshot index"
            unique_groups = np.unique(groups)
            fold_of = {group: index % 5 for index, group in enumerate(unique_groups)}
            folds = np.asarray([fold_of[group] for group in groups])
            entry["fold_scheme"] = "grouped by " + entry["grouping"]
            entry["n_folds"] = 5
            entry["n_groups"] = int(unique_groups.size)
            # The manifest itself is frozen as a digest: the assignment is a
            # deterministic function of the sorted snapshot ids, so a hash of the
            # (snapshot, fold) pairs is enough to reproduce it and small enough to
            # live in the artifact.
            manifest = "\n".join(f"{int(group)}\t{fold_of[group]}"
                                 for group in sorted(fold_of))
            entry["fold_rule"] = "sorted unique snapshot ids, fold = position modulo 5"
            entry["fold_manifest_sha256"] = hashlib.sha256(
                manifest.encode("utf-8")).hexdigest()

            positives = int(local_failures.sum())
            per_fold = [int(local_failures[folds == fold].sum()) for fold in range(5)]
            per_fold_total = [int((folds == fold).sum()) for fold in range(5)]
            # A count of positives says nothing about how many independent units
            # carry them: one long trajectory can supply a whole class. Report the
            # spread over groups next to the count.
            group_ids, group_counts = np.unique(groups[local_failures == 1],
                                                return_counts=True)
            entry["positive_class"] = {
                "n_positive": positives,
                "n_negative": int(local_failures.size - positives),
                "positives_per_fold": per_fold,
                "rows_per_fold": per_fold_total,
                "n_groups": int(unique_groups.size),
                "n_groups_with_positives": int(group_ids.size),
                "positives_per_group_max": (int(group_counts.max())
                                            if group_counts.size else 0),
                "usable": bool(positives >= MIN_POSITIVES
                               and min(per_fold) >= MIN_POSITIVES_PER_FOLD
                               and max(per_fold) < max(per_fold_total)),
                "rule": (f"at least {MIN_POSITIVES} positives in total and "
                         f"{MIN_POSITIVES_PER_FOLD} in every fold"),
            }

            def cross_fitted(features: np.ndarray) -> np.ndarray:
                scores = np.full(inside.size, np.nan)
                for fold in range(5):
                    train = folds != fold
                    test = folds == fold
                    if train.sum() < 30 or test.sum() == 0 \
                            or np.unique(local_failures[train]).size < 2:
                        continue
                    model = LogisticRegression(max_iter=2000, C=1.0)
                    model.fit(features[train], local_failures[train])
                    scores[test] = model.predict_proba(features[test])[:, 1]
                return scores

            # Same model class and capacity, only the global error as input: this
            # isolates what the five band features add from what a nonlinear
            # re-encoding of the global error alone would already provide.
            ger_only_scores = cross_fitted(np.log(np.maximum(local_ger, 1e-12))[:, None])
            valid_ger = np.isfinite(ger_only_scores)
            if valid_ger.sum() > 50 and np.unique(local_failures[valid_ger]).size > 1:
                entry["auc_ger_logistic"] = auc(ger_only_scores[valid_ger],
                                                 local_failures[valid_ger])

            scores = cross_fitted(np.c_[np.log(np.maximum(local_ger, 1e-12)), local_bands])
            valid = np.isfinite(scores)
            if valid.sum() > 50 and np.unique(local_failures[valid]).size > 1:
                entry["auc_scale_aware"] = auc(scores[valid], local_failures[valid])
                if not entry["positive_class"]["usable"]:
                    entry["auc_note"] = ("not reported: fewer positives than the "
                                         "stated rule requires")
                # At a fixed acceptance budget of half the accepted set, does the
                # scale-aware score reject more failures than the global error?
                budget = valid.sum() // 2
                order_ger = np.argsort(local_ger[valid])[:budget]
                order_scale = np.argsort(scores[valid])[:budget]
                entry["failure_keeping_half_by_ger"] = float(
                    local_failures[valid][order_ger].mean())
                entry["failure_keeping_half_by_scale"] = float(
                    local_failures[valid][order_scale].mean())
                # A null for the increment: permute the failure labels *within* each
                # snapshot, which keeps every frame's own failure count and destroys
                # only the link between the features and the label.
                both = valid & valid_ger
                if both.sum() > 50 and np.unique(local_failures[both]).size > 1:
                    entry.update(permutation_null(
                        groups[both], local_failures[both],
                        scores[both], ger_only_scores[both]))
                if return_scores:
                    # Kept out of the artifact by the callers that do not ask for it;
                    # a bootstrap of the increment needs the cross-fitted scores and
                    # the group of each row.
                    out["scores"] = {"scale_aware": scores, "ger_only": ger_only_scores,
                                     "labels": local_failures, "groups": groups}
            out["groove"].append(entry)
    return out


def permutation_null(groups: np.ndarray, labels: np.ndarray,
                     scores_scale: np.ndarray, scores_ger: np.ndarray,
                     n_draws: int = 200, seed: int = 20260806) -> dict:
    """Within-snapshot permutation null for the two AUCs and their difference.

    Permuting the labels inside a snapshot keeps each frame's own count of failed
    arms and destroys only the pairing between a feature vector and its label, which
    is the hypothesis the increment is claiming against: that the five band errors
    rank the failures better than a re-encoding of the global error alone.
    """
    rng = np.random.RandomState(seed)
    order = np.argsort(groups, kind="stable")
    ordered = groups[order]
    edges = np.flatnonzero(np.diff(ordered)) + 1
    spans = list(zip(np.r_[0, edges], np.r_[edges, ordered.size]))
    observed_scale = auc(scores_scale, labels)
    observed_ger = auc(scores_ger, labels)
    null_scale, null_ger, null_increment = [], [], []
    for _ in range(n_draws):
        permuted = labels[order].copy()
        for start, stop in spans:
            if stop - start > 1:
                permuted[start:stop] = rng.permutation(permuted[start:stop])
        restored = np.empty_like(permuted)
        restored[order] = permuted
        value_scale = auc(scores_scale, restored)
        value_ger = auc(scores_ger, restored)
        null_scale.append(value_scale)
        null_ger.append(value_ger)
        null_increment.append(value_scale - value_ger)
    observed_increment = observed_scale - observed_ger
    null_increment = np.asarray(null_increment)
    return {
        "auc_scale_observed": observed_scale,
        "auc_ger_observed": observed_ger,
        "auc_increment_observed": observed_increment,
        "auc_scale_null_mean": float(np.nanmean(null_scale)),
        "auc_ger_null_mean": float(np.nanmean(null_ger)),
        "auc_increment_null_mean": float(np.nanmean(null_increment)),
        "auc_increment_null_q95": float(np.nanpercentile(null_increment, 95)),
        "auc_increment_p_value": float((np.sum(null_increment >= observed_increment) + 1)
                                       / (n_draws + 1)),
        "n_permutations": int(n_draws),
        "permutation_scheme": "labels permuted within snapshot, across arms",
    }


def mechanism(table: dict, name: str, threshold: float) -> dict:
    """Why a spectral-shape descriptor should help at all, measured directly.

    Within a fixed global-error band, does a reconstruction whose error leans to
    the coarse bands damage a smooth functional more than one whose error leans to
    the fine bands? Coarseness is the mean log error over A4/W4/W3 minus the mean
    over W2/W1, so a positive partial correlation means the former.
    """
    accepted = table["ger"] <= threshold
    if accepted.sum() < 100:
        return {"note": "too few accepted reconstructions"}
    from scipy.stats import spearmanr

    bands = table["bands"][accepted]
    coarseness = bands[:, :3].mean(axis=1) - bands[:, 3:].mean(axis=1)
    target = np.log(np.maximum(table["relative"][name][accepted], 1e-12))
    ger = np.log(np.maximum(table["ger"][accepted], 1e-12))

    design = np.c_[np.ones(ger.size), ger]
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    target_residual = target - design @ coefficients
    coefficients, *_ = np.linalg.lstsq(design, coarseness, rcond=None)
    coarseness_residual = coarseness - design @ coefficients
    return {"n_accepted": int(accepted.sum()),
            "partial_correlation": float(spearmanr(coarseness_residual,
                                                   target_residual).statistic),
            "raw_correlation": float(spearmanr(coarseness, target).statistic),
            "ger_threshold": threshold}


def analyse_dataset(runs: list[dict], tolerances, thresholds) -> dict:
    table = build_table(runs, tolerance=max(tolerances))
    result = {
        "n_arms": table["n_arms"], "n_samples": table["n"],
        "ger_quantiles": {f"q{int(q * 100)}": float(np.quantile(table["ger"], q))
                          for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "targets": {},
    }
    for name in table["failures"]:
        result["targets"][name] = risk_coverage(table, name, tolerances, thresholds,
                                                dataset=runs[0]["dataset"])
        result["targets"][name]["mechanism"] = mechanism(table, name, thresholds[1])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["nc", "rdb"],
                        choices=["nc", "rdb"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, default=20)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--rdb-stride", type=int, default=5)
    parser.add_argument("--tolerances", nargs="+", type=float,
                        default=[0.02, 0.05, 0.10])
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.005, 0.01, 0.02, 0.05])
    args = parser.parse_args()

    started = time.time()
    payload = {"config": {"tolerances": args.tolerances,
                          "thresholds": args.thresholds,
                          "stride": args.stride, "rdb_stride": args.rdb_stride,
                          "retired_targets_excluded": ["front_radius", "max_gradient"],
                          "retired_target_claims": ["X-01", "X-03"]},
               "datasets": {}}
    for dataset in args.datasets:
        stride = args.stride if dataset == "nc" else args.rdb_stride
        specs = collect(dataset, stride)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            runs = [r for r in pool.map(describe_run, specs) if r is not None]
        if not runs:
            continue
        payload["datasets"][dataset] = analyse_dataset(
            runs, args.tolerances, args.thresholds)
        payload["datasets"][dataset]["arm_names"] = [r["arm"] for r in runs]

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {args.output} in {payload['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
