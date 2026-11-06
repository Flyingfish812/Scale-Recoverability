"""Experiment 1 and 2 of the necessity program, on reference fields only.

No reconstructor is involved anywhere in this script.

Experiment 1 - the physical sufficiency scale
    Truncate each reference field band by band, A4, A4+W4, A4+W4+W3, ..., and recompute
    several physical quantities at every level. For each quantity this gives

        E_J(k) = |J(u_k) - J(u)| ,

    the damage that discarding everything finer than level k does to the quantity itself.
    The sufficiency level k*(snapshot) is the coarsest level whose damage stays inside a
    tolerance, and the questions are whether k* differs between quantities, whether it
    differs from the 99 % energy scale, and whether it varies with the flow state.

Experiment 2 - does a task that needs fine scales also need them reconstructed?
    With X_k = the truncated field, two predictors of the full-field quantity J(u) are
    compared on held-out time blocks:

        truncation   J(X_k) itself, no learning
        information  E[J(u) | X_k] estimated from X_k by ridge, quadratic and MLP
                     regressors

    If the second is much better than the first, the coarse field already determines the
    quantity, so the fine scales need not be represented - they only need their effect
    on the quantity accounted for.

Both use the same fixed model classes at every level, so the comparison across k is
capacity matched. Time blocks are contiguous, and every score is out of sample.

Inputs
    data/cylinder2d_q1.npy, data/rdb_h5.npy
    artifacts/pod_bases/{cylinder2d_q1,rdb_h5}/pod_base_bundle.npz
Output
    artifacts/statistics/sufficiency_audit.json

Usage
    python -m applications.statistics.sufficiency_audit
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

from features.metrics.truncation import (  # noqa: E402
    BANDS,
    LEVELS,
    cumulative_bands as truncated_levels,
    cumulative_energy_fraction,
    level_task_matrix,
    normalised_damage,
)
from luna.wavelet.transform import decompose_field_2d  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "sufficiency_audit.json"
N_BLOCKS = 5
TOLERANCES = (0.01, 0.05)


# ── physical quantities ──────────────────────────────────────────


# : Quantities whose claim has been withdrawn. They are still computed, because the
# physics is real, but no analysis and no artifact may carry them: X-11 (peak
# vorticity at 1 %) sits below the rank-128 representation error, X-01 (front
# radius) is identically 72 on every frame, and X-03 (maximum gradient) is a
# one-pixel effect that a two-pixel smoothing removes.
RETIRED_QUANTITIES = {"peak_vorticity": "X-11", "front_radius": "X-01",
                      "max_gradient": "X-03", "front_gradient": "X-03"}


def live_only(compute):
    """Wrap a quantity function so withdrawn names never reach the analysis."""
    def wrapped(field: np.ndarray) -> dict[str, float]:
        return {name: value for name, value in compute(field).items()
                if name not in RETIRED_QUANTITIES}
    return wrapped


def nc_quantities(field: np.ndarray) -> dict[str, float]:
    """field is (80, 160, 2): channel 0 streamwise, channel 1 transverse."""
    u = field[:, :, 0]
    omega = np.gradient(field[:, :, 1], axis=1) - np.gradient(u, axis=0)
    wake = omega[14:66, 18:157]
    station = u[14:66, 100]
    return {
        "deficit": -float(np.sum(station)),
        "circulation": float(np.sum(omega[14:40, 18:157])),
        "enstrophy": float(np.sum(wake ** 2)),
        "momentum_flux": float(np.sum(station * (1.0 - station))),
        "peak_vorticity": float(np.max(np.abs(wake))),
    }


def rdb_quantities(field: np.ndarray) -> dict[str, float]:
    """field is (128, 128, 1): a depth field with a spreading front."""
    height = field[:, :, 0]
    interior = height[12:116, 13:115]
    rows, columns = interior.shape
    yy, xx = np.mgrid[0:rows, 0:columns]
    radius = np.hypot(yy - (rows - 1) / 2.0, xx - (columns - 1) / 2.0)
    gradient = np.hypot(*np.gradient(interior))

    bins = np.arange(0, radius.max() + 1.0, 1.0)
    index = np.digitize(radius.ravel(), bins) - 1
    profile = np.zeros(len(bins) - 1)
    counts = np.zeros(len(bins) - 1)
    np.add.at(profile, index, interior.ravel())
    np.add.at(counts, index, 1.0)
    profile = profile / np.maximum(counts, 1.0)

    peak = float(profile.max())
    above = np.where(profile >= 0.5 * peak)[0]

    return {
        "volume": float(np.sum(interior)),
        "radial_moment": float(np.sum(radius * interior)),
        "front_radius": float(bins[above.max()] if above.size else np.nan),
        "max_gradient": float(np.max(gradient)),
        "front_gradient": float(np.sum(gradient * (radius > 0.75 * radius.max()))
                                / max(np.sum(radius > 0.75 * radius.max()), 1)),
    }


DATASETS = {
    "nc": {
        "data": ROOT / "data" / "cylinder2d_q1.npy",
        "bundle": ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz",
        "quantities": live_only(nc_quantities),
        "stride": 1,
    },
    "rdb": {
        "data": ROOT / "data" / "rdb_h5.npy",
        "bundle": ROOT / "artifacts" / "pod_bases" / "rdb_h5" / "pod_base_bundle.npz",
        "quantities": live_only(rdb_quantities),
        "stride": 2,
    },
}


def grams_for(basis: np.ndarray, shape: tuple[int, int, int]) -> list[np.ndarray]:
    """G_b[i, j] = <P_b B_i, P_b B_j> for the flow at hand."""
    modes = basis.reshape(128, *shape)
    grams = [np.zeros((128, 128)) for _ in BANDS]
    for channel in range(shape[-1]):
        buffer = [np.empty((shape[0] * shape[1], 128)) for _ in BANDS]
        for index, mode in enumerate(modes):
            comp = decompose_field_2d(np.ascontiguousarray(mode[:, :, channel]))
            for k, name in enumerate(BANDS):
                buffer[k][:, index] = np.asarray(comp[name], dtype=np.float64).ravel()
        for k in range(len(BANDS)):
            grams[k] += buffer[k].T @ buffer[k]
    return grams


def blocked_folds(size: int, count: int) -> list[np.ndarray]:
    edges = np.linspace(0, size, count + 1).astype(int)
    return [np.arange(edges[i], edges[i + 1]) for i in range(count)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--datasets", nargs="+", default=["nc", "rdb"])
    parser.add_argument("--folds", choices=("random", "blocked"), default="random",
                        help="random measures the conditional information in X_k; "
                             "blocked additionally asks whether it transports in time")
    parser.add_argument("--no-mlp", action="store_true",
                        help="skip the small network, keeping the linear and quadratic fits")
    args = parser.parse_args()

    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    started = time.time()
    payload = {"config": {"blocks": N_BLOCKS, "tolerances": list(TOLERANCES)},
               "datasets": {}}

    for dataset in args.datasets:
        spec = DATASETS[dataset]
        fields = np.load(str(spec["data"]), mmap_mode="r")
        bundle = np.load(str(spec["bundle"]), allow_pickle=True)
        basis = np.asarray(bundle["pod_basis"], dtype=np.float64).reshape(128, -1)
        coefficients = np.asarray(bundle["coefficients"], dtype=np.float64)
        block = np.asarray(bundle["pod_basis"], dtype=np.float64).shape[1:]
        channels = block[-1]

        n_snapshots = fields.shape[0]
        minimum = np.full(n_snapshots, np.inf)
        energy = None
        values = None
        names = None
        for index in range(0, n_snapshots, spec["stride"]):
            field = np.asarray(fields[index], dtype=np.float64)
            task_ids, snapshot, band_energies = level_task_matrix(
                field, spec["quantities"])
            if values is None:
                names = task_ids
                values = np.empty((n_snapshots // spec["stride"], len(LEVELS), len(names)))
                energy = np.empty((n_snapshots // spec["stride"], len(BANDS)))
            slot = index // spec["stride"]
            values[slot] = snapshot
            energy[slot] = band_energies
            if slot % 500 == 0:
                print(f"  {dataset} {index}/{n_snapshots} at {time.time() - started:.0f} s",
                      flush=True)

        full = values[:, -1, :]
        scale = full.std(axis=0)
        damage = normalised_damage(values, scale)
        cumulative_energy = cumulative_energy_fraction(energy)

        entry = {"n_snapshots": int(values.shape[0]), "quantities": names,
                 "task_sd": {name: float(scale[k]) for k, name in enumerate(names)},
                 "energy_fraction": {f"level{LEVELS[k]}": float(
                     cumulative_energy[:, k].mean()) for k in range(len(LEVELS))},
                 "sufficiency": {}, "state_dependence": {}}

        for k, name in enumerate(names):
            entry["sufficiency"][name] = {}
            for tolerance in TOLERANCES:
                inside = damage[:, :, k] <= tolerance
                level = np.array([int(np.argmax(row)) + 1 if row.any() else 99
                                  for row in inside])
                entry["sufficiency"][name][f"tol{tolerance}"] = {
                    "level_counts": {str(L + 1): int((level == L + 1).sum())
                                     for L in range(len(LEVELS))},
                    "median_level": float(np.median(level)),
                    "q90_level": float(np.quantile(level, 0.9)),
                    "fraction_unsatisfied": float(np.mean(level == 99)),
                    "damage_by_level": {LEVELS[L]: float(damage[:, L, k].mean())
                                        for L in range(len(LEVELS))},
                }
            # does the necessary level move with the flow state?
            fine = (energy[:, 3] + energy[:, 4]) / energy.sum(axis=1)
            level = np.array([int(np.argmax(row)) + 1 if row.any() else 99
                              for row in damage[:, :, k] <= TOLERANCES[0]])
            from scipy.stats import spearmanr

            def safe_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
                if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                    return None
                return float(spearmanr(x, y).statistic)

            entry["state_dependence"][name] = {
                "vs_quantity": safe_correlation(level, full[:, k]),
                "vs_fine_energy_fraction": safe_correlation(level, fine),
                "level_range": [int(level.min()), int(level.max())],
            }

        # ── experiment 2: truncation versus information ──
        grams = grams_for(basis, block)
        entry["experiment2"] = {}
        folds = blocked_folds(values.shape[0], N_BLOCKS)
        if args.folds == "random":
            shuffled = np.random.default_rng(0).permutation(values.shape[0])
            folds = [np.sort(part) for part in np.array_split(shuffled, N_BLOCKS)]
        entry["fold_scheme"] = args.folds
        for k, name in enumerate(names):
            target = full[:, k]
            entry["experiment2"][name] = {}
            for level in range(len(LEVELS)):
                selector = sum(grams[b] for b in range(level + 1))
                features = coefficients[::spec["stride"]] @ selector.T
                direct = np.sqrt(np.mean((values[:, level, k] - target) ** 2))

                predicted = {"ridge": np.zeros_like(target),
                             "quadratic": np.zeros_like(target),
                             "mlp": np.zeros_like(target)}
                for fold in folds:
                    train = np.setdiff1d(np.arange(target.size), fold)
                    spread = features[train].std(axis=0)
                    useful = spread > 1e-8 * spread.max()
                    centre = features[train][:, useful].mean(axis=0)
                    design_linear = (features[:, useful] - centre) / spread[useful]
                    _, values_svd, right = np.linalg.svd(design_linear[train],
                                                         full_matrices=False)
                    rank = int(np.sum(values_svd > 1e-8 * values_svd.max()))
                    rank = max(1, min(16, rank))
                    scores = design_linear @ right[:rank].T
                    quadratic = np.hstack([
                        scores, scores ** 2,
                        (scores[:, :4, None] * scores[:, None, :4]).reshape(-1, 16)])
                    for model_name, design in (("ridge", design_linear),
                                               ("quadratic", quadratic),
                                               ("mlp", quadratic)):
                        if model_name == "ridge":
                            # plain least squares: with alpha far below the smallest
                            # singular value sklearn's normal-equation solver loses all
                            # its digits, so the linear model is solved directly
                            shift = design[train].mean(axis=0)
                            target_shift = target[train].mean()
                            weight = np.linalg.lstsq(design[train] - shift,
                                                     target[train] - target_shift,
                                                     rcond=None)[0]
                            fitted = (design[fold] - shift) @ weight + target_shift
                            predicted[model_name][fold] = fitted
                            continue
                        if model_name == "quadratic":
                            model = Ridge(alpha=1.0).fit(design[train], target[train])
                        else:
                            if args.no_mlp:
                                predicted[model_name][fold] = float(target[train].mean())
                                continue
                            model = make_pipeline(
                                StandardScaler(),
                                MLPRegressor(hidden_layer_sizes=(32, 32), alpha=1e-3,
                                             early_stopping=True, n_iter_no_change=10,
                                             max_iter=800, random_state=0))
                            model.fit(design[train], target[train])
                        predicted[model_name][fold] = model.predict(design[fold])

                entry["experiment2"][name][LEVELS[level]] = {
                    "direct": float(direct),
                    **{key: float(np.sqrt(np.mean((value - target) ** 2)))
                       for key, value in predicted.items()},
                }
            baseline = entry["experiment2"][name]["all"]
            entry["experiment2"][name]["reference"] = {
                "predicting_constant": float(np.sqrt(np.mean((target - target.mean()) ** 2))),
                "from_full_coefficients": baseline,
            }

        payload["datasets"][dataset] = entry
        print(f"{dataset} done at {time.time() - started:.0f} s", flush=True)

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {args.output} in {payload['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
