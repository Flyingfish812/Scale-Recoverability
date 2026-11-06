"""Train and evaluate every reconstruction estimator of the main paper.

Four estimators are compared: the closed-form least-squares map, Gappy POD, the POD-coefficient network and the convolutional estimator. They differ in what they store and in how they are trained, so the work is done by the routines in ``features.training.pod_sweep`` and ``features.training.vcnn_sweep``; this module defines the experiment grid and writes each run to the location that the statistics layer looks in (``features.training.estimator_runs``).

Grid
    sensor counts   10, 15, 20, 30, 50 of one fixed nested sequence
    noise levels    0, 1e-3, 1e-2, 1e-1, applied to the test measurements only
    training seeds  0, 101, 202 (the least-squares map is deterministic)

Pipeline
    previous  applications/pipelines/02_build_pod_bases.py
    this step trains the estimators into artifacts/
    next      applications/pipelines/04_compute_statistics.py

Each run writes ``tests/<noise code>/test_raw.npz`` holding the target fields, the reconstructions, the test snapshot indices and the noise level. For a given training seed every estimator is evaluated on the same test snapshots, which is what makes the configuration-wise comparisons of the statistics layer valid.

Outputs (main sequence, ``--family family_01``)
    artifacts/pod_model_sweep_nc/{mlp,ridge}_n{count:04d}/seed{seed:03d}/
    artifacts/gappy_closed_form_sweep_nc/gappy_n{count:04d}/seed000/
    artifacts/vcnn_results/vcnn_sweep_nc_2000[_seed{seed:03d}]/

Outputs (any other sensor family, used by the placement study)
    artifacts/derived/supplementary/predictions/{family}/...

Usage
    python applications/pipelines/03_train_estimators.py --models ridge gappy
    python applications/pipelines/03_train_estimators.py --models mlp --jobs 4
    python applications/pipelines/03_train_estimators.py --family family_02 --models mlp
    python applications/pipelines/03_train_estimators.py --check

``--check`` only reports which of the expected runs are present, which is the cheap way to confirm that the statistics layer will find its inputs.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.config import get_config  # noqa: E402
from features.sensors.mask_registry import (  # noqa: E402
    MASK_COUNTS,
    NC_PREFIX,
    load_nc_mask_bool,
)
from features.training.estimator_runs import (  # noqa: E402
    ESTIMATOR_ROOTS,
    FAMILY_ROOT,
    GAPPY_ROOT,
    noise_code,
)
from features.training.vcnn_config import (  # noqa: E402
    CheckpointConfig,
    DataSourceConfig,
    MaskConfig,
    SweepConfig,
    TrainConfig,
    VcnnConfig,
)
from features.training.vcnn_sweep import run_vcnn_sweep  # noqa: E402

DATA_ARRAY = ROOT / "data" / "cylinder2d_q1.npy"
POD_BUNDLE = ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz"
VCNN_ROOT = ROOT / "artifacts" / "vcnn_results"

# : Sensor sequence of the main experiments; the placement study uses the others.
MAIN_FAMILY = "family_01"

MODELS = ("mlp", "ridge", "gappy")

# : The convolutional estimator is retained as frozen evidence only: its stored
# : predictions stay readable and keep their place in the comparison, but the
# : training path is closed.  Re-opening it requires --allow-vcnn-training, so a
# : sweep cannot start one by accident.
FROZEN_MODELS = ("vcnn",)
ALL_MODELS = MODELS + FROZEN_MODELS
# : Estimators without a training seed, evaluated once per configuration.
DETERMINISTIC = ("ridge", "gappy")

# : Training settings of the convolutional estimator, as used for the paper.
VCNN_TRAINING = {
    "batch_size": 32, "num_epochs": 2000, "lr": 1e-3, "min_lr": 1e-5,
    "warmup_epochs": 5, "cosine_schedule": True, "early_stop": False,
    "weight_decay": 0.0, "val_ratio": 0.1, "test_ratio": 0.2,
}
# : Training settings of the POD-coefficient network.
MLP_TRAINING = {
    "num_epochs": 5000, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64,
    "early_patience": 30,
}
# : Truncated settings used by --smoke, which only exercises the code path.
SMOKE = {"vcnn_epochs": 2, "vcnn_batches": 2, "mlp_epochs": 2}
# : Grid of the convolutional estimator in the placement study: retraining it on : every family and noise level would be prohibitive, so the paper validates it : on two sequences with three sensor counts and two noise levels.
VCNN_VALIDATION = {"sensor_counts": (10, 30, 50), "sigmas": (0.0, 0.1), "seeds": (0,)}

# : Redirects every output below a scratch directory. ``--smoke`` sets it so that : a truncated test run can never overwrite a run that the paper depends on.
_SCRATCH: Path | None = None

# : MLP protocol of this invocation.  "legacy" writes to the arm trained on
# : 2026-10-23 without global seeding; "seeded" writes to the reproducible arm.
# : The root comes from features.training.estimator_runs so that the readers and
# : the writer cannot disagree about where a run lives.
_MLP_PROTOCOL = "seeded"


def _redirect(path: Path) -> Path:
    """Output path, moved under the scratch root while --smoke is active."""
    if _SCRATCH is None:
        return path
    return _SCRATCH / path.relative_to(ROOT / "artifacts")


# : Contiguous-holdout audit: is the random 70/10/20 split letting temporally : adjacent snapshots sit on both sides of the train/test boundary? One shedding : period is about 63 snapshots (supplement), so that is the guard gap; the : validation and inner test blocks keep the sizes of the random split.
BLOCKED_GUARD = 63
BLOCKED_N_TEST = 300
BLOCKED_N_VAL = 120
BLOCKED_PLACEMENTS = {
    0: {"val": (500, 500 + BLOCKED_N_VAL), "test": (683, 683 + BLOCKED_N_TEST)},
    1: {"val": (900, 900 + BLOCKED_N_VAL), "test": (1083, 1083 + BLOCKED_N_TEST)},
    2: {"val": (200, 200 + BLOCKED_N_VAL), "test": (383, 383 + BLOCKED_N_TEST)},
}


def blocked_split(placement: int, n_total: int) -> dict[str, np.ndarray]:
    """Contiguous train | val | test blocks with a guard gap around the test block.

    ``test`` carries the guard rows (tests kept the same size as the random split), so the saved predictions can be evaluated on the narrower inner block later; ``test_inner`` is that block. Every guard row is excluded from training, which is the whole point of the audit.
    """
    spec = BLOCKED_PLACEMENTS[placement]
    guard = int(BLOCKED_GUARD)
    val = np.arange(spec["val"][0], spec["val"][1], dtype=np.int64)
    inner = np.arange(spec["test"][0], spec["test"][1], dtype=np.int64)
    test = np.sort(np.concatenate([
        inner,
        np.arange(inner[0] - guard, inner[0], dtype=np.int64),
        np.arange(inner[-1] + 1, inner[-1] + 1 + guard, dtype=np.int64),
    ]))
    excluded = set(test.tolist()) | set(val.tolist())
    train = np.asarray([i for i in range(n_total) if i not in excluded], dtype=np.int64)
    return {"train": train, "val": val, "test": test, "test_inner": inner}


def build_blocked_bundle(split: dict[str, np.ndarray], out_path: Path,
                         rank: int = 128) -> Path:
    """POD bundle of the blocked *training* set, built with the paper's routine.

    Uses ``luna.pod.decomposition.compute_pod``, i.e. the same decomposition as
    ``applications/pipelines/02_build_pod_bases.py``, on the blocked training
    snapshots only, so the basis cannot see the held-out block. The coefficient array covers every snapshot, because the estimators read the coefficients of the validation/test rows from the bundle.
    """
    from luna.pod.decomposition import compute_pod

    raw = np.asarray(np.load(DATA_ARRAY, mmap_mode="r"), dtype=np.float64)
    n_total, sample_shape = int(raw.shape[0]), raw.shape[1:]
    flat = raw.reshape(n_total, -1)
    train_flat = flat[split["train"]]
    pod = compute_pod(train_flat, rank=rank)
    basis = np.asarray(pod["basis"])
    mean = np.asarray(pod["mean"])
    arrays = {
        "mean_field": mean.reshape(sample_shape),
        "pod_basis": basis.reshape((int(basis.shape[0]),) + tuple(sample_shape)),
        "coefficients": ((flat - mean[None, :]) @ basis.T).astype(np.float32),
    }
    for key in ("singular_values", "energy_ratio", "cumulative_energy"):
        if key in pod:
            arrays[key] = np.asarray(pod[key])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_path), **arrays)
    print(f"   [blocked] POD bundle of {len(split['train'])} training snapshots "
          f"-> {out_path}")
    return out_path


def mask_path(family: str, sensors: int) -> Path:
    """CSV of the nested sequence of one family with ``sensors`` locations."""
    if sensors not in MASK_COUNTS:
        raise ValueError(f"sensor count {sensors} is not one of {MASK_COUNTS}")
    if family == MAIN_FAMILY:
        return ROOT / "masks2" / f"{NC_PREFIX}_n{sensors:03d}.csv"
    return ROOT / "masks_families" / family / "masks" / f"{NC_PREFIX}_n{sensors:03d}.csv"


def output_root(model: str, family: str) -> Path:
    """Directory under which the runs of one estimator are written."""
    if model == "vcnn":
        path = VCNN_ROOT if family == MAIN_FAMILY else FAMILY_ROOT / family
    elif family == MAIN_FAMILY:
        if model == "gappy":
            path = GAPPY_ROOT
        elif model == "mlp" and _MLP_PROTOCOL == "seeded":
            path = ESTIMATOR_ROOTS["mlp_seeded"]
        else:
            path = ESTIMATOR_ROOTS[model]
    else:
        path = FAMILY_ROOT / family
    return _redirect(path)


def vcnn_root(training_seed: int, family: str) -> Path:
    """Checkpoint root of a convolutional run; seed 0 keeps the original name."""
    if family != MAIN_FAMILY:
        path = FAMILY_ROOT / family / "vcnn_train"
    elif training_seed == 0:
        path = VCNN_ROOT / "vcnn_sweep_nc_2000"
    else:
        path = VCNN_ROOT / f"vcnn_sweep_nc_2000_seed{training_seed:03d}"
    return _redirect(path)


def run_directory(model: str, family: str, sensors: int, sigma: float, seed: int) -> Path:
    """Directory in which one run stores its test output.

    The convolutional sweep names a model directory after its sensor count and mask seed, and marks the use of explicit mask files with ``_custom``. The placement study stores its runs in the same layout as the other estimators, so that all of them can be summarised by a single scan.
    """
    if model == "vcnn":
        if family == MAIN_FAMILY:
            name = f"vcnn_n{sensors:04d}_seed000_custom"
            return vcnn_root(seed, family) / name / "tests" / noise_code(sigma)
        return _redirect(FAMILY_ROOT / family / f"vcnn_n{sensors:04d}"
                         / f"seed{seed:03d}" / "tests" / noise_code(sigma))
    root = output_root(model, family)
    return root / f"{model}_n{sensors:04d}" / f"seed{seed:03d}" / "tests" / noise_code(sigma)


def expected_runs(models: list[str], family: str, sensor_counts: list[int],
                  sigmas: list[float], seeds: list[int]) -> list[dict]:
    """Every run the statistics layer will look for, with its expected path.

    Outside the main sequence the convolutional estimator is trained on the reduced grid of the placement study, so the requested grid is intersected with :data:`VCNN_VALIDATION` for that estimator only.
    """
    runs = []
    for model in models:
        model_counts, model_sigmas, model_seeds = sensor_counts, sigmas, seeds
        if model == "vcnn" and family != MAIN_FAMILY:
            model_counts = [M for M in sensor_counts if M in VCNN_VALIDATION["sensor_counts"]]
            model_sigmas = [s for s in sigmas if s in VCNN_VALIDATION["sigmas"]]
            model_seeds = [s for s in seeds if s in VCNN_VALIDATION["seeds"]]
        for sensors in model_counts:
            for seed in (0,) if model in DETERMINISTIC else model_seeds:
                for sigma in model_sigmas:
                    path = run_directory(model, family, sensors, sigma, seed) / "test_raw.npz"
                    runs.append({
                        "model": model, "sensor_count": sensors, "sigma": sigma,
                        "training_seed": seed, "path": path, "exists": path.exists(),
                    })
    return runs


def train_pod_case(model: str, family: str, sensors: int, seed: int,
                   sigmas: tuple[float, ...], device: str, smoke: bool,
                   split: dict[str, np.ndarray] | None = None,
                   pod_bundle: Path | None = None,
                   gappy_rank_cap: str = "scalars",
                   gappy_candidates: tuple[int, ...] | None = None) -> dict:
    """Train one POD-coefficient estimator on one sensor count and evaluate it."""
    from features.training import pod_sweep

    settings = {
        "family": family, "M": sensors, "data_path": DATA_ARRAY,
        "pod_bundle_path": pod_bundle or POD_BUNDLE,
        "mask_hw": load_nc_mask_bool(family, sensors),
        "out_root": output_root(model, family), "test_sigmas": sigmas, "verbose": False,
    }
    if model == "gappy":
        # The rank cap of the paper is the number of scalar observations (2M);
        # "locations" (M) reproduces the earlier sweep for the cap sensitivity.
        settings["rank_cap"] = gappy_rank_cap
        if gappy_candidates:
            settings["candidate_ranks"] = gappy_candidates
    if split is not None:
        # Explicit contiguous blocks instead of the default seed-0 random split.
        settings["test_indices"] = split["test"]
        if model == "mlp":
            settings["val_indices"] = split["val"]
    if model == "mlp":
        # Only the network has a training seed; the two closed-form estimators are deterministic and always use the seed-0 split.
        settings.update(MLP_TRAINING, training_seed=seed, device=device)
        if smoke:
            settings["num_epochs"] = SMOKE["mlp_epochs"]
        return pod_sweep.run_mlp_case(**settings)
    if model == "ridge":
        return pod_sweep.run_ridge_closed_form_case(**settings)
    if model == "gappy":
        return pod_sweep.run_gappy_case(**settings)
    raise ValueError(f"unknown POD estimator: {model!r}")


def train_vcnn(family: str, sensors: int, seed: int, sigmas: tuple[float, ...],
               device: str, smoke: bool,
               split: dict[str, np.ndarray] | None = None) -> dict:
    """Train the convolutional estimator on one sensor count and evaluate it."""
    root = vcnn_root(seed, family)
    summary = run_vcnn_sweep(
        data_config=DataSourceConfig(array_path=DATA_ARRAY, mmap=True),
        mask_config=MaskConfig(mode="csv", include_mask_channel=True, seed=0),
        model_config=VcnnConfig(
            hidden_channels=48, num_layers=8, kernel_size=7,
            input_representation="voronoi", include_mask_channel=True,
        ),
        train_config=TrainConfig(
            batch_size=VCNN_TRAINING["batch_size"],
            num_epochs=SMOKE["vcnn_epochs"] if smoke else VCNN_TRAINING["num_epochs"],
            val_ratio=VCNN_TRAINING["val_ratio"],
            test_ratio=VCNN_TRAINING["test_ratio"], lr=VCNN_TRAINING["lr"],
            min_lr=VCNN_TRAINING["min_lr"], warmup_epochs=VCNN_TRAINING["warmup_epochs"],
            use_cosine_schedule=VCNN_TRAINING["cosine_schedule"],
            early_stop=VCNN_TRAINING["early_stop"], device=device, seed=seed,
            normalize_mean_std=True, loss_type="mse",
            max_train_batches=SMOKE["vcnn_batches"] if smoke else None,
            progress_every=1,
        ),
        sweep_config=SweepConfig(
            mask_paths=(mask_path(family, sensors),), mask_seeds=(0,),
            train_noise_sigma=0.0, test_noise_sigmas=sigmas,
        ),
        checkpoint_root=root,
        checkpoint_options=CheckpointConfig(
            out_dir=root, save_best_only=True, save_last=True, prefix="vcnn",
        ),
        split_indices=None if split is None else {
            key: split[key] for key in ("train", "val", "test")},
    )
    if family != MAIN_FAMILY:
        place_family_output(family, sensors, seed, sigmas)
    return summary


def place_family_output(family: str, sensors: int, seed: int,
                        sigmas: tuple[float, ...]) -> list[Path]:
    """Move the placement-study output into the common run layout.

    The sweep writes its own directory names; the summary scans all estimators with one rule, so the test outputs of this estimator are copied to the same location the other estimators use. The reported quantities are evaluated on the copied files, so the check in ``--check`` is meaningful.
    """
    import shutil

    source = vcnn_root(seed, family) / f"vcnn_n{sensors:04d}_seed{seed:03d}_custom" / "tests"
    placed = []
    for sigma in sigmas:
        src = source / noise_code(sigma) / "test_raw.npz"
        if not src.exists():
            print(f"   [warn] no test output for M={sensors}, sigma={sigma}")
            continue
        dst_dir = run_directory("vcnn", family, sensors, sigma, seed)
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / "test_raw.npz")
        placed.append(dst_dir / "test_raw.npz")
    return placed


def run_one(job: tuple, *, family: str, sigmas: tuple[float, ...], device: str,
            smoke: bool, split: dict[str, np.ndarray] | None,
            pod_bundle: Path | None, gappy_rank_cap: str = "scalars",
            gappy_candidates: tuple[int, ...] | None = None) -> dict:
    """Train one (model, sensor count, seed) run.

    Module level on purpose: ``ProcessPoolExecutor`` has to pickle the callable, which a closure defined inside ``main`` cannot be.
    """
    model, sensors, seed = job
    print(f"   {model:6s} M={sensors:3d} seed={seed:3d}", flush=True)
    if model == "vcnn":
        return train_vcnn(family, sensors, seed, sigmas, device, smoke, split=split)
    return train_pod_case(model, family, sensors, seed, sigmas, device, smoke,
                          split=split, pod_bundle=pod_bundle,
                          gappy_rank_cap=gappy_rank_cap,
                          gappy_candidates=gappy_candidates)


def _run_one_packed(packed: tuple) -> dict:
    """Picklable trampoline used by the process pool."""
    job, options = packed
    return run_one(job, **options)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(ALL_MODELS))
    parser.add_argument("--allow-vcnn-training", action="store_true",
                        help="re-open the frozen convolutional training path (X-14: "
                             "the manuscript does not depend on new training)")
    parser.add_argument("--family", default=MAIN_FAMILY,
                        help="sensor family; family_01 is the main sequence")
    parser.add_argument("--sensor-counts", nargs="+", type=int, default=None)
    parser.add_argument("--sigmas", nargs="+", type=float, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--check", action="store_true", help="report present runs only")
    parser.add_argument("--smoke", action="store_true", help="truncated run to exercise the path")
    parser.add_argument("--split", choices=("random", "blocked"), default="random",
                        help="blocked: contiguous train/val/test blocks with a guard gap")
    parser.add_argument("--placement", type=int, default=0, choices=sorted(BLOCKED_PLACEMENTS),
                        help="which contiguous test block the blocked split uses")
    parser.add_argument("--out-root", default=None,
                        help="write every artifact below this root, so that the paper "
                             "artifacts are never touched by a sensitivity run")
    parser.add_argument("--gappy-rank-cap", choices=("locations", "scalars"),
                        default="scalars",
                        help="Gappy POD rank cap: scalars (m_obs = 2M, the protocol of "
                             "the paper, default) or locations (M, the earlier sweep)")
    parser.add_argument("--gappy-candidates", nargs="+", type=int, default=None,
                        help="candidate ranks of the Gappy POD validation search "
                             "(default: multiples of four up to 128)")
    parser.add_argument("--protocol", choices=("legacy", "seeded"), default="legacy",
                        help="which MLP arm to write: legacy (2026-10-23, unseeded) or "
                             "seeded (reproducible, own root)")
    args = parser.parse_args()

    global _MLP_PROTOCOL
    _MLP_PROTOCOL = args.protocol
    if "vcnn" in args.models and not args.allow_vcnn_training:
        raise SystemExit(
            "the convolutional estimator is frozen: its predictions are read from "
            "artifacts/vcnn_results and are not retrained.  Pass "
            "--allow-vcnn-training only if you have decided to reopen X-14.")

    cfg = get_config()
    sensor_counts = args.sensor_counts or cfg.M_values
    sigmas = args.sigmas or cfg.sigma_values
    seeds = args.seeds or cfg.mlp_seeds
    if args.smoke:
        global _SCRATCH
        _SCRATCH = ROOT / "artifacts" / "smoke"
        sensor_counts, sigmas, seeds = sensor_counts[:1], sigmas[:1], seeds[:1]
        print(f"[smoke] outputs are redirected to {_SCRATCH.relative_to(ROOT)}")

    if args.out_root and not args.smoke:
        _SCRATCH = Path(args.out_root).expanduser().resolve()
        print(f"[out-root] every artifact is written below {_SCRATCH}")

    split: dict[str, np.ndarray] | None = None
    pod_bundle: Path | None = None
    if args.split == "blocked":
        n_total = int(np.load(DATA_ARRAY, mmap_mode="r").shape[0])
        split = blocked_split(args.placement, n_total)
        pod_bundle = build_blocked_bundle(
            split, _redirect(POD_BUNDLE.parent / f"blocked_p{args.placement}.npz"), rank=128)
        print(f"[blocked] placement {args.placement}: train={len(split['train'])} "
              f"val={len(split['val'])} test={len(split['test'])} "
              f"inner={len(split['test_inner'])}")

    runs = expected_runs(args.models, args.family, sensor_counts, sigmas, seeds)
    if args.check:
        present = sum(run["exists"] for run in runs)
        print(f"[{args.family}] expected {len(runs)} runs, found {present}")
        missing = [run for run in runs if not run["exists"]]
        for run in missing[:20]:
            print(f"   missing {run['model']:6s} M={run['sensor_count']:3d} "
                  f"sigma={run['sigma']:g} seed={run['training_seed']:3d}")
        if len(missing) > 20:
            print(f"   ... and {len(missing) - 20} more")
        return 1 if missing else 0

    for path, label in ((DATA_ARRAY, "raw data"), (POD_BUNDLE, "POD basis")):
        if not path.exists():
            raise SystemExit(f"missing {label}: {path}")

    start = time.time()
    print(f"== training estimators on {args.family} (models={args.models}, "
          f"M={sensor_counts}, sigma={sigmas}, seeds={seeds})")

    jobs = [
        (model, sensors, seed)
        for model in args.models
        for sensors in sensor_counts
        for seed in seeds
        if model not in DETERMINISTIC or seed == seeds[0]
    ]

    options = {"family": args.family, "sigmas": tuple(sigmas), "device": args.device,
               "smoke": args.smoke, "split": split, "pod_bundle": pod_bundle,
               "gappy_rank_cap": args.gappy_rank_cap,
               "gappy_candidates": tuple(args.gappy_candidates) if args.gappy_candidates else None}
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(_run_one_packed, [(job, options) for job in jobs]))
    else:
        results = [run_one(job, **options) for job in jobs]

    print(f"[OK] {len(results)} runs trained ({time.time() - start:.1f}s)")
    missing = [
        run for run in expected_runs(args.models, args.family, sensor_counts, sigmas, seeds)
        if not run["exists"]
    ]
    if missing:
        print(f"   [warn] {len(missing)} runs are still missing after training")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
