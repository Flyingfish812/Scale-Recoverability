"""Pick a sensor budget on the validation split, report the outcome on the test split.

Why this producer exists
    The manuscript shows which scales each task needs, what the reduced space can
    represent, and what the estimators recover. A reader who wants to *use* that
    diagnosis needs one more step: choose a budget from data that is available
    before deployment, then see how often the chosen budget actually meets the
    task tolerance on held-out snapshots. This module runs exactly that protocol
    and nothing else -- no new training, no new flow data.

Protocol
    Split      the seed-0 random split of the paper: 1081 training frames,
               120 validation frames, 300 test frames.
    Budgets    M = 10, 15, 20, 30, 50 sensor locations from the nested layout.
    Arms       MLP (seed-0 checkpoint of the seeded arm) and the closed-form
               Ridge fit, both on the rank-128 reduced space.
    Rule       the smallest budget whose mean validation task error, divided by
               the frozen task scale s_J, meets the tolerance tau.
    Report     on the 300 test frames at the selected budget: mean error, the
               fraction of snapshots inside tau, and the 90th percentile. The
               test-optimal budget is reported alongside, so the cost of
               selecting on validation is visible.

Inputs
    data/cylinder2d_q1.npy, artifacts/pod_bases/cylinder2d_q1/pod_base_bundle.npz
    artifacts/pod_model_sweep_nc_seeded/mlp_n*/seed000/mlp_best.pt
    masks2/cylinder2d_80x160_random_inc_n*.csv
    paper-evidence/01_contracts/s_j.json
Output
    artifacts/statistics/budget_selection.json

Usage
    python -m applications.statistics.budget_selection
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import nc_quantities  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "budget_selection.json"
DATA = ROOT / "data" / "cylinder2d_q1.npy"
BUNDLE = ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz"
SCALES = ROOT / "paper-evidence" / "01_contracts" / "s_j.json"
SEEDED = ROOT / "artifacts" / "pod_model_sweep_nc_seeded"
RIDGE = ROOT / "artifacts" / "ridge_closed_form_sweep_nc"
MASKS = ROOT / "masks2"

TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
BUDGETS = (10, 15, 20, 30, 50)
TAU = 0.05
RANK = 128
TRAINING_SEED = 0
#: Ridge candidates of the paper's validation search.
LAMBDA_GRID = np.logspace(-8, 2, 21)


def mask_for(sensors: int) -> np.ndarray:
    """Boolean sensor mask of the nested layout at ``sensors`` locations."""
    table = np.loadtxt(MASKS / f"cylinder2d_80x160_random_inc_n{sensors:03d}.csv",
                       delimiter=",", skiprows=1)
    mask = np.zeros((80, 160), dtype=bool)
    mask[table[:, 0].astype(int), table[:, 1].astype(int)] = True
    return mask


def random_split(n_total: int, seed: int) -> dict[str, np.ndarray]:
    """The learned arm's own split, so the frames match its checkpoints."""
    from features.training.pod_sweep import split_indices
    return split_indices(n_total, int(seed))


def closed_form_split(n_total: int) -> dict[str, np.ndarray]:
    """The closed-form arm's split: same test frames, its own validation draw."""
    from features.training.pod_sweep import MLP_SEED0_TEST_NPZ, split_like_p0_seed0
    return split_like_p0_seed0(int(n_total), MLP_SEED0_TEST_NPZ)


def task_errors(field: np.ndarray, reference: np.ndarray,
                scales: dict[str, float]) -> dict[str, float]:
    """|J(reconstruction) - J(truth)| / s_J for the four wake tasks."""
    got = nc_quantities(field)
    want = nc_quantities(reference)
    return {task: abs(got[task] - want[task]) / scales[task] for task in TASKS}


def mlp_reconstructions(bundle: dict, fields: np.ndarray, mask: np.ndarray,
                        sensors: int, rows: np.ndarray) -> np.ndarray:
    """Run the stored seed-0 MLP checkpoint on the given frames."""
    import torch
    from features.training.pod_sweep import PODObservationDataset, reconstruct_field
    from luna.models.pod_mlp import build_pod_mlp_model

    checkpoint = SEEDED / f"mlp_n{sensors:04d}" / f"seed{TRAINING_SEED:03d}" / "mlp_best.pt"
    state = torch.load(str(checkpoint), map_location="cpu")
    model = build_pod_mlp_model(n_obs=sensors, n_channels=fields.shape[-1],
                                n_modes=RANK, hidden_sizes=(256, 256),
                                dropout=0.0, activation="relu")
    model.load_state_dict(state["state_dict"])
    model.eval()

    dataset = PODObservationDataset(fields, mask, bundle["coefficients"],
                                    noise_sigma=0.0, normalize=True,
                                    seed=TRAINING_SEED)
    out = []
    with torch.no_grad():
        for index in rows:
            observation, _ = dataset[int(index)]
            predicted = model(observation.unsqueeze(0)).numpy().ravel()
            out.append(reconstruct_field(predicted, bundle["basis"],
                                         bundle["mean"]))
    return np.asarray(out, dtype=np.float64)


def ridge_reconstructions(bundle: dict, fields: np.ndarray, mask: np.ndarray,
                          rows: np.ndarray, split: dict[str, np.ndarray]
                          ) -> np.ndarray:
    """Closed-form Ridge of the paper, refitted on the training split.

    Same recipe as ``features.training.pod_sweep.run_ridge_closed_form_case``:
    per-entry observation normalization from the flattened training mean field,
    coefficient standardization, ridge with an unpenalized intercept, and the
    penalty chosen on the validation split.
    """
    obs_rows = np.argwhere(mask)
    n_obs = int(obs_rows.shape[0])
    channels = int(fields.shape[-1])
    flat_basis = bundle["basis"].reshape(RANK, -1).T
    mean_flat = bundle["mean"].ravel()

    def observations(selection: np.ndarray) -> np.ndarray:
        values = np.empty((len(selection), n_obs * channels))
        for position, index in enumerate(selection):
            values[position] = fields[int(index)][obs_rows[:, 0], obs_rows[:, 1], :].ravel()
        return values

    train_f = fields[split["train"]]
    train_obs = observations(split["train"])
    obs_mean = np.mean(train_f, axis=0).ravel()[: n_obs * channels]
    obs_std = np.std(train_f, axis=0).ravel()[: n_obs * channels] + 1e-8

    train_coeff = bundle["coefficients"][split["train"]]
    coeff_mean = np.mean(train_coeff, axis=0)
    coeff_std = np.std(train_coeff, axis=0) + 1e-8

    train_x = np.concatenate([(train_obs - obs_mean) / obs_std,
                              np.ones((len(split["train"]), 1))], axis=1)
    train_y = (train_coeff - coeff_mean) / coeff_std
    val_x = np.concatenate([(observations(split["val"]) - obs_mean) / obs_std,
                            np.ones((len(split["val"]), 1))], axis=1)
    val_y = (bundle["coefficients"][split["val"]] - coeff_mean) / coeff_std

    gram = train_x.T @ train_x
    cross = train_x.T @ train_y
    best_loss, best_weights = np.inf, None
    for lam in LAMBDA_GRID:
        penalty = np.eye(gram.shape[0])
        penalty[-1, -1] = 0.0
        weights = np.linalg.solve(gram + lam * penalty, cross)
        loss = float(np.mean((val_x @ weights - val_y) ** 2))
        if loss < best_loss:
            best_loss, best_weights = loss, weights

    target_x = np.concatenate([(observations(rows) - obs_mean) / obs_std,
                               np.ones((len(rows), 1))], axis=1)
    coefficients = (target_x @ best_weights) * coeff_std + coeff_mean
    flat = mean_flat[None, :] + coefficients @ flat_basis.T
    return flat.reshape(len(rows), *bundle["mean"].shape)


def summarise(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(values.mean()),
            "median": float(np.median(values)),
            "q90": float(np.quantile(values, 0.9)),
            "fraction_within_tau": float(np.mean(values <= TAU)),
            "n": int(values.size)}


def select_budget(grid: dict[int, dict[str, np.ndarray]], task: str,
                  rule: str) -> int | None:
    """Smallest budget whose validation error meets tau under ``rule``."""
    for budget in BUDGETS:
        values = grid[budget][task]
        if rule == "mean" and values.mean() <= TAU:
            return budget
        if rule == "q90" and np.quantile(values, 0.9) <= TAU:
            return budget
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--rules", nargs="+", default=["mean", "q90"])
    args = parser.parse_args()

    started = time.time()
    frozen = json.loads(SCALES.read_text(encoding="utf-8"))
    scales = {task: float(entry["sJ"])
              for task, entry in frozen["nc"]["nc_seed0"].items()}

    archive = np.load(str(BUNDLE))
    bundle = {"basis": np.asarray(archive["pod_basis"], dtype=np.float64)[:RANK],
              "coefficients": np.asarray(archive["coefficients"], dtype=np.float64)[:, :RANK],
              "mean": np.asarray(archive["mean_field"], dtype=np.float64)}
    fields = np.asarray(np.load(str(DATA), mmap_mode="r"), dtype=np.float64)
    splits = {"mlp": random_split(int(fields.shape[0]), TRAINING_SEED),
              "ridge": closed_form_split(int(fields.shape[0]))}
    for name, split in splits.items():
        print(f"{name} split: train={len(split['train'])} "
              f"val={len(split['val'])} test={len(split['test'])}")

    arms = {}
    for arm in ("mlp", "ridge"):
        split = splits[arm]
        grid = {}
        for sensors in BUDGETS:
            mask = mask_for(sensors)
            if arm == "mlp":
                val_fields = mlp_reconstructions(bundle, fields, mask, sensors,
                                                 split["val"])
                test_fields = mlp_reconstructions(bundle, fields, mask, sensors,
                                                  split["test"])
            else:
                val_fields = ridge_reconstructions(bundle, fields, mask,
                                                   split["val"], split)
                test_fields = ridge_reconstructions(bundle, fields, mask,
                                                    split["test"], split)
            val_error = {task: [] for task in TASKS}
            test_error = {task: [] for task in TASKS}
            for position, index in enumerate(split["val"]):
                for task, value in task_errors(val_fields[position],
                                               fields[int(index)], scales).items():
                    val_error[task].append(value)
            for position, index in enumerate(split["test"]):
                for task, value in task_errors(test_fields[position],
                                               fields[int(index)], scales).items():
                    test_error[task].append(value)
            grid[sensors] = {
                "val": {task: np.asarray(values) for task, values in val_error.items()},
                "test": {task: np.asarray(values) for task, values in test_error.items()},
            }
            print(f"  {arm} M={sensors:2d}  "
                  + "  ".join(f"{task[:4]} {grid[sensors]['val'][task].mean():.4f}"
                              for task in TASKS), flush=True)
        arms[arm] = grid

    report = {
        "schema": "budget_selection/v1",
        "description": "Budget chosen on the 120 validation frames of the seed-0 "
                       "random split and reported on the 300 test frames.",
        "tolerance_tau": TAU,
        "budgets": list(BUDGETS),
        "rank": RANK,
        "training_seed": TRAINING_SEED,
        "split_sizes": {arm: {key: int(len(value)) for key, value in split.items()}
                        for arm, split in splits.items()},
        "scale_note": "task errors are |dJ| / s_J with the frozen s_J of the "
                      "main text, the same normalization as the random-split "
                      "tables",
        "arms": {},
        "runtime_s": None,
    }
    for arm, grid in arms.items():
        entry = {"rules": {}, "grid": {}}
        for budget in BUDGETS:
            entry["grid"][str(budget)] = {
                "validation": {task: summarise(grid[budget]["val"][task])
                               for task in TASKS},
                "test": {task: summarise(grid[budget]["test"][task])
                         for task in TASKS},
            }
        for rule in args.rules:
            selected = {}
            for task in TASKS:
                budget = select_budget({b: grid[b]["val"] for b in BUDGETS},
                                       task, rule)
                oracle = select_budget({b: grid[b]["test"] for b in BUDGETS},
                                       task, rule)
                record = {"chosen_budget": budget}
                if budget is not None:
                    record["test_at_chosen"] = summarise(grid[budget]["test"][task])
                    record["validation_at_chosen"] = summarise(grid[budget]["val"][task])
                if oracle is not None:
                    record["oracle_budget"] = oracle
                    record["test_at_oracle"] = summarise(grid[oracle]["test"][task])
                selected[task] = record
            entry["rules"][rule] = selected
        report["arms"][arm] = entry
    report["runtime_s"] = round(time.time() - started, 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    # Per-frame errors, so a different tolerance, quantile or selection rule can
    # be recomputed later without rerunning the estimators.
    frames = {}
    for arm, grid in arms.items():
        for budget in BUDGETS:
            for split_name in ("val", "test"):
                for task in TASKS:
                    key = f"{arm}_M{budget:02d}_{split_name}_{task}"
                    frames[key] = grid[budget][split_name][task].astype(np.float32)
    np.savez_compressed(args.output.with_name("budget_selection_frames.npz"), **frames)
    print(f"[OK] {args.output.relative_to(ROOT)} ({report['runtime_s']} s), "
          f"{len(frames)} error vectors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
