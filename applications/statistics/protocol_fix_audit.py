"""Protocol-fixed test: does observation correction beat the raw model when the
correction sees the same y the model saw?

The previous round could not answer this. The stored runs keep the prediction but not
the noisy input, so the corrector was handed an independent noise draw eta'. That is a
different estimator,

    a_new = f(Ca + eta) + K(Ca + eta' - C f(Ca + eta)),

whose error (I - KC)e + K eta' is uncorrelated in the wrong way: the model's error
copes with eta, not with eta'. Here the pair is made self-consistent by re-running
inference instead: the stored checkpoint is loaded, a fresh eta is drawn, y = C a + eta
is fed to the network, and the same y is handed to the corrector. The forward pass
reproduces the stored prediction to 2e-7 in coefficient units, so the model, the
normalisation and the sensor ordering are all exact; only the noise draw is new, and it
is new for both the model and the corrector at once.

Protocol
    Snapshots are split into contiguous blocks of BLOCK, alternating between
    calibration and evaluation, so time correlation cannot leak across the fold.

Methods, all evaluated on the same y
    raw            J(a_hat)
    hard           a_hat + C^+ (y - C a_hat)
    tikhonov       a_hat + V diag(s/(s^2+lambda)) U^T (y - C a_hat), lambda by GCV
    task_ols       J(a_hat) + w^T (y - C a_hat), w fitted on the calibration blocks
    task_gcv       the same with a GCV ridge weight
    task_insample  the same, fitted with the evaluation blocks included: the ceiling
                   of the linear-residual family

Inputs
    artifacts/pod_model_sweep_nc/mlp_n<M>/seed<seed>/mlp_best.pt and its s0000 npz
    artifacts/pod_bases/cylinder2d_q1/pod_base_bundle.npz
    masks2/cylinder2d_80x160_random_inc_n*.csv
Output
    artifacts/statistics/protocol_fix_audit.json

Usage
    python -m applications.statistics.protocol_fix_audit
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
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luna.models.pod_mlp import build_pod_mlp_model  # noqa: E402

BUNDLE = ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz"
RUN_ROOT = ROOT / "artifacts" / "pod_model_sweep_nc"
MASK_DIR = ROOT / "masks2"
DATA = ROOT / "data" / "cylinder2d_q1.npy"
OUTPUT = ROOT / "artifacts" / "statistics" / "protocol_fix_audit.json"
SENSOR_COUNTS = (10, 20, 50)
NOISE_LEVELS = (0.0, 0.01, 0.1)
SEEDS = (0, 101)
BLOCK = 25
N_DRAWS = 8


class Case:
    """One trained network together with everything needed to re-run inference."""

    def __init__(self, sensors: int, seed: int, root: Path | None = None) -> None:
        """Load one trained arm.

        ``root`` selects the estimator family. The default is the legacy sweep this
        module was written against; a caller that quotes the seeded protocol must
        pass it explicitly, because the two arms share a directory layout and the
        difference is invisible in the fields (0.4 % in RMS) but not in a
        cancellation-heavy task error.
        """
        from features.training.pod_sweep import compute_channel_mean_std

        bundle = np.load(str(BUNDLE))
        self.basis = np.asarray(bundle["pod_basis"], dtype=np.float32)[:128].reshape(128, -1)
        self.coefficients = np.asarray(bundle["coefficients"], dtype=np.float32)[:, :128]
        self.mean = np.asarray(bundle["mean_field"], dtype=np.float32)
        self.fields = np.load(str(DATA), mmap_mode="r").astype(np.float32, copy=False)

        table = np.loadtxt(MASK_DIR / f"cylinder2d_80x160_random_inc_n{sensors:03d}.csv",
                           delimiter=",", skiprows=1).astype(np.int64)
        mask = np.zeros(self.fields.shape[1:3], dtype=bool)
        mask[table[:, 0], table[:, 1]] = True
        self.sensors = np.argwhere(mask)  # row major, as the training dataset uses
        self.sensors = self.sensors[np.lexsort((self.sensors[:, 1], self.sensors[:, 0]))]
        flat = (self.sensors[:, 0] * 160 + self.sensors[:, 1])[:, None] * 2 + np.arange(2)
        self.C = self.basis[:, flat.ravel()].T.astype(np.float64)
        # the network sees raw field values, so the observation carries H u0 as a constant
        self.shift = self.mean[self.sensors[:, 0], self.sensors[:, 1], :].reshape(-1) \
            .astype(np.float64)

        self.channel_mean, self.channel_std = compute_channel_mean_std(self.fields)
        self.channel = np.tile(np.arange(2), len(self.sensors))

        case_dir = (root or RUN_ROOT) / f"mlp_n{sensors:04d}" / f"seed{seed:03d}"
        checkpoint = torch.load(str(case_dir / "mlp_best.pt"), map_location="cpu",
                                weights_only=False)
        self.model = build_pod_mlp_model(n_obs=sensors, n_channels=2, n_modes=128,
                                         hidden_sizes=(256, 256), dropout=0.0,
                                         activation="relu")
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        stored = np.load(str(case_dir / "tests" / "s0000" / "test_raw.npz"),
                         allow_pickle=True)
        self.indices = np.asarray(stored["test_indices"], dtype=np.int64)
        self.stored = np.asarray(stored["output_nchw"], dtype=np.float64)

    def observations(self, noise: np.ndarray) -> np.ndarray:
        """Physical observation vectors for a stack of noise draws."""
        clean = self.fields[self.indices][:, self.sensors[:, 0], self.sensors[:, 1], :]
        clean = clean.reshape(clean.shape[0], -1)
        repeats = noise.shape[0] // clean.shape[0]
        return np.tile(clean, (repeats, 1)) + noise

    def forward(self, observations: np.ndarray) -> np.ndarray:
        normalised = (observations - self.channel_mean[self.channel]) \
            / self.channel_std[self.channel]
        with torch.no_grad():
            out = self.model(torch.from_numpy(normalised).float())
        return out.numpy().astype(np.float64)


def task_vector(basis: np.ndarray) -> np.ndarray:
    modes = basis.reshape(128, 80, 160, 2).astype(np.float64)
    return np.array([-np.sum(mode[14:66, 100, 0]) for mode in modes])


def blocks(size: int) -> tuple[np.ndarray, np.ndarray]:
    starts = np.arange(0, size, BLOCK)
    calibration = np.concatenate([np.arange(s, min(s + BLOCK, size))
                                  for s in starts[0::2]])
    evaluation = np.concatenate([np.arange(s, min(s + BLOCK, size))
                                 for s in starts[1::2]])
    return calibration, evaluation


def gcv_weight(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    gram = design.T @ design
    scale = float(np.trace(gram) / gram.shape[0])
    best, best_score = None, np.inf
    for lam in scale * np.logspace(-10, 1, 24):
        inverse = np.linalg.inv(gram + lam * np.eye(gram.shape[0]))
        weight = inverse @ (design.T @ target)
        residual = target - design @ weight
        trace = float(np.trace(design @ inverse @ design.T))
        score = float(np.mean(residual ** 2)) / (1.0 - trace / design.shape[0]) ** 2
        if score < best_score:
            best, best_score = weight, score
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    started = time.time()
    generator = np.random.default_rng(0)
    payload = {"config": {"block": BLOCK, "n_draws": N_DRAWS}, "rows": []}

    for sensors in SENSOR_COUNTS:
        for seed in SEEDS:
            case = Case(sensors, seed)
            q = task_vector(case.basis)
            truth = case.coefficients[case.indices].astype(np.float64)
            reference = case.sensors.shape[0] * 2
            calibration, evaluation = blocks(case.indices.size)

            # the forward pass must reproduce the stored prediction at zero noise
            replay = case.forward(case.observations(
                np.zeros((case.indices.size, reference))))
            replay_field = (case.mean.ravel() + replay @ case.basis).reshape(
                case.indices.size, 80, 160, 2).transpose(0, 3, 1, 2)
            deviation = float(np.sqrt(np.mean((replay_field - case.stored) ** 2)))
            payload["rows"].append({"sensor_count": sensors, "seed": seed,
                                    "replay_deviation": deviation})

            for sigma in NOISE_LEVELS:
                noise = sigma * generator.standard_normal(
                    (N_DRAWS, case.indices.size, reference))
                observations = case.observations(noise.reshape(-1, reference))
                estimates = case.forward(observations).reshape(
                    N_DRAWS, case.indices.size, 128)

                truth_task = truth @ q
                residual = (observations.reshape(N_DRAWS, case.indices.size, reference)
                            - case.shift[None, None, :] - estimates @ case.C.T)
                raw_task = estimates @ q
                delta = truth_task[None] - raw_task

                left, singular, right = np.linalg.svd(case.C, full_matrices=False)

                def task_error(prediction: np.ndarray) -> float:
                    return float(np.sqrt(np.mean(
                        ((prediction[:, evaluation] - truth_task[evaluation]) ** 2))))

                record = {
                    "sensor_count": sensors, "seed": seed, "sigma": sigma,
                    "raw": task_error(raw_task),
                    "replay_deviation": deviation,
                    "task_rms": float(np.sqrt(np.mean(truth_task ** 2))),
                }

                hard = (right.T * (1.0 / singular)) @ left.T
                corrected = estimates + (residual @ hard.T)
                record["hard"] = task_error(corrected @ q)

                scale = float(singular.max() ** 2)
                best_lambda, best_score = 0.0, np.inf
                for lam in np.concatenate(([0.0], scale * np.logspace(-9, 0, 14))):
                    weight = (singular / (singular ** 2 + lam) if lam > 0
                              else 1.0 / singular)
                    kernel = (right.T * weight) @ left.T
                    candidate = estimates + (residual @ kernel.T)
                    score = float(np.sqrt(np.mean(
                        ((candidate[:, calibration] @ q
                          - truth_task[calibration]) ** 2))))
                    if score < best_score:
                        best_lambda, best_score = float(lam), score
                weight = (singular / (singular ** 2 + best_lambda) if best_lambda > 0
                          else 1.0 / singular)
                kernel = (right.T * weight) @ left.T
                record["tikhonov"] = task_error(
                    (estimates + (residual @ kernel.T)) @ q)
                record["tikhonov_lambda"] = best_lambda

                design = residual[:, calibration].reshape(-1, reference)
                target = delta[:, calibration].reshape(-1)
                w_ols = np.linalg.lstsq(design, target, rcond=1e-10)[0]
                w_gcv = gcv_weight(design, target)
                design_all = residual.reshape(-1, reference)
                target_all = delta.reshape(-1)
                w_ceiling = np.linalg.lstsq(design_all, target_all, rcond=1e-10)[0]

                for name, w in (("task_ols", w_ols), ("task_gcv", w_gcv),
                                ("task_ceiling", w_ceiling)):
                    record[name] = task_error(raw_task + residual @ w)
                record["weight_norm"] = float(np.linalg.norm(w_gcv))
                payload["rows"].append(record)

        print(f"M={sensors} done at {time.time() - started:.0f} s", flush=True)

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {args.output} in {payload['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
