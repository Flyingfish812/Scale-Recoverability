"""Does the number of bands a task needs depend on the flow state?

The truncation curves give one stopping level per task, which reads as a property
of the task. It is not: the same task needs fewer bands on a quiet frame and more
bands on a frame where the fine scales carry more of the motion. This producer
measures that dependence directly, per snapshot, and puts a time-block interval
around it:

    required_level(snapshot, task) = first k with E_J(k)/s_J <= tolerance
    state(snapshot)                = share of energy in the two finest bands

A snapshot is not an independent sample here: consecutive frames of a wake are
correlated over the shedding period. The interval therefore resamples time blocks
of the length that ``temporal_dependence.json`` derived from that period, not
individual frames, and the block length travels with every reported number.

Inputs
    data/cylinder2d_q1.npy, artifacts/statistics/temporal_dependence.json
Output
    artifacts/statistics/state_scale_requirement.json

Usage
    python -m applications.statistics.state_scale_requirement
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
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import (  # noqa: E402
    TOLERANCES,
    nc_quantities,
)
from features.metrics.truncation import (  # noqa: E402
    LEVELS,
    NEVER,
    first_level_within,
    level_task_matrix,
    normalised_damage,
)
from features.statistics.block_bootstrap import block_bootstrap  # noqa: E402
from luna.core.constants import (  # noqa: E402
    DEFAULT_LEVEL,
    DEFAULT_MODE,
    DEFAULT_WAVELET,
)
from luna.core.progress import track  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "state_scale_requirement.json"
TEMPORAL = ROOT / "artifacts" / "statistics" / "temporal_dependence.json"
DATA = ROOT / "data" / "cylinder2d_q1.npy"
#: The same frozen denominator the rest of the paper uses: the population
#: standard deviation over the 1201 frames complementary to the seed's test set.
#: Reading it here keeps one s_J definition across the truncation curves, the
#: task-risk tables and this state-dependence table.
SCALES = ROOT / "paper-evidence" / "01_contracts" / "s_j.json"

# : The tasks whose state dependence the manuscript shows. Same live set as the
# : truncation curves, minus the ones whose stopping level never moves.
TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
N_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260806
CI_LEVEL = 95.0


def block_length() -> tuple[int, str]:
    if not TEMPORAL.exists():
        return 1, "no temporal-dependence artifact; snapshot bootstrap"
    suggested = json.loads(TEMPORAL.read_text(encoding="utf-8"))["suggested_block_length"]
    chosen = int(suggested["chosen_block_length"])
    return chosen, (f"{chosen} snapshots from temporal_dependence.json "
                    f"({suggested['method']})")


def block_interval(samples: np.ndarray, block_len: int) -> dict:
    """Percentile interval of the mean, resampling time blocks."""
    distribution = block_bootstrap(
        samples.reshape(-1, 1), lambda rows: float(np.mean(rows[:, 0])),
        block_len=block_len, n_resamples=N_RESAMPLES, seed=BOOTSTRAP_SEED,
        method="moving_block")
    alpha = (100.0 - CI_LEVEL) / 2.0
    return {"mean": float(np.mean(samples)),
            "low": float(np.percentile(distribution, alpha)),
            "high": float(np.percentile(distribution, 100.0 - alpha)),
            "block_length": int(block_len)}


def spearman_interval(x: np.ndarray, y: np.ndarray, block_len: int) -> dict:
    """Spearman correlation with a moving-block interval over snapshot pairs."""
    observed = float(sp_stats.spearmanr(x, y).statistic)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    n = x.size
    draws = np.empty(N_RESAMPLES)
    for draw in range(N_RESAMPLES):
        starts = rng.randint(0, max(n - block_len + 1, 1), size=int(np.ceil(n / block_len)))
        index = (starts[:, None] + np.arange(block_len)[None, :]).reshape(-1)[:n]
        value = sp_stats.spearmanr(x[index], y[index]).statistic
        draws[draw] = value if np.isfinite(value) else np.nan
    alpha = (100.0 - CI_LEVEL) / 2.0
    return {"rho": observed,
            "low": float(np.nanpercentile(draws, alpha)),
            "high": float(np.nanpercentile(draws, 100.0 - alpha)),
            "block_length": int(block_len),
            "n_resamples": int(N_RESAMPLES)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tolerance", type=float, default=TOLERANCES[1],
                        help="relative task tolerance that defines the required level")
    args = parser.parse_args()

    started = time.time()
    blocks, block_note = block_length()
    data = np.load(str(DATA), mmap_mode="r")
    frames = list(range(data.shape[0]))

    required = {task: [] for task in TASKS}
    fine_share = []
    state_values = {task: [] for task in TASKS}
    for index in track(frames, label="frames"):
        field = np.asarray(data[index], dtype=np.float64)
        _, matrix, energies = level_task_matrix(field, nc_quantities)
        damage = normalised_damage(matrix, np.ones(matrix.shape[1]))
        values = nc_quantities(field)
        for task in TASKS:
            state_values[task].append(float(values[task]))
        for column, task in enumerate(nc_quantities(field).keys()):
            if task in required:
                required[task].append(damage[:, column].copy())
        total = float(energies.sum())
        fine_share.append(float((energies[3] + energies[4]) / total) if total > 0 else np.nan)

    fine_share = np.asarray(fine_share)
    frozen = json.loads(SCALES.read_text(encoding="utf-8"))["nc"]["nc_seed0"]
    table = {}
    for task in TASKS:
        curve = np.asarray(required[task])            # (frames, levels), unnormalised
        scale = float(frozen[task]["sJ"])
        damage = curve / max(scale, 1e-30)
        level = np.asarray([first_level_within(row, args.tolerance) for row in damage])
        usable = level != NEVER
        entry = {
            "n_snapshots": int(level.size),
            "tolerance": float(args.tolerance),
            "s_J": scale,
            "required_level_median": float(np.median(level[usable])) if usable.any() else None,
            "required_level_q90": float(np.quantile(level[usable], 0.9)) if usable.any() else None,
            "fraction_never_satisfied": float(np.mean(~usable)),
            "level_counts": {str(k): int((level == k).sum()) for k in range(1, len(LEVELS) + 1)},
            "level_interval": block_interval(level[usable].astype(float), blocks) if usable.any() else None,
            "vs_fine_energy_share": spearman_interval(level[usable], fine_share[usable], blocks)
            if usable.any() else None,
        }
        # A level that never moves has no correlation to report. Returning a
        # collapsed interval for it would read as "no effect" when the truth is
        # "this task does not depend on the state at all, at this tolerance".
        if usable.any() and np.unique(level[usable]).size < 2:
            entry["vs_fine_energy_share"] = {
                "rho": None,
                "reason": (f"the required level is constant at {int(level[usable][0])} over every "
                           f"snapshot, so no state dependence is measurable at this tolerance")}
        # Does a frame that needs more bands actually carry more fine-scale energy?
        if usable.any():
            high = fine_share[usable] > np.median(fine_share[usable])
            entry["level_mean_when_fine_energy_high"] = float(level[usable][high].mean())
            entry["level_mean_when_fine_energy_low"] = float(level[usable][~high].mean())
        table[task] = entry

    payload = {
        "description": ("required truncation level per snapshot, its spread over the flow "
                        "state, and the correlation with the fine-band energy share"),
        "config": {"wavelet": DEFAULT_WAVELET, "level": DEFAULT_LEVEL,
                   "mode": DEFAULT_MODE, "tasks": list(TASKS),
                   "resamples": N_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
                   "ci_level": CI_LEVEL,
                   "aggregation": "required level per snapshot, then median/q90 and a block bootstrap correlation"},
        "block_length_note": block_note,
        "levels": list(LEVELS),
        "datasets": {"nc": {
            "n_frames": int(len(frames)),
            "state_variable": "share of energy in the two finest bands",
            "tasks": table}},
        "runtime_s": round(time.time() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    print("== state dependence of the required level")
    for task, entry in table.items():
        correlation = entry.get("vs_fine_energy_share") or {}
        rho = correlation.get("rho")
        spread = (f"rho {rho:+.3f} [{correlation['low']:+.3f}, {correlation['high']:+.3f}]"
                  if rho is not None else "constant level")
        print(f"  {task:<14s} median level {entry['required_level_median']} "
              f"q90 {entry['required_level_q90']} "
              f"never {100 * entry['fraction_never_satisfied']:.1f}%  {spread}")
    print(f"[OK] wrote {args.output.relative_to(ROOT)} ({payload['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
