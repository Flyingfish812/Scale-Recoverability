"""Modal atoms: the pieces every "which modes carry what" analysis is built from."""

from __future__ import annotations

import numpy as np

__all__ = [
    "PERCENT_DENOMINATOR",
    "energy_rank",
    "energy_of_group",
    "decile_rows",
]

# : The sentence every artifact carrying these percentages writes next to them.
PERCENT_DENOMINATOR = (
    "energy_share_pct is the share of the total modal energy and sums to 100 over "
    "the groups that cover all modes; energy_over_lambda1_pct is a percentage of "
    "the largest modal energy and may exceed 100")


def energy_rank(mode_energy: np.ndarray, descending: bool = True) -> np.ndarray:
    """Mode indices ordered by modal energy."""
    order = np.argsort(np.asarray(mode_energy, dtype=np.float64))
    return order[::-1] if descending else order


def energy_of_group(mode_energy: np.ndarray, selected: np.ndarray,
                    total: float | None = None) -> dict:
    """The two percentages of one group of modes, each named after its denominator."""
    energy = np.asarray(mode_energy, dtype=np.float64)[selected]
    if total is None:
        total = float(np.sum(mode_energy))
    return {
        "energy_range_pct": [float(energy.min() * 100.0), float(energy.max() * 100.0)],
        "energy_share_pct": float(energy.sum() / max(total, 1e-300) * 100.0),
        "energy_over_lambda1_pct": float(energy.sum() * 100.0),
    }


def decile_rows(errors: np.ndarray, mode_energy: np.ndarray, group_sizes, *,
                descending: bool = True) -> list[dict]:
    """Error statistics of each group of modes, in energy order."""
    errors = np.asarray(errors, dtype=np.float64)
    mode_energy = np.asarray(mode_energy, dtype=np.float64)
    order = energy_rank(mode_energy, descending=descending)
    total = float(mode_energy.sum())
    rows, start = [], 0
    for index, size in enumerate(group_sizes, start=1):
        selected = order[start:start + size]
        start += size
        rows.append({
            "decile": index,
            "n_modes": int(selected.size),
            **energy_of_group(mode_energy, selected, total),
            "nrmse_mean": float(np.mean(errors[selected])),
            "nrmse_median": float(np.median(errors[selected])),
            "nrmse_q25": float(np.percentile(errors[selected], 25)),
            "nrmse_q75": float(np.percentile(errors[selected], 75)),
        })
    return rows
