"""Modal atoms: the pieces every "which modes carry what" analysis is built from.

Two producers group the 128 POD modes by modal energy and report the error
statistics inside each group: ``per_mode_nrmse`` writes the frozen per-mode
artifact and ``modal_coefficient_error`` writes the one the manuscript quotes for
the modal hierarchy. Written out twice, the two drifted -- one stored a percentage
of the largest modal energy under the name ``energy_share_pct``, the other stored
the same number under ``energy_sum_pct`` next to a correctly normalised share. A
reader of either artifact would have taken a value above one hundred to be a
share of the whole, and it was not.

The atoms below remove the choice:

    energy_rank            mode order from most to least energetic
    decile_rows            error statistics per modal-energy group
    energy_of_group        the two percentages, each with the denominator in its name

``energy_share_pct`` is always ``sum / total * 100`` and therefore sums to 100 over
the groups that cover all modes. A percentage of ``lambda_1^2`` is reported as
``energy_over_lambda1_pct`` and may exceed 100, and every artifact that writes one
also writes ``PERCENT_DENOMINATOR`` beside it.
"""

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
    """Error statistics of each group of modes, in energy order.

    Args:
        errors: per-mode error, length = number of modes.
        mode_energy: per-mode energy, same length. Its total defines the share.
        group_sizes: sizes of the consecutive groups, in the order they are cut.
        descending: start from the most energetic mode when true.

    Returns:
        One row per group with the two percentages, the error quantiles and the
        number of modes.
    """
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
