"""Truncation atoms: the pieces every "task versus scale" analysis is built from.

Three analyses need the same three steps and differ only in what they do with the
result:

    sufficiency_audit      store the per-level mean damage and the level counts
    task_truncation_curves per-snapshot curves with a block-bootstrap interval
    marginal_gain_audit    the increment between two consecutive levels

Written out inline in each producer, those three steps drift: one of them divides
by the task standard deviation of the full field, another by the mean magnitude,
a third forgets the absolute value and silently reports a signed "damage". The
functions below are therefore deliberately small and single-purpose, and every
producer calls the same ones:

    cumulative_bands        field -> cumulative reconstructions + band energies
    level_task_matrix       field -> (levels x tasks) matrix of task values
    normalised_damage       task values -> |J_k - J_full| / s_J
    first_level_within      the smallest k whose damage is inside a tolerance
    stable_level            the smallest k from which every further level is inside

The last two are separate on purpose: the task error is *not* required to be
monotone in k (only the reference-field energy is), so "first level that passes"
and "level from which everything passes" are genuinely different questions and a
producer that needs one of them must not silently get the other.
"""

from __future__ import annotations

import numpy as np

from luna.core.constants import BANDS_CF, DEFAULT_LEVEL, DEFAULT_MODE, DEFAULT_WAVELET
from luna.wavelet.transform import decompose_field_2d

__all__ = [
    "BANDS",
    "LEVELS",
    "cumulative_bands",
    "cumulative_energy_fraction",
    "level_task_matrix",
    "normalised_damage",
    "task_scale",
    "first_level_within",
    "stable_level",
    "NEVER",
]

# : The five bands, coarse to fine. Fixed order: every downstream index refers to it.
BANDS = tuple(BANDS_CF)

# : Name of the cumulative level k = 1..5, the last one being the full field.
LEVELS = ("A4", "A4+W4", "A4+W4+W3", "A4+W4+W3+W2", "all")

# : Returned when no level satisfies a tolerance.
NEVER = 99


def cumulative_bands(field: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Cumulative band reconstructions, coarsest first, and the band energies.

    ``field`` is ``(rows, columns, channels)`` in physical units. Level ``k`` holds
    the sum of the first ``k`` bands, so the last entry reproduces the field.
    """
    field = np.asarray(field)
    components = [decompose_field_2d(np.ascontiguousarray(field[:, :, c]))
                  for c in range(field.shape[-1])]
    reconstructions: list[np.ndarray] = []
    energies: list[float] = []
    running = None
    for name in BANDS:
        parts = [np.asarray(components[c][name], dtype=np.float64)
                 for c in range(field.shape[-1])]
        total = np.stack(parts, axis=-1)
        running = total if running is None else running + total
        reconstructions.append(running)
        energies.append(float(np.sum(total ** 2)))
    return reconstructions, np.asarray(energies, dtype=np.float64)


def level_task_matrix(field: np.ndarray, quantities) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Task values on every cumulative truncation of one field.

    Args:
        field: ``(rows, columns, channels)`` in physical units.
        quantities: callable mapping a field to a ``{task_id: value}`` mapping. The
            mapping's key order defines the column order of the result, so a task
            may never be addressed by a positional index.

    Returns:
        ``(task_ids, values, energies)`` with ``values`` shaped
        ``(len(LEVELS), len(task_ids))`` and ``energies`` the per-band energy.
    """
    levels, energies = cumulative_bands(field)
    task_ids = list(quantities(np.asarray(field, dtype=np.float64)).keys())
    values = np.empty((len(levels), len(task_ids)), dtype=np.float64)
    for level_index, truncated in enumerate(levels):
        result = quantities(truncated)
        values[level_index] = [float(result[task]) for task in task_ids]
    return task_ids, values, energies


def task_scale(full: np.ndarray) -> np.ndarray:
    """``s_J``: the spread of each task over snapshots, measured on the full field."""
    return np.asarray(full, dtype=np.float64).std(axis=0)


def normalised_damage(values: np.ndarray, scale: np.ndarray | None = None) -> np.ndarray:
    """``E_J(k) / s_J`` for every snapshot, level and task.

    Args:
        values: ``(snapshots, levels, tasks)`` task values on every truncation, or
            ``(levels, tasks)`` for a single snapshot.
        scale: per-task spread; computed from the last level when omitted.

    Returns:
        ``(snapshots, levels, tasks)`` of ``|J_k - J_full| / s_J``. Signed
        differences are never reported as damage: a task that overshoots is as
        wrong as one that undershoots.
    """
    values = np.asarray(values, dtype=np.float64)
    single = values.ndim == 2
    if single:
        values = values[None]
    if scale is None and values.shape[0] < 2:
        raise ValueError(
            "s_J is the spread of a task over snapshots, so it needs at least two "
            "of them; pass scale= explicitly when normalising a single snapshot")
    full = values[:, -1, :]
    if scale is None:
        scale = task_scale(full)
    damage = np.abs(values - full[:, None, :]) / np.asarray(scale)[None, None, :]
    return damage[0] if single else damage


def cumulative_energy_fraction(energies: np.ndarray) -> np.ndarray:
    """Fraction of the field energy carried by the first k bands.

    ``energies`` is ``(snapshots, bands)`` of per-band energy; the result is the
    same shape, and its last column is 1 by construction. This is the quantity
    that *is* required to be non-decreasing in k (Q-06); the task error is not.
    """
    energies = np.asarray(energies, dtype=np.float64)
    return np.cumsum(energies, axis=-1) / energies.sum(axis=-1, keepdims=True)


def first_level_within(damage: np.ndarray, tolerance: float) -> int:
    """Smallest 1-based level whose damage is inside ``tolerance``, else ``NEVER``.

    ``damage`` holds damage *values*, not a boolean mask.
    """
    inside = np.asarray(damage) <= tolerance
    if not inside.any():
        return NEVER
    return int(np.argmax(inside)) + 1


def stable_level(damage: np.ndarray, tolerance: float) -> int:
    """Smallest 1-based level from which every further level stays inside.

    Distinct from :func:`first_level_within` whenever the curve is not monotone:
    a level that dips inside the tolerance and leaves again does not make the
    truncation stable. ``damage`` holds damage *values*, not a boolean mask.
    """
    inside = np.asarray(damage) <= tolerance
    if not inside.any():
        return NEVER
    # Walk backwards to the last level that is outside the tolerance.
    if inside.all():
        return 1
    last_outside = int(np.max(np.flatnonzero(~inside)))
    return last_outside + 2
