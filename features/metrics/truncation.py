"""Truncation atoms: the pieces every "task versus scale" analysis is built from."""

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
    """Cumulative band reconstructions, coarsest first, and the band energies."""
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
    """Task values on every cumulative truncation of one field."""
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
    """``E_J(k) / s_J`` for every snapshot, level and task."""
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
    """Fraction of the field energy carried by the first k bands."""
    energies = np.asarray(energies, dtype=np.float64)
    return np.cumsum(energies, axis=-1) / energies.sum(axis=-1, keepdims=True)


def first_level_within(damage: np.ndarray, tolerance: float) -> int:
    """Smallest 1-based level whose damage is inside ``tolerance``, else ``NEVER``."""
    inside = np.asarray(damage) <= tolerance
    if not inside.any():
        return NEVER
    return int(np.argmax(inside)) + 1


def stable_level(damage: np.ndarray, tolerance: float) -> int:
    """Smallest 1-based level from which every further level stays inside."""
    inside = np.asarray(damage) <= tolerance
    if not inside.any():
        return NEVER
    # Walk backwards to the last level that is outside the tolerance.
    if inside.all():
        return 1
    last_outside = int(np.max(np.flatnonzero(~inside)))
    return last_outside + 2
