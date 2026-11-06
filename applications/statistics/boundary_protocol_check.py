"""Do the task scale requirements survive a change of boundary protocol?

The wake is analysed on the first 160 columns of an 80x640 grid with a four-level
db2 decomposition and periodization. Periodization joins column 159 to column 0,
which is not where the flow is periodic: the wake leaves the crop on the right
and re-enters on the left. `03_tree` already records that the eight rightmost
columns carry about a quarter of the W1 energy, and the task windows run to
column 156, so the extra high-frequency content created at the join sits inside
the region the tasks integrate over.

That leaves an interpretation question the truncation table cannot answer on its
own: is the fine-band requirement of the circulation and enstrophy tasks a
property of the flow, or a property of the wrap? The stored sequence is the crop,
so the original 80x640 field is not available to re-decompose; the closest
available control is to change only the way the decomposition treats the edges
and check whether the requirement moves:

    periodization  -> the submitted protocol (baseline)
    symmetric, reflect, zero, constant -> the same transform, different extension

A requirement that survives all five extensions is a property of the field; one
that moves is a property of the protocol and has to be reported as such.

The second question is the solid body. The cylinder occupies rows 36-43 and
columns 36-44, inside both wake windows, and the stored field keeps its solver
values there. The enstrophy window therefore sums omega^2 over cells where the
velocity is zero by construction and the curl is whatever the interpolated jump
at the body surface produces. This pass recomputes the two vorticity tasks with
the body (and, separately, a one-cell halo) removed from the vorticity field and
reports whether s_J, the truncation curve and the stopping level move.

Inputs
    data/cylinder2d_q1.npy, data/rdb_h5.npy
    paper-evidence/01_contracts/s_j.json
Output
    artifacts/statistics/boundary_protocol_audit.json

Usage
    python -m applications.statistics.boundary_protocol_check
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
import pywt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.sufficiency_audit import (  # noqa: E402
    nc_quantities,
    rdb_quantities,
)
from applications.statistics.task_error_algebra import (  # noqa: E402
    circulation_boundary_terms,
)
from luna.core.constants import (  # noqa: E402
    BANDS_CF,
    DEFAULT_LEVEL,
    DEFAULT_WAVELET,
)
from luna.core.progress import track  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "boundary_protocol_audit.json"
NC_DATA = ROOT / "data" / "cylinder2d_q1.npy"
RDB_DATA = ROOT / "data" / "rdb_h5.npy"
SCALES = ROOT / "paper-evidence" / "01_contracts" / "s_j.json"

MODES = ("periodization", "symmetric", "reflect", "zero", "constant")
BASELINE_MODE = "periodization"

NC_TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
RDB_TASKS = ("volume", "radial_moment")
RDB_STRIDE = 5

#: Zero-based half-open windows, the same ones the task functions use.
CIRC_ROWS = slice(14, 40)
CIRC_COLS = slice(18, 157)
WAKE_ROWS = slice(14, 66)

TOLERANCE = 0.05
NEVER = 99


def cumulative_bands(field: np.ndarray, mode: str) -> list[np.ndarray]:
    """Cumulative band reconstructions for every channel, coarsest first.

    Same construction as ``features.metrics.truncation.cumulative_bands``, with
    the extension mode exposed so the comparison below can vary it.
    """
    field = np.asarray(field, dtype=np.float64)
    height, width = field.shape[:2]
    per_channel = []
    for channel in range(field.shape[-1]):
        plane = np.ascontiguousarray(field[:, :, channel])
        coeffs = pywt.wavedec2(plane, wavelet=DEFAULT_WAVELET,
                               level=DEFAULT_LEVEL, mode=mode)
        components = []
        for index, _band in enumerate(BANDS_CF):
            kept = ([np.zeros_like(coeffs[0])]
                    + [tuple(np.zeros_like(part) for part in detail)
                       for detail in coeffs[1:]])
            kept[index] = coeffs[index]
            reconstructed = pywt.waverec2(kept, wavelet=DEFAULT_WAVELET, mode=mode)
            components.append(np.asarray(reconstructed[:height, :width],
                                         dtype=np.float64))
        per_channel.append(components)
    levels = []
    running = None
    for index in range(len(BANDS_CF)):
        total = np.stack([per_channel[channel][index]
                          for channel in range(field.shape[-1])], axis=-1)
        running = total if running is None else running + total
        levels.append(running)
    return levels


def curl(field: np.ndarray) -> np.ndarray:
    return (np.gradient(field[:, :, 1], axis=1)
            - np.gradient(field[:, :, 0], axis=0))


def masked_vorticity_tasks(field: np.ndarray, exclude: np.ndarray | None) -> dict:
    """The two vorticity tasks with a set of cells removed from omega."""
    omega = curl(field)
    if exclude is not None:
        omega = omega * (~exclude)
    return {
        "circulation": float(np.sum(omega[CIRC_ROWS, CIRC_COLS])),
        "enstrophy": float(np.sum(omega[WAKE_ROWS, CIRC_COLS] ** 2)),
    }


def stopping_levels(damage: np.ndarray, tolerance: float = TOLERANCE) -> dict:
    """``k_first`` and ``k_stable`` of one damage curve."""
    inside = damage <= tolerance
    if not inside.any():
        return {"first": NEVER, "stable": NEVER}
    first = int(np.argmax(inside)) + 1
    if inside.all():
        stable = 1
    else:
        last_outside = int(np.max(np.flatnonzero(~inside)))
        stable = last_outside + 2
    return {"first": first, "stable": stable}


def truncation_reading(field: np.ndarray, values_at, scales: dict,
                       order, mode: str = BASELINE_MODE
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Damage matrix ``(levels, tasks)`` and the full-field task values.

    ``order`` names the tasks to read, so a quantity function may return extra
    diagnostics (a degenerate front radius, say) without dividing by their
    zero spread.
    """
    levels = cumulative_bands(field, mode)
    full = values_at(np.asarray(field, dtype=np.float64))
    damage = np.empty((len(levels), len(order)))
    for index, truncated in enumerate(levels):
        values = values_at(truncated)
        damage[index] = [abs(values[task] - full[task]) / scales[task]
                         for task in order]
    return damage, np.asarray([full[task] for task in order])


def boundary_mode_audit(sequence, quantities, tasks, scales: dict, stride: int,
                        label: str) -> dict:
    """Stopping levels of every task under every extension mode."""
    frames = list(range(0, len(sequence), stride))
    first = {task: {mode: [] for mode in MODES} for task in tasks}
    stable = {task: {mode: [] for mode in MODES} for task in tasks}
    curves = {task: {mode: [] for mode in MODES} for task in tasks}
    for index in track(frames, label=f"{label} frames"):
        field = np.asarray(sequence[index], dtype=np.float64)
        for mode in MODES:
            damage, _ = truncation_reading(field, quantities, scales,
                                           tasks, mode)
            for column, task in enumerate(tasks):
                levels = stopping_levels(damage[:, column])
                first[task][mode].append(levels["first"])
                stable[task][mode].append(levels["stable"])
                curves[task][mode].append(damage[:, column])
    table = {}
    for task in tasks:
        entry = {}
        baseline_first = np.asarray(first[task][BASELINE_MODE])
        for mode in MODES:
            f = np.asarray(first[task][mode], dtype=float)
            s = np.asarray(stable[task][mode], dtype=float)
            curve = np.asarray(curves[task][mode])
            usable = f != NEVER
            baseline_stable = np.asarray(stable[task][BASELINE_MODE])
            entry[mode] = {
                "stable_fraction_identical_to_periodization": float(
                    np.mean(s == baseline_stable)),
                "stable_level_counts": {str(k): int((s == k).sum())
                                        for k in range(1, len(BANDS_CF) + 1)},
                "n_frames": int(f.size),
                "first_median": float(np.median(f[usable])) if usable.any() else None,
                "first_q90": float(np.quantile(f[usable], 0.9)) if usable.any() else None,
                "stable_median": float(np.median(s[s != NEVER])) if (s != NEVER).any() else None,
                "fraction_identical_to_periodization": float(
                    np.mean(f == baseline_first)),
                "level_counts": {str(k): int((f == k).sum())
                                 for k in range(1, len(BANDS_CF) + 1)},
                "mean_damage_per_level": [float(value) for value in curve.mean(axis=0)],
            }
        baseline = np.asarray(entry[BASELINE_MODE]["mean_damage_per_level"])
        drifts = {}
        for mode in MODES:
            curve = np.asarray(entry[mode]["mean_damage_per_level"])
            drifts[mode] = [float(value) for value in
                            np.abs(curve - baseline) / np.maximum(baseline, 1e-30)]
        entry["max_relative_curve_drift_vs_periodization"] = {
            mode: float(np.max(values)) for mode, values in drifts.items()}
        table[task] = entry
    return {"n_frames": len(frames), "tasks": table}


def circulation_error_structure(sequence, stride: int,
                                scale: float = 20.26833786) -> dict:
    """Which edge of the circulation rectangle carries the truncation error?

    The task is an exact boundary sum, so the truncation error of level ``k``
    splits into four edge contributions that add up to the task difference. The
    same split is applied to the columns where the cylinder meets the bottom
    edge of the window (x = 36..44), the only place where the solid touches the
    boundary sum: rows 39 and 40 enter the centered difference there, and both
    rows lie inside the body for those columns.

    ``scale`` is the frozen circulation scale $s_J$ of the main text, used by
    the stopping rule of every per-frame curve.
    """
    body_columns = np.arange(36, 45)
    u_full = None
    per_level = {k: {"right": [], "left": [], "bottom": [], "top": []}
                 for k in range(1, 5)}
    delta = {k: [] for k in range(1, 5)}
    body_delta = {k: [] for k in range(1, 5)}
    body_share = []
    for index in track(range(0, len(sequence), stride), label="circulation frames"):
        field = np.asarray(sequence[index], dtype=np.float64)
        u = field[:, :, 0]
        levels = cumulative_bands(field, BASELINE_MODE)
        full = circulation_boundary_terms(field)
        magnitude = sum(abs(full[key]) for key in ("right", "left", "bottom", "top"))
        body_full = 0.5 * float(np.sum(u[40, body_columns] + u[39, body_columns]))
        body_share.append(abs(body_full) / max(magnitude, 1e-30))
        for level in range(1, 5):
            terms = circulation_boundary_terms(levels[level - 1])
            contributions = {
                "right": terms["right"] - full["right"],
                "left": -(terms["left"] - full["left"]),
                "bottom": -(terms["bottom"] - full["bottom"]),
                "top": terms["top"] - full["top"],
            }
            for edge, value in contributions.items():
                per_level[level][edge].append(value)
            delta[level].append(sum(contributions.values()))
            uk = levels[level - 1][:, :, 0]
            body_level = 0.5 * float(np.sum(uk[40, body_columns]
                                            + uk[39, body_columns]))
            body_delta[level].append(-(body_level - body_full))

    # Per-frame stopping levels: the rule of the main text is applied to each
    # snapshot's own curve and the medians are taken afterwards, so it cannot be
    # read off the mean curve above.
    as_is_curves = np.abs(np.stack([delta[k] for k in range(1, 5)], axis=1)) / scale
    removed_curves = np.abs(np.stack([np.asarray(delta[k]) - np.asarray(body_delta[k])
                                      for k in range(1, 5)], axis=1)) / scale
    as_is_first = np.asarray([stopping_levels(row)["first"] for row in as_is_curves],
                             dtype=float)
    as_is_stable = np.asarray([stopping_levels(row)["stable"] for row in as_is_curves],
                              dtype=float)
    removed_first = np.asarray([stopping_levels(row)["first"]
                                for row in removed_curves], dtype=float)
    removed_stable = np.asarray([stopping_levels(row)["stable"]
                                 for row in removed_curves], dtype=float)

    def median_of(values: np.ndarray) -> float | None:
        usable = values[values != NEVER]
        return float(np.median(usable)) if usable.size else None

    stopping = {
        "as_is": {"first_median": median_of(as_is_first),
                  "stable_median": median_of(as_is_stable)},
        "body_edge_removed": {"first_median": median_of(removed_first),
                              "stable_median": median_of(removed_stable)},
        "fraction_identical_first": float(np.mean(removed_first == as_is_first)),
        "fraction_identical_stable": float(np.mean(removed_stable == as_is_stable)),
        "first_level_counts_as_is": {
            str(k): int((as_is_first == k).sum())
            for k in range(1, len(BANDS_CF) + 1)},
        "first_level_counts_body_edge_removed": {
            str(k): int((removed_first == k).sum())
            for k in range(1, len(BANDS_CF) + 1)},
    }

    table = {}
    for level in range(1, 5):
        edges = {edge: np.abs(np.asarray(values))
                 for edge, values in per_level[level].items()}
        total = sum(edges.values())
        signed = np.asarray(delta[level])
        task = np.abs(signed)
        body_signed = np.asarray(body_delta[level])
        body = np.abs(body_signed)
        removed = np.abs(signed - body_signed)
        table[str(level)] = {
            "mean_abs_task_difference": float(task.mean()),
            "edge_share_of_abs_error": {
                edge: float(edges[edge].mean() / max(total.mean(), 1e-30))
                for edge in ("right", "left", "bottom", "top")},
            "horizontal_share_of_abs_error": float(
                (edges["bottom"].mean() + edges["top"].mean())
                / max(total.mean(), 1e-30)),
            "mean_edge_abs_sum": float(total.mean()),
            "body_columns_share_of_abs_error": float(
                body.mean() / max(task.mean(), 1e-30)),
            "body_columns_share_of_edge_abs_sum": float(
                body.mean() / max(total.mean(), 1e-30)),
            "mean_abs_body_contribution": float(body.mean()),
            "mean_abs_task_difference_without_body": float(removed.mean()),
            "reduction_in_mean_abs_task_difference": float(
                task.mean() - removed.mean()),
        }
    return {
        "n_frames": len(body_share),
        "body_columns": [int(body_columns.min()), int(body_columns.max())],
        "body_edge_rows": [39, 40],
        "body_share_of_full_task_value": float(np.mean(body_share)),
        "stopping_levels": stopping,
        "operation": (
            "the bottom-edge contribution of columns 36--44 is subtracted from "
            "the task difference; the task functional and the stopping rule are "
            "unchanged, so this measures the boundary values inside the body"),
        "levels": table,
    }


def solid_audit(sequence, mask: np.ndarray, halo: np.ndarray,
                tasks, scales: dict, stride: int) -> dict:
    """The same two vorticity tasks with the body (and halo) removed."""
    variants = {"as_is": None, "body_zero": mask, "body_plus_halo_zero": halo}
    frames = list(range(0, len(sequence), stride))
    output = {name: {task: {"damage": [], "full": [], "first": []}
                     for task in tasks} for name in variants}
    for index in track(frames, label="solid frames"):
        field = np.asarray(sequence[index], dtype=np.float64)
        for name, exclude in variants.items():
            values = lambda f, ex=exclude: masked_vorticity_tasks(f, ex)  # noqa: E731
            damage, full = truncation_reading(field, values, scales, tasks)
            for column, task in enumerate(tasks):
                output[name][task]["damage"].append(damage[:, column])
                output[name][task]["full"].append(float(full[column]))
                output[name][task]["first"].append(
                    stopping_levels(damage[:, column])["first"])
    table = {}
    for name in variants:
        entry = {}
        for task in tasks:
            full = np.asarray(output[name][task]["full"])
            damage = np.asarray(output[name][task]["damage"])
            first = np.asarray(output[name][task]["first"], dtype=float)
            usable = first != NEVER
            own_scale = float(np.std(full))
            entry[task] = {
                "level_counts": {str(k): int((first == k).sum())
                                 for k in range(1, len(BANDS_CF) + 1)},
                "fraction_identical_to_as_is": float(
                    np.mean(first == np.asarray(output["as_is"][task]["first"],
                                                dtype=float))),
                "s_J_frozen": float(scales[task]),
                "s_J_own": own_scale,
                "mean_abs_task_value": float(np.mean(np.abs(full))),
                "mean_damage_level1_frozen_scale": float(damage[:, 0].mean()),
                "mean_damage_level1_own_scale": float(
                    np.mean(damage[:, 0]) * scales[task] / own_scale)
                if own_scale > 0 else None,
                "first_median": float(np.median(first[usable])) if usable.any() else None,
                "mean_damage_per_level": [float(value) for value in damage.mean(axis=0)],
            }
        table[name] = entry
    return {"n_frames": len(frames), "variants": table}


def body_masks(sequence) -> tuple[np.ndarray, np.ndarray]:
    field = np.asarray(sequence[0], dtype=np.float64)
    mask = (np.abs(field[:, :, 0]) < 1e-6) & (np.abs(field[:, :, 1]) < 1e-6)
    grown = mask.copy()
    grown[1:, :] |= mask[:-1, :]
    grown[:-1, :] |= mask[1:, :]
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    return mask, grown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--nc-stride", type=int, default=1)
    args = parser.parse_args()

    started = time.time()
    frozen = json.loads(SCALES.read_text(encoding="utf-8"))
    nc_scales = {task: float(entry["sJ"])
                 for task, entry in frozen["nc"]["nc_seed0"].items()}
    rdb_scales = {task: float(entry["sJ"])
                  for task, entry in frozen["rdb"]["rdb_seed0"].items()}

    nc_sequence = np.load(str(NC_DATA), mmap_mode="r")
    mask, halo = body_masks(nc_sequence)

    nc_modes = boundary_mode_audit(nc_sequence, nc_quantities, NC_TASKS,
                                   nc_scales, args.nc_stride, "nc")
    nc_solid = solid_audit(nc_sequence, mask, halo,
                           ("circulation", "enstrophy"), nc_scales,
                           args.nc_stride)
    nc_structure = circulation_error_structure(nc_sequence, args.nc_stride,
                                               nc_scales["circulation"])

    payload = {
        "schema": "luna.boundary_protocol_audit.v1",
        "description": (
            "Whether the reference-field stopping levels of the wake tasks "
            "depend on the wavelet boundary extension, and whether the two "
            "vorticity tasks depend on the solid body inside their windows."),
        "tolerance": TOLERANCE,
        "wavelet": DEFAULT_WAVELET,
        "level": DEFAULT_LEVEL,
        "modes": list(MODES),
        "baseline_mode": BASELINE_MODE,
        "nc": {"boundary_modes": nc_modes, "solid": nc_solid,
           "circulation_error_structure": nc_structure},
        "runtime_s": 0.0,
    }

    if RDB_DATA.exists():
        rdb_sequence = np.load(str(RDB_DATA), mmap_mode="r")
        payload["rdb"] = {
            "stride": RDB_STRIDE,
            "boundary_modes": boundary_mode_audit(
                rdb_sequence, rdb_quantities, RDB_TASKS, rdb_scales,
                RDB_STRIDE, "rdb"),
        }

    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"{'task':15s} " + " ".join(f"{mode:>14s}" for mode in MODES))
    for task in NC_TASKS:
        row = payload["nc"]["boundary_modes"]["tasks"][task]
        cells = " ".join(f"{row[mode]['first_median'] if row[mode]['first_median'] is not None else float('nan'):>14.2f}"
                         for mode in MODES)
        others = [mode for mode in MODES if mode != BASELINE_MODE]
        agree = min(row[mode]["fraction_identical_to_periodization"] for mode in others)
        stable = min(row[mode]["stable_fraction_identical_to_periodization"]
                     for mode in others)
        print(f"{task:15s} {cells}   "
              f"(per-snapshot agreement {agree:.2f} first / {stable:.2f} stable)")
    print("\nsolid-body variants (mean damage at level 1, s_J of the variant):")
    for task, entry in payload["nc"]["solid"]["variants"]["as_is"].items():
        print(f"  {task:12s} " + " ".join(
            f"{name}: {payload['nc']['solid']['variants'][name][task]['mean_damage_level1_frozen_scale']:.4f}"
            f"/k={payload['nc']['solid']['variants'][name][task]['first_median']}"
            for name in payload["nc"]["solid"]["variants"]))
    print(f"[OK] {args.output.relative_to(ROOT)} "
          f"({payload['runtime_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
