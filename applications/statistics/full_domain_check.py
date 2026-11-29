"""Does the task scale requirement survive using the full 640-column domain?

The wake is analysed on the first 160 columns of an 80x640 simulation domain with
periodization. With that choice the wavelet wrap sits at column 159, four columns
from the right edge of every task window, and the boundary-extension audit can
only vary the extension mode on the crop. It cannot answer where the *real*
outflow boundary is. The original field does answer it: decompose the same 1501
snapshots on the full 640 columns, with the same wavelet, the same level and the
same boundary mode, and evaluate the *same* task windows (the crop is the first
160 columns, so the row and column indices carry over unchanged).

Same level means the same nominal scale: the crop keeps the source grid spacing,
so level 4 is 16 grid cells in both grids. What changes is where the periodic
join sits - column 639 instead of column 159 - and therefore how much of the
right-edge artefact reaches the task windows.

The source file lives outside this repository and is read in place; nothing is
copied. It is a NetCDF file with axes (x, y, t) or (x, y, t, channel); the reader
below accepts either and reports what it found.

Inputs
    --source  full-domain NetCDF (default: $LUNA_NC_SOURCE, else data/cylinder2d.nc)
    configs/task_scales.json
Output
    artifacts/statistics/full_domain_audit.json

Usage
    python -m applications.statistics.full_domain_check
    python -m applications.statistics.full_domain_check --stride 5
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

from applications.statistics.boundary_protocol_check import (  # noqa: E402
    BASELINE_MODE,
    NEVER,
    TOLERANCE,
    cumulative_bands,
    stopping_levels,
)
from applications.statistics.sufficiency_audit import nc_quantities  # noqa: E402
from luna.core.constants import DEFAULT_LEVEL, DEFAULT_WAVELET  # noqa: E402
from luna.core.progress import track  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "full_domain_audit.json"
SCALES = ROOT / "configs" / "task_scales.json"
DEFAULT_SOURCE = Path(os.environ.get("LUNA_NC_SOURCE",
                                     str(ROOT / "data" / "cylinder2d.nc")))

TASKS = ("deficit", "circulation", "momentum_flux", "enstrophy")
CROP_COLUMNS = 160


def open_sequence(path: Path) -> tuple[np.ndarray, dict]:
    """Read the source file in place and return ``(frames, y, x, channels)``.

    The ETH file stores ``u`` and ``v`` as separate (t, y, x) variables next to
    their coordinates; other copies of the data may instead carry one four-
    dimensional field. Both layouts are accepted and the one that was found is
    recorded in the output.
    """
    import netCDF4

    with netCDF4.Dataset(str(path)) as handle:
        names = list(handle.variables)
        if "u" in names and "v" in names:
            # kept at source precision; the segments are cast per frame
            u = np.asarray(handle.variables["u"][:], dtype=np.float32)
            v = np.asarray(handle.variables["v"][:], dtype=np.float32)
            frames = np.stack([u, v], axis=-1)
            meta = {}
            for name in ("Re", "radius", "nu"):
                if name in handle.variables:
                    meta[name] = float(np.asarray(handle.variables[name][:]).ravel()[0])
            for name in ("xdim", "ydim", "tdim"):
                if name in handle.variables:
                    axis = np.asarray(handle.variables[name][:])
                    meta[name] = [float(axis[0]), float(axis[-1])]
            return np.ascontiguousarray(frames), {"variables": ["u", "v"],
                                                  "metadata": meta}
        variable = handle.variables[names[0]]
        array = np.asarray(variable[:], dtype=np.float64)
        return to_frames(array)


def to_frames(array: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fallback for a single four-dimensional field."""
    shape = array.shape
    if array.ndim == 4:
        if shape[-1] in (2, 3) and shape[-1] < shape[1]:
            frames = array
        elif shape[1] in (2, 3):
            frames = np.moveaxis(array, 1, -1)
        else:
            frames = array
    elif array.ndim == 3:
        frames = array[:, :, :, None]
    else:
        raise SystemExit(f"cannot interpret a {array.ndim}-D array of shape {shape}")
    if frames.shape[-1] > 2:
        frames = frames[..., :2]
    return np.ascontiguousarray(frames), {"source_shape": list(shape),
                                          "frame_shape": list(frames.shape)}


def truncated_levels(field: np.ndarray) -> list[np.ndarray]:
    return cumulative_bands(field, BASELINE_MODE)


def reading(frames: np.ndarray, layout: dict, field_columns: int,
            stride: int) -> dict:
    if frames.shape[2] < field_columns:
        raise SystemExit(
            f"the file holds {frames.shape[2]} columns, fewer than {field_columns}")
    scales = {task: float(entry["sJ"]) for task, entry in
              json.loads(SCALES.read_text(encoding="utf-8"))["nc"]["nc_seed0"].items()}
    first = {task: [] for task in TASKS}
    stable = {task: [] for task in TASKS}
    curves = {task: [] for task in TASKS}
    for index in track(range(0, frames.shape[0], stride), label="frames"):
        field = np.asarray(frames[index, :, :field_columns, :2], dtype=np.float64)
        levels = truncated_levels(field)
        full = nc_quantities(field)
        damage = np.empty((len(levels), len(TASKS)))
        for level, truncated in enumerate(levels):
            values = nc_quantities(truncated)
            damage[level] = [abs(values[task] - full[task]) / scales[task]
                             for task in TASKS]
        for column, task in enumerate(TASKS):
            result = stopping_levels(damage[:, column], TOLERANCE)
            first[task].append(result["first"])
            stable[task].append(result["stable"])
            curves[task].append(damage[:, column])
    table = {}
    for task in TASKS:
        f = np.asarray(first[task], dtype=float)
        s = np.asarray(stable[task], dtype=float)
        curve = np.asarray(curves[task])
        usable = f != NEVER
        table[task] = {
            "n_frames": int(f.size),
            "first_median": float(np.median(f[usable])) if usable.any() else None,
            "first_q90": float(np.quantile(f[usable], 0.9)) if usable.any() else None,
            "stable_median": float(np.median(s[s != NEVER])) if (s != NEVER).any() else None,
            "first_level_counts": {str(k): int((f == k).sum()) for k in range(1, 6)},
            "stable_level_counts": {str(k): int((s == k).sum()) for k in range(1, 6)},
            "mean_damage_per_level": [float(value) for value in curve.mean(axis=0)],
        }
    return ({"columns_used": int(field_columns), "layout": layout,
             "stride": int(stride), "tasks": table},
            {task: np.asarray(first[task], dtype=float) for task in TASKS},
            {task: np.asarray(stable[task], dtype=float) for task in TASKS})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    if not args.source.exists():
        raise SystemExit(
            f"source file not found: {args.source}; pass --source or set "
            "LUNA_NC_SOURCE to the full-domain NetCDF of the ETH CGL "
            "2-D cylinder flow (80 x 640)")

    started = time.time()
    frames, layout = open_sequence(args.source)
    full_entry, full_first, full_stable = reading(
        frames, layout, frames.shape[2], args.stride)
    crop_entry, crop_first, crop_stable = reading(
        frames, layout, CROP_COLUMNS, args.stride)
    payload = {
        "schema": "luna.full_domain_audit.v1",
        "description": (
            "Reference-field stopping levels computed on the full simulation "
            "domain (all columns) and on the 160-column crop, same wavelet, "
            "level, boundary mode and task windows."),
        "source": str(args.source),
        "wavelet": DEFAULT_WAVELET,
        "level": DEFAULT_LEVEL,
        "mode": BASELINE_MODE,
        "tolerance": TOLERANCE,
        "full_domain": full_entry,
        "crop": crop_entry,
        "agreement": {
            task: {
                "first_fraction_identical": float(
                    np.mean(full_first[task] == crop_first[task])),
                "stable_fraction_identical": float(
                    np.mean(full_stable[task] == crop_stable[task])),
            }
            for task in TASKS
        },
        "runtime_s": 0.0,
    }
    payload["runtime_s"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"{'task':15s} {'crop first/stable':>20s} {'full first/stable':>20s}"
          f" {'same first':>11s} {'same stable':>12s}")
    for task in TASKS:
        crop = payload["crop"]["tasks"][task]
        full = payload["full_domain"]["tasks"][task]
        agreement = payload["agreement"][task]
        print(f"{task:15s} "
              f"{crop['first_median']:>8.2f} / {crop['stable_median']:<8.2f}"
              f"{full['first_median']:>10.2f} / {full['stable_median']:<8.2f}"
              f"{agreement['first_fraction_identical']:>11.3f}"
              f"{agreement['stable_fraction_identical']:>12.3f}")
    print(f"[OK] {args.output.relative_to(ROOT)} ({payload['runtime_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
