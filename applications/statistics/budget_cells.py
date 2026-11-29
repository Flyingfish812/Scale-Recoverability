"""Per-cell means of the sensor sweep, and the noise comparison at the top budget.

Supplementary Fig. S6 draws one point per (estimator, sensor count, noise level)
cell: the mean scale count, the mean global error, and the per-band errors with and
without noise. Every one of those is an average over the reconstructions in that
cell, so it is a statistic and it is computed here, once, from the band-error
records. The figure reads the two files below and draws them.

The second file is not a drawing input: the noise paragraph of Section 4.3.2 quotes
these per-estimator numbers, so they are stored next to the data rather than typed
into the prose.

Inputs
    artifacts/statistics/band_error_records.json
Output
    artifacts/statistics/budget_cells.json        one row per cell
    artifacts/statistics/noise_band_summary.json  quiet/noisy comparison at the top

Usage
    python -m applications.statistics.budget_cells
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATS = ROOT / "artifacts" / "statistics"
RECORDS = STATS / "band_error_records.json"
CELLS = STATS / "budget_cells.json"
NOISE = STATS / "noise_band_summary.json"

BANDS = ("A4", "W4", "W3", "W2", "W1")
MODELS = ("mlp", "vcnn", "ridge", "gappy")
MODEL_LABEL = {"mlp": "MLP", "vcnn": "VCNN", "ridge": "Ridge", "gappy": "Gappy"}
QUIET, NOISY = 0.0, 0.1
#: The per-band tolerance the scale count is defined against; the same 5 % used by
#: the truncation and rank panels, drawn here so crossing it is visible.
TOLERANCE = 0.05


def aggregate() -> dict:
    """Mean global error, mean scale count and per-band errors per cell."""
    records = json.loads(RECORDS.read_text(encoding="utf-8"))["records"]
    cells = defaultdict(lambda: {"ger": [], "s_full": [],
                                "bands": defaultdict(list)})
    for row in records:
        key = (row["model"], row["sensor_count"], row["noise_sigma"])
        cells[key]["ger"].append(row["global_error"])
        cells[key]["s_full"].append(row["s_full"])
        for band in BANDS:
            cells[key]["bands"][band].append(row["band_errors"][band]["total"])
    out = {}
    for key, cell in cells.items():
        out[key] = {"ger": float(np.mean(cell["ger"])),
                    "s_full": float(np.mean(cell["s_full"])),
                    "bands": {band: float(np.mean(values))
                              for band, values in cell["bands"].items()}}
    return out


def main() -> int:
    cells = aggregate()
    rows = [{"model": model, "sensors": int(sensors), "sigma": float(sigma),
             "ger": cell["ger"], "s_full": cell["s_full"], "bands": cell["bands"]}
            for (model, sensors, sigma), cell in sorted(cells.items())]
    CELLS.write_text(json.dumps(
        {"description": "per-cell means over every reconstruction of one "
                        "(estimator, sensor count, noise level) cell",
         "bands": list(BANDS),
         "cells": rows}, indent=1), encoding="utf-8")

    # The noise paragraph in Section 4.3.2 quotes these numbers per estimator, so
    # they are stored next to the data instead of being typed into the prose.
    sensors = sorted({key[1] for key in cells})
    top = sensors[-1]
    summary = {"description": "per-band error with and without the noisiest level, "
                             "at the largest sensor budget",
               "sensor_count": top, "quiet_sigma": QUIET, "noisy_sigma": NOISY,
               "tolerance": TOLERANCE, "models": {}}
    for model in MODELS:
        quiet = cells.get((model, top, QUIET))
        noisy = cells.get((model, top, NOISY))
        if not quiet or not noisy:
            continue
        entry = {"noisy": {}, "quiet": {}, "ratio": {}}
        for band in BANDS:
            entry["noisy"][band] = float(noisy["bands"][band])
            entry["quiet"][band] = float(quiet["bands"][band])
            entry["ratio"][band] = (float(noisy["bands"][band])
                                    / max(float(quiet["bands"][band]), 1e-30))
        entry["n_bands_over_tolerance"] = int(sum(
            1 for band in BANDS if entry["noisy"][band] > TOLERANCE))
        summary["models"][MODEL_LABEL[model]] = entry
    NOISE.write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print(f"[OK] {len(rows)} cells, sensor counts {sensors}")
    print(f"     wrote {CELLS.name}, {NOISE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
