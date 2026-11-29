"""How much the five band errors have in common, computed once and stored.

Fig. 6(c) asks whether the five band errors of one reconstruction are five pieces of
information or one. Answering it means reading every scored record, correlating the
five bands, and taking the eigen-decomposition of that correlation matrix; the panel
then draws the result. Reading the 37 MB record file and correlating it is a
statistic, so it happens here and the figure reads the small summary.

Two quantities are stored side by side because they answer different questions:

* the pooled Pearson matrix and its eigenvalues, over every scored reconstruction
  across models, budgets and noise levels ("these five errors move together");
* the Spearman correlation computed inside each (model, sensor count, noise) cell,
  summarised across cells ("they move together within one configuration too").

Inputs
    artifacts/statistics/band_error_records.json
Output
    artifacts/statistics/band_error_correlation.json

Usage
    python -m applications.statistics.band_error_correlation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATS = ROOT / "artifacts" / "statistics"
RECORDS = STATS / "band_error_records.json"
OUT = STATS / "band_error_correlation.json"
BANDS = ("A4", "W4", "W3", "W2", "W1")


def band_correlation() -> dict:
    """Pooled Pearson correlation of the five band errors, plus the per-cell one.

    Pooling every scored reconstruction mixes models, budgets and noise levels, so
    the matrix says "these five errors move together across the whole sweep", not
    "inside one configuration". The E-CORR protocol asks the second question, which
    is a rank correlation computed cell by cell; both are stored so the figure can
    label which is which instead of letting the pooled number speak for both.
    """
    from scipy.stats import spearmanr

    records = json.loads(RECORDS.read_text(encoding="utf-8"))["records"]
    values = np.array([[row["band_errors"][band]["total"] for band in BANDS]
                       for row in records])
    values = values[np.all(np.isfinite(values), axis=1)]
    correlation = np.corrcoef(values, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(correlation)[::-1]

    cells: dict[tuple, list] = {}
    for row in records:
        key = (row["model"], row["sensor_count"], row["noise_sigma"])
        cells.setdefault(key, []).append(
            [row["band_errors"][band]["total"] for band in BANDS])
    rhos = []
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    for rows in cells.values():
        block = np.asarray(rows, dtype=float)
        if not np.all(np.isfinite(block)):
            continue
        for i, j in pairs:
            rho = float(spearmanr(block[:, i], block[:, j]).statistic)
            if np.isfinite(rho):
                rhos.append(rho)
    return {
        "description": "correlation of the five band errors over every scored wake "
                       "reconstruction of the sweep",
        "n_rows": int(values.shape[0]),
        "bands": list(BANDS),
        "pearson": correlation.round(6).tolist(),
        "pc1_share": float(eigenvalues[0] / eigenvalues.sum()),
        "eigenvalues": eigenvalues.round(6).tolist(),
        "min_offdiagonal": float(correlation[np.triu_indices(5, 1)].min()),
        "pooled_or_per_cell": (
            "pearson is pooled over all rows (descriptive); spearman is "
            "computed inside each (model, sensor count, noise) cell and "
            "summarised, and it is a *between-band* statistic: the pair is "
            "(band i, band j) of the same reconstruction. E-CORR is a "
            "different quantity -- each band error against the global error, "
            "in ger_band_correlation.json"),
        "n_cells": len(cells),
        "spearman_per_cell": {
            "median": float(np.median(rhos)),
            "q05": float(np.percentile(rhos, 5)),
            "q95": float(np.percentile(rhos, 95)),
            "n_pairs": len(rhos)},
    }


def main() -> int:
    payload = band_correlation()
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[OK] min off-diagonal {payload['min_offdiagonal']:.3f}, "
          f"PC1 {payload['pc1_share']:.3f}, n={payload['n_rows']}, "
          f"per-cell median {payload['spearman_per_cell']['median']:.3f}")
    print(f"     wrote {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
