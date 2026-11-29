"""The wavelet decomposition behind Fig. 2, computed once and stored.

Fig. 2 shows one wake snapshot, the three bands it splits into, and the radial
power spectra of those bands. Decomposing the field is a statistic: it needs the
POD mean, the raw snapshot and the same db2/level-4 transform the rest of the paper
uses, and it produces the diagnostics that decide whether the finest band may be
read as wake physics rather than as a seam of the periodised transform.

All of it lives here, so the figure script only draws: it opens no field, runs no
transform and writes nothing, and a layout change cannot change the data.

Inputs
    artifacts/pod_bases/cylinder2d_q1/pod_base_bundle.npz   POD mean field
    data/cylinder2d_q1.npy                                   raw snapshots
Output
    artifacts/statistics/band_structure_panels.npz        fields and spectra
    artifacts/statistics/band_structure_diagnostics.json  border-share audit

Usage
    python -m applications.statistics.band_structure_panels
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.statistics.mode_scale_energy import _band_components  # noqa: E402

STATS = ROOT / "artifacts" / "statistics"
POD_BUNDLE = (ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1"
              / "pod_base_bundle.npz")
SOURCE = ROOT / "data" / "cylinder2d_q1.npy"
PANELS = STATS / "band_structure_panels.npz"
DIAGNOSTIC = STATS / "band_structure_diagnostics.json"

BANDS = ("A4", "W4", "W3", "W2", "W1")
#: The frame Figure 4 uses, so the two figures describe the same snapshot.
SNAPSHOT = 71
#: Width of the border strip used to test whether the finest band is a boundary
#: artefact of the periodised transform.
BORDER = 8
#: The bands whose fields and spectra the figure draws.
DRAWN = ("A4", "W4", "W1")


def radial_spectrum(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    power = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
    rows, columns = field.shape
    ky = np.fft.fftshift(np.fft.fftfreq(rows))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(columns))[None, :]
    radius = np.hypot(ky, kx)
    bins = np.arange(0.0, radius.max() + 0.02, 0.02)
    index = np.digitize(radius.ravel(), bins) - 1
    total = np.zeros(bins.size - 1)
    counts = np.zeros(bins.size - 1)
    np.add.at(total, index, power.ravel())
    np.add.at(counts, index, 1.0)
    keep = counts > 0
    return bins[:-1][keep], total[keep] / counts[keep]


def band_diagnostics(fluctuation: np.ndarray, components: dict) -> dict:
    """Where each band's energy sits, and whether the finest band is a seam.

    The transform is periodised, so whatever the field does at the outflow edge is
    wrapped onto the inflow edge and appears as a thin high-frequency strip. Before
    the W1 panel can be read as fine-scale wake physics, that strip has to be
    measured: per band, the share of energy inside a border frame, split into the
    four edges, plus the share of the strongest pixels that fall in the border.
    """
    mask = np.zeros(fluctuation.shape, dtype=bool)
    mask[BORDER:-BORDER, BORDER:-BORDER] = True
    bands = {}
    for band, field in components.items():
        power = field ** 2
        total = float(power.sum())
        edge = {
            "left": float(power[:, :BORDER].sum()),
            "right": float(power[:, -BORDER:].sum()),
            "top": float(power[:BORDER, :].sum()),
            "bottom": float(power[-BORDER:, :].sum()),
        }
        amplitude = np.abs(field)
        strong = amplitude >= np.quantile(amplitude, 0.90)
        bands[band] = {
            "border_share": float(power[~mask].sum() / total),
            "border_area_share": float((~mask).sum() / mask.size),
            "left_edge_share": edge["left"] / total,
            "right_edge_share": edge["right"] / total,
            "top_edge_share": edge["top"] / total,
            "bottom_edge_share": edge["bottom"] / total,
            "strongest_pixels_in_border_share": float((strong & ~mask).sum()
                                                      / strong.sum()),
        }
    return {
        "description": "where each band of one fluctuation field carries its energy; "
                       "used to decide whether the finest-band edge strip may be read "
                       "as wake physics",
        "config": {"snapshot": SNAPSHOT, "border_width_px": BORDER,
                   "wavelet": "db2", "level": 4, "mode": "periodization",
                   "definition": "border = the outer BORDER rows and columns; shares "
                                 "are fractions of that band's total energy"},
        "bands": bands,
    }


def build() -> tuple[dict, dict]:
    bundle = np.load(str(POD_BUNDLE), allow_pickle=True)
    mean_field = np.asarray(bundle["mean_field"], dtype=np.float64)
    fields = np.load(str(SOURCE), allow_pickle=True)
    frame = np.asarray(fields, dtype=np.float64)[SNAPSHOT]
    fluctuation = frame[:, :, 0] - mean_field[:, :, 0]
    components = {band: _band_components(fluctuation)[band] for band in BANDS}

    panels: dict[str, np.ndarray] = {
        "fluctuation": fluctuation,
        "snapshot": np.asarray(SNAPSHOT),
        "border": np.asarray(BORDER),
    }
    for band in DRAWN:
        panels[f"band_{band}"] = components[band]
    spectra = {"fluctuation": fluctuation}
    spectra.update({band: components[band] for band in DRAWN})
    for name, field in spectra.items():
        k, power = radial_spectrum(field)
        panels[f"spectrum_k_{name}"] = k
        panels[f"spectrum_power_{name}"] = power

    return panels, band_diagnostics(fluctuation, components)


def main() -> int:
    panels, diagnostics = build()
    STATS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PANELS, **panels)
    DIAGNOSTIC.write_text(json.dumps(diagnostics, indent=1), encoding="utf-8")
    w1 = diagnostics["bands"]["W1"]
    print(f"[OK] snapshot {SNAPSHOT}: W1 carries {w1['border_share']:.3f} of its "
          f"energy in the {BORDER}-pixel border, of which the right edge holds "
          f"{w1['right_edge_share']:.3f}")
    print(f"     wrote {PANELS.name}, {DIAGNOSTIC.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
