"""Graphical abstract: same field error, different scales kept.

Five fields of one snapshot of the wake, drawn for display rather than for the paper:

    reference | reconstruction A | reconstruction B
    error of A | error of B

The pair comes from ``applications.statistics.ga_case_search``: snapshot 695, where
the two reconstructions have the same global error (0.020 / 0.019) and the same
coarse-band error, and differ in the finest band. A carries a fine-scale wriggle
along the shear layer that B has lost, so the error fields -- not the fields -- are
what shows the missing scales.

No colour bar, no tick, no label: at the size a graphical abstract is read at, an
image carries the message and text only competes with it. The colour maps are loud
on purpose (``turbo`` for the field, ``inferno`` for the error) and the field range is
clipped well inside the data range so the saturated ends are actually used; the
reference journal's abstract looks like this.

Output
    artifacts/figures/ga_695.png    (300 dpi)
    artifacts/figures/ga_695.pdf

Usage
    python -m applications.figures.ga_graphical_abstract
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402

from features.training.estimator_runs import load_run, run_path  # noqa: E402

OUT = ROOT / "artifacts" / "figures"
SNAPSHOT = 695
ARM_A = "gappy_n0050_s0_seed0"
ARM_B = "ridge_n0010_s0_seed0"

FIELD_CMAP = "seismic"      # deep blue - white - deep red: a zero vorticity is
                            # white, so the free stream stays empty and the vortices
                            # carry all the colour
ERROR_CMAP = "inferno"      # the dark version; the light one is rebuilt below
ERROR_CMAP_ORIGINAL = "inferno"
FIELD_CLIP = 0.45           # fraction of max|omega| that saturates the colour map
ERROR_PERCENTILE = 99.0     # keeps the brightest few pixels from washing the panel
#: rows kept: the free stream above and below is empty, and cropping it makes the
#: vortices twice as large on the page
CROP = slice(20, 64)


def arm_arrays(tag: str, snapshot: int):
    match = re.fullmatch(r"(\w+)_n(\d+)_s([\d.]+)_seed(\d+)", tag)
    if match is None:
        raise SystemExit(f"cannot read arm tag {tag}")
    model, sensors, sigma, seed = match.groups()
    path = run_path(model, int(sensors), float(sigma), int(seed))
    if path is None:
        raise SystemExit(f"arm {tag} not on disk")
    with np.load(path, allow_pickle=True) as bundle:
        ids = [int(v) for v in np.asarray(bundle["test_indices"]).ravel()]
    target, recon = load_run(path)
    position = ids.index(snapshot)
    return target[position], recon[position]


def vorticity(field: np.ndarray) -> np.ndarray:
    return np.gradient(field[1], axis=1) - np.gradient(field[0], axis=0)


def main() -> int:
    truth_a, recon_a = arm_arrays(ARM_A, SNAPSHOT)
    truth_b, recon_b = arm_arrays(ARM_B, SNAPSHOT)
    omega_ref = vorticity(truth_a)[CROP]
    omega_a = vorticity(recon_a)[CROP]
    omega_b = vorticity(recon_b)[CROP]
    error_a = np.abs(omega_a - omega_ref)
    error_b = np.abs(omega_b - omega_ref)

    field_limit = FIELD_CLIP * float(np.abs(omega_ref).max())
    error_limit = float(np.percentile(np.concatenate([error_a.ravel(),
                                                      error_b.ravel()]),
                                      ERROR_PERCENTILE))

    # Five separate images, not one composite: each field is its own file, drawn on
    # a canvas of exactly the cropped field's aspect so nothing is stretched, and all
    # five at the same size. No bar, no tick, no label.
    height_rows, width_cols = omega_ref.shape
    figures = [
        ("1_reference", omega_ref, FIELD_CMAP, -field_limit, field_limit),
        ("2_reconstruction_A", omega_a, FIELD_CMAP, -field_limit, field_limit),
        ("3_reconstruction_B", omega_b, FIELD_CMAP, -field_limit, field_limit),
        ("4_error_A", error_a, ERROR_CMAP, 0.0, error_limit),
        ("5_error_B", error_b, ERROR_CMAP, 0.0, error_limit),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    width_in = 6.0
    height_in = width_in * height_rows / width_cols
    for tag, field, cmap, low, high in figures:
        image_fig = plt.figure(figsize=(width_in, height_in))
        axis = image_fig.add_axes([0, 0, 1, 1])
        axis.imshow(field, cmap=cmap, vmin=low, vmax=high, aspect="auto",
                    interpolation="bicubic")
        axis.set_axis_off()
        for suffix, kwargs in ((".png", {"dpi": 300}),
                               (".pdf", {"metadata": {"CreationDate": None}})):
            image_fig.savefig(OUT / f"ga_{SNAPSHOT}_{tag}{suffix}",
                              format=suffix[1:], facecolor="white", **kwargs)
        plt.close(image_fig)
    print(f"  wrote ga_{SNAPSHOT}_dark/_light .png/.pdf  "
          f"(field +-{field_limit:.2f}, error max {error_limit:.2f})")
    print(f"  A {ARM_A} vs B {ARM_B}, snapshot {SNAPSHOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
