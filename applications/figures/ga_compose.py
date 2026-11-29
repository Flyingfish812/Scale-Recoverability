"""Compose the graphical abstract: observation -> reconstruction -> scale-wise error.

Three regions of equal width, left to right:

    Observation        one vortex field with the measurement points marked
    Reconstruction     the two reconstructions of it, side by side
    Scale-wise error   their error fields, side by side

The regions are equal, the images are not stretched to fill them: a region is as wide
as the two panels it has to hold, and the single reference panel sits centred in its
wider region. Panels are quarter-turned clockwise so the flow reads top to bottom, and
the part of the domain left of the cylinder is cropped away -- it carries no
information.

Between the regions sits a block arrow (a chevron, the shape a drawing tool's block
arrow gives you when it is stretched), not a line with an arrowhead.

Output
    artifacts/figures/ga_composed.png / .pdf

Usage
    python -m applications.figures.ga_compose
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
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

import style as ps  # noqa: E402
from features.training.estimator_runs import load_run, run_path  # noqa: E402

OUT = ROOT / "artifacts" / "figures"
SNAPSHOT = 695
ARM_A = "gappy_n0050_s0_seed0"
ARM_B = "ridge_n0010_s0_seed0"
FIELD_CMAP = "seismic"
ERROR_CMAP = "inferno"
FIELD_CLIP = 0.45
ERROR_PERCENTILE = 99.3
ROWS = slice(18, 66)          # keep the wake band, drop the free stream above/below
COLS = slice(26, 138)         # drop the quiet block upstream of the cylinder
TURN = -1                     # quarter turn clockwise
LABELS = ("Observation", "Reconstruction", "Scale-wise error")
#: Elsevier asks for at least 531 x 1328 px (h x w); the layout stays as it is and
#: only the raster resolution is raised until both figures are met
MIN_PX_H, MIN_PX_W = 531, 1328
N_MARKS = 9
MARK_SEED = 12
#: cylinder in grid units (row, column, radius), the same locator Fig. 1(a) uses
BODY = (39.5, 39.5, 4.6)


def arm_arrays(tag: str, snapshot: int):
    match = re.fullmatch(r"(\w+)_n(\d+)_s([\d.]+)_seed(\d+)", tag)
    model, sensors, sigma, seed = match.groups()
    path = run_path(model, int(sensors), float(sigma), int(seed))
    with np.load(path, allow_pickle=True) as bundle:
        ids = [int(v) for v in np.asarray(bundle["test_indices"]).ravel()]
    target, recon = load_run(path)
    return target[ids.index(snapshot)], recon[ids.index(snapshot)]


def vorticity(field: np.ndarray) -> np.ndarray:
    return np.gradient(field[1], axis=1) - np.gradient(field[0], axis=0)


def mark_positions(shape: tuple[int, int], count: int = N_MARKS):
    """Observation points, uniformly random, away from the cylinder.

    A lattice looked like the periodic vortex street itself, which is misleading at
    a glance; these are independent uniform draws with the body excluded, the same
    rule a "sparse observation" mask follows. The seed keeps the figure reproducible.
    """
    height, width = shape
    # the body in the crop, then through the same quarter turn as the image
    body_row = BODY[0] - ROWS.start
    body_col = BODY[1] - COLS.start
    body_x = height - 1 - body_row          # rotated x
    body_y = body_col                       # rotated y
    rng = np.random.default_rng(MARK_SEED)
    # minimum spacing: pure uniform draws clump, and clumps read as a defect rather
    # than as "a few samples". Rejection on a fraction of the shorter side keeps them
    # scattered without turning the pattern into a lattice.
    spacing = 0.30 * min(width, height)
    xs, ys = [], []
    guard = 0
    while len(xs) < count and guard < 20000:
        guard += 1
        x = rng.uniform(0.06, 0.94) * width
        y = rng.uniform(0.04, 0.96) * height
        if (x - body_x) ** 2 + (y - body_y) ** 2 < (2.4 * BODY[2]) ** 2:
            continue
        if any((x - px) ** 2 + (y - py) ** 2 < spacing ** 2 for px, py in zip(xs, ys)):
            continue
        xs.append(x)
        ys.append(y)
    return np.asarray(xs), np.asarray(ys)


def main() -> int:
    truth, _ = arm_arrays(ARM_A, SNAPSHOT)
    _, recon_a = arm_arrays(ARM_A, SNAPSHOT)
    _, recon_b = arm_arrays(ARM_B, SNAPSHOT)
    crop = (ROWS, COLS)
    omega_ref = vorticity(truth)[crop]
    omega_a = vorticity(recon_a)[crop]
    omega_b = vorticity(recon_b)[crop]
    error_a = np.abs(omega_a - omega_ref)
    error_b = np.abs(omega_b - omega_ref)

    limit = FIELD_CLIP * float(np.abs(omega_ref).max())
    error_limit = float(np.percentile(
        np.concatenate([error_a.ravel(), error_b.ravel()]), ERROR_PERCENTILE))

    ps.apply()
    height, width = np.rot90(omega_ref, TURN).shape
    marks_x, marks_y = mark_positions((height, width))
    panel_w = 0.60
    panel_h = panel_w * height / width
    gap = 0.02
    region_w = 2 * panel_w + gap              # every region is this wide
    arrow_w, margin = 0.22, 0.02   # the canvas *is* the three regions
    right_margin = 0.025                  # the dark error panels need air on the right
    total_w = 3 * region_w + 2 * arrow_w + margin + right_margin
    bottom = 0.02
    total_h = bottom + panel_h + 0.26
    fig = plt.figure(figsize=(total_w, total_h))

    regions = [margin + index * (region_w + arrow_w) for index in range(3)]

    def panel(left, field, cmap, low, high, marks=False):
        axis = fig.add_axes([left / total_w, bottom / total_h,
                             panel_w / total_w, panel_h / total_h])
        axis.imshow(np.rot90(field, TURN), cmap=cmap, vmin=low, vmax=high,
                    aspect="auto", interpolation="bicubic")
        if marks:
            axis.plot(marks_x, marks_y, linestyle="none", marker="o",
                      markersize=3.0, markerfacecolor="white",
                      markeredgecolor="black", markeredgewidth=0.8)
        axis.set_axis_off()

    # centred in region 1: (region_w - panel_w)/2 of empty box on each side
    panel(regions[0] + (region_w - panel_w) / 2, omega_ref, FIELD_CMAP, -limit, limit,
          marks=True)
    panel(regions[1], omega_a, FIELD_CMAP, -limit, limit)
    panel(regions[1] + panel_w + gap, omega_b, FIELD_CMAP, -limit, limit)
    panel(regions[2], error_a, ERROR_CMAP, 0.0, error_limit)
    panel(regions[2] + panel_w + gap, error_b, ERROR_CMAP, 0.0, error_limit)

    for index, label in enumerate(LABELS):
        fig.text((regions[index] + region_w / 2) / total_w,
                 (bottom + panel_h + 0.08) / total_h, label, ha="center",
                 va="bottom", fontsize=ps.FS_LABEL)

    # ">" and nothing else: no shaft, two thick strokes meeting at a point
    for index in (0, 1):
        left = regions[index] + region_w + 0.06
        reach, thickness = 0.11, 0.024
        half = panel_h / (2 * total_h)      # the chevron spans the panel height
        centre = (bottom + panel_h / 2) / total_h
        points = [(left / total_w, centre - half),
                  ((left + reach) / total_w, centre),
                  (left / total_w, centre + half),
                  ((left + thickness) / total_w, centre + half),
                  ((left + reach + thickness) / total_w, centre),
                  ((left + thickness) / total_w, centre - half)]
        fig.add_artist(Polygon(points, closed=True, transform=fig.transFigure,
                               facecolor="#8C8C8C", edgecolor="none"))

    OUT.mkdir(parents=True, exist_ok=True)
    png_dpi = int(-(-max(MIN_PX_W / total_w, MIN_PX_H / total_h) // 1))
    for suffix, kwargs in ((".png", {"dpi": png_dpi}),
                           (".pdf", {"metadata": {"CreationDate": None}})):
        # An explicit Bbox around the whole figure. bbox_inches=None would fall
        # back to rcParams ("tight"), which crops the margins away and silently
        # kills the left whitespace no matter where the panel is placed.
        fig.savefig(OUT / f"ga_composed{suffix}", format=suffix[1:],
                    facecolor="white",
                    bbox_inches=Bbox([[0, 0], fig.get_size_inches()]), **kwargs)
    plt.close(fig)
    print(f"  wrote ga_composed.png / .pdf ({total_w:.2f} x {total_h:.2f} in, "
          f"{N_MARKS} observation marks, png at {png_dpi} dpi = "
          f"{round(total_w * png_dpi)} x {round(total_h * png_dpi)} px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
