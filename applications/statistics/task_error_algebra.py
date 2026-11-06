"""What the task operators do to a reconstruction error, written exactly.

The scale analyses describe *where* an error sits. They do not say how that
error becomes a task error. Three of the six tasks have an exact, checkable
answer, and this producer writes it down and verifies it on real records:

    circulation      sum of a centered-difference curl over a rectangle
                     == a boundary flux of the two velocity components
    flux integral    dJ = sum over the station of [(1 - 2u) e_u - e_u^2]
    enstrophy        dJ = 2 <omega, domega> + ||domega||^2

The first identity is the one that matters for interpretation. The manuscript
explains the four-band requirement of the circulation task as "vorticity comes
from velocity gradients, so the task is sensitive to fine scales". That is true
of the enstrophy task, where omega is squared in place, but it is incomplete for
circulation: with centered differences the interior terms cancel in pairs and
only the values one cell outside each edge of the integration rectangle survive.
The scale requirement of that task is therefore about the velocity field *near
the four edges*, and the fine bands enter because those edge values contain fine
structure - not because a derivative amplifies whatever happens inside.

The same pass reports how much of each task is touched by the solid body, which
sits inside both wake windows: rows 36-43, columns 36-44 of the 80x160 crop.
`datasets.yaml` records that the stored field keeps its solver values inside the
body, so the enstrophy window sums omega^2 over cells where the velocity is zero
by construction and the curl is whatever the boundary layer of the interpolation
produces. The share is reported rather than argued about.

Inputs
    data/cylinder2d_q1.npy, artifacts/pod_bases/cylinder2d_q1/pod_base_bundle.npz
    artifacts/{pod_model_sweep_nc_seeded,ridge_closed_form_sweep_nc,
    gappy_closed_form_sweep_nc}/... test_raw.npz
    paper-evidence/01_contracts/s_j.json
Output
    artifacts/statistics/task_error_algebra.json

Usage
    python -m applications.statistics.task_error_algebra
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

from applications.statistics.sufficiency_audit import nc_quantities  # noqa: E402
from features.training.estimator_runs import load_run  # noqa: E402

OUTPUT = ROOT / "artifacts" / "statistics" / "task_error_algebra.json"
DATA = ROOT / "data" / "cylinder2d_q1.npy"
BUNDLE = ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz"
SCALES = ROOT / "paper-evidence" / "01_contracts" / "s_j.json"

#: The wake windows, in the zero-based half-open form the task functions use.
WAKE_ROWS = slice(14, 66)
CIRC_ROWS = slice(14, 40)
CIRC_COLS = slice(18, 157)
STATION_COLUMN = 100

#: Representative arms. The two learned arms bracket the budget range, the two
#: closed-form arms are deterministic and need no seed.
ARMS = (
    ("mlp", 20, "artifacts/pod_model_sweep_nc_seeded/mlp_n{arm:04d}/seed000"
               "/tests/s0000/test_raw.npz"),
    ("mlp", 50, "artifacts/pod_model_sweep_nc_seeded/mlp_n{arm:04d}/seed000"
               "/tests/s0000/test_raw.npz"),
    ("ridge", 20, "artifacts/ridge_closed_form_sweep_nc/ridge_n{arm:04d}"
                 "/seed000/tests/s0000/test_raw.npz"),
    ("gappy", 50, "artifacts/gappy_closed_form_sweep_nc/gappy_n{arm:04d}"
                 "/seed000/tests/s0000/test_raw.npz"),
)


def vorticity(field: np.ndarray) -> np.ndarray:
    """The curl exactly as ``nc_quantities`` forms it (centred interior)."""
    u = field[:, :, 0]
    v = field[:, :, 1]
    return np.gradient(v, axis=1) - np.gradient(u, axis=0)


def circulation_direct(field: np.ndarray) -> float:
    return float(np.sum(vorticity(field)[CIRC_ROWS, CIRC_COLS]))


def circulation_boundary_terms(field: np.ndarray) -> dict[str, float]:
    """The four edge sums that the interior differences telescope onto.

    For a sum over rows ``c..d`` and columns ``a..b`` of the centered-difference
    curl,

        sum D_x v = (1/2) [v(b+1) + v(b) - v(a) - v(a-1)]   per row
        sum D_y u = (1/2) [u(d+1) + u(d) - u(c) - u(c-1)]   per column

    so the task value is ``right - left - bottom + top`` with the four sums
    returned here. Every interior cell of the rectangle drops out: its curl
    arrives twice, once from the cell to its left and once from the cell to its
    right, with opposite signs.
    """
    u = field[:, :, 0]
    v = field[:, :, 1]
    rows = np.arange(CIRC_ROWS.start, CIRC_ROWS.stop)
    cols = np.arange(CIRC_COLS.start, CIRC_COLS.stop)
    right = 0.5 * float(np.sum(v[rows, CIRC_COLS.stop]
                                + v[rows, CIRC_COLS.stop - 1]))
    left = 0.5 * float(np.sum(v[rows, CIRC_COLS.start]
                               + v[rows, CIRC_COLS.start - 1]))
    bottom = 0.5 * float(np.sum(u[CIRC_ROWS.stop, cols]
                                + u[CIRC_ROWS.stop - 1, cols]))
    top = 0.5 * float(np.sum(u[CIRC_ROWS.start, cols]
                             + u[CIRC_ROWS.start - 1, cols]))
    return {"right": right, "left": left, "bottom": bottom, "top": top,
            "identity": right - left - bottom + top}


def body_mask(sequence) -> np.ndarray:
    """Cells the solver left at rest, taken from the first snapshot.

    The cylinder is the only place where both velocity components are exactly
    zero, so this needs no geometry file.
    """
    field = np.asarray(sequence[0], dtype=np.float64)
    return (np.abs(field[:, :, 0]) < 1e-6) & (np.abs(field[:, :, 1]) < 1e-6)


def dilate(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(steps):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def fraction_inside(values: np.ndarray, mask: np.ndarray) -> float:
    total = float(np.sum(values))
    if abs(total) < 1e-30:
        return float("nan")
    return float(np.sum(values[mask]) / total)


def identity_check(sequence, mask: np.ndarray) -> dict:
    rows = []
    for index in range(len(sequence)):
        field = np.asarray(sequence[index], dtype=np.float64)
        direct = circulation_direct(field)
        terms = circulation_boundary_terms(field)
        rows.append({"frame": int(index), "direct": direct,
                     "boundary": terms["identity"],
                     "abs_error": abs(direct - terms["identity"])})
    max_error = max(row["abs_error"] for row in rows)
    # A constant streamwise field carries no curl: both forms must vanish. The
    # wrong sign on u(x,13) would return -139 * 0.5 * 2 = -139 here, so this
    # case separates a sign slip from a rounding difference.
    constant = np.zeros((80, 160, 2), dtype=np.float64)
    constant[:, :, 0] = 1.0
    sanity = {"direct": circulation_direct(constant),
              "boundary": circulation_boundary_terms(constant)["identity"]}
    edges = {key: [] for key in ("right", "left", "bottom", "top")}
    magnitudes = []
    body_share = []
    for index in range(0, len(sequence), 5):
        field = np.asarray(sequence[index], dtype=np.float64)
        terms = circulation_boundary_terms(field)
        for key in edges:
            edges[key].append(terms[key])
        magnitudes.append(abs(circulation_direct(field)))
        body_share.append(fraction_inside(
            vorticity(field)[CIRC_ROWS, CIRC_COLS],
            mask[CIRC_ROWS, CIRC_COLS]))
    edges = {key: {"mean": float(np.mean(value)),
                   "std": float(np.std(value)),
                   "mean_abs": float(np.mean(np.abs(value)))}
             for key, value in edges.items()}
    scale = max(float(np.mean(magnitudes)), 1e-30)
    return {
        "n_frames_checked": len(rows),
        "max_abs_identity_error": max_error,
        "constant_field_check": sanity,
        "n_frames_summarised": len(magnitudes),
        "mean_abs_task_value": scale,
        "edge_sums": edges,
        "edge_weight_share": {
            key: value["mean_abs"] / (sum(edges[k]["mean_abs"] for k in edges))
            for key, value in edges.items()},
        "body_share_of_circulation_sum": float(np.mean(body_share)),
        "body_share_of_circulation_sum_abs": float(np.mean(np.abs(body_share))),
    }


def solid_share(sequence, mask: np.ndarray, halo: np.ndarray) -> dict:
    """Share of the enstrophy window that sits in the body and in its halo."""
    inside, halo_only, wake_total, boundary_ring = [], [], [], []
    for index in range(0, len(sequence), 5):
        field = np.asarray(sequence[index], dtype=np.float64)
        omega = vorticity(field)
        square = omega ** 2
        window = square[WAKE_ROWS, CIRC_COLS]
        total = float(np.sum(window))
        inside.append(float(np.sum(window[mask[WAKE_ROWS, CIRC_COLS]]))
                      / max(total, 1e-30))
        halo_only.append(float(np.sum(square[WAKE_ROWS, CIRC_COLS][
            halo[WAKE_ROWS, CIRC_COLS]])) / max(total, 1e-30))
        wake_total.append(total)
        ring = np.zeros_like(square, dtype=bool)
        ring[WAKE_ROWS, CIRC_COLS] = True
        boundary_ring.append(float(np.sum(square[halo & ring]))
                             / max(total, 1e-30))
    inside = np.asarray(inside)
    return {
        "n_frames": len(wake_total),
        "body_share_of_enstrophy_mean": float(np.mean(inside)),
        "body_share_of_enstrophy_median": float(np.median(inside)),
        "body_share_of_enstrophy_p95": float(np.quantile(inside, 0.95)),
        "body_share_of_enstrophy_max": float(np.max(inside)),
        "halo_share_of_enstrophy_mean": float(np.mean(halo_only)),
        "body_plus_halo_share_of_enstrophy_mean": float(np.mean(boundary_ring)),
        "mean_enstrophy_value": float(np.mean(wake_total)),
    }


def nonlinear_expansions(target: np.ndarray, recon: np.ndarray) -> dict:
    """Exact two-term expansions of the flux and enstrophy task errors.

    Flux integral, ``J = sum u (1 - u)`` over the station::

        dJ = sum_station [ (1 - 2 u) e_u - e_u^2 ]

    so a signed, reference-weighted term and a non-positive quadratic term.

    Enstrophy, ``J = sum_Omega omega^2``::

        dJ = 2 <omega, d_omega>_Omega + ||d_omega||^2_Omega

    so a term that follows the sign of the reference vorticity and a non-negative
    error-energy term.
    """
    u = target[:, :, 0]
    uh = recon[:, :, 0]
    e = uh - u
    station_u = u[WAKE_ROWS, STATION_COLUMN]
    station_e = e[WAKE_ROWS, STATION_COLUMN]
    flux_signed = float(np.sum((1.0 - 2.0 * station_u) * station_e))
    flux_quadratic = float(np.sum(-(station_e ** 2)))
    flux_total = float(nc_quantities(recon)["momentum_flux"]
                       - nc_quantities(target)["momentum_flux"])

    omega = vorticity(target)[WAKE_ROWS, CIRC_COLS]
    delta = vorticity(recon)[WAKE_ROWS, CIRC_COLS] - omega
    ens_cross = float(2.0 * np.sum(omega * delta))
    ens_quadratic = float(np.sum(delta ** 2))
    ens_total = float(nc_quantities(recon)["enstrophy"]
                      - nc_quantities(target)["enstrophy"])
    return {
        "flux": {"signed_term": flux_signed, "quadratic_term": flux_quadratic,
                 "sum_of_terms": flux_signed + flux_quadratic,
                 "direct_difference": flux_total},
        "enstrophy": {"correlation_term": ens_cross,
                      "error_energy_term": ens_quadratic,
                      "sum_of_terms": ens_cross + ens_quadratic,
                      "direct_difference": ens_total},
    }


def arm_reading(name: str, sensor_count: int, pattern: str,
                scales: dict, sequence, pod) -> dict:
    path = ROOT / pattern.format(arm=sensor_count)
    target, recon = load_run(path)
    mean, basis, coefficients = pod
    s_def = float(scales["deficit"])
    s_circ = float(scales["circulation"])
    s_flux = float(scales["momentum_flux"])
    s_ens = float(scales["enstrophy"])

    rows = []
    for index in range(target.shape[0]):
        t = np.moveaxis(np.asarray(target[index], dtype=np.float64), 0, -1)
        r = np.moveaxis(np.asarray(recon[index], dtype=np.float64), 0, -1)
        q = nc_quantities(t)
        qh = nc_quantities(r)
        expansion = nonlinear_expansions(t, r)
        rows.append({
            "deficit": (qh["deficit"] - q["deficit"]) / s_def,
            "circulation": (qh["circulation"] - q["circulation"]) / s_circ,
            "momentum_flux": (qh["momentum_flux"] - q["momentum_flux"]) / s_flux,
            "enstrophy": (qh["enstrophy"] - q["enstrophy"]) / s_ens,
            "flux": expansion["flux"],
            "enstrophy_terms": expansion["enstrophy"],
        })

    def summary(key: str) -> dict:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        return {"mean_abs": float(np.mean(np.abs(values))),
                "rms": float(np.sqrt(np.mean(values ** 2))),
                "mean": float(np.mean(values))}

    flux_signed = np.asarray([row["flux"]["signed_term"] for row in rows])
    flux_quad = np.asarray([row["flux"]["quadratic_term"] for row in rows])
    ens_cross = np.asarray([row["enstrophy_terms"]["correlation_term"] for row in rows])
    ens_quad = np.asarray([row["enstrophy_terms"]["error_energy_term"] for row in rows])
    identity_error = max(
        max(abs(row["flux"]["sum_of_terms"] - row["flux"]["direct_difference"]),
            abs(row["enstrophy_terms"]["sum_of_terms"]
                - row["enstrophy_terms"]["direct_difference"]))
        for row in rows) / max(s_flux, 1e-30)
    return {
        "arm": name, "sensor_count": int(sensor_count),
        "n_records": int(len(rows)),
        "task_error_normalised": {key: summary(key) for key in
                                  ("deficit", "circulation", "momentum_flux",
                                   "enstrophy")},
        "flux_terms": {
            "signed_rms": float(np.sqrt(np.mean(flux_signed ** 2))),
            "quadratic_rms": float(np.sqrt(np.mean(flux_quad ** 2))),
            "signed_rms_over_s_J": float(
                np.sqrt(np.mean(flux_signed ** 2)) / s_flux),
            "quadratic_rms_over_s_J": float(
                np.sqrt(np.mean(flux_quad ** 2)) / s_flux),
            "signed_mean": float(np.mean(flux_signed)),
            "quadratic_mean": float(np.mean(flux_quad)),
            "signed_share_of_rms": float(
                np.sqrt(np.mean(flux_signed ** 2)) /
                max(np.sqrt(np.mean((flux_signed + flux_quad) ** 2)), 1e-30)),
        },
        "enstrophy_terms": {
            "correlation_rms": float(np.sqrt(np.mean(ens_cross ** 2))),
            "error_energy_rms": float(np.sqrt(np.mean(ens_quad ** 2))),
            "correlation_rms_over_s_J": float(
                np.sqrt(np.mean(ens_cross ** 2)) / s_ens),
            "error_energy_rms_over_s_J": float(
                np.sqrt(np.mean(ens_quad ** 2)) / s_ens),
            "correlation_mean": float(np.mean(ens_cross)),
            "error_energy_mean": float(np.mean(ens_quad)),
            "correlation_share_of_rms": float(
                np.sqrt(np.mean(ens_cross ** 2)) /
                max(np.sqrt(np.mean((ens_cross + ens_quad) ** 2)), 1e-30)),
        },
        "max_relative_identity_residual": float(identity_error),
        "source": str(path.relative_to(ROOT)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    started = time.time()
    sequence = np.load(str(DATA), mmap_mode="r")
    mask = body_mask(sequence)
    halo = dilate(mask, 1)

    frozen = json.loads(SCALES.read_text(encoding="utf-8"))["nc"]["nc_seed0"]
    scales = {task: float(entry["sJ"]) for task, entry in frozen.items()}
    with np.load(BUNDLE) as data:
        mean = np.asarray(data["mean_field"], dtype=np.float64)
        basis = np.asarray(data["pod_basis"], dtype=np.float64).reshape(
            data["pod_basis"].shape[0], -1)
        coefficients = np.asarray(data["coefficients"], dtype=np.float64)

    body_rows, body_cols = np.where(mask)
    geometry = {
        "body_rows": [int(body_rows.min()), int(body_rows.max())],
        "body_columns": [int(body_cols.min()), int(body_cols.max())],
        "body_cells": int(mask.sum()),
        "circulation_window_rows": [CIRC_ROWS.start, CIRC_ROWS.stop - 1],
        "circulation_window_columns": [CIRC_COLS.start, CIRC_COLS.stop - 1],
        "enstrophy_window_rows": [WAKE_ROWS.start, WAKE_ROWS.stop - 1],
        "body_inside_circulation_window": bool(
            mask[CIRC_ROWS, CIRC_COLS].any()),
        "body_rows_inside_circulation_window": int(
            mask[CIRC_ROWS, CIRC_COLS].any(axis=1).sum()),
    }

    payload = {
        "schema": "luna.task_error_algebra.v1",
        "description": (
            "Exact algebraic structure of the wake task operators: the "
            "circulation sum is a boundary flux, the two nonlinear tasks split "
            "into a reference-weighted and a quadratic term, and the share of "
            "each window that the solid body occupies."),
        "geometry": geometry,
        "circulation_identity": identity_check(sequence, mask),
        "solid_share": solid_share(sequence, mask, halo),
        "arms": [arm_reading(name, m, pattern, scales, sequence,
                             (mean, basis, coefficients))
                 for name, m, pattern in ARMS],
        "runtime_s": round(time.time() - started, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    identity = payload["circulation_identity"]
    print(f"circulation identity: max |direct - boundary| = "
          f"{identity['max_abs_identity_error']:.3e} "
          f"over {identity['n_frames_checked']} frames")
    print("edge weight shares: "
          + ", ".join(f"{k} {v:.3f}"
                      for k, v in identity["edge_weight_share"].items()))
    print(f"body share of circulation sum: "
          f"{identity['body_share_of_circulation_sum']:.3f}")
    solid = payload["solid_share"]
    print(f"body share of enstrophy: {solid['body_share_of_enstrophy_mean']:.3f}"
          f" (max {solid['body_share_of_enstrophy_max']:.3f}); "
          f"with one-cell halo "
          f"{solid['body_plus_halo_share_of_enstrophy_mean']:.3f}")
    for arm in payload["arms"]:
        print(f"{arm['arm']:6s} M={arm['sensor_count']:2d} "
              f"|dJ|/sJ deficit {arm['task_error_normalised']['deficit']['mean_abs']:.4f}"
              f" circ {arm['task_error_normalised']['circulation']['mean_abs']:.4f}"
              f" flux {arm['task_error_normalised']['momentum_flux']['mean_abs']:.4f}"
              f" ens {arm['task_error_normalised']['enstrophy']['mean_abs']:.4f}"
              f" | flux signed share "
              f"{arm['flux_terms']['signed_share_of_rms']:.2f}"
              f" ens corr share "
              f"{arm['enstrophy_terms']['correlation_share_of_rms']:.2f}")
    print(f"[OK] {args.output.relative_to(ROOT)} "
          f"({payload['runtime_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
