#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS02_sensitivity.py — does the scale count survive its own conventions?

Why this figure exists
    Every number in the paper rests on four choices the reader cannot see in the
    main text: which wavelet, which recovery threshold, how many DWT levels, and
    how the boundary is treated. Section S2 makes those choices explicit, and a
    supplementary figure is the only place where all of them can sit beside each
    other with the same metric on the axis.

Panels
    (a) mean per-band error in three wavelet bases (db2, sym2, haar), 5 % line
    (b) mean scale count against the recovery threshold tau = 0.03/0.05/0.08
    (c) normalised scale count at DWT depth L = 3/4/5, spatial and coefficient
    (d) the two boundary conventions of the transform, one pair per configuration
    (e) band-POD energy threshold eta: coherent-only count against eta
    (f) the Fourier five-ring count against the wavelet five-band count on the
        same reconstructions, with the identity line

    (a)-(e) are the convention sweep; (f) is the cross-transform check, kept in the
    same figure because both answer "is the count an artefact of the transform?".

Data
    artifacts/statistics/wavelet_family_sensitivity.json
    artifacts/statistics/threshold_sensitivity.json
    artifacts/statistics/level_sensitivity.json
    artifacts/statistics/boundary_sensitivity.json
    artifacts/statistics/band_pod_energy_sensitivity.json
    artifacts/statistics/transform_symmetry_check.json
Output
    artifacts/figures/figS02_sensitivity.pdf

Usage
    conda run --no-capture-output -n sana python -m applications.figures.figS02_sensitivity
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import style as ps  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
BANDS = ("A4", "W4", "W3", "W2", "W1")
TOLERANCE = 0.05
MODEL_LABEL = {"mlp": "MLP", "ridge": "Ridge", "vcnn": "VCNN"}


def load(name: str) -> dict:
    return json.loads((STATS / name).read_text(encoding="utf-8"))


def panel_wavelet(ax) -> None:
    payload = load("wavelet_family_sensitivity.json")
    wavelets = payload["wavelets"]
    width = 0.26
    for offset, name in enumerate(wavelets):
        values = [payload["per_wavelet"][name][band] for band in BANDS]
        ax.bar(np.arange(len(BANDS)) + (offset - 1) * width, values,
               width=width * 0.9, linewidth=0,
               color=(ps.MODEL_COLORS["MLP"], ps.MODEL_COLORS["Gappy"],
                      ps.MODEL_COLORS["Ridge"])[offset],
               label={"db2": "db2", "sym2": "sym2", "haar": "haar"}[name])
    ax.axhline(TOLERANCE, color=ps.TAU_COLOR, lw=1.0, ls="--")
    ax.set_xticks(np.arange(len(BANDS)))
    ax.set_xticklabels(BANDS)
    ax.set_ylim(0, 0.06)
    ps.style_axis(ax, ylabel="mean band error", legend=True,
                  legend_kw={"loc": "upper left", "fontsize": ps.BASE_FONT - 1,
                             "ncol": 3, "handlelength": 0.9, "columnspacing": 0.8})
    ax.set_title("wavelet family", fontsize=ps.TITLE_FONT - 1)


def panel_threshold(ax) -> None:
    payload = load("threshold_sensitivity.json")["results"]
    taus = sorted({row["tau"] for row in payload})
    for model in ("mlp", "ridge", "vcnn"):
        for sigma, style_args in ((0.0, "-o"), (0.01, "--s")):
            rows = [row for row in payload
                    if row["model"] == model and row["sigma"] == sigma
                    and row["mask_num"] == 20]
            if not rows:
                continue
            rows.sort(key=lambda row: row["tau"])
            ax.plot([row["tau"] for row in rows],
                    [row["mean_S_full"] for row in rows], style_args,
                    color=ps.MODEL_COLORS[MODEL_LABEL[model]],
                    ms=4.0, lw=1.2 if sigma == 0.0 else 1.0,
                    alpha=1.0 if sigma == 0.0 else 0.55,
                    label=f"{MODEL_LABEL[model]} σ={sigma:g}")
    ax.set_xticks(taus)
    ax.set_xticklabels([f"{tau:.2f}" for tau in taus])
    ax.set_ylim(1.0, 5.2)
    ps.style_axis(ax, xlabel="recovery threshold τ", ylabel="mean scale count",
                  legend=True,
                  legend_kw={"loc": "lower right", "fontsize": ps.BASE_FONT - 2.5,
                             "ncol": 1, "handlelength": 1.4})
    ax.set_title("threshold", fontsize=ps.TITLE_FONT - 1)


def panel_level(ax) -> None:
    payload = load("level_sensitivity.json")["levels"]
    depths = sorted(payload)
    labels = [d.replace("level_", "L=") for d in depths]
    positions = np.arange(len(depths))
    for offset, (kind, colour, marker) in enumerate(
            (("spatial", ps.MODEL_COLORS["MLP"], "o"),
             ("coefficient", ps.MODEL_COLORS["Gappy"], "s"))):
        values = [100 * payload[d][kind]["s_full_normalised"] for d in depths]
        ax.plot(positions + (offset - 0.5) * 0.12, values, marker + "-",
                color=colour, ms=4.0, lw=1.2,
                label="spatial" if kind == "spatial" else "coefficient")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(90, 98)
    ps.style_axis(ax, ylabel="normalised scale count (%)", legend=True,
                  legend_kw={"loc": "lower right", "fontsize": ps.BASE_FONT - 1})
    ax.set_title("DWT depth", fontsize=ps.TITLE_FONT - 1)


def panel_boundary(ax) -> None:
    payload = load("boundary_sensitivity.json")["configs"]
    names = list(payload)
    labels = [name.replace("_", " ") for name in names]
    positions = np.arange(len(names))
    for index, name in enumerate(names):
        period = payload[name]["periodization_sfull"]
        symmetric = payload[name]["symmetric_sfull"]
        ax.plot([index - 0.16, index + 0.16], [period, symmetric], "-",
                color=ps.GRAY, lw=1.0, zorder=1)
        ax.plot(index - 0.16, period, "o", color=ps.MODEL_COLORS["MLP"],
                ms=4.5, zorder=2, label="periodization" if index == 0 else None)
        ax.plot(index + 0.16, symmetric, "s", color=ps.MODEL_COLORS["Ridge"],
                ms=4.5, zorder=2, label="symmetric" if index == 0 else None)
        ax.annotate(f"{payload[name]['delta']:+.3f}", (index, max(period, symmetric)),
                    textcoords="offset points", xytext=(0, 7), ha="center",
                    fontsize=ps.BASE_FONT - 2.5, color="#333333")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=ps.BASE_FONT - 1.5)
    ax.set_ylim(2.8, 5.2)
    ps.style_axis(ax, ylabel="mean scale count", legend=True,
                  legend_kw={"loc": "lower left", "fontsize": ps.BASE_FONT - 1})
    ax.set_title("boundary convention (τ=0.05)", fontsize=ps.TITLE_FONT - 1)


def panel_band_pod(ax) -> None:
    payload = load("band_pod_energy_sensitivity.json")
    configs = payload["configs"]
    name = list(configs)[0]
    entries = configs[name]
    etas = sorted(entries, key=lambda key: entries[key]["eta"])
    values = [entries[key]["mean_S_coh"] for key in etas]
    positions = np.arange(len(etas))
    ax.plot(positions, values, "o-", color=ps.MODEL_COLORS["VCNN"], ms=4.5, lw=1.2,
            label="coherent-only count")
    full = [entries[key]["mean_S_full"] for key in etas]
    ax.plot(positions, full, "s--", color=ps.GRAY, ms=4.0, lw=1.0,
            label="full-band count")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{entries[key]['eta']:g}" for key in etas])
    ax.set_ylim(4.4, 5.2)
    ps.style_axis(ax, xlabel="band-POD energy threshold η",
                  ylabel="mean scale count", legend=True,
                  legend_kw={"loc": "lower left", "fontsize": ps.BASE_FONT - 1})
    ax.set_title("band-POD energy", fontsize=ps.TITLE_FONT - 1)


def panel_transform(ax) -> None:
    """The two counts are not transform invariant, so the panel shows where each
    family of constructed fields lands instead of only drawing a diagonal."""
    payload = load("transform_symmetry_check.json")["results"]
    families = [("wavelet_band_limited", "wavelet-limited", ps.MODEL_COLORS["MLP"]),
                ("fourier_annulus_limited", "Fourier-limited", ps.MODEL_COLORS["Gappy"]),
                ("local_spatial_perturbation", "local perturbation",
                 ps.MODEL_COLORS["Ridge"])]
    rng = np.random.default_rng(20261027)
    limit = 5.6
    ax.plot([0, limit], [0, limit], "-", color=ps.GRAY, lw=0.9, zorder=1)
    summary = {}
    for key, label, colour in families:
        rows = [row for row in payload if row["experiment"] == key]
        wave = np.array([row["S_full"] for row in rows], dtype=float)
        fft = np.array([row["S_FFT"] for row in rows], dtype=float)
        jitter = rng.uniform(-0.09, 0.09, size=(2, wave.size))
        ax.plot(wave + jitter[0], fft + jitter[1], "o", ms=2.6, alpha=0.45,
                color=colour, label=label, markeredgewidth=0)
        summary[key] = int(np.sum(wave == fft))
    lines = [(f"wavelet-limited: exact {summary['wavelet_band_limited']}/500",
              ps.MODEL_COLORS["MLP"]),
             (f"Fourier-limited: exact {summary['fourier_annulus_limited']}/500",
              ps.MODEL_COLORS["Gappy"]),
             (f"local perturbation: exact "
              f"{summary['local_spatial_perturbation']}/500",
              ps.MODEL_COLORS["Ridge"])]
    for index, (text, colour) in enumerate(lines):
        ax.annotate(text, (0.03, 0.97 - 0.09 * index), xycoords="axes fraction",
                    fontsize=ps.BASE_FONT - 2.8, va="top", color=colour)
    ax.set_xlim(0, limit)
    ax.set_ylim(-0.2, limit)
    ps.style_axis(ax, xlabel="wavelet five-band count",
                  ylabel="Fourier five-ring count", legend=True,
                  legend_kw={"loc": "lower right", "fontsize": ps.BASE_FONT - 2.6,
                             "handlelength": 0.6, "borderpad": 0.2,
                             "labelspacing": 0.25})
    ax.set_title("wavelet vs Fourier", fontsize=ps.TITLE_FONT - 1)


def main() -> int:
    ps.apply()
    fig, axes = ps.figure(7.2, 4.1, nrows=2, ncols=3)
    fig.subplots_adjust(wspace=0.34, hspace=0.52)
    panel_wavelet(axes[0][0])
    panel_threshold(axes[0][1])
    panel_level(axes[0][2])
    panel_boundary(axes[1][0])
    panel_band_pod(axes[1][1])
    panel_transform(axes[1][2])
    for letter, ax in zip("abcdef", axes.ravel()):
        ps.panel_label(ax, letter, x=-0.24, y=1.06)
    ps.save(fig, OUT_DIR, "figS02_sensitivity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
