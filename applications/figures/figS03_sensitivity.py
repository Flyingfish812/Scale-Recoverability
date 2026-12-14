#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figS03_sensitivity.py — does the scale count survive its own conventions?"""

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
MODEL_LABEL = {"mlp": "MLP", "ridge": "Ridge"}


def load(name: str) -> dict:
    return json.loads((STATS / name).read_text(encoding="utf-8"))


def config_label(name: str) -> str:
    """``mlp_m30_s001`` -> ``MLP, M=30, $\\sigma$=0.01`` for axis ticks."""
    model, sensors, noise = name.split("_")
    count = sensors.lstrip("m")
    digits = noise.lstrip("s")
    scale = "0" if digits == "0" else "0." + digits[1:]
    return f"{MODEL_LABEL.get(model, model.upper())}, M={count}, $\\sigma$={scale}"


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
                  legend_kw={"loc": "upper left", "fontsize": ps.FS_TICK,
                             "ncol": 3, "handlelength": 0.9, "columnspacing": 0.8})
    ax.set_title("wavelet family", fontsize=ps.FS_TITLE)


def panel_threshold(ax) -> None:
    payload = load("threshold_sensitivity.json")["results"]
    taus = sorted({row["tau"] for row in payload})
    for model in ("mlp", "ridge"):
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
                    label=MODEL_LABEL[model] if sigma == 0.0 else None)
    ax.set_xticks(taus)
    ax.set_xticklabels([f"{tau:.2f}" for tau in taus])
    # Headroom for the legend: the two noise levels split the panel into a lower and
    # an upper band, and only the space above both is empty.
    ax.set_ylim(1.0, 6.6)
    ps.style_axis(ax, xlabel="recovery threshold τ",
                  ylabel="mean scale count\n(solid $\\sigma$=0, dashed 0.01)",
                  legend=True,
                  legend_kw={"loc": "upper left", "fontsize": ps.FS_LEGEND,
                             "ncol": 1, "handlelength": 1.4, "labelspacing": 0.22,
                             "borderaxespad": 0.15})
    ax.set_title("threshold", fontsize=ps.FS_TITLE)


def panel_level(ax) -> None:
    payload = load("level_sensitivity.json")["levels"]
    depths = sorted(payload)
    labels = [d.replace("level_", "L=") for d in depths]
    positions = np.arange(len(depths))
    values = [100 * payload[d]["spatial"]["s_full_normalised"] for d in depths]
    ax.plot(positions, values, "o-", color=ps.MODEL_COLORS["MLP"], ms=4.0, lw=1.2)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(90, 98)
    ps.style_axis(ax, ylabel="normalised scale count (%)")
    ax.set_title("DWT depth", fontsize=ps.FS_TITLE)


def panel_boundary(ax) -> None:
    payload = load("boundary_sensitivity.json")["configs"]
    names = list(payload)
    # One model family in this panel, so the ticks carry only what changes and
    # the labels stay horizontal and short; the model is named in the caption.
    models = {name.split("_")[0] for name in names}
    if len(models) == 1:
        # Two short lines keep the width inside the panel; a single line with
        # the model name pushed the tight bounding box past the canvas.
        stacked = [config_label(name).split(", ") for name in names]
        labels = [f"{parts[1]}\n{parts[2]}" for parts in stacked]
    else:
        labels = [config_label(name) for name in names]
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
                    fontsize=ps.FS_ANNOT, color="#333333")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=ps.FS_LEGEND, rotation=0, ha="center")
    ax.set_ylim(2.8, 5.2)
    ps.style_axis(ax, ylabel="mean scale count", legend=True,
                  legend_kw={"loc": "lower left", "fontsize": ps.FS_TICK})
    ax.set_title("boundary convention ($\\tau$=0.05)", fontsize=ps.FS_TITLE)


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
    for key, label, colour in families:
        rows = [row for row in payload if row["experiment"] == key]
        wave = np.array([row["S_full"] for row in rows], dtype=float)
        fft = np.array([row["S_FFT"] for row in rows], dtype=float)
        jitter = rng.uniform(-0.09, 0.09, size=(2, wave.size))
        exact = int(np.sum(wave == fft))
        ax.plot(wave + jitter[0], fft + jitter[1], "o", ms=2.6, alpha=0.45,
                color=colour, label=f"{label} {exact}/{wave.size}",
                markeredgewidth=0)
    ax.set_xlim(0, limit)
    ax.set_ylim(-0.2, limit)
    ps.style_axis(ax, xlabel="wavelet five-band count",
                  ylabel="Fourier five-ring count", legend=True,
                  legend_kw={"loc": "upper left", "fontsize": ps.FS_LEGEND,
                             "handlelength": 0.6, "borderpad": 0.2,
                             "labelspacing": 0.25})
    ax.set_title("wavelet vs Fourier", fontsize=ps.FS_TITLE)


def main() -> int:
    ps.apply()
    # Line and bar panels only: black, grey and line styles, so the
    # supplementary plots follow the same black-and-white convention as the main text.
    ps.mono()
    # Two columns: three columns leave each panel 1.4 in wide, and the tick labels,
    # legends and notes of this figure do not fit there at the printed size.
    fig, axes = ps.figure(1.0, 4.15, nrows=2, ncols=2)
    fig.subplots_adjust(wspace=0.28, hspace=0.55)
    panel_wavelet(axes[0][0])
    panel_threshold(axes[0][1])
    panel_level(axes[1][0])
    panel_boundary(axes[1][1])

    for letter, ax in zip("abcd", (axes[0][0], axes[0][1], axes[1][0],
                                    axes[1][1])):
        ps.panel_label(ax, letter, x=-0.24, y=1.06)
    ps.save(fig, OUT_DIR, "figS03_sensitivity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
