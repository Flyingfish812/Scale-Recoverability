#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fig07_case_mechanism.py — why two comparable field errors give different tasks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

STATS = _ROOT / "artifacts" / "statistics"
OUT_DIR = _ROOT / "artifacts" / "figures"
RECORD = STATS / "physical_case_record.json"
PANELS = STATS / "physical_case_panels.npz"

BANDS = ("A4", "W4", "W3", "W2", "W1")       # coarse to fine
TAU = 0.05
ARM = {"a": ("A", "black", "-", None),
       "b": ("B", "#555555", (0, (4, 2)), None)}

FIG_W = 5.42
FIG_H = 4.55
X_LEFT = 0.62
AX_W = FIG_W - X_LEFT - 0.28
ROW_H = 1.05
Y_A = 3.25
Y_B = 1.80
Y_C = 0.40


def rect(x, y, w, h):
    return [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]


def main() -> int:
    record, panels = load_case()
    section_rows = panels["section_rows"]
    delta_a, delta_b = panels["delta_a"], panels["delta_b"]

    ps.apply()
    ps.mono()
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # ── (a) band-wise relative errors ──
    axis = fig.add_axes(rect(X_LEFT, Y_A, AX_W, ROW_H))
    positions = np.arange(len(BANDS))
    width = 0.34
    axis.bar(positions - width / 2 - 0.015,
             [record["a"]["bands"][band] for band in BANDS], width,
             facecolor="black", edgecolor="black", linewidth=0.4,
             label="A: $S_{\\mathrm{full}}="
                   f"{record['a']['s_full_at_0.05']}$")
    axis.bar(positions + width / 2 + 0.015,
             [record["b"]["bands"][band] for band in BANDS], width,
             facecolor="white", edgecolor="black", linewidth=0.6,
             label="B: $S_{\\mathrm{full}}="
                   f"{record['b']['s_full_at_0.05']}$")
    axis.axhline(TAU, color="black", linewidth=0.7, linestyle=(0, (1.2, 1.8)))
    axis.text(-0.52, TAU * 1.15, r"$\tau=0.05$", fontsize=ps.FS_ANNOT - 0.5,
              ha="left", va="bottom")
    axis.set_yscale("log")
    axis.set_ylim(8e-4, 3.0)
    axis.set_xlim(-0.6, 4.6)
    axis.set_xticks(positions)
    axis.set_xticklabels(BANDS, fontsize=ps.FS_TICK)
    ps.style_axis(axis, ylabel=r"$E_b$", grid_axis="y")
    axis.yaxis.labelpad = 1.5
    axis.legend(fontsize=ps.FS_ANNOT - 0.4, loc="upper center", ncol=2,
                frameon=False, handlelength=0.9, columnspacing=1.2,
                handletextpad=0.4, borderaxespad=0.15)
    axis.set_title("(a) band-wise relative error", fontsize=ps.FS_TITLE,
                   loc="left", pad=3.0)

    # (b) and (c) share the section axis, so only the lower one carries ticks.
    bottom = fig.add_axes(rect(X_LEFT, Y_C, AX_W, ROW_H))
    axis = fig.add_axes(rect(X_LEFT, Y_B, AX_W, ROW_H), sharex=bottom)
    axis.axhline(0.0, color=ps.GRAY, linewidth=0.7)
    for key, delta in (("a", delta_a), ("b", delta_b)):
        name, colour, dashes, _ = ARM[key]
        axis.plot(section_rows, delta, color=colour, linewidth=1.0,
                  linestyle=dashes, solid_capstyle="round")
    # Named at the right-hand end instead of a legend box.
    for key, delta, shift in (("a", delta_a, 4), ("b", delta_b, -8)):
        name = ARM[key][0]
        axis.annotate(name, (float(section_rows[-1]), float(delta[-1])),
                      xytext=(3, shift), textcoords="offset points",
                      ha="left", va="center", fontsize=ps.FS_ANNOT,
                      fontweight="bold")
    top = float(delta_b.max()) * 1.55
    left_peak = int(np.argmax(delta_a[: len(section_rows) // 2]))
    axis.annotate("broad same-signed segments",
                  xy=(float(section_rows[left_peak]), float(delta_a[left_peak])),
                  xytext=(float(section_rows[0]) + 1.0, 0.84 * top),
                  textcoords="data", ha="left", va="center",
                  fontsize=ps.FS_ANNOT,
                  arrowprops={"arrowstyle": "-", "linewidth": 0.45})
    dip = int(np.argmin(delta_b))
    axis.annotate("opposing contributions",
                  xy=(float(section_rows[dip]), float(delta_b[dip])),
                  xytext=(float(section_rows[dip]) + 3.0, 0.80 * float(delta_b.min())),
                  textcoords="data", ha="left", va="center",
                  fontsize=ps.FS_ANNOT,
                  arrowprops={"arrowstyle": "-", "linewidth": 0.45})
    axis.set_ylim(top=top, bottom=float(delta_b.min()) * 1.55)
    ps.style_axis(axis, ylabel=r"$\hat u-u$")
    axis.yaxis.labelpad = 1.5
    axis.set_title("(b) signed section error", fontsize=ps.FS_TITLE,
                   loc="left", pad=3.0)

    # ── (c) cumulative contribution to the task ──
    axis = bottom
    axis.axhline(0.0, color=ps.GRAY, linewidth=0.7)
    totals = {}
    for key, delta in (("a", delta_a), ("b", delta_b)):
        name, colour, dashes, _ = ARM[key]
        running = -np.cumsum(delta)
        totals[key] = float(running[-1])
        axis.plot(section_rows, running, color=colour, linewidth=1.0,
                  linestyle=dashes, solid_capstyle="round")
    # Both running sums stay visible: the point of the panel is that one settles
    # far from zero while the other returns to it.
    running = {"a": -np.cumsum(delta_a), "b": -np.cumsum(delta_b)}
    peak = max(float(np.abs(v).max()) for v in running.values())
    axis.set_ylim(-1.36 * peak, 1.10 * peak)
    # Both curves are flat over the last third of the section, so the two words
    # sit above and below that tail; no leaders, no crossing lines.
    tail = float(section_rows[int(0.92 * len(section_rows))])
    axis.text(tail, -0.34 * peak, "accumulation", ha="center", va="top",
              fontsize=ps.FS_ANNOT)
    axis.text(tail, 0.26 * peak, "cancellation", ha="center", va="bottom",
              fontsize=ps.FS_ANNOT)
    for key in ("a", "b"):
        axis.annotate(key.upper(), (float(section_rows[-1]),
                                    float(running[key][-1])),
                      xytext=(3, 0), textcoords="offset points",
                      ha="left", va="center", fontsize=ps.FS_ANNOT,
                      fontweight="bold")
    # The end letters carry the comparison: B comes back to the axis, A does not.
    axis.set_xlim(right=float(section_rows[-1]) + 1.2)
    ps.style_axis(axis, xlabel="row $y$", ylabel=r"$-\sum(\hat u-u)$")
    axis.yaxis.labelpad = 1.5
    axis.set_title("(c) cumulative task contribution", fontsize=ps.FS_TITLE,
                   loc="left", pad=3.0)

    ps.save(fig, OUT_DIR, "fig07_case_mechanism")
    print(f"[OK] final contributions: A {totals['a']:+.4f}, B {totals['b']:+.4f}, "
          f"ratio {abs(totals['a'] / totals['b']):.1f}")
    return 0


def load_case() -> tuple[dict, dict]:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    with np.load(PANELS) as bundle:
        panels = {name: bundle[name] for name in bundle.files}
    return record, panels


if __name__ == "__main__":
    raise SystemExit(main())
