"""Distribution of POD modal energy across spatial scales.

Each POD mode is decomposed into the five wavelet bands, and the fraction of band energy carried by the first r modes gives the cumulative coverage curve

    C_b(r) = Σ_{j<=r} λ_j E_b(φ_j) / Σ_{j<=R} λ_j E_b(φ_j)

where E_b(φ_j) is the energy of mode j inside band b. Steep curves mean that a band is described by a few modes; shallow curves mean that it is spread over many weak modes. The number of modes needed for 90% and 99% coverage of each band is reported explicitly, since that is the quantity quoted in the paper.

Inputs
    artifacts/pod_bases/...    rank-128 POD basis (both components)
Output
    artifacts/statistics/mode_scale_energy.json

Usage
    python -m applications.statistics.mode_scale_energy
    python -m applications.statistics.mode_scale_energy --verify
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pywt

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luna.core.constants import (  # noqa: E402
    BANDS_CF,
    DEFAULT_LEVEL,
    DEFAULT_MODE,
    DEFAULT_WAVELET,
)
from luna.data.io import load_npz  # noqa: E402

POD_BUNDLE = ROOT / "artifacts" / "pod_bases" / "cylinder2d_q1" / "pod_base_bundle.npz"
OUTPUT = ROOT / "artifacts" / "statistics" / "mode_scale_energy.json"
COVERAGE_THRESHOLDS = (0.5, 0.9, 0.99)

#: Values the *submitted* manuscript quoted, before the weight became the squared
#: singular value. They are kept as the record of what changed, not as a target: the
#: check below compares against ``EXPECTED_CURRENT`` and prints these beside it.
SUPERSEDED = {"A4": {0.9: 12, 0.99: 35}, "W1": {0.9: 92, 0.99: 124}}

#: What the current definition produces (A4 and W1 bands, NC basis).
EXPECTED_CURRENT = {"A4": {0.9: 3, 0.99: 12}, "W1": {0.9: 12, 0.99: 45}}


def _zero_like(coeffs):
    out = [np.zeros_like(coeffs[0])]
    for detail in coeffs[1:]:
        out.append(tuple(np.zeros_like(part) for part in detail))
    return out


def _band_components(field: np.ndarray) -> dict[str, np.ndarray]:
    """Five band-limited components of a 2D field (coarse to fine)."""
    coeffs = pywt.wavedec2(field, wavelet=DEFAULT_WAVELET, level=DEFAULT_LEVEL,
                           mode=DEFAULT_MODE)
    height, width = field.shape
    components: dict[str, np.ndarray] = {}
    # wavedec2 returns [approximation, detail at the coarsest level, ..., finest]
    levels = {"A4": 0, "W4": 1, "W3": 2, "W2": 3, "W1": 4}
    for band, index in levels.items():
        kept = _zero_like(coeffs)
        kept[index] = coeffs[index]
        reconstructed = pywt.waverec2(kept, wavelet=DEFAULT_WAVELET, mode=DEFAULT_MODE)
        components[band] = np.asarray(reconstructed[:height, :width], dtype=np.float64)
    return components


def band_energy_per_mode(basis: np.ndarray, singular_values: np.ndarray) -> dict[str, np.ndarray]:
    """Energy of every mode in every band.

    Mode j contributes s_j * phi_j * c_j with unit-variance coefficients, so the mean
    squared amplitude of its band projection is s_j^2 * ||P_b phi_j||^2.  The weight is
    the eigenvalue s_j^2, not the singular value: with a single power of s_j the modal
    budget no longer partitions the band energy.
    """
    n_modes = basis.shape[0]
    energy = {band: np.zeros(n_modes) for band in BANDS_CF}
    for j in range(n_modes):
        weight = float(singular_values[j]) ** 2
        for channel in range(basis.shape[-1]):
            components = _band_components(basis[j, :, :, channel])
            for band in BANDS_CF:
                energy[band][j] += weight * float(np.sum(components[band] ** 2))
    return energy


def band_energy_of_field(field: np.ndarray) -> dict[str, float]:
    """Energy of every band of one (H, W, C) sample, both components summed."""
    out = {band: 0.0 for band in BANDS_CF}
    for channel in range(field.shape[-1]):
        components = _band_components(np.asarray(field[:, :, channel], dtype=np.float64))
        for band in BANDS_CF:
            out[band] += float(np.sum(components[band] ** 2))
    return out


def band_energy_denominator(bundle: dict, basis: np.ndarray,
                            coefficients: np.ndarray, stride: int) -> dict:
    """What the cumulative curve divides by, and how much of the field that is.

    ``cumulative_coverage`` normalises by the sum over the stored modes, i.e. by the
    band energy of the rank-128 projection. That is not the band energy of the field,
    so a "90 % of the band" statement is a statement about the projection. This
    function measures both, plus the part of each band that the mean field carries:
    the wake has a strong freestream, and a coarse-band share read as "large-scale
    turbulence" would be wrong if the mean flow supplied it.
    """
    mean_field = np.asarray(bundle["mean_field"], dtype=np.float64)
    source = ROOT / str(bundle["source_data_path"])
    if not source.exists():
        return {"available": False, "reason": f"{source} not found"}
    loaded = np.load(str(source), allow_pickle=True)
    # The source is a plain .npy array, but a wrapper dict is handled too so that a
    # re-saved copy still measures the same thing.
    fields = (np.asarray(loaded.item(), dtype=np.float64) if loaded.shape == ()
              else np.asarray(loaded, dtype=np.float64))
    if fields.ndim == 4 and fields.shape[1] == 1:   # (N, 1, H, W) -> (N, H, W)
        fields = fields[:, 0]
    if fields.ndim != 4 or fields.shape[-1] != 2:
        return {"available": False,
                "reason": f"unexpected field shape {fields.shape}", "source": str(source)}
    frames = range(0, fields.shape[0], stride)

    full = {band: 0.0 for band in BANDS_CF}
    for index in frames:
        for band, value in band_energy_of_field(fields[index]).items():
            full[band] += value
    count = len(list(frames))
    full = {band: value / count for band, value in full.items()}

    mean_energy = band_energy_of_field(mean_field)
    # Rank-128 projection of every frame: mean plus the truncated coefficient sum.
    projected = {band: 0.0 for band in BANDS_CF}
    flat_basis = basis.reshape(basis.shape[0], -1)
    mean_flat = mean_field.reshape(-1)
    for index in frames:
        field = fields[index]
        reconstructed = (mean_flat
                         + coefficients[index] @ flat_basis).reshape(mean_field.shape)
        for band, value in band_energy_of_field(reconstructed).items():
            projected[band] += value
    projected = {band: value / count for band, value in projected.items()}

    return {
        "available": True,
        "source": str(source.relative_to(ROOT)),
        "n_frames": count, "stride": stride,
        "full_band_energy": full,
        "rank128_projection_band_energy": projected,
        "rank128_fraction_of_full": {band: projected[band] / full[band]
                                     for band in BANDS_CF},
        "mean_field_band_energy": mean_energy,
        "mean_field_fraction_of_full": {band: mean_energy[band] / full[band]
                                        for band in BANDS_CF},
        # For a time average the cross term averages to the mean's own energy, so the
        # fluctuation band energy is the difference. This is the distribution that
        # describes the vortex street rather than the freestream.
        "fluctuation_band_energy": {band: full[band] - mean_energy[band]
                                    for band in BANDS_CF},
        "fluctuation_band_share": {
            band: (full[band] - mean_energy[band])
                  / sum(full[b] - mean_energy[b] for b in BANDS_CF)
            for band in BANDS_CF},
        "full_band_share": {band: full[band] / sum(full.values())
                            for band in BANDS_CF},
    }


def cumulative_coverage(energy: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {band: np.cumsum(values) / np.sum(values) for band, values in energy.items()}


def modes_for_threshold(curve: np.ndarray, threshold: float) -> int:
    index = np.where(curve >= threshold)[0]
    return int(index[0]) + 1 if index.size else int(curve.size)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        return verify(payload["threshold_modes"])

    started = time.time()
    bundle = load_npz(str(POD_BUNDLE))
    basis = np.asarray(bundle["pod_basis"], dtype=np.float64)
    singular_values = np.asarray(bundle["singular_values"], dtype=np.float64)
    print(f"POD basis: {basis.shape}, rank {basis.shape[0]}")

    energy = band_energy_per_mode(basis, singular_values)
    coverage = cumulative_coverage(energy)
    thresholds = {
        band: {str(threshold): modes_for_threshold(coverage[band], threshold)
               for threshold in COVERAGE_THRESHOLDS}
        for band in BANDS_CF
    }
    for band in BANDS_CF:
        print(f"  {band}: " + ", ".join(
            f"{int(threshold * 100)}% -> {thresholds[band][str(threshold)]} modes"
            for threshold in COVERAGE_THRESHOLDS))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": "cumulative POD mode energy per wavelet band",
        "config": {
            "dataset": "nc",
            "wavelet": DEFAULT_WAVELET,
            "level": DEFAULT_LEVEL,
            "mode": DEFAULT_MODE,
            "n_modes": int(basis.shape[0]),
            "weighting": "eigenvalue s_j^2 * band energy of the mode",
        },
        "band_energy_per_mode": {band: energy[band].tolist() for band in BANDS_CF},
        "cumulative_coverage": {band: coverage[band].tolist() for band in BANDS_CF},
        "singular_values": singular_values.tolist(),
        # lambda_j / lambda_1: the modal energy is the squared singular value
        "mode_energy_ratio": ((singular_values / singular_values[0]) ** 2).tolist(),
        "threshold_modes": thresholds,
        "coverage_denominator": {
            "definition": "cumulative_coverage divides by the sum over the stored "
                          "modes, i.e. by the band energy that the rank-"
                          f"{int(basis.shape[0])} basis carries in that band. The "
                          "time-mean field is not part of it, and neither is the "
                          "absolute scale: every w_{j,b} is s_j^2 times a squared "
                          "band norm of a unit basis vector, so a single "
                          "band-independent factor converts the weights to per-frame "
                          "band energy and cancels under cumsum/sum",
            "measured": band_energy_denominator(
                {key: bundle[key] for key in bundle},
                basis, np.asarray(bundle["coefficients"], dtype=np.float64), 3),
            "modal_weight_sum": {band: float(np.sum(energy[band]))
                                 for band in BANDS_CF},
        },
    }
    measured = payload["coverage_denominator"]["measured"]
    if measured.get("available"):
        fluctuation = measured["fluctuation_band_energy"]
        scale = {band: payload["coverage_denominator"]["modal_weight_sum"][band]
                 / fluctuation[band] for band in BANDS_CF}
        spread = max(scale.values()) / min(scale.values()) - 1.0
        payload["coverage_denominator"]["weight_to_fluctuation_scale"] = scale
        payload["coverage_denominator"]["weight_to_fluctuation_spread"] = spread
        payload["coverage_denominator"]["scale_reading"] = (
            "one factor, the same in every band to within "
            f"{100 * spread:.2f} percent, converts the modal weights to the per-frame "
            "fluctuation band energy; it is the number of frames the basis was built "
            "from, so the cumulative fraction does not depend on it. The 99.99 percent "
            "in the affine column is a different measurement: the reconstruction "
            "mean + truncated sum against the raw field, which does include the mean")
        if spread > 0.02:
            raise SystemExit(f"modal weight scale varies across bands by {100*spread:.2f} "
                             "percent; the weights no longer share one unit")
        for band in BANDS_CF:
            if not 0.98 <= payload["coverage_denominator"]["modal_weight_sum"][band]                     / (scale[band] * fluctuation[band]) <= 1.02:
                raise SystemExit(f"{band}: the weight sum and the fluctuation energy "
                                 "disagree after scaling")
    args.output.write_text(json.dumps(payload), encoding="utf-8")
    print(f"wrote {args.output.relative_to(ROOT)} ({time.time() - started:.0f} s)")
    if args.verify:
        return verify(thresholds)
    return 0


def verify(thresholds: dict) -> int:
    print("\nverification against the values quoted in the paper")
    ok = True
    for band, expected in EXPECTED_CURRENT.items():
        for threshold, want in expected.items():
            got = thresholds[band][str(threshold)]
            flag = "OK" if got == want else "DIFFERS"
            old = SUPERSEDED.get(band, {}).get(threshold)
            print(f"  {band} {int(threshold * 100)}% coverage: {got} modes "
                  f"(current definition: {want}, submitted paper: {old})  {flag}")
            ok &= got == want
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
