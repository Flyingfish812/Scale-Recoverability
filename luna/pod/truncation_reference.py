"""POD Reference reconstruction — theoretical lower bound for any POD-based method."""

from __future__ import annotations

import numpy as np

from luna.pod.decomposition import project_to_pod, reconstruct_from_pod


def truncation_reference_reconstruct(
    field: np.ndarray,
    basis: np.ndarray,
    mean: np.ndarray | None = None,
    spatial_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Reference reconstruction: project field onto POD basis, then reconstruct."""
    coeff = project_to_pod(field, basis, mean)
    return reconstruct_from_pod(coeff, basis, mean, spatial_shape)


def truncation_reference_batch(
    fields: np.ndarray,
    basis: np.ndarray,
    mean: np.ndarray | None = None,
    spatial_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Batch reference reconstruction for multiple fields."""
    N = fields.shape[0]
    if fields.ndim == 3:
        D = fields.shape[1] * fields.shape[2]
        flat = fields.reshape(N, -1).astype(np.float64)
    else:
        D = fields.shape[1]
        flat = np.asarray(fields, dtype=np.float64)

    m = np.asarray(mean, dtype=np.float64).ravel() if mean is not None else np.zeros(D)
    b = np.asarray(basis, dtype=np.float64)

    # A = (X - mean) @ basis.T  → (N, r)
    coeffs = (flat - m[None, :]) @ b.T
    # X_ref = mean + A @ basis
    recon_flat = m[None, :] + coeffs @ b

    if spatial_shape is not None:
        return recon_flat.reshape(N, *spatial_shape)
    return recon_flat
