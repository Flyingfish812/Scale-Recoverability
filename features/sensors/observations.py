"""Sensor-mask generation and observation construction.

Turns a sensor mask into the observation feature that the estimators consume, and provides the mask generators used by the training sweeps:

    mask generation        random / regular grid / from a CSV file
    observation features   sparse, nearest-seed and Voronoi features
    field handling         channel-wise normalisation and de-normalisation
"""

from __future__ import annotations


import numpy as np


# The seven mask helpers below were copied verbatim from luna/data/masks.py.
# Their bodies were identical, which means every future fix had to be applied
# twice; they are imported now and the copies are gone.  luna/data/masks.py is the
# canonical owner because it depends on nothing in this package.
from luna.data.masks import (  # noqa: F401  re-exported for existing callers
    add_gaussian_noise,
    build_nearest_seed_index,
    build_voronoi_feature,
    generate_grid_mask_hw,
    generate_random_mask_hw,
    load_mask_csv,
    resolve_num_observations,
)


def build_sparse_feature(field_hwc: np.ndarray, mask_hw: np.ndarray) -> np.ndarray:
    field = np.asarray(field_hwc, dtype=np.float32)
    mask = np.asarray(mask_hw, dtype=np.float32)[:, :, None]
    return np.transpose(field * mask, (2, 0, 1)).astype(np.float32, copy=False)


def mask_to_channel(mask_hw: np.ndarray) -> np.ndarray:
    return np.asarray(mask_hw, dtype=np.float32)[None, :, :]


def compute_channelwise_mean_std(array_thwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(array_thwc, dtype=np.float32)
    mean = np.mean(data, axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    std = np.std(data, axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    std = np.maximum(std, np.asarray(1e-6, dtype=np.float32))
    return mean, std


def normalize_field_hwc(field_hwc: np.ndarray, mean_c: np.ndarray, std_c: np.ndarray) -> np.ndarray:
    return ((np.asarray(field_hwc, dtype=np.float32) - mean_c[None, None, :]) / std_c[None, None, :]).astype(np.float32)


def denormalize_field_nchw(field_nchw: np.ndarray, mean_c: np.ndarray, std_c: np.ndarray) -> np.ndarray:
    mean = np.asarray(mean_c, dtype=np.float32)[None, :, None, None]
    std = np.asarray(std_c, dtype=np.float32)[None, :, None, None]
    return (np.asarray(field_nchw, dtype=np.float32) * std + mean).astype(np.float32)


def build_observation_feature(
    field_hwc: np.ndarray,
    *,
    mask_hw: np.ndarray,
    nearest_index_hw: np.ndarray,
    noise_sigma: float,
    representation: str,
    include_mask_channel: bool,
    norm_mean_c: np.ndarray | None = None,
    norm_std_c: np.ndarray | None = None,
    noise_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean = np.asarray(field_hwc, dtype=np.float32)
    mask = np.asarray(mask_hw, dtype=bool)

    noisy = clean.copy()
    noisy_obs = add_gaussian_noise(clean[mask], sigma=noise_sigma, seed=noise_seed)
    noisy[mask] = noisy_obs

    if norm_mean_c is not None and norm_std_c is not None:
        feature_source = normalize_field_hwc(noisy, norm_mean_c, norm_std_c)
        target_source = normalize_field_hwc(clean, norm_mean_c, norm_std_c)
    else:
        feature_source = noisy
        target_source = clean

    rep = str(representation).strip().lower()
    if rep in ("voronoi", "voronoi_per_channel_plus_mask", "per_channel_voronoi_plus_mask"):
        feature = build_voronoi_feature(feature_source, mask, nearest_index_hw)
    elif rep in ("sparse", "sparse_per_channel_plus_mask", "masked_sparse_channels_plus_mask"):
        feature = build_sparse_feature(feature_source, mask)
    else:
        raise ValueError(f"Unsupported input representation: {representation}")

    obs_mask = mask_to_channel(mask)
    if include_mask_channel:
        feature = np.concatenate([feature, obs_mask], axis=0)

    target = np.transpose(target_source, (2, 0, 1)).astype(np.float32, copy=False)
    return feature, target, obs_mask.astype(np.float32, copy=False)
