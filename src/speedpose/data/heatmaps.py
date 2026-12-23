"""Gaussian heatmap targets for the keypoint network.

Crop pixels map to heatmap pixels as `h = (c + 0.5) / stride - 0.5`, because heatmap cell j covers
crop pixels stride * j to stride * j + stride - 1. The soft-argmax head applies the inverse.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["heatmap_to_crop", "crop_to_heatmap", "make_heatmap_targets"]

# Gaussians are rendered out to this many sigma.
_TRUNCATE_SIGMA = 4.0


def crop_to_heatmap(points: NDArray[np.float64], stride: float) -> NDArray[np.float64]:
    """Map crop-pixel coordinates to heatmap-pixel coordinates."""
    return (np.asarray(points, dtype=np.float64) + 0.5) / stride - 0.5


def heatmap_to_crop(points: NDArray[np.float64], stride: float) -> NDArray[np.float64]:
    """Map heatmap-pixel coordinates back to crop pixels."""
    return (np.asarray(points, dtype=np.float64) + 0.5) * stride - 0.5


def make_heatmap_targets(
    keypoints_2d: NDArray[np.float64],
    *,
    crop_size: int,
    heatmap_size: int,
    sigma: float,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Render (K, H, H) Gaussian targets and a (K,) mask of keypoints inside the crop.

    A keypoint outside the crop gets an all-zero channel and is masked out, not clamped.
    """
    points = np.asarray(keypoints_2d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"keypoints_2d must be (K, 2), got {points.shape}")
    if crop_size <= 0 or heatmap_size <= 0:
        raise ValueError(
            f"crop_size and heatmap_size must be positive, got {crop_size}, {heatmap_size}"
        )
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    count = points.shape[0]
    heatmaps = np.zeros((count, heatmap_size, heatmap_size), dtype=np.float32)
    mask = np.zeros(count, dtype=bool)

    inside = (
        np.isfinite(points).all(axis=1)
        & (points[:, 0] >= 0.0)
        & (points[:, 0] <= crop_size - 1)
        & (points[:, 1] >= 0.0)
        & (points[:, 1] <= crop_size - 1)
    )

    stride = crop_size / heatmap_size
    centres = crop_to_heatmap(points, stride)
    radius = int(np.ceil(_TRUNCATE_SIGMA * sigma))
    two_sigma_squared = 2.0 * sigma * sigma

    for channel in range(count):
        if not inside[channel]:
            continue
        centre_x, centre_y = centres[channel]

        x_lo = max(0, int(np.floor(centre_x)) - radius)
        x_hi = min(heatmap_size - 1, int(np.ceil(centre_x)) + radius)
        y_lo = max(0, int(np.floor(centre_y)) - radius)
        y_hi = min(heatmap_size - 1, int(np.ceil(centre_y)) + radius)
        if x_hi < x_lo or y_hi < y_lo:
            continue

        xs = np.arange(x_lo, x_hi + 1, dtype=np.float64)
        ys = np.arange(y_lo, y_hi + 1, dtype=np.float64)
        patch = np.exp(
            -((xs[None, :] - centre_x) ** 2 + (ys[:, None] - centre_y) ** 2) / two_sigma_squared
        )
        heatmaps[channel, y_lo : y_hi + 1, x_lo : x_hi + 1] = patch.astype(np.float32)
        mask[channel] = True

    return heatmaps, mask
