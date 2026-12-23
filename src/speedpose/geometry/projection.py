"""Projection of the 3D wireframe into the image, bounding boxes and 2x3 crop affines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from speedpose.geometry.camera import CameraIntrinsics

__all__ = [
    "NUM_KEYPOINTS",
    "WIREFRAME_EDGES",
    "bbox_from_points",
    "box_iou",
    "compose_affine",
    "invert_affine",
    "load_wireframe",
    "project_points",
    "transform_points",
]

NUM_KEYPOINTS = 11

# Drawing only. Points 0-3 are the +z face, 4-7 the z = 0 face, 8-10 the appendage tips.
WIREFRAME_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (8, 1),
    (9, 2),
    (10, 3),
)

_MIN_DEPTH_M = 1e-9
_MIN_AFFINE_DETERMINANT = 1e-12

# The SPEED+ radial distortion polynomial turns back towards the centre at r = 1.636, so points
# beyond this normalised radius are treated as not visible.
_MAX_MONOTONIC_NORMALISED_RADIUS = 1.6


def load_wireframe(path: str | Path) -> NDArray[np.float64]:
    """Load the (11, 3) Tango wireframe, in metres in the body frame."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"wireframe asset not found: {source}")

    points = np.load(source)
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (NUM_KEYPOINTS, 3):
        raise ValueError(f"{source}: wireframe must be ({NUM_KEYPOINTS}, 3), got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError(f"{source}: wireframe contains non-finite coordinates")
    return points


def project_points(
    points_3d: NDArray[np.float64],
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
    intrinsics: CameraIntrinsics,
    *,
    apply_distortion: bool,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Project body-frame points and return `(points_2d, visible)`.

    `visible` means positive depth and inside the frame. Points behind the camera are NaN; plain
    `cv2.projectPoints` would mirror them through the principal point instead.
    """
    points = np.asarray(points_3d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_3d must be (N, 3), got {points.shape}")

    rotation_matrix = np.asarray(rotation, dtype=np.float64)
    if rotation_matrix.shape != (3, 3):
        raise ValueError(f"rotation must be (3, 3), got {rotation_matrix.shape}")

    offset = np.asarray(translation, dtype=np.float64).reshape(-1)
    if offset.size != 3:
        raise ValueError(f"translation must have 3 elements, got {offset.size}")

    if apply_distortion and intrinsics.distortion is None:
        raise ValueError(
            "apply_distortion=True but the parsed intrinsics declare no distortion coefficients"
        )

    camera_points = points @ rotation_matrix.T + offset
    depth = camera_points[:, 2]
    in_front = depth > _MIN_DEPTH_M

    points_2d = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    modellable = in_front.copy()
    if in_front.any():
        normalised = camera_points[in_front, :2] / depth[in_front, None]

        if apply_distortion:
            k1, k2, p1, p2, k3 = (
                np.asarray(intrinsics.distortion, dtype=np.float64).reshape(-1)[:5].tolist()
            )
            x, y = normalised[:, 0], normalised[:, 1]
            r2 = x * x + y * y

            within_model = r2 <= _MAX_MONOTONIC_NORMALISED_RADIUS**2
            modellable[in_front] = within_model

            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            x_d = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            y_d = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            normalised = np.stack([x_d, y_d], axis=1)
            normalised[~within_model] = np.nan

        points_2d[in_front, 0] = intrinsics.fx * normalised[:, 0] + intrinsics.cx
        points_2d[in_front, 1] = intrinsics.fy * normalised[:, 1] + intrinsics.cy

    with np.errstate(invalid="ignore"):
        inside = (
            (points_2d[:, 0] >= 0.0)
            & (points_2d[:, 0] <= intrinsics.width - 1)
            & (points_2d[:, 1] >= 0.0)
            & (points_2d[:, 1] <= intrinsics.height - 1)
        )
    return points_2d, modellable & inside


def bbox_from_points(
    points_2d: NDArray[np.float64],
    valid: NDArray[np.bool_],
    margin: float,
    image_size: tuple[int, int],
    *,
    clip: bool = True,
) -> NDArray[np.float64]:
    """Square `[x_min, y_min, x_max, y_max]` box around the valid points, scaled by `margin`.

    With `clip=False` the box may extend past the frame, so a crop of it stays square.
    """
    points = np.asarray(points_2d, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points_2d must be (N, 2), got {points.shape}")
    if mask.shape != (points.shape[0],):
        raise ValueError(f"valid must be ({points.shape[0]},), got {mask.shape}")
    if margin <= 0.0:
        raise ValueError(f"margin must be positive, got {margin}")

    if not mask.any():
        raise ValueError("no keypoint is valid, so no bounding box exists")

    visible = points[mask]
    if not np.isfinite(visible).all():
        raise ValueError("valid mask marks a point whose coordinates are not finite")

    lower = visible.min(axis=0)
    upper = visible.max(axis=0)
    centre = (lower + upper) / 2.0
    half = float((upper - lower).max()) / 2.0 * margin

    box = np.array(
        [centre[0] - half, centre[1] - half, centre[0] + half, centre[1] + half],
        dtype=np.float64,
    )
    if not clip:
        return box

    width, height = image_size
    box[0] = np.clip(box[0], 0.0, width - 1)
    box[1] = np.clip(box[1], 0.0, height - 1)
    box[2] = np.clip(box[2], 0.0, width - 1)
    box[3] = np.clip(box[3], 0.0, height - 1)
    return box


def box_iou(
    predicted: NDArray[np.float64],
    target: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Row-wise intersection over union of two (N, 4) sets of boxes. Empty boxes score 0."""
    first = np.atleast_2d(np.asarray(predicted, dtype=np.float64))
    second = np.atleast_2d(np.asarray(target, dtype=np.float64))
    if first.shape[-1] != 4 or second.shape[-1] != 4:
        raise ValueError(
            f"boxes must have four columns [x_min, y_min, x_max, y_max], got {first.shape} "
            f"and {second.shape}"
        )

    first_area = np.clip(first[:, 2] - first[:, 0], 0.0, None) * np.clip(
        first[:, 3] - first[:, 1], 0.0, None
    )
    second_area = np.clip(second[:, 2] - second[:, 0], 0.0, None) * np.clip(
        second[:, 3] - second[:, 1], 0.0, None
    )

    overlap_width = np.clip(
        np.minimum(first[:, 2], second[:, 2]) - np.maximum(first[:, 0], second[:, 0]), 0.0, None
    )
    overlap_height = np.clip(
        np.minimum(first[:, 3], second[:, 3]) - np.maximum(first[:, 1], second[:, 1]), 0.0, None
    )
    intersection = overlap_width * overlap_height

    union = first_area + second_area - intersection
    return np.where(union > 0.0, intersection / np.where(union > 0.0, union, 1.0), 0.0)


def _as_affine(affine: NDArray[np.float64], name: str = "affine") -> NDArray[np.float64]:
    """Validate and normalise a 2x3 affine to float64."""
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (2, 3):
        raise ValueError(f"{name} must be (2, 3), got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains a non-finite entry: {matrix.tolist()}")
    return matrix


def transform_points(
    points_2d: NDArray[np.float64],
    affine: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply a 2x3 affine to 2D points."""
    points = np.asarray(points_2d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points_2d must be (N, 2), got {points.shape}")
    matrix = _as_affine(affine)
    return points @ matrix[:, :2].T + matrix[:, 2]


def invert_affine(affine: NDArray[np.float64]) -> NDArray[np.float64]:
    """Invert a 2x3 affine transform."""
    matrix = _as_affine(affine)
    linear = matrix[:, :2]
    determinant = float(np.linalg.det(linear))
    if abs(determinant) < _MIN_AFFINE_DETERMINANT:
        raise ValueError(f"affine is singular (|det| = {abs(determinant):.3e})")

    inverse_linear = np.linalg.inv(linear)
    inverse = np.empty((2, 3), dtype=np.float64)
    inverse[:, :2] = inverse_linear
    inverse[:, 2] = -inverse_linear @ matrix[:, 2]
    return inverse


def compose_affine(
    outer: NDArray[np.float64],
    inner: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compose two 2x3 affines so that `compose(outer, inner)(p) == outer(inner(p))`."""
    first = _as_affine(inner, "inner")
    second = _as_affine(outer, "outer")
    composed = np.empty((2, 3), dtype=np.float64)
    composed[:, :2] = second[:, :2] @ first[:, :2]
    composed[:, 2] = second[:, :2] @ first[:, 2] + second[:, 2]
    return composed
