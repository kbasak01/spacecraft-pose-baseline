"""Conversion between SPEED+ label quaternions and rotation matrices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

__all__ = [
    "QUATERNION_ORDERS",
    "PoseConvention",
    "load_convention",
    "quat_to_rotation_matrix",
    "rotation_matrix_to_quat",
]

QUATERNION_ORDERS: tuple[str, ...] = ("scalar_first", "scalar_last")

# The synthetic labels are written to six decimals, so |q| is off by up to 8.7e-07.
_UNIT_NORM_ATOL = 1e-5


@dataclass(frozen=True)
class PoseConvention:
    """How a SPEED+ label quaternion maps to a camera-from-body rotation.

    `quaternion_order` is "scalar_first" (w, x, y, z) or "scalar_last" (x, y, z, w).
    `apply_distortion` says whether the images include the lens distortion of `camera.json`.
    """

    quaternion_order: str
    transpose_rotation: bool
    apply_distortion: bool
    resolved_by: str

    @property
    def name(self) -> str:
        """A short label for tables and figures."""
        rotation = "R^T" if self.transpose_rotation else "R"
        camera = "distorted" if self.apply_distortion else "pinhole"
        return f"{self.quaternion_order}/{rotation}/{camera}"


def load_convention(path: str | Path) -> PoseConvention:
    """Load the pose convention."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"pose convention not found: {source}")

    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{source}: expected a YAML mapping, got {type(data).__name__}")

    required = ("quaternion_order", "transpose_rotation", "apply_distortion", "resolved_by")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{source}: missing required field(s) {missing}")

    order = data["quaternion_order"]
    if order not in QUATERNION_ORDERS:
        raise ValueError(
            f"{source}: quaternion_order must be one of {list(QUATERNION_ORDERS)}, got {order!r}"
        )
    for flag in ("transpose_rotation", "apply_distortion"):
        if not isinstance(data[flag], bool):
            raise ValueError(f"{source}: {flag} must be a boolean, got {data[flag]!r}")

    return PoseConvention(
        quaternion_order=order,
        transpose_rotation=bool(data["transpose_rotation"]),
        apply_distortion=bool(data["apply_distortion"]),
        resolved_by=str(data["resolved_by"]),
    )


def _as_wxyz(quat: NDArray[np.float64], quaternion_order: str) -> NDArray[np.float64]:
    """Reorder a label quaternion into the internal (w, x, y, z) layout."""
    if quaternion_order not in QUATERNION_ORDERS:
        raise ValueError(
            f"quaternion_order must be one of {list(QUATERNION_ORDERS)}, got {quaternion_order!r}"
        )

    values = np.asarray(quat, dtype=np.float64).reshape(-1)
    if values.size != 4:
        raise ValueError(f"quaternion must have 4 elements, got {values.size}")

    norm = float(np.linalg.norm(values))
    if abs(norm - 1.0) > _UNIT_NORM_ATOL:
        raise ValueError(f"quaternion is not unit-norm: |q| = {norm!r}")
    values = values / norm

    if quaternion_order == "scalar_first":
        return values
    return np.roll(values, 1)


def quat_to_rotation_matrix(
    quat: NDArray[np.float64],
    convention: PoseConvention,
) -> NDArray[np.float64]:
    """Convert a label quaternion to a rotation matrix under a given convention."""
    w, x, y, z = _as_wxyz(quat, convention.quaternion_order)

    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )

    if convention.transpose_rotation:
        return np.ascontiguousarray(rotation.T)
    return rotation


def rotation_matrix_to_quat(
    rotation: NDArray[np.float64],
    convention: PoseConvention,
) -> NDArray[np.float64]:
    """Inverse of `quat_to_rotation_matrix`, returned with a non-negative scalar part."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"rotation must be (3, 3), got {matrix.shape}")
    if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6):
        raise ValueError(f"rotation is not orthonormal:\n{matrix}")
    determinant = float(np.linalg.det(matrix))
    if abs(determinant - 1.0) > 1e-6:
        raise ValueError(f"rotation has determinant {determinant!r}, expected +1 (no reflections)")

    if convention.transpose_rotation:
        matrix = matrix.T

    # Shepperd's method: take the branch with the largest denominator.
    trace = matrix.trace()
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        w = (matrix[2, 1] - matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        w = (matrix[0, 2] - matrix[2, 0]) / scale
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        w = (matrix[1, 0] - matrix[0, 1]) / scale
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale

    wxyz = np.array([w, x, y, z], dtype=np.float64)
    wxyz /= np.linalg.norm(wxyz)
    if wxyz[0] < 0.0:
        wxyz = -wxyz

    if convention.quaternion_order == "scalar_first":
        return wxyz
    return np.roll(wxyz, -1)
