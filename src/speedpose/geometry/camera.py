"""Camera intrinsics, parsed from the dataset's `camera.json`."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = ["CameraIntrinsics", "load_camera"]

# Tolerances for comparing `cameraMatrix` with the metric form of the same camera.
_CONSISTENCY_RTOL = 1e-6
_CONSISTENCY_ATOL = 1e-9
_SKEW_ATOL = 1e-12


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics in pixels; `distortion` is in OpenCV order (k1, k2, p1, p2, k3)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    distortion: NDArray[np.float64] | None = None

    @property
    def matrix(self) -> NDArray[np.float64]:
        """The 3x3 intrinsic matrix K."""
        k = np.eye(3, dtype=np.float64)
        k[0, 0] = self.fx
        k[1, 1] = self.fy
        k[0, 2] = self.cx
        k[1, 2] = self.cy
        return k


def _require(data: dict[str, object], key: str, source: Path) -> object:
    """Fetch a required key or raise."""
    if key not in data:
        raise ValueError(f"{source}: required field {key!r} is missing")
    return data[key]


def _finite_float(value: object, key: str, source: Path) -> float:
    """Coerce a JSON value to a finite float or raise."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{source}: field {key!r} is not a number: {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{source}: field {key!r} is not finite: {out!r}")
    return out


def _positive_int(value: object, key: str, source: Path) -> int:
    """Coerce a JSON value to a positive integer pixel count or raise."""
    number = _finite_float(value, key, source)
    if number <= 0 or number != int(number):
        raise ValueError(f"{source}: field {key!r} must be a positive whole number, got {value!r}")
    return int(number)


def _parse_camera_matrix(value: object, source: Path) -> NDArray[np.float64]:
    """Validate `cameraMatrix` and return it as a 3x3 float64 array."""
    try:
        k = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: 'cameraMatrix' is not a numeric 3x3 array: {value!r}") from exc

    if k.shape != (3, 3):
        raise ValueError(f"{source}: 'cameraMatrix' must be 3x3, got shape {k.shape}")
    if not np.isfinite(k).all():
        raise ValueError(f"{source}: 'cameraMatrix' contains non-finite entries: {k.tolist()}")
    if abs(k[0, 1]) > _SKEW_ATOL or abs(k[1, 0]) > _SKEW_ATOL:
        raise ValueError(
            f"{source}: 'cameraMatrix' has non-zero skew, which this pinhole model does not "
            f"support: {k.tolist()}"
        )
    if not np.allclose(k[2], np.array([0.0, 0.0, 1.0]), rtol=0.0, atol=_CONSISTENCY_ATOL):
        raise ValueError(
            f"{source}: 'cameraMatrix' bottom row must be [0, 0, 1], got {k[2].tolist()}"
        )
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError(f"{source}: 'cameraMatrix' focal lengths must be positive: {k.tolist()}")
    return k


def _cross_check_metric_form(data: dict[str, object], k: NDArray[np.float64], source: Path) -> None:
    """Check that focal length / pixel pitch (metres) reproduces `cameraMatrix` (pixels)."""
    focal_pairs = (("fx", "ppx", k[0, 0]), ("fy", "ppy", k[1, 1]))
    for focal_key, pitch_key, from_matrix in focal_pairs:
        if focal_key not in data or pitch_key not in data:
            continue
        focal_m = _finite_float(data[focal_key], focal_key, source)
        pitch_m = _finite_float(data[pitch_key], pitch_key, source)
        if pitch_m <= 0:
            raise ValueError(f"{source}: pixel pitch {pitch_key!r} must be positive, got {pitch_m}")
        derived = focal_m / pitch_m
        if not math.isclose(
            derived, from_matrix, rel_tol=_CONSISTENCY_RTOL, abs_tol=_CONSISTENCY_ATOL
        ):
            raise ValueError(
                f"{source}: inconsistent intrinsics -- {focal_key}/{pitch_key} gives "
                f"{derived!r} px but 'cameraMatrix' says {from_matrix!r}"
            )

    centre_pairs = (("ccx", k[0, 2]), ("ccy", k[1, 2]))
    for centre_key, from_matrix in centre_pairs:
        if centre_key not in data:
            continue
        declared = _finite_float(data[centre_key], centre_key, source)
        if not math.isclose(
            declared, from_matrix, rel_tol=_CONSISTENCY_RTOL, abs_tol=_CONSISTENCY_ATOL
        ):
            raise ValueError(
                f"{source}: inconsistent intrinsics -- {centre_key} is {declared!r} px but "
                f"'cameraMatrix' says {from_matrix!r}"
            )


def _parse_distortion(value: object, source: Path) -> NDArray[np.float64]:
    """Validate `distCoeffs` and return it as a read-only 1-D float64 array."""
    try:
        coefficients = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: 'distCoeffs' is not a numeric array: {value!r}") from exc

    if coefficients.size == 0:
        raise ValueError(f"{source}: 'distCoeffs' is present but empty")
    if not np.isfinite(coefficients).all():
        raise ValueError(
            f"{source}: 'distCoeffs' contains non-finite entries: {coefficients.tolist()}"
        )
    coefficients.setflags(write=False)
    return coefficients


def load_camera(path: str | Path) -> CameraIntrinsics:
    """Parse a SPEED+ `camera.json` file into a `CameraIntrinsics`."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"camera intrinsics file not found: {source}")

    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{source}: expected a JSON object, got {type(data).__name__}")

    k = _parse_camera_matrix(_require(data, "cameraMatrix", source), source)
    _cross_check_metric_form(data, k, source)

    distortion = None
    if "distCoeffs" in data:
        distortion = _parse_distortion(data["distCoeffs"], source)

    return CameraIntrinsics(
        fx=float(k[0, 0]),
        fy=float(k[1, 1]),
        cx=float(k[0, 2]),
        cy=float(k[1, 2]),
        width=_positive_int(_require(data, "Nu", source), "Nu", source),
        height=_positive_int(_require(data, "Nv", source), "Nv", source),
        distortion=distortion,
    )
