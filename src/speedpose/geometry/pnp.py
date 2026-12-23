"""Pose from 2D-3D correspondences with `cv2.solvePnPRansac` and `solvePnPRefineVVS`."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from speedpose.geometry.camera import CameraIntrinsics

__all__ = ["PnPResult", "solve_pnp"]

# EPnP needs at least four points.
_MIN_CORRESPONDENCES = 4

# Keypoints collapsed onto one pixel admit a solution near infinity with almost zero residual.
_MAX_PLAUSIBLE_RANGE_M = 1.0e4


@dataclass(frozen=True)
class PnPResult:
    """Outcome of one PnP solve. A failed solve has `success=False` and no pose."""

    success: bool
    rotation: NDArray[np.float64] | None
    translation: NDArray[np.float64] | None
    n_inliers: int
    reprojection_rmse: float | None
    failure_reason: str | None


def _failure(reason: str) -> PnPResult:
    """Build a failed result."""
    return PnPResult(
        success=False,
        rotation=None,
        translation=None,
        n_inliers=0,
        reprojection_rmse=None,
        failure_reason=reason,
    )


def solve_pnp(
    points_3d: NDArray[np.float64],
    points_2d: NDArray[np.float64],
    intrinsics: CameraIntrinsics,
    *,
    reprojection_threshold_px: float,
    min_inliers: int,
    iterations: int,
    confidence: float,
    apply_distortion: bool,
    weights: NDArray[np.float64] | None = None,
    refine: bool = True,
) -> PnPResult:
    """Recover the body-to-camera pose from (N, 3) body points and (N, 2) full-frame pixels.

    `weights` selects the refinement set: inliers with weight 0 are left out of it.
    """
    object_points = np.asarray(points_3d, dtype=np.float64)
    image_points = np.asarray(points_2d, dtype=np.float64)

    if object_points.ndim != 2 or object_points.shape[1] != 3:
        raise ValueError(f"points_3d must be (N, 3), got {object_points.shape}")
    if image_points.ndim != 2 or image_points.shape[1] != 2:
        raise ValueError(f"points_2d must be (N, 2), got {image_points.shape}")
    if object_points.shape[0] != image_points.shape[0]:
        raise ValueError(
            f"correspondence count mismatch: {object_points.shape[0]} 3D points vs "
            f"{image_points.shape[0]} 2D points"
        )
    if reprojection_threshold_px <= 0.0:
        raise ValueError(
            f"reprojection_threshold_px must be positive, got {reprojection_threshold_px}"
        )
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    if min_inliers < _MIN_CORRESPONDENCES:
        raise ValueError(
            f"min_inliers must be at least {_MIN_CORRESPONDENCES} for a PnP solution to exist, "
            f"got {min_inliers}"
        )
    if apply_distortion and intrinsics.distortion is None:
        raise ValueError(
            "apply_distortion=True but the parsed intrinsics declare no distortion coefficients"
        )

    finite = np.isfinite(image_points).all(axis=1) & np.isfinite(object_points).all(axis=1)
    if weights is not None:
        weight_values = np.asarray(weights, dtype=np.float64).reshape(-1)
        if weight_values.size != object_points.shape[0]:
            raise ValueError(
                f"weights must have {object_points.shape[0]} elements, got {weight_values.size}"
            )
        if not np.isfinite(weight_values).all() or (weight_values < 0.0).any():
            raise ValueError("weights must be finite and non-negative")
    else:
        weight_values = None

    usable = np.flatnonzero(finite)
    if usable.size < _MIN_CORRESPONDENCES:
        return _failure(
            f"only {usable.size} finite correspondences, need at least {_MIN_CORRESPONDENCES}"
        )
    if usable.size < min_inliers:
        return _failure(
            f"only {usable.size} finite correspondences, below min_inliers={min_inliers}"
        )

    camera_matrix = intrinsics.matrix
    dist_coeffs = (
        np.asarray(intrinsics.distortion, dtype=np.float64).reshape(-1, 1)
        if apply_distortion
        else np.zeros((5, 1), dtype=np.float64)
    )

    try:
        found, rvec, tvec, inlier_indices = cv2.solvePnPRansac(
            object_points[usable].reshape(-1, 1, 3),
            image_points[usable].reshape(-1, 1, 2),
            camera_matrix,
            dist_coeffs,
            iterationsCount=iterations,
            reprojectionError=float(reprojection_threshold_px),
            confidence=float(confidence),
            flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error as exc:
        return _failure(f"cv2.solvePnPRansac raised: {exc}")

    if not found or rvec is None or tvec is None:
        return _failure("cv2.solvePnPRansac found no solution")

    inliers = (
        usable
        if inlier_indices is None
        else usable[np.asarray(inlier_indices, dtype=np.int64).reshape(-1)]
    )
    if inliers.size < min_inliers:
        return _failure(f"{inliers.size} RANSAC inliers, below min_inliers={min_inliers}")

    refine_set = inliers
    if weight_values is not None:
        confident = weight_values[inliers] > 0.0
        if confident.sum() >= max(min_inliers, _MIN_CORRESPONDENCES):
            refine_set = inliers[confident]

    if refine and refine_set.size >= _MIN_CORRESPONDENCES:
        try:
            rvec, tvec = cv2.solvePnPRefineVVS(
                object_points[refine_set].reshape(-1, 1, 3),
                image_points[refine_set].reshape(-1, 1, 2),
                camera_matrix,
                dist_coeffs,
                rvec,
                tvec,
            )
        except cv2.error as exc:
            return _failure(f"cv2.solvePnPRefineVVS raised: {exc}")

    rotation, _ = cv2.Rodrigues(rvec)
    translation = np.asarray(tvec, dtype=np.float64).reshape(3)

    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        return _failure("PnP returned a non-finite pose")
    if translation[2] <= 0.0:
        return _failure(f"PnP placed the object behind the camera (t_z = {translation[2]:.4f} m)")

    distance = float(np.linalg.norm(translation))
    if distance > _MAX_PLAUSIBLE_RANGE_M:
        return _failure(
            f"PnP returned a degenerate pose at {distance:.3e} m, beyond the "
            f"{_MAX_PLAUSIBLE_RANGE_M:.0e} m plausibility bound; the correspondences are "
            f"almost certainly collapsed"
        )

    projected, _ = cv2.projectPoints(
        object_points[inliers].reshape(-1, 1, 3), rvec, tvec, camera_matrix, dist_coeffs
    )
    residuals = projected.reshape(-1, 2) - image_points[inliers]
    rmse = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))

    return PnPResult(
        success=True,
        rotation=np.ascontiguousarray(rotation, dtype=np.float64),
        translation=translation,
        n_inliers=int(inliers.size),
        reprojection_rmse=rmse,
        failure_reason=None,
    )
