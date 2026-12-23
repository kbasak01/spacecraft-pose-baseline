"""From predicted keypoints to poses and pose errors, shared by validation and evaluation."""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from speedpose.geometry.camera import CameraIntrinsics
from speedpose.geometry.conventions import PoseConvention, rotation_matrix_to_quat
from speedpose.geometry.metrics import PoseErrors, pose_errors
from speedpose.geometry.pnp import PnPResult, solve_pnp
from speedpose.geometry.projection import invert_affine, transform_points

__all__ = [
    "PoseEstimate",
    "estimates_from_poses",
    "selection_score",
    "solve_batch",
    "solve_many",
    "solve_single",
]


@dataclass(frozen=True)
class PoseEstimate:
    """One sample's pose and its errors.

    A failed solve has `errors=None` and counts as an outlier. `n_inliers` is None for the direct
    regression head, which runs no RANSAC.
    """

    filename: str
    success: bool
    n_inliers: int | None
    reprojection_rmse: float | None
    errors: PoseErrors | None
    is_outlier: bool
    failure_reason: str | None
    quaternion: NDArray[np.float64] | None = None
    translation: NDArray[np.float64] | None = None


def selection_score(estimates: list[PoseEstimate], *, translation_limit: float) -> float:
    """Capped mean E_pose over all samples; used for tables and checkpoint selection.

    The normalised translation error is capped at `translation_limit`, and a sample without a pose
    scores `pi + translation_limit`. Failures therefore cannot improve the score.
    """
    if not estimates:
        return math.inf
    worst = math.pi + translation_limit
    total = 0.0
    for estimate in estimates:
        if estimate.errors is None:
            total += worst
        else:
            total += estimate.errors.e_r + min(estimate.errors.e_t_normalised, translation_limit)
    return total / len(estimates)


def solve_single(
    *,
    coords: NDArray[np.float64],
    confidence: NDArray[np.float64],
    affine: NDArray[np.float64],
    wireframe: NDArray[np.float64],
    intrinsics: CameraIntrinsics,
    convention: PoseConvention,
    config: dict[str, Any],
) -> PnPResult:
    """Solve PnP for one sample's keypoints, given in crop pixels.

    The keypoints are mapped back to the full frame first, because the RANSAC threshold is in
    full-frame pixels. Keypoints below `pnp.confidence_min` are left out of the refinement.
    """
    pnp_config = config["pnp"]

    full_frame = transform_points(coords, invert_affine(affine))

    weights: NDArray[np.float64] | None = None
    if bool(pnp_config["use_keypoint_confidence"]):
        confidence_min = float(pnp_config["confidence_min"])
        weights = np.where(confidence >= confidence_min, confidence, 0.0)

    return solve_pnp(
        wireframe,
        full_frame,
        intrinsics,
        reprojection_threshold_px=float(pnp_config["reprojection_threshold_px"]),
        min_inliers=int(pnp_config["min_inliers"]),
        iterations=int(pnp_config["iterations"]),
        confidence=float(pnp_config["confidence"]),
        apply_distortion=convention.apply_distortion,
        weights=weights,
        refine=bool(pnp_config["refine"]),
    )


def solve_batch(
    *,
    coords: NDArray[np.float64],
    confidence: NDArray[np.float64],
    affines: NDArray[np.float64],
    quaternions: NDArray[np.float64],
    translations: NDArray[np.float64],
    filenames: list[str],
    wireframe: NDArray[np.float64],
    intrinsics: CameraIntrinsics,
    convention: PoseConvention,
    config: dict[str, Any],
    apply_hil_thresholds: bool,
    rng_seed: int | None = None,
) -> list[PoseEstimate]:
    """Solve PnP for a batch of predicted keypoints and score them against ground truth."""
    if rng_seed is not None:
        cv2.setRNGSeed(int(rng_seed))

    translation_limit = float(config["outliers"]["normalised_translation_limit"])
    min_inliers = int(config["pnp"]["min_inliers"])

    estimates: list[PoseEstimate] = []
    for index, filename in enumerate(filenames):
        result = solve_single(
            coords=coords[index],
            confidence=confidence[index],
            affine=affines[index],
            wireframe=wireframe,
            intrinsics=intrinsics,
            convention=convention,
            config=config,
        )

        if not result.success or result.rotation is None or result.translation is None:
            estimates.append(
                PoseEstimate(
                    filename=filename,
                    success=False,
                    n_inliers=result.n_inliers,
                    reprojection_rmse=result.reprojection_rmse,
                    errors=None,
                    is_outlier=True,
                    failure_reason=result.failure_reason,
                )
            )
            continue

        predicted_quaternion = rotation_matrix_to_quat(result.rotation, convention)
        errors = pose_errors(
            quaternions[index],
            translations[index],
            predicted_quaternion,
            result.translation,
            apply_hil_thresholds=apply_hil_thresholds,
        )
        is_outlier = result.n_inliers < min_inliers or errors.e_t_normalised > translation_limit
        estimates.append(
            PoseEstimate(
                filename=filename,
                success=True,
                n_inliers=result.n_inliers,
                reprojection_rmse=result.reprojection_rmse,
                errors=errors,
                is_outlier=is_outlier,
                failure_reason=None,
                quaternion=predicted_quaternion,
                translation=np.asarray(result.translation, dtype=np.float64),
            )
        )

    return estimates


def estimates_from_poses(
    *,
    quaternions_pred: NDArray[np.float64],
    translations_pred: NDArray[np.float64],
    quaternions_gt: NDArray[np.float64],
    translations_gt: NDArray[np.float64],
    filenames: list[str],
    config: dict[str, Any],
    apply_hil_thresholds: bool,
) -> list[PoseEstimate]:
    """Score the poses of the direct regression head, which always outputs a pose."""
    translation_limit = float(config["outliers"]["normalised_translation_limit"])

    estimates: list[PoseEstimate] = []
    for index, filename in enumerate(filenames):
        errors = pose_errors(
            quaternions_gt[index],
            translations_gt[index],
            quaternions_pred[index],
            translations_pred[index],
            apply_hil_thresholds=apply_hil_thresholds,
        )
        estimates.append(
            PoseEstimate(
                filename=filename,
                success=True,
                n_inliers=None,
                reprojection_rmse=None,
                errors=errors,
                is_outlier=errors.e_t_normalised > translation_limit,
                failure_reason=None,
                quaternion=np.asarray(quaternions_pred[index], dtype=np.float64),
                translation=np.asarray(translations_pred[index], dtype=np.float64),
            )
        )
    return estimates


def _solve_chunk(payload: dict[str, Any]) -> list[PoseEstimate]:
    """Run `solve_batch` on one chunk inside a worker process."""
    cv2.setNumThreads(0)
    return solve_batch(**payload)


def solve_many(
    *,
    coords: NDArray[np.float64],
    confidence: NDArray[np.float64],
    affines: NDArray[np.float64],
    quaternions: NDArray[np.float64],
    translations: NDArray[np.float64],
    filenames: list[str],
    wireframe: NDArray[np.float64],
    intrinsics: CameraIntrinsics,
    convention: PoseConvention,
    config: dict[str, Any],
    apply_hil_thresholds: bool,
    workers: int,
    rng_seed: int,
) -> list[PoseEstimate]:
    """Solve a whole evaluation pass, in parallel for 256 samples or more.

    Each chunk seeds OpenCV's RNG with `rng_seed` plus its index, so the result depends on the
    number of workers but not on scheduling.
    """
    total = len(filenames)
    shared = {
        "wireframe": wireframe,
        "intrinsics": intrinsics,
        "convention": convention,
        "config": config,
        "apply_hil_thresholds": apply_hil_thresholds,
    }
    if total == 0:
        return []

    effective = min(max(workers, 1), os.cpu_count() or 1)
    if effective <= 1 or total < 256:
        return solve_batch(
            coords=coords,
            confidence=confidence,
            affines=affines,
            quaternions=quaternions,
            translations=translations,
            filenames=filenames,
            rng_seed=rng_seed,
            **shared,
        )

    bounds = np.linspace(0, total, effective + 1).astype(int)
    payloads = [
        {
            "coords": coords[start:stop],
            "confidence": confidence[start:stop],
            "affines": affines[start:stop],
            "quaternions": quaternions[start:stop],
            "translations": translations[start:stop],
            "filenames": filenames[start:stop],
            "rng_seed": rng_seed + index,
            **shared,
        }
        for index, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:], strict=True))
        if stop > start
    ]

    estimates: list[PoseEstimate] = []
    with ProcessPoolExecutor(max_workers=effective) as pool:
        for chunk in pool.map(_solve_chunk, payloads):
            estimates.extend(chunk)
    return estimates
