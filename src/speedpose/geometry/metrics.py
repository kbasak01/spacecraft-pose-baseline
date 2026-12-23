"""Pose error metrics of the SPEC2021 benchmark.

    E_t    = ||t_gt - t_pred||               (metres)
    E_R    = 2 * arccos(|<q_gt, q_pred>|)    (radians)
    E_pose = E_R + E_t / ||t_gt||

The hardware-in-the-loop (HIL) variants set E_t and E_R to zero below the calibration limits of
the TRON facility (Park and D'Amico 2022).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "HIL_ROTATION_THRESHOLD_DEG",
    "HIL_TRANSLATION_THRESHOLD_M_PER_M",
    "PoseErrors",
    "aggregate_errors",
    "pose_errors",
]

# Calibration limits of the TRON facility: 2.173 mm/m and 0.169 deg.
HIL_TRANSLATION_THRESHOLD_M_PER_M: float = 2.173e-3
HIL_ROTATION_THRESHOLD_DEG: float = 0.169


@dataclass(frozen=True)
class PoseErrors:
    """Per-sample pose errors; the `_hil` fields are None outside the HIL domains."""

    e_t: float
    e_t_normalised: float
    e_r: float
    e_pose: float
    e_t_hil: float | None
    e_r_hil: float | None
    e_pose_hil: float | None


# The synthetic labels are written to six decimals, so |q| is off by up to 8.7e-07.
_UNIT_NORM_ATOL = 1e-5


def _unit_quaternion(quat: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """Validate and normalise a quaternion.

    Without the normalisation, label rounding alone shows up as up to 0.106 deg of E_R.
    """
    values = np.asarray(quat, dtype=np.float64).reshape(-1)
    if values.size != 4:
        raise ValueError(f"{name} must have 4 elements, got {values.size}")
    norm = float(np.linalg.norm(values))
    if abs(norm - 1.0) > _UNIT_NORM_ATOL:
        raise ValueError(f"{name} is not unit-norm: |q| = {norm!r} (tolerance {_UNIT_NORM_ATOL})")
    return values / norm


def pose_errors(
    quat_gt: NDArray[np.float64],
    trans_gt: NDArray[np.float64],
    quat_pred: NDArray[np.float64],
    trans_pred: NDArray[np.float64],
    *,
    apply_hil_thresholds: bool,
) -> PoseErrors:
    """Compute the per-sample pose errors for one prediction."""
    q_gt = _unit_quaternion(quat_gt, "quat_gt")
    q_pred = _unit_quaternion(quat_pred, "quat_pred")

    t_gt = np.asarray(trans_gt, dtype=np.float64).reshape(-1)
    t_pred = np.asarray(trans_pred, dtype=np.float64).reshape(-1)
    if t_gt.size != 3:
        raise ValueError(f"trans_gt must have 3 elements, got {t_gt.size}")
    if t_pred.size != 3:
        raise ValueError(f"trans_pred must have 3 elements, got {t_pred.size}")

    gt_range = float(np.linalg.norm(t_gt))
    if gt_range <= 0.0:
        raise ValueError("||t_gt|| is zero, so the normalised translation error is undefined")

    e_t = float(np.linalg.norm(t_gt - t_pred))
    e_t_normalised = e_t / gt_range

    # Clamp to exactly [0, 1]: an epsilon inset would put a floor under E_R.
    dot = abs(float(np.dot(q_gt, q_pred)))
    e_r = float(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))

    e_pose = e_r + e_t_normalised

    e_t_hil: float | None = None
    e_r_hil: float | None = None
    e_pose_hil: float | None = None
    if apply_hil_thresholds:
        e_t_hil = 0.0 if e_t_normalised < HIL_TRANSLATION_THRESHOLD_M_PER_M else e_t
        e_r_hil = 0.0 if e_r < np.deg2rad(HIL_ROTATION_THRESHOLD_DEG) else e_r
        e_pose_hil = e_r_hil + e_t_hil / gt_range

    return PoseErrors(
        e_t=e_t,
        e_t_normalised=e_t_normalised,
        e_r=e_r,
        e_pose=e_pose,
        e_t_hil=e_t_hil,
        e_r_hil=e_r_hil,
        e_pose_hil=e_pose_hil,
    )


def aggregate_errors(
    errors: list[PoseErrors],
    *,
    outlier_mask: NDArray[np.bool_],
) -> dict[str, float | int]:
    """Mean, median and 95th percentile of each error, with and without outliers."""
    mask = np.asarray(outlier_mask, dtype=bool).reshape(-1)
    if mask.size != len(errors):
        raise ValueError(
            f"outlier_mask has {mask.size} entries but {len(errors)} errors were given"
        )

    summary: dict[str, float | int] = {
        "count": len(errors),
        "outlier_count": int(mask.sum()),
        "outlier_rate": float(mask.mean()) if mask.size else 0.0,
    }

    fields = ("e_t", "e_t_normalised", "e_r", "e_pose", "e_t_hil", "e_r_hil", "e_pose_hil")
    for field in fields:
        values = np.array(
            [getattr(item, field) for item in errors if getattr(item, field) is not None],
            dtype=np.float64,
        )
        if values.size != len(errors):
            if values.size == 0:
                continue  # HIL fields outside the HIL domains
            raise ValueError(f"{field} is present on only {values.size} of {len(errors)} samples")
        for label, subset in (("", values), ("_inliers", values[~mask])):
            if subset.size == 0:
                continue
            summary[f"{field}{label}_mean"] = float(np.mean(subset))
            summary[f"{field}{label}_median"] = float(np.median(subset))
            summary[f"{field}{label}_p95"] = float(np.percentile(subset, 95))

    return summary
