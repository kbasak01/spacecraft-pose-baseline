"""Evaluation of one checkpoint on one domain.

The results go to `results/{run}/{domain}[_{crop_source}].json`, with per-sample errors and
predictions in a `_samples.npz` file beside it. The PnP settings and the outlier rule are the same for
all models and domains.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset, Subset

from speedpose.config import resolve_path
from speedpose.data.crop_cache import MIN_TIGHT_EXTENT_PX
from speedpose.data.datasets import SpeedPlusCrop, worker_init_fn
from speedpose.data.speedplus import Domain, load_split
from speedpose.data.transforms import build_eval_pipeline
from speedpose.engine.pose import (
    PoseEstimate,
    estimates_from_poses,
    selection_score,
    solve_many,
)
from speedpose.engine.train import REPO_ROOT, build_model, summarise_boxes
from speedpose.geometry.camera import load_camera
from speedpose.geometry.conventions import load_convention
from speedpose.geometry.metrics import aggregate_errors
from speedpose.geometry.projection import (
    bbox_from_points,
    box_iou,
    invert_affine,
    load_wireframe,
    transform_points,
)
from speedpose.pipeline import CropGeometry, PosePipeline, crop_from_tight_box

__all__ = ["CropSource", "evaluate_detector", "evaluate_domain", "samples_path"]

# Where the crop box comes from:
#   gt_crop           ground-truth box, crops from the cache
#   pipeline_gt_crop  ground-truth box, crops cut from the full frame by `speedpose.pipeline`
#   predicted_crop    the detector's box, through the same pipeline (end to end)
CropSource = Literal["gt_crop", "pipeline_gt_crop", "predicted_crop"]

_PIPELINE_SOURCES = ("pipeline_gt_crop", "predicted_crop")

_SAMPLE_META_KEYS = (
    "run",
    "domain",
    "split",
    "crop_source",
    "head",
    "checkpoint",
    "hil_thresholds_applied",
)


def _summarise(estimates: list[PoseEstimate], *, translation_limit: float) -> dict[str, Any]:
    """Aggregate per-sample estimates into one results row.

    Rates are over all samples. `e_pose_mean` covers solved samples only, so compare models with
    `e_pose_capped_mean`, which charges a failure `pi + limit`.
    """
    scored = [item for item in estimates if item.errors is not None]
    summary = aggregate_errors(
        [item.errors for item in scored],
        outlier_mask=np.array([item.is_outlier for item in scored], dtype=bool),
    )
    total = max(len(estimates), 1)
    summary["count"] = len(estimates)
    summary["solved_count"] = len(scored)
    summary["solved_rate"] = len(scored) / total
    summary["pnp_failures"] = sum(1 for item in estimates if not item.success)
    summary["outlier_count"] = sum(1 for item in estimates if item.is_outlier)
    summary["outlier_rate"] = sum(1 for item in estimates if item.is_outlier) / total
    summary["e_pose_capped_mean"] = selection_score(estimates, translation_limit=translation_limit)
    return summary


def samples_path(output_path: str | Path) -> Path:
    """The per-sample file that belongs to a results JSON."""
    destination = Path(output_path)
    return destination.with_name(f"{destination.stem}_samples.npz")


def _write_samples(
    output_path: str | Path,
    estimates: list[PoseEstimate],
    *,
    meta: dict[str, Any],
    range_m: NDArray[np.float64],
    extra: dict[str, NDArray[np.float64]],
) -> Path:
    """Write the per-sample file. `n_inliers` is -1 where no RANSAC was run."""
    count = len(estimates)
    columns: dict[str, NDArray[Any]] = {
        "filename": np.array([item.filename for item in estimates], dtype=np.str_),
        "success": np.array([item.success for item in estimates], dtype=bool),
        "is_outlier": np.array([item.is_outlier for item in estimates], dtype=bool),
        "n_inliers": np.array(
            [-1 if item.n_inliers is None else item.n_inliers for item in estimates], dtype=np.int32
        ),
        "failure_reason": np.array(
            [item.failure_reason or "" for item in estimates], dtype=np.str_
        ),
        "range_m": np.asarray(range_m, dtype=np.float32),
        "reprojection_rmse": np.array(
            [
                np.nan if item.reprojection_rmse is None else item.reprojection_rmse
                for item in estimates
            ],
            dtype=np.float32,
        ),
    }

    for field in ("e_t", "e_t_normalised", "e_r", "e_pose", "e_t_hil", "e_r_hil", "e_pose_hil"):
        values = [
            np.nan if item.errors is None else getattr(item.errors, field) for item in estimates
        ]
        if all(value is None for value in values):  # HIL errors outside the HIL domains
            continue
        columns[field] = np.array(
            [np.nan if value is None else value for value in values], dtype=np.float32
        )

    quaternion = np.full((count, 4), np.nan, dtype=np.float32)
    translation = np.full((count, 3), np.nan, dtype=np.float32)
    for index, item in enumerate(estimates):
        if item.quaternion is not None:
            quaternion[index] = item.quaternion
        if item.translation is not None:
            translation[index] = item.translation
    columns["q_pred"] = quaternion
    columns["t_pred"] = translation

    for key, value in extra.items():
        array = np.asarray(value, dtype=np.float32)
        if array.shape[0] != count:
            raise ValueError(
                f"per-sample column {key!r} has {array.shape[0]} rows, expected {count}"
            )
        columns[key] = array

    columns["meta"] = np.array(json.dumps(meta), dtype=np.str_)
    destination = samples_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **columns)
    return destination


def evaluate_domain(
    *,
    checkpoint: str | Path,
    config: dict[str, Any],
    domain: Domain,
    crop_source: CropSource,
    output_path: str | Path,
    detector_checkpoint: str | Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate one checkpoint on one domain and write the results JSON."""
    split = "validation" if domain == config["dataset"]["val_domain"] else "test"
    is_direct = config["model"]["name"] == "direct_pose"
    if is_direct and crop_source in _PIPELINE_SOURCES:
        raise ValueError(
            f"crop_source {crop_source!r} runs the keypoint pipeline; the direct regression head "
            "is evaluated on gt_crop only"
        )

    if crop_source in _PIPELINE_SOURCES:
        return _evaluate_through_pipeline(
            checkpoint=checkpoint,
            detector_checkpoint=detector_checkpoint,
            config=config,
            domain=domain,
            split=split,
            crop_source=crop_source,
            output_path=output_path,
            limit=limit,
        )
    if detector_checkpoint is not None:
        raise ValueError(f"crop_source {crop_source!r} does not use a detector checkpoint")

    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)

    model = build_model(config, pretrained=False).to(device)
    model.load_state_dict(state["ema"]["shadow"])
    model.eval()

    dataset_root = resolve_path(config, "dataset_root", repo_root=REPO_ROOT)
    cache_root = resolve_path(config, "crop_cache", repo_root=REPO_ROOT)
    labels_root = resolve_path(config, "keypoint_labels", repo_root=REPO_ROOT)

    dataset = SpeedPlusCrop(
        cache_root / f"{domain}_{split}",
        dataset_root,
        domain,
        split,
        heatmap_size=config["model"]["heatmap_size"],
        heatmap_sigma=config["loss"]["heatmap_sigma"],
        augmentation="a0",
        crop_size=config["crop"]["size"],
        margin_eval=config["crop"]["margin_eval"],
        labels_path=labels_root / f"{domain}_{split}.npz",
        seed=config["runtime"]["seed"],
    )
    loader = torch.utils.data.DataLoader(
        dataset if limit is None else Subset(dataset, range(min(limit, len(dataset)))),
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["runtime"]["num_workers"],
        pin_memory=bool(config["runtime"]["pin_memory"]) and device.type == "cuda",
        worker_init_fn=worker_init_fn,
    )

    geometry = {
        "wireframe": load_wireframe(resolve_path(config, "wireframe", repo_root=REPO_ROOT)),
        "intrinsics": load_camera(resolve_path(config, "camera_json", repo_root=REPO_ROOT)),
        "convention": load_convention(resolve_path(config, "pose_convention", repo_root=REPO_ROOT)),
    }
    is_hil = domain in config["dataset"]["test_domains"]

    amp_dtype = torch.bfloat16 if config["runtime"]["amp_dtype"] == "bfloat16" else torch.float16
    pixel_errors: list[np.ndarray] = []
    per_keypoint_sum = np.zeros(config["dataset"]["num_keypoints"])
    per_keypoint_count = np.zeros(config["dataset"]["num_keypoints"])
    pending: dict[str, list[np.ndarray]] = {
        "coords": [],
        "confidence": [],
        "affines": [],
        "quaternions": [],
        "translations": [],
        "quaternions_pred": [],
        "translations_pred": [],
    }
    filenames: list[str] = []
    sample_confidence: list[np.ndarray] = []
    sample_pixel_error: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
            ):
                outputs = model(images)

            if is_direct:
                quaternion, translation = (item.float().cpu() for item in outputs)
                pending["quaternions_pred"].append(quaternion.double().numpy())
                pending["translations_pred"].append(translation.double().numpy())
                pending["quaternions"].append(batch["quaternion"].numpy())
                pending["translations"].append(batch["translation"].numpy())
                filenames.extend(batch["filename"])
                continue

            coords, confidence, _ = outputs
            coords, confidence = coords.float().cpu(), confidence.float().cpu()

            mask = batch["mask"]
            distance = (coords - batch["keypoints"]).pow(2).sum(dim=-1).sqrt()
            pixel_errors.append(distance[mask].numpy())
            per_keypoint_sum += (distance * mask).sum(dim=0).numpy()
            per_keypoint_count += mask.sum(dim=0).numpy()
            sample_confidence.append(confidence.mean(dim=1).numpy())
            counted = mask.sum(dim=1).clamp_min(1)
            sample_pixel_error.append(((distance * mask).sum(dim=1) / counted).numpy())

            pending["coords"].append(coords.double().numpy())
            pending["confidence"].append(confidence.double().numpy())
            pending["affines"].append(batch["affine"].numpy())
            pending["quaternions"].append(batch["quaternion"].numpy())
            pending["translations"].append(batch["translation"].numpy())
            filenames.extend(batch["filename"])

    stacked = {key: np.concatenate(value) for key, value in pending.items() if value}
    if is_direct:
        estimates: list[PoseEstimate] = estimates_from_poses(
            quaternions_pred=stacked["quaternions_pred"],
            translations_pred=stacked["translations_pred"],
            quaternions_gt=stacked["quaternions"],
            translations_gt=stacked["translations"],
            filenames=filenames,
            config=config,
            apply_hil_thresholds=is_hil,
        )
    else:
        estimates = solve_many(
            coords=stacked["coords"],
            confidence=stacked["confidence"],
            affines=stacked["affines"],
            quaternions=stacked["quaternions"],
            translations=stacked["translations"],
            filenames=filenames,
            wireframe=geometry["wireframe"],
            intrinsics=geometry["intrinsics"],
            convention=geometry["convention"],
            config=config,
            apply_hil_thresholds=is_hil,
            workers=int(config["runtime"]["num_workers"]),
            rng_seed=int(config["runtime"]["seed"]),
        )

    all_pixel = np.concatenate(pixel_errors) if pixel_errors else np.zeros(0)
    results: dict[str, Any] = {
        "run": config["run_name"],
        "domain": domain,
        "split": split,
        "crop_source": crop_source,
        "head": "direct_regression" if is_direct else "keypoint_pnp",
        "checkpoint": str(checkpoint),
        "hil_thresholds_applied": is_hil,
        "pnp": None if is_direct else dict(config["pnp"]),
        "outliers": dict(config["outliers"]),
        "pixel_error_space": None if is_direct else "crop",
        "pixel_error_mean": float(all_pixel.mean()) if all_pixel.size else None,
        "pixel_error_median": float(np.median(all_pixel)) if all_pixel.size else None,
        "pixel_error_p95": float(np.percentile(all_pixel, 95)) if all_pixel.size else None,
        "per_keypoint_pixel_error": (
            None if is_direct else (per_keypoint_sum / np.maximum(per_keypoint_count, 1.0)).tolist()
        ),
        **_summarise(
            estimates, translation_limit=config["outliers"]["normalised_translation_limit"]
        ),
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    extra: dict[str, NDArray[np.float64]] = {}
    if sample_confidence:
        extra["confidence_mean"] = np.concatenate(sample_confidence)
        extra["pixel_error_mean"] = np.concatenate(sample_pixel_error)
    _write_samples(
        destination,
        estimates,
        meta={key: results[key] for key in _SAMPLE_META_KEYS},
        range_m=np.linalg.norm(stacked["translations"], axis=1),
        extra=extra,
    )
    return results


class _BoxCropDataset(Dataset):
    """Full frames, each cropped in the worker with a given box."""

    def __init__(
        self,
        *,
        image_paths: list[str],
        boxes: NDArray[np.float64],
        filenames: list[str],
        quaternions: NDArray[np.float64],
        translations: NDArray[np.float64],
        keypoints: NDArray[np.float64],
        visible: NDArray[np.bool_],
        geometry: CropGeometry,
        seed: int,
    ) -> None:
        self.image_paths = image_paths
        self.boxes = boxes
        self.filenames = filenames
        self.quaternions = quaternions
        self.translations = translations
        self.keypoints = keypoints
        self.visible = visible
        self.geometry = geometry
        self.seed = seed
        self._pipeline: Any | None = None

    def __len__(self) -> int:
        return len(self.image_paths)

    def _normalise(self) -> Any:
        """This process's preprocessing pipeline, built on first use."""
        if self._pipeline is None:
            self._pipeline = build_eval_pipeline(self.geometry.crop_size, seed=self.seed)
        return self._pipeline

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.image_paths[index]
        frame = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise FileNotFoundError(f"could not read source image: {path}")

        try:
            crop, affine = crop_from_tight_box(frame, self.boxes[index], self.geometry)
            croppable = True
        except ValueError:  # degenerate box, counted as a failure later
            crop = np.zeros((self.geometry.crop_size, self.geometry.crop_size), dtype=np.uint8)
            affine = np.eye(2, 3, dtype=np.float64)
            croppable = False

        return {
            "image": self._normalise()(image=crop[:, :, None], keypoints=[])["image"],
            "affine": torch.from_numpy(affine),
            "quaternion": torch.from_numpy(self.quaternions[index].copy()),
            "translation": torch.from_numpy(self.translations[index].copy()),
            "keypoints": torch.from_numpy(self.keypoints[index].copy()),
            "visible": torch.from_numpy(self.visible[index].copy()),
            "croppable": croppable,
            "filename": self.filenames[index],
        }


def _load_labels(
    config: dict[str, Any], domain: Domain, split: str, *, limit: int | None = None
) -> dict[str, NDArray[Any]]:
    """Load one split's keypoint labels and poses, for the same rows as the crop cache serves."""
    dataset_root = resolve_path(config, "dataset_root", repo_root=REPO_ROOT)
    labels_root = resolve_path(config, "keypoint_labels", repo_root=REPO_ROOT)
    labels = np.load(labels_root / f"{domain}_{split}.npz", allow_pickle=False)

    index = load_split(dataset_root, domain, split)
    label_filenames = [str(name) for name in labels["filenames"]]
    if [sample.filename for sample in index.samples] != label_filenames:
        raise ValueError(
            f"the label file for {domain}/{split} does not match the official split row for row"
        )

    boxes = np.asarray(labels["bbox_tight"], dtype=np.float64)
    extent = (boxes[:, 2:] - boxes[:, :2]).max(axis=1)
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(boxes).all(axis=1) & (extent >= MIN_TIGHT_EXTENT_PX)
    rows = np.flatnonzero(usable)
    if limit is not None:
        rows = rows[:limit]

    return {
        "rows": rows,
        "image_paths": [str(index.samples[row].image_path) for row in rows],
        "filenames": [index.samples[row].filename for row in rows],
        "bbox_tight": boxes[rows],
        "keypoints_2d": np.asarray(labels["keypoints_2d"], dtype=np.float64)[rows],
        "visible": np.asarray(labels["visible"], dtype=bool)[rows],
        "quaternions": np.stack([index.samples[row].quaternion for row in rows]),
        "translations": np.stack([index.samples[row].translation for row in rows]),
        "unusable_count": int(len(index.samples) - rows.size),
    }


def _predict_boxes(
    pipeline: PosePipeline,
    config: dict[str, Any],
    *,
    image_paths: list[str],
    input_size: int,
) -> NDArray[np.float64]:
    """Run the detector on a list of full frames."""
    frames = _FrameDataset(image_paths, input_size, int(config["runtime"]["seed"]))
    loader = torch.utils.data.DataLoader(
        frames,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["runtime"]["num_workers"],
        worker_init_fn=worker_init_fn,
    )
    predicted = [pipeline.detect_boxes(batch) for batch in loader]
    return np.concatenate(predicted) if predicted else np.zeros((0, 4))


class _FrameDataset(Dataset):
    """Downscaled, normalised full frames: the detector's input."""

    def __init__(self, image_paths: list[str], input_size: int, seed: int) -> None:
        self.image_paths = image_paths
        self.input_size = input_size
        self.seed = seed
        self._pipeline: Any | None = None

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        frame = cv2.imread(self.image_paths[index], cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise FileNotFoundError(f"could not read source image: {self.image_paths[index]}")
        if self._pipeline is None:
            self._pipeline = build_eval_pipeline(self.input_size, seed=self.seed)
        downscaled = cv2.resize(
            frame, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA
        )
        return self._pipeline(image=downscaled[:, :, None], keypoints=[])["image"]


def _evaluate_through_pipeline(
    *,
    checkpoint: str | Path,
    detector_checkpoint: str | Path | None,
    config: dict[str, Any],
    domain: Domain,
    split: str,
    crop_source: CropSource,
    output_path: str | Path,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate through `PosePipeline`, with ground-truth or predicted boxes."""
    wants_detector = crop_source == "predicted_crop"
    if wants_detector and detector_checkpoint is None:
        raise ValueError("crop_source 'predicted_crop' needs a detector checkpoint")
    if not wants_detector and detector_checkpoint is not None:
        raise ValueError(f"crop_source {crop_source!r} does not use a detector checkpoint")

    dataset_root = resolve_path(config, "dataset_root", repo_root=REPO_ROOT)
    pipeline = PosePipeline(
        config=config,
        detector_checkpoint=detector_checkpoint,
        keypoint_checkpoint=checkpoint,
        dataset_root=dataset_root,
    )
    pipeline.seed_rng()

    labels = _load_labels(config, domain, split, limit=limit)
    boxes = labels["bbox_tight"]
    detector_summary: dict[str, float] = {}
    if wants_detector:
        boxes = _predict_boxes(
            pipeline,
            config,
            image_paths=labels["image_paths"],
            input_size=pipeline.detector_input_size,
        )
        detector_summary = summarise_boxes(boxes, labels["bbox_tight"])

    dataset = _BoxCropDataset(
        image_paths=labels["image_paths"],
        boxes=boxes,
        filenames=labels["filenames"],
        quaternions=labels["quaternions"],
        translations=labels["translations"],
        keypoints=labels["keypoints_2d"],
        visible=labels["visible"],
        geometry=pipeline.geometry,
        seed=int(config["runtime"]["seed"]),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["runtime"]["num_workers"],
        worker_init_fn=worker_init_fn,
    )

    is_hil = domain in config["dataset"]["test_domains"]
    pending: dict[str, list[np.ndarray]] = {
        "coords": [],
        "confidence": [],
        "affines": [],
        "quaternions": [],
        "translations": [],
    }
    filenames: list[str] = []
    croppable: list[np.ndarray] = []
    pixel_errors: list[np.ndarray] = []
    sample_confidence: list[np.ndarray] = []
    sample_pixel_error: list[np.ndarray] = []
    per_keypoint_sum = np.zeros(config["dataset"]["num_keypoints"])
    per_keypoint_count = np.zeros(config["dataset"]["num_keypoints"])

    for batch in loader:
        coords, confidence = pipeline.keypoints(batch["image"])
        affines = batch["affine"].numpy()

        visible = batch["visible"].numpy()
        target = batch["keypoints"].numpy()
        per_sample = np.full(coords.shape[0], np.nan)
        for row in range(coords.shape[0]):
            if not bool(batch["croppable"][row]):
                continue
            full_frame = transform_points(coords[row], invert_affine(affines[row]))
            distance = np.linalg.norm(full_frame - target[row], axis=-1)
            seen = visible[row] & np.isfinite(distance)
            pixel_errors.append(distance[seen])
            per_keypoint_sum += np.where(seen, distance, 0.0)
            per_keypoint_count += seen
            if seen.any():
                per_sample[row] = float(distance[seen].mean())
        sample_pixel_error.append(per_sample)
        sample_confidence.append(confidence.mean(axis=1))

        pending["coords"].append(coords)
        pending["confidence"].append(confidence)
        pending["affines"].append(affines)
        pending["quaternions"].append(batch["quaternion"].numpy())
        pending["translations"].append(batch["translation"].numpy())
        filenames.extend(batch["filename"])
        croppable.append(batch["croppable"].numpy())

    estimates: list[PoseEstimate] = solve_many(
        **{key: np.concatenate(value) for key, value in pending.items()},
        filenames=filenames,
        wireframe=pipeline.wireframe,
        intrinsics=pipeline.intrinsics,
        convention=pipeline.convention,
        config=config,
        apply_hil_thresholds=is_hil,
        workers=int(config["runtime"]["num_workers"]),
        rng_seed=int(config["runtime"]["seed"]),
    )

    uncroppable = ~np.concatenate(croppable) if croppable else np.zeros(0, dtype=bool)
    estimates = [
        PoseEstimate(
            filename=item.filename,
            success=False,
            n_inliers=0,
            reprojection_rmse=None,
            errors=None,
            is_outlier=True,
            failure_reason="detector box was degenerate",
        )
        if uncroppable[position]
        else item
        for position, item in enumerate(estimates)
    ]

    all_pixel = np.concatenate(pixel_errors) if pixel_errors else np.zeros(0)
    results: dict[str, Any] = {
        "run": config["run_name"],
        "domain": domain,
        "split": split,
        "crop_source": crop_source,
        "head": "keypoint_pnp",
        "checkpoint": str(checkpoint),
        "detector_checkpoint": str(detector_checkpoint) if detector_checkpoint else None,
        "hil_thresholds_applied": is_hil,
        "pnp": dict(config["pnp"]),
        "outliers": dict(config["outliers"]),
        # Full-frame pixels. The cached `gt_crop` evaluation reports crop pixels, which are about 2.8x coarser.
        "pixel_error_space": "full_frame",
        "pixel_error_mean": float(all_pixel.mean()) if all_pixel.size else None,
        "pixel_error_median": float(np.median(all_pixel)) if all_pixel.size else None,
        "pixel_error_p95": float(np.percentile(all_pixel, 95)) if all_pixel.size else None,
        "per_keypoint_pixel_error": (
            per_keypoint_sum / np.maximum(per_keypoint_count, 1.0)
        ).tolist(),
        "unusable_rows_excluded": labels["unusable_count"],
        "uncroppable_boxes": int(uncroppable.sum()),
        **{key.removeprefix("val_"): value for key, value in detector_summary.items()},
        **_summarise(
            estimates, translation_limit=config["outliers"]["normalised_translation_limit"]
        ),
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    extra: dict[str, NDArray[np.float64]] = {
        "confidence_mean": np.concatenate(sample_confidence),
        "pixel_error_mean": np.concatenate(sample_pixel_error),
        "bbox_used": np.asarray(boxes, dtype=np.float64),
        "bbox_gt": np.asarray(labels["bbox_tight"], dtype=np.float64),
    }
    if wants_detector:
        extra["bbox_iou"] = box_iou(boxes, labels["bbox_tight"])
    _write_samples(
        destination,
        estimates,
        meta={key: results[key] for key in _SAMPLE_META_KEYS},
        range_m=np.linalg.norm(np.concatenate(pending["translations"]), axis=1),
        extra=extra,
    )
    return results


def evaluate_detector(
    *,
    checkpoint: str | Path,
    config: dict[str, Any],
    domain: Domain,
    output_path: str | Path,
    limit: int | None = None,
) -> dict[str, Any]:
    """Score the detector: IoU of the tight boxes, and of the padded square boxes used for crops."""
    if config["model"]["name"] != "bbox_detector":
        raise ValueError(
            f"evaluate_detector needs a bbox_detector config, got {config['model']['name']!r}"
        )

    split = "validation" if domain == config["dataset"]["val_domain"] else "test"
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    model = build_model(config, pretrained=False).to(device)
    model.load_state_dict(state["ema"]["shadow"])
    model.eval()

    labels = _load_labels(config, domain, split, limit=limit)
    input_size = int(config["data"]["input_size"])
    width, height = config["dataset"]["image_width"], config["dataset"]["image_height"]
    geometry = CropGeometry.from_config(config)

    frames = _FrameDataset(labels["image_paths"], input_size, int(config["runtime"]["seed"]))
    loader = torch.utils.data.DataLoader(
        frames,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["runtime"]["num_workers"],
        worker_init_fn=worker_init_fn,
    )

    amp_dtype = torch.bfloat16 if config["runtime"]["amp_dtype"] == "bfloat16" else torch.float16
    scale = np.array([width, height, width, height], dtype=np.float64)
    predicted: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
            ):
                (boxes,) = model(batch.to(device, non_blocking=True))
            predicted.append(boxes.float().cpu().double().numpy() * scale)

    predicted_boxes = np.concatenate(predicted)
    target_boxes = labels["bbox_tight"]

    # The squared, padded boxes the crops are actually cut from, on both sides.
    both_corners = np.array([True, True])
    crop_boxes = np.stack(
        [
            bbox_from_points(
                box.reshape(2, 2), both_corners, geometry.cache_margin, (width, height), clip=False
            )
            for box in predicted_boxes
        ]
    )
    target_crop_boxes = np.stack(
        [
            bbox_from_points(
                box.reshape(2, 2), both_corners, geometry.cache_margin, (width, height), clip=False
            )
            for box in target_boxes
        ]
    )

    tight = {
        key.removeprefix("val_"): value
        for key, value in summarise_boxes(predicted_boxes, target_boxes).items()
    }
    crop = {
        f"crop_box_{key.removeprefix('val_')}": value
        for key, value in summarise_boxes(crop_boxes, target_crop_boxes).items()
    }

    results: dict[str, Any] = {
        "run": config["run_name"],
        "domain": domain,
        "split": split,
        "checkpoint": str(checkpoint),
        "input_size": input_size,
        "unusable_rows_excluded": labels["unusable_count"],
        **tight,
        **crop,
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results
