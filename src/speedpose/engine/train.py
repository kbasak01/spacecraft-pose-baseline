"""Training loop for the detector, the keypoint network and the direct pose head.

AdamW with exponential learning-rate decay, bf16 autocast, gradient clipping and weight EMA. The
EMA weights are validated and the best checkpoint is kept: by capped E_pose for the pose models, by
median IoU for the detector.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset

from speedpose.config import resolve_path
from speedpose.data.datasets import SpeedPlusCrop, SpeedPlusFullFrame, worker_init_fn
from speedpose.engine.ema import ModelEma
from speedpose.engine.pose import (
    PoseEstimate,
    estimates_from_poses,
    selection_score,
    solve_many,
)
from speedpose.geometry.camera import load_camera
from speedpose.geometry.conventions import load_convention
from speedpose.geometry.metrics import aggregate_errors
from speedpose.geometry.projection import box_iou, load_wireframe
from speedpose.models.detector import BBoxDetector
from speedpose.models.direct_pose import DirectPoseNet, geodesic_quaternion_loss
from speedpose.models.keypoint_net import KeypointNet

__all__ = ["TrainConfig", "TrainOutcome", "build_model", "run_training", "summarise_boxes"]

REPO_ROOT = Path(__file__).resolve().parents[3]

_OVERFIT_LOG_EVERY = 10

# (label, record key, format) of the validation columns printed per epoch.
_PROGRESS_COLUMNS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "keypoint_net": (
        ("px", "val_pixel_error_mean", ".3f"),
        ("E_pose", "val_e_pose", ".5f"),
        ("outliers", "val_outlier_rate", ".3f"),
    ),
    "direct_pose": (
        ("px", "val_pixel_error_mean", ".3f"),
        ("E_pose", "val_e_pose", ".5f"),
        ("outliers", "val_outlier_rate", ".3f"),
    ),
    "bbox_detector": (
        ("IoU", "val_bbox_iou", ".4f"),
        ("IoU_p05", "val_bbox_iou_p05", ".4f"),
        ("centre_px", "val_bbox_centre_error_px_median", ".1f"),
    ),
}


@dataclass(frozen=True)
class TrainConfig:
    """A merged config (`raw`) plus the options of one run.

    The `*_root` fields override the config's paths, and `pretrained` overrides `model.pretrained`.
    """

    raw: dict[str, Any]
    output_dir: Path
    seed: int
    max_steps: int | None
    overfit_batch: bool
    resume: Path | None = None
    limit_train_samples: int | None = None
    limit_val_samples: int | None = None
    dataset_root: Path | None = None
    cache_root: Path | None = None
    labels_root: Path | None = None
    pretrained: bool | None = None


@dataclass(frozen=True)
class TrainOutcome:
    """Summary of a finished run."""

    best_checkpoint: Path
    best_val_e_pose: float
    epochs_completed: int
    peak_gpu_memory_bytes: int
    wall_clock_seconds: float
    final_train_loss: float


def seed_everything(seed: int) -> None:
    """Seed python, numpy, torch and cuda."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config: dict[str, Any], *, pretrained: bool | None = None) -> nn.Module:
    """Build the model named by the config."""
    model_config = config["model"]
    name = model_config["name"]
    use_pretrained = model_config["pretrained"] if pretrained is None else pretrained

    if name == "keypoint_net":
        return KeypointNet(
            backbone=model_config["backbone"],
            pretrained=use_pretrained,
            num_keypoints=config["dataset"]["num_keypoints"],
            decoder_channels=model_config["decoder_channels"],
            heatmap_size=model_config["heatmap_size"],
            crop_size=config["crop"]["size"],
            softargmax_locate_exponent=model_config["softargmax_locate_exponent"],
            softargmax_refine_exponent=model_config["softargmax_refine_exponent"],
            softargmax_window_sigma=model_config["softargmax_window_sigma"],
        )
    if name == "direct_pose":
        return DirectPoseNet(
            backbone=model_config["backbone"],
            pretrained=use_pretrained,
            pooling=model_config["pooling"],
            quaternion_order=load_convention(
                resolve_path(config, "pose_convention", repo_root=REPO_ROOT)
            ).quaternion_order,
        )
    if name == "bbox_detector":
        return BBoxDetector(backbone=model_config["backbone"], pretrained=use_pretrained)
    raise ValueError(
        f"model.name {name!r} is not implemented (expected 'keypoint_net', 'direct_pose' or "
        "'bbox_detector')"
    )


def summarise_boxes(
    predicted: NDArray[np.float64],
    target: NDArray[np.float64],
) -> dict[str, float]:
    """IoU, centre error and size ratio of predicted boxes against the targets."""
    iou = box_iou(predicted, target)
    predicted_centre = (predicted[:, :2] + predicted[:, 2:]) / 2.0
    target_centre = (target[:, :2] + target[:, 2:]) / 2.0
    centre_error = np.linalg.norm(predicted_centre - target_centre, axis=1)

    target_extent = np.maximum(target[:, 2:] - target[:, :2], 1e-9).max(axis=1)
    predicted_extent = np.maximum(predicted[:, 2:] - predicted[:, :2], 0.0).max(axis=1)

    return {
        "val_bbox_iou": float(np.median(iou)),
        "val_bbox_iou_mean": float(iou.mean()),
        "val_bbox_iou_p05": float(np.percentile(iou, 5)),
        "val_bbox_iou_min": float(iou.min()),
        "val_bbox_iou_below_0.5_rate": float((iou < 0.5).mean()),
        "val_bbox_centre_error_px_median": float(np.median(centre_error)),
        "val_bbox_centre_error_px_p95": float(np.percentile(centre_error, 95)),
        # Above 1 the predicted box is larger than the target.
        "val_bbox_scale_ratio_median": float(np.median(predicted_extent / target_extent)),
        "val_bbox_samples": float(iou.size),
    }


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of `values` over the entries that `mask` selects."""
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def compute_loss(
    model_name: str,
    outputs: tuple[Tensor, ...],
    batch: dict[str, Any],
    config: dict[str, Any],
) -> tuple[Tensor, dict[str, float]]:
    """The training loss and its components.

    The coordinate term of the keypoint loss is in crop widths, which keeps it on the scale of the
    heatmap term.
    """
    loss_config = config["loss"]

    if model_name == "keypoint_net":
        coords, _, heatmaps = outputs
        mask = batch["mask"]

        per_channel_mse = ((heatmaps - batch["heatmaps"]) ** 2).mean(dim=(-2, -1))
        heatmap_mse = _masked_mean(per_channel_mse, mask)

        crop_size = float(config["crop"]["size"])
        per_channel_l1 = (coords - batch["keypoints"]).abs().mean(dim=-1) / crop_size
        coord_l1 = _masked_mean(per_channel_l1, mask)

        loss = (
            loss_config["heatmap_mse_weight"] * heatmap_mse
            + loss_config["coord_l1_weight"] * coord_l1
        )
        return loss, {
            "heatmap_mse": float(heatmap_mse.detach()),
            "coord_l1_normalised": float(coord_l1.detach()),
        }

    if model_name == "direct_pose":
        quaternion, translation = outputs
        target_quaternion = batch["quaternion"].float()
        target_translation = batch["translation"].float()
        # `metrics.arccos_clamp_eps` unless the run config overrides it in its own loss block.
        eps = float(loss_config.get("arccos_clamp_eps", config["metrics"]["arccos_clamp_eps"]))

        rotation = geodesic_quaternion_loss(quaternion, target_quaternion, eps=eps).mean()
        gt_range = target_translation.norm(dim=-1).clamp_min(1e-9)
        translation_error = ((translation - target_translation).abs().sum(dim=-1) / gt_range).mean()

        loss = (
            loss_config["rotation_weight"] * rotation
            + loss_config["translation_weight"] * translation_error
        )
        return loss, {
            "rotation_rad": float(rotation.detach()),
            "translation_normalised": float(translation_error.detach()),
        }

    if model_name == "bbox_detector":
        (boxes,) = outputs
        loss_type = loss_config["type"]
        if loss_type != "l1":
            raise ValueError(
                f"loss.type {loss_type!r} is not implemented for the bbox detector (expected 'l1')"
            )
        corner_l1 = (boxes - batch["bbox"]).abs().mean()
        loss = loss_config["bbox_weight"] * corner_l1
        return loss, {"bbox_l1_normalised": float(corner_l1.detach())}

    raise ValueError(f"model.name {model_name!r} has no loss defined")


def _build_dataset(
    config: TrainConfig,
    *,
    domain_key: str,
    split_key: str,
    augmentation: str,
) -> Dataset:
    """Build the training or validation dataset for the config's model."""
    raw = config.raw
    domain = raw["dataset"][domain_key]
    split = raw["dataset"][split_key]

    dataset_root = config.dataset_root or resolve_path(raw, "dataset_root", repo_root=REPO_ROOT)
    cache_root = config.cache_root or resolve_path(raw, "crop_cache", repo_root=REPO_ROOT)
    labels_root = config.labels_root or resolve_path(raw, "keypoint_labels", repo_root=REPO_ROOT)

    if raw["model"]["name"] == "bbox_detector":
        return SpeedPlusFullFrame(
            dataset_root,
            domain,
            split,
            input_size=raw["data"]["input_size"],
            augmentation=augmentation,
            labels_path=labels_root / f"{domain}_{split}.npz",
            image_size=(raw["dataset"]["image_width"], raw["dataset"]["image_height"]),
            augmentation_options=raw.get("augmentation"),
            seed=config.seed,
        )

    return SpeedPlusCrop(
        cache_root / f"{domain}_{split}",
        dataset_root,
        domain,
        split,
        heatmap_size=raw["model"]["heatmap_size"],
        heatmap_sigma=raw["loss"]["heatmap_sigma"],
        augmentation=augmentation,
        crop_size=raw["crop"]["size"],
        margin_eval=raw["crop"]["margin_eval"],
        margin_train=(raw["crop"]["margin_train_min"], raw["crop"]["margin_train_max"]),
        translation_jitter=raw["crop"]["translation_jitter"],
        augmentation_options=raw.get("augmentation"),
        labels_path=labels_root / f"{domain}_{split}.npz",
        seed=config.seed,
    )


def _limit(dataset: Dataset, limit: int | None, seed: int) -> Dataset:
    """A seeded random subset of at most `limit` samples."""
    total = len(dataset)  # type: ignore[arg-type]
    if limit is None or limit >= total:
        return dataset
    indices = np.random.default_rng(seed).permutation(total)[:limit]
    return Subset(dataset, sorted(int(index) for index in indices))


def _build_loader(
    dataset: Dataset, config: TrainConfig, *, shuffle: bool, batch_size: int
) -> DataLoader:
    """Build a seeded dataloader."""
    raw = config.raw
    workers = int(raw["runtime"]["num_workers"])
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=bool(raw["runtime"]["pin_memory"]) and torch.cuda.is_available(),
        drop_last=shuffle,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        worker_init_fn=worker_init_fn,
    )


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move a batch's tensors to `device`, leaving non-tensor entries alone."""
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


@dataclass
class _Validation:
    """One validation pass's results."""

    loss: float
    components: dict[str, float]
    pixel_error_mean: float
    pixel_error_median: float
    estimates: list[PoseEstimate]
    channel_max_mean: list[float]
    selection: float
    extra: dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
    geometry: dict[str, Any],
) -> _Validation:
    """Run one validation pass and score it in pixels and in pose."""
    raw = config.raw
    model_name = raw["model"]["name"]
    amp_dtype = torch.bfloat16 if raw["runtime"]["amp_dtype"] == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"

    losses: list[float] = []
    components: dict[str, list[float]] = {}
    pixel_errors: list[np.ndarray] = []
    pending: dict[str, list[np.ndarray]] = {
        "coords": [],
        "confidence": [],
        "affines": [],
        "quaternions": [],
        "translations": [],
        # Only the direct head fills these; the keypoint arm's prediction arrives as keypoints.
        "quaternions_pred": [],
        "translations_pred": [],
    }
    filenames: list[str] = []
    channel_max_total = np.zeros(raw["dataset"]["num_keypoints"], dtype=np.float64)
    channel_batches = 0
    predicted_boxes: list[np.ndarray] = []
    target_boxes: list[np.ndarray] = []

    for batch in loader:
        batch = _to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(batch["image"])
        outputs = tuple(item.float() for item in outputs)

        loss, parts = compute_loss(model_name, outputs, batch, raw)
        losses.append(float(loss))
        for key, value in parts.items():
            components.setdefault(key, []).append(value)

        if model_name == "bbox_detector":
            scale = np.array(
                [
                    raw["dataset"]["image_width"],
                    raw["dataset"]["image_height"],
                    raw["dataset"]["image_width"],
                    raw["dataset"]["image_height"],
                ],
                dtype=np.float64,
            )
            predicted_boxes.append(outputs[0].double().cpu().numpy() * scale)
            target_boxes.append(batch["bbox"].double().cpu().numpy() * scale)
            continue

        if model_name == "direct_pose":
            quaternion, translation = outputs
            pending["quaternions_pred"].append(quaternion.double().cpu().numpy())
            pending["translations_pred"].append(translation.double().cpu().numpy())
            pending["quaternions"].append(batch["quaternion"].cpu().numpy())
            pending["translations"].append(batch["translation"].cpu().numpy())
            filenames.extend(batch["filename"])
            continue

        if model_name != "keypoint_net":
            raise RuntimeError(f"validation has no pose scoring for model {model_name!r}")

        coords, confidence, heatmaps = outputs
        mask = batch["mask"]
        distance = (coords - batch["keypoints"]).pow(2).sum(dim=-1).sqrt()
        pixel_errors.append(distance[mask].cpu().numpy())

        channel_max_total += heatmaps.amax(dim=(-2, -1)).mean(dim=0).cpu().numpy()
        channel_batches += 1

        pending["coords"].append(coords.double().cpu().numpy())
        pending["confidence"].append(confidence.double().cpu().numpy())
        pending["affines"].append(batch["affine"].cpu().numpy())
        pending["quaternions"].append(batch["quaternion"].cpu().numpy())
        pending["translations"].append(batch["translation"].cpu().numpy())
        filenames.extend(batch["filename"])

    estimates: list[PoseEstimate] = []
    stacked = {key: np.concatenate(value) for key, value in pending.items() if value}
    if filenames and model_name == "direct_pose":
        estimates = estimates_from_poses(
            quaternions_pred=stacked["quaternions_pred"],
            translations_pred=stacked["translations_pred"],
            quaternions_gt=stacked["quaternions"],
            translations_gt=stacked["translations"],
            filenames=filenames,
            config=raw,
            apply_hil_thresholds=False,
        )
    elif filenames:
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
            config=raw,
            apply_hil_thresholds=False,
            workers=int(raw["runtime"]["num_workers"]),
            rng_seed=config.seed,
        )

    extra: dict[str, float] = {}
    selection = selection_score(
        estimates, translation_limit=raw["outliers"]["normalised_translation_limit"]
    )
    if model_name == "bbox_detector":
        if not predicted_boxes:
            raise RuntimeError("the detector's validation pass scored no samples")
        extra = summarise_boxes(np.concatenate(predicted_boxes), np.concatenate(target_boxes))
        selection = 1.0 - extra["val_bbox_iou"]

    all_pixel = np.concatenate(pixel_errors) if pixel_errors else np.zeros(0)
    return _Validation(
        loss=float(np.mean(losses)) if losses else math.nan,
        components={key: float(np.mean(value)) for key, value in components.items()},
        pixel_error_mean=float(all_pixel.mean()) if all_pixel.size else math.nan,
        pixel_error_median=float(np.median(all_pixel)) if all_pixel.size else math.nan,
        estimates=estimates,
        channel_max_mean=(channel_max_total / max(channel_batches, 1)).tolist(),
        selection=selection,
        extra=extra,
    )


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON object to a JSON-lines file."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    ema: ModelEma,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best: float,
    config: TrainConfig,
) -> None:
    """Write a checkpoint with everything needed to resume, including the RNG state."""
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimiser": optimiser.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val_e_pose": best,
            "selection_metric": config.raw["train"]["checkpoint_metric"],
            "config": config.raw,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        },
        path,
    )


def _restore_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    ema: ModelEma,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> tuple[int, int, float]:
    """Restore a run from a checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    ema.load_state_dict(state["ema"])
    optimiser.load_state_dict(state["optimiser"])
    scheduler.load_state_dict(state["scheduler"])

    rng = state.get("rng") or {}
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "torch" in rng:
        torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])

    return int(state["epoch"]), int(state["global_step"]), float(state["best_val_e_pose"])


def _run_overfit(
    config: TrainConfig,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    log_path: Path,
) -> tuple[float, list[float]]:
    """Train on a single batch until the step cap, and report the loss trace."""
    raw = config.raw
    model_name = raw["model"]["name"]
    steps = config.max_steps or 200
    amp_dtype = torch.bfloat16 if raw["runtime"]["amp_dtype"] == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"

    batch = _to_device(next(iter(loader)), device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=raw["train"]["lr"], weight_decay=raw["train"]["weight_decay"]
    )
    model.train()

    trace: list[float] = []
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(batch["image"])
        loss, parts = compute_loss(model_name, tuple(item.float() for item in outputs), batch, raw)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), raw["train"]["grad_clip_norm"])
        optimiser.step()

        value = float(loss.detach())
        trace.append(value)
        if step % _OVERFIT_LOG_EVERY == 0 or step == steps - 1:
            _write_jsonl(log_path, {"step": step, "loss": value, **parts})
            print(
                f"  step {step:4d}  loss {value:.6e}  "
                + "  ".join(f"{key} {item:.4e}" for key, item in parts.items())
            )

    return trace[-1], trace


def run_training(config: TrainConfig) -> TrainOutcome:
    """Run one training job."""
    raw = config.raw
    train_config = raw["train"]
    started = time.perf_counter()

    seed_everything(config.seed)
    device = torch.device(raw["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(raw["runtime"]["cudnn_benchmark"])
        torch.cuda.reset_peak_memory_stats(device)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), "utf-8")

    model = build_model(raw, pretrained=config.pretrained).to(device)
    if raw["model"]["name"] == "keypoint_net":
        model.init_heatmap_bias(float(raw["model"]["heatmap_init_bias"]))

    batch_size = int(train_config["batch_size"])
    train_dataset = _limit(
        _build_dataset(
            config,
            domain_key="train_domain",
            split_key="train_split",
            augmentation=raw["augmentation"]["level"],
        ),
        config.limit_train_samples,
        config.seed,
    )
    train_loader = _build_loader(
        train_dataset, config, shuffle=True, batch_size=min(batch_size, len(train_dataset))
    )

    if config.overfit_batch:
        log_path = config.output_dir / "metrics_overfit.jsonl"
        log_path.unlink(missing_ok=True)
        print(f"overfitting a single batch of {min(batch_size, len(train_dataset))} on {device}")
        final_loss, trace = _run_overfit(config, model, train_loader, device, log_path)

        threshold = float(train_config["overfit_loss_threshold"])
        peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        print(
            f"overfit: first {trace[0]:.6e} -> final {final_loss:.6e} "
            f"(threshold {threshold:.1e}), peak GPU memory {peak / 1e9:.2f} GB"
        )
        if not final_loss < threshold:
            raise RuntimeError(
                f"--overfit-batch did not converge: final loss {final_loss:.6e} is not below "
                f"train.overfit_loss_threshold {threshold:.1e}"
            )
        return TrainOutcome(
            best_checkpoint=log_path,
            best_val_e_pose=math.nan,
            epochs_completed=0,
            peak_gpu_memory_bytes=peak,
            wall_clock_seconds=time.perf_counter() - started,
            final_train_loss=final_loss,
        )

    val_dataset = _limit(
        _build_dataset(config, domain_key="val_domain", split_key="val_split", augmentation="a0"),
        config.limit_val_samples,
        config.seed,
    )
    val_loader = _build_loader(
        val_dataset, config, shuffle=False, batch_size=min(batch_size, len(val_dataset))
    )

    geometry: dict[str, Any] = {}
    if raw["model"]["name"] != "bbox_detector":
        geometry = {
            "wireframe": load_wireframe(resolve_path(raw, "wireframe", repo_root=REPO_ROOT)),
            "intrinsics": load_camera(
                (config.dataset_root / "camera.json")
                if config.dataset_root
                else resolve_path(raw, "camera_json", repo_root=REPO_ROOT)
            ),
            "convention": load_convention(
                resolve_path(raw, "pose_convention", repo_root=REPO_ROOT)
            ),
        }

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=train_config["lr"], weight_decay=train_config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=train_config["lr_gamma"])
    ema = ModelEma(
        model, decay=train_config["ema_decay"], warmup_steps=train_config["ema_warmup_steps"]
    )
    eval_model = build_model(raw, pretrained=False).to(device)

    start_epoch, global_step, best = 0, 0, math.inf
    if config.resume is not None:
        start_epoch, global_step, best = _restore_checkpoint(
            config.resume, model=model, ema=ema, optimiser=optimiser, scheduler=scheduler
        )
        print(f"resumed from {config.resume} at epoch {start_epoch}, step {global_step}")

    metrics_path = config.output_dir / "metrics.jsonl"
    best_path = config.output_dir / "best.pt"
    last_path = config.output_dir / "last.pt"

    model_name = raw["model"]["name"]
    amp_dtype = torch.bfloat16 if raw["runtime"]["amp_dtype"] == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"
    epochs = int(train_config["epochs"])
    val_interval = int(train_config["val_interval"])
    final_loss = math.nan
    epoch = start_epoch

    for epoch in range(start_epoch, epochs):
        epoch_started = time.perf_counter()
        model.train()
        epoch_losses: list[float] = []
        epoch_parts: dict[str, list[float]] = {}
        for batch in train_loader:
            batch = _to_device(batch, device)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(batch["image"])
            loss, parts = compute_loss(
                model_name, tuple(item.float() for item in outputs), batch, raw
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config["grad_clip_norm"])
            optimiser.step()
            ema.update(model)

            global_step += 1
            final_loss = float(loss.detach())
            epoch_losses.append(final_loss)
            for key, value in parts.items():
                epoch_parts.setdefault(key, []).append(value)

            if config.max_steps is not None and global_step >= config.max_steps:
                break

        learning_rate = float(scheduler.get_last_lr()[0])
        scheduler.step()

        record: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": learning_rate,
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else math.nan,
            **{f"train_{key}": float(np.mean(value)) for key, value in epoch_parts.items()},
            "epoch_seconds": round(time.perf_counter() - epoch_started, 2),
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
            ),
            "ema_decay": ema.effective_decay(),
        }

        if (epoch + 1) % val_interval == 0 or epoch == epochs - 1:
            validation_started = time.perf_counter()
            ema.copy_to(eval_model)
            eval_model.eval()
            result = validate(eval_model, val_loader, config, device, geometry)
            record["val_seconds"] = round(time.perf_counter() - validation_started, 2)
            record.update(
                {
                    "val_loss": result.loss,
                    **{f"val_{key}": value for key, value in result.components.items()},
                    "val_selection": result.selection,
                    **result.extra,
                }
            )

            if result.estimates:
                scored = [item for item in result.estimates if item.errors is not None]
                summary = aggregate_errors(
                    [item.errors for item in scored],
                    outlier_mask=np.array([item.is_outlier for item in scored], dtype=bool),
                )
                failures = sum(1 for item in result.estimates if not item.success)
                total = max(len(result.estimates), 1)
                record.update(
                    {
                        "val_pixel_error_mean": result.pixel_error_mean,
                        "val_pixel_error_median": result.pixel_error_median,
                        "val_e_pose": result.selection,
                        "val_channel_max_mean": [round(v, 4) for v in result.channel_max_mean],
                        **{f"val_{key}": value for key, value in summary.items()},
                        "val_samples": len(result.estimates),
                        "val_pnp_failures": failures,
                        "val_outlier_count": sum(1 for item in result.estimates if item.is_outlier),
                        "val_outlier_rate": (
                            sum(1 for item in result.estimates if item.is_outlier) / total
                        ),
                    }
                )

            checkpoint_metric = train_config["checkpoint_metric"]
            if checkpoint_metric not in record:
                raise ValueError(
                    f"train.checkpoint_metric is {checkpoint_metric!r} but the validation pass "
                    f"for model {model_name!r} produced no such metric. Available: "
                    f"{sorted(key for key in record if key.startswith('val_'))}."
                )

            if result.selection < best:
                best = result.selection
                _save_checkpoint(
                    best_path,
                    model=model,
                    ema=ema,
                    optimiser=optimiser,
                    scheduler=scheduler,
                    epoch=epoch + 1,
                    global_step=global_step,
                    best=best,
                    config=config,
                )
                record["checkpointed"] = True

        _write_jsonl(metrics_path, record)
        print(
            f"epoch {epoch:3d}  train {record['train_loss']:.5f}  "
            f"val {record.get('val_loss', float('nan')):.5f}  "
            + "  ".join(
                f"{label} {record.get(key, float('nan')):{spec}}"
                for label, key, spec in _PROGRESS_COLUMNS[model_name]
            )
            + f"  lr {learning_rate:.2e}  {record['epoch_seconds']:.1f}s"
        )

        _save_checkpoint(
            last_path,
            model=model,
            ema=ema,
            optimiser=optimiser,
            scheduler=scheduler,
            epoch=epoch + 1,
            global_step=global_step,
            best=best,
            config=config,
        )

        if config.max_steps is not None and global_step >= config.max_steps:
            break

    return TrainOutcome(
        best_checkpoint=best_path if best_path.exists() else last_path,
        best_val_e_pose=best,
        epochs_completed=epoch + 1 - start_epoch,
        peak_gpu_memory_bytes=(
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        ),
        wall_clock_seconds=time.perf_counter() - started,
        final_train_loss=final_loss,
    )
