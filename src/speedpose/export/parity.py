"""PyTorch against ONNX Runtime on synthetic validation images.

`measure_parity` compares the keypoint network at the level of tensors, poses and pose error;
`measure_tensor_parity` compares the output tensors of any exported model. On CUDA both libraries
default to TF32 convolutions (10-bit mantissa), so `tf32_ablation` repeats the comparison with TF32
switched off on either side, and the CPU reference repeats it in plain fp32.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Subset

from speedpose.config import resolve_path
from speedpose.data.datasets import SpeedPlusCrop, worker_init_fn
from speedpose.engine.pose import PoseEstimate, selection_score, solve_many
from speedpose.export.bench import DEVICE_PROVIDERS, resolve_providers
from speedpose.export.to_onnx import load_ema_model
from speedpose.geometry.camera import load_camera
from speedpose.geometry.conventions import load_convention
from speedpose.geometry.metrics import aggregate_errors
from speedpose.geometry.projection import load_wireframe

__all__ = ["PARITY_TOLERANCES", "measure_parity", "tf32_ablation"]

REPO_ROOT = Path(__file__).resolve().parents[3]

# fp16 has a 10-bit mantissa: values near 1 are quantised at about 5e-4, crop pixels at about 0.125.
PARITY_TOLERANCES: dict[str, dict[str, float]] = {
    "fp32": {
        "tensor_max_abs": 1.0e-4,
        "pose_rotation_deg": 0.01,
        "pose_translation_normalised": 1.0e-4,
    },
    "fp16": {
        "tensor_max_abs": 5.0e-2,
        "pose_rotation_deg": 0.5,
        "pose_translation_normalised": 5.0e-3,
    },
}


def _difference_stats(reference: NDArray[Any], other: NDArray[Any]) -> dict[str, float]:
    """Maximum, mean and 99th percentile of the absolute difference."""
    difference = np.abs(reference.astype(np.float64) - other.astype(np.float64))
    return {
        "max": float(difference.max()),
        "mean": float(difference.mean()),
        "p99": float(np.percentile(difference, 99.0)),
    }


def _summarise(estimates: list[PoseEstimate], *, translation_limit: float) -> dict[str, Any]:
    """Aggregate per-sample estimates, as in `speedpose.engine.evaluate`."""
    scored = [item for item in estimates if item.errors is not None]
    summary = aggregate_errors(
        [item.errors for item in scored],
        outlier_mask=np.array([item.is_outlier for item in scored], dtype=bool),
    )
    total = max(len(estimates), 1)
    summary["count"] = len(estimates)
    summary["solved_count"] = len(scored)
    summary["solved_rate"] = len(scored) / total
    summary["outlier_count"] = sum(1 for item in estimates if item.is_outlier)
    summary["outlier_rate"] = sum(1 for item in estimates if item.is_outlier) / total
    summary["e_pose_capped_mean"] = selection_score(estimates, translation_limit=translation_limit)
    return summary


def measure_parity(
    *,
    config: dict[str, Any],
    checkpoint: str | Path,
    onnx_fp32: str | Path,
    onnx_fp16: str | Path | None,
    samples: int,
    provider: str = "CUDAExecutionProvider",
    cpu_reference_samples: int = 96,
) -> dict[str, Any]:
    """Compare the keypoint network in PyTorch and ONNX Runtime on validation crops.

    The reference is fp32 PyTorch. bf16 autocast, which the evaluation uses, is reported as well.
    """
    import onnxruntime as ort

    if samples < 200:
        raise ValueError(f"need at least 200 samples, got {samples}")
    if config["model"]["name"] != "keypoint_net":
        raise ValueError(
            f"parity is measured on the keypoint head, whose output feeds PnP; got "
            f"{config['model']['name']!r}"
        )

    verified = resolve_providers((provider,), onnx_path=onnx_fp32)
    if provider not in verified:
        raise ValueError(f"{provider} could not be constructed")

    model, _ = load_ema_model(checkpoint, expected_model="keypoint_net")
    device = torch.device(
        "cuda" if provider in DEVICE_PROVIDERS and torch.cuda.is_available() else "cpu"
    )
    model = model.to(device).eval()

    domain, split = config["dataset"]["val_domain"], config["dataset"]["val_split"]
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
    if samples > len(dataset):
        raise ValueError(f"requested {samples} samples but {domain}/{split} has {len(dataset)}")

    loader = DataLoader(
        Subset(dataset, range(samples)),
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["runtime"]["num_workers"],
        pin_memory=bool(config["runtime"]["pin_memory"]) and device.type == "cuda",
        worker_init_fn=worker_init_fn,
    )

    sessions: dict[str, Any] = {
        "ort_fp32": ort.InferenceSession(str(onnx_fp32), providers=[provider])
    }
    if onnx_fp16 is not None:
        sessions["ort_fp16"] = ort.InferenceSession(str(onnx_fp16), providers=[provider])

    backends = ["torch_fp32", "torch_bf16_autocast", *sessions]
    collected: dict[str, dict[str, list[NDArray[Any]]]] = {
        name: {"coords": [], "confidence": [], "heatmaps": []} for name in backends
    }
    affines: list[NDArray[np.float64]] = []
    quaternions: list[NDArray[np.float64]] = []
    translations: list[NDArray[np.float64]] = []
    filenames: list[str] = []

    amp_dtype = torch.bfloat16 if config["runtime"]["amp_dtype"] == "bfloat16" else torch.float16

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)

            for name, enabled in (("torch_fp32", False), ("torch_bf16_autocast", True)):
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=enabled and device.type == "cuda",
                ):
                    outputs = model(images)
                for key, value in zip(("coords", "confidence", "heatmaps"), outputs, strict=True):
                    collected[name][key].append(value.float().cpu().numpy())

            numpy_images = batch["image"].numpy()
            for name, session in sessions.items():
                feed = numpy_images.astype(
                    np.float16 if name.endswith("fp16") else np.float32, copy=False
                )
                outputs = session.run(["coords", "confidence", "heatmaps"], {"images": feed})
                for key, value in zip(("coords", "confidence", "heatmaps"), outputs, strict=True):
                    collected[name][key].append(np.asarray(value, dtype=np.float32))

            affines.append(batch["affine"].numpy())
            quaternions.append(batch["quaternion"].numpy())
            translations.append(batch["translation"].numpy())
            filenames.extend(batch["filename"])

    stacked = {
        name: {key: np.concatenate(values) for key, values in outputs.items()}
        for name, outputs in collected.items()
    }

    geometry = {
        "wireframe": load_wireframe(resolve_path(config, "wireframe", repo_root=REPO_ROOT)),
        "intrinsics": load_camera(resolve_path(config, "camera_json", repo_root=REPO_ROOT)),
        "convention": load_convention(resolve_path(config, "pose_convention", repo_root=REPO_ROOT)),
    }
    affine_stack = np.concatenate(affines)
    quaternion_stack = np.concatenate(quaternions)
    translation_stack = np.concatenate(translations)
    limit = float(config["outliers"]["normalised_translation_limit"])

    estimates: dict[str, list[PoseEstimate]] = {}
    for name, outputs in stacked.items():
        estimates[name] = solve_many(
            coords=outputs["coords"].astype(np.float64),
            confidence=outputs["confidence"].astype(np.float64),
            affines=affine_stack,
            quaternions=quaternion_stack,
            translations=translation_stack,
            filenames=filenames,
            wireframe=geometry["wireframe"],
            intrinsics=geometry["intrinsics"],
            convention=geometry["convention"],
            config=config,
            apply_hil_thresholds=False,
            workers=int(config["runtime"]["num_workers"]),
            rng_seed=int(config["runtime"]["seed"]),
        )

    record: dict[str, Any] = {
        "run": config["run_name"],
        "checkpoint": str(checkpoint),
        "domain": domain,
        "split": split,
        "samples": samples,
        "provider": provider,
        "onnx_fp32": str(onnx_fp32),
        "onnx_fp16": None if onnx_fp16 is None else str(onnx_fp16),
        "tolerances": PARITY_TOLERANCES,
        "tensor_parity": {},
        "pose_parity": {},
        "accuracy": {
            name: _summarise(items, translation_limit=limit) for name, items in estimates.items()
        },
    }

    reference = stacked["torch_fp32"]
    for name in sessions:
        record["tensor_parity"][name] = {
            key: _difference_stats(reference[key], stacked[name][key])
            for key in ("coords", "confidence", "heatmaps")
        }
        record.setdefault("decode_sensitivity", {})[name] = _decode_sensitivity(
            reference, stacked[name], confidence_min=float(config["pnp"]["confidence_min"])
        )
        record["pose_parity"][name] = _pose_delta(
            estimates["torch_fp32"], estimates[name], convention=geometry["convention"]
        )

    record["fp16_accuracy_delta"] = _accuracy_delta(record["accuracy"], "torch_fp32", "ort_fp16")
    record["fp32_accuracy_delta"] = _accuracy_delta(record["accuracy"], "torch_fp32", "ort_fp32")

    if cpu_reference_samples > 0 and device.type == "cuda":
        # Run before the model is moved to CPU by `_cpu_reference`.
        record["tf32_ablation"] = tf32_ablation(
            model=model, dataset=dataset, onnx_fp32=onnx_fp32, samples=cpu_reference_samples * 2
        )

    if cpu_reference_samples > 0:
        record["cpu_reference"] = _cpu_reference(
            model=model,
            dataset=dataset,
            onnx_fp32=onnx_fp32,
            samples=cpu_reference_samples,
            config=config,
        )

    record["tolerance_check"] = _check_tolerances(record)
    return record


_OUTPUT_ORDER: tuple[str, ...] = ("heatmaps", "confidence", "coords")


def _ordered_outputs(tensors: dict[str, Any]) -> list[str]:
    """Output names, with those of the keypoint network first."""
    preferred = [name for name in _OUTPUT_ORDER if name in tensors]
    return preferred + sorted(set(tensors) - set(preferred))


def _check_tolerances(record: dict[str, Any]) -> dict[str, Any]:
    """Compare every measured maximum with its tolerance."""
    checks: dict[str, Any] = {}

    def check(name: str, measured: float | None, threshold: float | str) -> None:
        if measured is None or not isinstance(threshold, int | float):
            return
        checks[name] = {
            "measured": float(measured),
            "threshold": float(threshold),
            "within": bool(measured < threshold),
        }

    for backend, precision in (("ort_fp32", "fp32"), ("ort_fp16", "fp16")):
        limits = PARITY_TOLERANCES[precision]
        tensors = record["tensor_parity"].get(backend, {})
        for output in _ordered_outputs(tensors):
            check(
                f"{backend}.tensor.{output}",
                tensors[output]["max"],
                limits["tensor_max_abs"],
            )
        pose = record["pose_parity"].get(backend, {})
        check(
            f"{backend}.pose.rotation_deg",
            pose.get("rotation_deg_max"),
            limits["pose_rotation_deg"],
        )
        check(
            f"{backend}.pose.translation_normalised",
            pose.get("translation_normalised_max"),
            limits["pose_translation_normalised"],
        )

    control = record.get("cpu_reference", {})
    fp32 = PARITY_TOLERANCES["fp32"]
    for output, values in control.get("tensor_parity", {}).items():
        check(f"cpu_reference.tensor.{output}", values["max"], fp32["tensor_max_abs"])
    check(
        "cpu_reference.pose.rotation_deg",
        control.get("pose_parity", {}).get("rotation_deg_max"),
        fp32["pose_rotation_deg"],
    )

    failed = sorted(name for name, item in checks.items() if not item["within"])
    return {
        "checks": checks,
        "failed": failed,
        "all_within": not failed,
    }


def tf32_ablation(
    *,
    model: Any,
    dataset: Any,
    onnx_fp32: str | Path,
    samples: int = 192,
    output_names: tuple[str, ...] = ("coords", "confidence", "heatmaps"),
) -> dict[str, Any]:
    """CUDA-to-CUDA differences with TF32 switched on and off in each library."""
    import onnxruntime as ort

    loader = DataLoader(Subset(dataset, range(samples)), batch_size=48, shuffle=False)
    keys = output_names
    restore = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    cells: dict[str, Any] = {}

    try:
        for torch_tf32 in (True, False):
            for ort_tf32 in (True, False):
                torch.backends.cudnn.allow_tf32 = torch_tf32
                torch.backends.cuda.matmul.allow_tf32 = torch_tf32
                session = ort.InferenceSession(
                    str(onnx_fp32),
                    providers=[("CUDAExecutionProvider", {"use_tf32": 1 if ort_tf32 else 0})],
                )
                torch_parts: dict[str, list[NDArray[Any]]] = {key: [] for key in keys}
                ort_parts: dict[str, list[NDArray[Any]]] = {key: [] for key in keys}
                with torch.no_grad():
                    for batch in loader:
                        # The detector dataset yields tensors, the crop dataset dicts.
                        images = batch if isinstance(batch, torch.Tensor) else batch["image"]
                        outputs = model(images.cuda())
                        if isinstance(outputs, torch.Tensor):
                            outputs = (outputs,)
                        for key, value in zip(keys, outputs, strict=True):
                            torch_parts[key].append(value.float().cpu().numpy())
                        for key, value in zip(
                            keys, session.run(list(keys), {"images": images.numpy()}), strict=True
                        ):
                            ort_parts[key].append(np.asarray(value, dtype=np.float32))
                cells[f"torch_tf32={torch_tf32}|ort_tf32={ort_tf32}"] = {
                    key: _difference_stats(
                        np.concatenate(torch_parts[key]), np.concatenate(ort_parts[key])
                    )
                    for key in keys
                }
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = restore

    return {
        "samples": samples,
        "cells": cells,
    }


def _decode_sensitivity(
    reference: dict[str, NDArray[Any]],
    other: dict[str, NDArray[Any]],
    *,
    confidence_min: float,
) -> dict[str, Any]:
    """How many keypoints differ, and how many of those fall below `pnp.confidence_min`.

    On a heatmap with two similar peaks, a tiny input difference can move the soft-argmax window to
    the other peak, so a few keypoints move by whole pixels.
    """
    distance = np.abs(reference["coords"] - other["coords"]).max(axis=-1)
    confidence = reference["confidence"]
    total = int(distance.size)

    report: dict[str, Any] = {
        "keypoints_compared": total,
        "confidence_min": confidence_min,
        "median_abs_coord_delta_px": float(np.median(distance)),
    }
    for threshold in (1.0e-4, 1.0e-2, 0.5):
        selected = distance > threshold
        count = int(selected.sum())
        key = f"above_{threshold:g}px"
        report[key] = {
            "count": count,
            "fraction": count / max(total, 1),
            "below_confidence_min": int((confidence[selected] < confidence_min).sum()),
            "median_confidence": (float(np.median(confidence[selected])) if count else None),
        }
    return report


def _cpu_reference(
    *,
    model: Any,
    dataset: Any,
    onnx_fp32: str | Path,
    samples: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compare PyTorch and ONNX Runtime on the CPU, both in fp32."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    loader = DataLoader(Subset(dataset, range(samples)), batch_size=24, shuffle=False)

    model = model.to("cpu").eval()
    keys = ("coords", "confidence", "heatmaps")
    torch_parts: dict[str, list[NDArray[Any]]] = {key: [] for key in keys}
    ort_parts: dict[str, list[NDArray[Any]]] = {key: [] for key in keys}
    affines: list[NDArray[np.float64]] = []
    quaternions: list[NDArray[np.float64]] = []
    translations: list[NDArray[np.float64]] = []
    filenames: list[str] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"]
            for key, value in zip(keys, model(images), strict=True):
                torch_parts[key].append(value.float().numpy())
            for key, value in zip(
                keys, session.run(list(keys), {"images": images.numpy()}), strict=True
            ):
                ort_parts[key].append(np.asarray(value, dtype=np.float32))
            affines.append(batch["affine"].numpy())
            quaternions.append(batch["quaternion"].numpy())
            translations.append(batch["translation"].numpy())
            filenames.extend(batch["filename"])

    stats = {
        key: _difference_stats(np.concatenate(torch_parts[key]), np.concatenate(ort_parts[key]))
        for key in keys
    }

    geometry = {
        "wireframe": load_wireframe(resolve_path(config, "wireframe", repo_root=REPO_ROOT)),
        "intrinsics": load_camera(resolve_path(config, "camera_json", repo_root=REPO_ROOT)),
        "convention": load_convention(resolve_path(config, "pose_convention", repo_root=REPO_ROOT)),
    }
    solved: dict[str, list[PoseEstimate]] = {}
    for label, parts in (("torch", torch_parts), ("ort", ort_parts)):
        solved[label] = solve_many(
            coords=np.concatenate(parts["coords"]).astype(np.float64),
            confidence=np.concatenate(parts["confidence"]).astype(np.float64),
            affines=np.concatenate(affines),
            quaternions=np.concatenate(quaternions),
            translations=np.concatenate(translations),
            filenames=filenames,
            wireframe=geometry["wireframe"],
            intrinsics=geometry["intrinsics"],
            convention=geometry["convention"],
            config=config,
            apply_hil_thresholds=False,
            workers=1,
            rng_seed=int(config["runtime"]["seed"]),
        )

    return {
        "samples": samples,
        "provider": "CPUExecutionProvider",
        "tensor_parity": stats,
        "pose_parity": _pose_delta(
            solved["torch"], solved["ort"], convention=geometry["convention"]
        ),
    }


def _pose_delta(
    reference: list[PoseEstimate],
    other: list[PoseEstimate],
    *,
    convention: Any,
) -> dict[str, Any]:
    """Pose differences between two backends, over the samples that both solve."""
    from speedpose.geometry.metrics import pose_errors

    rotations: list[float] = []
    translations: list[float] = []
    both = 0
    for left, right in zip(reference, other, strict=True):
        if not (left.success and right.success):
            continue
        both += 1
        errors = pose_errors(
            left.quaternion,
            left.translation,
            right.quaternion,
            right.translation,
            apply_hil_thresholds=False,
        )
        rotations.append(float(np.degrees(errors.e_r)))
        translations.append(float(errors.e_t_normalised))

    if not rotations:
        return {"compared": 0}
    return {
        "compared": both,
        "reference_solved": sum(1 for item in reference if item.success),
        "other_solved": sum(1 for item in other if item.success),
        "rotation_deg_max": max(rotations),
        "rotation_deg_median": float(np.median(rotations)),
        "translation_normalised_max": max(translations),
        "translation_normalised_median": float(np.median(translations)),
    }


def _accuracy_delta(accuracy: dict[str, Any], reference: str, other: str) -> dict[str, Any]:
    """Absolute and relative change of the pose errors between two backends."""
    if other not in accuracy:
        return {}
    fields = ("e_pose_mean", "e_pose_median", "e_r_mean", "e_t_mean", "outlier_rate")
    delta: dict[str, Any] = {"reference": reference, "other": other}
    for field in fields:
        base = accuracy[reference].get(field)
        test = accuracy[other].get(field)
        if base is None or test is None:
            continue
        delta[f"{field}_reference"] = base
        delta[f"{field}_other"] = test
        delta[f"{field}_absolute"] = test - base
        delta[f"{field}_relative"] = (test - base) / base if base else None
    return delta


def _direct_pose_delta(
    reference: dict[str, NDArray[Any]], other: dict[str, NDArray[Any]]
) -> dict[str, Any]:
    """Pose differences between two backends of the direct regression head."""
    from speedpose.geometry.metrics import pose_errors

    rotations: list[float] = []
    translations: list[float] = []
    for q_ref, t_ref, q_other, t_other in zip(
        reference["quaternion"].astype(np.float64),
        reference["translation"].astype(np.float64),
        other["quaternion"].astype(np.float64),
        other["translation"].astype(np.float64),
        strict=True,
    ):
        errors = pose_errors(q_ref, t_ref, q_other, t_other, apply_hil_thresholds=False)
        rotations.append(float(np.degrees(errors.e_r)))
        translations.append(float(errors.e_t_normalised))

    return {
        "compared": len(rotations),
        "rotation_deg_max": max(rotations),
        "rotation_deg_median": float(np.median(rotations)),
        "translation_normalised_max": max(translations),
        "translation_normalised_median": float(np.median(translations)),
    }


def _parity_inputs(
    config: dict[str, Any], *, model_name: str, samples: int, seed: int
) -> torch.utils.data.Dataset[Any]:
    """The validation images a model is evaluated on."""
    domain, split = config["dataset"]["val_domain"], config["dataset"]["val_split"]
    dataset_root = resolve_path(config, "dataset_root", repo_root=REPO_ROOT)

    if model_name == "bbox_detector":
        from speedpose.engine.evaluate import _FrameDataset, _load_labels

        labels = _load_labels(config, domain, split, limit=samples)
        return _FrameDataset(labels["image_paths"], int(config["data"]["input_size"]), seed)

    if model_name in ("keypoint_net", "direct_pose"):
        cache_root = resolve_path(config, "crop_cache", repo_root=REPO_ROOT)
        labels_root = resolve_path(config, "keypoint_labels", repo_root=REPO_ROOT)
        return SpeedPlusCrop(
            cache_root / f"{domain}_{split}",
            dataset_root,
            domain,
            split,
            heatmap_size=config["model"].get("heatmap_size", 64),
            heatmap_sigma=config["loss"].get("heatmap_sigma", 2.0),
            augmentation="a0",
            crop_size=config["crop"]["size"],
            margin_eval=config["crop"]["margin_eval"],
            labels_path=labels_root / f"{domain}_{split}.npz",
            seed=seed,
        )

    raise ValueError(f"no parity input source defined for model {model_name!r}")


def measure_tensor_parity(
    *,
    config: dict[str, Any],
    checkpoint: str | Path,
    onnx_fp32: str | Path,
    onnx_fp16: str | Path | None = None,
    samples: int = 512,
    provider: str = "CUDAExecutionProvider",
) -> dict[str, Any]:
    """Compare the output tensors of any exported model, and the poses of the direct head."""
    import onnxruntime as ort

    from speedpose.export.to_onnx import MODEL_IO

    if samples < 200:
        raise ValueError(f"need at least 200 samples, got {samples}")

    model_name = config["model"]["name"]
    output_names = list(MODEL_IO[model_name][1])

    verified = resolve_providers((provider,), onnx_path=onnx_fp32)
    if provider not in verified:
        raise ValueError(f"{provider} could not be constructed")

    model, _ = load_ema_model(checkpoint, expected_model=model_name)
    device = torch.device(
        "cuda" if provider in DEVICE_PROVIDERS and torch.cuda.is_available() else "cpu"
    )
    model = model.to(device).eval()

    seed = int(config["runtime"]["seed"])
    dataset = _parity_inputs(config, model_name=model_name, samples=samples, seed=seed)
    if samples > len(dataset):
        raise ValueError(f"requested {samples} samples but the split has {len(dataset)}")

    loader = DataLoader(
        Subset(dataset, range(samples)),
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["runtime"]["num_workers"],
        pin_memory=bool(config["runtime"]["pin_memory"]) and device.type == "cuda",
        worker_init_fn=worker_init_fn,
    )

    sessions: dict[str, Any] = {
        "ort_fp32": ort.InferenceSession(str(onnx_fp32), providers=[provider])
    }
    if onnx_fp16 is not None:
        sessions["ort_fp16"] = ort.InferenceSession(str(onnx_fp16), providers=[provider])

    backends = ["torch_fp32", *sessions]
    collected: dict[str, dict[str, list[NDArray[Any]]]] = {
        name: {key: [] for key in output_names} for name in backends
    }

    with torch.no_grad():
        for batch in loader:
            # The detector dataset yields tensors, the crop dataset dicts.
            images = batch if isinstance(batch, torch.Tensor) else batch["image"]
            outputs = model(images.to(device, non_blocking=True))
            if isinstance(outputs, torch.Tensor):
                outputs = (outputs,)
            for key, value in zip(output_names, outputs, strict=True):
                collected["torch_fp32"][key].append(value.float().cpu().numpy())

            numpy_images = images.numpy()
            for name, session in sessions.items():
                feed = numpy_images.astype(
                    np.float16 if name.endswith("fp16") else np.float32, copy=False
                )
                run = session.run(output_names, {"images": feed})
                for key, value in zip(output_names, run, strict=True):
                    collected[name][key].append(np.asarray(value, dtype=np.float32))

    stacked = {
        name: {key: np.concatenate(values) for key, values in outputs.items()}
        for name, outputs in collected.items()
    }

    record: dict[str, Any] = {
        "run": config["run_name"],
        "model": model_name,
        "checkpoint": str(checkpoint),
        "domain": config["dataset"]["val_domain"],
        "split": config["dataset"]["val_split"],
        "samples": samples,
        "provider": provider,
        "onnx_fp32": str(onnx_fp32),
        "onnx_fp16": None if onnx_fp16 is None else str(onnx_fp16),
        "outputs": output_names,
        "tolerances": PARITY_TOLERANCES,
        "tensor_parity": {},
        "pose_parity": {},
    }

    reference = stacked["torch_fp32"]
    for name in sessions:
        record["tensor_parity"][name] = {
            key: _difference_stats(reference[key], stacked[name][key]) for key in output_names
        }
        if model_name == "direct_pose":
            record["pose_parity"][name] = _direct_pose_delta(reference, stacked[name])

    if device.type == "cuda":
        record["tf32_ablation"] = tf32_ablation(
            model=model,
            dataset=dataset,
            onnx_fp32=onnx_fp32,
            samples=min(192, samples),
            output_names=tuple(output_names),
        )

    record["tolerance_check"] = _check_tolerances(record)
    return record
