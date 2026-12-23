"""Train the detector, the keypoint network or the direct pose head."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from speedpose.config import load_config, resolve_path
from speedpose.engine.train import TrainConfig, run_training

REPO_ROOT = Path(__file__).resolve().parents[1]

_SMOKE_OVERRIDES: dict[str, dict[str, Any]] = {
    "runtime": {"num_workers": 0, "pin_memory": False},
    "train": {"batch_size": 2, "epochs": 1, "ema_warmup_steps": 2, "val_interval": 1},
}


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Run config, e.g. configs/keypoint_a1.yaml")
    parser.add_argument(
        "--smoke", action="store_true", help="One CPU-sized epoch on assets/sample, no dataset"
    )
    parser.add_argument(
        "--overfit-batch", action="store_true", help="Sanity check: fit a single batch"
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Hard step cap")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    parser.add_argument("--seed", type=int, default=None, help="Override the config seed")
    parser.add_argument(
        "--output-dir", default=None, help="Run directory; defaults to runs/{run_name}"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs")
    parser.add_argument(
        "--limit-train-samples",
        type=int,
        default=None,
        help="Train on a seeded random subset of this many samples",
    )
    parser.add_argument(
        "--limit-val-samples",
        type=int,
        default=None,
        help="Validate on a seeded random subset of this many samples",
    )
    return parser


def build_sample_run(config: dict[str, Any], workspace: Path) -> dict[str, Path]:
    """Build labels and crop caches from `assets/sample` for the `--smoke` run.

    The sample has real SPEED+ labels and generated images.
    """
    from build_keypoint_labels import build_split_labels
    from speedpose.data.crop_cache import build_crop_cache
    from speedpose.data.speedplus import load_split
    from speedpose.geometry.camera import load_camera
    from speedpose.geometry.conventions import load_convention
    from speedpose.geometry.projection import load_wireframe

    sample = REPO_ROOT / "assets" / "sample"
    intrinsics = load_camera(sample / "camera.json")
    wireframe = load_wireframe(resolve_path(config, "wireframe", repo_root=REPO_ROOT))
    convention = load_convention(resolve_path(config, "pose_convention", repo_root=REPO_ROOT))

    labels_root = workspace / "labels"
    cache_root = workspace / "cache"
    labels_root.mkdir(parents=True, exist_ok=True)

    needs_crop_cache = config["model"]["name"] != "bbox_detector"
    domain = config["dataset"]["train_domain"]
    for split in (config["dataset"]["train_split"], config["dataset"]["val_split"]):
        labels = build_split_labels(sample, domain, split, wireframe, intrinsics, convention)
        labels_path = labels_root / f"{domain}_{split}.npz"
        np.savez(labels_path, **labels)

        if not needs_crop_cache:
            continue

        build_crop_cache(
            load_split(sample, domain, split),
            labels["keypoints_2d"].astype(np.float64),
            labels["visible"],
            labels["range_m"],
            cache_root / f"{domain}_{split}",
            crop_size=config["crop"]["cache_size"],
            margin=config["crop"]["cache_margin"],
            image_size=(intrinsics.width, intrinsics.height),
            labels_path=labels_path,
            workers=1,
            chunk_size=4,
        )

    return {"dataset_root": sample, "cache_root": cache_root, "labels_root": labels_root}


def _merge(config: dict[str, Any], overrides: dict[str, dict[str, Any]]) -> None:
    """Apply nested overrides to a config in place."""
    for block, values in overrides.items():
        config.setdefault(block, {}).update(values)


def main() -> int:
    """Run training."""
    args = build_parser().parse_args()
    config = load_config(
        REPO_ROOT / args.config if not Path(args.config).is_absolute() else args.config
    )

    seed = args.seed if args.seed is not None else config["runtime"]["seed"]
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs

    run_name = config["run_name"]
    overrides: dict[str, Path] = {}
    workspace: tempfile.TemporaryDirectory[str] | None = None

    if args.smoke:
        _merge(config, _SMOKE_OVERRIDES)
        config["augmentation"]["level"] = "a0"
        workspace = tempfile.TemporaryDirectory(prefix="speedpose-smoke-")
        overrides = build_sample_run(config, Path(workspace.name))
        run_name = f"{run_name}_smoke"

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else resolve_path(config, "output_root", repo_root=REPO_ROOT) / run_name
    )

    train_config = TrainConfig(
        raw=config,
        output_dir=output_dir,
        seed=seed,
        max_steps=args.max_steps,
        overfit_batch=args.overfit_batch,
        resume=Path(args.resume) if args.resume else None,
        limit_train_samples=args.limit_train_samples,
        limit_val_samples=args.limit_val_samples,
        dataset_root=overrides.get("dataset_root"),
        cache_root=overrides.get("cache_root"),
        labels_root=overrides.get("labels_root"),
        pretrained=False if args.smoke else None,
    )

    try:
        outcome = run_training(train_config)
    finally:
        if workspace is not None:
            workspace.cleanup()

    print(
        json.dumps(
            {
                "run": run_name,
                "best_checkpoint": str(outcome.best_checkpoint),
                "best_val_e_pose": outcome.best_val_e_pose,
                "epochs_completed": outcome.epochs_completed,
                "final_train_loss": outcome.final_train_loss,
                "peak_gpu_memory_gb": round(outcome.peak_gpu_memory_bytes / 1e9, 3),
                "wall_clock_seconds": round(outcome.wall_clock_seconds, 1),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
