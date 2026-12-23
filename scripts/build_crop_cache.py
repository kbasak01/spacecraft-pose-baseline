"""Build the crop cache of one split from the ground-truth boxes."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from speedpose.config import load_config, resolve_path
from speedpose.data.crop_cache import DEFAULT_WORKERS, build_crop_cache, default_cache_dir
from speedpose.data.speedplus import load_split

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml", help="Config with crop settings")
    parser.add_argument("--domain", required=True, choices=["synthetic", "lightbox", "sunlamp"])
    parser.add_argument("--split", required=True, choices=["train", "validation", "test"])
    parser.add_argument("--out", default=None, help="Cache directory; defaults to paths.crop_cache")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="Parallel encode workers"
    )
    parser.add_argument(
        "--allow-eval-domain",
        action="store_true",
        help="Allow lightbox and sunlamp, for the evaluation with ground-truth boxes",
    )
    return parser


def main() -> int:
    """Build the cache for one (domain, split)."""
    args = build_parser().parse_args()
    config = load_config(REPO_ROOT / args.config)

    if args.domain in config["dataset"]["test_domains"] and not args.allow_eval_domain:
        raise SystemExit(
            f"{args.domain} is a test domain, so its boxes come from test labels; pass "
            "--allow-eval-domain to cache it for the ground-truth-box evaluation"
        )

    dataset_root = resolve_path(config, "dataset_root", repo_root=REPO_ROOT)
    labels_dir = resolve_path(config, "keypoint_labels", repo_root=REPO_ROOT)
    cache_root = (
        Path(args.out) if args.out else resolve_path(config, "crop_cache", repo_root=REPO_ROOT)
    )

    index = load_split(dataset_root, args.domain, args.split)
    labels_path = labels_dir / f"{args.domain}_{args.split}.npz"
    if not labels_path.is_file():
        raise SystemExit(
            f"missing labels: {labels_path}. Run scripts/build_keypoint_labels.py first."
        )
    labels = np.load(labels_path, allow_pickle=False)

    label_names = [str(name) for name in labels["filenames"]]
    index_names = [sample.filename for sample in index.samples]
    if label_names != index_names:
        raise ValueError(
            f"{labels_path} lists {len(label_names)} filenames in a different order from "
            f"{args.domain}/{args.split} ({len(index_names)} samples). Rebuild the labels."
        )

    crop = config["crop"]
    directory = default_cache_dir(cache_root, args.domain, args.split)
    print(f"Building {args.domain}/{args.split}: {len(index)} images -> {directory}")
    print(
        f"  cache_size={crop['cache_size']} cache_margin={crop['cache_margin']} "
        f"workers={args.workers}"
    )

    started = time.perf_counter()
    build_crop_cache(
        index,
        labels["keypoints_2d"].astype(np.float64),
        labels["visible"],
        labels["range_m"].astype(np.float64),
        directory,
        crop_size=int(crop["cache_size"]),
        margin=float(crop["cache_margin"]),
        image_size=(config["dataset"]["image_width"], config["dataset"]["image_height"]),
        labels_path=labels_path,
        workers=args.workers,
    )
    elapsed = time.perf_counter() - started

    usable = np.load(directory / "manifest.npz", allow_pickle=False)["usable"]
    size_gb = (directory / "crops.npy").stat().st_size / 1e9
    print(f"{int(usable.sum())}/{len(index)} usable crops, {size_gb:.2f} GB, {elapsed:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
