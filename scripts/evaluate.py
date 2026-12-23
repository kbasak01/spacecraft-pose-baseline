"""Evaluate one checkpoint on one domain and write results/{run}/{domain}.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from speedpose.config import load_config, resolve_path
from speedpose.engine.evaluate import evaluate_detector, evaluate_domain

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", required=True, help="Run config the checkpoint was trained with"
    )
    parser.add_argument("--domain", required=True, choices=["synthetic", "lightbox", "sunlamp"])
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint to evaluate")
    parser.add_argument(
        "--crop-source",
        choices=["gt_crop", "pipeline_gt_crop", "predicted_crop"],
        default="gt_crop",
        help=(
            "gt_crop: ground-truth box, cached crops; pipeline_gt_crop: ground-truth box, crops "
            "from the full frame; predicted_crop: the detector's box, end to end"
        ),
    )
    parser.add_argument(
        "--detector-checkpoint", default=None, help="Required for --crop-source predicted_crop"
    )
    parser.add_argument("--out", default=None, help="Results JSON path; defaults under results/")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N samples; needs --out outside results/",
    )
    return parser


def main() -> int:
    """Evaluate and write the results."""
    args = build_parser().parse_args()
    config = load_config(
        REPO_ROOT / args.config if not Path(args.config).is_absolute() else args.config
    )

    is_detector = config["model"]["name"] == "bbox_detector"
    default_name = "detector" if is_detector else config["run_name"]
    stem = (
        args.domain
        if is_detector or args.crop_source == "gt_crop"
        else (f"{args.domain}_{args.crop_source}")
    )
    results_root = resolve_path(config, "results_root", repo_root=REPO_ROOT)
    output = Path(args.out) if args.out else results_root / default_name / f"{stem}.json"

    if args.limit is not None:
        if args.limit < 1:
            raise ValueError(f"--limit must be at least 1; got {args.limit}")
        if not args.out:
            raise ValueError("--limit needs an explicit --out")
        if output.resolve().is_relative_to(results_root.resolve()):
            raise ValueError(f"--limit refuses to write inside {results_root}")

    if is_detector:
        if args.detector_checkpoint is not None:
            raise ValueError("pass the detector as --checkpoint to evaluate it alone")
        results = evaluate_detector(
            checkpoint=args.checkpoint,
            config=config,
            domain=args.domain,
            output_path=output,
            limit=args.limit,
        )
        summary_keys = (
            "run",
            "domain",
            "bbox_samples",
            "bbox_iou",
            "bbox_iou_mean",
            "bbox_iou_p05",
            "bbox_iou_below_0.5_rate",
            "bbox_centre_error_px_median",
            "bbox_scale_ratio_median",
            "crop_box_bbox_iou",
        )
    else:
        results = evaluate_domain(
            checkpoint=args.checkpoint,
            config=config,
            domain=args.domain,
            crop_source=args.crop_source,
            output_path=output,
            detector_checkpoint=args.detector_checkpoint,
            limit=args.limit,
        )
        summary_keys = (
            "run",
            "domain",
            "crop_source",
            "count",
            "pixel_error_space",
            "pixel_error_mean",
            "e_pose_mean",
            "e_pose_median",
            "e_r_mean",
            "e_t_mean",
            "e_pose_capped_mean",
            "outlier_rate",
            "pnp_failures",
            "bbox_iou",
        )

    print(f"wrote {output}")
    print(json.dumps({key: results[key] for key in summary_keys if key in results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
