"""Check a SPEED+ download: image counts, missing files, split overlap, label ranges, image size."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from speedpose.data.speedplus import load_split
from speedpose.geometry.camera import load_camera

SPLITS = (
    ("synthetic", "train"),
    ("synthetic", "validation"),
    ("lightbox", "test"),
    ("sunlamp", "test"),
)
EXPECTED_COUNTS = {"synthetic": 59_960, "lightbox": 6_740, "sunlamp": 2_791}
EXPECTED_SIZE = "1920x1200"
QUATERNION_NORM_TOLERANCE = 1e-6


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="Dataset root, e.g. data/speedplus")
    parser.add_argument("--json-out", default=None, help="Optional path for the JSON report")
    parser.add_argument("--no-image-scan", action="store_true", help="Skip reading image headers")
    return parser


def collect(root: Path, *, image_scan: bool) -> dict[str, Any]:
    """Measure the dataset under `root`."""
    camera = load_camera(root / "camera.json")
    indexes = {(domain, split): load_split(root, domain, split) for domain, split in SPLITS}
    report: dict[str, Any] = {
        "counts": {},
        "domain_totals": {},
        "intrinsics": {
            "fx": camera.fx,
            "fy": camera.fy,
            "cx": camera.cx,
            "cy": camera.cy,
            "width": camera.width,
            "height": camera.height,
            "distortion": None if camera.distortion is None else camera.distortion.tolist(),
        },
        "image_sizes": {},
        "missing_files": {},
        "orphaned_files": {},
        "quaternion_max_norm_deviation": {},
        "translation_range_m": {},
    }

    for (domain, split), index in indexes.items():
        key = f"{domain}/{split}"
        norms = np.linalg.norm([sample.quaternion for sample in index.samples], axis=1)
        ranges = np.linalg.norm([sample.translation for sample in index.samples], axis=1)
        report["counts"][key] = len(index)
        report["quaternion_max_norm_deviation"][key] = float(np.abs(norms - 1.0).max())
        report["translation_range_m"][key] = {
            "min": float(ranges.min()),
            "median": float(np.median(ranges)),
            "max": float(ranges.max()),
        }

    for domain in EXPECTED_COUNTS:
        own = [index for (name, _), index in indexes.items() if name == domain]
        labelled = frozenset().union(*(index.filenames() for index in own))
        images = sorted((root / domain / "images").iterdir())
        on_disk = {path.name for path in images}
        report["domain_totals"][domain] = sum(len(index) for index in own)
        report["missing_files"][domain] = len(labelled - on_disk)
        report["orphaned_files"][domain] = len(on_disk - labelled)
        if image_scan:
            sizes: Counter[str] = Counter()
            for path in images:
                with Image.open(path) as image:  # reads the header only
                    sizes["x".join(str(edge) for edge in image.size)] += 1
            report["image_sizes"][domain] = dict(sizes)

    train, validation = indexes["synthetic", "train"], indexes["synthetic", "validation"]
    report["train_validation_overlap"] = len(train.filenames() & validation.filenames())
    return report


def problems(report: dict[str, Any]) -> list[str]:
    """Everything in the report that differs from the published dataset."""
    found = [
        f"{domain}: {report['domain_totals'][domain]} labels, expected {expected}"
        for domain, expected in EXPECTED_COUNTS.items()
        if report["domain_totals"][domain] != expected
    ]
    for key in ("missing_files", "orphaned_files"):
        found += [f"{domain}: {count} {key}" for domain, count in report[key].items() if count]
    if report["train_validation_overlap"]:
        found.append(f"{report['train_validation_overlap']} images are in train and validation")
    for key, deviation in report["quaternion_max_norm_deviation"].items():
        if not deviation <= QUATERNION_NORM_TOLERANCE:
            found.append(f"{key}: quaternion norm is off by {deviation:.2e}")
    for domain, sizes in report["image_sizes"].items():
        if set(sizes) != {EXPECTED_SIZE}:
            found.append(f"{domain}: image sizes {sizes}, expected {EXPECTED_SIZE}")
    return found


def main() -> int:
    """Run the checks; the exit code is 1 if anything differs."""
    args = build_parser().parse_args()
    report = collect(Path(args.root), image_scan=not args.no_image_scan)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for key, count in report["counts"].items():
        span = report["translation_range_m"][key]
        print(f"{key:<22} {count:>6} images, range {span['min']:.2f} to {span['max']:.2f} m")
    found = problems(report)
    for line in found:
        print(f"PROBLEM {line}")
    print("dataset ok" if not found else f"{len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
