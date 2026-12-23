"""Write results/TABLES.md and results/domain_gap.json from the JSON files in results/."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

RUNS = (
    ("keypoint_a0", "Keypoints A0"),
    ("keypoint_a1", "Keypoints A1"),
    ("keypoint_a2", "Keypoints A2"),
    ("direct_regression_a0", "Direct A0"),
    ("direct_regression_a1", "Direct A1"),
    ("direct_regression_a2", "Direct A2"),
)
DOMAINS = ("synthetic", "lightbox", "sunlamp")
HIL_DOMAINS = ("lightbox", "sunlamp")
CROP_SOURCES = ("gt_crop", "pipeline_gt_crop", "predicted_crop")
EXPORTS = ("detector", "keypoint_a1", "keypoint_a2", "direct_regression_a1")
STAGES = ("preprocess", "detect", "crop", "keypoints", "pnp", "postprocess")
PROVIDERS = {
    "TensorrtExecutionProvider": "TensorRT",
    "CUDAExecutionProvider": "CUDA",
    "CPUExecutionProvider": "CPU",
    "PyTorchEager-CUDA": "PyTorch (CUDA)",
}

# Shown where a quantity does not exist.
MISSING = "-"


def results_path(results_root: Path, run: str, domain: str, crop_source: str) -> Path:
    """The results file of one (run, domain, crop source)."""
    stem = domain if crop_source == "gt_crop" else f"{domain}_{crop_source}"
    return results_root / run / f"{stem}.json"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _format(value: Any, digits: int, *, scale: float = 1.0) -> str:
    if value is None or not math.isfinite(float(value)):
        return MISSING
    return f"{float(value) * scale:.{digits}f}"


def _table(header: list[str], rows: list[list[str]], *, left: int) -> list[str]:
    """A Markdown table whose first `left` columns are left-aligned."""
    rule = ["---"] * left + ["---:"] * (len(header) - left)
    return ["| " + " | ".join(row) + " |" for row in (header, rule, *rows)]


def collect(results_root: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Every evaluation result, keyed by (run, domain, crop source)."""
    return {
        (run, domain, crop_source): _read(path)
        for run, _ in RUNS
        for domain in DOMAINS
        for crop_source in CROP_SOURCES
        if (path := results_path(results_root, run, domain, crop_source)).is_file()
    }


def pose_table(rows: dict[tuple[str, str, str], dict[str, Any]]) -> list[str]:
    """Pose errors of every run."""
    header = [
        "Run",
        "Domain",
        "Crop",
        "N",
        "Solved",
        "Outliers",
        "E_R mean / median [deg]",
        "E_t mean / median [m]",
        "E_pose mean [rad]",
        "E_pose* mean [rad]",
        "E_pose capped [rad]",
        "Keypoint error [px]",
    ]
    labels = dict(RUNS)
    body = []
    for (run, domain, crop_source), row in rows.items():
        pixel = _format(row.get("pixel_error_mean"), 2)
        if pixel != MISSING:
            pixel += f" ({row['pixel_error_space'].replace('_', ' ')})"
        degrees = 180.0 / math.pi
        body.append(
            [
                labels[run],
                domain,
                crop_source,
                str(row["count"]),
                _format(row["solved_rate"], 2, scale=100.0) + " %",
                _format(row["outlier_rate"], 2, scale=100.0) + " %",
                f"{_format(row['e_r_mean'], 3, scale=degrees)} / "
                f"{_format(row['e_r_median'], 3, scale=degrees)}",
                f"{_format(row['e_t_mean'], 4)} / {_format(row['e_t_median'], 4)}",
                _format(row["e_pose_mean"], 4),
                _format(row.get("e_pose_hil_mean") if domain in HIL_DOMAINS else None, 4),
                _format(row["e_pose_capped_mean"], 4),
                pixel,
            ]
        )
    return _table(header, body, left=3)


def compute_gaps(rows: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, Any]:
    """Ratio of each HIL result to the same run's synthetic result."""
    metrics = ("e_pose_capped_mean", "e_pose_mean", "pixel_error_mean", "outlier_rate")
    gaps = []
    for (run, domain, crop_source), row in rows.items():
        reference = rows.get((run, "synthetic", crop_source))
        if domain not in HIL_DOMAINS or reference is None:
            continue
        for metric in metrics:
            value, base = row.get(metric), reference.get(metric)
            if value is None or not base:
                continue
            gaps.append(
                {
                    "run": run,
                    "crop_source": crop_source,
                    "domain": domain,
                    "metric": metric,
                    "synthetic_value": float(base),
                    "domain_value": float(value),
                    "ratio": float(value) / float(base),
                }
            )
    return {"gaps": gaps}


def gap_table(gaps: dict[str, Any]) -> list[str]:
    """The domain gap in capped E_pose."""
    body = [
        [
            gap["run"],
            gap["crop_source"],
            gap["domain"],
            f"{gap['synthetic_value']:.4f}",
            f"{gap['domain_value']:.4f}",
            f"{gap['ratio']:.2f}",
        ]
        for gap in gaps["gaps"]
        if gap["metric"] == "e_pose_capped_mean"
    ]
    return _table(["Run", "Crop", "Domain", "Synthetic", "HIL", "Ratio"], body, left=3)


def detector_table(results_root: Path) -> list[str]:
    """Box quality of the detector."""
    body = []
    for domain in DOMAINS:
        path = results_root / "detector" / f"{domain}.json"
        if not path.is_file():
            continue
        row = _read(path)
        body.append(
            [
                domain,
                str(int(row["bbox_samples"])),
                _format(row["bbox_iou"], 3),
                _format(row["bbox_iou_mean"], 3),
                _format(row["bbox_iou_p05"], 3),
                _format(row["bbox_iou_below_0.5_rate"], 2, scale=100.0) + " %",
                _format(row["bbox_centre_error_px_median"], 1),
            ]
        )
    header = [
        "Domain",
        "N",
        "IoU median",
        "IoU mean",
        "IoU p05",
        "IoU < 0.5",
        "Centre error median [px]",
    ]
    return _table(header, body, left=1)


def latency_table(results_root: Path) -> list[str]:
    """Latency per model, precision, provider and batch size."""
    body = []
    for model in EXPORTS:
        for precision in ("fp32", "fp16"):
            path = results_root / "latency" / f"{model}_{precision}.json"
            if not path.is_file():
                continue
            for row in _read(path)["rows"]:
                body.append(
                    [
                        model,
                        precision,
                        PROVIDERS[row["provider"]],
                        str(row["batch_size"]),
                        *(_format(row[key], 3) for key in ("p50_ms", "p90_ms", "p99_ms", "max_ms")),
                        _format(row["h2d_ms"], 3),
                        _format(row["d2h_ms"], 3),
                    ]
                )
    header = ["Model", "Precision", "Provider", "Batch", "p50", "p90", "p99", "max", "H2D", "D2H"]
    return _table(header, body, left=3)


def parity_table(results_root: Path) -> list[str]:
    """Largest PyTorch-to-ONNX-Runtime differences per exported model."""
    body = []
    for model in EXPORTS:
        path = results_root / f"onnx_parity_{model}.json"
        if not path.is_file():
            continue
        record = _read(path)
        no_tf32 = record["tf32_ablation"]["cells"]["torch_tf32=False|ort_tf32=False"]
        for precision in ("fp32", "fp16"):
            tensors = record["tensor_parity"][f"ort_{precision}"]
            pose = record["pose_parity"].get(f"ort_{precision}", {})
            worst = max(stats["max"] for stats in no_tf32.values()) if precision == "fp32" else None
            body.append(
                [
                    model,
                    precision,
                    f"{max(stats['max'] for stats in tensors.values()):.4g}",
                    MISSING if worst is None else f"{worst:.4g}",
                    _format(pose.get("rotation_deg_max"), 4),
                    _format(pose.get("translation_normalised_max"), 5),
                ]
            )
    header = [
        "Model",
        "Precision",
        "Tensor",
        "Tensor, TF32 off",
        "Rotation [deg]",
        "Translation / range",
    ]
    return _table(header, body, left=2)


def frame_budget_table(results_root: Path) -> list[str]:
    """Time per pipeline stage and frame."""
    path = results_root / "frame_budget.json"
    if not path.is_file():
        return []
    budget = _read(path)
    body = [
        [
            backend,
            *(_format(row[f"{stage}_p50_ms"], 2) for stage in STAGES),
            _format(row["total_p50_ms"], 2),
            _format(row["total_p99_ms"], 2),
            _format(row["pnp_p99_ms"], 2),
        ]
        for backend, row in budget.items()
        if isinstance(row, dict)
    ]
    return _table(["Backend", *STAGES, "total p50", "total p99", "pnp p99"], body, left=1)


def build(results_root: Path) -> tuple[str, dict[str, Any]]:
    """Return the Markdown document and the domain-gap record."""
    rows = collect(results_root)
    gaps = compute_gaps(rows)
    lines = [
        "# Results",
        "",
        "Generated by `python scripts/make_tables.py`.",
        "",
        "## Pose error",
        "",
        "`E_pose = E_R + E_t / ||t_gt||` in radians. The means and medians cover solved samples only.",
        "`E_pose capped` covers all samples: the normalised translation error is capped at 1 and a",
        "failed solve scores pi + 1. `E_pose*` sets errors below the TRON calibration limits to zero.",
        "`gt_crop` and `pipeline_gt_crop` use the ground-truth box; `predicted_crop` is end to end.",
        "The direct regression head always outputs a pose, so its capped error never includes a",
        "failure penalty and is not comparable with the keypoint rows.",
        "",
        *pose_table(rows),
        "",
        "## Domain gap in capped E_pose",
        "",
        *gap_table(gaps),
        "",
        "## Detector",
        "",
        *detector_table(results_root),
        "",
        "## Latency [ms]",
        "",
        "RTX A4000, 50 warmup and 500 timed iterations. H2D and D2H are the median copies to and from",
        "the device. The PyTorch rows start from a tensor on the device.",
        "",
        *latency_table(results_root),
        "",
        "## Time per frame, end to end [ms]",
        "",
        "p50 per stage over 64 synthetic validation frames, with keypoint_a1 and the detector.",
        "",
        *frame_budget_table(results_root),
        "",
        "## ONNX parity",
        "",
        "Largest difference between PyTorch and ONNX Runtime (CUDA) on 512 synthetic validation",
        "images. Both default to TF32 convolutions; the TF32-off column is plain fp32 on both sides, on",
        "192 images. The tensor columns of the keypoint models are dominated by the coordinates, in",
        "crop pixels.",
        "",
        *parity_table(results_root),
        "",
    ]
    return "\n".join(lines), gaps


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", default="results", help="Directory of results JSONs")
    parser.add_argument("--out", default=None, help="Output path; defaults to TABLES.md there")
    return parser


def main() -> int:
    """Write the tables."""
    args = build_parser().parse_args()
    results_root = Path(args.results_dir)
    if not results_root.is_absolute():
        results_root = REPO_ROOT / results_root

    document, gaps = build(results_root)
    out = Path(args.out) if args.out else results_root / "TABLES.md"
    out.write_text(document, encoding="utf-8")
    gap_path = out.with_name("domain_gap.json")
    gap_path.write_text(json.dumps(gaps, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} and {gap_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
