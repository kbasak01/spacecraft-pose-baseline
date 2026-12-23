"""Latency of the exported models, and of the whole pipeline per frame."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from speedpose.config import load_config, resolve_path
from speedpose.export.bench import (
    MIN_TIMED_ITERS,
    MIN_WARMUP_ITERS,
    benchmark_onnx,
    end_to_end_frame_budget,
    engine_build_seconds,
    provider_node_counts,
    resolve_providers,
)
from speedpose.export.to_onnx import load_ema_model

REPO_ROOT = Path(__file__).resolve().parents[1]

# (name, config, checkpoint) of the models that `--all` benchmarks.
EXPORTS: tuple[tuple[str, str, str], ...] = (
    ("detector", "configs/detector.yaml", "runs/detector/best.pt"),
    ("keypoint_a1", "configs/keypoint_a1.yaml", "runs/keypoint_a1/best.pt"),
    ("keypoint_a2", "configs/keypoint_a2.yaml", "runs/keypoint_a2/best.pt"),
    (
        "direct_regression_a1",
        "configs/direct_regression_a1.yaml",
        "runs/direct_regression_a1/best.pt",
    ),
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--all", action="store_true", help="Benchmark every exported model and provider"
    )
    parser.add_argument("--onnx", default=None, help="Benchmark an arbitrary .onnx file")
    parser.add_argument(
        "--providers", nargs="+", default=["auto"], help="Providers to test, or 'auto'"
    )
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16], help="Batch sweep"
    )
    parser.add_argument("--warmup", type=int, default=50, help="Warmup iterations (at least 50)")
    parser.add_argument("--iters", type=int, default=500, help="Timed iterations (at least 500)")
    parser.add_argument(
        "--frame-budget", action="store_true", help="Also measure the per-stage frame budget"
    )
    parser.add_argument("--json-out", default=None, help="Results JSON path, under results/")
    parser.add_argument(
        "--exports-dir", default="exports", help="Directory holding the exported .onnx files"
    )
    parser.add_argument(
        "--budget-frames", type=int, default=16, help="Distinct frames cycled by the frame budget"
    )
    return parser


def _nvidia_smi(query: str) -> str:
    """Query nvidia-smi for one field."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"
    return out.stdout.strip().splitlines()[0].strip()


def environment_report(verified: tuple[str, ...]) -> dict[str, Any]:
    """Versions, hardware and the providers that could build a session."""
    import onnxruntime as ort

    try:
        import tensorrt

        trt_version = tensorrt.__version__
    except ImportError:
        trt_version = None

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "onnxruntime": ort.__version__,
        "onnxruntime_build_providers": list(ort.get_available_providers()),
        "verified_providers": list(verified),
        "tensorrt": trt_version,
        "gpu_name": _nvidia_smi("name"),
        "driver_version": _nvidia_smi("driver_version"),
        "gpu_memory_total": _nvidia_smi("memory.total"),
    }


def _torch_eager_rows(
    checkpoint: str, batch_sizes: list[int], warmup: int, iters: int
) -> list[dict[str, Any]]:
    """Benchmark the PyTorch model on the GPU."""
    if not torch.cuda.is_available():
        return []

    model, stored = load_ema_model(checkpoint)
    model = model.cuda().eval()
    edge = (
        int(stored["data"]["input_size"])
        if stored["model"]["name"] == "bbox_detector"
        else int(stored["crop"]["size"])
    )

    rows: list[dict[str, Any]] = []
    for batch in batch_sizes:
        example = torch.zeros((batch, 1, edge, edge), device="cuda")
        with torch.no_grad():
            for _ in range(warmup):
                model(example)
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            samples = np.empty(iters, dtype=np.float64)
            for index in range(iters):
                started = time.perf_counter()
                model(example)
                # Without this the timer measures kernel launch, not execution.
                torch.cuda.synchronize()
                samples[index] = (time.perf_counter() - started) * 1e3

        rows.append(
            {
                "provider": "PyTorchEager-CUDA",
                "batch_size": batch,
                "p50_ms": float(np.percentile(samples, 50.0)),
                "p90_ms": float(np.percentile(samples, 90.0)),
                "p99_ms": float(np.percentile(samples, 99.0)),
                "max_ms": float(samples.max()),
                "throughput_fps": batch / (float(np.percentile(samples, 50.0)) / 1e3),
                "h2d_ms": None,
                "d2h_ms": None,
                "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()),
                "warmup_iters": warmup,
                "timed_iters": iters,
            }
        )

    del model
    torch.cuda.empty_cache()
    return rows


def _benchmark_one(
    stem: str,
    onnx_path: Path,
    *,
    providers: tuple[str, ...],
    batch_sizes: list[int],
    warmup: int,
    iters: int,
    checkpoint: str | None,
) -> dict[str, Any]:
    """Benchmark one exported model across all verified providers."""
    rows = benchmark_onnx(
        onnx_path,
        providers=providers,
        batch_sizes=tuple(batch_sizes),
        warmup_iters=warmup,
        timed_iters=iters,
    )

    record: dict[str, Any] = {
        "model": stem,
        "onnx": onnx_path.name,
        "rows": [{**asdict(row), "provider": row.provider} for row in rows],
    }

    record["node_assignment"] = {
        provider: provider_node_counts(onnx_path, provider=provider, batch=1)
        for provider in providers
    }

    if "TensorrtExecutionProvider" in providers:
        cache = onnx_path.parent / f".trt_cold_{stem}"
        record["tensorrt_engine_build_seconds"] = {
            str(batch): engine_build_seconds(onnx_path, batch=batch, cache=cache)
            for batch in batch_sizes[:1]
        }

    if checkpoint is not None:
        record["rows"].extend(_torch_eager_rows(checkpoint, batch_sizes, warmup, iters))

    return record


def _frame_budget(exports_dir: Path, warmup: int, iters: int, frame_count: int) -> dict[str, Any]:
    """Time the pipeline per stage, with PyTorch and with ONNX Runtime on CUDA."""
    import cv2

    from speedpose.data.speedplus import load_split
    from speedpose.export.ort_pipeline import OrtPosePipeline
    from speedpose.pipeline import PosePipeline

    config = load_config(REPO_ROOT / "configs" / "keypoint_a1.yaml")
    dataset_root = resolve_path(config, "dataset_root", repo_root=REPO_ROOT)

    index = load_split(dataset_root, "synthetic", "validation")
    frames = [
        cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
        for sample in index.samples[:frame_count]
    ]
    if any(frame is None for frame in frames):
        raise RuntimeError("failed to read a validation frame for the frame budget")

    shared = {
        "config": config,
        "detector_checkpoint": REPO_ROOT / "runs" / "detector" / "best.pt",
        "keypoint_checkpoint": REPO_ROOT / "runs" / "keypoint_a1" / "best.pt",
        "dataset_root": dataset_root,
    }

    budgets: dict[str, Any] = {
        "frames": len(frames),
        "domain": "synthetic",
        "split": "validation",
        "arm": "predicted_crop (end to end, no ground-truth box)",
    }

    torch_pipeline = PosePipeline(**shared)
    budgets["pytorch"] = end_to_end_frame_budget(
        config={"pipeline": torch_pipeline, "frames": frames, "warmup": warmup, "iters": iters}
    )
    del torch_pipeline
    torch.cuda.empty_cache()

    for precision in ("fp32", "fp16"):
        suffix = "" if precision == "fp32" else "_fp16"
        ort_pipeline = OrtPosePipeline(
            keypoint_onnx=exports_dir / f"keypoint_a1{suffix}.onnx",
            detector_onnx=exports_dir / f"detector{suffix}.onnx",
            provider="CUDAExecutionProvider",
            **shared,
        )
        budgets[f"onnxruntime_cuda_{precision}"] = end_to_end_frame_budget(
            config={"pipeline": ort_pipeline, "frames": frames, "warmup": warmup, "iters": iters}
        )
        del ort_pipeline
        torch.cuda.empty_cache()

    return budgets


def main() -> int:
    """Run the benchmark."""
    args = build_parser().parse_args()

    if args.warmup < MIN_WARMUP_ITERS or args.iters < MIN_TIMED_ITERS:
        raise ValueError(
            f"need warmup >= {MIN_WARMUP_ITERS} and iters >= "
            f"{MIN_TIMED_ITERS}; got {args.warmup} and {args.iters}"
        )

    exports_dir = Path(args.exports_dir)
    if not exports_dir.is_absolute():
        exports_dir = REPO_ROOT / exports_dir

    verified = resolve_providers(tuple(args.providers))
    if not verified:
        raise RuntimeError("no execution provider could be constructed; nothing can be measured")
    print(f"verified execution providers: {list(verified)}")

    out_dir = REPO_ROOT / "results" / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "environment.json").write_text(
        json.dumps(environment_report(verified), indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_dir / 'environment.json'}")

    if args.onnx is not None:
        path = Path(args.onnx)
        record = _benchmark_one(
            path.stem,
            path,
            providers=verified,
            batch_sizes=args.batch_sizes,
            warmup=args.warmup,
            iters=args.iters,
            checkpoint=None,
        )
        destination = Path(args.json_out) if args.json_out else out_dir / f"{path.stem}.json"
        destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {destination}")
        return 0

    if args.all:
        for stem, _config, checkpoint in EXPORTS:
            for precision in ("fp32", "fp16"):
                suffix = "" if precision == "fp32" else "_fp16"
                path = exports_dir / f"{stem}{suffix}.onnx"
                if not path.is_file():
                    print(f"skip {path}: not exported (run `make export`)")
                    continue
                print(f"benchmarking {path.name} ...")
                record = _benchmark_one(
                    f"{stem}_{precision}",
                    path,
                    providers=verified,
                    batch_sizes=args.batch_sizes,
                    warmup=args.warmup,
                    iters=args.iters,
                    checkpoint=str(REPO_ROOT / checkpoint) if precision == "fp32" else None,
                )
                destination = out_dir / f"{stem}_{precision}.json"
                destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                print(f"wrote {destination}")

    if args.frame_budget or args.all:
        print("measuring the end-to-end frame budget ...")
        budget = _frame_budget(exports_dir, args.warmup, args.iters, args.budget_frames)
        destination = REPO_ROOT / "results" / "frame_budget.json"
        destination.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {destination}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
