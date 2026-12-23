"""Export a checkpoint to ONNX (fp32, optionally fp16) and compare it with PyTorch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from speedpose.config import load_config
from speedpose.export.parity import measure_parity, measure_tensor_parity
from speedpose.export.to_onnx import (
    export_model,
    load_ema_model,
    spec_for_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", required=True, help="Run config the checkpoint was trained with"
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint to export (EMA weights)")
    parser.add_argument("--out", required=True, help="Destination .onnx path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--fp16", action="store_true", help="Also emit an fp16 variant")
    parser.add_argument(
        "--summary-dir", default=None, help="Where --verify writes its JSON (default: results/)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare with PyTorch on validation images and write onnx_parity_{run}.json",
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=512,
        help="Validation images used by --verify (at least 200)",
    )
    parser.add_argument(
        "--verify-provider",
        default="CUDAExecutionProvider",
        help="Execution provider for --verify",
    )
    return parser


def _fp16_path(out: Path) -> Path:
    """`model.onnx` -> `model_fp16.onnx`."""
    return out.with_name(f"{out.stem}_fp16{out.suffix}")


def main() -> int:
    """Export the graph."""
    args = build_parser().parse_args()

    out = Path(args.out)
    summary_dir = Path(args.summary_dir) if args.summary_dir else REPO_ROOT / "results"
    summary_dir.mkdir(parents=True, exist_ok=True)

    model, stored = load_ema_model(args.checkpoint)

    requested = load_config(args.config)
    if requested["model"]["name"] != stored["model"]["name"]:
        raise ValueError(
            f"--config names a {requested['model']['name']!r} model but {args.checkpoint} holds a "
            f"{stored['model']['name']!r} one"
        )
    if requested.get("run_name") != stored.get("run_name"):
        raise ValueError(
            f"--config is run {requested.get('run_name')!r} but the checkpoint is from "
            f"{stored.get('run_name')!r}"
        )

    spec = spec_for_config(stored, output_path=out, opset=args.opset, half_precision=False)
    export_model(model, spec)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if args.fp16:
        # `export_model` halves the module in place, so load a fresh one.
        half_model, _ = load_ema_model(args.checkpoint)
        half_out = _fp16_path(out)
        half_spec = spec_for_config(
            stored, output_path=half_out, opset=args.opset, half_precision=True
        )
        export_model(half_model, half_spec)
        print(f"wrote {half_out} ({half_out.stat().st_size / 1e6:.1f} MB)")

    if args.verify:
        verify = (
            measure_parity if stored["model"]["name"] == "keypoint_net" else measure_tensor_parity
        )
        record = verify(
            config=stored,
            checkpoint=args.checkpoint,
            onnx_fp32=out,
            onnx_fp16=_fp16_path(out) if args.fp16 else None,
            samples=args.verify_samples,
            provider=args.verify_provider,
        )
        parity_path = summary_dir / f"onnx_parity_{stored['run_name']}.json"
        parity_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {parity_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
