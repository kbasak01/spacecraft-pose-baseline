"""ONNX export with named outputs, a dynamic batch axis and static spatial axes.

Normalisation is not part of the graph; the input is a normalised float tensor. The fp16 graphs are
exported from a halved module, so the soft-argmax still runs in fp32.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

__all__ = [
    "FORBIDDEN_OPS",
    "MODEL_IO",
    "ExportSpec",
    "export_model",
    "graph_summary",
    "load_ema_model",
    "spec_for_config",
]

# These break or fall back to a slower path on TensorRT.
FORBIDDEN_OPS = frozenset({"ArgMax", "ArgMin", "TopK", "NonZero"})

# Input and output names per `model.name`.
MODEL_IO: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "bbox_detector": (("images",), ("boxes",)),
    "keypoint_net": (("images",), ("coords", "confidence", "heatmaps")),
    "direct_pose": (("images",), ("quaternion", "translation")),
}

MIN_OPSET = 17


@dataclass(frozen=True)
class ExportSpec:
    """Settings of one export; `input_shape` is (B, C, H, W)."""

    output_path: Path
    input_shape: tuple[int, int, int, int]
    opset: int
    dynamic_batch: bool
    half_precision: bool
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]

    def __init__(
        self,
        *,
        output_path: str | Path,
        input_shape: tuple[int, int, int, int],
        opset: int,
        dynamic_batch: bool,
        half_precision: bool,
        input_names: tuple[str, ...],
        output_names: tuple[str, ...],
    ) -> None:
        if opset < MIN_OPSET:
            raise ValueError(f"opset must be at least {MIN_OPSET}, got {opset}")
        shape = tuple(int(value) for value in input_shape)
        if len(shape) != 4 or any(value <= 0 for value in shape):
            raise ValueError(f"input_shape must be a positive (B, C, H, W), got {input_shape!r}")
        for label, names in (("input_names", input_names), ("output_names", output_names)):
            if not names:
                raise ValueError(f"{label} must not be empty")
            if len(set(names)) != len(names):
                raise ValueError(f"{label} contains a duplicate: {names!r}")

        object.__setattr__(self, "output_path", Path(output_path))
        object.__setattr__(self, "input_shape", shape)
        object.__setattr__(self, "opset", int(opset))
        object.__setattr__(self, "dynamic_batch", bool(dynamic_batch))
        object.__setattr__(self, "half_precision", bool(half_precision))
        object.__setattr__(self, "input_names", tuple(input_names))
        object.__setattr__(self, "output_names", tuple(output_names))


def load_ema_model(
    checkpoint: str | Path, *, expected_model: str | None = None
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a model from its stored config, with the EMA weights. Returns `(model, config)`."""
    from speedpose.engine.train import build_model

    path = Path(checkpoint)
    state = torch.load(path, map_location="cpu", weights_only=False)

    stored = state.get("config")
    if stored is None:
        raise ValueError(f"{path} carries no training config")
    name = stored["model"]["name"]
    if expected_model is not None and name != expected_model:
        raise ValueError(f"{path} holds a {name!r} model but {expected_model!r} was expected")

    ema = state.get("ema")
    if not ema or "shadow" not in ema:
        raise ValueError(f"{path} has no EMA weights")

    model = build_model(stored, pretrained=False)
    model.load_state_dict(ema["shadow"])
    model.eval()
    return model, stored


def spec_for_config(
    config: dict[str, Any],
    *,
    output_path: str | Path,
    opset: int = MIN_OPSET,
    half_precision: bool = False,
    batch: int = 1,
) -> ExportSpec:
    """Build the export spec for a run config, at the input size the model was trained with."""
    name = config["model"]["name"]
    if name not in MODEL_IO:
        raise ValueError(f"model.name {name!r} has no export signature (known: {sorted(MODEL_IO)})")

    if name == "bbox_detector":
        edge = int(config["data"]["input_size"])
    else:
        edge = int(config["crop"]["size"])

    input_names, output_names = MODEL_IO[name]
    return ExportSpec(
        output_path=output_path,
        input_shape=(batch, 1, edge, edge),
        opset=opset,
        dynamic_batch=True,
        half_precision=half_precision,
        input_names=input_names,
        output_names=output_names,
    )


def export_model(model: nn.Module, spec: ExportSpec) -> Path:
    """Export a model to ONNX and check the graph. The fp16 export needs CUDA."""
    import onnx

    model.eval()

    device = torch.device("cpu")
    dtype = torch.float32
    if spec.half_precision:
        if not torch.cuda.is_available():
            raise RuntimeError("the fp16 export needs CUDA")
        device = torch.device("cuda")
        dtype = torch.float16
        model = model.half()
    model = model.to(device)

    example = torch.zeros(spec.input_shape, dtype=dtype, device=device)

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if spec.dynamic_batch:
        dynamic_axes = {name: {0: "batch"} for name in (*spec.input_names, *spec.output_names)}

    spec.output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (example,),
            str(spec.output_path),
            export_params=True,
            opset_version=spec.opset,
            do_constant_folding=True,
            input_names=list(spec.input_names),
            output_names=list(spec.output_names),
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    graph = onnx.load(str(spec.output_path))
    try:
        onnx.checker.check_model(graph)
    except onnx.checker.ValidationError as error:
        raise ValueError(f"onnx.checker rejected {spec.output_path}: {error}") from error

    # The tracer leaves the last axis of `quaternion` symbolic; shape inference resolves it.
    graph = onnx.shape_inference.infer_shapes(graph, strict_mode=True, data_prop=True)
    onnx.save(graph, str(spec.output_path))

    found = FORBIDDEN_OPS.intersection(node.op_type for node in graph.graph.node)
    if found:
        raise ValueError(f"{spec.output_path} contains forbidden ops {sorted(found)}")

    actual_inputs = tuple(item.name for item in graph.graph.input)
    actual_outputs = tuple(item.name for item in graph.graph.output)
    if actual_inputs != spec.input_names or actual_outputs != spec.output_names:
        raise ValueError(
            f"{spec.output_path} has I/O names {actual_inputs} -> {actual_outputs}, expected "
            f"{spec.input_names} -> {spec.output_names}"
        )

    if spec.dynamic_batch:
        for item in (*graph.graph.input, *graph.graph.output):
            axis = item.type.tensor_type.shape.dim[0]
            if not axis.dim_param:
                raise ValueError(
                    f"{spec.output_path}: {item.name} has a fixed batch dimension "
                    f"({axis.dim_value}) despite dynamic_batch being set"
                )

    for item in (*graph.graph.input, *graph.graph.output):
        for position, axis in enumerate(item.type.tensor_type.shape.dim[1:], start=1):
            if axis.dim_param or axis.dim_value <= 0:
                raise ValueError(
                    f"{spec.output_path}: {item.name} axis {position} is dynamic "
                    f"({axis.dim_param or axis.dim_value!r}); only the batch axis may be dynamic"
                )

    return spec.output_path


def graph_summary(onnx_path: str | Path) -> dict[str, Any]:
    """Op counts, inputs, outputs, opset and weight count of an exported graph."""
    import onnx

    graph = onnx.load(str(onnx_path))
    with contextlib.suppress(Exception):  # only refines the reported shapes
        graph = onnx.shape_inference.infer_shapes(graph, strict_mode=False, data_prop=True)
    histogram = Counter(node.op_type for node in graph.graph.node)

    def signature(items: Any) -> list[dict[str, Any]]:
        described = []
        for item in items:
            dims = [
                dim.dim_param if dim.dim_param else dim.dim_value
                for dim in item.type.tensor_type.shape.dim
            ]
            described.append(
                {
                    "name": item.name,
                    "shape": dims,
                    "elem_type": onnx.TensorProto.DataType.Name(item.type.tensor_type.elem_type),
                }
            )
        return described

    return {
        "path": str(onnx_path),
        "opset": max(imp.version for imp in graph.opset_import),
        "ir_version": graph.ir_version,
        "node_count": len(graph.graph.node),
        "initializer_count": len(graph.graph.initializer),
        "op_histogram": dict(sorted(histogram.items())),
        "cast_nodes": histogram.get("Cast", 0),
        "forbidden_ops_present": sorted(FORBIDDEN_OPS.intersection(histogram)),
        "inputs": signature(graph.graph.input),
        "outputs": signature(graph.graph.output),
    }
