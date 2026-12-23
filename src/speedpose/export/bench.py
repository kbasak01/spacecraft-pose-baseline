"""Latency benchmarks for ONNX Runtime and for the full per-frame pipeline.

`onnxruntime.get_available_providers()` lists what the binary was built with. A provider whose
libraries fail to load silently falls back to the CPU, so `resolve_providers` builds a session and
checks which provider it reports.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DEVICE_PROVIDERS",
    "MIN_TIMED_ITERS",
    "MIN_WARMUP_ITERS",
    "LatencyStats",
    "benchmark_onnx",
    "end_to_end_frame_budget",
    "provider_node_counts",
    "resolve_providers",
]

# `benchmark_onnx` refuses to run with fewer iterations.
MIN_WARMUP_ITERS = 50
MIN_TIMED_ITERS = 500

_KNOWN_PROVIDERS = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)

# Providers that run on the GPU.
DEVICE_PROVIDERS = frozenset({"TensorrtExecutionProvider", "CUDAExecutionProvider"})


@dataclass(frozen=True)
class LatencyStats:
    """Latency of one (model, provider, batch size), with copies to and from the device apart.

    `peak_gpu_memory_bytes` is device-wide, since ONNX Runtime reports no figure per session.
    """

    provider: str
    batch_size: int
    p50_ms: float
    p90_ms: float
    p99_ms: float
    max_ms: float
    throughput_fps: float
    h2d_ms: float
    d2h_ms: float
    peak_gpu_memory_bytes: int
    warmup_iters: int
    timed_iters: int


def _preload() -> None:
    """Load the CUDA and TensorRT libraries from site-packages, where ONNX Runtime does not look."""
    import ctypes

    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    try:
        import tensorrt_libs
    except ImportError:
        return

    library_dir = Path(tensorrt_libs.__file__).parent
    for pattern in ("libnvinfer.so.*", "libnvonnxparser.so.*", "libnvinfer_plugin.so.*"):
        for candidate in sorted(library_dir.glob(pattern)):
            if "builder_resource" in candidate.name:
                continue
            try:
                ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue


def _percentiles(samples: NDArray[np.float64]) -> dict[str, float]:
    """Percentiles and maximum of a latency sample."""
    return {
        "p50_ms": float(np.percentile(samples, 50.0)),
        "p90_ms": float(np.percentile(samples, 90.0)),
        "p99_ms": float(np.percentile(samples, 99.0)),
        "max_ms": float(samples.max()),
    }


def _device_memory_used() -> int:
    """Device-wide GPU memory in use, in bytes."""
    import torch

    if not torch.cuda.is_available():
        return 0
    free, total = torch.cuda.mem_get_info()
    return int(total - free)


def _provider_options(
    provider: str, *, batch: int, input_shape: tuple[int, ...], cache: Path
) -> dict[str, Any]:
    """Provider options; TensorRT gets a shape profile pinned to the batch size."""
    if provider != "TensorrtExecutionProvider":
        return {}

    shape = "x".join(str(dim) for dim in (batch, *input_shape[1:]))
    cache.mkdir(parents=True, exist_ok=True)
    return {
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache),
        "trt_profile_min_shapes": f"images:{shape}",
        "trt_profile_opt_shapes": f"images:{shape}",
        "trt_profile_max_shapes": f"images:{shape}",
    }


def resolve_providers(
    requested: tuple[str, ...] | list[str],
    *,
    onnx_path: str | Path | None = None,
) -> tuple[str, ...]:
    """The subset of `requested` that can build a session. `("auto",)` tries all of them."""
    import onnxruntime as ort

    _preload()

    names = tuple(requested)
    if names == ("auto",):
        names = _KNOWN_PROVIDERS

    built = set(ort.get_available_providers())
    unknown = [name for name in names if name not in built]
    if unknown:
        raise ValueError(
            f"ONNX Runtime was not built with {unknown}. Built providers: {sorted(built)}."
        )

    if onnx_path is None:
        import onnx
        from onnx import TensorProto, helper

        graph = helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])],
            "probe",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = onnx.IR_VERSION
        probe: Any = model.SerializeToString()
    else:
        probe = str(onnx_path)

    verified: list[str] = []
    for name in names:
        try:
            session = ort.InferenceSession(probe, providers=[name])
        except Exception:  # noqa: BLE001 - any construction failure means "unavailable"
            continue
        if session.get_providers()[:1] == [name]:
            verified.append(name)
    return tuple(verified)


def provider_node_counts(onnx_path: str | Path, *, provider: str, batch: int) -> dict[str, int]:
    """How many graph nodes each provider ran, from an ONNX Runtime profile."""
    import onnxruntime as ort

    _preload()

    with tempfile.TemporaryDirectory() as workspace:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(workspace) / "profile")

        cache = Path(workspace) / "trt_cache"
        session = ort.InferenceSession(
            str(onnx_path),
            options,
            providers=[provider],
            provider_options=[
                _provider_options(
                    provider,
                    batch=batch,
                    input_shape=_input_shape(onnx_path, batch),
                    cache=cache,
                )
            ],
        )
        feed = _random_feed(session, batch)
        session.run(None, feed)
        profile_path = Path(session.end_profiling())

        events = json.loads(profile_path.read_text(encoding="utf-8"))

    counts: Counter[str] = Counter()
    for event in events:
        args = event.get("args") or {}
        name = args.get("provider")
        if name and event.get("cat") == "Node":
            counts[name] += 1
    return dict(counts)


def _input_shape(onnx_path: str | Path, batch: int) -> tuple[int, ...]:
    """The input shape of a single-input model for a given batch size."""
    import onnx

    graph = onnx.load(str(onnx_path))
    if len(graph.graph.input) != 1:
        raise ValueError(
            f"{onnx_path} has {len(graph.graph.input)} inputs; this harness benchmarks "
            "single-input graphs"
        )
    dims = graph.graph.input[0].type.tensor_type.shape.dim
    shape = [batch]
    for dim in dims[1:]:
        if dim.dim_value <= 0:
            raise ValueError(
                f"{onnx_path} has a dynamic non-batch axis; the spatial dims must be static"
            )
        shape.append(dim.dim_value)
    return tuple(shape)


def _numpy_dtype(session: Any) -> np.dtype:
    """Map a session's input element type to a numpy dtype."""
    declared = session.get_inputs()[0].type
    mapping = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
    }
    if declared not in mapping:
        raise ValueError(f"unsupported input type {declared}")
    return np.dtype(mapping[declared])


def _random_feed(session: Any, batch: int) -> dict[str, NDArray[Any]]:
    """Build a seeded input feed for a session."""
    spec = session.get_inputs()[0]
    shape = [batch, *[int(dim) for dim in spec.shape[1:]]]
    generator = np.random.default_rng(1337)
    return {spec.name: generator.standard_normal(shape).astype(_numpy_dtype(session))}


def benchmark_onnx(
    onnx_path: str | Path,
    *,
    providers: tuple[str, ...],
    batch_sizes: tuple[int, ...],
    warmup_iters: int,
    timed_iters: int,
) -> list[LatencyStats]:
    """Benchmark an ONNX model across providers and batch sizes."""
    import onnxruntime as ort

    if warmup_iters < MIN_WARMUP_ITERS:
        raise ValueError(f"warmup_iters must be at least {MIN_WARMUP_ITERS}, got {warmup_iters}")
    if timed_iters < MIN_TIMED_ITERS:
        raise ValueError(f"timed_iters must be at least {MIN_TIMED_ITERS}, got {timed_iters}")

    verified = resolve_providers(providers, onnx_path=onnx_path)
    missing = [name for name in providers if name not in verified]
    if missing:
        raise ValueError(f"providers {missing} could not be constructed for {onnx_path}")

    _preload()
    rows: list[LatencyStats] = []

    with tempfile.TemporaryDirectory() as workspace:
        cache = Path(workspace) / "trt_cache"

        for provider in verified:
            for batch in batch_sizes:
                shape = _input_shape(onnx_path, batch)
                session = ort.InferenceSession(
                    str(onnx_path),
                    providers=[provider],
                    provider_options=[
                        _provider_options(provider, batch=batch, input_shape=shape, cache=cache)
                    ],
                )
                actual = session.get_providers()[0]
                if actual != provider:
                    raise ValueError(f"session for {provider} reports {actual}")

                rows.append(
                    _measure(
                        session,
                        provider=provider,
                        batch=batch,
                        warmup_iters=warmup_iters,
                        timed_iters=timed_iters,
                    )
                )
    return rows


def _measure(
    session: Any,
    *,
    provider: str,
    batch: int,
    warmup_iters: int,
    timed_iters: int,
) -> LatencyStats:
    """Time one session with IOBinding, so that the copies are measured apart from compute."""
    import onnxruntime as ort

    feed = _random_feed(session, batch)
    (input_name,) = list(feed)
    array = feed[input_name]
    output_names = [item.name for item in session.get_outputs()]
    on_device = provider in DEVICE_PROVIDERS
    device = "cuda" if on_device else "cpu"

    binding = session.io_binding()
    value = ort.OrtValue.ortvalue_from_numpy(array, device, 0)
    binding.bind_ortvalue_input(input_name, value)
    for name in output_names:
        binding.bind_output(name, device, 0)

    for _ in range(warmup_iters):
        session.run_with_iobinding(binding)
    binding.synchronize_outputs()

    peak = _device_memory_used() if on_device else 0

    compute = np.empty(timed_iters, dtype=np.float64)
    h2d = np.empty(timed_iters, dtype=np.float64)
    d2h = np.empty(timed_iters, dtype=np.float64)

    for index in range(timed_iters):
        started = time.perf_counter()
        staged = ort.OrtValue.ortvalue_from_numpy(array, device, 0)
        binding.bind_ortvalue_input(input_name, staged)
        binding.synchronize_inputs()
        h2d[index] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        compute[index] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        binding.copy_outputs_to_cpu()
        d2h[index] = (time.perf_counter() - started) * 1e3

        if on_device and index % 50 == 0:
            peak = max(peak, _device_memory_used())

    stats = _percentiles(compute)
    return LatencyStats(
        provider=provider,
        batch_size=batch,
        throughput_fps=batch / (stats["p50_ms"] / 1e3),
        h2d_ms=float(np.percentile(h2d, 50.0)),
        d2h_ms=float(np.percentile(d2h, 50.0)),
        peak_gpu_memory_bytes=int(peak),
        warmup_iters=warmup_iters,
        timed_iters=timed_iters,
        **stats,
    )


def engine_build_seconds(onnx_path: str | Path, *, batch: int, cache: Path) -> float:
    """Time a cold TensorRT engine build; `cache` is emptied first."""
    import onnxruntime as ort

    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)

    _preload()
    shape = _input_shape(onnx_path, batch)
    started = time.perf_counter()
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["TensorrtExecutionProvider"],
        provider_options=[
            _provider_options(
                "TensorrtExecutionProvider", batch=batch, input_shape=shape, cache=cache
            )
        ],
    )
    session.run(None, _random_feed(session, batch))
    return time.perf_counter() - started


def end_to_end_frame_budget(
    *,
    config: dict[str, object],
) -> dict[str, float]:
    """p50 and p99 per pipeline stage over the timed frames.

    `config` holds `pipeline`, `frames` and optionally `boxes`, `warmup` and `iters`.
    """
    pipeline = config.get("pipeline")
    frames = config.get("frames")
    if pipeline is None or frames is None:
        raise ValueError("config must carry a `pipeline` and a sequence of `frames`")

    warmup = int(config.get("warmup", MIN_WARMUP_ITERS))  # type: ignore[arg-type]
    iters = int(config.get("iters", MIN_TIMED_ITERS))  # type: ignore[arg-type]
    if warmup < MIN_WARMUP_ITERS or iters < MIN_TIMED_ITERS:
        raise ValueError(f"need warmup >= {MIN_WARMUP_ITERS} and iters >= {MIN_TIMED_ITERS}")

    boxes = config.get("boxes")
    frame_list = list(frames)  # type: ignore[call-overload]
    box_list = list(boxes) if boxes is not None else None  # type: ignore[call-overload]

    def one(index: int) -> dict[str, float]:
        frame = frame_list[index % len(frame_list)]
        box = None if box_list is None else box_list[index % len(box_list)]
        output = pipeline(frame, bbox=box) if box is not None else pipeline(frame)  # type: ignore[operator]
        return output.stage_times_ms

    for index in range(warmup):
        one(index)

    accumulated: dict[str, list[float]] = {}
    for index in range(iters):
        for stage, value in one(index).items():
            accumulated.setdefault(stage, []).append(value)

    budget: dict[str, float] = {}
    for stage, samples in accumulated.items():
        series = np.asarray(samples, dtype=np.float64)
        budget[f"{stage}_p50_ms"] = float(np.percentile(series, 50.0))
        budget[f"{stage}_p99_ms"] = float(np.percentile(series, 99.0))

    totals = np.sum(
        [np.asarray(samples, dtype=np.float64) for samples in accumulated.values()], axis=0
    )
    budget["total_p50_ms"] = float(np.percentile(totals, 50.0))
    budget["total_p99_ms"] = float(np.percentile(totals, 99.0))
    budget["iters"] = float(iters)

    pnp = np.asarray(accumulated.get("pnp", [0.0]), dtype=np.float64)
    budget["pnp_share_of_p50"] = float(np.percentile(pnp, 50.0) / budget["total_p50_ms"])
    budget["pnp_share_of_p99"] = float(np.percentile(pnp, 99.0) / budget["total_p99_ms"])
    budget["pnp_over_median_frame_rate"] = float((pnp > budget["total_p50_ms"]).mean())
    return budget


def stats_to_dict(rows: list[LatencyStats]) -> list[dict[str, Any]]:
    """Serialise latency rows for a results JSON."""
    return [asdict(row) for row in rows]
