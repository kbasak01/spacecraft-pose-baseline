"""`PosePipeline` with both networks served by ONNX Runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from speedpose.export.bench import resolve_providers
from speedpose.pipeline import PosePipeline

__all__ = ["OrtPosePipeline"]


class OrtPosePipeline(PosePipeline):
    """Overrides the two network stages; preprocessing, cropping and PnP are inherited.

    The PyTorch checkpoints are still needed, for their stored configs.
    """

    def __init__(
        self,
        *,
        config: dict[str, Any],
        keypoint_onnx: str | Path,
        detector_onnx: str | Path | None,
        provider: str,
        detector_checkpoint: str | Path | None,
        keypoint_checkpoint: str | Path,
        dataset_root: str | Path,
    ) -> None:
        import onnxruntime as ort

        if (detector_onnx is None) != (detector_checkpoint is None):
            raise ValueError("detector_onnx and detector_checkpoint must be given together")

        super().__init__(
            config=config,
            detector_checkpoint=detector_checkpoint,
            keypoint_checkpoint=keypoint_checkpoint,
            dataset_root=dataset_root,
        )

        self.keypoint_model.to("cpu")
        if self.detector_model is not None:
            self.detector_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        verified = resolve_providers((provider,), onnx_path=keypoint_onnx)
        if provider not in verified:
            raise ValueError(f"{provider} could not be constructed for {keypoint_onnx}")

        self.provider = provider
        self.keypoint_session = ort.InferenceSession(str(keypoint_onnx), providers=[provider])
        self.detector_session = (
            None
            if detector_onnx is None
            else ort.InferenceSession(str(detector_onnx), providers=[provider])
        )
        self._keypoint_dtype = _input_dtype(self.keypoint_session)
        self._detector_dtype = (
            None if self.detector_session is None else _input_dtype(self.detector_session)
        )

    def detect_boxes(self, frames: torch.Tensor) -> NDArray[np.float64]:
        """Run the detector through ONNX Runtime."""
        if self.detector_session is None:
            raise RuntimeError("no detector graph is loaded")
        array = frames.detach().cpu().numpy().astype(self._detector_dtype, copy=False)
        (boxes,) = self.detector_session.run(["boxes"], {"images": array})

        width, height = self.image_size
        scale = np.array([width, height, width, height], dtype=np.float64)
        return boxes.astype(np.float64) * scale

    def keypoints(self, crops: torch.Tensor) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Run the keypoint network through ONNX Runtime."""
        array = crops.detach().cpu().numpy().astype(self._keypoint_dtype, copy=False)
        coords, confidence = self.keypoint_session.run(["coords", "confidence"], {"images": array})
        return coords.astype(np.float64), confidence.astype(np.float64)


def _input_dtype(session: Any) -> np.dtype:
    """The numpy dtype of a session's input; the fp16 graphs take fp16 input."""
    declared = session.get_inputs()[0].type
    mapping = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
    if declared not in mapping:
        raise ValueError(f"unsupported ONNX input type {declared}")
    return np.dtype(mapping[declared])
