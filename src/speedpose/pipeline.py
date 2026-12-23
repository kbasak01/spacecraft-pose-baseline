"""End-to-end inference: full frame, detector, crop, keypoint network, PnP, pose.

Evaluation, benchmark and demo all use this code. `PosePipeline.__call__` handles one frame; the
stages are also separate methods, so that the network stages can run in batches.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from speedpose.config import resolve_path
from speedpose.data.crop_cache import crop_from_box
from speedpose.data.datasets import sampling_affine
from speedpose.data.transforms import build_eval_pipeline
from speedpose.engine.pose import solve_single
from speedpose.geometry.camera import load_camera
from speedpose.geometry.conventions import load_convention
from speedpose.geometry.pnp import PnPResult
from speedpose.geometry.projection import (
    bbox_from_points,
    compose_affine,
    invert_affine,
    load_wireframe,
    transform_points,
)

__all__ = ["CropGeometry", "PipelineOutput", "PosePipeline", "crop_from_tight_box"]

REPO_ROOT = Path(__file__).resolve().parents[2]

_BOTH_CORNERS = np.array([True, True])


@dataclass(frozen=True)
class CropGeometry:
    """The crop settings, picklable so that dataloader workers can crop without the models."""

    crop_size: int
    cache_size: int
    cache_margin: float
    margin_eval: float
    image_size: tuple[int, int]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> CropGeometry:
        """Read the crop settings from a merged config."""
        crop = config["crop"]
        return cls(
            crop_size=int(crop["size"]),
            cache_size=int(crop["cache_size"]),
            cache_margin=float(crop["cache_margin"]),
            margin_eval=float(crop["margin_eval"]),
            image_size=(
                int(config["dataset"]["image_width"]),
                int(config["dataset"]["image_height"]),
            ),
        )


def crop_from_tight_box(
    image: NDArray[np.uint8],
    bbox: NDArray[np.float64],
    geometry: CropGeometry,
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Cut the keypoint network's input from a full frame, and return it with its affine.

    Two resampling steps, as in training: a `cache_margin` crop at `cache_size`, then the
    `margin_eval` window of it at `crop_size`.
    """
    corners = np.asarray(bbox, dtype=np.float64).reshape(2, 2)
    if not np.isfinite(corners).all():
        raise ValueError(f"bounding box is not finite: {np.asarray(bbox).tolist()}")

    reserve = bbox_from_points(
        corners, _BOTH_CORNERS, geometry.cache_margin, geometry.image_size, clip=False
    )
    cached, cache_affine = crop_from_box(_as_grayscale(image), reserve, geometry.cache_size)

    sampling = sampling_affine(
        geometry.cache_size, geometry.cache_margin, geometry.crop_size, geometry.margin_eval
    )
    crop = cv2.warpAffine(
        cached,
        sampling,
        (geometry.crop_size, geometry.crop_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return crop, compose_affine(sampling, cache_affine)


@dataclass(frozen=True)
class PipelineOutput:
    """The result for one frame.

    `keypoints_2d` and `bbox` (the tight box) are in full-frame pixels. Check `pnp.success` before
    using the pose.
    """

    pnp: PnPResult
    keypoints_2d: NDArray[np.float64]
    confidence: NDArray[np.float64]
    bbox: NDArray[np.float64]
    stage_times_ms: dict[str, float]


class PosePipeline:
    """Detector, keypoint network and PnP.

    Without a `detector_checkpoint`, the caller passes the tight box of the target.
    """

    def __init__(
        self,
        *,
        config: dict[str, Any],
        detector_checkpoint: str | Path | None,
        keypoint_checkpoint: str | Path,
        dataset_root: str | Path,
        device: torch.device | None = None,
    ) -> None:
        from speedpose.engine.train import build_model

        self.config = config
        self.device = device or torch.device(
            config["runtime"]["device"] if torch.cuda.is_available() else "cpu"
        )

        self.wireframe = load_wireframe(resolve_path(config, "wireframe", repo_root=REPO_ROOT))
        self.intrinsics = load_camera(Path(dataset_root) / "camera.json")
        self.convention = load_convention(
            resolve_path(config, "pose_convention", repo_root=REPO_ROOT)
        )

        keypoint_state = torch.load(
            Path(keypoint_checkpoint), map_location="cpu", weights_only=False
        )
        keypoint_config = self._checkpoint_config(
            keypoint_state, "keypoint_net", keypoint_checkpoint
        )
        for block, key in (("crop", None), ("dataset", "num_keypoints")):
            expected = keypoint_config[block] if key is None else keypoint_config[block][key]
            actual = config[block] if key is None else config[block][key]
            if expected != actual:
                raise ValueError(
                    f"the keypoint checkpoint {keypoint_checkpoint} was trained with "
                    f"{block}{'.' + key if key else ''} = {expected!r} but this run's config "
                    f"says {actual!r}"
                )

        self.keypoint_model = build_model(keypoint_config, pretrained=False).to(self.device)
        self.keypoint_model.load_state_dict(keypoint_state["ema"]["shadow"])
        self.keypoint_model.eval()

        self.detector_model: torch.nn.Module | None = None
        self.detector_input_size: int | None = None
        if detector_checkpoint is not None:
            detector_state = torch.load(
                Path(detector_checkpoint), map_location="cpu", weights_only=False
            )
            detector_config = self._checkpoint_config(
                detector_state, "bbox_detector", detector_checkpoint
            )
            self.detector_model = build_model(detector_config, pretrained=False).to(self.device)
            self.detector_model.load_state_dict(detector_state["ema"]["shadow"])
            self.detector_model.eval()
            self.detector_input_size = int(detector_config["data"]["input_size"])

        self.geometry = CropGeometry.from_config(config)
        self.crop_size = self.geometry.crop_size
        self.image_size = self.geometry.image_size
        self.amp_dtype = (
            torch.bfloat16 if config["runtime"]["amp_dtype"] == "bfloat16" else torch.float16
        )
        self._normalise = build_eval_pipeline(self.crop_size, seed=config["runtime"]["seed"])
        self.seed_rng()

    @staticmethod
    def _checkpoint_config(
        state: dict[str, Any], expected_model: str, path: str | Path
    ) -> dict[str, Any]:
        """The config stored in a checkpoint, checked against the expected model."""
        stored = state.get("config")
        if stored is None:
            raise ValueError(f"{path} carries no training config")
        name = stored["model"]["name"]
        if name != expected_model:
            raise ValueError(f"{path} holds a {name!r} model, expected {expected_model!r}")
        return stored

    def seed_rng(self) -> None:
        """Seed OpenCV's global RNG, which RANSAC uses."""
        cv2.setRNGSeed(int(self.config["runtime"]["seed"]))

    def prepare_frame(self, image: NDArray[np.uint8]) -> torch.Tensor:
        """Downscale and normalise one full frame into the detector's input."""
        if self.detector_input_size is None:
            raise RuntimeError("no detector is loaded; pass the box to __call__ instead")
        downscaled = cv2.resize(
            _as_grayscale(image),
            (self.detector_input_size, self.detector_input_size),
            interpolation=cv2.INTER_AREA,
        )
        return self._normalise(image=downscaled[:, :, None], keypoints=[])["image"]

    @torch.no_grad()
    def detect_boxes(self, frames: torch.Tensor) -> NDArray[np.float64]:
        """Run the detector on a batch of prepared frames; boxes are in full-frame pixels."""
        if self.detector_model is None:
            raise RuntimeError("no detector is loaded; pass a detector_checkpoint")
        frames = frames.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.device.type == "cuda"
        ):
            (boxes,) = self.detector_model(frames)

        width, height = self.image_size
        scale = np.array([width, height, width, height], dtype=np.float64)
        return boxes.float().cpu().double().numpy() * scale

    def crop_one(
        self, image: NDArray[np.uint8], bbox: NDArray[np.float64]
    ) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
        """Cut the keypoint network's input from a full frame, given a tight box."""
        return crop_from_tight_box(image, bbox, self.geometry)

    def normalise_crop(self, crop: NDArray[np.uint8]) -> torch.Tensor:
        """Normalise one crop into the keypoint network's input tensor."""
        return self._normalise(image=crop[:, :, None], keypoints=[])["image"]

    @torch.no_grad()
    def keypoints(self, crops: torch.Tensor) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Run the keypoint network on a batch of normalised crops."""
        crops = crops.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.device.type == "cuda"
        ):
            coords, confidence, _ = self.keypoint_model(crops)
        return (
            coords.float().cpu().double().numpy(),
            confidence.float().cpu().double().numpy(),
        )

    def solve(
        self,
        coords: NDArray[np.float64],
        confidence: NDArray[np.float64],
        affine: NDArray[np.float64],
    ) -> PnPResult:
        """Solve PnP for one sample's keypoints."""
        return solve_single(
            coords=coords,
            confidence=confidence,
            affine=affine,
            wireframe=self.wireframe,
            intrinsics=self.intrinsics,
            convention=self.convention,
            config=self.config,
        )

    def __call__(
        self, image: NDArray[np.uint8], *, bbox: NDArray[np.float64] | None = None
    ) -> PipelineOutput:
        """Estimate the pose in one full grayscale frame."""
        frame = _as_grayscale(image)
        times: dict[str, float] = {}

        if self.detector_model is not None:
            if bbox is not None:
                raise ValueError("a bbox was given, but this pipeline has a detector")
            started = time.perf_counter()
            prepared = self.prepare_frame(frame).unsqueeze(0)
            times["preprocess"] = (time.perf_counter() - started) * 1e3

            started = time.perf_counter()
            tight = self.detect_boxes(prepared)[0]
            times["detect"] = (time.perf_counter() - started) * 1e3
        else:
            if bbox is None:
                raise ValueError("this pipeline has no detector, so a bbox is required")
            tight = np.asarray(bbox, dtype=np.float64)

        started = time.perf_counter()
        crop, affine = self.crop_one(frame, tight)
        tensor = self.normalise_crop(crop).unsqueeze(0)
        times["crop"] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        coords, confidence = self.keypoints(tensor)
        times["keypoints"] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        result = self.solve(coords[0], confidence[0], affine)
        times["pnp"] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        keypoints_2d = transform_points(coords[0], invert_affine(affine))
        times["postprocess"] = (time.perf_counter() - started) * 1e3

        return PipelineOutput(
            pnp=result,
            keypoints_2d=keypoints_2d,
            confidence=confidence[0],
            bbox=tight,
            stage_times_ms={key: round(value, 4) for key, value in times.items()},
        )


def _as_grayscale(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Accept (H, W) or (H, W, 1) frames, and refuse colour frames."""
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] == 1:
        return array[:, :, 0]
    if array.ndim != 2:
        raise ValueError(
            f"expected a single-channel (H, W) frame, got shape {array.shape}; "
            "read it with cv2.IMREAD_GRAYSCALE"
        )
    return array
