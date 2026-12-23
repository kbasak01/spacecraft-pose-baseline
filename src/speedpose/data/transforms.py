"""Augmentation levels for training, and the preprocessing used for evaluation.

    a0  normalisation only
    a1  a0 + brightness/contrast/gamma, blur, noise, JPEG, sun flare, coarse dropout
    a2  a1 + histogram matching to a bank of procedural textures

All transforms are photometric and single-channel (SPEED+ is grayscale). Geometric jitter is part
of the crop affine in `speedpose.data.datasets`. There are no flips: the target is asymmetric, so a
flip would break the keypoint identities.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from numpy.typing import NDArray

__all__ = [
    "GREY_MEAN",
    "GREY_STD",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "AugmentationLevel",
    "StyleRandomisation",
    "build_eval_pipeline",
    "build_train_pipeline",
    "load_style_bank",
]

REPO_ROOT = Path(__file__).resolve().parents[3]

_DEFAULT_STYLE_BANK = "assets/style_textures"

AugmentationLevel = Literal["a0", "a1", "a2"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Matches a pretrained stem built with timm's `in_chans=1`, which sums the RGB kernels.
GREY_MEAN = (float(np.mean(IMAGENET_MEAN)),)
GREY_STD = (float(np.mean(IMAGENET_STD)),)

_KEYPOINT_PARAMS = {
    "format": "xy",
    # The default drops out-of-frame keypoints, which would shift the keypoint indices.
    "remove_invisible": False,
}


def _grey_photometric(options: dict[str, Any]) -> list[A.BasicTransform]:
    """The single-channel A1 transforms."""
    transforms: list[A.BasicTransform] = []
    if options.get("brightness_contrast", False):
        transforms.append(
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7)
        )
    if options.get("gamma", False):
        transforms.append(A.RandomGamma(gamma_limit=(70, 150), p=0.5))
    if options.get("gaussian_blur", False):
        transforms.append(A.GaussianBlur(blur_limit=(3, 7), p=0.3))
    if options.get("gaussian_noise", False):
        transforms.append(A.GaussNoise(std_range=(0.02, 0.12), p=0.4))
    if options.get("shot_noise", False):
        transforms.append(A.ShotNoise(scale_range=(0.02, 0.2), p=0.3))
    if options.get("jpeg_compression", False):
        transforms.append(A.ImageCompression(quality_range=(40, 95), p=0.3))
    if options.get("coarse_dropout", False):
        transforms.append(
            A.CoarseDropout(
                num_holes_range=(1, 5),
                hole_height_range=(0.05, 0.15),
                hole_width_range=(0.05, 0.15),
                fill=0,
                p=0.3,
            )
        )
    return transforms


def _sun_flare(options: dict[str, Any]) -> list[A.BasicTransform]:
    """`RandomSunFlare` needs three channels, so it is wrapped in ToRGB and ToGray."""
    if not options.get("sun_flare", False):
        return []
    return [
        A.ToRGB(p=1.0),
        A.RandomSunFlare(
            flare_roi=(0.0, 0.0, 1.0, 1.0), src_radius=110, angle_range=(0.0, 1.0), p=0.2
        ),
        A.ToGray(num_output_channels=1, p=1.0),
    ]


def load_style_bank(path: str | Path) -> NDArray[np.float64]:
    """Load a directory of grayscale textures as (N, 256) intensity CDFs."""
    directory = Path(path)
    if not directory.is_absolute():
        directory = REPO_ROOT / directory
    if not directory.is_dir():
        raise FileNotFoundError(
            f"style texture bank {directory} does not exist; build it with "
            "`python scripts/build_style_bank.py`"
        )

    cdfs: list[NDArray[np.float64]] = []
    for entry in sorted(directory.iterdir()):
        if entry.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            continue
        image = cv2.imread(str(entry), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"style texture {entry} could not be read as an image")
        histogram = np.bincount(image.reshape(-1), minlength=256).astype(np.float64)
        cdfs.append(histogram.cumsum() / float(image.size))

    if not cdfs:
        raise FileNotFoundError(f"style texture bank {directory} holds no readable textures")
    return np.stack(cdfs)


class StyleRandomisation(A.ImageOnlyTransform):
    """Match the intensity histogram to a random reference texture, with a random blend ratio."""

    def __init__(
        self,
        references: NDArray[np.float64],
        *,
        blend_range: tuple[float, float] = (0.4, 1.0),
        p: float = 0.5,
    ) -> None:
        super().__init__(p=p)
        references = np.asarray(references, dtype=np.float64)
        if references.ndim != 2 or references.shape[0] == 0 or references.shape[1] != 256:
            raise ValueError(
                f"references must be a non-empty (N, 256) array; got {references.shape}"
            )
        low, high = blend_range
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError(f"blend_range must satisfy 0 <= low <= high <= 1; got {blend_range}")
        self.references = references
        self.blend_range = (float(low), float(high))

    def get_params(self) -> dict[str, Any]:
        """Draw the reference index and blend ratio for one sample."""
        low, high = self.blend_range
        return {
            "reference": int(self.random_generator.integers(0, self.references.shape[0])),
            "blend": float(self.py_random.uniform(low, high)),
        }

    def apply(self, img: NDArray[np.uint8], **params: Any) -> NDArray[np.uint8]:
        """Transport the image's intensity histogram onto the drawn reference."""
        flat = img.reshape(-1)
        source = np.bincount(flat, minlength=256).astype(np.float64).cumsum() / float(flat.size)
        reference = self.references[params["reference"]]
        # Map each level to the reference level with the nearest cumulative mass.
        upper = np.searchsorted(reference, source, side="left").clip(0, 255)
        lower = (upper - 1).clip(0, 255)
        take_lower = np.abs(reference[lower] - source) <= np.abs(reference[upper] - source)
        lut = np.where(take_lower, lower, upper).astype(np.float64)

        blend = params["blend"]
        levels = np.arange(256, dtype=np.float64)
        blended = np.rint((1.0 - blend) * levels + blend * lut).clip(0, 255).astype(np.uint8)
        return blended[img]


def _style_randomisation(options: dict[str, Any]) -> list[A.BasicTransform]:
    """The extra A2 transform."""
    if not options.get("style_randomization", False):
        return []
    if "style_texture_bank" not in options:
        raise KeyError("augmentation.style_randomization needs augmentation.style_texture_bank")
    return [
        StyleRandomisation(
            load_style_bank(options["style_texture_bank"]),
            p=float(options.get("style_probability", 0.5)),
        )
    ]


def build_train_pipeline(
    level: AugmentationLevel,
    crop_size: int,
    *,
    options: dict[str, Any] | None = None,
    seed: int | None = None,
) -> A.Compose:
    """Build the training pipeline for one level; `options` is the config's augmentation block."""
    if level not in ("a0", "a1", "a2"):
        raise ValueError(f"augmentation level must be one of a0, a1, a2; got {level!r}")

    if level == "a0":
        return build_eval_pipeline(crop_size, seed=seed)

    settings = (
        options
        if options is not None
        else {
            **dict.fromkeys(
                (
                    "brightness_contrast",
                    "gamma",
                    "gaussian_blur",
                    "gaussian_noise",
                    "shot_noise",
                    "jpeg_compression",
                    "sun_flare",
                    "coarse_dropout",
                ),
                True,
            ),
            "style_randomization": True,
            "style_texture_bank": _DEFAULT_STYLE_BANK,
        }
    )
    style = _style_randomisation(settings) if level == "a2" else []
    return A.Compose(
        [
            *_grey_photometric(settings),
            *_sun_flare(settings),
            *style,
            A.Normalize(mean=GREY_MEAN, std=GREY_STD),
            ToTensorV2(),
        ],
        keypoint_params=A.KeypointParams(**_KEYPOINT_PARAMS),
        seed=seed,
    )


def build_eval_pipeline(crop_size: int, *, seed: int | None = None) -> A.Compose:
    """Build the evaluation pipeline: normalisation only, since crops arrive at `crop_size`."""
    with warnings.catch_warnings():
        # albumentations warns when no transform uses the keypoint processor.
        warnings.filterwarnings("ignore", message="Got processor for keypoints")
        return A.Compose(
            [
                A.Normalize(mean=GREY_MEAN, std=GREY_STD),
                ToTensorV2(),
            ],
            keypoint_params=A.KeypointParams(**_KEYPOINT_PARAMS),
            seed=seed,
        )
