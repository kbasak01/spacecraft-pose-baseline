"""Torch datasets: `SpeedPlusFullFrame` for the detector and `SpeedPlusCrop` for the pose models.

`SpeedPlusCrop` cuts the network input out of a larger cached crop with a second affine. Training
draws a random margin and offset; evaluation uses a fixed, centred margin. Each sample carries the
composed full-frame-to-input affine, which PnP inverts.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from speedpose.data.crop_cache import CropCache, load_crop_cache
from speedpose.data.heatmaps import make_heatmap_targets
from speedpose.data.speedplus import Domain, SpeedPlusIndex, Split, load_split
from speedpose.data.transforms import build_eval_pipeline, build_train_pipeline
from speedpose.geometry.projection import compose_affine, transform_points

__all__ = ["SpeedPlusCrop", "SpeedPlusFullFrame", "sampling_affine", "worker_init_fn"]

# Workers contend for cores if OpenCV also spawns threads.
cv2.setNumThreads(0)


def worker_init_fn(worker_id: int) -> None:
    """Limit a dataloader worker to one thread and seed its global numpy RNG."""
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    np.random.seed((torch.initial_seed() + worker_id) % (2**32))


def sampling_affine(
    cache_size: int,
    cache_margin: float,
    output_size: int,
    margin: float,
    offset: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    """Affine from cached-crop pixels to network-input pixels.

    `margin` is the size of the window relative to the tight target box, and `offset` moves the
    window centre, in cached-crop pixels.
    """
    if margin > cache_margin:
        raise ValueError(
            f"effective margin {margin} exceeds the cache margin {cache_margin}; rebuild the "
            "cache with a larger crop.cache_margin"
        )

    window = cache_size * margin / cache_margin
    scale = output_size / window
    # Window edges, in cached-crop region coordinates (edge of pixel 0 is at -0.5).
    x0 = -0.5 + (cache_size - window) / 2.0 + offset[0]
    y0 = -0.5 + (cache_size - window) / 2.0 + offset[1]
    return np.array(
        [[scale, 0.0, -scale * x0 - 0.5], [0.0, scale, -scale * y0 - 0.5]],
        dtype=np.float64,
    )


def _check_row_order(index: SpeedPlusIndex, filenames: Sequence[str], source: str) -> None:
    """Check that `filenames` lists the split's images in label-file order."""
    if len(index) != len(filenames):
        raise ValueError(
            f"{index.domain}/{index.split} has {len(index)} labels but {source} holds "
            f"{len(filenames)} rows"
        )
    for row, (sample, filename) in enumerate(zip(index.samples, filenames, strict=True)):
        if sample.filename != filename:
            raise ValueError(
                f"row {row} of {source} is {filename!r} but the split has {sample.filename!r}. "
                "Row order is the only thing that ties a label to an image."
            )


class SpeedPlusFullFrame(Dataset):
    """Full frames resized to a square, with normalised `[x_min, y_min, x_max, y_max]` targets.

    The resize is anisotropic, so each axis is normalised by its own frame size.
    """

    def __init__(
        self,
        root: str | Path,
        domain: Domain,
        split: Split,
        *,
        input_size: int,
        augmentation: str,
        labels_path: str | Path,
        image_size: tuple[int, int],
        augmentation_options: dict[str, Any] | None = None,
        seed: int = 1337,
    ) -> None:
        self.root = Path(root)
        self.domain: Domain = domain
        self.split: Split = split
        self.input_size = input_size
        self.image_size = image_size
        self.augmentation = augmentation
        self.seed = seed

        self.augment = augmentation != "a0" and split == "train"
        if augmentation != "a0" and split != "train":
            raise ValueError(f"augmentation is training-only, got {augmentation!r} on {split!r}")

        index = load_split(self.root, domain, split)
        labels = np.load(Path(labels_path), allow_pickle=False)
        label_filenames = [str(name) for name in labels["filenames"]]

        _check_row_order(index, label_filenames, f"the label file {labels_path}")

        self.image_paths = [str(sample.image_path) for sample in index.samples]
        self.filenames = [sample.filename for sample in index.samples]
        self.boxes: NDArray[np.float64] = np.asarray(labels["bbox_tight"], dtype=np.float64)

        # Samples with no visible keypoint have a NaN box and are skipped.
        self.rows: NDArray[np.int64] = np.flatnonzero(np.isfinite(self.boxes).all(axis=1)).astype(
            np.int64
        )
        if self.rows.size == 0:
            raise ValueError(f"{labels_path} has no sample with a finite bounding box")

        self._pipeline = (
            build_train_pipeline(augmentation, input_size, options=augmentation_options, seed=seed)
            if self.augment
            else build_eval_pipeline(input_size, seed=seed)
        )

    def __len__(self) -> int:
        return int(self.rows.size)

    def __getitem__(self, index: int) -> dict[str, Tensor | Any]:
        """Image and box; `bbox` is normalised, `bbox_px` is in full-frame pixels."""
        row = int(self.rows[index])
        path = self.image_paths[row]
        frame = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise FileNotFoundError(f"could not read source image: {path}")

        image = cv2.resize(frame, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)[
            :, :, None
        ]

        augmented = self._pipeline(image=image, keypoints=[])

        width, height = self.image_size
        box_px = self.boxes[row]
        normalised = box_px / np.array([width, height, width, height], dtype=np.float64)

        return {
            "image": augmented["image"],
            "bbox": torch.from_numpy(normalised.astype(np.float32)),
            "bbox_px": torch.from_numpy(box_px.copy()),
            "filename": self.filenames[row],
            "row": row,
        }


class SpeedPlusCrop(Dataset):
    """Crops from the cache, with keypoint, heatmap and pose targets."""

    def __init__(
        self,
        cache_dir: str | Path,
        root: str | Path,
        domain: Domain,
        split: Split,
        *,
        heatmap_size: int,
        heatmap_sigma: float,
        augmentation: str,
        crop_size: int = 256,
        margin_eval: float = 1.3,
        margin_train: tuple[float, float] = (1.15, 1.45),
        translation_jitter: float = 0.04,
        augmentation_options: dict[str, Any] | None = None,
        labels_path: str | Path | None = None,
        seed: int = 1337,
    ) -> None:
        self.cache: CropCache = load_crop_cache(cache_dir, labels_path=labels_path)
        if self.cache.domain != domain or self.cache.split != split:
            raise ValueError(
                f"crop cache at {cache_dir} holds {self.cache.domain}/{self.cache.split} but "
                f"{domain}/{split} was requested"
            )

        self.root = Path(root)
        self.domain: Domain = domain
        self.split: Split = split
        self.crop_size = crop_size
        self.heatmap_size = heatmap_size
        self.heatmap_sigma = heatmap_sigma
        self.augmentation = augmentation
        self.seed = seed

        self.augment = augmentation != "a0" and split == "train"
        if augmentation != "a0" and split != "train":
            raise ValueError(f"augmentation is training-only, got {augmentation!r} on {split!r}")

        self.margin_eval = margin_eval
        self.margin_train = margin_train
        self.translation_jitter = translation_jitter

        worst_case = margin_train[1] * (1.0 + 2.0 * translation_jitter)
        if self.augment and worst_case > self.cache.cache_margin:
            raise ValueError(
                f"worst-case training window is margin {margin_train[1]} with jitter "
                f"{translation_jitter} = {worst_case:.3f}, which exceeds the cache margin "
                f"{self.cache.cache_margin}"
            )

        self._pipeline = (
            build_train_pipeline(augmentation, crop_size, options=augmentation_options, seed=seed)
            if self.augment
            else build_eval_pipeline(crop_size, seed=seed)
        )

        index = load_split(self.root, domain, split)
        _check_row_order(index, self.cache.filenames, f"the cache at {cache_dir}")
        # Kept float64: float32 rounding of a quaternion alone adds about 0.05 deg to E_R.
        self.quaternions: NDArray[np.float64] = np.stack(
            [sample.quaternion for sample in index.samples]
        )
        self.translations: NDArray[np.float64] = np.stack(
            [sample.translation for sample in index.samples]
        )

        self.rows: NDArray[np.int64] = np.flatnonzero(self.cache.usable).astype(np.int64)
        self._crops: NDArray[np.uint8] | None = None
        self._geometry_rng: np.random.Generator | None = None
        self._rng_pid: int | None = None

    def __len__(self) -> int:
        return int(self.rows.size)

    def _open(self) -> NDArray[np.uint8]:
        """This process's memmap of the crops, opened on first use."""
        if self._crops is None:
            self._crops = self.cache.open_crops()
        return self._crops

    def _rng(self) -> np.random.Generator:
        """This process's jitter RNG.

        Keyed on the process id, so forked workers do not share a stream. It is not reseeded per
        sample: with persistent workers that would repeat the same jitter in every epoch.
        """
        pid = os.getpid()
        if self._geometry_rng is None or self._rng_pid != pid:
            worker = torch.utils.data.get_worker_info()
            base = torch.initial_seed() if worker is not None else self.seed
            self._geometry_rng = np.random.default_rng(base % (2**32))
            self._rng_pid = pid
        return self._geometry_rng

    def _geometry(self, row: int, index: int) -> NDArray[np.float64]:
        """The cached-crop-to-input affine of one sample."""
        if not self.augment:
            return sampling_affine(
                self.cache.cache_size, self.cache.cache_margin, self.crop_size, self.margin_eval
            )

        rng = self._rng()
        margin = float(rng.uniform(*self.margin_train))
        window = self.cache.cache_size * margin / self.cache.cache_margin
        limit = self.translation_jitter * window
        offset = (float(rng.uniform(-limit, limit)), float(rng.uniform(-limit, limit)))
        return sampling_affine(
            self.cache.cache_size,
            self.cache.cache_margin,
            self.crop_size,
            margin,
            offset,
        )

    def __getitem__(self, index: int) -> dict[str, Tensor | Any]:
        row = int(self.rows[index])
        sampling = self._geometry(row, index)

        crop = np.asarray(self._open()[row])
        image = cv2.warpAffine(
            crop,
            sampling,
            (self.crop_size, self.crop_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        image = image[:, :, None]

        keypoints = transform_points(
            np.asarray(self.cache.keypoints[row], dtype=np.float64), sampling
        )
        finite = np.isfinite(keypoints).all(axis=1)
        # albumentations rejects NaN keypoints, so they are parked far outside the crop.
        safe = np.where(finite[:, None], keypoints, -1.0e4)

        augmented = self._pipeline(image=image, keypoints=[tuple(point) for point in safe])
        transformed = np.asarray(augmented["keypoints"], dtype=np.float64).reshape(-1, 2)
        transformed[~finite] = np.nan

        heatmaps, in_crop = make_heatmap_targets(
            transformed,
            crop_size=self.crop_size,
            heatmap_size=self.heatmap_size,
            sigma=self.heatmap_sigma,
        )
        # A keypoint outside the full frame falls in the zero border of the crop.
        mask = np.asarray(self.cache.visible[row], dtype=bool) & in_crop

        return {
            "image": augmented["image"],
            "heatmaps": torch.from_numpy(heatmaps),
            "keypoints": torch.from_numpy(np.nan_to_num(transformed, nan=0.0).astype(np.float32)),
            "mask": torch.from_numpy(mask),
            "affine": torch.from_numpy(compose_affine(sampling, self.cache.affines[row])),
            "quaternion": torch.from_numpy(self.quaternions[row].copy()),
            "translation": torch.from_numpy(self.translations[row].copy()),
            "filename": self.cache.filenames[row],
            "row": row,
        }
