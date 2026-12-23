"""Crop cache: square crops around the target, resized once and stored as a uint8 memmap.

The crops are larger than the network input (`crop.cache_size` px at `crop.cache_margin`), so that
training can jitter the margin and the position without upsampling. Boxes may extend past the
frame; the overhang is filled with zeros.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from speedpose.data.speedplus import SpeedPlusIndex
from speedpose.geometry.projection import bbox_from_points

__all__ = [
    "DEFAULT_WORKERS",
    "MIN_TIGHT_EXTENT_PX",
    "CropCache",
    "build_crop_cache",
    "crop_from_box",
    "default_cache_dir",
    "load_crop_cache",
]

DEFAULT_WORKERS = min(12, os.cpu_count() or 4)

CROPS_FILE = "crops.npy"
MANIFEST_ARRAYS = "manifest.npz"
MANIFEST_META = "manifest.json"

# Smaller target boxes are treated as degenerate.
MIN_TIGHT_EXTENT_PX = 2.0


@dataclass(frozen=True)
class CropCache:
    """The manifest of one cached (domain, split).

    `affines` (N, 2, 3) map full-frame to cache pixels, `keypoints` (N, K, 2) are in cache pixels,
    and `usable` is False where no box could be formed.
    """

    directory: Path
    domain: str
    split: str
    cache_size: int
    cache_margin: float
    filenames: tuple[str, ...]
    affines: NDArray[np.float64]
    bboxes: NDArray[np.float64]
    keypoints: NDArray[np.float32]
    visible: NDArray[np.bool_]
    range_m: NDArray[np.float32]
    usable: NDArray[np.bool_]

    def __len__(self) -> int:
        return len(self.filenames)

    def open_crops(self) -> NDArray[np.uint8]:
        """Memory-map the (N, size, size) crops. Open once per process, not before a fork."""
        return np.load(self.directory / CROPS_FILE, mmap_mode="r")


def crop_from_box(
    image: NDArray[np.uint8],
    bbox: NDArray[np.float64],
    size: int,
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Cut a (size, size) crop for a square box and return it with its full-frame-to-crop affine.

    The box is snapped to whole source pixels so that `INTER_AREA` can be used for downsampling;
    the affine describes the snapped box.
    """
    if image.ndim != 2:
        raise ValueError(f"image must be single-channel (H, W), got shape {image.shape}")

    edge = float(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
    if not np.isfinite(edge) or edge <= 0.0:
        raise ValueError(f"degenerate crop box {bbox.tolist()}")

    # `x0 - 0.5` is the left edge of source column x0.
    x0 = int(np.floor(bbox[0] + 0.5))
    y0 = int(np.floor(bbox[1] + 0.5))
    width = max(1, int(round(edge)))

    height_px, width_px = image.shape
    canvas = np.zeros((width, width), dtype=image.dtype)
    src_x0, src_y0 = max(0, x0), max(0, y0)
    src_x1, src_y1 = min(width_px, x0 + width), min(height_px, y0 + width)
    if src_x1 > src_x0 and src_y1 > src_y0:
        canvas[src_y0 - y0 : src_y1 - y0, src_x0 - x0 : src_x1 - x0] = image[
            src_y0:src_y1, src_x0:src_x1
        ]

    interpolation = cv2.INTER_AREA if width > size else cv2.INTER_LINEAR
    crop = cv2.resize(canvas, (size, size), interpolation=interpolation)

    scale = size / width
    affine = np.array(
        [
            [scale, 0.0, -scale * (x0 - 0.5) - 0.5],
            [0.0, scale, -scale * (y0 - 0.5) - 0.5],
        ],
        dtype=np.float64,
    )
    return crop, affine


def _square_boxes(
    keypoints_2d: NDArray[np.float64],
    visible: NDArray[np.bool_],
    margin: float,
    image_size: tuple[int, int],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """The unclipped square box of every sample, and which samples have one."""
    count = keypoints_2d.shape[0]
    boxes = np.zeros((count, 4), dtype=np.float64)
    usable = np.zeros(count, dtype=bool)

    for row in range(count):
        mask = visible[row]
        if not mask.any():
            continue
        points = keypoints_2d[row]
        if not np.isfinite(points[mask]).all():
            continue
        seen = points[mask]
        if float((seen.max(axis=0) - seen.min(axis=0)).max()) < MIN_TIGHT_EXTENT_PX:
            continue
        boxes[row] = bbox_from_points(points, mask, margin, image_size, clip=False)
        usable[row] = True

    return boxes, usable


# Per-process state, set once by the pool initialiser.
_WORKER: dict[str, object] = {}


def _init_worker(crops_path: str, boxes: NDArray[np.float64], size: int) -> None:
    """Initialise a build worker."""
    cv2.setNumThreads(0)
    _WORKER["crops"] = np.load(crops_path, mmap_mode="r+")
    _WORKER["boxes"] = boxes
    _WORKER["size"] = size


def _build_chunk(job: tuple[list[int], list[str]]) -> list[tuple[int, list[list[float]]]]:
    """Crop one chunk of images and write them into the shared memmap."""
    rows, paths = job
    crops = _WORKER["crops"]
    boxes = _WORKER["boxes"]
    size = _WORKER["size"]

    written: list[tuple[int, list[list[float]]]] = []
    for row, path in zip(rows, paths, strict=True):
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"could not read source image: {path}")
        crop, affine = crop_from_box(image, boxes[row], size)
        crops[row] = crop
        written.append((row, affine.tolist()))
    return written


def _sha256(path: Path) -> str:
    """Hash a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_crop_cache(
    index: SpeedPlusIndex,
    keypoints_2d: NDArray[np.float64],
    visible: NDArray[np.bool_],
    range_m: NDArray[np.float64],
    output_dir: str | Path,
    *,
    crop_size: int,
    margin: float,
    image_size: tuple[int, int],
    labels_path: str | Path,
    workers: int = 12,
    chunk_size: int = 64,
) -> Path:
    """Build the crop cache for one (domain, split) and return its manifest path."""
    count = len(index)
    if keypoints_2d.shape[0] != count or visible.shape[0] != count or range_m.shape[0] != count:
        raise ValueError(
            f"label arrays disagree with the index: index has {count} samples but got "
            f"keypoints {keypoints_2d.shape}, visible {visible.shape}, range {range_m.shape}"
        )

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    boxes, usable = _square_boxes(keypoints_2d, visible, margin, image_size)

    crops_path = directory / CROPS_FILE
    crops = np.lib.format.open_memmap(
        crops_path, mode="w+", dtype=np.uint8, shape=(count, crop_size, crop_size)
    )
    del crops  # the workers reopen it

    rows = [row for row in range(count) if usable[row]]
    jobs = [
        (chunk, [str(index.samples[row].image_path) for row in chunk])
        for chunk in (rows[start : start + chunk_size] for start in range(0, len(rows), chunk_size))
    ]

    affines = np.zeros((count, 2, 3), dtype=np.float64)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(crops_path), boxes, crop_size),
    ) as pool:
        done = 0
        for written in pool.map(_build_chunk, jobs):
            for row, affine in written:
                affines[row] = np.asarray(affine, dtype=np.float64)
            done += len(written)
            if done % (chunk_size * 50) < chunk_size:
                print(f"  {done}/{len(rows)} crops", flush=True)

    keypoints_cache = np.full_like(np.asarray(keypoints_2d, dtype=np.float32), np.nan)
    for row in rows:
        matrix = affines[row]
        keypoints_cache[row] = (
            np.asarray(keypoints_2d[row], dtype=np.float64) @ matrix[:, :2].T + matrix[:, 2]
        ).astype(np.float32)

    np.savez(
        directory / MANIFEST_ARRAYS,
        filenames=np.array([sample.filename for sample in index.samples]),
        affines=affines,
        bboxes=boxes,
        keypoints=keypoints_cache,
        visible=np.asarray(visible, dtype=bool),
        range_m=np.asarray(range_m, dtype=np.float32),
        usable=usable,
    )

    labels = Path(labels_path)
    meta = {
        "domain": index.domain,
        "split": index.split,
        "num_samples": count,
        "num_usable": int(usable.sum()),
        "cache_size": crop_size,
        "cache_margin": margin,
        "image_size": list(image_size),
        "box_source": "ground_truth",
        "storage": "npy_uint8_memmap",
        "labels_path": str(labels),
        "labels_sha256": _sha256(labels),
    }
    manifest = directory / MANIFEST_META
    manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_crop_cache(
    cache_dir: str | Path,
    *,
    labels_path: str | Path | None = None,
) -> CropCache:
    """Load a cache manifest. `labels_path` is checked against the labels the cache was built from."""
    directory = Path(cache_dir)
    manifest = directory / MANIFEST_META
    if not manifest.is_file():
        raise FileNotFoundError(
            f"{directory} is not a built crop cache (no {MANIFEST_META}). "
            "Run scripts/build_crop_cache.py first."
        )
    meta = json.loads(manifest.read_text(encoding="utf-8"))

    if labels_path is not None:
        actual = _sha256(Path(labels_path))
        if actual != meta["labels_sha256"]:
            raise ValueError(
                f"crop cache {directory} was built from other labels than {labels_path} "
                "(sha256 mismatch); rebuild the cache"
            )

    arrays = np.load(directory / MANIFEST_ARRAYS, allow_pickle=False)
    crops_path = directory / CROPS_FILE
    if not crops_path.is_file():
        raise FileNotFoundError(f"crop array missing: {crops_path}")

    filenames = tuple(str(name) for name in arrays["filenames"])
    if len(filenames) != meta["num_samples"]:
        raise ValueError(
            f"{directory}: manifest says {meta['num_samples']} samples but the arrays hold "
            f"{len(filenames)}"
        )

    return CropCache(
        directory=directory,
        domain=str(meta["domain"]),
        split=str(meta["split"]),
        cache_size=int(meta["cache_size"]),
        cache_margin=float(meta["cache_margin"]),
        filenames=filenames,
        affines=arrays["affines"],
        bboxes=arrays["bboxes"],
        keypoints=arrays["keypoints"],
        visible=arrays["visible"],
        range_m=arrays["range_m"],
        usable=arrays["usable"],
    )


def default_cache_dir(root: str | Path, domain: str, split: str) -> Path:
    """Return the per-split cache directory under a cache root."""
    return Path(root) / f"{domain}_{split}"
