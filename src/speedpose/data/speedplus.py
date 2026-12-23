"""Read-only index over the SPEED+ label files.

Expected layout:

    camera.json
    synthetic/{images/, train.json, validation.json}
    lightbox/{images/, test.json}
    sunlamp/{images/, test.json}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["Domain", "SpeedPlusIndex", "SpeedPlusSample", "Split", "load_split"]

# `lightbox` and `sunlamp` are test-only.
Domain = Literal["synthetic", "lightbox", "sunlamp"]
Split = Literal["train", "validation", "test"]

_LABEL_FILES: dict[tuple[str, str], str] = {
    ("synthetic", "train"): "train.json",
    ("synthetic", "validation"): "validation.json",
    ("lightbox", "test"): "test.json",
    ("sunlamp", "test"): "test.json",
}

_IMAGE_DIRNAME = "images"
_FILENAME_KEY = "filename"
_QUATERNION_KEY = "q_vbs2tango_true"
_TRANSLATION_KEY = "r_Vo2To_vbs_true"

_QUATERNION_LENGTH = 4
_TRANSLATION_LENGTH = 3


@dataclass(frozen=True)
class SpeedPlusSample:
    """One labelled image: body-to-camera quaternion (label order) and translation in metres."""

    filename: str
    image_path: Path
    domain: Domain
    split: Split
    quaternion: NDArray[np.float64]
    translation: NDArray[np.float64]


@dataclass(frozen=True)
class SpeedPlusIndex:
    """The samples of one (domain, split) pair, in label-file order."""

    root: Path
    domain: Domain
    split: Split
    samples: tuple[SpeedPlusSample, ...]

    def __len__(self) -> int:
        return len(self.samples)

    def filenames(self) -> frozenset[str]:
        """The set of filenames in this index."""
        return frozenset(sample.filename for sample in self.samples)


def _vector(record: dict[str, object], key: str, length: int, where: str) -> NDArray[np.float64]:
    """Read a fixed-length numeric vector out of a label record."""
    if key not in record:
        raise ValueError(f"{where}: label record is missing required field {key!r}")

    try:
        values = np.asarray(record[key], dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: field {key!r} is not numeric: {record[key]!r}") from exc

    if values.size != length:
        raise ValueError(
            f"{where}: field {key!r} must have {length} elements, got {values.size}: "
            f"{record[key]!r}"
        )
    return values


def load_split(root: str | Path, domain: Domain, split: Split) -> SpeedPlusIndex:
    """Load one official split."""
    if (domain, split) not in _LABEL_FILES:
        official = ", ".join(f"{d}/{s}" for d, s in _LABEL_FILES)
        raise ValueError(
            f"({domain!r}, {split!r}) is not an official SPEED+ split. The splits are: {official}"
        )

    root_path = Path(root)
    label_path = root_path / domain / _LABEL_FILES[domain, split]
    image_dir = root_path / domain / _IMAGE_DIRNAME

    if not label_path.is_file():
        raise FileNotFoundError(f"label file not found: {label_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"image directory not found: {image_dir}")

    try:
        records = json.loads(label_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label_path}: not valid JSON: {exc}") from exc

    if not isinstance(records, list):
        raise ValueError(
            f"{label_path}: expected a JSON list of label records, got {type(records).__name__}"
        )

    samples: list[SpeedPlusSample] = []
    for position, record in enumerate(records):
        where = f"{label_path}[{position}]"
        if not isinstance(record, dict):
            raise ValueError(f"{where}: expected a JSON object, got {type(record).__name__}")

        filename = record.get(_FILENAME_KEY)
        if not isinstance(filename, str) or not filename:
            raise ValueError(
                f"{where}: {_FILENAME_KEY!r} must be a non-empty string, got {filename!r}"
            )

        samples.append(
            SpeedPlusSample(
                filename=filename,
                image_path=image_dir / filename,
                domain=domain,
                split=split,
                quaternion=_vector(record, _QUATERNION_KEY, _QUATERNION_LENGTH, where),
                translation=_vector(record, _TRANSLATION_KEY, _TRANSLATION_LENGTH, where),
            )
        )

    return SpeedPlusIndex(root=root_path, domain=domain, split=split, samples=tuple(samples))
