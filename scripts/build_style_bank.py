"""Generate the grayscale textures for the A2 augmentation from seeded noise.

A2 uses only the intensity histogram of a texture. The bank is procedural so that no image statistics
of the test domains enter the training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]

KINDS = ("fbm", "bandpass", "ramp", "interference", "speckle", "bimodal")

DEFAULT_COUNT = 36
DEFAULT_SIZE = 128
DEFAULT_SEED = 20260810


def _normalise(field: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rescale a field to `[0, 1]`."""
    low = float(field.min())
    high = float(field.max())
    if high - low < 1e-12:
        return np.full_like(field, 0.5)
    return (field - low) / (high - low)


def _fbm(size: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Fractal noise: octaves of upsampled white noise, amplitude halving each octave."""
    field = np.zeros((size, size), dtype=np.float64)
    amplitude = 1.0
    for octave in range(1, 6):
        grid = max(2, size // (2**octave))
        coarse = rng.random((grid, grid))
        field += amplitude * cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
        amplitude *= 0.5
    return _normalise(field)


def _bandpass(size: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Band-limited noise: the difference of two Gaussian blurs of a white field."""
    white = rng.standard_normal((size, size))
    narrow = float(rng.uniform(1.0, 3.0))
    return _normalise(
        cv2.GaussianBlur(white, (0, 0), narrow) - cv2.GaussianBlur(white, (0, 0), narrow * 3.0)
    )


def _ramp(size: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """A linear gradient at a random angle, darkened by a vignette."""
    axis = np.linspace(-1.0, 1.0, size)
    grid_x, grid_y = np.meshgrid(axis, axis)
    angle = float(rng.uniform(0.0, np.pi))
    vignette = 1.0 - 0.6 * _normalise(grid_x**2 + grid_y**2)
    return _normalise((grid_x * np.cos(angle) + grid_y * np.sin(angle)) * vignette)


def _interference(size: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Two sinusoidal gratings summed at random frequencies and orientations."""
    axis = np.linspace(0.0, 2.0 * np.pi, size)
    grid_x, grid_y = np.meshgrid(axis, axis)
    field = np.zeros((size, size), dtype=np.float64)
    for _ in range(2):
        frequency = float(rng.uniform(1.0, 8.0))
        angle = float(rng.uniform(0.0, np.pi))
        field += np.sin(frequency * (grid_x * np.cos(angle) + grid_y * np.sin(angle)))
    return _normalise(field)


def _speckle(size: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Sparse bright specks on a dark field."""
    field = rng.exponential(0.12, (size, size))
    return _normalise(cv2.GaussianBlur(field, (0, 0), float(rng.uniform(0.6, 2.0))))


def _bimodal(size: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """A bright blob on a near-black field."""
    axis = np.linspace(-1.0, 1.0, size)
    grid_x, grid_y = np.meshgrid(axis, axis)
    centre_x, centre_y = rng.uniform(-0.4, 0.4, 2)
    radius = float(rng.uniform(0.25, 0.6))
    blob = np.exp(-(((grid_x - centre_x) ** 2 + (grid_y - centre_y) ** 2) / (2.0 * radius**2)))
    return _normalise(blob + 0.05 * rng.random((size, size)))


GENERATORS = {
    "fbm": _fbm,
    "bandpass": _bandpass,
    "ramp": _ramp,
    "interference": _interference,
    "speckle": _speckle,
    "bimodal": _bimodal,
}


def make_texture(kind: str, size: int, seed: int) -> NDArray[np.uint8]:
    """Generate one reference texture."""
    if kind not in GENERATORS:
        raise KeyError(f"unknown texture kind {kind!r}; expected one of {sorted(GENERATORS)}")
    rng = np.random.default_rng(seed)
    field = GENERATORS[kind](size, rng)
    field = np.power(field, float(rng.uniform(0.45, 2.2)))
    low = float(rng.uniform(0.0, 0.35))
    high = float(rng.uniform(0.65, 1.0))
    return np.rint(255.0 * (low + (high - low) * field)).clip(0, 255).astype(np.uint8)


def build_bank(out_dir: Path, *, count: int, size: int, seed: int) -> None:
    """Write `count` textures; texture i uses `seed + i`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        kind = KINDS[index % len(KINDS)]
        name = f"{index:03d}_{kind}.png"
        if not cv2.imwrite(str(out_dir / name), make_texture(kind, size, seed + index)):
            raise OSError(f"failed to write {out_dir / name}")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        default="assets/style_textures",
        help="Destination directory, relative to the repository root unless absolute",
    )
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="Number of textures")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="Texture edge length in px")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Base seed")
    return parser


def main() -> int:
    """Generate the textures."""
    args = build_parser().parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    build_bank(out_dir, count=args.count, size=args.size, seed=args.seed)
    print(f"wrote {args.count} textures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
