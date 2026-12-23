"""Draw assets/domain_gap.png, assets/error_vs_range.png and assets/demo.gif from the results.

The demo also needs the SPEED+ images; the other figures need only `results/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from speedpose.config import load_config, resolve_path
from speedpose.data.speedplus import load_split
from speedpose.engine.evaluate import samples_path
from speedpose.geometry.camera import load_camera
from speedpose.geometry.conventions import load_convention, quat_to_rotation_matrix
from speedpose.geometry.projection import WIREFRAME_EDGES, load_wireframe, project_points

REPO_ROOT = Path(__file__).resolve().parents[1]

FIGURES = ("domain_gap", "error_vs_range", "demo_gif")
DOMAINS = ("synthetic", "lightbox", "sunlamp")
RUN_LABELS = {
    "keypoint_a0": "A0: no augmentation",
    "keypoint_a1": "A1: photometric",
    "keypoint_a2": "A2: photometric + style",
}
RUN_COLOURS = ("#257de0", "#f47230", "#00b894")
DOMAIN_COLOURS = dict(zip(DOMAINS, RUN_COLOURS, strict=True))

# Demo GIF
TRUTH_COLOUR = (0, 255, 0)
PREDICTED_COLOUR = (255, 0, 255)
BACKGROUND = (18, 18, 22)
TEXT = (245, 245, 245)
TEXT_DIM = (170, 170, 178)
PANEL_PX = 512
HEADER_PX = 100
FOOTER_PX = 34
FRAME_MS = 600
PANEL_MARGIN = 1.8
GIF_COLOURS = 64
RANGE_BANDS_M = ((2.2, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 10.1))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", choices=[*FIGURES, "all"], default="all")
    parser.add_argument("--results-dir", default="results", help="Directory of results JSONs")
    parser.add_argument("--out-dir", default="assets", help="Output directory")
    parser.add_argument("--root", default="data/speedplus", help="Dataset root (demo_gif only)")
    parser.add_argument("--demo-run", default="keypoint_a2", help="Run shown in the demo")
    parser.add_argument("--demo-domain", default="lightbox", choices=DOMAINS)
    parser.add_argument("--demo-frames", type=int, default=36)
    parser.add_argument("--seed", type=int, default=1337, help="Seed for the demo frames")
    return parser


def style_axis(axis: plt.Axes) -> None:
    """Horizontal grid lines and no box."""
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def draw_domain_gap(results_dir: Path, out_path: Path) -> None:
    """Capped E_pose and solved fraction of the keypoint models, end to end."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    positions = np.arange(len(DOMAINS), dtype=np.float64)
    width = 0.26
    panels = (
        ("e_pose_capped_mean", 1.0, "capped E_pose, mean over all samples [rad]", "{:.2f}"),
        ("solved_rate", 100.0, "samples with a pose [%]", "{:.1f}"),
    )
    for index, (run, label) in enumerate(RUN_LABELS.items()):
        rows = [
            json.loads((results_dir / run / f"{domain}_predicted_crop.json").read_text("utf-8"))
            for domain in DOMAINS
        ]
        for axis, (key, scale, _, text) in zip(axes, panels, strict=True):
            bars = axis.bar(
                positions + (index - 1) * (width + 0.02),
                [row[key] * scale for row in rows],
                width=width,
                label=label,
                color=RUN_COLOURS[index],
            )
            axis.bar_label(bars, fmt=text, fontsize=8, color="#444444", padding=2)
    for axis, (_, _, ylabel, _) in zip(axes, panels, strict=True):
        axis.set_xticks(positions, DOMAINS)
        axis.set_ylabel(ylabel)
        style_axis(axis)
    axes[1].set_ylim(0, 105)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(out_path, dpi=130)
    plt.close(figure)


def load_samples(results_dir: Path, run: str, domain: str) -> dict[str, NDArray[Any]]:
    """The per-sample results of the end-to-end evaluation."""
    path = samples_path(results_dir / run / f"{domain}_predicted_crop.json")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files if key != "meta"}


def draw_error_vs_range(results_dir: Path, out_path: Path, config: dict[str, Any]) -> None:
    """Median E_pose of solved samples and the unsolved fraction, against range, for A2."""
    edges = np.array(config["eval"]["range_bin_edges_m"], dtype=np.float64)
    minimum = int(config["eval"]["range_bin_min_samples"])
    centres = 0.5 * (edges[:-1] + edges[1:])

    figure, (top, bottom) = plt.subplots(1, 2, figsize=(11, 4.2))
    for domain in DOMAINS:
        samples = load_samples(results_dir, "keypoint_a2", domain)
        solved = np.isfinite(samples["e_pose"])
        medians, unsolved = [], []
        for start, stop in zip(edges[:-1], edges[1:], strict=True):
            in_bin = (samples["range_m"] >= start) & (samples["range_m"] < stop)
            errors = samples["e_pose"][in_bin & solved]
            medians.append(np.median(errors) if errors.size >= minimum else np.nan)
            unsolved.append(100.0 * (~solved[in_bin]).mean() if in_bin.sum() >= minimum else np.nan)
        style = {"color": DOMAIN_COLOURS[domain], "marker": "o", "markersize": 6, "linewidth": 2}
        top.plot(centres, medians, label=domain, **style)
        bottom.plot(centres, unsolved, **style)

    top.set_yscale("log")
    top.set_ylabel("median E_pose of solved samples [rad]")
    bottom.set_ylabel("samples without a pose [%]")
    bottom.set_ylim(0, 105)
    for axis in (top, bottom):
        axis.set_xlabel("ground-truth range [m]")
        style_axis(axis)
    figure.legend(*top.get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(out_path, dpi=130)
    plt.close(figure)


def draw_wireframe(
    canvas: NDArray[np.uint8],
    points: NDArray[np.float64],
    visible: NDArray[np.bool_],
    colour: tuple[int, int, int],
) -> None:
    """Draw the projected wireframe in place."""
    pixels = [
        tuple(int(value) for value in np.rint(p)) if v else None
        for p, v in zip(points, visible, strict=True)
    ]
    for start, end in WIREFRAME_EDGES:
        if pixels[start] and pixels[end]:
            cv2.line(canvas, pixels[start], pixels[end], colour, 2, cv2.LINE_AA)
    for pixel in pixels:
        if pixel:
            cv2.circle(canvas, pixel, 4, colour, -1, cv2.LINE_AA)


def put_text(
    canvas: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.4,
    colour: tuple[int, int, int] = TEXT,
) -> None:
    """Draw one line of text in place."""
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def pick_rows(samples: dict[str, NDArray[Any]], count: int, seed: int) -> list[int]:
    """Random solved frames, the same number per range band, ordered near to far."""
    rng = np.random.default_rng(seed)
    ranges = samples["range_m"]
    chosen: list[int] = []
    for low, high in RANGE_BANDS_M:
        candidates = np.flatnonzero(samples["success"] & (ranges >= low) & (ranges < high))
        take = min(max(1, count // len(RANGE_BANDS_M)), candidates.size)
        chosen.extend(int(row) for row in rng.choice(candidates, size=take, replace=False))
    return sorted(chosen, key=lambda row: ranges[row])


def demo_header(run: str, domain: str, solved: int, total: int, frames: int) -> NDArray[np.uint8]:
    """The strip above every frame."""
    strip = np.full((HEADER_PX, PANEL_PX, 3), BACKGROUND, dtype=np.uint8)
    put_text(strip, f"SPEED+ {domain}  |  {run} + PnP  |  predicted box, end to end", (12, 22))
    put_text(
        strip,
        f"{solved:,} of {total:,} frames produced a pose ({100.0 * solved / total:.1f}%);"
        f" these {frames} are sampled from those",
        (12, 45),
    )
    put_text(
        strip,
        "Independently sampled poses ordered near to far, not a trajectory",
        (12, 66),
        scale=0.37,
        colour=TEXT_DIM,
    )
    for left, colour, label in (
        (12, TRUTH_COLOUR, "ground truth"),
        (162, PREDICTED_COLOUR, "predicted"),
    ):
        cv2.rectangle(strip, (left, 80), (left + 18, 92), colour, -1)
        put_text(strip, label, (left + 24, 91), scale=0.37, colour=TEXT_DIM)
    return strip


def demo_panel(
    image: NDArray[np.uint8],
    box: NDArray[np.float64],
    truth: tuple[NDArray[np.float64], NDArray[np.bool_]],
    predicted: tuple[NDArray[np.float64], NDArray[np.bool_]],
) -> NDArray[np.uint8]:
    """Crop to the target and the predicted wireframe, resize, and draw both wireframes."""
    points = predicted[0][predicted[1]]
    lower = np.minimum(box[:2], points.min(axis=0)) if points.size else box[:2]
    upper = np.maximum(box[2:], points.max(axis=0)) if points.size else box[2:]
    centre = (lower + upper) / 2.0
    half = max(float((upper - lower).max()) * PANEL_MARGIN / 2.0, 32.0)
    height, width = image.shape
    x0, y0 = np.maximum(np.floor(centre - half), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(centre + half), (width, height)).astype(int)

    crop = image[y0:y1, x0:x1]
    scale = PANEL_PX / max(crop.shape)
    size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
    resized = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    left, top = (PANEL_PX - size[0]) // 2, (PANEL_PX - size[1]) // 2
    panel = np.full((PANEL_PX, PANEL_PX), 12, dtype=np.uint8)
    panel[top : top + size[1], left : left + size[0]] = resized

    canvas = cv2.cvtColor(panel, cv2.COLOR_GRAY2RGB)
    for (pose_points, visible), colour in ((truth, TRUTH_COLOUR), (predicted, PREDICTED_COLOUR)):
        draw_wireframe(canvas, (pose_points - (x0, y0)) * scale + (left, top), visible, colour)
    return canvas


def draw_demo_gif(
    results_dir: Path,
    out_path: Path,
    config: dict[str, Any],
    root: Path,
    *,
    run: str,
    domain: str,
    frames: int,
    seed: int,
) -> None:
    """Overlay ground-truth and predicted wireframes on sampled frames."""
    samples = load_samples(results_dir, run, domain)
    camera = load_camera(root / "camera.json")
    wireframe = load_wireframe(resolve_path(config, "wireframe", repo_root=REPO_ROOT))
    convention = load_convention(resolve_path(config, "pose_convention", repo_root=REPO_ROOT))
    split = "validation" if domain == "synthetic" else "test"
    by_name = {sample.filename: sample for sample in load_split(root, domain, split).samples}

    def project(q: NDArray[np.float64], t: NDArray[np.float64]) -> tuple:
        rotation = quat_to_rotation_matrix(q.astype(np.float64), convention)
        return project_points(
            wireframe,
            rotation,
            t.astype(np.float64),
            camera,
            apply_distortion=convention.apply_distortion,
        )

    rows = pick_rows(samples, frames, seed)
    header = demo_header(
        run, domain, int(samples["success"].sum()), len(samples["success"]), len(rows)
    )
    canvases = []
    for row in rows:
        sample = by_name[str(samples["filename"][row])]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"could not read image: {sample.image_path}")
        panel = demo_panel(
            image,
            samples["bbox_gt"][row].astype(np.float64),
            project(sample.quaternion, sample.translation),
            project(samples["q_pred"][row], samples["t_pred"][row]),
        )
        footer = np.full((FOOTER_PX, PANEL_PX, 3), BACKGROUND, dtype=np.uint8)
        put_text(
            footer,
            f"{sample.image_path.stem}   {samples['range_m'][row]:.2f} m   "
            f"E_R {np.degrees(samples['e_r'][row]):.2f} deg   "
            f"E_t {samples['e_t'][row] * 1000:.0f} mm   "
            f"{samples['n_inliers'][row]}/{len(wireframe)} inliers",
            (12, 22),
        )
        frame = Image.fromarray(np.vstack([header, panel, footer]))
        canvases.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=GIF_COLOURS))
    canvases[0].save(
        out_path,
        save_all=True,
        append_images=canvases[1:],
        duration=FRAME_MS,
        loop=0,
        optimize=True,
    )


def main() -> int:
    """Draw the requested figures."""
    args = build_parser().parse_args()
    results_dir = REPO_ROOT / args.results_dir
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(REPO_ROOT / "configs" / "base.yaml")

    if args.figure in ("domain_gap", "all"):
        draw_domain_gap(results_dir, out_dir / "domain_gap.png")
    if args.figure in ("error_vs_range", "all"):
        draw_error_vs_range(results_dir, out_dir / "error_vs_range.png", config)
    if args.figure in ("demo_gif", "all"):
        draw_demo_gif(
            results_dir,
            out_dir / "demo.gif",
            config,
            Path(args.root),
            run=args.demo_run,
            domain=args.demo_domain,
            frames=args.demo_frames,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
