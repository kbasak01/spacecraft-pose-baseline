"""Project the wireframe with every ground-truth pose to get 2D keypoints and boxes.

SPEED+ has pose labels only. Each `{domain}_{split}.npz` holds the keypoints in full-frame pixels, a
visibility mask, the tight box around the visible keypoints and the range in metres.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from speedpose.data.speedplus import Domain, Split, load_split
from speedpose.geometry.camera import CameraIntrinsics, load_camera
from speedpose.geometry.conventions import PoseConvention, load_convention, quat_to_rotation_matrix
from speedpose.geometry.projection import NUM_KEYPOINTS, load_wireframe, project_points

# (domain, split, evaluation only)
_SPLITS: tuple[tuple[Domain, Split, bool], ...] = (
    ("synthetic", "train", False),
    ("synthetic", "validation", False),
    ("lightbox", "test", True),
    ("sunlamp", "test", True),
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/speedplus", help="Dataset root")
    parser.add_argument(
        "--wireframe", default="assets/tango_keypoints_3d.npy", help="[11,3] wireframe asset"
    )
    parser.add_argument(
        "--convention",
        default="configs/pose_convention.yaml",
        help="Pose convention",
    )
    parser.add_argument("--config", default="configs/base.yaml", help="Shared settings")
    parser.add_argument(
        "--out-dir", default=None, help="Override paths.keypoint_labels from the config"
    )
    return parser


def build_split_labels(
    root: str | Path,
    domain: Domain,
    split: Split,
    wireframe: NDArray[np.float64],
    intrinsics: CameraIntrinsics,
    convention: PoseConvention,
) -> dict[str, NDArray[np.generic]]:
    """Project the wireframe through every pose in one split."""
    index = load_split(root, domain, split)
    count = len(index)

    filenames = np.empty(count, dtype=object)
    keypoints_2d = np.full((count, NUM_KEYPOINTS, 2), np.nan, dtype=np.float32)
    visible = np.zeros((count, NUM_KEYPOINTS), dtype=bool)
    bbox_tight = np.full((count, 4), np.nan, dtype=np.float32)
    range_m = np.zeros(count, dtype=np.float32)

    for position, sample in enumerate(index.samples):
        rotation = quat_to_rotation_matrix(sample.quaternion, convention)
        points_2d, valid = project_points(
            wireframe,
            rotation,
            sample.translation,
            intrinsics,
            apply_distortion=convention.apply_distortion,
        )

        filenames[position] = sample.filename
        keypoints_2d[position] = points_2d.astype(np.float32)
        visible[position] = valid
        range_m[position] = float(np.linalg.norm(sample.translation))

        if valid.any():
            seen = points_2d[valid]
            bbox_tight[position] = np.concatenate([seen.min(axis=0), seen.max(axis=0)]).astype(
                np.float32
            )

    return {
        "filenames": filenames.astype(np.str_),
        "keypoints_2d": keypoints_2d,
        "visible": visible,
        "bbox_tight": bbox_tight,
        "range_m": range_m,
    }


def main() -> int:
    """Build the labels of every split."""
    args = build_parser().parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir or config["paths"]["keypoint_labels"])
    out_dir.mkdir(parents=True, exist_ok=True)

    intrinsics = load_camera(Path(args.root) / "camera.json")
    wireframe = load_wireframe(args.wireframe)
    convention = load_convention(args.convention)

    for domain, split, eval_only in _SPLITS:
        labels = build_split_labels(args.root, domain, split, wireframe, intrinsics, convention)
        out_path = out_dir / f"{domain}_{split}.npz"
        np.savez_compressed(
            out_path,
            **labels,
            meta=np.asarray(
                json.dumps(
                    {
                        "domain": domain,
                        "split": split,
                        "eval_only": eval_only,
                        "wireframe": str(args.wireframe),
                        "quaternion_order": convention.quaternion_order,
                        "transpose_rotation": convention.transpose_rotation,
                        "apply_distortion": convention.apply_distortion,
                        "resolved_by": convention.resolved_by,
                        "intrinsics": {
                            "fx": intrinsics.fx,
                            "fy": intrinsics.fy,
                            "cx": intrinsics.cx,
                            "cy": intrinsics.cy,
                            "width": intrinsics.width,
                            "height": intrinsics.height,
                        },
                    }
                ),
                dtype=np.str_,
            ),
        )

        per_sample = labels["visible"].sum(axis=1)
        print(
            f"{domain}/{split:<11} {len(per_sample):>6} samples  "
            f"mean visible {per_sample.mean():.2f}  "
            f"fewer than 6 visible {int((per_sample < 6).sum()):>3}  -> {out_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
