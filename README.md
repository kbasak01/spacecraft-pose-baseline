# spacecraft-pose-baseline

This repository estimates the 6DOF pose of the Tango spacecraft from a single grayscale image. A detector finds the
spacecraft, a heatmap network predicts 11 keypoints in the crop, and Perspective-n-Point (PnP) turns them into a pose.
The backbones start from ImageNet weights, and the models train on the synthetic images of
[SPEED+](https://purl.stanford.edu/wv398fc4383) only. They are tested on synthetic images and on its two
hardware-in-the-loop (HIL) domains, `lightbox` and `sunlamp`, where a mock-up is photographed under Earth-albedo and
direct-sunlight conditions. The networks export to ONNX, with measured latency.

![Ground-truth and predicted wireframes on lightbox images](assets/demo.gif)

*Ground truth (green) and end-to-end prediction (magenta) on 36 `lightbox` images. They are sampled from the 53.9% of
images for which the pipeline returns a pose, and ordered by range; `lightbox` is not a video.*

## Results

The table shows `keypoint_a2`, the best model on the two HIL domains, with boxes from the detector. E_R is the
rotation error, E_t the translation error, and E_pose = E_R + E_t / range in radians. The medians cover only the
images with a pose. The capped E_pose covers all images: the relative translation error is capped at 1, and an image
without a pose scores pi + 1.

| Domain | Images | With a pose | E_R median | E_t median | E_pose capped, mean | Ratio to synthetic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic` validation | 11,994 | 93.0% | 0.673 deg | 19.4 mm | 0.3072 | |
| `lightbox` | 6,740 | 53.9% | 2.059 deg | 70.7 mm | 1.9501 | 6.35 |
| `sunlamp` | 2,791 | 13.0% | 4.071 deg | 111.3 mm | 3.6236 | 11.80 |

The pipeline fails on most `sunlamp` images: 87.0% get no pose. On `synthetic`, `keypoint_a1` is slightly better, with a
capped E_pose of 0.2911 and a pose for 93.4% of the images.

**Augmentation.** Photometric augmentation (A1) raises the share of `lightbox` images with a pose from 15.1% to 49.8%.
Matching the image histogram to procedural textures (A2) raises it to 53.9%. A0 also trains without crop jitter, so
the step from A0 to A1 changes two things. All three use the same detector, which was trained with A1 augmentation.

![Capped pose error and share of images with a pose for A0, A1 and A2](assets/domain_gap.png)

**Detector.** The median intersection over union (IoU) of the boxes is 0.922 on `synthetic`, 0.806 on `lightbox` and
0.729 on `sunlamp`. With ground-truth boxes, `keypoint_a2` returns a pose for 65.3% of `lightbox` and 24.2% of
`sunlamp` images.

**Range.** The share of images without a pose is highest at close range, in all three domains. On `lightbox`, the median
error of the solved images grows with range. The error curves leave out bins with fewer than 25 solved images.

![Pose error and share of images without a pose against range](assets/error_vs_range.png)

**Direct regression.** A ResNet-18 that regresses the pose directly always returns one, but with larger errors. With
ground-truth boxes and A2 augmentation, its mean E_pose over all images is 0.1749 on `synthetic` and 0.6335 on
`lightbox`. The keypoint model reaches 0.0191 and 0.0683, but only over the images that it solves. On capped E_pose,
direct regression scores lower on `lightbox` (0.633 against 1.483), because it never pays the penalty for a missing
pose.

### Latency

Batch size 1 on an RTX A4000 desktop GPU, with 500 timed iterations, as p50 / p99 in milliseconds. Copies between host
and GPU are not included. In a repeat run, medians below 3 ms changed by up to about 20%.

| Model | Precision | TensorRT | CUDA | CPU | PyTorch (CUDA) |
| --- | --- | ---: | ---: | ---: | ---: |
| detector | fp32 | 1.101 / 2.870 | 1.996 / 4.519 | 2.542 / 3.371 | 7.728 / 10.786 |
| detector | fp16 | 1.010 / 2.398 | 3.037 / 5.967 | 2.192 / 2.377 | |
| `keypoint_a2` | fp32 | 1.221 / 1.871 | 2.044 / 4.750 | 17.769 / 18.479 | 4.599 / 5.598 |
| `keypoint_a2` | fp16 | 1.265 / 2.244 | 2.031 / 5.062 | 17.879 / 18.828 | |

A full frame, from image to pose, takes 17.53 ms at p50 and 70.10 ms at p99 with ONNX Runtime on CUDA (fp32), and
28.63 ms and 80.40 ms with PyTorch. PnP takes 0.75 ms at p50 and 50.88 ms at p99, because its random sampling uses all
iterations when it finds no consensus. These times are for `keypoint_a1` on 64 `synthetic` images, repeated to 500
runs, so the p99 is only indicative.

All tables are in [`results/TABLES.md`](results/TABLES.md).

## Method

- **Detector.** MobileNetV3-Small on the full image, resized to 224x224. It regresses one box with an L1 loss.
- **Keypoint network.** ResNet-18 with three transposed convolutions, on a 256x256 crop with a 1.3 margin. It outputs
  11 heatmaps at 64x64. A two-pass soft-argmax first locates each peak, then takes a centroid in a window around it.
- **PnP.** Random sample consensus (RANSAC) with an efficient PnP (EPnP) solver, a 5 px threshold in full-image pixels
  and at least 6 inliers, then a refinement on the inliers. An image without enough inliers gets no pose.
- **Training.** AdamW, exponential learning-rate decay, weight averaging and bf16. The pose models keep the checkpoint
  with the lowest capped E_pose on `synthetic` validation, the detector the one with the highest median IoU. The test
  domains are not used for training or selection.
- **Augmentation.** A0 has none. A1 adds brightness, contrast, gamma, blur, noise, JPEG artifacts, sun flare and
  dropout. A2 adds the histogram matching. The textures are generated, so no test images enter the training.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/speedpose/geometry/` | Camera model, pose convention, projection, PnP, pose metrics (NumPy and OpenCV only) |
| `src/speedpose/data/` | SPEED+ labels, crop cache, datasets, augmentation, heatmaps |
| `src/speedpose/models/` | Detector, keypoint network, soft-argmax, direct regression |
| `src/speedpose/engine/` | Training, evaluation, pose scoring |
| `src/speedpose/export/` | ONNX export, comparison with PyTorch, latency benchmark |
| `src/speedpose/pipeline.py` | End-to-end inference on one image |
| `scripts/` | Command-line tools |
| `configs/` | One config per model |
| `results/` | Metrics per model and domain, latency, tables |
| `assets/` | Tango wireframe, style textures, figures, and a sample of 20 generated images with real SPEED+ labels |

## Installation

Python 3.11 and [uv](https://docs.astral.sh/uv/). Training needs an NVIDIA GPU.

```bash
git clone https://github.com/kbasak01/spacecraft-pose-baseline.git
cd spacecraft-pose-baseline
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match   # CPU only: requirements-ci.txt
uv pip install -e . --no-deps
make smoke    # one short training epoch on assets/sample, runs on the CPU
```

## Data and weights

Download SPEED+ (17 GB) from the [Stanford Digital Repository](https://purl.stanford.edu/wv398fc4383) and link it to
`data/speedplus`:

```bash
curl -L -C - -O https://stacks.stanford.edu/file/druid:wv398fc4383/speedplusv2.zip
unzip -q speedplusv2.zip -d ~/datasets
mkdir -p data && ln -s ~/datasets/speedplusv2 data/speedplus
python scripts/audit_dataset.py --root data/speedplus    # checks counts, files and labels
make labels                                              # 2D keypoints and boxes from the pose labels
```

The release holds the two checkpoints behind the first results table:

```bash
gh release download v1.0 -R kbasak01/spacecraft-pose-baseline -D release
mkdir -p runs/detector runs/keypoint_a2
mv release/detector-best.pt runs/detector/best.pt
mv release/keypoint_a2-best.pt runs/keypoint_a2/best.pt
```

The other models have to be trained.

## Usage

Evaluate the released models end to end; `--domain` is `synthetic`, `lightbox` or `sunlamp`:

```bash
python scripts/evaluate.py --config configs/keypoint_a2.yaml --domain lightbox \
    --checkpoint runs/keypoint_a2/best.pt --crop-source predicted_crop \
    --detector-checkpoint runs/detector/best.pt
```

Estimate the pose in one image:

```python
import cv2
from speedpose.config import load_config
from speedpose.pipeline import PosePipeline

pipeline = PosePipeline(
    config=load_config("configs/keypoint_a2.yaml"),
    detector_checkpoint="runs/detector/best.pt",
    keypoint_checkpoint="runs/keypoint_a2/best.pt",
    dataset_root="data/speedplus",   # for camera.json
)
result = pipeline(cv2.imread("data/speedplus/lightbox/images/img000001.jpg", cv2.IMREAD_GRAYSCALE))
if result.pnp.success:
    print(result.pnp.rotation, result.pnp.translation)   # body to camera, meters
```

Reproduce everything:

```bash
make cache       # training and validation crops, about 6 GB
make cache-hil   # test crops, for the evaluation with ground-truth boxes
make train       # all seven models
make evaluate    # every model on every domain
make export      # ONNX graphs, compared with PyTorch
make bench       # latency; needs TensorRT
make tables figures
```

One model trains with `python scripts/train.py --config configs/keypoint_a2.yaml`. On the A4000, the detector took
23 minutes and each keypoint model 1.6 to 1.7 hours, without validation (`results/training.json`).

## Limitations

- Every model was trained once, so there is no variance across seeds. Two 10-epoch runs with the same seed differ by
  2.55% in capped E_pose (`results/seed_repeat.json`).
- The keypoint network is not numerically equal after export. On 512 `synthetic` images, the fp32 graph on CUDA moved
  a `keypoint_a2` keypoint by up to 3.2 crop pixels and the pose by up to 0.99 deg; the fp16 graph by up to 13.8 crop
  pixels and 4.40 deg. Heatmaps with two similar peaks can flip the soft-argmax window. By default, both libraries
  compute convolutions in TF32, a GPU format with a 10-bit mantissa. With TF32 off (192 images), the largest fp32
  difference is 6.7e-03 crop pixels for `keypoint_a2`, and 2.4e-07 of the image size for the detector boxes.
- The latencies are from a desktop GPU and do not transfer to embedded hardware.
- No domain adaptation is used.

[pose-with-error-bars](https://github.com/kbasak01/pose-with-error-bars) adds conformal uncertainty to this pipeline.

## License

The code is under the [MIT License](LICENSE). SPEED+ is under CC BY-NC-SA 4.0 and is not included. Its NonCommercial and
ShareAlike terms also apply to the released weights, the labels in `assets/sample` and `assets/demo.gif`. The Tango
wireframe is from [speedplusbaseline](https://github.com/tpark94/speedplusbaseline) (MIT, Copyright (c) 2021 SLAB
Group).

- T. H. Park, M. Märtens, G. Lecuyer, D. Izzo and S. D'Amico, "SPEED+: Next-Generation Dataset for Spacecraft Pose
  Estimation across Domain Gap", IEEE Aerospace Conference, 2022.
  [doi:10.1109/AERO53065.2022.9843439](https://doi.org/10.1109/AERO53065.2022.9843439)
- T. H. Park, S. Sharma and S. D'Amico, "Towards Robust Learning-Based Pose Estimation of Noncooperative Spacecraft",
  2019. [arXiv:1909.00392](https://arxiv.org/abs/1909.00392)
- T. H. Park and S. D'Amico, "Robust Multi-Task Learning and Online Refinement for Spacecraft Pose Estimation across
  Domain Gap", 2022. [arXiv:2203.04275](https://arxiv.org/abs/2203.04275)

## Author

Kumardip Basak
