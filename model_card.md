<p align="center">
  <img src="https://nvidia-isaac.github.io/FoundationFlow/assets/figures/teaser.webp" alt="FoundationFlow predicts dense 3D scene flow from two RGB-D frames and leads on six out-of-distribution benchmarks." width="100%">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.02196">Paper</a> | <a href="https://nvidia-isaac.github.io/FoundationFlow/">Project page</a> | <a href="https://github.com/nvidia-isaac/FoundationFlow">Code</a> | <a href="https://huggingface.co/datasets/nvidia/FoundationFlow-Synthetic-Dataset">Dataset</a> | <a href="https://huggingface.co/collections/nvidia/foundationflow">Collection</a>
</p>

# Model Overview

### Description:
FoundationFlow estimates dense 3D scene flow, the motion of every visible surface point, between two
RGB-D frames that share camera intrinsics. It regresses optical flow and inverse-depth change per
pixel with a recurrent coarse-to-fine decoder on frozen DINOv3 features. It is trained only on
simulated data and evaluated zero-shot on real and synthetic benchmarks. FoundationFlow was
developed by NVIDIA. Built with DINOv3.

This model is for research and development only.

### License/Terms of Use:
GOVERNING DOWNLOAD TERMS: Use of the model is governed by the [NVIDIA License](https://github.com/nvidia-isaac/FoundationFlow/blob/main/LICENSE).

ADDITIONAL INFORMATION: [MIT License](https://opensource.org/license/mit), [BSD 3-Clause License](https://opensource.org/license/BSD-3-Clause), [DINOv3 License](https://github.com/nvidia-isaac/FoundationFlow/blob/main/foundationflow/model/backbones/dinov3/LICENSE.md), and [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode.en). The checkpoint's frozen DINOv3 ViT-L/16 weights are Meta's, unmodified, and remain governed by the DINOv3 License.

### Deployment Geography:
Global

### Use Case:
Researchers and developers in robotics, autonomous systems, and 3D vision who need dense motion of
dynamic scenes from RGB-D input, for example to separate independently moving objects from camera
motion or to track manipulated objects.

### Release Date:
GitHub 12/21/2026 via [https://github.com/nvidia-isaac/FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow) <br>
Hugging Face 12/21/2026 via [https://huggingface.co/nvidia/FoundationFlow](https://huggingface.co/nvidia/FoundationFlow) <br>

## Reference(s):
- Paper: [FoundationFlow: Simple, Direct, and Zero-Shot Scene Flow Estimation](https://arxiv.org/abs/2612.02196)
- Code: [nvidia-isaac/FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow)
- Backbone: [DINOv3](https://github.com/facebookresearch/dinov3)

## Model Architecture:
**Architecture Type:** Other: Hybrid: Transformer and Recurrent Neural Network

**Network Architecture:** Other: FoundationFlow (a new architecture, described below)
- Frozen DINOv3 ViT-L/16 (LVD-1689M) encoder.
- Trained context pyramid (DPT-style) and matching pyramid (DINOv3 features combined with a shallow
  CNN), at strides 16, 8, 4, and 2.
- Direct recurrent decoder: a ConvGRU updates the scene flow `(du, dv, d(1/Z))` from local
  correlation lookups, with 4, 5, 5, and 6 iterations per level. A robust rigid fit to the current
  estimate is an extra input.
- Training-free camera-motion fusion of the inverse-depth change at inference.

**This model was developed based on:** DINOv3 ViT-L/16 (LVD-1689M), used frozen.

**Number of model parameters:** 1.4*10^7 trained parameters, plus 3.0*10^8 frozen DINOv3 parameters.

## Input(s):
**Input Type(s):** Image, Other: depth maps, camera intrinsics

**Input Format(s):**
- Image: Red, Green, Blue (RGB), uint8
- Depth: float32, meters
- Camera intrinsics: 3×3 matrix

**Input Parameters:**
- Image: Two-Dimensional (2D)
- Depth: Two-Dimensional (2D)
- Camera intrinsics: 3×3 matrix

**Other Properties Related to Input:** Two RGB frames and their two depth maps, sharing one set of
intrinsics. Any resolution is accepted (internally padded to a multiple of 16). Missing depth may be
marked by zero. A depth scale converts meters into the model's depth units (default 2.0 per meter
for room-scale scenes).

## Output(s)
**Output Type(s):** Other: dense optical flow, inverse-depth change, 3D scene flow

**Output Format(s):**
- Dense optical flow: float32, pixels
- Inverse-depth change: float32, inverse depth units
- 3D scene flow: float32, meters

**Output Parameters:**
- Dense optical flow: Two-Dimensional (2D), `(H, W, 2)`
- Inverse-depth change: Two-Dimensional (2D), `(H, W)`
- 3D scene flow: Two-Dimensional (2D), `(H, W, 3)`

**Other Properties Related to Output:** 3D flow is in meters in the frame-1 camera frame.

Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging
NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves
faster training and inference times compared to CPU-only solutions.

## Software Integration:
**Runtime Engine(s):**
* PyTorch

**Supported Hardware Microarchitecture Compatibility:**
* NVIDIA Ampere
* NVIDIA Hopper
* NVIDIA Lovelace

**Supported Operating System(s):**
* Linux

The integration of foundation and fine-tuned models into AI systems requires additional testing using
use-case-specific data to ensure safe and effective deployment. Following the V-model methodology,
iterative testing and validation at both unit and system levels are essential to mitigate risks, meet
technical and functional requirements, and ensure compliance with safety and ethical standards before
deployment.

## Model Version(s):
FoundationFlow (`foundationflow_v1.pth`), the model reported in the paper.

## Training, Testing, and Evaluation Datasets:

## Training Dataset:
**Link:** [FoundationFlow Synthetic Dataset (FFSD)](https://huggingface.co/datasets/nvidia/FoundationFlow-Synthetic-Dataset).
The other training datasets are publicly available from their authors.

All training data is rendered. No real images are used.
- FlyingThings3D, Monkaa, Driving (synthetic objects, animation, driving)
- Virtual KITTI 2 (synthetic driving)
- MPI Sintel (animation)
- FoundationFlow Synthetic Dataset (FFSD), rendered in NVIDIA Isaac Sim: FFSD-Robotics (Franka,
  Galbot, and AgiBot robots performing manipulation tasks) and FFSD-Human (motion generated with
  Kimodo on skinned characters in furnished rooms).

### Data Modality:
* Image (RGB)
* Other: depth maps
* Other: camera intrinsics
* Other: scene-flow ground truth

### Training Data Size:
* Image: 1 Million to 1 Billion Images (two RGB frames per pair, about 2.2 million frame pairs)
* Other (depth maps): 1 Million to 1 Billion depth maps (two per frame pair)
* Other (camera intrinsics): 1 Million to 1 Billion intrinsics matrices (one per frame pair)
* Other (scene-flow ground truth): 1 Million to 1 Billion dense scene-flow fields (one per frame pair)

**Data Collection Method by dataset:** Synthetic

**Labeling Method by dataset:** Synthetic (rendered ground truth)

**Properties:** 2,191,658 rendered RGB-D frame pairs with dense scene-flow ground truth:
FlyingThings3D 68,096, Monkaa 17,232, Driving 8,768, Virtual KITTI 2 21,210, Sintel 1,041,
FFSD-Robotics 1,651,816, and FFSD-Human 423,495. All content is machine-generated; FFSD-Human uses
synthetic characters and contains no personal data. The data contains no text or speech, so linguistic
characteristics are not applicable.

### Testing Dataset:
Held-out splits of the training datasets, never trained on, used to monitor validation loss during
training:
- FlyingThings3D (test split)
- FFSD-Robotics (held-out Franka, Galbot, and AgiBot episodes)
- FFSD-Human (held-out sequences)

**Data Collection Method by dataset:** Synthetic

**Labeling Method by dataset:** Synthetic (rendered ground truth)

**Properties:** 493 rendered RGB-D frame pairs with dense scene-flow ground truth: FlyingThings3D 100,
FFSD-Robotics 273, and FFSD-Human 120. All content is machine-generated and contains no personal data.
The data contains no text or speech, so linguistic characteristics are not applicable.

### Evaluation Dataset:
All benchmarks are out-of-distribution: none is used for training or checkpoint selection.
- KITTI 2015 scene flow (training frames 157–199), driving, real.
- Spring (9 training scenes), animation, synthetic.
- ADT-Flow, built from Aria Digital Twin, egocentric, real.
- Dynamic Replica, indoor dynamic, synthetic.
- Panoptic Studio from TAPVid-3D, human motion, real.
- DROID-Flow, built from DROID, robot manipulation, real.

**Benchmark Score:**

| Benchmark | Metrics | FoundationFlow |
|---|---|---|
| KITTI 2015 | D2 / Fl / SF outliers (%) | 3.87 / 4.23 / 5.51 |
| Spring | D2 / Fl / SF outliers (%, 1 px) | 9.97 / 7.28 / 13.71 |
| ADT-Flow | EPE2D (px) / EPE3D (mm) / <1 px (%) | 0.760 / 5.77 / 83.54 |
| Dynamic Replica | EPE2D (px) / EPE3D (mm) / <1 px (%) | 0.347 / 1.48 / 95.27 |
| Panoptic Studio | EPE2D (px) / EPE3D (mm) / <1 px (%) | 1.148 / 24.36 / 71.75 |
| DROID-Flow | EPE2D (px) / EPE3D (mm) / <1 px (%) | 2.611 / 3.26 / 42.04 |

KITTI and Spring are scored on training frames; the Spring numbers use the training split, left
camera, forward flow, and estimated disparity, so they are not comparable to the Spring leaderboard.

**Data Collection Method by dataset:** Hybrid: Automatic/Sensors, Synthetic

**Labeling Method by dataset:** Hybrid: Automatic/Sensors (sensor-derived, motion capture,
kinematics), Synthetic (rendered ground truth)

**Properties:** 3,214 RGB-D frame pairs: KITTI 43, Spring 90, ADT-Flow 536, Dynamic Replica 600,
Panoptic Studio 1,590, and DROID-Flow 355. Real captures come from stereo cameras (KITTI, DROID),
Aria glasses (ADT), and a multi-camera dome (Panoptic Studio). The real benchmarks show people as
recorded in their public source datasets. The data contains no text or speech, so linguistic
characteristics are not applicable.

## Inference:
**Acceleration Engine:** PyTorch

**Test Hardware:**
* NVIDIA Ada Lovelace RTX 6000 Ada
* NVIDIA Hopper H100

## Ethical Considerations:
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and
practices to enable development for a wide array of AI applications. Developers should work with
their internal model team to ensure this model meets requirements for the relevant industry and use
case and addresses unforeseen product misuse.

Please make sure you have proper rights and permissions for all input image and video content; if
image or video includes people, personal health information, or intellectual property, the image or
video generated will not blur or maintain proportions of image subjects included.

Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns
[here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).
