# FoundationFlow Model Card

## Model Overview

### Description
FoundationFlow estimates dense 3D scene flow, the motion of every visible surface point, between two
RGB-D frames that share camera intrinsics. It regresses optical flow and inverse-depth change per
pixel with a recurrent coarse-to-fine decoder on frozen DINOv3 features. It is trained only on
simulated data and evaluated zero-shot on real and synthetic benchmarks.

This model is for non-commercial research use only.

### License/Terms of Use
The model weights and code are released under the [NVIDIA Source Code License](LICENSE), for
non-commercial research use only. The frozen DINOv3
backbone weights required at runtime are governed by the
[DINOv3 License](foundationflow/model/backbones/dinov3/LICENSE.md).

### Deployment Geography
Global

### Use Case
Researchers and developers in robotics, autonomous systems, and 3D vision who need dense motion of
dynamic scenes from RGB-D input, for example to separate independently moving objects from camera
motion or to track manipulated objects.

### Release Date
To be announced.

## Reference
FoundationFlow: Simple, Direct, and Zero-Shot Scene Flow Estimation.

## Model Architecture
**Architecture Type:** Transformer feature backbone with a convolutional recurrent decoder.

**Network Architecture:**
- Frozen DINOv3 ViT-L/16 (LVD-1689M) encoder.
- Trained context pyramid (DPT-style) and matching pyramid (DINOv3 features combined with a shallow
  CNN), at strides 16, 8, 4, and 2.
- Direct recurrent decoder: a ConvGRU updates the scene flow `(du, dv, d(1/Z))` from local
  correlation lookups, with 4, 5, 5, and 6 iterations per level. A robust rigid fit to the current
  estimate is an extra input.
- Training-free camera-motion fusion of the inverse-depth change at inference.

**Number of model parameters:** 13.9M trained parameters plus 0.3B frozen DINOv3 parameters.

## Input
**Input Types:** Two RGB images, two depth maps, camera intrinsics.

**Input Formats:** RGB images as uint8 arrays. Depth as float32 arrays in meters. Intrinsics as a
3×3 matrix.

**Input Parameters:** Two-dimensional (images, depth), plus a 3×3 matrix.

**Other Properties Related to Input:** Both frames share intrinsics. Any resolution is accepted
(internally padded to a multiple of 16). Missing depth may be marked by zero. A depth scale converts
meters into the model's depth units (default 2.0 per meter for room-scale scenes).

## Output
**Output Types:** Dense optical flow, inverse-depth change, 3D scene flow.

**Output Format:** float32 arrays.

**Output Parameters:** Two-dimensional, `(H, W, 2)`, `(H, W)`, and `(H, W, 3)`.

**Other Properties Related to Output:** 3D flow is in meters in the frame-1 camera frame.

Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging
NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves
faster training and inference times compared to CPU-only solutions.

## Software Integration
**Runtime Engine:** PyTorch

**Supported Hardware Microarchitecture Compatibility:** NVIDIA Ampere, NVIDIA Ada Lovelace, NVIDIA
Hopper.

**Preferred/Supported Operating System:** Linux

## Model Version
FoundationFlow v1 (`foundationflow_v1.pth`), the model reported in the paper.

## Training, Testing, and Evaluation Datasets

### Training Dataset
All training data is rendered. No real images are used.
- FlyingThings3D, Monkaa, Driving (synthetic objects, animation, driving)
- Virtual KITTI 2 (synthetic driving)
- MPI Sintel (animation)
- FoundationFlow Synthetic Dataset (FFSD), rendered in NVIDIA Isaac Sim: FFSD-Robotics (Franka,
  Galbot, and AgiBot robots performing manipulation tasks) and FFSD-Human (motion generated with
  Kimodo on skinned characters in furnished rooms).

**Data Collection Method:** Synthetic

**Labeling Method:** Synthetic (rendered ground truth)

### Evaluation Dataset
No benchmark is used for training or checkpoint selection.
- KITTI 2015 scene flow (training frames 157–199), driving, real.
- Spring (9 training scenes), animation, synthetic.
- ADT-Flow, built from Aria Digital Twin, egocentric, real.
- Dynamic Replica, indoor dynamic, synthetic.
- Panoptic Studio from TAPVid-3D, human motion, real.
- DROID-Flow, built from DROID, robot manipulation, real.

**Data Collection Method:** Hybrid: real sensor captures and synthetic renders.

**Labeling Method:** Hybrid: sensor-derived, motion capture, kinematics, and rendered ground truth.

**Results:** See [README.md](README.md#results).

## Inference
**Engine:** PyTorch

**Test Hardware:** NVIDIA RTX 6000 Ada, NVIDIA H100.

## Ethical Considerations
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and
practices to enable development for a wide array of AI applications. When downloaded or used in
accordance with our terms of service, developers should work with their internal model team to
ensure this model meets requirements for the relevant industry and use case and addresses
unforeseen product misuse.

Please report security vulnerabilities or NVIDIA AI Concerns
[here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).
