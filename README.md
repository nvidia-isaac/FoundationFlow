# FoundationFlow: Simple, Direct, and Zero-Shot Scene Flow Estimation

<p align="center">
  <a href="https://nvidia-isaac.github.io/FoundationFlow/"><img src="https://img.shields.io/badge/Website-FoundationFlow-76B900?logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="https://huggingface.co/nvidia/FoundationFlow"><img src="https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black" alt="Model"></a>
  <a href="https://arxiv.org/abs/2612.02196"><img src="https://img.shields.io/badge/Paper-arXiv%202612.02196-B31B1B?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/nvidia/FoundationFlow-Synthetic-Dataset"><img src="https://img.shields.io/badge/Dataset-FFSD-FFD21E?logo=huggingface&logoColor=black" alt="Dataset"></a>
</p>

<p align="center"><img src="assets/teaser.jpg" width="100%"></p>

FoundationFlow estimates dense 3D scene flow from two RGB-D frames. A single model, trained only on
simulated data, transfers zero-shot to driving, animation, egocentric video, human motion, and real
robot manipulation. Built with DINOv3.

## Installation

```bash
git clone https://github.com/nvidia-isaac/FoundationFlow.git
cd FoundationFlow
conda env create -f environment.yml
conda activate foundationflow
```

Without conda, install PyTorch ≥ 2.4 with CUDA, then `pip install -e ".[eval]"` (or
`pip install -e .` for the model alone).

**Optional: build the CUDA correlation kernel.** Without it, FoundationFlow falls back to a PyTorch
implementation with the same output that is slower.
Building needs the CUDA toolkit matching your PyTorch build, plus `setuptools` and `ninja`:

```bash
pip install setuptools ninja
pip install --no-build-isolation ./foundationflow/model/motion/correlation_cuda
```

## Model weights

| Model | Download | Place at | SHA-256 |
|---|---|---|---|
| FoundationFlow v1 (paper model: 13.9M trained parameters and the 303M-parameter frozen DINOv3 ViT-L/16 LVD-1689M backbone) | [`foundationflow_v1.pth`](https://huggingface.co/nvidia/FoundationFlow/blob/main/foundationflow_v1.pth) (1.3 GB) | `checkpoints/foundationflow/` | `6e07176e…6389` |

```bash
python scripts/download_checkpoints.py   # downloads the checkpoint and verifies it
```

The checkpoint includes Meta's DINOv3 weights unmodified. Those weights are governed by the
[DINOv3 License](foundationflow/model/backbones/dinov3/LICENSE.md), not the NVIDIA License.

## Run the demo

```bash
python scripts/run_demo.py --out_dir outputs/demo
```

This runs the model on a real robot pair from [DROID](https://droid-dataset.github.io/) in
`assets/demo/`. It writes `scene_flow.npz` and `visualization.png`, with optical flow and depth
change below the input frames. For your own data:

```bash
python scripts/run_demo.py --image1 rgb1.png --image2 rgb2.png \
    --depth1 depth1.png --depth2 depth2.png --intrinsics K.txt --out_dir outputs/mine
```

Depth is a 16-bit PNG in millimeters (`--depth_png_scale 1000`) or a `.npy` file in meters.
`K.txt` holds the 3×3 camera matrix shared by both frames. Zero or missing depth is allowed.

## Python API

```python
from foundationflow import FoundationFlow

model = FoundationFlow.from_pretrained("checkpoints/foundationflow/foundationflow_v1.pth")
result = model.predict(rgb1, rgb2, depth1, depth2, K).numpy()  # RGB uint8, depth in meters, 3x3 K

result.flow2d                # (H, W, 2) optical flow in pixels
result.inverse_depth_change  # (H, W)    change of inverse depth, 1/m
result.flow3d                # (H, W, 3) 3D motion in meters, in the frame-1 camera frame
result.depth2                # (H, W)    depth of each frame-1 pixel at frame 2, in meters
```

The model regresses `(du, dv, d(1/Z))` per pixel. Metric 3D flow follows from the frame-1 depth and
the intrinsics. `predict` also takes batched `(B, 3, H, W)` tensors. `camera_motion_fusion=False`
returns the raw network prediction without the training-free camera-motion fusion (Sec. 3.5 of the
paper), which only changes the inverse-depth change.

### Faster inference

`from_pretrained` takes two opt-in speed settings. The paper numbers use the fp32 default.

```python
model = FoundationFlow.from_pretrained(checkpoint, precision="bf16")                # bfloat16 network
model = FoundationFlow.from_pretrained(checkpoint, precision="bf16", compile=True)  # + torch.compile
```

| Setting | Spring (1920×1080) | KITTI (1242×375) |
|---|---|---|
| fp32 (default) | 3.39 s | 0.40 s |
| `precision="bf16"` | 1.31 s | 0.24 s |
| `precision="bf16", compile=True` | 0.96 s | 0.16 s |

Seconds per pair on one RTX 6000 Ada, including camera-motion fusion and excluding the input
depth. bf16 keeps correlation, the rigid fit and the fusion in fp32 and moves the benchmark metrics
by under 1%. `compile=True` compiles once per input size, which takes several seconds, so it pays
off when many pairs share a few sizes. The benchmark scripts accept the same settings as
`--precision bf16` and `--compile`.

### Depth scale

The network works in depth units of `depth_scale` per meter. Use the default `2.0` for indoor,
tabletop and room-scale scenes, and about `0.19` for driving scenes. A wrong value degrades the
results without any error. The values used for each benchmark are in
[eval/README.md](eval/README.md#depth-scale).

## Results

Zero-shot: no benchmark is used for training or checkpoint selection, so all six are
out-of-distribution. Every method gets the same input depth. KITTI and Spring report outlier rates
(%) and the other benchmarks report EPE2D (px), EPE3D (mm), and the fraction of pixels below 1 px.
See [eval/README.md](eval/README.md) for the protocol.

| Benchmark | Domain | Metrics | FoundationFlow |
|---|---|---|---|
| KITTI 2015 (frames 157–199) | Driving | D2 / Fl / SF ↓ | 3.87 / 4.23 / 5.51 |
| Spring (9 training scenes) | Animation | D2 / Fl / SF ↓ | 9.97 / 7.28 / 13.71 |
| ADT-Flow | Egocentric | EPE2D ↓ / EPE3D ↓ / <1px ↑ | 0.760 / 5.77 / 83.54 |
| Dynamic Replica | Indoor dynamic | EPE2D ↓ / EPE3D ↓ / <1px ↑ | 0.347 / 1.48 / 95.27 |
| Panoptic Studio | Human motion | EPE2D ↓ / EPE3D ↓ / <1px ↑ | 1.148 / 24.36 / 71.75 |
| DROID-Flow | Robotics | EPE2D ↓ / EPE3D ↓ / <1px ↑ | 2.611 / 3.26 / 42.04 |

## Evaluation

The evaluation data is not redistributed; each benchmark is rebuilt from its public source. The
benchmark suite, the rebuild steps, and the evaluation scripts are documented in
[eval/README.md](eval/README.md), with one page per benchmark in
[eval/benchmarks/](eval/benchmarks/). For example:

```bash
python scripts/reproduce_paper.py --out_dir outputs/paper   # all six benchmarks vs. the paper
python -m eval.kitti                                        # a single benchmark
```

## Training data

The model was trained on FlyingThings3D, Monkaa, Driving, Virtual KITTI 2, Sintel, and the
[FoundationFlow Synthetic Dataset (FFSD)](https://huggingface.co/datasets/nvidia/FoundationFlow-Synthetic-Dataset),
rendered in Isaac Sim. This repository provides inference
and evaluation only.

## License

The code and the model weights are released under the [NVIDIA License](LICENSE), for
non-commercial research use only. Code adapted from other projects stays under its own license
(BSD 3-Clause or MIT), not the NVIDIA License; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists each
component, its upstream revision and the files it went into. The DINOv3 backbone code and the DINOv3
weights included in the checkpoint are under the
[DINOv3 License](foundationflow/model/backbones/dinov3/LICENSE.md).

## Acknowledgement

FoundationFlow builds on [RAFT-3D](https://github.com/princeton-vl/RAFT-3D),
[MS-RAFT-3D](https://github.com/cv-stuttgart/MS-RAFT-3D), [DINOv3](https://github.com/facebookresearch/dinov3),
and [FoundationStereo](https://github.com/NVlabs/FoundationStereo). We thank the authors of the
datasets in our benchmark suite: KITTI, Spring, Aria Digital Twin, Dynamic Replica, Panoptic Studio
and TAPVid-3D, and DROID.

## Contact

For questions, please open a GitHub issue.
