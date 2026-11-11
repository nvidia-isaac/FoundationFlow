# Evaluation

FoundationFlow is evaluated zero-shot on six benchmarks. None of them is used for training or
checkpoint selection, so every number is out-of-distribution (OOD). Every method receives the same
input depth. Every benchmark is scored with the same released weights, iterations, and camera-motion
fusion. Only the depth unit scale differs between room-scale, animation, and driving scenes (see
the README).

| Benchmark | Domain | Pairs | Input depth | Scored pixels | Metrics | Page |
|---|---|---:|---|---|---|---|
| KITTI 2015 | Driving, real | 43 | FoundationStereo | all GT-valid | D1, D2, Fl, SF outliers (%) | [kitti.md](benchmarks/kitti.md) |
| Spring | Animation, synthetic | 90 | FoundationStereo (half res.) | all GT-valid | D1, D2, Fl, SF outliers (%, 1 px) | [spring.md](benchmarks/spring.md) |
| ADT-Flow | Egocentric, real | 536 | Digital-twin depth | static scene and rigid objects | EPE2D, EPE3D, <1 px | [adt_flow.md](benchmarks/adt_flow.md) |
| Dynamic Replica | Indoor dynamic, synthetic | 600 | Rendered depth | dynamic (people, animals) | EPE2D, EPE3D, <1 px | [dynamic_replica.md](benchmarks/dynamic_replica.md) |
| Panoptic Studio | Human motion, real | 1,590 | MegaSaM (per-video scale) | TAPVid-3D tracks | EPE2D, EPE3D, <1 px | [panoptic_studio.md](benchmarks/panoptic_studio.md) |
| DROID-Flow | Robotics, real | 355 | FoundationStereo | moving robot | EPE2D, EPE3D, <1 px | [droid_flow.md](benchmarks/droid_flow.md) |

ADT-Flow, the scene-flow version of Dynamic Replica, Panoptic Studio, and DROID-Flow are built for
this work from public data. Each page gives the exact construction from the public source, the
expected directory layout, the command, and the reference numbers.

KITTI and Spring are scored on training frames, because their test servers do not report this
protocol. The Spring numbers use the training split, left camera, forward flow, and estimated
disparity, so they are not comparable to the Spring leaderboard.

## Data layout

Benchmarks are read from `$FOUNDATIONFLOW_DATA` (default `data/` in the repository):

```
data/
├── kitti_sf/                     # KITTI 2015 scene flow, with disp_fs/ (FoundationStereo disparity)
├── spring/                       # Spring train split
├── spring_fs_disp/               # FoundationStereo disparity for Spring
├── adt_bench_v4/                 # ADT-Flow
├── dynamic-replica-valid-slim/   # the Dynamic Replica files the benchmark reads
├── dr_sceneflow_valid_v1/        # Dynamic Replica scene-flow ground truth
├── pstudio_flow_v1/              # Panoptic Studio (TAPVid-3D) with MegaSaM depth
└── droid_flow/                   # DROID-Flow
```

## Reproduce the paper

With the checkpoints in `checkpoints/` and the benchmarks in `data/`:

```bash
python scripts/reproduce_paper.py --out_dir outputs/paper
```

This runs all six evaluations with the released checkpoint and compares each number with the
zero-shot FoundationFlow row of the paper's main table:

| Benchmark | Metrics | Paper |
|---|---|---|
| KITTI | D2 / Fl / SF (%) | 3.87 / 4.23 / 5.51 |
| Spring | D2 / Fl / SF (%) | 9.97 / 7.28 / 13.71 |
| ADT-Flow | EPE2D (px) / EPE3D (mm) / <1 px (%) | 0.760 / 5.77 / 83.54 |
| Dynamic Replica | EPE2D (px) / EPE3D (mm) / <1 px (%) | 0.347 / 1.48 / 95.27 |
| Panoptic Studio | EPE2D (px) / EPE3D (mm) / <1 px (%) | 1.148 / 24.36 / 71.75 |
| DROID-Flow | EPE2D (px) / EPE3D (mm) / <1 px (%) | 2.611 / 3.26 / 42.04 |

The numbers are reproduced exactly with the input depth and benchmark data used in the paper.
Regenerating input depth with a different GPU, driver, or library version can move them slightly
(see [kitti.md](benchmarks/kitti.md)).

## Single benchmarks

Each benchmark is one module that takes `--checkpoint`, `--dinov3`, `--no-fusion` (report the raw
network without the camera-motion fusion), and `--out` (JSON results):

```bash
python -m eval.kitti
python -m eval.spring
python -m eval.adt_flow
python -m eval.dynamic_replica
python -m eval.panoptic_studio eval
python -m eval.droid_flow
```

All scripts share one model loader and input preparation (`eval/model_adapter.py`,
`foundationflow/utils/image_ops.py`), so every benchmark sees the same preprocessing. Each pads the
input to a multiple of 16 and runs at the native resolution of the benchmark.
