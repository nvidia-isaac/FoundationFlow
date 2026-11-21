# Evaluation

FoundationFlow is evaluated zero-shot on six benchmarks. None of them is used for training or
checkpoint selection, so every number is out-of-distribution (OOD). Every method receives the same
input depth. Every benchmark is scored with the same released weights, iterations, and camera-motion
fusion. Only the depth unit scale differs between room-scale, animation, and driving scenes (see
[Depth scale](#depth-scale)).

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

## Depth scale

The network works in depth units of `depth_scale` per meter. These are the values behind the
paper's numbers:

| Scenes | `depth_scale` | Paper benchmarks |
|---|---|---|
| Indoor, tabletop, room scale (default) | `2.0` | ADT-Flow, Dynamic Replica, Panoptic Studio, DROID-Flow |
| Animation (Spring) | `2.31` (`0.15` per unit of `f/disparity`, baseline 0.065 m) | Spring |
| Driving | `0.19` (`0.1` per unit of `f/disparity`, baseline 0.54 m) | KITTI |

## Rebuilding the benchmarks

The evaluation data is not redistributed. Each benchmark is rebuilt from its public source with
`data_tools/`, following its page; the files in `eval/splits/` pin what is scored, and an evaluation
stops if the rebuilt data differs. Run everything from the repository root after
`pip install -e ".[eval]"`. Our rebuild on one RTX 6000 Ada:

| Benchmark | Download | Build + eval | External tools |
|---|---:|---|---|
| [KITTI](benchmarks/kitti.md) | 1.7 GB | minutes | FoundationStereo |
| [Spring](benchmarks/spring.md) | 95 GB | 20 min | FoundationStereo |
| [ADT-Flow](benchmarks/adt_flow.md) | 65 GB | 3 + 9 min | `projectaria_tools` |
| [Dynamic Replica](benchmarks/dynamic_replica.md) | 26 GB | 20 + 33 min | none |
| [Panoptic Studio](benchmarks/panoptic_studio.md) | 0.6 GB | 7 h MegaSaM + 11 min | TAPIP3D (MegaSaM) |
| [DROID-Flow](benchmarks/droid_flow.md) | 1.9 GB | 55 + 23 min | FoundationStereo, SAM 2.1, MuJoCo |

Input depth is recomputed (FoundationStereo in fp16, MegaSaM without a fixed seed), so the numbers
can move slightly; see the tolerances below. TAPVid-3D annotations must be release rc5 and MuJoCo
must be 3.16.0, as the benchmark pages describe.

## Data layout

Benchmarks are read from `$FOUNDATIONFLOW_DATA` (default `data/` in the repository):

```
data/
├── kitti_sf/                     # KITTI 2015 scene flow, with disp_fs/ (FoundationStereo disparity)
├── spring/                       # Spring train split
├── spring_fs_disp/               # FoundationStereo disparity for Spring
├── adt_flow/                     # ADT-Flow
├── dynamic-replica-valid-slim/   # the Dynamic Replica files the benchmark reads
├── dynamic_replica/              # Dynamic Replica scene-flow ground truth
├── panoptic_studio/              # Panoptic Studio (TAPVid-3D rc5) with MegaSaM depth
└── droid_flow/                   # DROID-Flow
```

## Reproduce the paper

With the checkpoints in `checkpoints/` and the benchmarks in `data/`:

```bash
python scripts/reproduce_paper.py --out_dir outputs/paper
```

This runs all six evaluations and compares them with the zero-shot FoundationFlow row of the
paper's main table:

| Benchmark | Pairs | Metrics | Paper | Tolerance |
|---|---:|---|---|---|
| KITTI | 43 | D2 / Fl / SF (%) | 3.87 / 4.23 / 5.51 | ±0.03 |
| Spring | 90 | D2 / Fl / SF (%) | 9.97 / 7.28 / 13.71 | ±0.02 |
| ADT-Flow | 536 | EPE2D (px) / EPE3D (mm) / <1 px (%) | 0.760 / 5.77 / 83.54 | ±0.002 / 0.02 / 0.05 |
| Dynamic Replica | 600 | EPE2D (px) / EPE3D (mm) / <1 px (%) | 0.347 / 1.48 / 95.27 | ±0.002 / 0.02 / 0.05 |
| Panoptic Studio | 1,590 | EPE2D (px) / EPE3D (mm) / <1 px (%) | 1.148 / 24.36 / 71.75 | ±0.03 / 2.0 / 0.5 |
| DROID-Flow | 355 | EPE2D (px) / EPE3D (mm) / <1 px (%) | 2.611 / 3.26 / 42.04 | ±0.01 / 0.02 / 0.1 |

Each number is reported as `exact`, `within` the tolerance, or `DIFF`. The tolerances are the
spread we measured when rebuilding the benchmarks on another machine.

## Agent readiness

The benchmark pages are written so that a coding agent can reproduce the results end to end. Point
the agent at this page and ask it to rebuild the benchmarks and run `scripts/reproduce_paper.py`.
We verified that Claude Opus 5.5 reproduces the paper's numbers this way, within the tolerances
above.

Caveats:

- MegaSaM is not deterministic, so the rebuilt Panoptic Studio depth, and the numbers scored on it,
  vary from run to run. FoundationStereo runs in fp16, so the other depth inputs can also move
  slightly. Expect `within` rather than `exact` for these benchmarks.
- ADT needs an access request and Panoptic Studio needs its terms accepted before download. Do
  these yourself and give the agent the resulting download links.
- The full rebuild needs about 190 GB of downloads and a GPU, and the MegaSaM step for Panoptic
  Studio alone takes about 7 hours. Run long steps in the background.
- Pinned versions matter: TAPVid-3D annotations must be release rc5 and MuJoCo must be 3.16.0. A
  different version can change the numbers.

## Single benchmarks

Each benchmark is one module that takes `--checkpoint`, `--dinov3` and `--out` (JSON results):

```bash
python -m eval.kitti
python -m eval.spring
python -m eval.adt_flow
python -m eval.dynamic_replica
python -m eval.panoptic_studio
python -m eval.droid_flow
```

All scripts share one model loader and input preparation (`eval/model_adapter.py`,
`foundationflow/utils/image_ops.py`), so every benchmark sees the same preprocessing. Each pads the
input to a multiple of 16 and runs at the native resolution of the benchmark.
