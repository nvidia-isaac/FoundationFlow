# Dynamic Replica

Scene flow of animated people and animals from a moving camera, built on the `valid` split of
[Dynamic Replica](https://dynamic-stereo.github.io/) (Karaev et al., CVPR 2023; CC BY-NC 4.0).
Input depth is the rendered metric depth, so the 3D error measures motion estimation rather than
depth estimation. No FoundationFlow training source contains Dynamic Replica.

- All 20 left-camera `valid` sequences, gaps of 1, 3 and 6 frames (30 fps). Ten source frames per
  sequence and gap, evenly spaced over frames 10..T-11-gap, with no selection by motion: **600
  pairs** (`splits/dr_sceneflow_valid_v1.json`).
- Native 1280x720 frames; both frames' rendered depth is given to the model.

## Ground truth and scored pixels

GT comes from geometry, never from composing optical flow:

- **Static** pixels (instance id 0): the rendered source depth is moved by the two GT camera
  poses and projected into the target camera.
- **Dynamic** pixels: the rendered source depth plus the 3D displacement of the visible mesh
  vertices around them (Dynamic Replica's per-vertex trajectories), splatted with a sigma-4 px
  Gaussian over the character.
- A pixel is scored only if its target is in bounds and matches the target's rendered depth
  within max(1 cm, 1%) (static pixels must also land on static geometry), it lies at least 2 px
  from an instance boundary, and its 3x3 neighbourhood has no depth step above max(2 cm, 2%).

At gap 1 this GT agrees with the renderer's own optical flow (`flow_forward`) to a median of
about 0.05 px on static and 0.08 px on dynamic pixels. Each gap-1 split entry records that
agreement.

## Build

Both steps read the public archives at `https://dl.fbaipublicfiles.com/dynamic_replica_v2/valid/`
over HTTP range requests and download only the members they need. `zipfile` checks each member's
CRC-32.

1. Inputs (`dynamic-replica-valid-slim`, about 26 GB): `frame_annotations_valid.jgz` from
   `valid_000.zip`, and every `*_left/trajectories/*.pth` and `*_left/depths/*.png` from
   `valid_001.zip` … `valid_005.zip`, byte-for-byte. The trajectory files embed the RGB frame,
   so `images/` is not needed. Unzipping those members from the full archives gives the same
   directory.

   ```bash
   python -m data_tools.dynamic_replica slim --out data/dynamic-replica-valid-slim
   ```

2. Ground truth. This range-reads the instance-id maps and the gap-1 rendered flow, then writes
   the sparse GT cache and a split file. The split should match
   `splits/dr_sceneflow_valid_v1.json`.

   ```bash
   python -m data_tools.dynamic_replica build \
     --slim-root data/dynamic-replica-valid-slim --output data/dr_sceneflow_valid_v1
   ```

Expected layout:

```
data/dynamic-replica-valid-slim/
  frame_annotations_valid.jgz
  <sequence>_left/trajectories/000000.pth ...    # 20 sequences x 300 frames
  <sequence>_left/depths/<sequence>_left_0000.geometric.png ...
data/dr_sceneflow_valid_v1/
  gt/<sequence>_<frame:04d>_g<gap>.npz            # 600 files
```

## Evaluate

```bash
python -m eval.dynamic_replica --out outputs/dynamic_replica.json
python -m eval.dynamic_replica --no-fusion --out outputs/dynamic_replica_raw.json
```

`--slim-root` and `--cache-root` override the defaults under `$FOUNDATIONFLOW_DATA`. The script
checks each pair's static and dynamic pixel counts against the split.

## Metrics

Each pair is scored per region (`dynamic`, `static`) and per GT motion stratum (`all`, `lt2px`,
`2to10px`, `gt10px`). The headline is `summary["dynamic/all"]` with **sequence-macro**
aggregation: the mean over sequences of the mean over each sequence's pairs, so long sequences and
large characters do not dominate. Metrics: EPE3D (m), EPE2D (px), `px1` (share under 1 px) and
`cm1` (share under 1 cm). Pair-macro and pixel-weighted aggregates are also written.

## Reference numbers

`foundationflow_v1.pth`, 600 pairs, sequence-macro:

| | dynamic EPE2D (px) | dynamic EPE3D (mm) | dynamic <1px (%) | static EPE3D (mm) |
|---|---:|---:|---:|---:|
| FoundationFlow (fusion, default) | 0.347 | 1.48 | 95.27 | 0.41 |
| FoundationFlow `--no-fusion` | 0.347 | 1.47 | 95.27 | 0.41 |

On this benchmark the fusion moves dynamic EPE3D by less than 0.01 mm and leaves EPE2D unchanged.
