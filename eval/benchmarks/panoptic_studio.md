# Panoptic Studio (TAPVid-3D)

Two-frame scene flow of real people, from the Panoptic Studio subset of
[TAPVid-3D](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d). Fixed cameras
in a multi-view dome film people moving; TAPVid-3D's 3D point tracks come from the dome's
multi-view reconstruction. The camera is static, so every displacement is non-rigid human motion.
FoundationFlow never trains on Panoptic Studio, so this is an out-of-distribution benchmark.

- All 106 videos of TAPVid-3D's `full_eval` Panoptic Studio split, 640x360 frames, with the
  annotations of TAPVid-3D release rc5.
- Source frames at fractions 0.1, 0.3, 0.5, 0.7 and 0.9 of each video's valid range, at gaps of
  1, 3 and 6 frames: **1,590 pairs**, no motion-based selection (`eval/splits/panoptic_studio.json`).
- Ground truth is sparse: the tracks visible and inside the image in both frames, 342,228 points.
  GT 2D flow is the difference of the projected tracks, GT 3D flow the difference of the
  camera-frame tracks (metres). The rc5 tracks reproject onto the released query points to
  1e-4 px.
- No sensor depth exists, so models receive [MegaSaM](https://github.com/mega-sam/mega-sam)
  depth, scaled once per video by the median ratio of track depth to MegaSaM depth over all
  visible track pixels. The scale is frozen in the split file. EPE2D does not depend on it; EPE3D
  does.

## Build

MegaSaM is the slow step: about 4 minutes and 10-19 GB of GPU memory per video.

1. **TAPVid-3D Panoptic Studio videos, release rc5.** Accept the Panoptic Studio terms
   (http://domedb.perception.cs.cmu.edu/) and install the TAPVid-3D generation tools. Generate
   the `full_eval` split with our wrapper, which downloads the Dynamic 3D Gaussians release of
   the Panoptic data and the rc5 annotations:

   ```bash
   pip install "git+https://github.com/google-deepmind/tapnet.git"[tapvid3d_eval,tapvid3d_generation]
   python -m data_tools.generate_pstudio_rc5 \
     --split=full_eval --output_dir=data/panoptic_studio/pstudio
   ```

   Do not run tapnet's `generate_pstudio` directly: it now downloads the v1.0 annotations, which
   differ from rc5, and the evaluation stops unless the annotations are rc5.

   This gives 106 `<activity>_<n>.npz` files (`images_jpeg_bytes`, `tracks_XYZ`, `visibility`,
   `queries_xyt`, `fx_fy_cx_cy`).

2. **Shard manifests.** The MegaSaM files are indexed by a video's rank in one of four sorted
   shard manifests:

   ```bash
   python data_tools/panoptic_studio_megasam.py manifests
   ```

3. **MegaSaM depth.** Set up [TAPIP3D](https://github.com/zbw001/TAPIP3D) at commit `4cb7e69`
   following its README: its conda environment, `third_party/megasam/base` compiled, the Depth
   Anything v1 checkpoint (`depth_anything_vitl14.pth`) and the RAFT checkpoint
   (`cvd_opt/raft-things.pth`); UniDepth downloads itself. Then, inside that environment (the
   four shards can run in parallel):

   ```bash
   for shard in 0 1 2 3; do
     python data_tools/panoptic_studio_megasam.py run --tapip3d /path/to/TAPIP3D --shard $shard
   done
   ```

   This runs TAPIP3D's `MegaSAMAnnotator` with the released intrinsics (`use_gt_intrinsics`),
   Depth Anything v1 as the depth prior (`dav1`) and a working resolution of about 196,000
   pixels, and resizes the depth back to 640x360 bilinearly. A video without `output.npz`
   ran out of GPU memory; rerun it with fewer processes on the GPU.

Both commands use `$FOUNDATIONFLOW_DATA/panoptic_studio` (default `data/panoptic_studio`). The split, `eval/splits/panoptic_studio.json`, is committed: it pins the pairs
and point counts (the evaluation fails on any mismatch), the annotations, and the per-video depth
scale computed from our MegaSaM depth.

Expected layout:

```
data/panoptic_studio/
  pstudio/<activity>_<n>.npz          # 106 videos
  pstudio_full.txt
  pstudio_full_shard{0,1,2,3}.txt
  megasam/shard{0,1,2,3}/<index>.h5   # depths (T, 360, 640), intrinsics, extrinsics
```

### MegaSaM depth is not reproducible exactly

MegaSaM has no fixed seed and its output depends on the GPU and the Pillow/libjpeg versions, so
rebuilt depth differs from ours (per-video depth scales by a median of -1.1%). We do not
redistribute our depth. Our rebuild on another machine, evaluated with the committed scales:

| Depth | EPE2D (px) | EPE3D (mm) | <1 px (%) |
|---|---:|---:|---:|
| Ours (paper) | 1.148 | 24.36 | 71.75 |
| Rebuilt | 1.170 | 25.84 | 71.68 |

Expect about ±0.03 px EPE2D and ±2 mm EPE3D, and compare methods only on the same depth files.

## Evaluate

```bash
python -m eval.panoptic_studio --out outputs/panoptic_studio.json
```

Options: `--checkpoint`, `--dinov3`, `--out`. Data is read from
`$FOUNDATIONFLOW_DATA/panoptic_studio`. Images are fed as decoded BGR; depth enters as metres x 10,
scaled by 0.2 inside the model; MegaSaM holes take the frame's median depth. Predictions are
sampled bilinearly at the source track positions.

## Metrics

Per point: EPE2D (px) and EPE3D (m). The headline is **video-macro EPE2D** (`all.epe2d_macro`):
the per-pair mean, averaged over each video's pairs, then over videos, so videos with many tracks
do not dominate. Also reported: point-pooled EPE2D/EPE3D, the share of points within 1 and 3 px
and within 5 and 10 cm, and breakdowns by gap (`g1`, `g3`, `g6`), GT motion magnitude
(`motion 0-2px`, `motion 2-10px`, `motion >10px`) and activity. Zero flow and OpenCV DIS optical
flow (`zero_flow`, `dis_flow`) are reported on the same points as references. DIS gives no 3D
flow, so it has no 3D fields.

## Reference numbers

`foundationflow_v1.pth`, with the camera-motion fusion (the default):

| | EPE2D video-macro (px) | EPE3D video-macro (m) | EPE2D pooled (px) | <1 px (%) | <5 cm (%) |
|---|---|---|---|---|---|
| FoundationFlow | 1.148 | 0.0244 | 1.064 | 71.75 | 87.98 |
| Zero flow | 6.884 | 0.0477 | 6.592 | 18.01 | 67.93 |
