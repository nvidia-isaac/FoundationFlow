# DROID-Flow

A real-robot scene-flow benchmark built from [DROID](https://droid-dataset.github.io/), a
manipulation dataset recorded by Franka arms in many labs. The ground truth of the robot comes
from its measured joint states and calibrated cameras, not from images, so it favours no flow
method. No evaluated model trains on DROID, so every number is out-of-distribution. It tests
articulated rigid motion at close range, with real motion blur and lab-to-lab camera setups.

- 61 episodes from 9 labs (`splits/droid_flow_bench_v1_episodes.json`), the two fixed external
  ZED 2 cameras, rectified 1280x720 left images.
- One pair per camera at each gap of 1, 3 and 6 frames at 15 Hz (67, 200, 400 ms): 360 pairs, of
  which **355 pass the camera check** and are scored (118 / 118 / 119 per gap).
- Every model gets the left RGB of both frames, frozen-FoundationStereo depth of both frames and
  the rectified intrinsics.

## Ground truth

- **Episodes.** Successful episodes whose two external cameras both have a calibration IoU of at
  least 0.85 in DROID's post-release calibration, with stereo video for both; one episode per scene
  (DROID's `scene_id`, else the same camera pair on the same day), at most 15 per lab (3 for RAIL,
  one scene), drawn with a fixed seed. The 10 development episodes
  (`splits/droid_flow_dev_episodes.json`), on which the pipeline was tuned, are excluded.
- **Pairs.** The first frame is drawn with a fixed seed among frames where at least 10,000 robot
  pixels move 2 px or more; pairs of one camera are at least 15 frames apart.
- **Robot.** MuJoCo Menagerie FR3 + Robotiq 2F-85 (mounted 90° about the flange axis), posed by
  forward kinematics at the joint and gripper states interpolated to `frame_received` − 11 ms.
  The posed mesh is ray-cast at frame 1; each robot pixel follows the mesh point it sees to
  frame 2. The wrist ZED Mini is a box of datasheet size at DROID's logged camera offset, replaced
  by a SAM 2.1 mask (prompted from the model) whenever the mask area is plausible; mask pixels take
  stereo depth and move rigidly with the flange. The static scene has zero motion.
- **Depth.** Frozen FoundationStereo on the rectified stereo pair with the camera's factory
  baseline.
- **Per-pixel validity** (tolerance max(2 cm, 2%)): model depth agrees with stereo at frame 1;
  the frame-2 endpoint is in the image, the front robot surface, and agrees with stereo; not within
  1 px of the robot outline; background not covered by the robot at frame 2, unchanged in
  intensity (12/255) and depth, and not within 15 px of the robot (unmodelled mount, cables).
- **Camera check.** A pair is scored if, on its robot pixels, at least 60% agree with stereo and
  the median deviation is at most 15 mm, and it keeps at least 10,000 valid moving robot pixels.
- **Warp check** (`review.py`, recorded in the QC file): on valid robot pixels moving at least
  5 px, frame 2 warped by the GT flow reproduces frame 1 with a median gradient-weighted error
  ratio of 0.32 against zero flow.

## Build

External pieces, none vendored:

| Component | Source | Used for |
|---|---|---|
| DROID raw 1.0.1 | `https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1` (public) | trajectories, stereo MP4s, metadata |
| DROID calibration | [`KarlP/droid`](https://huggingface.co/KarlP/droid) at `bcb840c`: `cam2base_extrinsic_superset.json`, `intrinsics.json` | camera extrinsics, intrinsics |
| Stereo baselines | `https://calib.stereolabs.com/?SN=<serial>` | already in the episode list |
| Robot model | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) at `62ab00f`: `franka_fr3/`, `robotiq_2f85/` (Apache-2.0) | robot mesh and kinematics |
| FoundationStereo | [NVlabs/FoundationStereo](https://github.com/NVlabs/FoundationStereo) at `6e88068`, ViT-L checkpoint `23-51-11/model_best_bp2.pth` (NVIDIA license) | input depth |
| SAM 2.1 | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) at `2b90b9f`, `sam2.1_hiera_large.pt` | wrist-camera masks |

Extra Python packages for building (not for evaluation): `mujoco>=3.2` (built with 3.16.0),
`open3d` (0.19.0), `trimesh`, `omegaconf`, plus FoundationStereo's and SAM 2's own requirements.

```bash
R=data/droid_flow
mkdir -p $R/calibration $R/robot
for f in cam2base_extrinsic_superset.json intrinsics.json; do
  wget -O $R/calibration/$f https://huggingface.co/KarlP/droid/resolve/bcb840c3b496533e0adf548a54b51f2f00057837/$f
done
git clone https://github.com/google-deepmind/mujoco_menagerie /tmp/menagerie
git -C /tmp/menagerie checkout 62ab00f2bc44f6f20c1c9b7a13f3fb1dd41a4e35
cp -r /tmp/menagerie/franka_fr3 /tmp/menagerie/robotiq_2f85 $R/robot/

# 1. Download the 61 pinned episodes (metadata, trajectory.h5, both external stereo MP4s; 1.9 GB).
python -m data_tools.droid_flow.select_download \
  --episode-list splits/droid_flow_bench_v1_episodes.json --name bench
# 2. Pick pairs and run FoundationStereo.
python -m data_tools.droid_flow.build --episodes bench_episodes.json --version bench_pairs \
  --foundation-stereo /path/to/FoundationStereo \
  --fs-checkpoint /path/to/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth
# 3. SAM 2.1 wrist-camera masks.
python -m data_tools.droid_flow.segment_wrist --sam2 /path/to/sam2 \
  --episodes bench_episodes.json --version bench_pairs
# 4. Final ground truth with the masks, then the warp check and review sheets.
python -m data_tools.droid_flow.build --rebuild --episodes bench_episodes.json \
  --source bench_pairs --wrist-masks --version bench_v1
python -m data_tools.droid_flow.review --version bench_v1
```

The episode list in step 1 can also be re-derived from the calibration release with
`select_download --episodes 200 --min-iou 0.85 --max-per-lab 15 --lab-cap RAIL=3 --name bench
--exclude splits/droid_flow_dev_episodes.json`. Our `bench_v1_qc.json` has sha256
`f65aeb03561da661a53d0f27e2836fe5b66c465156a41528f642dfb7d9ca7ca8`, which every result JSON
records as `qc_sha256`. On our machine (one 48 GB CUDA GPU) the external
FoundationStereo reproduces the stored depth bit for bit and step 4 reproduces the stored pairs
and QC entries exactly. FoundationStereo runs in mixed precision and step 2's pair gates read its
depth, so other GPUs or library versions may differ in a few pixels or pairs; compare `qc_sha256`
before comparing numbers.

Expected layout:

```
data/droid_flow/
  calibration/  robot/  raw/<episode>/
  bench_episodes.json
  bench_pairs/  bench_pairs_qc.json  bench_pairs_wrist_masks.npz
  bench_v1/<episode>/<camera>/<frame:05d>_g<gap>.npz   # images, depth, intrinsics, GT (3.4 GB)
  bench_v1_qc.json
  bench_v1_review/
```

## Evaluate

```bash
python -m eval.droid_flow --version bench_v1 --out outputs/droid_flow.json
```

Options: `--root` (default `data/droid_flow`), `--checkpoint`, `--dinov3`, `--no-fusion`,
`--include-failed-qc`, `--limit N`. Stored images are RGB and are fed as BGR; depth enters as
metres x 10, scaled by 0.2 inside the model; stereo holes take the frame's median depth.

## Metrics

The 3D ground truth is rebuilt from the stored 2D flow, frame-1 depth (the robot model's on robot
pixels, stereo on background) and depth change. Regions, on valid pixels:

- `robot_moving` (headline): robot and wrist-camera pixels moving at least 2 px;
- `robot`: all robot pixels;
- `background`: the static scene, a diagnostic (zero flow is already right there).

Per region and per gap (`all_*`, `g1_*`, `g3_*`, `g6_*`): EPE2D (px) and EPE3D (mm) pooled over
pixels, the share of pixels within 1 px and within 1 cm, and the per-pair mean EPE2D. Methods
that differ by less than about half a pixel should be treated as tied (see the paper's supplement).

## Reference numbers

`foundationflow_v1.pth`, 355 pairs, 25.6M moving robot pixels, `all_robot_moving`:

| | EPE2D (px) | EPE3D (mm) | <1 px (%) | <1 cm (%) | EPE2D pair mean (px) |
|---|---|---|---|---|---|
| With fusion (default) | 2.611 | 3.264 | 42.04 | 94.30 | 2.578 |
