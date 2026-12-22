# Spring

A rendered animated film at 1920x1080 with ground truth at twice that resolution: fine detail, thin
structures, hair, and non-rigid characters, scored densely at a 1 px threshold. Test ground truth is
withheld (server-only), so we evaluate on **nine training scenes, {12, 15, 17, 24, 26, 27, 32, 39, 44},
ten frames each spread evenly over the scene (n = 90)**, left camera, forward flow. FoundationFlow
never trains on Spring, so this is out-of-domain for the released checkpoint; it is not a leaderboard
number.

- **Input depth**: frozen FoundationStereo (ViT-L, `23-51-11`) run at half resolution (960x540), the
  disparity resized back to 1920x1080 and multiplied by 2, for both frames.
- **Resolution**: the model runs at full 1920x1080; the 4K ground truth is subsampled `[::2, ::2]`.

## Data

1. Download the Spring training data from [DaRUS](https://doi.org/10.18419/darus-3376) (see
   [spring-benchmark.org](https://spring-benchmark.org)). DaRUS lists an MD5 for every file.

   ```bash
   mkdir -p downloads/spring
   for file in 198954:train_cam_data 199097:train_frame_left 199098:train_frame_right \
               198961:train_disp1_left 198969:train_disp2_FW_left 199011:train_flow_FW_left; do
     wget -c -O downloads/spring/${file#*:}.zip \
       https://darus.uni-stuttgart.de/api/access/datafile/${file%%:*}
   done
   ```

2. Unzip the nine evaluated scenes. The archives already contain a `spring/train/<scene>/`
   prefix, so extract into `data/`, not `data/spring/`:

   ```bash
   for zip in downloads/spring/train_*.zip; do
     unzip -q -n "$zip" 'spring/train/0012/*' 'spring/train/0015/*' 'spring/train/0017/*' \
       'spring/train/0024/*' 'spring/train/0026/*' 'spring/train/0027/*' 'spring/train/0032/*' \
       'spring/train/0039/*' 'spring/train/0044/*' -d data/
   done
   ```

   The evaluated pairs are in `eval/splits/spring.json`; a missing file stops the evaluation.

3. Compute the FoundationStereo input disparity for the 9 evaluation scenes (only the frames the
   evaluation reads). This needs a
   [FoundationStereo](https://github.com/NVlabs/FoundationStereo) checkout with its `23-51-11`
   checkpoint in `pretrained_models/23-51-11/`, and FoundationStereo's own environment with three
   packages added (`pip install h5py pypng pandas`; FoundationStereo is under its own license and
   is not distributed here):

   ```bash
   PYTHONPATH=. python -m data_tools.precompute_foundationstereo_disparity spring \
       --foundationstereo /path/to/FoundationStereo
   ```

   Settings: half resolution (PIL bilinear down- and upsampling), 32 iterations, no hierarchical
   inference, fp16; written as float32 `.dsp5`.

```
data/spring/train/<scene>/
  frame_left/  frame_right/     frame_left_0001.png, ...
  disp1_left/                   disp1_left_0001.dsp5, ...   (GT, 3840x2160)
  disp2_FW_left/  flow_FW_left/
  cam_data/intrinsics.txt
data/spring_fs_disp/train/<scene>/disp1_left/disp1_left_XXXX.dsp5   (FoundationStereo, 1920x1080)
```

The data root is `$FOUNDATIONFLOW_DATA` (default `data/`).

## Run

```bash
python -m eval.spring --out results/spring.json
```

## Metrics

Pixel-weighted outlier rates (%) over all pixels with ground truth, at two thresholds: `1px` (error
> 1 px, the Spring standard and our headline) and `kitti` (> 3 px and > 5 %). **D1**: frame-1
disparity (the FoundationStereo input, identical for every method). **D2**: disparity at frame 2 of
each frame-1 pixel. **Fl**: optical flow. **SF**: outlier in any of the three. `abs` is the mean
absolute error (px). Non-finite predictions count as outliers.

## Reference results

`foundationflow_v1.pth`, 9 scenes x 10 frames (n = 90), FoundationStereo
half-resolution disparity. Spring train split, left camera, forward flow; not leaderboard-comparable.

| Metric | D1 | D2 | Fl | SF |
|---|---|---|---|---|
| 1px (%) | 9.359 | 9.966 | 7.280 | **13.711** |
| KITTI (%) | 3.072 | 3.524 | 4.495 | 6.403 |
| abs (px) | 1.284 | 1.420 | 3.529 | - |

With disparity regenerated on another GPU, 1px D2 / Fl / SF were 9.972 / 7.283 / 13.721;
expect ±0.02.
