# ADT-Flow

Real egocentric indoor scene flow built from [Aria Digital Twin](https://www.projectaria.com/datasets/adt/)
(ADT). A head-worn camera moves through a digital-twin apartment while people handle objects.
Rigid objects and the static scene move by their recorded poses, so their flow is exact up to the
digital-twin fit. People move by the skinned mocap skeleton, which is pseudo ground truth
(about 1.3 px of effective error), so the human region is a diagnostic only. FoundationFlow never
trains on ADT, so this is an out-of-distribution benchmark.

- 7 physical captures (`splits/adt_bench_v2.json`), 630 source pairs at gaps of 1, 3 and 6 frames
  (33, 100 and 200 ms), 512x512 pinhole frames.
- A whole-sample quality gate on the human labels keeps **536 pairs** (194 / 175 / 167 per gap).
  The resulting cache is `adt_bench_v4`.
- Models receive the rendered metric depth of both frames.

## Ground truth and scored pixels

- Every pair aligns its depth, segmentation and pose within 5 ms of the RGB timestamp. ADT returns
  the *nearest* record, which can be seconds away.
- The RGB stream is recorded rotated by 90°. The rotation is composed into the camera extrinsics,
  not applied to the image alone.
- Depth and segmentation come from the skeleton-inclusive data paths. The default paths leave
  people out, so an arm would carry the depth of the wall behind it.
- A pixel is valid only if its target lands on the same instance and matches the rendered target
  depth within max(3 cm, 2%). This removes occluded targets.
- Project Aria images are RGB. The evaluation converts them to the BGR input that
  `prepare_images_and_depths` expects. A correct frame has a brown wooden floor; a blue floor
  means the channels are swapped.
- Depth is stored ×10 (ADT is 0.4–4 m indoors), and the model applies a further ×0.2. Zero depth
  is replaced by the median depth of the frame before it reaches the model.

## Build

Needs `projectaria_tools` (`pip install projectaria-tools==2.1.4`; the cache was built with 2.1.4)
and `opencv-python`.

1. Request access on the [ADT page](https://www.projectaria.com/datasets/adt/) and save the
   download-URL file (`ADT_download_urls.json`). Download the seven benchmark sequences with the
   four data groups the builder reads:

   ```bash
   aria_dataset_downloader -c ADT_download_urls.json -o data/adt_raw \
     -d main_vrs main_groundtruth segmentation depth \
     -l Apartment_release_decoration_skeleton_seq132_M1292 \
        Apartment_release_golden_skeleton_seq100_10s_sample_M1292 \
        Apartment_release_meal_skeleton_seq132_M1292 \
        Apartment_release_multiskeleton_party_seq101_71292 \
        Apartment_release_multiskeleton_party_seq102_71292 \
        Apartment_release_multiuser_cook_seq111_M1292 \
        Apartment_release_work_skeleton_seq107_M1292
   ```

2. Generate the 630 split pairs. Each pair is checked against the timestamps and mask sizes in
   the split, so a different download or gate fails instead of building a different benchmark.

   ```bash
   python -m data_tools.adt_flow.precompute --split splits/adt_bench_v2.json \
     --adt-root data/adt_raw --out data/adt_bench_v3 --cache-name adt_bench_v3
   ```

3. Apply the human-quality gate. It writes a new directory with the 536 retained pairs,
   `human_quality_report.json` and a manifest that pins the retained membership.

   ```bash
   python -m data_tools.adt_flow.filter_cache --source data/adt_bench_v3 \
     --out data/adt_bench_v4 --artifact-name adt_bench_v4
   ```

`data_tools/adt_flow/build_split.py` documents how the pairs were drawn. Running it with
`--source_split splits/adt_bench_v2.json` recomputes every pair's GT metadata, which checks a
local download against the committed split.

Expected layout:

```
data/adt_bench_v4/
  manifest.json
  human_quality_report.json
  <episode>_g<gap>_<frame:05d>.npz    # 536 files
```

## Evaluate

```bash
python -m eval.adt_flow --out outputs/adt_flow.json
```

`--cache-root` overrides the default `$FOUNDATIONFLOW_DATA/adt_bench_v4`. The script refuses a
cache whose manifest does not match the split hash, retained membership or per-sample mask sizes.

## Metrics

The headline is EPE2D on rigid pixels (px), pooled over all scored pixels, with EPE3D (m) and
the share of pixels under 1 px. The script reports these per gap and over all gaps (`"all"`). Human
EPE2D/EPE3D use the pseudo ground truth and are a diagnostic only. They still rank models that did
not train on these labels, because every model sees the same GT, but differences under about 1 px
are not meaningful.

## Reference numbers

`foundationflow_v1.pth` with camera-motion fusion (default), all 536 pairs (gaps 1/3/6 pooled):

| | rigid EPE2D (px) | rigid EPE3D (mm) | rigid <1px (%) | human EPE2D (px) |
|---|---:|---:|---:|---:|
| FoundationFlow | 0.760 | 5.77 | 83.54 | 4.128 |
