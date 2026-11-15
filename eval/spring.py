# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Spring scene-flow evaluation on the train split (left camera, forward direction).

Reports pixel-weighted D1/D2/Fl/SF outlier rates at the 1 px and KITTI
thresholds over 9 scenes x 10 evenly spaced frames, at full 1920x1080
resolution against the GT subsampled from 4K. The public Spring test GT is
hidden, so these numbers are not leaderboard numbers.

The input disparity is precomputed FoundationStereo disparity; see
docs/benchmarks/spring.md.

    python -m eval.spring --out results/spring.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from data_tools.readers.spring import DEPTH_SCALE, SpringSceneFlowDataset
from eval.model_adapter import (
    DATA_ROOT,
    add_model_arguments,
    decode_model_output,
    load_model_from_args,
)
from eval.scene_flow_metrics import SceneFlowMetricAccumulator
from foundationflow.utils.image_ops import prepare_images_and_depths


@torch.no_grad()
def accumulate_spring(model, dataset, iterations, *, progress=None):
    """Run Spring SF on full-resolution frames and return the accumulator."""

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, drop_last=False)
    metrics = SceneFlowMetricAccumulator()
    for sample_no, blob in enumerate(loader, start=1):
        img1, img2, depth1, depth2, flow2d_gt, disp1_gt, disp3_gt, intrinsics = [
            x.cuda() for x in blob[:-1]
        ]
        ht, wd = img1.shape[2:]
        img1, img2, depth1, depth2, _ = prepare_images_and_depths(
            img1, img2, depth1, depth2, depth_scale=DEPTH_SCALE
        )
        output = model(img1, img2, depth1, depth2, intrinsics, iters=iterations)
        prediction = decode_model_output(output, depth1, intrinsics)
        flow2d_est = prediction.flow2d[:, :ht, :wd, :2]
        disp3 = DEPTH_SCALE * intrinsics[0, 0] * prediction.inverse_depth2[:, :ht, :wd]
        # D1 is the input disparity itself: the model does not refine frame-1 depth.
        disp1 = DEPTH_SCALE * intrinsics[0, 0] / depth1[:, :ht, :wd]

        metrics.update(disp1, disp3, flow2d_est, disp1_gt, disp3_gt, flow2d_gt)
        if progress is not None:
            progress(sample_no, metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_model_arguments(parser)
    parser.add_argument("--out", default=None, help="write JSON metrics here")
    args = parser.parse_args()

    model, config = load_model_from_args(args)
    print(f"[spring] checkpoint={args.checkpoint} iters={config['iterations']}", flush=True)
    dataset = SpringSceneFlowDataset(DATA_ROOT / "spring", DATA_ROOT / "spring_fs_disp")

    def progress(n, metrics):
        if n % 10 == 0:
            running = metrics.compute()
            print(f"  {n}/{len(dataset)}  running Sf-1px={running['Sf']['1px']:.2f}%", flush=True)

    started = time.monotonic()
    out = accumulate_spring(model, dataset, config["iterations"], progress=progress).compute()
    seconds = time.monotonic() - started
    n = len(dataset)

    print(f"\n=== Spring SF (train, left/FW, n={n}, FoundationStereo disparity) ===")
    for cat in ["D1", "D2", "Fl", "Sf"]:
        row = out[cat]
        cells = "  ".join(f"{m}={row[m]:.3f}" for m in sorted(row))
        print(f"  {cat:3s}: {cells}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(
                {
                    "metrics": out,
                    "pairs": n,
                    "scenes": sorted({int(record[1]) for record in dataset.data_list}),
                    "seconds": seconds,
                },
                f,
                indent=2,
                sort_keys=True,
            )
        print(f"[spring] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
