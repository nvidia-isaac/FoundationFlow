# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Spring scene-flow evaluation on the train split (left camera, forward direction).

Reports pixel-weighted D1/D2/Fl/SF outlier rates at the 1 px and KITTI
thresholds over 9 scenes x 10 evenly spaced frames, at full 1920x1080
resolution against the GT subsampled from 4K. The public Spring test GT is
hidden, so these numbers are not leaderboard numbers.

The input disparity is either precomputed FoundationStereo disparity
(``--disp_source est``, the reported setting; see docs/benchmarks/spring.md) or
GT disparity (``--disp_source gt``, an upper bound on what better depth can give).

    python -m eval.spring --out results/spring.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from data_tools.readers.spring import DEPTH_SCALE, SPRING_VAL_SCENES, SpringSceneFlowDataset
from eval.model_adapter import (
    DATA_ROOT,
    add_model_arguments,
    decode_model_output,
    load_model_from_args,
)
from eval.scene_flow_metrics import SceneFlowMetricAccumulator
from foundationflow.utils.image_ops import prepare_images_and_depths


def spring_dataset(root, disp_source="est", disp_root=None, max_samples_per_scene=10, scenes=None):
    """Spring train split, left camera and forward direction (the released GT)."""

    use_est = disp_source == "est"
    if use_est and disp_root is None:
        raise ValueError("--disp_source est needs a disparity tree (<root>/train/<scene>/disp1_left/...)")
    dataset = SpringSceneFlowDataset(
        root,
        disp_path=disp_root,
        use_estimated_disp=use_est,
        max_samples_per_scene=max_samples_per_scene,
        scenes=list(SPRING_VAL_SCENES) if scenes is None else list(scenes),
    )
    print(f"After left/FW filter: {len(dataset.data_list)} datapoints")
    return dataset


def _sanitize_depth(d):
    """Replace non-finite depth with the largest finite depth in the frame.

    GT disparity is invalid in the sky, which gives inf/NaN depth that would spread
    through the whole network output. Those pixels carry no GT label, so the fill
    value is never scored. A no-op for dense estimated disparity.
    """

    finite = torch.isfinite(d)
    if bool(finite.all()):
        return d
    fill = d[finite].max() if bool(finite.any()) else torch.tensor(1.0, device=d.device)
    return torch.where(finite, d, fill)


@torch.no_grad()
def accumulate_spring(model, dataset, iterations, *, workers=4, progress=None):
    """Run Spring SF on full-resolution frames and return the accumulator."""

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers, drop_last=False)
    metrics = SceneFlowMetricAccumulator()
    for sample_no, blob in enumerate(loader, start=1):
        img1, img2, depth1, depth2, flow2d_gt, disp1_gt, disp3_gt, intrinsics = [
            x.cuda() for x in blob[:-1]
        ]
        ht, wd = img1.shape[2:]
        depth1 = _sanitize_depth(depth1)
        depth2 = _sanitize_depth(depth2)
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
    parser.add_argument(
        "--root", default=str(DATA_ROOT / "spring"), help="Spring root containing train/"
    )
    parser.add_argument("--disp_source", choices=["est", "gt"], default="est")
    parser.add_argument(
        "--disp_root",
        default=str(DATA_ROOT / "spring_fs_disp"),
        help="for --disp_source est: tree with train/<scene>/disp1_left/disp1_left_XXXX.dsp5",
    )
    parser.add_argument("--max_samples_per_scene", type=int, default=10)
    parser.add_argument(
        "--scenes", default=None, help="comma-separated scene numbers (default: the 9 eval scenes)"
    )
    parser.add_argument("--workers", type=int, default=4, help="data loader workers")
    parser.add_argument("--out", "--json_out", dest="json_out", default=None, help="write JSON metrics here")
    args = parser.parse_args()

    scenes = (
        list(SPRING_VAL_SCENES)
        if args.scenes is None
        else [int(s) for s in args.scenes.split(",")]
    )
    model, config = load_model_from_args(args)
    print(
        f"[spring] checkpoint={args.checkpoint} "
        f"{'no_fusion' if args.no_fusion else 'camera_motion_fusion'} "
        f"iters={config['iterations']} disp_source={args.disp_source}",
        flush=True,
    )
    dataset = spring_dataset(
        args.root, args.disp_source, args.disp_root, args.max_samples_per_scene, scenes
    )

    def progress(n, metrics):
        if n % 10 == 0:
            running = metrics.compute()
            print(f"  {n}/{len(dataset)}  running Sf-1px={running['Sf']['1px']:.2f}%", flush=True)

    started = time.monotonic()
    out = accumulate_spring(
        model, dataset, config["iterations"], workers=args.workers, progress=progress
    ).compute()
    seconds = time.monotonic() - started
    n = len(dataset)

    print(f"\n=== Spring SF (train, left/FW, n={n}, disp_source={args.disp_source}) ===")
    for cat in ["D1", "D2", "Fl", "Sf"]:
        row = out[cat]
        cells = "  ".join(f"{m}={row[m]:.3f}" for m in sorted(row))
        print(f"  {cat:3s}: {cells}")
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(
                {"metrics": out, "samples": n, "scenes": scenes, "seconds": seconds},
                f,
                indent=2,
                sort_keys=True,
            )
        print(f"[spring] wrote {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
