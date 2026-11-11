# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""KITTI Scene Flow 2015 evaluation on training frames with ground truth.

Reports pixel-weighted D1/D2/Fl/SF outlier rates (KITTI threshold: > 3 px and
> 5 %) over frames 157-199, plus Fl/SF split by whether the GT flow endpoint
leaves the image. Every non-finite prediction at a GT-valid pixel is an outlier.
Input depth comes from precomputed FoundationStereo disparity; see
docs/benchmarks/kitti.md.

    python -m eval.kitti --out results/kitti.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

from data_tools.readers.kitti import KITTI_VAL_FRAMES, KITTIEval, kitti_frame_ids
from eval.model_adapter import (
    DATA_ROOT,
    add_model_arguments,
    decode_model_output,
    load_model_from_args,
)
from eval.scene_flow_metrics import SceneFlowMetricAccumulator
from foundationflow.utils.image_ops import prepare_images_and_depths

# Depth units the model sees: 0.1 * fx / disparity, i.e. metric depth times 0.1 / 0.54
# (the KITTI stereo baseline is 0.54 m).
KITTI_DEPTH_SCALE = 0.1


def kitti_dataset(root, disparity_root, frames="val", calibration="rect"):
    """KITTI 2015 training frames selected by ``frames``: ``val`` (157-199), ``all``, or IDs."""

    dataset = KITTIEval(root=root, disparity_root=disparity_root, calibration=calibration)
    if frames == "val":
        wanted = set(kitti_frame_ids(KITTI_VAL_FRAMES))
    elif frames == "all":
        wanted = set(dataset.data_list)
    else:
        wanted = {f"{int(x):06d}" for x in frames.split(",")}
    indices = [i for i, frame_id in enumerate(dataset.data_list) if frame_id in wanted]
    if not indices:
        raise RuntimeError(f"no KITTI frames selected by frames={frames!r} under {root}")
    return Subset(dataset, indices)


def _leaves_frame(flow, height, width):
    """Pixels whose GT flow endpoint lands outside the model's input frame."""

    rows, columns = torch.meshgrid(
        torch.arange(height, device=flow.device),
        torch.arange(width, device=flow.device),
        indexing="ij",
    )
    x = columns + flow[..., 0]
    y = rows + flow[..., 1]
    return (x < 0) | (x > width - 1) | (y < 0) | (y > height - 1)


@torch.no_grad()
def accumulate_kitti(model, dataset, iterations, *, workers=4, progress=None):
    """Run KITTI SF; return accumulators for ``all``, ``out_of_frame`` and ``in_frame`` pixels."""

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers, drop_last=False)
    accumulators = {
        name: SceneFlowMetricAccumulator(thresholds=("kitti",))
        for name in ("all", "out_of_frame", "in_frame")
    }
    for sample_no, blob in enumerate(loader, start=1):
        image1, image2, disp1_in, disp2_in, intrinsics, gt_d1, gt_d2, gt_flow = blob
        image1, image2, disp1_in, disp2_in, intrinsics = [
            x.cuda(non_blocking=True) for x in (image1, image2, disp1_in, disp2_in, intrinsics)
        ]
        depth1 = KITTI_DEPTH_SCALE * intrinsics[:, 0, None, None] / disp1_in.clamp(min=0.5)
        depth2 = KITTI_DEPTH_SCALE * intrinsics[:, 0, None, None] / disp2_in.clamp(min=0.5)
        height, width = image1.shape[-2:]
        image1, image2, depth1, depth2, _ = prepare_images_and_depths(
            image1, image2, depth1, depth2, depth_scale=1.0
        )
        output = model(image1, image2, depth1, depth2, intrinsics, iters=iterations)
        prediction = decode_model_output(output, depth1, intrinsics)
        # D1 is the input disparity itself: the model does not refine frame-1 depth.
        pred_d1 = disp1_in[:, :height, :width]
        pred_d2 = (
            KITTI_DEPTH_SCALE
            * intrinsics[:, 0, None, None]
            * prediction.inverse_depth2[:, :height, :width]
        )
        pred_flow = prediction.flow2d[:, :height, :width, :2]

        # Predictions cover the cropped image; crop the GT to match rather than padding
        # predictions with fabricated values.
        crop = KITTIEval.crop
        gt = (
            gt_d1[:, crop:].to(pred_d1.device),
            gt_d2[:, crop:].to(pred_d2.device),
            gt_flow[:, crop:].to(pred_flow.device),
        )
        leaving = _leaves_frame(gt[2], height, width)
        accumulators["all"].update(pred_d1, pred_d2, pred_flow, *gt)
        accumulators["out_of_frame"].update(pred_d1, pred_d2, pred_flow, *gt, region=leaving)
        accumulators["in_frame"].update(pred_d1, pred_d2, pred_flow, *gt, region=~leaving)
        if progress is not None:
            progress(sample_no, accumulators["all"])
    return accumulators


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_model_arguments(parser)
    parser.add_argument(
        "--root",
        default=str(DATA_ROOT / "kitti_sf"),
        help="KITTI Scene Flow 2015 root containing training/",
    )
    parser.add_argument(
        "--disparity",
        default=str(DATA_ROOT / "kitti_sf" / "disp_fs"),
        help="input disparity directory with <id>_10.png and <id>_11.png (16-bit, disp * 256)",
    )
    parser.add_argument(
        "--intrinsics",
        choices=["rect", "k02"],
        default="rect",
        help="camera for depth from disparity: rectified P_rect_02 (default) or raw-sensor K_02",
    )
    parser.add_argument(
        "--frames",
        default="val",
        help="val (frames 157-199, default), all, or comma-separated frame IDs",
    )
    parser.add_argument("--workers", type=int, default=4, help="data loader workers")
    parser.add_argument("--out", "--json_out", dest="json_out", default=None, help="write JSON metrics here")
    args = parser.parse_args()

    model, config = load_model_from_args(args)
    iterations = config["iterations"]
    fusion = "no_fusion" if args.no_fusion else "camera_motion_fusion"
    dataset = kitti_dataset(args.root, args.disparity, args.frames, args.intrinsics)
    total = len(dataset)
    print(
        f"[kitti] checkpoint={args.checkpoint} {fusion} iters={iterations} frames={args.frames} "
        f"intrinsics={args.intrinsics} disparity={args.disparity}",
        flush=True,
    )

    def progress(sample_no, metrics):
        if sample_no % 10 == 0:
            running = metrics.compute()
            print(f"  {sample_no}/{total} running SF={running['Sf']['kitti']:.3f}%", flush=True)

    started = time.monotonic()
    accumulators = accumulate_kitti(
        model, dataset, iterations, workers=args.workers, progress=progress
    )
    by_region = {name: acc.compute() for name, acc in accumulators.items()}
    seconds = time.monotonic() - started

    m = by_region["all"]
    print(f"=== KITTI 2015 SF (training-{args.frames}, n={total}, pixel-weighted) ===")
    for k in ("D1", "D2", "Fl", "SF"):
        print(f"  {k}: {m['Sf' if k == 'SF' else k]['kitti']:.3f}%")
    for region in ("out_of_frame", "in_frame"):
        row = by_region[region]
        print(
            f"  {region}: Fl={row['Fl']['kitti']:.3f}% SF={row['Sf']['kitti']:.3f}% "
            f"(Fl pixels {row['Fl']['pixels']})"
        )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        payload = {
            "benchmark": "kitti_scene_flow_2015",
            "split": args.frames,
            "num_frames": total,
            "config": fusion,
            "iterations": iterations,
            "seconds": seconds,
            "metrics": {
                key: float(m["Sf" if key == "SF" else key]["kitti"])
                for key in ("D1", "D2", "Fl", "SF")
            },
            "by_flow_endpoint": {
                region: {
                    key: float(by_region[region]["Sf" if key == "SF" else key]["kitti"])
                    for key in ("D1", "D2", "Fl", "SF")
                }
                for region in ("out_of_frame", "in_frame")
            },
        }
        with open(args.json_out, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(f"[kitti] wrote {args.json_out}")


if __name__ == "__main__":
    main()
