# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Dynamic Replica scene flow on the valid split (``dr_sceneflow_valid_v1``).

    python -m eval.dynamic_replica --out outputs/dynamic_replica.json
    python -m eval.dynamic_replica --no-fusion --out outputs/dynamic_replica_raw.json

The model receives the rendered metric depth of both frames and the native 720x1280
frames. Ground truth and scored pixels come from the sparse cache built by
``data_tools/dynamic_replica.py``; see docs/benchmarks/dynamic_replica.md.

Each pair is scored per region (dynamic, static) and per GT motion stratum
(|flow| < 2, 2-10, > 10 px). Three aggregations are reported:

* ``sequence_macro``: mean over sequences of the mean over that sequence's pairs
  (the headline, so neither large characters nor long sequences dominate);
* ``pair_macro``: mean over pairs;
* ``pixel``: pixel-weighted over all scored pixels.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch

from data_tools.dynamic_replica import left_annotations, load_frame, load_ground_truth
from eval.model_adapter import (
    DATA_ROOT,
    REPO_ROOT,
    add_model_arguments,
    decode_model_output,
    load_model_from_args,
)
from foundationflow.utils.image_ops import prepare_images_and_depths

# Indoor metric depth: x10 into the ~1-20 range the model expects after its 0.2 scale.
DEPTH_INPUT_MULTIPLIER = 10.0
HEAD_DEPTH_SCALE = 0.2
STRATA = {"lt2px": (0.0, 2.0), "2to10px": (2.0, 10.0), "gt10px": (10.0, np.inf)}
EPE3D_THRESHOLD_M = 0.01


def fill_depth_holes(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    return np.where(valid, depth, np.median(depth[valid])).astype(np.float32)


def pair_scores(pred2d, pred3d, gt) -> dict[str, dict[str, float]]:
    """Per-region and per-stratum scores for one pair."""

    magnitude = np.linalg.norm(gt["flow2d"], axis=-1)
    epe2d = np.linalg.norm(pred2d - gt["flow2d"], axis=-1)
    epe3d = np.linalg.norm(pred3d - gt["flow3d"], axis=-1)
    scores = {}
    for region in ("dynamic", "static"):
        for stratum, (low, high) in {"all": (0.0, np.inf), **STRATA}.items():
            mask = gt[region] & (magnitude >= low) & (magnitude < high)
            if not mask.any():
                continue
            e2, e3 = epe2d[mask], epe3d[mask]
            if not (np.isfinite(e2).all() and np.isfinite(e3).all()):
                raise RuntimeError("non-finite prediction on scored pixels")
            scores[f"{region}/{stratum}"] = {
                "pixels": int(mask.sum()),
                "epe2d": float(e2.mean()),
                "epe3d": float(e3.mean()),
                "px1": float((e2 < 1.0).mean()),
                "cm1": float((e3 < EPE3D_THRESHOLD_M).mean()),
            }
    return scores


def aggregate(rows: list[dict]) -> dict:
    """Sequence-macro, pair-macro and pixel-weighted summaries per region/stratum."""

    keys = sorted({key for row in rows for key in row["scores"]})
    summary = {}
    for key in keys:
        entries = [(row["sequence"], row["scores"][key]) for row in rows if key in row["scores"]]
        result = {}
        for metric in ("epe2d", "epe3d", "px1", "cm1"):
            per_sequence = collections.defaultdict(list)
            for sequence, score in entries:
                per_sequence[sequence].append(score[metric])
            pixels = np.array([score["pixels"] for _, score in entries], float)
            values = np.array([score[metric] for _, score in entries])
            result[metric] = {
                "sequence_macro": float(np.mean([np.mean(v) for v in per_sequence.values()])),
                "pair_macro": float(values.mean()),
                "pixel": float((values * pixels).sum() / pixels.sum()),
            }
        result["pairs"] = len(entries)
        result["sequences"] = len({sequence for sequence, _ in entries})
        result["pixels"] = int(sum(score["pixels"] for _, score in entries))
        summary[key] = result
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--split", default=str(REPO_ROOT / "splits" / "dr_sceneflow_valid_v1.json")
    )
    parser.add_argument(
        "--slim-root",
        default=str(DATA_ROOT / "dynamic-replica-valid-slim"),
        help="left-camera trajectories and depths (data_tools.dynamic_replica slim)",
    )
    parser.add_argument(
        "--cache-root",
        default=str(DATA_ROOT / "dr_sceneflow_valid_v1"),
        help="ground-truth cache (data_tools.dynamic_replica build)",
    )
    add_model_arguments(parser)
    parser.add_argument("--name", default="foundationflow", help="model key in the output JSON")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    split = json.loads(Path(args.split).read_text())
    samples = split["samples"][: args.limit or None]
    slim_root, cache_root = Path(args.slim_root), Path(args.cache_root)
    annotations = left_annotations(slim_root)
    model, config = load_model_from_args(args)

    rows = []
    seconds = 0.0
    for index, sample in enumerate(samples):
        frames = annotations[sample["sequence"]]
        source = load_frame(slim_root, frames[sample["frame"]])
        target = load_frame(slim_root, frames[sample["frame"] + sample["gap"]])
        gt = load_ground_truth(cache_root / sample["gt"])
        for region in ("static", "dynamic"):
            if int(gt[region].sum()) != sample[f"{region}_pixels"]:
                raise RuntimeError(f"split drift at sample {index} ({region})")
        image0 = torch.from_numpy(source["image"]).permute(2, 0, 1)[None].float().cuda()
        image1 = torch.from_numpy(target["image"]).permute(2, 0, 1)[None].float().cuda()
        depth0 = torch.from_numpy(fill_depth_holes(source["depth"]) * DEPTH_INPUT_MULTIPLIER)[None].cuda()
        depth1 = torch.from_numpy(fill_depth_holes(target["depth"]) * DEPTH_INPUT_MULTIPLIER)[None].cuda()
        k = source["intrinsics"]
        intrinsics = torch.tensor([[k[0, 0], k[1, 1], k[0, 2], k[1, 2]]], dtype=torch.float32).cuda()
        image0, image1, depth0, depth1, _ = prepare_images_and_depths(
            image0, image1, depth0, depth1, depth_scale=HEAD_DEPTH_SCALE
        )
        height, width = source["depth"].shape
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model(image0, image1, depth0, depth1, intrinsics, iters=config["iterations"])
            prediction = decode_model_output(output, depth0, intrinsics)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        pred2d = prediction.flow2d[0, :height, :width, :2].float().cpu().numpy()
        pred3d = prediction.flow3d[0, :height, :width].float().cpu().numpy() / (
            DEPTH_INPUT_MULTIPLIER * HEAD_DEPTH_SCALE
        )
        rows.append({
            "sequence": sample["sequence"], "frame": sample["frame"], "gap": sample["gap"],
            "scores": pair_scores(pred2d, pred3d, gt),
        })
        print(f"{index + 1}/{len(samples)}", flush=True)

    report = {
        "split": split["name"],
        "pairs": len(samples),
        "models": {
            args.name: {
                "checkpoint": args.checkpoint,
                "config": "no_fusion" if args.no_fusion else "camera_motion_fusion",
                "seconds_per_pair": seconds / len(samples),
                "summary": aggregate(rows),
                "pairs": rows,
            }
        },
    }
    head = report["models"][args.name]["summary"].get("dynamic/all", {})
    print(args.name, json.dumps({m: head.get(m) for m in ("epe3d", "epe2d")}))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
