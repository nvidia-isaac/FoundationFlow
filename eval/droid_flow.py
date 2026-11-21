# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Dense scene flow on DROID-Flow, the real-robot benchmark built by data_tools/droid_flow.

Every pair gives the model the left RGB of both frames, frozen-FoundationStereo depth of both
frames, and the rectified intrinsics. Only pairs whose camera passes calibration QC are scored, after
checking that the local build has the paper's pairs and QC verdicts.

Regions (all on valid ground-truth pixels):
- robot_moving: robot and wrist camera pixels moving at least MOVING_PX (the headline);
- robot: all robot pixels;
- background: static scene, a diagnostic (zero flow is trivially right there).

The 3D ground truth is rebuilt from the stored 2D flow, frame-1 depth and depth change: P1 back-
projects pixel x at z1 (the robot model's depth on robot pixels, stereo depth on background), P2
back-projects x + flow at z1 + dz.

    python -m eval.droid_flow --out outputs/droid_flow.json

See eval/benchmarks/droid_flow.md.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from eval.model_adapter import (
    DATA_ROOT,
    REPO_ROOT,
    add_model_arguments,
    decode_model_output,
    load_model_from_args,
)
from foundationflow.utils.image_ops import prepare_images_and_depths

# Depth enters the network as metres x 10 and is then scaled by 0.2.
DEPTH_INPUT_MULTIPLIER = 10.0
HEAD_DEPTH_SCALE = 0.2
MOVING_PX = 2.0
REGIONS = ("robot_moving", "robot", "background")
MODEL_NAME = "foundationflow"
ROOT = DATA_ROOT / "droid_flow"
VERSION = "bench"
REFERENCE_QC = REPO_ROOT / "eval" / "splits" / "droid_flow_qc.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_with_reference(pairs: list[dict], reference_path: Path) -> int:
    """Fail if the pairs or QC verdicts differ from the paper's build; return how many scored
    pairs have other valid moving-robot pixel counts (expected from other MuJoCo/GPU builds)."""

    def key(pair):
        return pair["episode"], pair["camera"], pair["frame"], pair["gap"]

    ours = {key(p): p for p in pairs}
    theirs = {key(p): p for p in json.loads(reference_path.read_text())}
    if set(ours) != set(theirs):
        raise RuntimeError(f"DROID-Flow pairs differ from {reference_path}")
    if any(ours[k]["qc_pass"] != theirs[k]["qc_pass"] for k in theirs):
        raise RuntimeError(f"DROID-Flow QC verdicts differ from {reference_path}")
    return sum(
        ours[k]["valid_robot_moving"] != theirs[k]["valid_robot_moving"]
        for k in theirs if theirs[k]["qc_pass"]
    )


def ground_truth(d: dict) -> dict:
    """2D flow, 3D flow (metres, camera frame), and region masks of one stored pair."""
    flow = d["flow"].astype(np.float32)
    fx, fy, cx, cy = d["intrinsics"].astype(np.float64)
    h, w = flow.shape[:2]
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    robot = d["region"] >= 1
    z1 = np.where(robot, d["render_depth1"], d["depth1"]).astype(np.float64)
    z2 = z1 + d["dz"]
    u2, v2 = u + flow[..., 0], v + flow[..., 1]
    p1 = np.stack([(u - cx) / fx * z1, (v - cy) / fy * z1, z1], -1)
    p2 = np.stack([(u2 - cx) / fx * z2, (v2 - cy) / fy * z2, z2], -1)
    valid = d["valid"].astype(bool)
    masks = {
        "robot_moving": valid & robot & (np.linalg.norm(flow, axis=-1) >= MOVING_PX),
        "robot": valid & robot,
        "background": valid & ~robot,
    }
    return {"flow2d": flow, "flow3d": (p2 - p1).astype(np.float32), "masks": masks}


def fill_depth_holes(depth: np.ndarray) -> np.ndarray:
    ok = np.isfinite(depth) & (depth > 0)
    if not ok.any():
        raise ValueError("frame has no valid stereo depth")
    return np.where(ok, depth, np.median(depth[ok])).astype(np.float32)


def accumulate(acc, prefix, pred2d, pred3d, gt, mask):
    if not mask.any():
        return
    e2 = np.linalg.norm(pred2d - gt["flow2d"], axis=-1)[mask]
    e3 = np.linalg.norm(pred3d - gt["flow3d"], axis=-1)[mask]
    if not (np.isfinite(e2).all() and np.isfinite(e3).all()):
        raise RuntimeError("non-finite prediction on scored pixels")
    acc[f"{prefix}_epe2d"] += float(e2.sum())
    acc[f"{prefix}_epe3d"] += float(e3.sum())
    acc[f"{prefix}_1px"] += int((e2 < 1.0).sum())
    acc[f"{prefix}_1cm"] += int((e3 < 0.01).sum())
    acc[f"{prefix}_pixels"] += int(e2.size)
    acc[f"{prefix}_pairs"] += 1
    acc[f"{prefix}_pair_epe2d"] += float(e2.mean())


def summary(acc, prefix):
    n = int(acc[f"{prefix}_pixels"])
    if not n:
        return None
    return {
        "epe2d_px": acc[f"{prefix}_epe2d"] / n,
        "epe3d_mm": 1000.0 * acc[f"{prefix}_epe3d"] / n,
        "within_1px_pct": 100.0 * acc[f"{prefix}_1px"] / n,
        "within_1cm_pct": 100.0 * acc[f"{prefix}_1cm"] / n,
        "epe2d_pair_mean_px": acc[f"{prefix}_pair_epe2d"] / acc[f"{prefix}_pairs"],
        "pixels": n,
        "pairs": int(acc[f"{prefix}_pairs"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_model_arguments(parser)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    qc_path = ROOT / f"{VERSION}_qc.json"
    pairs = json.loads(qc_path.read_text())
    differing = compare_with_reference(pairs, REFERENCE_QC)
    if differing:
        print(f"[droid-flow] {differing} pairs have other valid pixel counts than the paper's "
              "build; expect metrics within the tolerance in eval/README.md", flush=True)
    scored = [p for p in pairs if p["qc_pass"]]
    model, config = load_model_from_args(args)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    provenance = {MODEL_NAME: {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256_file(checkpoint),
    }}

    acc = collections.defaultdict(float)
    for index, pair in enumerate(scored):
        d = dict(np.load(ROOT / pair["file"]))
        gt = ground_truth(d)
        h, w = gt["flow2d"].shape[:2]

        def tensor_image(img):
            # Stored RGB; the network takes BGR.
            return torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1)[None].float().cuda()

        image1, image2 = tensor_image(d["image1"]), tensor_image(d["image2"])
        depth1 = torch.from_numpy(fill_depth_holes(d["depth1"]) * DEPTH_INPUT_MULTIPLIER)[None].cuda()
        depth2 = torch.from_numpy(fill_depth_holes(d["depth2"]) * DEPTH_INPUT_MULTIPLIER)[None].cuda()
        intrinsics = torch.from_numpy(d["intrinsics"].astype(np.float32))[None].cuda()
        image1, image2, depth1, depth2, _ = prepare_images_and_depths(
            image1, image2, depth1, depth2, depth_scale=HEAD_DEPTH_SCALE)
        with torch.inference_mode():
            out = model(image1, image2, depth1, depth2, intrinsics, iters=config["iterations"])
            pred = decode_model_output(out, depth1, intrinsics)
        pred2d = pred.flow2d[0, :h, :w, :2].float().cpu().numpy()
        pred3d = pred.flow3d[0, :h, :w].float().cpu().numpy() / (DEPTH_INPUT_MULTIPLIER * HEAD_DEPTH_SCALE)
        for region in REGIONS:
            for scope in ("all", f"g{pair['gap']}"):
                accumulate(acc, f"{scope}_{region}", pred2d, pred3d, gt, gt["masks"][region])
        if (index + 1) % 20 == 0 or index + 1 == len(scored):
            print(f"[droid-flow] {index + 1}/{len(scored)}", flush=True)

    gaps = sorted({p["gap"] for p in scored})
    scopes = ("all", *(f"g{g}" for g in gaps))
    result = {
        "benchmark": "droid_flow",
        "version": VERSION,
        "qc_sha256": sha256_file(qc_path),
        "pairs_differing_from_reference": differing,
        "pairs_total": len(pairs),
        "pairs": len(scored),
        "episodes": len({p["episode"] for p in scored}),
        "labs": sorted({p["lab"] for p in scored}),
        "headline": "all_robot_moving",
        "model_provenance": provenance,
        "models": {MODEL_NAME: {f"{s}_{r}": m for s in scopes for r in REGIONS
                                if (m := summary(acc, f"{s}_{r}"))}},
    }
    print(json.dumps({k: v for k, v in result.items() if k != "models"}, indent=1))
    head = result["models"][MODEL_NAME].get("all_robot_moving", {})
    print(f"{MODEL_NAME}: robot_moving EPE2D {head.get('epe2d_px', float('nan')):.3f} px, "
          f"EPE3D {head.get('epe3d_mm', float('nan')):.1f} mm, "
          f"<1px {head.get('within_1px_pct', float('nan')):.1f}%")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
