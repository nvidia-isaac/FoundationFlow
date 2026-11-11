# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Run FoundationFlow on one RGB-D pair and save the scene flow and its visualization.

Example:
    python scripts/run_demo.py --image1 assets/demo/image1.png --image2 assets/demo/image2.png \
        --depth1 assets/demo/depth1.png --depth2 assets/demo/depth2.png \
        --intrinsics assets/demo/intrinsics.txt --out_dir outputs/demo
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foundationflow import DEFAULT_DEPTH_SCALE, FoundationFlow  # noqa: E402
from foundationflow.utils.visualization import flow_to_color, signed_to_color  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image[..., ::-1].copy()


def read_depth(path: str, png_scale: float) -> np.ndarray:
    """Read depth in meters from ``.npy`` (meters) or a 16-bit PNG (``png_scale`` units per meter)."""

    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    depth = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise FileNotFoundError(path)
    return depth.astype(np.float32) / png_scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    demo = REPO_ROOT / "assets" / "demo"
    parser.add_argument("--image1", default=str(demo / "image1.png"))
    parser.add_argument("--image2", default=str(demo / "image2.png"))
    parser.add_argument("--depth1", default=str(demo / "depth1.png"), help=".npy in meters or 16-bit PNG")
    parser.add_argument("--depth2", default=str(demo / "depth2.png"), help=".npy in meters or 16-bit PNG")
    parser.add_argument("--depth_png_scale", type=float, default=1000.0, help="PNG depth units per meter")
    parser.add_argument("--intrinsics", default=str(demo / "intrinsics.txt"), help="3x3 camera matrix")
    parser.add_argument(
        "--checkpoint",
        default=str(REPO_ROOT / "checkpoints" / "foundationflow" / "foundationflow_v1.pth"),
    )
    parser.add_argument("--dinov3", default=None, help="DINOv3 ViT-L/16 weights (default: checkpoints/dinov3/)")
    parser.add_argument(
        "--depth_scale",
        type=float,
        default=DEFAULT_DEPTH_SCALE,
        help="model depth units per meter (see README: Depth scale)",
    )
    parser.add_argument("--no_fusion", action="store_true", help="skip the camera-motion fusion")
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "outputs" / "demo"))
    args = parser.parse_args()

    model = FoundationFlow.from_pretrained(args.checkpoint, dinov3_ckpt=args.dinov3)
    image1, image2 = read_rgb(args.image1), read_rgb(args.image2)
    depth1 = read_depth(args.depth1, args.depth_png_scale)
    depth2 = read_depth(args.depth2, args.depth_png_scale)
    intrinsics = np.loadtxt(args.intrinsics).reshape(3, 3)

    if model.device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = model.predict(
        image1,
        image2,
        depth1,
        depth2,
        intrinsics,
        depth_scale=args.depth_scale,
        camera_motion_fusion=False if args.no_fusion else None,
    )
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = result.numpy()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "scene_flow.npz",
        flow2d=result.flow2d,
        inverse_depth_change=result.inverse_depth_change,
        flow3d=result.flow3d,
        depth2=result.depth2,
        intrinsics=intrinsics,
    )
    depth_change = result.flow3d[..., 2]
    panels = np.concatenate(
        (
            np.concatenate((image1, image2), axis=1),
            np.concatenate((flow_to_color(result.flow2d), signed_to_color(depth_change)), axis=1),
        ),
        axis=0,
    )
    cv2.imwrite(str(out_dir / "visualization.png"), panels[..., ::-1])
    print(f"inference {elapsed * 1000:.0f} ms (first call includes warm-up)")
    print(f"mean |flow2d| {np.linalg.norm(result.flow2d, axis=-1).mean():.2f} px, "
          f"mean |flow3d| {1000 * np.linalg.norm(result.flow3d, axis=-1).mean():.1f} mm")
    print(f"saved {out_dir / 'scene_flow.npz'} and {out_dir / 'visualization.png'}")
    print("visualization: top = frame 1 | frame 2, bottom = optical flow | depth change "
          "(blue: towards the camera, red: away)")


if __name__ == "__main__":
    main()
