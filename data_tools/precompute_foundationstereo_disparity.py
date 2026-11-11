# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Precompute the frozen FoundationStereo disparity that the KITTI and Spring evaluations read.

FoundationStereo is not part of this repository (it has its own license). Clone
https://github.com/NVlabs/FoundationStereo, download its ``23-51-11`` ViT-L checkpoint into
``pretrained_models/23-51-11/`` (``cfg.yaml`` + ``model_best_bp2.pth``), and run this script in
an environment that can import that checkout, with this repository on ``PYTHONPATH``:

    python -m data_tools.precompute_foundationstereo_disparity kitti \
        --foundationstereo /path/to/FoundationStereo
    python -m data_tools.precompute_foundationstereo_disparity spring \
        --foundationstereo /path/to/FoundationStereo

Settings (fixed; the reported numbers depend on them): 32 refinement iterations, no
hierarchical inference, fp16 autocast, inputs padded to a multiple of 32.

- KITTI: full resolution (1242x375), all 200 training pairs, frames 10 and 11, written as
  ``<out>/<id>_{10,11}.png``, 16-bit PNG holding ``disp * 256``.
- Spring: images downscaled to half resolution (960x540, PIL bilinear), disparity resized back
  to 1920x1080 (PIL bilinear) and multiplied by 2, written as float32
  ``<out>/train/<scene>/disp1_left/disp1_left_XXXX.dsp5``. Only the frames the evaluation reads
  are computed.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

from data_tools.io import flow as flow_IO
from data_tools.trusted_checkpoint import load_foundationstereo_checkpoint

DATA_ROOT = os.environ.get(
    "FOUNDATIONFLOW_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
)


class FoundationStereo:
    """Frozen FoundationStereo from an external checkout: RGB uint8 pair -> disparity in pixels."""

    def __init__(self, checkout, checkpoint=None, valid_iters=32, device="cuda"):
        from omegaconf import OmegaConf

        sys.path.insert(0, os.path.abspath(checkout))
        from core.foundation_stereo import FoundationStereo as Network
        from core.utils.utils import InputPadder

        checkpoint = checkpoint or os.path.join(
            checkout, "pretrained_models", "23-51-11", "model_best_bp2.pth"
        )
        cfg = OmegaConf.load(os.path.join(os.path.dirname(checkpoint), "cfg.yaml"))
        if "vit_size" not in cfg:
            cfg["vit_size"] = "vitl"
        cfg["valid_iters"] = valid_iters
        cfg["hiera"] = 0
        self.args = OmegaConf.create(cfg)
        self.valid_iters = valid_iters
        self.device = torch.device(device)
        self.padder_cls = InputPadder

        model = Network(self.args)
        model.load_state_dict(load_foundationstereo_checkpoint(checkpoint))
        model.to(self.device).eval()
        # The classifier's last Conv3d runs over the full cost volume; in the default layout
        # cuDNN picks an im2col kernel whose buffer can exceed GPU memory at high resolution.
        # channels_last_3d selects a memory-efficient kernel for the same convolution. The
        # reference disparity was computed with this setting.
        tail = model.classifier[-1]
        tail.to(memory_format=torch.channels_last_3d)
        tail.register_forward_pre_hook(
            lambda _module, inputs: (inputs[0].to(memory_format=torch.channels_last_3d),)
        )
        self.model = model

    @torch.no_grad()
    def __call__(self, left_rgb, right_rgb):
        h, w = left_rgb.shape[:2]
        img0 = torch.tensor(left_rgb, device=self.device).float()[None].permute(0, 3, 1, 2)
        img1 = torch.tensor(right_rgb, device=self.device).float()[None].permute(0, 3, 1, 2)
        padder = self.padder_cls(img0.shape, divis_by=32, force_square=False)
        img0, img1 = padder.pad(img0, img1)
        with torch.cuda.amp.autocast(enabled=self.device.type == "cuda"):
            disp = self.model.forward(img0, img1, iters=self.valid_iters, test_mode=True)
        return padder.unpad(disp.float()).data.cpu().numpy().reshape(h, w).astype(np.float32)


def _load_rgb(path):
    return np.asarray(Image.open(path))[..., :3]


def run_kitti(stereo, root, out_dir):
    """All 200 KITTI 2015 training pairs, frames 10 and 11, at full resolution."""

    split = os.path.join(root, "training")
    os.makedirs(out_dir, exist_ok=True)
    ids = sorted({f[:6] for f in os.listdir(os.path.join(split, "image_2")) if f.endswith("_10.png")})
    print(f"KITTI: {len(ids)} pairs x 2 frames -> {out_dir}")
    done = 0
    for frame_id in ids:
        for frame in ("10", "11"):
            out_path = os.path.join(out_dir, f"{frame_id}_{frame}.png")
            if not os.path.exists(out_path):
                left = _load_rgb(os.path.join(split, "image_2", f"{frame_id}_{frame}.png"))
                right = _load_rgb(os.path.join(split, "image_3", f"{frame_id}_{frame}.png"))
                disp = stereo(left, right)
                cv2.imwrite(out_path, (np.clip(disp, 0, 65535 / 256.0) * 256).astype(np.uint16))
            done += 1
        if done % 40 == 0:
            print(f"  {done}/{2 * len(ids)}", flush=True)


def spring_frames(root, max_samples_per_scene=10, scenes=None):
    """``{scene: frames}`` whose disparity the Spring evaluation reads (frame and frame + 1)."""

    from data_tools.readers.spring import SPRING_VAL_SCENES, SpringSceneFlowDataset

    dataset = SpringSceneFlowDataset(
        root,
        use_estimated_disp=False,
        max_samples_per_scene=max_samples_per_scene,
        scenes=list(SPRING_VAL_SCENES) if scenes is None else scenes,
    )
    need = {}
    for frame, scene, _cam, _direction, _ in dataset.data_list:
        need.setdefault(scene, set()).update({frame, frame + 1})
    return need


def run_spring(stereo, root, out_root, scale=0.5, max_samples_per_scene=10, scenes=None):
    """Left-camera disparity at ``scale`` resolution, resized back to 1920x1080."""

    need = spring_frames(root, max_samples_per_scene, scenes)
    total = sum(len(frames) for frames in need.values())
    print(f"Spring: {total} disparities across {len(need)} scenes (scale={scale}) -> {out_root}")
    done = 0
    for scene in sorted(need):
        scene_dir = os.path.join(root, "train", scene)
        out_dir = os.path.join(out_root, "train", scene, "disp1_left")
        os.makedirs(out_dir, exist_ok=True)
        for frame in sorted(need[scene]):
            out_path = os.path.join(out_dir, f"disp1_left_{frame:04d}.dsp5")
            if not os.path.exists(out_path):
                left = _load_rgb(os.path.join(scene_dir, "frame_left", f"frame_left_{frame:04d}.png"))
                right = _load_rgb(os.path.join(scene_dir, "frame_right", f"frame_right_{frame:04d}.png"))
                height, width = left.shape[:2]
                if scale != 1.0:
                    size = (int(width * scale), int(height * scale))
                    left = np.asarray(Image.fromarray(left).resize(size, Image.BILINEAR))
                    right = np.asarray(Image.fromarray(right).resize(size, Image.BILINEAR))
                disp = stereo(left, right)
                if scale != 1.0:
                    disp = np.asarray(Image.fromarray(disp).resize((width, height), Image.BILINEAR)) / scale
                flow_IO.writeDispFile(disp.astype(np.float32), out_path)
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{total}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("benchmark", choices=["kitti", "spring"])
    parser.add_argument("--foundationstereo", required=True, help="FoundationStereo checkout")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="default: <checkout>/pretrained_models/23-51-11/model_best_bp2.pth (cfg.yaml alongside)",
    )
    parser.add_argument("--root", default=None, help="benchmark root (default: data/kitti_sf or data/spring)")
    parser.add_argument(
        "--out", default=None, help="output (default: data/kitti_sf/disp_fs or data/spring_fs_disp)"
    )
    parser.add_argument("--scale", type=float, default=0.5, help="Spring inference scale")
    parser.add_argument(
        "--scenes", default=None, help="Spring: comma-separated scenes (default: the 9 eval scenes)"
    )
    args = parser.parse_args()

    stereo = FoundationStereo(args.foundationstereo, args.checkpoint)
    if args.benchmark == "kitti":
        root = args.root or os.path.join(DATA_ROOT, "kitti_sf")
        run_kitti(stereo, root, args.out or os.path.join(root, "disp_fs"))
    else:
        scenes = None if args.scenes is None else [int(s) for s in args.scenes.split(",")]
        run_spring(
            stereo,
            args.root or os.path.join(DATA_ROOT, "spring"),
            args.out or os.path.join(DATA_ROOT, "spring_fs_disp"),
            scale=args.scale,
            scenes=scenes,
        )


if __name__ == "__main__":
    main()
