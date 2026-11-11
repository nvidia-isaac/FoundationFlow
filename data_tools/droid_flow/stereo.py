# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Frozen FoundationStereo disparity for DROID-Flow, run from an external FoundationStereo checkout.

FoundationStereo (https://github.com/NVlabs/FoundationStereo, commit 6e88068, released ViT-L
checkpoint ``23-51-11/model_best_bp2.pth``) is under its own NVIDIA license and is not part of this
repository; pass the path of a checkout and of the checkpoint. Settings: 32 refinement iterations,
non-hierarchical, mixed precision, input padded to a multiple of 32, and a re-run at half
resolution when more than 1% of the disparity exceeds the search range (416 px).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from data_tools.trusted_checkpoint import load_foundationstereo_checkpoint


class FoundationStereo:
    def __init__(self, checkout, checkpoint, valid_iters=32, device="cuda"):
        checkout = str(Path(checkout).resolve())
        if checkout not in sys.path:
            sys.path.insert(0, checkout)
        from core.foundation_stereo import FoundationStereo as Model
        from core.utils.utils import InputPadder
        from omegaconf import OmegaConf

        self.padder_cls = InputPadder
        cfg = OmegaConf.load(os.path.join(os.path.dirname(checkpoint), "cfg.yaml"))
        if "vit_size" not in cfg:
            cfg["vit_size"] = "vitl"
        cfg["valid_iters"] = valid_iters
        cfg["hiera"] = 0
        self.max_disp = int(cfg["max_disp"])
        self.valid_iters = valid_iters
        self.device = torch.device(device)
        model = Model(OmegaConf.create(cfg))
        model.load_state_dict(load_foundationstereo_checkpoint(checkpoint))
        model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad = False
        # The last init-disparity Conv3d over the full cost volume needs an im2col buffer larger than
        # GPU memory at high resolution in contiguous layout; channels_last_3d selects a memory-
        # efficient kernel. Only fp16 rounding differs.
        tail = model.classifier[-1]
        tail.to(memory_format=torch.channels_last_3d)
        tail.register_forward_pre_hook(
            lambda _module, inputs: (inputs[0].to(memory_format=torch.channels_last_3d),)
        )
        self.model = model

    @torch.no_grad()
    def _predict_at(self, left_rgb, right_rgb, scale=1.0):
        """Disparity at `scale` (images downscaled, disparity resized back and divided by scale)."""
        H, W = left_rgb.shape[:2]
        if scale != 1.0:
            from PIL import Image
            left_rgb = np.asarray(Image.fromarray(left_rgb).resize((int(W * scale), int(H * scale)), Image.BILINEAR))
            right_rgb = np.asarray(Image.fromarray(right_rgb).resize((int(W * scale), int(H * scale)), Image.BILINEAR))
        h, w = left_rgb.shape[:2]
        img0 = torch.tensor(left_rgb, device=self.device).float()[None].permute(0, 3, 1, 2)
        img1 = torch.tensor(right_rgb, device=self.device).float()[None].permute(0, 3, 1, 2)
        padder = self.padder_cls(img0.shape, divis_by=32, force_square=False)
        img0, img1 = padder.pad(img0, img1)
        with torch.autocast("cuda", enabled=self.device.type == "cuda"):
            disp = self.model.forward(img0, img1, iters=self.valid_iters, test_mode=True)
        disp = padder.unpad(disp.float()).data.cpu().numpy().reshape(h, w).astype(np.float32)
        if scale != 1.0:
            from PIL import Image
            disp = np.asarray(Image.fromarray(disp).resize((W, H), Image.BILINEAR)) / scale
        return disp

    def predict_disparity_adaptive(self, left_rgb, right_rgb, scale=0.5, trigger_frac=0.01):
        """Full-resolution disparity (HxWx3 uint8 RGB in, HxW float32 px out); if the refinement
        diverged past the search range on more than `trigger_frac` of pixels, re-run at `scale`,
        where the disparities fall back into range."""
        disp = self._predict_at(left_rgb, right_rgb, scale=1.0)
        finite = np.isfinite(disp)
        frac_over = float((disp[finite] > self.max_disp).mean()) if finite.any() else 0.0
        if frac_over > trigger_frac:
            disp = self._predict_at(left_rgb, right_rgb, scale=scale)
        return disp
