# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""Frozen DINOv3 feature extractor.

The weights are Meta's LVD-1689M backbones, covered by the DINOv3 License (see
``LICENSE.md`` beside this file). Released FoundationFlow checkpoints include them unmodified; a
model built without a checkpoint reads Meta's file from ``checkpoints/dinov3/`` or
``$DINOV3_CKPT_ROOT``.
"""
import os
from pathlib import Path

import torch
import torch.nn as nn

from .vit import ARCHS, DinoVisionTransformer

# Meta's released filename. The trailing hash is upstream's and identifies the weights.
CHECKPOINTS = {
    "vitl16": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}

_DEFAULT_ROOT = Path(__file__).resolve().parents[4] / "checkpoints" / "dinov3"


def _resolve(size: str, ckpt) -> Path:
    if ckpt is not None:
        return Path(ckpt)
    root = Path(os.environ.get("DINOV3_CKPT_ROOT", _DEFAULT_ROOT))
    return root / CHECKPOINTS[size]


class DINOv3Features(nn.Module):
    """Frozen DINOv3 returning selected intermediate feature maps."""

    def __init__(self, vit: DinoVisionTransformer, output_layers):
        super().__init__()
        self.vit = vit.eval()
        for p in self.vit.parameters():
            p.requires_grad = False

        self.output_layers = list(output_layers)
        self.embed_dim = vit.embed_dim
        self.patch_size = vit.patch_size

    def train(self, mode: bool = True):
        # Stay in eval regardless of what the parent module does.
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        return [f.float() for f in self.vit(x, self.output_layers)]


def load_dinov3(
    size: str = "vitl16",
    output_layers=(4, 11, 17, 23),
    ckpt=None,
) -> DINOv3Features:
    if size not in ARCHS:
        raise ValueError(f"unknown DINOv3 size {size!r}; available: {sorted(ARCHS)}")
    embed_dim, depth, num_heads = ARCHS[size]

    # Validate before the 1.2 GB checkpoint read, so a config typo fails instantly.
    bad = [i for i in output_layers if not 0 <= i < depth]
    if bad:
        raise ValueError(
            f"output_layers {bad} out of range for the {depth}-block {size} backbone"
        )

    vit = DinoVisionTransformer(embed_dim=embed_dim, depth=depth, num_heads=num_heads)
    if ckpt is False:
        # The caller loads the weights, e.g. from a FoundationFlow checkpoint that includes them.
        return DINOv3Features(vit, output_layers)

    path = _resolve(size, ckpt)
    if not path.is_file():
        raise FileNotFoundError(
            f"DINOv3 {size} weights not found at {path}. Download from "
            "https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/ "
            f"and place as {CHECKPOINTS[size]}, or set $DINOV3_CKPT_ROOT."
        )
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    # strict: the vendored module is only trustworthy if every upstream key lands somewhere.
    vit.load_state_dict(sd, strict=True)

    return DINOv3Features(vit, output_layers)
