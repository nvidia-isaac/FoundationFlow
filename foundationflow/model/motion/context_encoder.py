# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""DPT-style context pyramid from frame-1 DINOv3 features.

Returns a coarse-to-fine list of four maps at strides 16, 8, 4, and 2, each with
``hidden_dim + context_dim`` channels, which the decoder splits into the initial
recurrent state and the context input. Every DINOv3 feature comes out at
stride 16, so the pyramid is built here. Shallow layers keep local detail and
feed the fine levels, and deep layers feed the coarse ones:

    layer 23 -> 1/16     layer 17 -> 1/8     layer 11 -> 1/4     layer 4 -> 1/2

A top-down pass then fuses coarse context into each finer level.
"""
import torch.nn as nn
import torch.nn.functional as F


def _conv3(in_ch, out_ch):
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)


class DINOv3ContextEncoder(nn.Module):
    """Args:
        feature_layers: DINOv3 layers to read, **deepest first** — index i feeds output scale i
            (1/16, 1/8, 1/4, 1/2). Must be ordered deep->shallow.
        embed_dim: DINOv3 token width (1024 for ViT-L).
        output_dim: hidden_dim + context_dim.
        inner_dim: decoder working width. Deliberately modest — this decoder reshapes DINOv3's
            semantics, it does not learn them, so capacity here is the least valuable place to spend.
    """

    def __init__(self, feature_layers=(23, 17, 11, 4), embed_dim=1024, output_dim=1024, inner_dim=256):
        super().__init__()
        if len(feature_layers) != 4:
            raise ValueError(
                f"the 4-scale head needs 4 DINOv3 features, got {len(feature_layers)}"
            )
        self.feature_layers = tuple(feature_layers)
        self.inner_dim = inner_dim

        # Project each intermediate feature to the decoder width.
        self.reduce = nn.ModuleList(
            [nn.Conv2d(embed_dim, inner_dim, 1) for _ in feature_layers]
        )

        # Resample feature i from stride 16 to its target scale, then refine.
        # Scale 0 stays at 1/16, so it needs no resampling conv.
        self.resample = nn.ModuleList([nn.Identity()] + [_conv3(inner_dim, inner_dim) for _ in range(3)])

        # Top-down fusion combines the coarser level with this level's feature.
        self.fuse = nn.ModuleList([nn.Identity()] + [_conv3(inner_dim, inner_dim) for _ in range(3)])

        self.out = nn.ModuleList(
            [nn.Conv2d(inner_dim, output_dim, 1) for _ in feature_layers]
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, features_by_layer):
        """Build motion context from frame-one DINOv3 intermediate features.

        Returns [f_1/16, f_1/8, f_1/4, f_1/2], each (B, output_dim, h, w).
        """
        missing = [
            layer for layer in self.feature_layers if layer not in features_by_layer
        ]
        if missing:
            raise KeyError(
                "context encoder needs DINOv3 layers "
                f"{missing}; DINOv3 provided {sorted(features_by_layer)}"
            )

        base = features_by_layer[self.feature_layers[0]]
        h16, w16 = base.shape[-2:]

        outputs, prev = [], None
        for i, layer in enumerate(self.feature_layers):
            th, tw = h16 * 2**i, w16 * 2**i

            x = self.reduce[i](features_by_layer[layer])
            if i > 0:
                x = self.relu(self.resample[i](F.interpolate(
                    x, size=(th, tw), mode="bilinear", align_corners=True)))
                prev_up = F.interpolate(prev, size=(th, tw), mode="bilinear", align_corners=True)
                x = self.relu(self.fuse[i](x + prev_up))

            prev = x
            outputs.append(self.out[i](x))

        return outputs
