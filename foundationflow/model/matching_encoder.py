# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Matching pyramid: DINOv3 features combined with a shallow CNN.

Returns a coarse-to-fine list of ``(fmap1, fmap2)`` at strides 16, 8, 4, and 2
with channels [160, 128, 96, 64]. The DINOv3 stream reads layers 17 (strides 16
and 8) and 11 (strides 4 and 2). The CNN keeps the sub-patch detail that DINOv3
lacks, so its share of the channels grows as the resolution rises:

    stride    16     8     4     2
    image     32    48    64    56
    dinov3   128    80    32     8
"""
import torch
import torch.nn.functional as F
from torch import nn

# FeatureEncoderCCMR's 4-scale output widths, coarse->fine. The correlation blocks and
# `update_block.correlation_encoder` is built against these, so they are fixed.
FNET_CHANNELS = (160, 128, 96, 64)


def _conv(in_ch, out_ch, k=3, stride=1):
    return nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, stride=stride)


class MotionLocalEncoder(nn.Module):
    """Small CNN on the raw image, giving the high-frequency detail DINOv3 discarded at stride 16.

    The stride-16 patch embedding throws away within-patch detail at layer 0 and 24 layers of global
    attention do not put it back, so this information can only come from the pixels. Every ViT
    feature upsampler in the literature (FeatUp, JAFAR, LoftUp, UPLiFT) is image-guided for the same
    reason.
    """

    def __init__(self, channels=(32, 48, 64, 96)):
        super().__init__()
        c2, c4, c8, c16 = channels
        self.channels = channels
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv(3, c2, k=7, stride=2)    # -> 1/2
        self.conv4 = _conv(c2, c4, stride=2)        # -> 1/4
        self.conv8 = _conv(c4, c8, stride=2)        # -> 1/8
        self.conv16 = _conv(c8, c16, stride=2)      # -> 1/16

    def forward(self, x):
        """Returns [f_1/16, f_1/8, f_1/4, f_1/2] — coarse->fine, matching the head's scale order."""
        f2 = self.relu(self.conv2(x))
        f4 = self.relu(self.conv4(f2))
        f8 = self.relu(self.conv8(f4))
        f16 = self.relu(self.conv16(f8))
        return [f16, f8, f4, f2]


class FoundationFlowMatchingEncoder(nn.Module):
    """Image-guided refinement of DINOv3 features into matching features.

    Args:
        feature_layers: DINOv3 layers to read, deepest first. Two intermediate features are
            spread over four scales: the deeper one feeds 1/16 and 1/8, while the shallower one feeds
            1/4 and 1/2.
        dino_ch: per-scale DINOv3 channel budget, coarse->fine. Zero disables DINOv3 at that scale.
    """

    def __init__(
        self,
        feature_layers=(17, 11),
        embed_dim=1024,
        inner_dim=256,
        stem_channels=(32, 48, 64, 96),
        image_ch=(32, 48, 64, 56),
        dino_ch=(128, 80, 32, 8),
    ):
        super().__init__()
        if len(feature_layers) != 2:
            raise ValueError(
                f"expected 2 DINOv3 feature layers, got {len(feature_layers)}"
            )
        for name, seq in (("image_ch", image_ch), ("dino_ch", dino_ch)):
            if len(seq) != 4:
                raise ValueError(f"{name} must have 4 entries (one per scale), got {len(seq)}")
        for i, (im, dn, total) in enumerate(zip(image_ch, dino_ch, FNET_CHANNELS)):
            if im + dn != total:
                raise ValueError(
                    f"scale {i}: image_ch {im} + dino_ch {dn} = {im + dn}, expected {total}"
                )

        self.feature_layers = tuple(feature_layers)
        # Deep feature -> coarse scales, shallow feature -> fine scales.
        self.scale_feature_layer = (
            feature_layers[0],
            feature_layers[0],
            feature_layers[1],
            feature_layers[1],
        )
        self.dino_ch = tuple(dino_ch)

        self.local_encoder = MotionLocalEncoder(stem_channels)
        self.output_channels = FNET_CHANNELS
        stem_out = (stem_channels[3], stem_channels[2], stem_channels[1], stem_channels[0])  # coarse->fine

        self.reduce = nn.ModuleDict(
            {
                str(layer): nn.Conv2d(embed_dim, inner_dim, 1)
                for layer in set(feature_layers)
            }
        )
        self.img_proj = nn.ModuleList([_conv(stem_out[i], image_ch[i]) for i in range(4)])
        self.dino_proj = nn.ModuleList([
            _conv(inner_dim, dino_ch[i]) if dino_ch[i] > 0 else None for i in range(4)
        ])
        self.refine = nn.ModuleList([_conv(FNET_CHANNELS[i], FNET_CHANNELS[i]) for i in range(4)])
        self.relu = nn.ReLU(inplace=True)

    def _one_frame(self, image, features_by_layer):
        pyramid = self.local_encoder(image)
        reduced = {
            layer: self.reduce[str(layer)](features_by_layer[layer])
            for layer in self.feature_layers
        }

        out = []
        for i in range(4):
            img = self.relu(self.img_proj[i](pyramid[i]))
            if self.dino_ch[i] > 0:
                th, tw = img.shape[-2:]
                dino = F.interpolate(
                    reduced[self.scale_feature_layer[i]],
                    size=(th, tw),
                    mode="bilinear",
                    align_corners=True,
                )
                img = torch.cat([img, self.relu(self.dino_proj[i](dino))], dim=1)
            out.append(self.refine[i](img))
        return out

    def forward(self, images, features_by_layer):
        """Build pairwise matching features from RGB and DINOv3 features.

        Returns [(fmap1, fmap2)] coarse->fine, channels FNET_CHANNELS.
        """
        image1, image2 = images
        missing = [
            layer for layer in self.feature_layers if layer not in features_by_layer
        ]
        if missing:
            raise KeyError(
                "matching encoder needs DINOv3 layers "
                f"{missing}; DINOv3 provided {sorted(features_by_layer)}"
            )

        f1 = self._one_frame(
            image1,
            {
                layer: features_by_layer[layer][0]
                for layer in self.feature_layers
            },
        )
        f2 = self._one_frame(
            image2,
            {
                layer: features_by_layer[layer][1]
                for layer in self.feature_layers
            },
        )
        return list(zip(f1, f2))


__all__ = [
    "FNET_CHANNELS",
    "FoundationFlowMatchingEncoder",
    "MotionLocalEncoder",
]
