# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Shared FoundationFlow feature backbone."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .backbones.dinov3 import load_dinov3

from .matching_encoder import FoundationFlowMatchingEncoder


@dataclass(frozen=True, slots=True)
class FoundationFlowFeatures:
    """Foundation and matching features produced by one shared backbone pass."""

    backbone_features: dict[int, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]
    matching_pyramid: tuple[
        torch.Tensor | tuple[torch.Tensor, torch.Tensor], ...
    ]


class FoundationFlowBackbone(nn.Module):
    """Frozen DINOv3 encoder and the trained matching pyramid."""

    frozen_state_prefixes = ("dinov3.",)

    def __init__(self, config: dict) -> None:
        super().__init__()
        context_feature_layers = tuple(config["context_feature_layers"])
        matching_feature_layers = tuple(config["matching_feature_layers"])
        required_feature_layers = tuple(
            sorted(set(context_feature_layers) | set(matching_feature_layers))
        )
        self.context_feature_layers = context_feature_layers
        self.matching_feature_layers = matching_feature_layers
        self.required_feature_layers = required_feature_layers
        self.dinov3 = load_dinov3(
            config["dinov3_size"],
            output_layers=required_feature_layers,
            ckpt=config["dinov3_ckpt"],
        )
        self.matching_encoder = FoundationFlowMatchingEncoder(
            feature_layers=matching_feature_layers,
            embed_dim=self.dinov3.embed_dim,
            inner_dim=config["decoder_dim"],
        )
        self.matching_feature_channels = self.matching_encoder.output_channels

    def _encode_dinov3(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError(
                "images must have shape (batch,time,3,height,width), "
                f"got {tuple(images.shape)}"
            )
        batch, time, channels, height, width = images.shape
        features = self.dinov3(images.reshape(batch * time, channels, height, width))
        return {
            layer: feature.reshape(batch, time, *feature.shape[1:])
            for layer, feature in zip(self.required_feature_layers, features, strict=True)
        }

    def forward_pair(
        self, image1: torch.Tensor, image2: torch.Tensor
    ) -> FoundationFlowFeatures:
        sequence_features = self._encode_dinov3(
            torch.stack((image1, image2), dim=1)
        )
        dinov3_features = {
            layer: (feature[:, 0], feature[:, 1])
            for layer, feature in sequence_features.items()
        }
        matching_pyramid = self.matching_encoder(
            (image1, image2), dinov3_features
        )
        return FoundationFlowFeatures(
            backbone_features=dinov3_features,
            matching_pyramid=tuple(matching_pyramid),
        )

    def forward(
        self, image1: torch.Tensor, image2: torch.Tensor
    ) -> FoundationFlowFeatures:
        return self.forward_pair(image1, image2)


__all__ = ["FoundationFlowBackbone", "FoundationFlowFeatures"]
