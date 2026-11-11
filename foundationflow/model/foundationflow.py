# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Top-level FoundationFlow scene-flow model."""

from __future__ import annotations

import torch
from torch import nn

from .backbone import FoundationFlowBackbone


class FoundationFlowModel(nn.Module):
    """Frozen DINOv3 backbone, matching pyramid, and direct recurrent decoder."""

    # The DINOv3 weights ship separately under their own license, so released
    # FoundationFlow checkpoints never contain them.
    frozen_state_prefixes = ("backbone.dinov3.",)

    def __init__(self, backbone: FoundationFlowBackbone, motion_head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.motion_head = motion_head

    def forward(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        depth1: torch.Tensor,
        depth2: torch.Tensor,
        intrinsics: torch.Tensor,
        iters,
        camera_motion_fusion: bool | None = None,
    ):
        """Predict dense scene flow ``(du, dv, d(1/Z))`` from an RGB-D image pair.

        ``camera_motion_fusion`` overrides the config: ``None`` follows it.
        """

        features = self.backbone.forward_pair(image1, image2)
        return self.motion_head(
            image1,
            image2,
            depth1,
            depth2,
            intrinsics,
            iters,
            features=features,
            camera_motion_fusion=camera_motion_fusion,
        )


__all__ = ["FoundationFlowModel"]
