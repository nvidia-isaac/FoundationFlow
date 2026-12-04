# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""Recurrent update operator of the direct decoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .recurrent import ConvGRU

# Rigid-prior channels (phi_R in the paper): signed-log flow (2), outside-image
# flag (1), distance beyond the border (2), log rigid-flow residual (2),
# inverse-depth residual (1), and the inlier weight w (1).
RIGID_PRIOR_CHANNELS = 9


def _head(in_dim, mid_dim, out_dim):
    return nn.Sequential(
        nn.Conv2d(in_dim, mid_dim, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid_dim, out_dim, 1),
    )


class DirectFlowUpdateBlock(nn.Module):
    """Regress additive ``(du, dv, d(1/Z))`` updates and convex-upsampling weights."""

    def __init__(self, config, hidden_dim=256, mask_scale=2):
        super().__init__()
        head_dim = int(config["direct_head_dim"])
        gru_in = 3 * hidden_dim
        self.gru = ConvGRU(hidden_dim, dilation=3)

        correlation_size = (config["correlation_radius"] * 2 + 1) ** 2 * config["correlation_levels"]
        # phi_C in the paper.
        self.correlation_encoder = nn.Sequential(
            nn.Conv2d(correlation_size, head_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_dim, head_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_dim, gru_in, 1),
        )
        # phi_M: current uv, inverse-depth change, and depth-consistency residual.
        self.motion_enc = nn.Sequential(
            nn.Conv2d(4, hidden_dim, 7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, gru_in, 1),
        )
        # phi_R: rigid-prior evidence, summed with phi_M.
        self.motion_extra = nn.Sequential(
            nn.Conv2d(RIGID_PRIOR_CHANNELS, hidden_dim, 7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, gru_in, 1),
        )
        self.delta = _head(hidden_dim, head_dim, 3)
        self.mask = _head(hidden_dim, head_dim, mask_scale * mask_scale * 9)

    def forward(self, net, inp, correlation, flow, depth_residual, rigid_prior):
        # The inverse-depth channels are small in raw units, so they are scaled
        # up to remain visible to the GRU.
        motion = torch.cat((flow[..., :2], 10 * flow[..., 2:3], 10 * depth_residual), dim=-1)
        motion = motion.clamp(-50.0, 50.0).permute(0, 3, 1, 2)
        projection = _summed_projection(
            (
                (self.correlation_encoder, correlation),
                (self.motion_enc, motion),
                (self.motion_extra, rigid_prior.permute(0, 3, 1, 2)),
            )
        )
        net = self.gru(net, inp, projection)
        delta = self.delta(net).permute(0, 2, 3, 1)
        return net, self.mask(net), delta


def _summed_projection(encoders):
    """Sum of the encoders' outputs, each ending in a 1x1 convolution to the GRU input.

    The final 1x1 convolutions run as one over the concatenated hidden maps, which avoids
    materializing and adding a full GRU-input map per encoder.
    """

    hidden = torch.cat([encoder[:-1](x) for encoder, x in encoders], dim=1)
    projections = [encoder[-1] for encoder, _ in encoders]
    weight = torch.cat([conv.weight for conv in projections], dim=1)
    bias = torch.stack([conv.bias for conv in projections]).sum(dim=0)
    return F.conv2d(hidden, weight, bias)
