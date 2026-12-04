# Adapted from RAFT-3D (https://github.com/princeton-vl/RAFT-3D) as modified in MS-RAFT-3D
# (https://github.com/cv-stuttgart/MS-RAFT-3D). See THIRD_PARTY_NOTICES.md.
# Copyright (c) 2020, Princeton Vision & Learning Lab. BSD 3-Clause License.
# Copyright (c) 2025 Jakob Schmid. BSD 3-Clause License.
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Modifications are licensed under the NVIDIA License (non-commercial), see LICENSE.

"""Convolutional GRU of the recurrent decoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGRU(nn.Module):
    def __init__(self, hidden_dim=128, input_dim=192+128, dilation=4):
        super(ConvGRU, self).__init__()
        self.hidden_dim = hidden_dim
        self.convz1 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        self.convz2 = nn.Conv2d(hidden_dim, hidden_dim, 3, dilation=dilation, padding=dilation)

        self.convr1 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        self.convr2 = nn.Conv2d(hidden_dim, hidden_dim, 3, dilation=dilation, padding=dilation)

        self.convq1 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        self.convq2 = nn.Conv2d(hidden_dim, hidden_dim, 3, dilation=dilation, padding=dilation)

    def forward(self, h, *inputs):
        x = inputs[0]
        for inp in inputs[1:]:
            x = x + inp
        hd = self.hidden_dim
        # z and r read the same h, so each dilation runs as one convolution with both gates' filters.
        zr = (
            F.conv2d(h, torch.cat((self.convz1.weight, self.convr1.weight)),
                     torch.cat((self.convz1.bias, self.convr1.bias)), padding=1)
            + F.conv2d(h, torch.cat((self.convz2.weight, self.convr2.weight)),
                       torch.cat((self.convz2.bias, self.convr2.bias)),
                       padding=self.convz2.padding, dilation=self.convz2.dilation)
            + x[:, :2 * hd]
        )
        z, r = torch.sigmoid(zr).split(hd, dim=1)
        rh = r * h
        q = torch.tanh(self.convq1(rh) + self.convq2(rh) + x[:, 2 * hd:])
        return torch.lerp(h, q, z)
