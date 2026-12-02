# Adapted from RAFT-3D (https://github.com/princeton-vl/RAFT-3D) as modified in MS-RAFT-3D
# (https://github.com/cv-stuttgart/MS-RAFT-3D). See THIRD_PARTY_NOTICES.md.
# Copyright (c) 2020, Princeton Vision & Learning Lab. BSD 3-Clause License.
# Copyright (c) 2025 Jakob Schmid. BSD 3-Clause License.
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Modifications are licensed under the NVIDIA License (non-commercial), see LICENSE.

"""Sampling and upsampling helpers for the recurrent decoder."""

import torch
import torch.nn.functional as F


def bilinear_sampler(img, coords, mode="bilinear", mask=False):
    """Wrapper for grid_sample that takes pixel coordinates."""
    H, W = img.shape[-2:]
    xgrid, ygrid = coords.split([1, 1], dim=-1)
    xgrid = 2 * xgrid / (W - 1) - 1
    ygrid = 2 * ygrid / (H - 1) - 1

    grid = torch.cat([xgrid, ygrid], dim=-1)
    img = F.grid_sample(img, grid, align_corners=True)

    if mask:
        mask = (xgrid > -1) & (ygrid > -1) & (xgrid < 1) & (ygrid < 1)
        return img, mask.float()

    return img


def depth_sampler(depths, coords):
    depths_proj, valid = bilinear_sampler(depths[:, None], coords, mask=True)
    return depths_proj.squeeze(dim=1), valid


def cvx_upsample(data, mask, mask_scale=2):
    """Convex upsampling [H/scale, W/scale, C] -> [H, W, C] by a factor of ``mask_scale``."""
    batch, ht, wd, dim = data.shape
    data = data.permute(0, 3, 1, 2)
    mask = mask.view(batch, 1, 9, mask_scale, mask_scale, ht, wd)
    mask = torch.softmax(mask, dim=2)

    up_data = F.unfold(data, [3, 3], padding=1)
    up_data = up_data.view(batch, dim, 9, 1, 1, ht, wd)

    up_data = torch.sum(mask * up_data, dim=2)
    up_data = up_data.permute(0, 4, 2, 5, 3, 1)
    up_data = up_data.reshape(batch, mask_scale * ht, mask_scale * wd, dim)
    return up_data
