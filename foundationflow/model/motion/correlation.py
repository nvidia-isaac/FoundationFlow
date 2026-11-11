# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Local correlation lookup around the current match.

The CUDA kernel in ``correlation_cuda/`` is used when it is built. Otherwise a
pure-PyTorch implementation with identical output runs instead. It is slower,
but needs no compilation.
"""

import math
import warnings

import torch
import torch.nn.functional as F

try:
    import foundationflow_correlation
except Exception as _error:  # noqa: BLE001 - any build or ABI problem falls back
    foundationflow_correlation = None
    _IMPORT_ERROR = f"{type(_error).__name__}: {_error}"
else:
    _IMPORT_ERROR = None

_WARNED = False


class _CorrelationLookup(torch.autograd.Function):
    """All pyramid levels of one lookup in a single kernel call."""

    @staticmethod
    def forward(ctx, radius, coords, fmap1, *fmap2):
        return foundationflow_correlation.forward(fmap1, list(fmap2), coords, radius)


def _torch_lookup(fmap1, fmap2_levels, coords, radius):
    """Reference lookup: bilinear samples of frame 2 dotted with frame 1.

    Bilinearly sampling the all-pairs correlation volume equals correlating
    frame 1 with bilinearly sampled frame-2 features, so the volume is never
    built. Taps are ordered ``(dx + r) * (2r + 1) + (dy + r)``, as in the kernel.
    """

    batch, height, width, channels = fmap1.shape
    feature1 = fmap1.permute(0, 3, 1, 2)
    scale = 1.0 / math.sqrt(channels)
    outputs = []
    for level, fmap2 in enumerate(fmap2_levels):
        feature2 = fmap2.permute(0, 3, 1, 2)
        height2, width2 = feature2.shape[-2:]
        points = coords / 2**level
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                x = points[..., 0] + dx
                y = points[..., 1] + dy
                grid = torch.stack(
                    (2 * x / (width2 - 1) - 1, 2 * y / (height2 - 1) - 1), dim=-1
                )
                sampled = F.grid_sample(feature2, grid, align_corners=True)
                outputs.append((feature1 * sampled).sum(dim=1) * scale)
    return torch.stack(outputs, dim=1)


class CorrBlock:
    """Correlation lookup that never builds the all-pairs volume.

    Returns ``(B, num_levels * (2r+1)^2, H, W)``: per level, the correlation of each
    frame-1 feature with frame 2 around ``coords / 2^level``, sampled bilinearly
    with zeros outside the image and scaled by ``1/sqrt(C)``.
    """

    def __init__(self, fmap1, fmap2, num_levels=2, radius=4):
        self.radius = radius
        self.fmap1 = fmap1.permute(0, 2, 3, 1).contiguous()
        self.fmap2 = [fmap2.permute(0, 2, 3, 1).contiguous()]
        for _ in range(num_levels - 1):
            fmap2 = F.avg_pool2d(fmap2, 2, stride=2)
            self.fmap2.append(fmap2.permute(0, 2, 3, 1).contiguous())

    def __call__(self, coords):
        coords = coords.float().contiguous()
        if foundationflow_correlation is not None and coords.is_cuda:
            return _CorrelationLookup.apply(self.radius, coords, self.fmap1, *self.fmap2)
        global _WARNED
        if not _WARNED:
            reason = _IMPORT_ERROR or "inputs are on the CPU"
            warnings.warn(
                f"Using the PyTorch correlation fallback ({reason}). Build "
                "foundationflow/model/motion/correlation_cuda for full speed.",
                stacklevel=2,
            )
            _WARNED = True
        return _torch_lookup(self.fmap1, self.fmap2, coords, self.radius)
