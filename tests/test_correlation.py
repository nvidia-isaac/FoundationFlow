# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""The PyTorch correlation fallback must match the CUDA kernel."""

import pytest
import torch

from foundationflow.model.motion import correlation


@pytest.mark.skipif(
    correlation.foundationflow_correlation is None or not torch.cuda.is_available(),
    reason="needs the compiled CUDA correlation kernel",
)
@pytest.mark.parametrize("radius", [1, 4])
def test_fallback_matches_kernel(radius):
    generator = torch.Generator(device="cuda").manual_seed(radius)
    fmap1 = torch.randn(2, 32, 23, 41, device="cuda", generator=generator)
    fmap2 = torch.randn(2, 32, 23, 41, device="cuda", generator=generator)
    y, x = torch.meshgrid(
        torch.arange(23.0, device="cuda"), torch.arange(41.0, device="cuda"), indexing="ij"
    )
    coords = torch.stack((x, y), dim=-1).expand(2, -1, -1, -1)
    coords = coords + 6 * torch.randn(2, 23, 41, 2, device="cuda", generator=generator)
    block = correlation.CorrBlock(fmap1, fmap2, num_levels=2, radius=radius)
    kernel = block(coords)
    fallback = correlation._torch_lookup(block.fmap1, block.fmap2, coords.contiguous(), radius)
    assert kernel.shape == fallback.shape == (2, 2 * (2 * radius + 1) ** 2, 23, 41)
    assert ((kernel - fallback).abs().max() / kernel.abs().max()).item() < 1e-4


def test_fallback_runs_on_cpu():
    fmap = torch.randn(1, 8, 12, 16)
    y, x = torch.meshgrid(torch.arange(12.0), torch.arange(16.0), indexing="ij")
    coords = torch.stack((x, y), dim=-1)[None]
    with pytest.warns(UserWarning):
        correlation._WARNED = False
        output = correlation.CorrBlock(fmap, fmap, num_levels=2, radius=1)(coords)
    assert output.shape == (1, 18, 12, 16)
    assert torch.isfinite(output).all()
