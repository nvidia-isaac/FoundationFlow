# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""Optional, cached ``torch.compile``.

Compiling merges many small GPU kernels into fewer, larger ones. Each new input size is compiled
on its first call, which takes a few seconds, so this pays off when many calls share a few sizes.
"""
import functools

import torch
import torch._dynamo


@functools.cache
def _compile(target):
    # Static shapes give faster kernels but one compiled graph per input size. Raise PyTorch's
    # limit on graphs per function so that new sizes don't silently fall back to uncompiled code.
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    return torch.compile(target, dynamic=False)


def compiled(target, enabled=True):
    """Return ``target`` (a function or module) compiled when ``enabled``, else unchanged.

    Each target is compiled once and shared by every caller; the original module is left in place.
    """
    return _compile(target) if enabled else target
