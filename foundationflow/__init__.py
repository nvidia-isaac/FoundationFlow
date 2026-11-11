# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""FoundationFlow: Simple, Direct, and Zero-Shot Scene Flow Estimation."""

from .api import DEFAULT_DEPTH_SCALE, FoundationFlow, SceneFlow

__version__ = "1.0.0"

__all__ = ["DEFAULT_DEPTH_SCALE", "FoundationFlow", "SceneFlow", "__version__"]
