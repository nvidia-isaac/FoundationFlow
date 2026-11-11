# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Color coding of optical flow and depth change for visual inspection."""

from __future__ import annotations

import numpy as np


def _color_wheel() -> np.ndarray:
    """Middlebury color wheel (Baker et al., IJCV 2011) as ``(55, 3)`` RGB."""

    segments = [(15, (255, 0, 0), (255, 255, 0)), (6, (255, 255, 0), (0, 255, 0)),
                (4, (0, 255, 0), (0, 255, 255)), (11, (0, 255, 255), (0, 0, 255)),
                (13, (0, 0, 255), (255, 0, 255)), (6, (255, 0, 255), (255, 0, 0))]
    wheel = []
    for count, start, end in segments:
        t = np.arange(count)[:, None] / count
        wheel.append((1 - t) * np.array(start) + t * np.array(end))
    return np.concatenate(wheel)


def flow_to_color(flow: np.ndarray, max_magnitude: float | None = None) -> np.ndarray:
    """Map ``(H, W, 2)`` flow to an RGB ``uint8`` image: hue is direction, saturation magnitude."""

    u, v = flow[..., 0], flow[..., 1]
    magnitude = np.hypot(u, v)
    if max_magnitude is None:
        max_magnitude = max(float(np.percentile(magnitude, 99)), 1e-6)
    radius = np.clip(magnitude / max_magnitude, 0, 1)
    wheel = _color_wheel()
    angle = (np.arctan2(-v, -u) / np.pi + 1) / 2 * (len(wheel) - 1)
    k0 = np.floor(angle).astype(int)
    k1 = (k0 + 1) % len(wheel)
    frac = (angle - k0)[..., None]
    color = (1 - frac) * wheel[k0] + frac * wheel[k1]
    color = 255 - radius[..., None] * (255 - color)
    return color.astype(np.uint8)


def signed_to_color(values: np.ndarray, max_abs: float | None = None) -> np.ndarray:
    """Blue-white-red RGB ``uint8`` map of a signed field (e.g. depth change)."""

    if max_abs is None:
        max_abs = max(float(np.percentile(np.abs(values), 99)), 1e-9)
    t = np.clip(values / max_abs, -1, 1)[..., None]
    blue, white, red = np.array([33, 102, 172]), np.array([247, 247, 247]), np.array([178, 24, 43])
    color = np.where(t < 0, white + (-t) * (blue - white), white + t * (red - white))
    return color.astype(np.uint8)


__all__ = ["flow_to_color", "signed_to_color"]
