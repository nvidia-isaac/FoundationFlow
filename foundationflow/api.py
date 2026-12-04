# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""High-level inference API.

Example::

    from foundationflow import FoundationFlow

    model = FoundationFlow.from_pretrained("checkpoints/foundationflow/foundationflow_v1.pth")
    result = model.predict(rgb1, rgb2, depth1, depth2, K)  # depth in meters, K is 3x3
    result.flow2d                  # (H, W, 2) optical flow in pixels
    result.flow3d                  # (H, W, 3) metric 3D motion in the frame-1 camera
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .model import load_foundationflow_model
from .utils.image_ops import prepare_images_and_depths

# Model depth units per meter for indoor, tabletop, and room-scale scenes. This
# is the scale used for ADT-Flow, Dynamic Replica, Panoptic Studio, and
# DROID-Flow in the paper. See README.md for the driving and animation scales.
DEFAULT_DEPTH_SCALE = 2.0

# Bounds the frame-2 depth of a pixel to at most this factor of its frame-1 depth.
MAX_DEPTH_RATIO = 10.0


@dataclass
class SceneFlow:
    """Scene flow from frame 1 to frame 2, at every pixel of frame 1.

    Attributes:
        flow2d: ``(B, H, W, 2)`` optical flow ``(du, dv)`` in pixels.
        inverse_depth_change: ``(B, H, W)`` change of inverse depth, in 1/meter.
        flow3d: ``(B, H, W, 3)`` 3D motion in meters, in the frame-1 camera frame.
        depth2: ``(B, H, W)`` predicted frame-2 depth of each frame-1 pixel, in meters.
    """

    flow2d: torch.Tensor
    inverse_depth_change: torch.Tensor
    flow3d: torch.Tensor
    depth2: torch.Tensor

    def numpy(self) -> "SceneFlow":
        """Return a copy with ``numpy`` arrays, dropping a batch of one."""

        def convert(value):
            value = value.detach().float().cpu().numpy()
            return value[0] if value.shape[0] == 1 else value

        return SceneFlow(*(convert(value) for value in vars(self).values()))


def backproject_projective_flow(
    flow: torch.Tensor, depth1: torch.Tensor, intrinsics: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(du, dv, d(1/Z))`` into 3D flow and frame-2 inverse depth.

    ``depth1`` is ``(B, H, W)`` and ``intrinsics`` is ``(B, 4)`` as
    ``(fx, fy, cx, cy)``. The output is in the units of ``depth1``.
    """

    _, height, width = depth1.shape
    fx, fy, cx, cy = intrinsics[:, None, None].unbind(dim=-1)
    y0, x0 = torch.meshgrid(
        torch.arange(height, device=depth1.device, dtype=depth1.dtype),
        torch.arange(width, device=depth1.device, dtype=depth1.dtype),
        indexing="ij",
    )
    x0, y0 = x0[None], y0[None]
    x1, y1 = x0 + flow[..., 0], y0 + flow[..., 1]

    inverse_depth1 = depth1.reciprocal()
    inverse_depth2 = (inverse_depth1 + flow[..., 2]).clamp(min=inverse_depth1 / MAX_DEPTH_RATIO)
    depth2 = inverse_depth2.reciprocal()
    xyz0 = torch.stack((depth1 * (x0 - cx) / fx, depth1 * (y0 - cy) / fy, depth1), dim=-1)
    xyz1 = torch.stack((depth2 * (x1 - cx) / fx, depth2 * (y1 - cy) / fy, depth2), dim=-1)
    return xyz1 - xyz0, inverse_depth2


def _as_image_batch(image, device) -> torch.Tensor:
    """RGB ``(H, W, 3)`` or ``(B, 3, H, W)`` in [0, 255] -> BGR float ``(B, 3, H, W)``."""

    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"expected an (H, W, 3) RGB array, got {image.shape}")
        image = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
    elif image.ndim == 3:
        image = image[None]
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError(f"expected (B, 3, H, W) RGB images, got {tuple(image.shape)}")
    return image.to(device=device, dtype=torch.float32).flip(1)


def _as_depth_batch(depth, device) -> torch.Tensor:
    if isinstance(depth, np.ndarray):
        depth = torch.from_numpy(np.ascontiguousarray(depth))
    if depth.ndim == 2:
        depth = depth[None]
    if depth.ndim != 3:
        raise ValueError(f"expected (H, W) or (B, H, W) depth, got {tuple(depth.shape)}")
    return depth.to(device=device, dtype=torch.float32)


def _as_intrinsics_batch(intrinsics, batch, device) -> torch.Tensor:
    intrinsics = torch.as_tensor(np.asarray(intrinsics) if not torch.is_tensor(intrinsics) else intrinsics)
    intrinsics = intrinsics.to(device=device, dtype=torch.float32)
    if intrinsics.shape[-2:] == (3, 3):
        intrinsics = torch.stack(
            (intrinsics[..., 0, 0], intrinsics[..., 1, 1], intrinsics[..., 0, 2], intrinsics[..., 1, 2]),
            dim=-1,
        )
    if intrinsics.shape[-1] != 4:
        raise ValueError("intrinsics must be a 3x3 matrix or (fx, fy, cx, cy)")
    return intrinsics.reshape(-1, 4).expand(batch, 4)


def _has_native_bf16(device: torch.device) -> bool:
    """Whether ``device`` is a GPU with bf16 tensor cores (Ampere or newer)."""

    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


class FoundationFlow:
    """Dense scene flow from two RGB-D frames that share camera intrinsics."""

    def __init__(self, model: torch.nn.Module, config: Mapping[str, Any], device: torch.device):
        self.model = model
        self.config = dict(config)
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | os.PathLike,
        *,
        device: str | torch.device | None = None,
        config: str | os.PathLike | Mapping[str, Any] | None = None,
        precision: str = "bf16",
        compile: bool | None = None,
    ) -> "FoundationFlow":
        """Load a released checkpoint.

        Args:
            checkpoint: path to a FoundationFlow checkpoint.
            device: defaults to CUDA when available.
            config: optional model config overriding the one stored in the checkpoint.
            precision: ``"bf16"`` (default) or ``"fp32"``. bf16 runs the network
                modules in bfloat16, which is faster and moves the metrics by under 1%
                (README.md). It falls back to fp32 on GPUs without native bf16 and on
                CPU. The paper numbers are fp32.
            compile: run the update block and the rigid fit through ``torch.compile``.
                Each new input size first compiles for several seconds, so this pays
                off when many pairs share a few sizes.
        """

        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if precision == "bf16" and not _has_native_bf16(device):
            precision = "fp32"
        model, resolved = load_foundationflow_model(
            checkpoint, config=config, device=device, precision=precision, compile=compile
        )
        return cls(model, resolved, device)

    @torch.inference_mode()
    def predict(
        self,
        image1,
        image2,
        depth1,
        depth2,
        intrinsics,
        *,
        depth_scale: float = DEFAULT_DEPTH_SCALE,
        camera_motion_fusion: bool | None = None,
    ) -> SceneFlow:
        """Estimate scene flow from frame 1 to frame 2.

        Args:
            image1, image2: RGB images in [0, 255], as ``(H, W, 3)`` arrays or
                ``(B, 3, H, W)`` tensors.
            depth1, depth2: depth in meters, ``(H, W)`` or ``(B, H, W)``. Zero,
                negative, or non-finite values mark missing depth.
            intrinsics: a 3x3 camera matrix or ``(fx, fy, cx, cy)``, shared by both frames.
            depth_scale: model depth units per meter. Scenes whose depth range
                differs a lot from indoor scenes need a different value (README.md).
            camera_motion_fusion: run the training-free camera-motion fusion.
                ``None`` follows the model config, which enables it.

        Returns:
            A batched :class:`SceneFlow` in meters and pixels. Call ``.numpy()``
            for arrays.
        """

        image1 = _as_image_batch(image1, self.device)
        image2 = _as_image_batch(image2, self.device)
        depth1 = _as_depth_batch(depth1, self.device)
        depth2 = _as_depth_batch(depth2, self.device)
        batch, _, height, width = image1.shape
        if image2.shape != image1.shape or depth1.shape != (batch, height, width) or depth2.shape != depth1.shape:
            raise ValueError("images and depths of both frames must share one size")
        intrinsics = _as_intrinsics_batch(intrinsics, batch, self.device)

        image1, image2, model_depth1, model_depth2, _ = prepare_images_and_depths(
            image1, image2, depth1, depth2, depth_scale=depth_scale
        )
        output = self.model(
            image1,
            image2,
            model_depth1,
            model_depth2,
            intrinsics,
            self.config["iterations"],
            camera_motion_fusion=camera_motion_fusion,
        )
        flow = output.flow[:, :height, :width].float()
        flow3d, inverse_depth2 = backproject_projective_flow(
            flow, model_depth1[:, :height, :width], intrinsics
        )
        return SceneFlow(
            flow2d=flow[..., :2],
            inverse_depth_change=flow[..., 2] * depth_scale,
            flow3d=flow3d / depth_scale,
            depth2=inverse_depth2.reciprocal() / depth_scale,
        )


__all__ = ["DEFAULT_DEPTH_SCALE", "FoundationFlow", "SceneFlow", "backproject_projective_flow"]
