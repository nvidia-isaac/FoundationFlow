# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""Model construction and checkpoint loading."""

from __future__ import annotations

import copy
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml

from .backbone import FoundationFlowBackbone
from .foundationflow import FoundationFlowModel
from .motion.direct_head import FoundationFlowMotionHead

CHECKPOINT_FORMAT = "foundationflow.model.v1"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "foundationflow.yaml"


def load_config(config: str | os.PathLike | Mapping[str, Any] | None = None) -> dict:
    """Return a model config from a YAML path, a mapping, or the packaged default."""

    if config is None:
        config = DEFAULT_CONFIG
    if isinstance(config, Mapping):
        return copy.deepcopy(dict(config))
    with open(config) as stream:
        return yaml.safe_load(stream)


def build_foundationflow_model(config: Mapping[str, Any]) -> FoundationFlowModel:
    """Build the model and load the frozen DINOv3 backbone weights."""

    backbone = FoundationFlowBackbone(config)
    motion_head = FoundationFlowMotionHead(config, dinov3_embed_dim=backbone.dinov3.embed_dim)
    return FoundationFlowModel(backbone, motion_head)


def file_sha256(path: str | os.PathLike, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_foundationflow_model(
    checkpoint: str | os.PathLike,
    *,
    config: str | os.PathLike | Mapping[str, Any] | None = None,
    device: torch.device | str = "cuda",
    precision: str | None = None,
    compile: bool | None = None,
) -> tuple[FoundationFlowModel, dict]:
    """Load a released checkpoint and return ``(model.eval(), config)``.

    The checkpoint carries its own config and every weight, including the frozen
    DINOv3 backbone. An explicit ``config`` overrides the config, for example to
    switch off the camera-motion fusion. ``precision`` and ``compile``, when given,
    override ``inference_precision`` and ``inference_compile``.
    """

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{checkpoint} is not a {CHECKPOINT_FORMAT} checkpoint")
    resolved = load_config(config if config is not None else payload["config"])
    if precision is not None:
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"precision must be 'fp32' or 'bf16', got {precision!r}")
        resolved["inference_precision"] = precision
    if compile is not None:
        resolved["inference_compile"] = bool(compile)
    # The DINOv3 weights come from the checkpoint, not from Meta's file.
    model = build_foundationflow_model({**resolved, "dinov3_ckpt": False})
    missing, unexpected = model.load_state_dict(payload["state"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint does not match the model: {len(missing)} missing {missing[:4]}, "
            f"{len(unexpected)} unexpected {unexpected[:4]}"
        )
    return model.to(device).eval(), resolved


__all__ = [
    "CHECKPOINT_FORMAT",
    "build_foundationflow_model",
    "file_sha256",
    "load_config",
    "load_foundationflow_model",
]
