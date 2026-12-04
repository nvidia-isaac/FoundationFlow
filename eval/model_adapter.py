# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""Model loading and output decoding shared by every benchmark script.

Every script feeds the network through ``prepare_images_and_depths`` and reads
its output through ``decode_model_output``, so all benchmarks see identical
preprocessing.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from foundationflow.api import backproject_projective_flow
from foundationflow.model import DenseProjectiveFlow, load_foundationflow_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "foundationflow" / "foundationflow_v1.pth"
# Benchmarks live under $FOUNDATIONFLOW_DATA (default: <repo>/data). See eval/README.md.
DATA_ROOT = Path(os.environ.get("FOUNDATIONFLOW_DATA", REPO_ROOT / "data"))


@dataclass(frozen=True)
class ProjectivePrediction:
    """Decoded prediction in the units of the depth given to the model."""

    flow2d: torch.Tensor
    flow3d: torch.Tensor
    inverse_depth2: torch.Tensor


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the checkpoint options every benchmark script accepts."""

    parser.add_argument(
        "--checkpoint", default=str(DEFAULT_CHECKPOINT), help="FoundationFlow checkpoint"
    )
    parser.add_argument(
        "--precision", choices=("fp32", "bf16"), default=None,
        help="inference precision; the paper numbers are fp32 (default: the model config)",
    )
    parser.add_argument(
        "--compile", action="store_true", default=None,
        help="run the update block and the rigid fit through torch.compile",
    )


def load_model_from_args(args: argparse.Namespace, device: str = "cuda"):
    """``(model, config)`` for the options added by ``add_model_arguments``."""

    return load_foundationflow_model(
        args.checkpoint, device=device, precision=args.precision, compile=args.compile
    )


def decode_model_output(
    output: DenseProjectiveFlow, depth1: torch.Tensor, intrinsics: torch.Tensor
) -> ProjectivePrediction:
    """Turn ``(du, dv, d(1/Z))`` into optical flow, 3D flow, and frame-2 inverse depth."""

    flow3d, inverse_depth2 = backproject_projective_flow(output.flow, depth1, intrinsics)
    return ProjectivePrediction(output.flow, flow3d, inverse_depth2)


__all__ = [
    "DATA_ROOT",
    "DEFAULT_CHECKPOINT",
    "ProjectivePrediction",
    "add_model_arguments",
    "decode_model_output",
    "load_model_from_args",
]
