# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""End-to-end check of the inference API on the demo pair."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from foundationflow import FoundationFlow
from foundationflow.api import backproject_projective_flow

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "foundationflow" / "foundationflow_v1.pth"
DINOV3 = ROOT / "checkpoints" / "dinov3" / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"


def test_zero_flow_backprojects_to_zero_motion():
    depth = torch.full((1, 4, 5), 2.0)
    flow = torch.zeros(1, 4, 5, 3)
    intrinsics = torch.tensor([[100.0, 100.0, 2.0, 1.5]])
    flow3d, inverse_depth2 = backproject_projective_flow(flow, depth, intrinsics)
    assert torch.allclose(flow3d, torch.zeros_like(flow3d))
    assert torch.allclose(inverse_depth2, torch.full_like(inverse_depth2, 0.5))


@pytest.mark.skipif(
    not (CHECKPOINT.is_file() and DINOV3.is_file() and torch.cuda.is_available()),
    reason="needs the checkpoints and a GPU",
)
def test_demo_pair():
    demo = ROOT / "assets" / "demo"
    rgb1 = cv2.imread(str(demo / "image1.png"))[..., ::-1]
    rgb2 = cv2.imread(str(demo / "image2.png"))[..., ::-1]
    depth1 = cv2.imread(str(demo / "depth1.png"), cv2.IMREAD_ANYDEPTH) / 1000.0
    depth2 = cv2.imread(str(demo / "depth2.png"), cv2.IMREAD_ANYDEPTH) / 1000.0
    intrinsics = np.loadtxt(demo / "intrinsics.txt")

    model = FoundationFlow.from_pretrained(CHECKPOINT)
    result = model.predict(rgb1, rgb2, depth1, depth2, intrinsics).numpy()
    height, width = depth1.shape
    assert result.flow2d.shape == (height, width, 2)
    assert result.flow3d.shape == (height, width, 3)
    assert np.isfinite(result.flow3d).all()
    # The external camera is static, so most of the scene does not move.
    assert np.median(np.linalg.norm(result.flow2d, axis=-1)) < 1.0
