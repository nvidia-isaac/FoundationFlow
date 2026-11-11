# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Quality gate that excludes ADT samples whose human pseudo-GT is unreliable.

The human flow comes from joint-blend skinning and occasionally fails badly, mostly on
nearby arms and hands. A sample is rejected whole, so the rigid headline region never
keeps pixels from a pair whose human label was rejected.
"""
from __future__ import annotations

from typing import Any

import numpy as np

HUMAN_QUALITY_VERSION = "sample_exclusion_area_and_photometric_ratio_v1"
EXTREME_HUMAN_FRACTION = 0.40
PHOTOMETRIC_HUMAN_FRACTION = 0.01
HIGH_HUMAN_RESIDUAL = 12.0
MIN_WARP_DEGRADATION = 0.5
MIN_HUMAN_TO_RIGID_RATIO = 1.75


def human_quality_filter_metadata() -> dict[str, Any]:
    """Return serializable provenance for manifests and audit reports."""

    return {
        "version": HUMAN_QUALITY_VERSION,
        "action": "exclude_rejected_samples",
        "thresholds": {
            "extreme_human_fraction": EXTREME_HUMAN_FRACTION,
            "photometric_human_valid_fraction": PHOTOMETRIC_HUMAN_FRACTION,
            "high_human_residual": HIGH_HUMAN_RESIDUAL,
            "min_warp_degradation": MIN_WARP_DEGRADATION,
            "min_human_to_rigid_ratio": MIN_HUMAN_TO_RIGID_RATIO,
        },
    }


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float | None:
    return float(values[mask].mean()) if mask.any() else None


def assess_human_quality(
    image0: np.ndarray,
    image1: np.ndarray,
    flow_uv: np.ndarray,
    human_mask: np.ndarray,
    rigid_mask: np.ndarray,
) -> dict[str, Any]:
    """Return an auditable decision for one cached or freshly generated sample.

    ``flow_uv`` is forward flow defined at frame t.  The target image is sampled at
    source pixel plus flow, producing frame t+delta warped back into frame t.  A
    negative ``human_warp_gain`` means the supplied human flow is worse than zero
    flow on the same stored human pixels.
    """
    import cv2

    image0 = np.asarray(image0, dtype=np.uint8)
    image1 = np.asarray(image1, dtype=np.uint8)
    flow_uv = np.asarray(flow_uv, dtype=np.float32)
    human_mask = np.asarray(human_mask, dtype=bool)
    rigid_mask = np.asarray(rigid_mask, dtype=bool)
    if image0.shape != image1.shape or image0.ndim != 3 or image0.shape[2] != 3:
        raise ValueError("image0 and image1 must be aligned HxWx3 arrays")
    if flow_uv.shape != (*image0.shape[:2], 2):
        raise ValueError("flow_uv must be HxWx2 and aligned with the images")
    if human_mask.shape != image0.shape[:2] or rigid_mask.shape != human_mask.shape:
        raise ValueError("human_mask and rigid_mask must be aligned HxW arrays")

    height, width = human_mask.shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    map_x = xx + flow_uv[..., 0]
    map_y = yy + flow_uv[..., 1]
    in_bounds = (map_x >= 0) & (map_x < width) & (map_y >= 0) & (map_y < height)
    warped = cv2.remap(
        image1,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_residual = np.mean(
        np.abs(image0.astype(np.float32) - warped.astype(np.float32)), axis=-1
    )
    zero_residual = np.mean(
        np.abs(image0.astype(np.float32) - image1.astype(np.float32)), axis=-1
    )
    human_valid = human_mask & in_bounds
    rigid_valid = rigid_mask & in_bounds
    human_pixels = int(human_valid.sum())
    human_fraction = float(human_mask.mean())
    human_valid_fraction = float(human_valid.mean())
    human_residual = _masked_mean(warped_residual, human_valid)
    human_zero_residual = _masked_mean(zero_residual, human_valid)
    rigid_residual = _masked_mean(warped_residual, rigid_valid)
    human_warp_gain = (
        None
        if human_residual is None or human_zero_residual is None
        else human_zero_residual - human_residual
    )
    human_to_rigid_ratio = (
        None
        if human_residual is None or rigid_residual is None or rigid_residual <= 0
        else human_residual / rigid_residual
    )

    reasons = []
    if human_fraction >= EXTREME_HUMAN_FRACTION:
        reasons.append("extreme_human_image_coverage")
    if (
        human_valid_fraction >= PHOTOMETRIC_HUMAN_FRACTION
        and human_residual is not None
        and human_residual >= HIGH_HUMAN_RESIDUAL
        and human_warp_gain is not None
        and human_warp_gain <= -MIN_WARP_DEGRADATION
    ):
        reasons.append("human_region_flow_worsens_photometric_match")
    relative_failure = (
        human_valid_fraction >= PHOTOMETRIC_HUMAN_FRACTION
        and human_residual is not None
        and human_residual >= HIGH_HUMAN_RESIDUAL
        and human_to_rigid_ratio is not None
        and human_to_rigid_ratio >= MIN_HUMAN_TO_RIGID_RATIO
    )
    if relative_failure:
        reasons.append("human_photometric_failure_relative_to_rigid")

    return {
        "version": HUMAN_QUALITY_VERSION,
        "reject_sample": bool(reasons),
        "reasons": reasons,
        "human_pixels": human_pixels,
        "human_fraction": human_fraction,
        "human_valid_fraction": human_valid_fraction,
        "human_warp_residual": human_residual,
        "human_zero_flow_residual": human_zero_residual,
        "human_warp_gain": human_warp_gain,
        "rigid_warp_residual": rigid_residual,
        "human_to_rigid_residual_ratio": human_to_rigid_ratio,
    }
