# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Pixel-weighted scene-flow outlier rates (D1, D2, Fl, SF).

Bad-pixel rates are accumulated as pixel counts over the whole evaluation set,
not averaged per image. A NaN or Inf prediction at a GT-valid pixel is always an
outlier; it is never removed from the mask.
"""
from collections import defaultdict

import torch


class SceneFlowMetricAccumulator:
    """Accumulate D1, D2, flow, and scene-flow errors by pixel count.

    Thresholds: ``kitti`` (error > 3 px and > 5 % of the GT magnitude) and ``1px``.
    """

    def __init__(self, thresholds=("kitti", "1px")):
        self.thresholds = tuple(thresholds)
        self.bad = defaultdict(lambda: defaultdict(float))
        self.abs_sum = defaultdict(float)
        self.abs_count = defaultdict(float)
        self.count = defaultdict(float)

    @staticmethod
    def _component(pred, gt, kind, region=None):
        if kind == "flow":
            gt_valid = torch.isfinite(gt).all(dim=-1)
            pred_valid = torch.isfinite(pred).all(dim=-1)
            safe_pred = torch.where(torch.isfinite(pred), pred, torch.zeros_like(pred))
            safe_gt = torch.where(torch.isfinite(gt), gt, torch.zeros_like(gt))
            error = torch.linalg.vector_norm(safe_pred - safe_gt, dim=-1)
            magnitude = torch.linalg.vector_norm(safe_gt, dim=-1)
        else:
            gt_valid = torch.isfinite(gt)
            pred_valid = torch.isfinite(pred)
            safe_pred = torch.where(pred_valid, pred, torch.zeros_like(pred))
            safe_gt = torch.where(gt_valid, gt, torch.zeros_like(gt))
            error = torch.abs(safe_pred - safe_gt)
            magnitude = torch.abs(safe_gt)

        if region is not None:
            gt_valid = gt_valid & region.to(gt_valid.device).bool()

        nonfinite = gt_valid & ~pred_valid
        bad_1px = gt_valid & (nonfinite | (error > 1.0))
        bad_kitti = gt_valid & (nonfinite | ((error > 3.0) & (error > 0.05 * magnitude)))
        finite_error = gt_valid & pred_valid
        return gt_valid, finite_error, error, {"1px": bad_1px, "kitti": bad_kitti}

    def update(self, d1_pred, d2_pred, flow_pred, d1_gt, d2_gt, flow_gt, region=None):
        """Add one batch; GT pixels that are not finite carry no label."""

        components = {
            "D1": self._component(d1_pred, d1_gt, "disp", region),
            "D2": self._component(d2_pred, d2_gt, "disp", region),
            "Fl": self._component(flow_pred, flow_gt, "flow", region),
        }

        for name, (gt_valid, finite_error, error, bad) in components.items():
            self.count[name] += float(gt_valid.sum())
            self.abs_sum[name] += float(error[finite_error].sum())
            self.abs_count[name] += float(finite_error.sum())
            for threshold in self.thresholds:
                self.bad[name][threshold] += float(bad[threshold].sum())

        sf_valid = components["D1"][0] & components["D2"][0] & components["Fl"][0]
        self.count["Sf"] += float(sf_valid.sum())
        for threshold in self.thresholds:
            sf_bad = (
                components["D1"][3][threshold]
                | components["D2"][3][threshold]
                | components["Fl"][3][threshold]
            ) & sf_valid
            self.bad["Sf"][threshold] += float(sf_bad.sum())

    def compute(self):
        """Return ``{D1, D2, Fl, Sf: {threshold: %, "pixels", "abs" (mean abs error)}}``."""

        out = {}
        for name in ("D1", "D2", "Fl", "Sf"):
            n = self.count[name]
            if n <= 0:
                raise RuntimeError(f"no valid pixels accumulated for {name}")
            row = {threshold: 100.0 * self.bad[name][threshold] / n for threshold in self.thresholds}
            row["pixels"] = int(n)
            if name != "Sf":
                row["abs"] = (
                    self.abs_sum[name] / self.abs_count[name]
                    if self.abs_count[name] == n
                    else float("inf")
                )
            out[name] = row
        return out
