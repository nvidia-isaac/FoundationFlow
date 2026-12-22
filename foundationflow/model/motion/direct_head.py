# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""Direct recurrent scene-flow decoder."""

from dataclasses import dataclass

import torch
import torch.nn as nn

from ...utils.torch_compile import compiled
from ..backbone import FoundationFlowFeatures
from .camera_motion_fusion import camera_motion_fusion_postprocess
from .context_encoder import DINOv3ContextEncoder
from .correlation import CorrBlock
from .direct_update_block import DirectFlowUpdateBlock
from .rigid_prior import fit_rigid_motion
from .sampling import cvx_upsample, depth_sampler


def inference_autocast(config):
    """bf16 autocast for the network modules when ``inference_precision: bf16``.

    The checkpoint was trained in fp32. Only DINOv3, the encoders and the update block run in
    bf16; correlation, the rigid fit and the camera-motion fusion stay in fp32, since their
    Gauss-Newton solves and pixel coordinates need the precision.
    """

    enabled = config.get("inference_precision", "fp32") == "bf16"
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)


@dataclass(frozen=True)
class DenseProjectiveFlow:
    """Full-resolution prediction ``(du, dv, d(1/Z))`` of shape ``(B, H, W, 3)``."""

    flow: torch.Tensor


def _scale_projective_flow(flow, factor):
    """Scale pixel displacement while leaving inverse-depth change unchanged."""

    return torch.cat((factor * flow[..., :2], flow[..., 2:3]), dim=-1)


def _upsample_projective_flow(flow, mask):
    return _scale_projective_flow(cvx_upsample(flow, mask), 2)


def _subsample_depth(depth, stride):
    """Pick the depth sample nearest the center of each ``stride x stride`` cell.

    Depth is point-sampled, not averaged, so a cell on an occlusion boundary keeps a real
    surface depth instead of a blend of foreground and background.
    """

    offset = (stride - 1) // 2
    return depth[:, offset::stride, offset::stride]


def _safe_inverse_depth(depth):
    """Invert only finite positive depth, mapping holes to zero."""

    valid = torch.isfinite(depth) & (depth > 0)
    return torch.where(valid, depth.reciprocal(), torch.zeros_like(depth)), valid


def _signed_log(values):
    return torch.sign(values) * torch.log1p(values.abs())


def rigid_prior_features(coords0, flow, rigid, inlier):
    """Rigid-prior evidence for the update block, as ``(B, H, W, 9)``.

    The base motion encoding clamps the motion and carries no sign of where the
    flow endpoint left the image, where correlation has no signal. These
    channels add the log-compressed motion, whether and how far the endpoint is
    outside the image, and the rigid prediction as a residual to the current
    flow together with its inlier weight.
    """

    height, width = coords0.shape[1:3]
    x = coords0[..., 0] + flow[..., 0]
    y = coords0[..., 1] + flow[..., 1]
    beyond_x = torch.relu(-x) - torch.relu(x - (width - 1))
    beyond_y = torch.relu(-y) - torch.relu(y - (height - 1))
    outside = ((beyond_x != 0) | (beyond_y != 0)).to(flow.dtype)
    return torch.cat(
        (
            _signed_log(flow[..., :2]),
            outside[..., None],
            (torch.stack((beyond_x, beyond_y), dim=-1) / 10).clamp(-5.0, 5.0),
            _signed_log(rigid[..., :2] - flow[..., :2]),
            (10 * (rigid[..., 2:3] - flow[..., 2:3])).clamp(-50.0, 50.0),
            inlier[..., None],
        ),
        dim=-1,
    )


class FoundationFlowMotionHead(nn.Module):
    """Four-scale direct regressor of ``(du, dv, d(1/Z))``.

    The recurrent state is the scene flow itself. Every iteration predicts an
    additive update. No rigid transform field, Gauss--Newton layer, or
    smoothness solver is part of the network. A single rigid motion fitted to
    the current estimate is given to the update block as input only.
    """

    def __init__(self, config, *, dinov3_embed_dim: int):
        super().__init__()
        self.config = config
        hidden_dim = config["hidden_dim"]
        context_dim = config["context_dim"]
        if context_dim != 3 * hidden_dim:
            raise ValueError(
                "ConvGRU splits every input into [hidden_dim]*3, so context_dim must be "
                f"3*hidden_dim = {3 * hidden_dim}, got {context_dim}"
            )
        if len(config["iterations"]) != 4:
            raise ValueError("the direct decoder has exactly four scales")

        self.context_encoder = DINOv3ContextEncoder(
            feature_layers=tuple(config["context_feature_layers"]),
            embed_dim=dinov3_embed_dim,
            output_dim=hidden_dim + context_dim,
            inner_dim=config["decoder_dim"],
        )
        self.update_block = DirectFlowUpdateBlock(config, hidden_dim=hidden_dim)

    @staticmethod
    def get_grid(image, scale):
        batch, _, height, width = image.shape
        y0, x0 = torch.meshgrid(
            torch.arange(height // scale, device=image.device),
            torch.arange(width // scale, device=image.device),
            indexing="ij",
        )
        return torch.stack((x0, y0), dim=-1).float()[None].repeat(batch, 1, 1, 1)

    def forward(
        self,
        image1,
        image2,
        depth1,
        depth2,
        intrinsics,
        iters,
        *,
        features: FoundationFlowFeatures,
        camera_motion_fusion: bool | None = None,
    ):
        config = self.config
        batch, _, height, width = image1.shape
        flow = torch.zeros(batch, height // 16, width // 16, 3, device=image1.device)

        frame1_features = {layer: pair[0] for layer, pair in features.backbone_features.items()}
        with inference_autocast(config):
            cmap_pyramid = self.context_encoder(frame1_features)

        use_compiled = bool(config.get("inference_compile", False))
        fit = compiled(fit_rigid_motion, use_compiled)
        prior_features = compiled(rigid_prior_features, use_compiled)
        update_block = compiled(self.update_block, use_compiled)
        # One camera motion serves every scale, and each fit seeds the next.
        rigid_motion = None
        for index, (fmap1, fmap2) in enumerate(features.matching_pyramid):
            correlation_function = CorrBlock(
                fmap1.float(),
                fmap2.float(),
                num_levels=config["correlation_levels"],
                radius=config["correlation_radius"],
            )
            # Cast only the current level and release it after initializing net and inp.
            net, inp = torch.split(
                cmap_pyramid.pop(0).float(), [config["hidden_dim"], config["context_dim"]], dim=1
            )
            net, inp = torch.tanh(net), torch.relu(inp)
            scale = 16 // (2**index)
            intrinsics_scale = intrinsics / scale
            depth1_scale = _subsample_depth(depth1, scale)
            depth2_scale = _subsample_depth(depth2, scale)
            inv_depth1, depth1_valid = _safe_inverse_depth(depth1_scale)
            inv_depth2, _ = _safe_inverse_depth(depth2_scale)

            coords0 = self.get_grid(image1, scale)

            for _ in range(iters[index]):
                coords1 = coords0 + flow[..., :2]
                sampled_inv_depth2, depth2_in_bounds = depth_sampler(inv_depth2, coords1)
                predicted_inv_depth2 = inv_depth1 + flow[..., 2]
                depth2_valid = (
                    depth2_in_bounds.squeeze(-1).bool()
                    & torch.isfinite(sampled_inv_depth2)
                    & (sampled_inv_depth2 > 0)
                    & depth1_valid
                )
                sampled_inv_depth2 = torch.where(depth2_valid, sampled_inv_depth2, predicted_inv_depth2)
                # Depth-consistency residual r^k (Eq. 3 of the paper).
                depth_residual = (sampled_inv_depth2 - predicted_inv_depth2).unsqueeze(-1)
                correlation = correlation_function(coords1)
                # Each fit starts from the previous one, so a few Gauss-Newton
                # steps per update suffice to track the slowly changing flow.
                rigid, inlier, rigid_motion = fit(
                    coords0,
                    inv_depth1,
                    depth1_valid,
                    flow,
                    intrinsics_scale,
                    initial=rigid_motion,
                    iterations=int(config["rigid_prior_iterations"]),
                )
                rigid_prior = prior_features(coords0, flow, rigid, inlier)
                with inference_autocast(config):
                    net, delta = update_block(
                        net, inp, correlation, flow, depth_residual, rigid_prior
                    )
                net = net.float()
                flow = flow + delta.float()

            # Only the final state at each scale is used for convex upsampling.
            with inference_autocast(config):
                mask = self.update_block.mask(net)
            flow = _upsample_projective_flow(flow, mask.float())

        prediction = flow
        fusion = config.get("camera_motion_fusion_postprocess")
        if camera_motion_fusion is None:
            camera_motion_fusion = fusion is not None
        if camera_motion_fusion:
            prediction = camera_motion_fusion_postprocess(
                prediction, depth1, intrinsics, **(fusion or {}), compile_fit=use_compiled
            )
        return DenseProjectiveFlow(prediction)
