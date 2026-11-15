# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Global rigid-motion hypothesis fitted to the current dense scene-flow estimate.

A pixel whose flow endpoint leaves the image has no correspondence to match, so
direct regression can only extrapolate its motion. Most such pixels on driving
data are static background moving with the camera. A single SE(3) fitted to the
in-frame estimate predicts them, and gives the network a rigid hypothesis for
every pixel. The fit is robust (Geman-McClure-weighted Gauss-Newton), so
independently moving objects become outliers rather than bending the camera motion.
"""
import torch


def _skew(vectors):
    x, y, z = vectors.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (
            torch.stack((zero, -z, y), dim=-1),
            torch.stack((z, zero, -x), dim=-1),
            torch.stack((-y, x, zero), dim=-1),
        ),
        dim=-2,
    )


def _rotation(omega):
    """Rodrigues' formula for a batch of axis-angle vectors."""

    theta = omega.norm(dim=-1, keepdim=True).unsqueeze(-1)
    small = theta < 1e-6
    safe = torch.where(small, torch.ones_like(theta), theta)
    k = _skew(omega) / safe
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(k)
    rotation = eye + torch.sin(safe) * k + (1 - torch.cos(safe)) * (k @ k)
    return torch.where(small, eye + _skew(omega), rotation)


@torch.no_grad()
def fit_rigid_motion(
    coords0,
    inv_depth1,
    depth1_valid,
    flow,
    intrinsics,
    *,
    initial=None,
    iterations=4,
    robust_scale=1.5,
    inverse_depth_weight=0.1,
    min_pixels=64,
):
    """Fit one SE(3) per batch element to ``(du, dv, d(1/Z))`` and apply it everywhere.

    Args are at one pyramid scale: ``coords0`` (B,H,W,2) pixel grid,
    ``inv_depth1`` and ``depth1_valid`` (B,H,W), ``flow`` (B,H,W,3) and
    ``intrinsics`` (B,4) ``fx, fy, cx, cy``. Only depth-valid pixels whose flow
    endpoint stays in the image fit the motion.

    Returns ``(rigid_flow, inlier, (rotation, translation))``: the flow induced by
    the fitted motion at every pixel (the current flow where depth is invalid),
    a Geman-McClure inlier weight in [0, 1] for every depth-valid pixel, and the motion,
    which can seed the next call.
    """

    batch, height, width, _ = flow.shape
    flow = flow.float()
    fx, fy, cx, cy = (value.view(batch, 1, 1) for value in intrinsics.float().unbind(dim=-1))
    x, y = coords0[..., 0], coords0[..., 1]
    depth = torch.where(depth1_valid, inv_depth1.clamp_min(1e-6).reciprocal(), torch.ones_like(inv_depth1))
    points = torch.stack(((x - cx) / fx * depth, (y - cy) / fy * depth, depth), dim=-1)

    target_u = x + flow[..., 0]
    target_v = y + flow[..., 1]
    target_q = inv_depth1 + flow[..., 2]
    fitting = (
        depth1_valid
        & (target_u >= 0) & (target_u <= width - 1)
        & (target_v >= 0) & (target_v <= height - 1)
        & (target_q > 0)
    )
    q_weight = inverse_depth_weight * fx

    if initial is None:
        rotation = torch.eye(3, device=flow.device).expand(batch, 3, 3).clone()
        translation = torch.zeros(batch, 3, device=flow.device)
    else:
        rotation, translation = (value.float().clone() for value in initial)

    def residual(rotation, translation):
        moved = torch.einsum("bij,bhwj->bhwi", rotation, points) + translation.view(batch, 1, 1, 3)
        z = moved[..., 2].clamp_min(1e-3)
        u = fx * moved[..., 0] / z + cx
        v = fy * moved[..., 1] / z + cy
        q = z.reciprocal()
        error = torch.stack((u - target_u, v - target_v, q_weight * (q - target_q)), dim=-1)
        return moved, z, error

    enough = fitting.flatten(1).sum(dim=1) >= min_pixels
    for _ in range(iterations):
        moved, z, error = residual(rotation, translation)
        X, Y = moved[..., 0], moved[..., 1]
        zeros = torch.zeros_like(z)
        # d(u, v, q_weight * q) / d(moved point)
        projection = torch.stack(
            (
                torch.stack((fx / z, zeros, -fx * X / z**2), dim=-1),
                torch.stack((zeros, fy / z, -fy * Y / z**2), dim=-1),
                torch.stack((zeros, zeros, -q_weight / z**2), dim=-1),
            ),
            dim=-2,
        )
        # d(moved point) / d(translation, rotation) for a left-multiplied update.
        eye = torch.eye(3, device=flow.device).expand(*moved.shape[:-1], 3, 3)
        motion = torch.cat((eye, -_skew(moved)), dim=-1)
        jacobian = projection @ motion
        weight = fitting.float() / (1 + (error.norm(dim=-1) / robust_scale) ** 2) ** 2
        weighted = jacobian * weight[..., None, None]
        hessian = torch.einsum("bhwki,bhwkj->bij", weighted, jacobian)
        gradient = torch.einsum("bhwki,bhwk->bi", weighted, error)
        damping = 1e-4 * hessian.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-6)
        hessian = hessian + damping.view(batch, 1, 1) * torch.eye(6, device=flow.device)
        step = -torch.linalg.solve_ex(hessian, gradient.unsqueeze(-1))[0].squeeze(-1)
        step = torch.where(enough[:, None] & torch.isfinite(step).all(dim=-1, keepdim=True), step, 0)
        update = _rotation(step[:, 3:])
        rotation = update @ rotation
        translation = torch.einsum("bij,bj->bi", update, translation) + step[:, :3]

    moved, z, error = residual(rotation, translation)
    rigid = torch.stack(
        (
            fx * moved[..., 0] / z + cx - x,
            fy * moved[..., 1] / z + cy - y,
            z.reciprocal() - inv_depth1,
        ),
        dim=-1,
    )
    usable = depth1_valid & enough.view(batch, 1, 1) & torch.isfinite(rigid).all(dim=-1)
    rigid = torch.where(usable[..., None], rigid, flow)
    inlier = torch.where(
        usable, 1 / (1 + (error.norm(dim=-1) / robust_scale) ** 2) ** 2, torch.zeros_like(z)
    )
    return rigid, inlier, (rotation, translation)
