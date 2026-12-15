# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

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
    # Coordinates are kept as separate (B,H,W) maps throughout: interleaving them per pixel
    # (stacking on the last dimension) costs more memory traffic than the arithmetic itself.
    points = ((x - cx) / fx * depth, (y - cy) / fy * depth, depth)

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
        R = rotation.view(batch, 3, 3, 1, 1)
        t = translation.view(batch, 3, 1, 1)
        X, Y, Z = (
            R[:, i, 0] * points[0] + R[:, i, 1] * points[1] + R[:, i, 2] * points[2] + t[:, i]
            for i in range(3)
        )
        z = Z.clamp_min(1e-3)
        error = (fx * X / z + cx - target_u, fy * Y / z + cy - target_v, q_weight * (z.reciprocal() - target_q))
        return (X, Y, Z), z, error

    def robust_weight(error):
        norm = (error[0] ** 2 + error[1] ** 2 + error[2] ** 2).sqrt()
        return 1 / (1 + (norm / robust_scale) ** 2) ** 2

    enough = fitting.flatten(1).sum(dim=1) >= min_pixels
    fitting = fitting.float()
    zeros = torch.zeros_like(depth)
    identity = torch.eye(6, device=flow.device)
    for _ in range(iterations):
        (X, Y, Z), z, error = residual(rotation, translation)
        # Rows of d(u, v, q_weight * q) / d(translation, rotation) for a left-multiplied update,
        # the projection derivative P times [I | -[moved]x] written out per entry, each scaled by
        # sqrt(weight) so the normal equations are one (6 x 3N) @ (3N x 6) product.
        root = (fitting * robust_weight(error)).sqrt()
        z2 = z.square()
        wx, wy = root * fx, root * fy
        a, b = wx / z, wy / z
        pu, pv, pq = -wx * X / z2, -wy * Y / z2, -root * q_weight / z2
        # Laid out (B, 6 parameters, 3 residuals, H, W), so stacking copies whole maps.
        rows = torch.stack(
            (
                a, zeros, zeros,
                zeros, b, zeros,
                pu, pv, pq,
                pu * Y, pv * Y - b * Z, pq * Y,
                a * Z - pu * X, -pv * X, -pq * X,
                -a * Y, b * X, zeros,
            ),
            dim=1,
        ).view(batch, 6, -1)
        weighted_error = torch.stack([root * e for e in error], dim=1).view(batch, -1, 1)
        hessian = rows @ rows.transpose(1, 2)
        gradient = (rows @ weighted_error).squeeze(-1)
        damping = 1e-4 * hessian.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-6)
        hessian = hessian + damping.view(batch, 1, 1) * identity
        # solve_ex skips the host-side error check, which would stall the GPU on every step. The
        # damping keeps the system non-singular, and a non-finite step is dropped below.
        step = -torch.linalg.solve_ex(hessian, gradient.unsqueeze(-1))[0].squeeze(-1)
        step = torch.where(enough[:, None] & torch.isfinite(step).all(dim=-1, keepdim=True), step, 0)
        update = _rotation(step[:, 3:])
        rotation = update @ rotation
        translation = torch.einsum("bij,bj->bi", update, translation) + step[:, :3]

    (X, Y, _), z, error = residual(rotation, translation)
    rigid = torch.stack(
        (
            fx * X / z + cx - x,
            fy * Y / z + cy - y,
            z.reciprocal() - inv_depth1,
        ),
        dim=-1,
    )
    usable = depth1_valid & enough.view(batch, 1, 1) & torch.isfinite(rigid).all(dim=-1)
    rigid = torch.where(usable[..., None], rigid, flow)
    inlier = torch.where(usable, robust_weight(error), torch.zeros_like(z))
    return rigid, inlier, (rotation, translation)
