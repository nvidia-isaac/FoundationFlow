# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""Training-free empirical-Bayes fusion of the regressed inverse-depth change with the camera's motion.

Model: every pixel's 3D point moves by the camera motion T and a displacement d of its own, with an
isotropic prior d ~ N(0, s^2 I) whose scale s is zero on the static scene. The network observes the
flow and the inverse-depth change rho' - rho with noise.

1. T is the robust maximum-likelihood fit to the flow and the frame-1 depth (``fit_rigid_motion``).
   The objective has several optima (a large rotation, a large independently moving object), so it
   is found by hypothesize-and-verify: Gauss-Newton from the zero motion and from the best of a set
   of minimal-sample (3-point Kabsch) hypotheses, keeping the result of higher likelihood (total
   inlier weight).
2. Given T, the estimate is the posterior mean, i.e. the regressed value shrunk towards the camera's,
   g = rho'(T) - rho:  rho' - rho = r + kappa (g - r),  kappa = v / (v + b^2).  v is the network's
   error variance, measured on the rigid background. b^2 is the per-pixel empirical-Bayes estimate of
   the displacement's effect on inverse depth: a displacement d moves the pixel by about f d_xy / Z and
   changes inverse depth by d_z / Z^2, so with an isotropic prior the flow's deviation e from the rigid
   flow gives b^2 = (|e|^2 - 2 s_f^2) rho^2 / (2 f^2).

Pixels whose flow follows the camera take the camera's value, removing the error of the frame-2 depth
on the static scene; pixels whose flow shows their own motion, rigid or not, keep the regressed value.
Optical flow is not changed. A point moving along its viewing ray shows no flow deviation and is
pulled towards the camera's motion.
"""
import torch

from ...utils.torch_compile import compiled
from .rigid_prior import fit_rigid_motion

_MAD = 1.4826


def _kabsch(source, target, weight=None):
    """Weighted least-squares ``R, t`` with ``target ~ R source + t``; inputs (..., N, 3), weight (..., N)."""

    if weight is None:
        weight = torch.ones(source.shape[:-1], device=source.device, dtype=source.dtype)
    total = weight.sum(-1, keepdim=True).clamp_min(1e-12)[..., None]
    mean_s = (source * weight[..., None]).sum(-2, keepdim=True) / total
    mean_t = (target * weight[..., None]).sum(-2, keepdim=True) / total
    covariance = ((target - mean_t) * weight[..., None]).transpose(-1, -2) @ (source - mean_s)
    u, _, vt = torch.linalg.svd(covariance)
    sign = torch.det(u @ vt)
    flip = torch.diag_embed(torch.stack((torch.ones_like(sign), torch.ones_like(sign), sign), -1))
    rotation = u @ flip @ vt
    return rotation, (mean_t - mean_s @ rotation.transpose(-1, -2))[..., 0, :]


def _sampled_motion(x, y, rho1, prediction, valid, intrinsics, hypotheses, samples, threshold, seed):
    """Best minimal-sample hypothesis: 3-point Kabsch on 3D correspondences (frame-1 depth, flow
    endpoint, regressed frame-2 depth), scored by the pixels whose flow it predicts within
    ``threshold`` px and refined on them. None if too few pixels correspond."""

    h, w = rho1.shape
    fx, fy, cx, cy = intrinsics.unbind()
    rho2 = rho1 + prediction[..., 2]
    tu, tv = x + prediction[..., 0], y + prediction[..., 1]
    usable = valid & (rho2 > 0) & (tu >= 0) & (tu <= w - 1) & (tv >= 0) & (tv <= h - 1)
    index = usable.flatten().nonzero()[:, 0]
    if index.numel() < 100:
        return None
    generator = torch.Generator(device=rho1.device).manual_seed(seed)
    index = index[torch.randint(index.numel(), (min(samples, index.numel()),), generator=generator,
                                device=index.device)]
    z1, z2 = 1 / rho1.flatten()[index], 1 / rho2.flatten()[index]
    us, vs = tu.flatten()[index], tv.flatten()[index]
    source = torch.stack(((x.flatten()[index] - cx) / fx * z1, (y.flatten()[index] - cy) / fy * z1, z1), -1)
    target = torch.stack(((us - cx) / fx * z2, (vs - cy) / fy * z2, z2), -1)
    picks = torch.randint(source.shape[0], (hypotheses, 3), generator=generator, device=source.device)
    rotation, translation = _kabsch(source[picks], target[picks])

    def agrees(rotation, translation):
        moved = source @ rotation.transpose(-1, -2) + translation[..., None, :]
        z = moved[..., 2].clamp_min(1e-6)
        error2 = (fx * moved[..., 0] / z + cx - us) ** 2 + (fy * moved[..., 1] / z + cy - vs) ** 2
        return (error2 < threshold**2) & (moved[..., 2] > 0)

    best = agrees(rotation, translation).sum(-1).argmax()
    rotation, translation = rotation[best], translation[best]
    for _ in range(3):
        rotation, translation = _kabsch(source, target, agrees(rotation, translation).to(source.dtype))
    return rotation, translation


def _fuse_one(prediction, rho1, valid, intrinsics, iterations, hypotheses, samples, threshold, seed, fit):
    """Fuse one image. ``prediction`` (H,W,3) float64, ``rho1`` (H,W), ``intrinsics`` (4,)."""

    h, w = rho1.shape
    device, dtype = prediction.device, prediction.dtype
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=dtype), torch.arange(w, device=device, dtype=dtype),
                          indexing="ij")
    inputs = (torch.stack((x, y), -1).float()[None], rho1.float()[None], valid[None], prediction.float()[None],
              intrinsics.float()[None])
    # The hypotheses only seed the Gauss-Newton fit, so they are scored in float32: float64 is
    # many times slower on most GPUs and scoring is the bulk of this step.
    sampled = _sampled_motion(x.float(), y.float(), rho1.float(), prediction.float(), valid, intrinsics.float(),
                              hypotheses, samples, threshold, seed)
    rigid, inlier, _ = fit(*inputs, iterations=iterations, inverse_depth_weight=1e-4)
    if sampled is not None:
        initial = tuple(v[None].float() for v in sampled)
        other = fit(*inputs, initial=initial, iterations=iterations, inverse_depth_weight=1e-4)
        better = other[1].sum() > inlier.sum()
        rigid, inlier = torch.where(better, other[0], rigid), torch.where(better, other[1], inlier)
    rigid, inlier = rigid[0].to(dtype), inlier[0].to(dtype)

    tu, tv = x + prediction[..., 0], y + prediction[..., 1]
    inside = (tu >= 0) & (tu <= w - 1) & (tv >= 0) & (tv <= h - 1)
    background = valid & inside & (inlier > 0.5)
    # Medians over the background as NaN-masked medians, which keeps the step free of host syncs.
    deviation = rigid[..., :2] - prediction[..., :2]
    sigma_flow = _MAD * torch.where(background[..., None], deviation.abs(), torch.nan).nanmedian()
    variance = (_MAD * torch.where(background, (prediction[..., 2] - rigid[..., 2]).abs(), torch.nan).nanmedian()) ** 2
    fx = intrinsics[0]
    bias2 = 0.5 * ((deviation**2).sum(-1) - 2 * sigma_flow**2).clamp_min(0) * rho1**2 / fx**2
    # Out of frame the flow has no correspondence, so its deviation is no evidence of motion.
    gain = torch.where(inside, variance / (variance + bias2).clamp_min(1e-30), inlier)
    # Too little background to measure the network's error: keep the regressed values.
    gain = torch.where(background.sum() < 100, 0, gain)
    return prediction[..., 2] + gain * (rigid[..., 2] - prediction[..., 2])


@torch.no_grad()
def camera_motion_fusion_postprocess(prediction, depth1, intrinsics, *, iterations=25, hypotheses=1024,
                                     samples=20000, threshold=2.0, seed=0, compile_fit=False):
    """Replace the inverse-depth change of the full-resolution ``prediction`` (B,H,W,3) by its
    empirical-Bayes fusion with the camera's rigid motion; ``depth1`` (B,H,W), ``intrinsics`` (B,4).
    ``compile_fit`` runs the rigid fit ``torch.compile``d."""

    batch, height, width, _ = prediction.shape
    depth1 = depth1[:, :height, :width].double()
    valid = torch.isfinite(depth1) & (depth1 > 0)
    rho1 = torch.where(valid, depth1.reciprocal(), torch.zeros_like(depth1))
    processed = prediction.clone()
    for b in range(batch):
        drho = _fuse_one(prediction[b].double(), rho1[b], valid[b], intrinsics[b], iterations, hypotheses, samples,
                         threshold, seed, compiled(fit_rigid_motion, compile_fit))
        processed[b, ..., 2] = torch.where(valid[b] & torch.isfinite(drho), drho.to(prediction.dtype),
                                           prediction[b, ..., 2])
    return processed
