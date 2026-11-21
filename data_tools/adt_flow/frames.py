# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Turn a raw Aria Digital Twin sequence into gated scene-flow samples.

The split builder, the cache builder and the raw-episode evaluation all go through
here, so the gates below exist exactly once. eval/benchmarks/adt_flow.md lists the
failure modes they guard against.

Requires ``projectaria_tools``. Corrections applied:

  skeleton_flag=True   depth/segmentation RENDER THE HUMAN. The default omits them, so an
                       arm carries the depth of the wall behind it and is not masked as
                       human -- the worst case, because it looks plausible.
  Aria 90 deg CW rot   raw frames are sideways; Rz(-90) is composed into T_device_camera so
                       intrinsics and extrinsics stay consistent.
  time-alignment gate  ADT accessors return the NEAREST GT and report the offset via
                       dt_ns(); outside GT coverage that can be >10 SECONDS, silently
                       pairing one moment's image with another moment's geometry.
  visibility gate      projected depth must match the GT z-buffer at t+1 on the same
                       instance, for both rigid and human supervision.
  human pseudo-GT      joint-blend skinning, GATED to pixels landing on the human at the
                       right depth in t+1. Returned SEPARATELY from rigid, never merged.
"""
from __future__ import annotations

import numpy as np

TIME_GATE_NS = 5_000_000          # 5 ms: sub-frame at 30 fps
SKIN_SIGMA = 0.15                 # metres, joint-blend falloff
SKIN_K = 4                        # nearest joints blended per point
VISIBILITY_ABS_TOL_M = 0.03
VISIBILITY_REL_TOL = 0.02
VISIBILITY_VERSION = "same_instance_target_depth_v2"


def _target_visible(projected_depth, target_depth, source_instance, target_instance):
    """Whether a projected source point is the same visible target surface.

    A flow vector can be geometrically defined for a point hidden at frame 1, but that
    point has no visible image correspondence and must not supervise dense flow.  Requiring
    both the same instance and z-buffer agreement also rejects self-occlusion and thin
    hand/object contact where the previous rigid-only 5 cm threshold was too permissive.
    """

    tolerance = np.maximum(VISIBILITY_ABS_TOL_M, VISIBILITY_REL_TOL * projected_depth)
    return (
        np.isfinite(projected_depth)
        & np.isfinite(target_depth)
        & (projected_depth > 0)
        & (target_depth > 0)
        & (np.abs(projected_depth - target_depth) <= tolerance)
        & (target_instance == source_instance)
    )


class ADTSequence:
    """Lazy accessor for one ADT episode, yielding gated sample dicts."""

    def __init__(self, path: str, res: int = 512):
        from projectaria_tools.core import calibration
        from projectaria_tools.core.stream_id import StreamId
        from projectaria_tools.projects import adt

        self.path, self.res = path, res
        pp = adt.AriaDigitalTwinDataPathsProvider(path)
        # get_datapaths(True) -> skeleton_flag; without it the human is absent from
        # depth and segmentation.
        self.dp = adt.AriaDigitalTwinDataProvider(pp.get_datapaths(True))
        self.sid = StreamId("214-1")
        self.ts = self.dp.get_aria_device_capture_timestamps_ns(self.sid)

        src = self.dp.get_aria_camera_calibration(self.sid)
        sc = res / src.get_image_size()[0]
        dst = calibration.get_linear_camera_calibration(
            res, res, src.get_focal_lengths()[0] * sc, "pinhole")
        self.K = np.array([dst.get_focal_lengths()[0], dst.get_focal_lengths()[1],
                           dst.get_principal_point()[0], dst.get_principal_point()[1]],
                          dtype=np.float32)
        rz = np.eye(4)
        rz[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        self.T_dev_cam = self.dp.get_aria_transform_device_camera(self.sid).to_matrix() @ rz
        self.skel = list(self.dp.get_skeleton_ids()) if self.dp.has_skeleton() else []
        self._cal = (calibration, dst, src)
        self.yy, self.xx = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")

    def __len__(self):
        return len(self.ts)

    # --- raw accessors, all rotated into the upright frame ---------------------------
    def _rot(self, a):
        return np.ascontiguousarray(np.rot90(a, k=-1))

    def rgb(self, t):
        calibration, dst, src = self._cal
        return self._rot(calibration.distort_by_calibration(
            np.array(self.dp.get_aria_image_by_timestamp_ns(t, self.sid).data().to_numpy_array()),
            dst, src))

    def depth(self, t):
        calibration, dst, src = self._cal
        return self._rot(calibration.distort_depth_by_calibration(
            np.array(self.dp.get_depth_image_by_timestamp_ns(t, self.sid).data().to_numpy_array()),
            dst, src)).astype(np.float32) / 1000.0

    def seg(self, t):
        calibration, dst, src = self._cal
        return self._rot(calibration.distort_label_by_calibration(
            np.array(self.dp.get_segmentation_image_by_timestamp_ns(t, self.sid).data().to_numpy_array()),
            dst, src))

    def T_scene_cam(self, t):
        return (self.dp.get_aria_3d_pose_by_timestamp_ns(t).data()
                .transform_scene_device.to_matrix() @ self.T_dev_cam)

    def aligned(self, t) -> bool:
        """True when depth, segmentation and pose are all within TIME_GATE_NS of t."""
        for o in (self.dp.get_depth_image_by_timestamp_ns(t, self.sid),
                  self.dp.get_segmentation_image_by_timestamp_ns(t, self.sid),
                  self.dp.get_aria_3d_pose_by_timestamp_ns(t)):
            if abs(o.dt_ns()) > TIME_GATE_NS:
                return False
        return True

    # --- the sample ------------------------------------------------------------------
    def sample(self, i: int, gap: int):
        """Gated sample for frame pair (i, i+gap), or None if it fails a gate.

        Returns rgb0/rgb1, d0/d1, K, gt2 (H,W,2 px), gt3 (H,W,3 m), and the two masks
        m_rig / m_hum, which are disjoint and must be reported separately.
        """
        if i + gap >= len(self.ts):
            return None
        t0, t1 = self.ts[i], self.ts[i + gap]
        if not (self.aligned(t0) and self.aligned(t1)):
            return None

        d0, d1 = self.depth(t0), self.depth(t1)
        if (d0 > 0).sum() < 1000:
            return None
        seg0, seg1 = self.seg(t0), self.seg(t1)
        bb0 = self.dp.get_object_3d_boundingboxes_by_timestamp_ns(t0).data()
        bb1 = self.dp.get_object_3d_boundingboxes_by_timestamp_ns(t1).data()
        Tc0, Tc1 = self.T_scene_cam(t0), self.T_scene_cam(t1)
        K, res = self.K, self.res

        # unproject frame 0 into the scene
        Z = d0
        X = (self.xx - K[2]) / K[0] * Z
        Y = (self.yy - K[3]) / K[1] * Z
        X0 = np.stack([X, Y, Z], -1)
        Xs = (Tc0[:3, :3] @ X0.reshape(-1, 3).T).T + Tc0[:3, 3]
        X1s = Xs.copy()

        # rigid objects: move by their own pose delta.
        # `moving` records which rigid pixels belong to an object that actually moved in
        # the scene frame. Those are the fair control for the human region: they have
        # disocclusion and shading change too, but their GT is renderer-exact. Comparing
        # human against STATIC background instead would blame the pseudo-GT for
        # difficulties that are intrinsic to anything that moves.
        moving = np.zeros_like(seg0, dtype=bool)
        for oid in np.unique(seg0):
            if oid == 0 or oid in self.skel or oid not in bb0 or oid not in bb1:
                continue
            A = bb0[oid].transform_scene_object.to_matrix()
            B = bb1[oid].transform_scene_object.to_matrix()
            m = (seg0 == oid).reshape(-1)
            if m.any():
                M = B @ np.linalg.inv(A)
                X1s[m] = (M[:3, :3] @ Xs[m].T).T + M[:3, 3]
                # translation of the object's own origin, in metres
                if np.linalg.norm(M[:3, 3]) > 1e-4 or np.abs(M[:3, :3] - np.eye(3)).max() > 1e-4:
                    moving |= (seg0 == oid)

        # human: joint-blend skinning from the mocap skeleton.
        # `skinned` records which human pixels actually received a skinned displacement. A
        # failed skeleton lookup leaves those pixels at X1s == Xs, i.e. ZERO motion, which is
        # fabricated GT rather than missing GT -- and a near-stationary person would sail
        # through the depth gate below carrying it. Un-skinned pixels are excluded outright.
        human = np.isin(seg0, self.skel)
        skinned = np.zeros(seg0.shape, dtype=bool).reshape(-1)
        for sid_ in self.skel:
            hm = (seg0 == sid_).reshape(-1) & (d0.reshape(-1) > 0)
            if not hm.any():
                continue
            try:
                pj = np.array(self.dp.get_skeleton_by_timestamp_ns(t0, sid_).data().joints)
                qj = np.array(self.dp.get_skeleton_by_timestamp_ns(t1, sid_).data().joints)
            except Exception:
                continue
            skinned |= hm
            Xh = Xs[hm]
            d2 = ((Xh[:, None, :] - pj[None, :, :]) ** 2).sum(-1)
            kk = min(SKIN_K, d2.shape[1])
            ii = np.argpartition(d2, kk, axis=1)[:, :kk]
            w = np.exp(-np.take_along_axis(d2, ii, 1) / (2 * SKIN_SIGMA ** 2))
            w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
            X1s[hm] = Xh + (w[..., None] * (qj - pj)[ii]).sum(1)

        # back into camera 1, and project
        Ti = np.linalg.inv(Tc1)
        X1 = ((Ti[:3, :3] @ X1s.T).T + Ti[:3, 3]).reshape(res, res, 3)
        gt3 = X1 - X0
        Z1 = np.maximum(X1[..., 2], 1e-6)
        u = K[0] * X1[..., 0] / Z1 + K[2]
        v = K[1] * X1[..., 1] / Z1 + K[3]
        gt2 = np.stack([u - self.xx, v - self.yy], -1)

        ui = np.clip(np.round(u), 0, res - 1).astype(int)
        vi = np.clip(np.round(v), 0, res - 1).astype(int)
        zat, idat = d1[vi, ui], seg1[vi, ui]
        known = np.isin(seg0, list(set(bb0.keys()) & set(bb1.keys())))
        inb = (u >= 0) & (u < res) & (v >= 0) & (v < res)
        target_visible = _target_visible(Z1, zat, seg0, idat)

        m_rig = (d0 > 0) & known & ~human & inb & target_visible & (Z1 > 0.1)
        # Human pixels only count where the skinned point actually LANDS on the same
        # visible human surface at t+1 -- the gate makes the pseudo-GT trustworthy.
        # Three conditions beyond "is human", each load-bearing:
        #   skinned       -> the pixel actually got a skeleton-driven displacement (above)
        #   inb           -> it projects INSIDE the image. Without this, ui/vi are clipped to
        #                    the border and the depth/instance tests below sample an
        #                    unrelated pixel, which can pass by coincidence.
        #   target_visible -> same-person identity plus target z-buffer agreement. The old
        #                     `isin(idat, self.skel)` accepted landing on ANY skeleton, so
        #                     person A could be validated by person B.
        m_hum = (human & skinned.reshape(seg0.shape) & (d0 > 0) & inb
                 & target_visible)

        return dict(t0=int(t0), t1=int(t1), idx=int(i), gap=int(gap),
                    rgb0=self.rgb(t0), rgb1=self.rgb(t1), d0=d0, d1=d1, K=K,
                    gt2=gt2, gt3=gt3, m_rig=m_rig, m_hum=m_hum,
                    # T_scene_cam maps optical-camera coordinates into ADT's metric scene
                    # frame. Preserve it so future dense-flow training can supervise pose
                    # without reconstructing extrinsics from the raw dataset.
                    camera_to_world0=Tc0.astype(np.float32),
                    camera_to_world1=Tc1.astype(np.float32),
                    # subsets of m_rig; do not report as separate regions in metrics
                    m_rig_moving=m_rig & moving, m_rig_static=m_rig & ~moving)
