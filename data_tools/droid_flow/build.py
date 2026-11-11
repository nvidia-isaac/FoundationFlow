# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Build DROID-Flow pairs: FoundationStereo depth, kinematic robot scene flow, gates, and QC.

For each external camera of each selected episode:
- start frames are drawn at random (fixed seed) per gap among frames where enough of the robot moves;
- joint states are interpolated to each frame's capture time (frame_received - 11 ms, timing.py);
- the robot (FR3 + Robotiq 2F-85) is rasterized at both frames with the calibrated camera; a pixel's
  motion is the motion of the mesh point it sees (perspective-correct barycentric transport);
- static background has zero motion;
- every pixel passes gates against the independently measured FoundationStereo depth (REASONS).

Two passes: the first picks pairs and runs FoundationStereo (stereo.py, external checkout); the
second (--rebuild) recomputes the ground truth of those pairs with SAM2 wrist masks
(segment_wrist.py). See docs/benchmarks/droid_flow.md.

    python -m data_tools.droid_flow.build --episodes bench_episodes.json --version bench_pairs \
        --foundation-stereo <FoundationStereo checkout> --fs-checkpoint <23-51-11/model_best_bp2.pth>
"""
import argparse
import json
import zlib
from pathlib import Path

import cv2
import h5py
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from data_tools.droid_flow import DEFAULT_ROOT
from data_tools.droid_flow.robot import Robot
from data_tools.droid_flow.timing import Timeline

# 67, 200 and 400 ms at 15 Hz: small, medium and large displacements.
GAPS = (1, 3, 6)
NMS = 15
DEPTH_ABS_M, DEPTH_REL = 0.02, 0.02
PHOTO_TOL = 12.0
MIN_ROBOT_PIXELS = 3000
MOVING_PX = 2.0
# Valid robot pixels moving more than MOVING_PX (static links do not count): about 1% of a 1280x720
# frame, so every scored pair has an evaluation region large enough to judge.
MIN_MOVING_VALID = 10_000
# Measured on the 10 development episodes (16 cameras, 9 labs): rendered gripper agreement with stereo
# depth is about twice as high with the Robotiq rotated 90 degrees about the flange axis as at any
# other angle, and whole-robot agreement peaks 20-40 ms after the camera's estimated capture time.
GRIPPER_YAW = np.pi / 2
# Exposure-time model (timing.py): joints at frame_received - 11 ms, global shutter (no readout, one
# row band). Per-camera offsets and a rolling-shutter readout did not help on held-out pairs.
DEFAULT_OFFSET_MS = -11.0
DEFAULT_READOUT_MS = 0.0
BANDS = 1
# A camera passes QC when, on its pairs, the rendered robot agrees with stereo depth on most pixels.
QC_MIN_WITHIN_TOL = 0.6
QC_MAX_MEDIAN_M = 0.015

# Per-pixel rejection reasons (bit flags); a pixel is valid when no bit is set.
REASONS = {
    'robot_depth_mismatch': 1 << 0,     # rendered robot depth disagrees with stereo depth at frame 1
    'region_boundary': 1 << 1,          # within one pixel of a robot/background boundary
    'out_of_bounds': 1 << 2,            # endpoint leaves the image
    'occluded_target': 1 << 3,          # endpoint hidden at frame 2 (robot self-occlusion or object)
    'background_changed': 1 << 4,       # background depth or colour changed: a moving non-robot object
    'background_covered': 1 << 5,       # background covered by the robot at frame 2
    'no_depth': 1 << 6,                 # stereo depth missing or out of range
    'robot_halo': 1 << 7,               # background next to the robot: unmodelled mount, cables
}
# Background within this many pixels of the robot (either frame) is not trusted to be static: the
# wrist-camera mount and cables move with the robot but are not in the mesh.
HALO_PX = 15
# A SAM2 wrist mask is used when its area is plausible against the rendered camera box in both frames.
# Its pixels still pass the per-pixel checks, which drop what leaked onto background. A pair-level
# survival threshold (0.5) looked like it separated good from bad masks on the 40 pilot pairs, but on
# the 384 full-set pairs masks beat the box in every survival range, and using them always was best
# on both the median and the worst pairs, so every plausible mask is used.
WRIST_MASK_AREA = (0.3, 3.0)


def tolerance(z):
    return np.maximum(DEPTH_ABS_M, DEPTH_REL * z)


def cam_to_base(extrinsics):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('xyz', extrinsics[3:6]).as_matrix()
    T[:3, 3] = extrinsics[:3]
    return T


class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def stereo(self, index):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            raise IndexError(index)
        rgb = frame[..., ::-1]
        w = rgb.shape[1] // 2
        return np.ascontiguousarray(rgb[:, :w]), np.ascontiguousarray(rgb[:, w:])


class Renderer:
    """Exact ray casting (Open3D/Embree): per pixel, the first triangle hit and its barycentrics."""

    def __init__(self, K, size):
        self.K, (self.w, self.h) = K, size
        fx, fy, cx, cy = K
        v, u = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1)
        self.rays = np.concatenate([np.zeros_like(d), d], -1).reshape(-1, 6)

    def cast(self, p_cam, faces, rows):
        """Ray-cast the pixel rows [r0, r1) at the mesh: triangle index (-1 = miss) and barycentrics."""
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(p_cam.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
        r0, r1 = rows
        hit = scene.cast_rays(o3d.core.Tensor(self.rays[r0 * self.w:r1 * self.w]))
        prim = hit['primitive_ids'].numpy().astype(np.int64)
        prim[prim == o3d.t.geometry.RaycastingScene.INVALID_ID] = -1
        return prim.reshape(r1 - r0, self.w), hit['primitive_uvs'].numpy().reshape(r1 - r0, self.w, 2)


def barycentric(verts, faces, tri, uv):
    """Points on the mesh `verts` at triangles `tri` (N,) with barycentrics `uv` (N, 2)."""
    f = faces[tri]
    w1, w2 = uv[:, :1], uv[:, 1:]
    return (1 - w1 - w2) * verts[f[:, 0]] + w1 * verts[f[:, 1]] + w2 * verts[f[:, 2]]


def row_bands(height, count):
    edges = np.linspace(0, height, count + 1).round().astype(int)
    return list(zip(edges[:-1], edges[1:]))


def transport(robot, render, base2cam, timeline, a, b, bands=1):
    """Robot geometry for frames a -> b with each row band posed at its own exposure time.

    Returns p1, p2 (H, W, 3) camera-frame points (p2 = the same surface point at frame b, taken at
    the time of the row it lands on), the robot mask at a, and the frame-b render (depth, mask).
    """
    R, t = base2cam[:3, :3], base2cam[:3, 3]
    h, w = render.h, render.w
    fx, fy, cx, cy = render.K
    spans = row_bands(h, bands)
    centres = [(r0 + r1) / 2 for r0, r1 in spans]

    def posed(frame, row):
        verts, faces = robot.pose(*timeline.state(timeline.time(frame, row)))
        return verts @ R.T + t, faces

    tri = np.full((h, w), -1, np.int64)
    uv = np.zeros((h, w, 2), np.float32)
    p1 = np.zeros((h, w, 3), np.float32)
    for (r0, r1), c in zip(spans, centres):
        va, faces = posed(a, c)
        tri[r0:r1], uv[r0:r1] = render.cast(va, faces, (r0, r1))
        hit = tri[r0:r1] >= 0
        p1[r0:r1][hit] = barycentric(va, faces, tri[r0:r1][hit], uv[r0:r1][hit])
    robot_a = tri >= 0

    # Frame b: the same surface point under the pose of every band; keep the band it lands in.
    vbs = [posed(b, c)[0] for c in centres]
    sel_tri, sel_uv = tri[robot_a], uv[robot_a]
    cand = np.stack([barycentric(vb, faces, sel_tri, sel_uv) for vb in vbs])          # (B, N, 3)
    rows = fy * cand[..., 1] / np.maximum(cand[..., 2], 1e-6) + cy                     # (B, N)
    landed = np.clip(np.searchsorted([r1 for _, r1 in spans], rows, side='right'), 0, bands - 1)
    own = np.arange(bands)[:, None]
    pick = np.argmin(np.abs(landed - own) + 1e-3 * own, axis=0)
    p2 = np.zeros((h, w, 3), np.float32)
    p2[robot_a] = cand[pick, np.arange(len(pick))]

    z_b = np.zeros((h, w), np.float32)
    robot_b = np.zeros((h, w), bool)
    tri_b = np.full((h, w), -1, np.int64)
    for (r0, r1), vb in zip(spans, vbs):
        tb, ub = render.cast(vb, faces, (r0, r1))
        hit = tb >= 0
        robot_b[r0:r1] = hit
        tri_b[r0:r1] = tb
        z_b[r0:r1][hit] = barycentric(vb, faces, tb[hit], ub[hit])[:, 2]
    return p1, p2, robot_a, z_b, robot_b, tri, tri_b


def motion_score(robot, timeline, a, b):
    Ta, Tb = (robot.flange_pose(timeline.frame_state(f)[0]) for f in (a, b))
    D = np.linalg.inv(Ta) @ Tb
    return np.linalg.norm(D[:3, 3]) + 0.25 * np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec())


def moving_robot_pixels(geometry, render):
    """Robot pixels whose projected motion is at least MOVING_PX, before any depth-based check."""
    p1, p2, robot_a = geometry[:3]
    fx, fy, cx, cy = render.K
    z1, z2 = np.maximum(p1[..., 2], 1e-6), np.maximum(p2[..., 2], 1e-6)
    du = fx * p2[..., 0] / z2 - fx * p1[..., 0] / z1
    dv = fy * p2[..., 1] / z2 - fy * p1[..., 1] / z1
    return int((robot_a & (np.hypot(du, dv) >= MOVING_PX)).sum())


def depth_from_stereo(fs, left, right, fx, baseline):
    disp = fs.predict_disparity_adaptive(left, right)
    with np.errstate(divide='ignore'):
        z = np.where(disp > 0.5, fx * baseline / np.maximum(disp, 1e-6), 0.0)
    return z.astype(np.float32), disp


def wrist_from_masks(robot, render, base2cam, timeline, a, b, geometry, depth, masks):
    """Label the wrist-camera assembly from SAM2 masks instead of the box model, when both masks pass QC.

    The assembly is rigid with the flange: a mask pixel's 3D point (stereo depth) moves by the flange's
    motion between the frames. Its frame-2 visibility check becomes: the endpoint lies in the frame-2
    mask and agrees with frame-2 stereo depth (build_pair's usual test, with stereo as the render).
    """
    p1, p2, robot_a, z_b, robot_b, tri_a, tri_b = geometry
    m1, m2 = masks
    parts = robot.face_parts()
    box_a = (tri_a >= 0) & (parts[np.maximum(tri_a, 0)] == 'wrist_camera')
    box_b = (tri_b >= 0) & (parts[np.maximum(tri_b, 0)] == 'wrist_camera')
    for m, box in ((m1, box_a), (m2, box_b)):
        if box.sum() < 50 or not WRIST_MASK_AREA[0] <= m.sum() / box.sum() <= WRIST_MASK_AREA[1]:
            return geometry, None
    z1, z2 = depth
    h, w = z1.shape
    fx, fy, cx, cy = render.K
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    other_a = robot_a & ~box_a
    wrist = cv2.erode(m1.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~other_a & (z1 > 0)
    Fa = robot.flange_pose(timeline.state(timeline.time(a, h / 2))[0])
    Fb = robot.flange_pose(timeline.state(timeline.time(b, h / 2))[0])
    M = base2cam @ Fb @ np.linalg.inv(Fa) @ np.linalg.inv(base2cam)
    pts = np.stack([(u - cx) / fx * z1, (v - cy) / fy * z1, z1], -1)[wrist]
    p1, p2, robot_a, z_b, robot_b = p1.copy(), p2.copy(), robot_a.copy(), z_b.copy(), robot_b.copy()
    p1[wrist] = pts
    p2[wrist] = pts @ M[:3, :3].T + M[:3, 3]
    robot_a[wrist] = True
    vis2 = m2 & ~(robot_b & ~box_b) & (z2 > 0)
    robot_b[vis2] = True
    z_b[vis2] = z2[vis2]
    return (p1, p2, robot_a, z_b, robot_b, tri_a, tri_b), wrist


def build_pair(render, geometry, rgb, depth, measured=None):
    """Scene-flow GT for one pair from `transport` geometry. Returns arrays and per-pair QC numbers.

    measured: pixels whose robot depth comes from stereo (wrist-camera mask pixels). They agree with
    stereo by construction, so the calibration QC numbers leave them out.
    """
    p1, p2, robot_a, z_render_b, robot_b = geometry[:5]

    h, w = robot_a.shape
    fx, fy, cx, cy = render.K
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    z1, z2 = depth
    reasons = np.zeros((h, w), np.uint16)
    reasons[z1 <= 0] |= REASONS['no_depth']

    # Robot: transported mesh point; background: static.
    flow = np.zeros((h, w, 2), np.float32)
    zb = np.where(robot_a, p2[..., 2], z1)
    zb_safe = np.maximum(zb, 1e-6)
    ub = np.where(robot_a, fx * p2[..., 0] / zb_safe + cx, u)
    vb_ = np.where(robot_a, fy * p2[..., 1] / zb_safe + cy, v)
    flow[..., 0], flow[..., 1] = ub - u, vb_ - v
    za = np.where(robot_a, p1[..., 2], z1)
    dz = (zb - za).astype(np.float32)

    # Region boundaries (one pixel each side) are ambiguous under any calibration error.
    kernel = np.ones((3, 3), np.uint8)
    inner = cv2.erode(robot_a.astype(np.uint8), kernel).astype(bool)
    outer = ~cv2.dilate(robot_a.astype(np.uint8), kernel).astype(bool)
    reasons[~(inner | outer)] |= REASONS['region_boundary']

    # Robot pixels must be the robot in the stereo depth too (calibration, and objects in front).
    reasons[robot_a & (np.abs(z1 - p1[..., 2]) > tolerance(p1[..., 2]))] |= REASONS['robot_depth_mismatch']

    inside = (ub >= 0) & (ub <= w - 1) & (vb_ >= 0) & (vb_ <= h - 1)
    reasons[~inside] |= REASONS['out_of_bounds']
    ui = np.clip(np.round(ub).astype(int), 0, w - 1)
    vi = np.clip(np.round(vb_).astype(int), 0, h - 1)
    # Robot endpoint visible at frame 2: it is the front surface there and stereo agrees.
    seen = robot_b[vi, ui] & (np.abs(z_render_b[vi, ui] - zb) < tolerance(zb)) \
        & (np.abs(z2[vi, ui] - zb) < tolerance(zb))
    reasons[robot_a & ~seen] |= REASONS['occluded_target']

    # Background: not covered by the robot at frame 2, and nothing else moved there.
    covered = cv2.dilate(robot_b.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    reasons[~robot_a & covered] |= REASONS['background_covered']
    halo = cv2.dilate((robot_a | robot_b).astype(np.uint8), np.ones((2 * HALO_PX + 1,) * 2, np.uint8)).astype(bool)
    reasons[~robot_a & halo] |= REASONS['robot_halo']
    g1 = cv2.GaussianBlur(cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0)
    g2 = cv2.GaussianBlur(cv2.cvtColor(rgb[1], cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0)
    changed = (np.abs(g1 - g2) > PHOTO_TOL) | (np.abs(z2 - z1) > tolerance(np.maximum(z1, 1e-3)))
    reasons[~robot_a & changed] |= REASONS['background_changed']

    valid = reasons == 0
    region = robot_a.astype(np.uint8)
    robot_px = inner & (z1 > 0)
    if measured is not None:
        robot_px &= ~measured
    residual = np.abs(z1 - p1[..., 2])[robot_px]
    qc = {
        'robot_pixels': int(robot_a.sum()),
        'robot_depth_residual_median_m': float(np.median(residual)) if residual.size else None,
        'robot_depth_within_tol': float((residual < tolerance(p1[..., 2][robot_px])).mean()) if residual.size else None,
        'valid_robot': int((valid & robot_a).sum()),
        'valid_background': int((valid & ~robot_a).sum()),
        'valid_robot_moving': int((valid & robot_a & (np.linalg.norm(flow, axis=-1) > MOVING_PX)).sum()),
        'valid_object_moving': 0,  # bench_v1 labels no held objects; the field keeps its QC schema
        'robot_flow_max_px': float(np.abs(flow[robot_a]).max()) if robot_a.any() else 0.0,
        'reasons': {k: int(((reasons & bit) > 0).sum()) for k, bit in REASONS.items()},
    }
    return {'flow': flow, 'dz': dz, 'valid': valid, 'region': region, 'reasons': reasons,
            'render_depth1': np.where(robot_a, p1[..., 2], 0).astype(np.float32)}, qc


def wrist_offset(traj):
    """DROID's logged wrist-camera pose in the end-effector frame (constant within an episode)."""
    keys = [k for k in traj['observation/camera_extrinsics'] if k.endswith('_left_gripper_offset')]
    return traj['observation/camera_extrinsics/' + keys[0]][0] if keys else None


def episode_robot(traj, robot_dir):
    return Robot(gripper_yaw=GRIPPER_YAW, wrist_camera=wrist_offset(traj), robot_dir=robot_dir)


def rebuild(args):
    """Recompute the GT of existing pairs (same frames, stored images and depth from --source)."""
    def merged(kind):
        out = {}
        for source in args.source:
            with np.load(args.out / f'{source}_{kind}.npz') as f:
                out.update({k: f[k] for k in f.files})
        return out

    masks = merged('wrist_masks') if args.wrist_masks else None
    qcs = [q for source in args.source for q in json.loads((args.out / f'{source}_qc.json').read_text())]
    episodes = {e['episode']: e for e in json.loads((args.out / args.episodes).read_text())}
    out_root = args.out / args.version
    summary = []
    for qc in qcs:
        ep = episodes[qc['episode']]
        cam = ep['cameras'][qc['camera']]
        traj = h5py.File(args.out / 'raw' / ep['episode'] / 'trajectory.h5')
        robot = episode_robot(traj, args.robot_dir or args.out / 'robot')
        timeline = Timeline(traj, qc['camera'], DEFAULT_OFFSET_MS, DEFAULT_READOUT_MS, cam['size'][1])
        d = dict(np.load(args.out / qc['file']))
        render = Renderer(cam['intrinsics'], cam['size'])
        base2cam = np.linalg.inv(cam_to_base(cam['cam2base']))
        a, b = qc['frame'], qc['frame'] + qc['gap']
        geometry = transport(robot, render, base2cam, timeline, a, b, BANDS)
        rgb, depth = (d['image1'], d['image2']), (d['depth1'], d['depth2'])
        gt, new = build_pair(render, geometry, rgb, depth)
        flags = {'wrist_from_mask': False, 'object_from_mask': False}  # object: QC schema, as above
        keys = [f"{ep['episode']}/{qc['camera']}/{f}" for f in (a, b)]
        if masks is not None and all(k in masks for k in keys):
            masked, wrist = wrist_from_masks(robot, render, base2cam, timeline, a, b, geometry, depth,
                                             [masks[k] for k in keys])
            if wrist is not None:
                gt, new = build_pair(render, masked, rgb, depth, measured=wrist)
                flags['wrist_from_mask'] = True
                flags['wrist_mask_survival'] = float(gt['valid'][wrist].mean()) if wrist.any() else 0.0
        new.update(flags)
        if new['valid_robot_moving'] < MIN_MOVING_VALID:
            print(f"{ep['episode'][:24]} {qc['camera']} t={a} g={qc['gap']} skipped: "
                  f"{new['valid_robot_moving']} valid moving robot pixels", flush=True)
            continue
        keep = {k: qc[k] for k in ('episode', 'lab', 'camera', 'frame', 'gap', 'motion_score', 'calib_iou', 'task')}
        new.update(keep, offset_ms=DEFAULT_OFFSET_MS, readout_ms=DEFAULT_READOUT_MS, bands=BANDS)
        within, med = new['robot_depth_within_tol'], new['robot_depth_residual_median_m']
        new['qc_pass'] = bool(within is not None and within >= QC_MIN_WITHIN_TOL and med <= QC_MAX_MEDIAN_M)
        out = out_root / ep['episode'] / qc['camera'] / f'{a:05d}_g{qc["gap"]}.npz'
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, image1=d['image1'], image2=d['image2'], depth1=d['depth1'], depth2=d['depth2'],
                            intrinsics=d['intrinsics'], **gt)
        new['file'] = str(out.relative_to(args.out))
        summary.append(new)
        print(f"{ep['episode'][:24]} {qc['camera']} t={a} g={qc['gap']} "
              f"in_tol={new['robot_depth_within_tol']:.3f} moving={new['valid_robot_moving']}", flush=True)
    (args.out / f'{args.version}_qc.json').write_text(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--robot-dir', type=Path, help="Menagerie models (default: <out>/robot)")
    parser.add_argument('--foundation-stereo', type=Path, help='FoundationStereo checkout (first pass only)')
    parser.add_argument('--fs-checkpoint', type=Path, help='FoundationStereo 23-51-11/model_best_bp2.pth')
    parser.add_argument('--pairs-per-gap', type=int, default=1)
    parser.add_argument('--candidates', type=int, default=6,
                        help='frames per gap that pass the motion prefilter and get stereo depth, at most')
    parser.add_argument('--seed', type=int, default=0, help='start-frame sampling seed')
    parser.add_argument('--episodes', default='bench_episodes.json', help='episode list from select_download.py')
    parser.add_argument('--rebuild', action='store_true', help='recompute GT for the pairs of --source')
    parser.add_argument('--source', nargs='+', default=['bench_pairs'],
                        help='versions whose pairs (frames, images, depth) and masks --rebuild reuses')
    parser.add_argument('--version', required=True, help='output folder and <version>_qc.json name')
    parser.add_argument('--wrist-masks', action='store_true',
                        help='label the wrist camera from <source>_wrist_masks.npz (segment_wrist.py) where they pass QC')
    args = parser.parse_args()

    episodes = json.loads((args.out / args.episodes).read_text())
    if args.rebuild:
        rebuild(args)
        return
    if args.foundation_stereo is None or args.fs_checkpoint is None:
        parser.error('the first pass needs --foundation-stereo and --fs-checkpoint')
    from data_tools.droid_flow.stereo import FoundationStereo
    fs = FoundationStereo(args.foundation_stereo, str(args.fs_checkpoint), valid_iters=32)
    summary = []
    for ep in episodes:
        raw = args.out / 'raw' / ep['episode']
        traj = h5py.File(raw / 'trajectory.h5')
        robot = episode_robot(traj, args.robot_dir or args.out / 'robot')
        for serial, cam in ep['cameras'].items():
            video = Video(raw / f'{serial}-stereo.mp4')
            timeline = Timeline(traj, serial, DEFAULT_OFFSET_MS, DEFAULT_READOUT_MS, cam['size'][1])
            n = min(video.count, len(timeline.frame_ms))
            base2cam = np.linalg.inv(cam_to_base(cam['cam2base']))
            render = Renderer(cam['intrinsics'], cam['size'])
            used = []
            # Largest gap first: its windows are the longest, so it is the hardest to fit once NMS has
            # spent frames.
            for gap in sorted(GAPS, reverse=True):
                # Start frames at random (fixed seed per episode, camera and gap) among those whose robot
                # moves enough, not the fastest moments: peak speed brings motion blur and timing error.
                starts = np.arange(2, n - gap - 2, 2)
                rng = np.random.default_rng([args.seed, zlib.crc32(f"{ep['episode']}/{serial}/{gap}".encode())])
                kept = tried = 0
                for i in rng.permutation(starts).tolist():
                    if kept == args.pairs_per_gap or tried == args.candidates:
                        break
                    if any(abs(i - j) < NMS for j in used):
                        continue
                    # Robot visibility and motion need no depth: check them before FoundationStereo.
                    geometry = transport(robot, render, base2cam, timeline, i, i + gap, BANDS)
                    if geometry[2].sum() < MIN_ROBOT_PIXELS or moving_robot_pixels(geometry, render) < MIN_MOVING_VALID:
                        continue
                    tried += 1
                    score = motion_score(robot, timeline, i, i + gap)
                    (l1, r1), (l2, r2) = video.stereo(i), video.stereo(i + gap)
                    z1, _ = depth_from_stereo(fs, l1, r1, cam['intrinsics'][0], cam['baseline_m'])
                    z2, _ = depth_from_stereo(fs, l2, r2, cam['intrinsics'][0], cam['baseline_m'])
                    gt, qc = build_pair(render, geometry, (l1, l2), (z1, z2))
                    qc.update({'episode': ep['episode'], 'lab': ep['lab'], 'camera': serial, 'frame': i,
                               'gap': gap, 'motion_score': float(score), 'calib_iou': cam['iou'],
                               'task': ep['task']})
                    within, med = qc['robot_depth_within_tol'], qc['robot_depth_residual_median_m']
                    qc['qc_pass'] = bool(within is not None and within >= QC_MIN_WITHIN_TOL and med <= QC_MAX_MEDIAN_M)
                    if qc['robot_pixels'] < MIN_ROBOT_PIXELS or qc['valid_robot_moving'] < MIN_MOVING_VALID:
                        continue
                    used.append(i)
                    kept += 1
                    out = args.out / args.version / ep['episode'] / serial / f'{i:05d}_g{gap}.npz'
                    out.parent.mkdir(parents=True, exist_ok=True)
                    K = np.array(cam['intrinsics'], np.float32)
                    np.savez_compressed(out, image1=l1, image2=l2, depth1=z1, depth2=z2, intrinsics=K, **gt)
                    qc['file'] = str(out.relative_to(args.out))
                    summary.append(qc)
                    print(f"{ep['episode'][:24]} {serial} t={i} g={gap} robot_px={qc['robot_pixels']} "
                          f"res_med={qc['robot_depth_residual_median_m']} in_tol={qc['robot_depth_within_tol']} "
                          f"valid_robot={qc['valid_robot']}", flush=True)
    (args.out / f'{args.version}_qc.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
