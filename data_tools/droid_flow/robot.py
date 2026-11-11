# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""DROID robot model: Franka FR3 with a Robotiq 2F-85 at the flange (MuJoCo Menagerie meshes).

`Robot.pose(joints, gripper)` returns world-frame (robot base) triangle meshes of every visual
geom, so the same triangles at two time steps give each surface point's 3D motion. The models are
MuJoCo Menagerie's `franka_fr3` and `robotiq_2f85` directories, copied under
`<droid_flow root>/robot/` (see docs/benchmarks/droid_flow.md).
"""
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from data_tools.droid_flow import DEFAULT_ROOT

ROBOT_DIR = DEFAULT_ROOT / 'robot'
# Robotiq 2F-85 driver joint range is [0, 0.8] rad; DROID's gripper_position is 0 open, 1 closed.
DRIVER_CLOSED_RAD = 0.8
# Wrist ZED Mini body as a box in its left-camera frame (x right, y down, z forward), from the
# Stereolabs datasheet: 124.5 x 30.5 x 26.5 mm, left lens half the 63 mm baseline left of centre at
# the front face. A centre fitted to stereo depth on the pilot (24 mm) was no
# better on the 75 full-set episodes, so the datasheet values are used.
ZED_MINI_SIZE = np.array([0.1245, 0.0305, 0.0265])
ZED_MINI_CENTRE = np.array([0.0315, 0.0, -0.0265 / 2])


class Robot:
    def __init__(self, gripper_yaw=0.0, wrist_camera=None, robot_dir=ROBOT_DIR):
        """wrist_camera: DROID's <serial>_left_gripper_offset (xyz, euler xyz), camera in the
        end-effector (flange) frame; adds the ZED Mini body, rigid with the flange.
        robot_dir: folder holding Menagerie's franka_fr3/ and robotiq_2f85/."""
        robot_dir = Path(robot_dir)
        arm = mujoco.MjSpec.from_file(str(robot_dir / 'franka_fr3/fr3.xml'))
        hand = mujoco.MjSpec.from_file(str(robot_dir / 'robotiq_2f85/2f85.xml'))
        # Match the solver options MuJoCo keeps on attach (the arm's), so attaching raises no conflict
        # warning (which MuJoCo would append to MUJOCO_LOG.TXT in the working directory).
        hand.option.impratio = arm.option.impratio
        hand.option.cone = arm.option.cone
        site = arm.site('attachment_site')
        site.quat = [np.cos(gripper_yaw / 2), 0, 0, np.sin(gripper_yaw / 2)]
        arm.attach(hand, site=site, prefix='hand_')
        self.model = arm.compile()
        self.data = mujoco.MjData(self.model)
        self.arm_qpos = [self.model.jnt_qposadr[self.model.joint(f'fr3_joint{i}').id] for i in range(1, 8)]
        self.flange = self.model.site('attachment_site').id
        self.meshes = self._visual_meshes()
        self.wrist = None
        # The attachment site carries the gripper's mounting yaw; DROID's end-effector frame (where
        # cartesian_position and the wrist-camera offset live) is the site frame without it.
        self.site_to_ee = Rotation.from_euler('z', -gripper_yaw).as_matrix()
        if wrist_camera is not None:
            box = trimesh.creation.box(extents=ZED_MINI_SIZE)
            box.apply_translation(ZED_MINI_CENTRE)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler('xyz', wrist_camera[3:6]).as_matrix()
            T[:3, 3] = wrist_camera[:3]
            box.apply_transform(T)  # now in the flange frame
            self.wrist = (np.asarray(box.vertices, np.float64), np.asarray(box.faces, np.int64))

    def _visual_meshes(self):
        """(geom id, vertices in geom frame, faces) for every mesh geom drawn in the visual groups."""
        out = []
        for g in range(self.model.ngeom):
            if self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or self.model.geom_group[g] > 2:
                continue
            m = self.model.geom_dataid[g]
            v0, nv = self.model.mesh_vertadr[m], self.model.mesh_vertnum[m]
            f0, nf = self.model.mesh_faceadr[m], self.model.mesh_facenum[m]
            out.append((g, self.model.mesh_vert[v0:v0 + nv].copy(), self.model.mesh_face[f0:f0 + nf].copy()))
        return out

    def _settle_gripper(self, gripper):
        """Solve the 2F-85 closed linkage for a driver angle by stepping its position actuator."""
        ctrl = [a for a in range(self.model.nu) if self.model.actuator(a).name.startswith('hand_')]
        for a in ctrl:
            lo, hi = self.model.actuator_ctrlrange[a]
            self.data.ctrl[a] = lo + float(np.clip(gripper, 0, 1)) * (hi - lo)
        arm = self.data.qpos[self.arm_qpos].copy()
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)
            self.data.qpos[self.arm_qpos] = arm
            self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def pose(self, joints, gripper, part=None):
        """World-frame vertices (V, 3), faces (F, 3) at one time step; part='hand' keeps the gripper."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos] = joints
        mujoco.mj_forward(self.model, self.data)
        self._settle_gripper(gripper)
        verts, faces, offset = [], [], 0
        for g, v, f in self.meshes:
            if part == 'hand' and not self.model.geom(g).name.startswith('hand_') and \
                    not self.model.body(self.model.geom_bodyid[g]).name.startswith('hand_'):
                continue
            rot = self.data.geom_xmat[g].reshape(3, 3)
            verts.append(v @ rot.T + self.data.geom_xpos[g])
            faces.append(f + offset)
            offset += len(v)
        if self.wrist is not None:
            v, f = self.wrist
            rot = self.data.site_xmat[self.flange].reshape(3, 3) @ self.site_to_ee
            verts.append(v @ rot.T + self.data.site_xpos[self.flange])
            faces.append(f + offset)
        return np.concatenate(verts).astype(np.float32), np.concatenate(faces).astype(np.int32)

    def face_parts(self):
        """Part name of every face, in the order pose() returns them: arm, gripper, fingers, wrist_camera."""
        labels = []
        for g, _, f in self.meshes:
            body = self.model.body(self.model.geom_bodyid[g]).name
            if not body.startswith('hand_'):
                part = 'arm'
            elif body in ('hand_base', 'hand_base_mount'):
                part = 'gripper'
            else:
                part = 'fingers'
            labels += [part] * len(f)
        if self.wrist is not None:
            labels += ['wrist_camera'] * len(self.wrist[1])
        return np.array(labels)

    def grasp_point(self):
        """World-frame midpoint between the two finger pads, for the robot last posed by pose()."""
        pads = [self.model.body(n).id for n in ('hand_left_pad', 'hand_right_pad')]
        return self.data.xpos[pads].mean(0).copy()

    def flange_pose(self, joints):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos] = joints
        mujoco.mj_forward(self.model, self.data)
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[self.flange].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self.flange]
        return T


def export_obj(robot, joints, gripper, path):
    v, f = robot.pose(joints, gripper)
    trimesh.Trimesh(v, f, process=False).export(path)
