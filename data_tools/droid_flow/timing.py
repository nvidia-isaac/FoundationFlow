# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""When each image row of a DROID camera frame was exposed, and the robot state at that time.

DROID logs `frame_received`, the ZED SDK image timestamp, and `estimated_capture`, which is
`frame_received` minus a hard-coded 41 ms (2.5 frame periods at 60 fps), not a measurement. Joint
states are logged at the robot read, 11-16 ms after `frame_received`. The ZED 2 has a hardware-
synchronized rolling shutter, so row y is exposed at

    t(y) = frame_received + offset + (y / H - 0.5) * readout

with `offset` and `readout` global (-11 ms and 0 on the pilot; per-camera offsets and a rolling-
shutter readout did not help on held-out pairs). Joint positions and the gripper are interpolated
linearly in robot read time.

Video frame i is timestamp i. Each stereo MP4 has one frame fewer than the timestamp log; the missing
one is the last: an off-by-one at the start would put the best timing offset near +56 ms, while the
per-camera fits cluster around -9 ms.
"""
import numpy as np

FRAME_PERIOD_MS = 1000.0 / 60.0


class Timeline:
    def __init__(self, traj, serial, offset_ms=0.0, readout_ms=0.0, height=720):
        self.frame_ms = traj[f'observation/timestamp/cameras/{serial}_frame_received'][:].astype(np.float64)
        self.robot_ms = traj['observation/timestamp/robot_state/read_start'][:].astype(np.float64)
        self.q = traj['observation/robot_state/joint_positions'][:]
        self.g = traj['observation/robot_state/gripper_position'][:]
        self.offset_ms, self.readout_ms, self.height = offset_ms, readout_ms, height

    def time(self, frame, row):
        return self.frame_ms[frame] + self.offset_ms + (row / self.height - 0.5) * self.readout_ms

    def state(self, ms):
        joints = np.array([np.interp(ms, self.robot_ms, self.q[:, j]) for j in range(7)])
        return joints, float(np.interp(ms, self.robot_ms, self.g))

    def frame_state(self, frame):
        """Robot state at the frame's centre row (used for pair ranking and global-shutter callers)."""
        return self.state(self.time(frame, self.height / 2))
