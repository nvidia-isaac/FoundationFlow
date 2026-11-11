# Adapted from RAFT-3D (https://github.com/princeton-vl/RAFT-3D). See THIRD_PARTY_NOTICES.md.
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Modifications are licensed under the NVIDIA Source Code License (non-commercial), see LICENSE.

"""KITTI Scene Flow 2015 training frames with ground truth, for evaluation."""

import csv
import os.path as osp
from glob import glob

import cv2
import numpy as np
import torch
import torch.utils.data as data

from data_tools.io import flow as flow_IO

# Evaluated frames: the last 43 of the 200 training frames (every frame of the
# 2011_09_29 and 2011_10_03 recordings).
KITTI_VAL_FRAMES = tuple(range(157, 200))


def kitti_frame_ids(frames):
    """Return zero-padded KITTI frame IDs such as ``000157``."""

    return [f"{frame:06d}" for frame in frames]


def read_intrinsics(calib_file, calibration="rect"):
    """Left colour camera ``(fx, fy, cx, cy)`` of a KITTI scene-flow frame.

    The scene-flow images are rectified (1242x375, ``S_rect_02``), so their camera is
    ``P_rect_02`` (``rect``). ``K_02`` (``k02``) belongs to the raw 1392x512 sensor: with it,
    depth from disparity is stretched by about 4/3 and offset laterally, so a static scene is
    no longer rigid. ``k02`` is kept to compare with methods that use it (RAFT-3D, MS-RAFT-3D).
    """

    key = {"rect": "P_rect_02:", "k02": "K_02:"}[calibration]
    with open(calib_file) as f:
        for row in csv.reader(f, delimiter=" "):
            if row[0] == key:
                values = np.array(row[1:], dtype=np.float64)
                matrix = values.reshape(3, 4)[:, :3] if values.size == 12 else values.reshape(3, 3)
                return np.array([matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]])
    raise ValueError(f"{key} not found in {calib_file}")


class KITTIEval(data.Dataset):
    """KITTI 2015 ``training`` frames: images, input disparity, intrinsics, and GT.

    The top ``crop`` rows (sky, no ground truth) are removed from the images and the
    input disparity and ``cy`` is shifted to match; the GT is returned full-size and
    cropped by the caller. The input disparity is ``<disparity_root>/<id>_{10,11}.png``
    (16-bit PNG, ``disp * 256``).
    """

    crop = 80

    def __init__(self, root, disparity_root, calibration="rect"):
        split_dir = osp.join(root, "training")
        self.data_list = [
            osp.basename(file)[:6] for file in sorted(glob(osp.join(split_dir, "image_2", "*10.png")))
        ]

        self.image1_list = []
        self.image2_list = []
        self.disp1_list = []
        self.disp2_list = []
        self.calib_list = []
        self.gt_d1_list = []
        self.gt_d2_list = []
        self.gt_fl_list = []
        for data_number in self.data_list:
            self.image1_list.append(osp.join(split_dir, "image_2", f"{data_number}_10.png"))
            self.image2_list.append(osp.join(split_dir, "image_2", f"{data_number}_11.png"))
            self.disp1_list.append(osp.join(disparity_root, f"{data_number}_10.png"))
            self.disp2_list.append(osp.join(disparity_root, f"{data_number}_11.png"))
            self.calib_list.append(osp.join(split_dir, "calib_cam_to_cam", f"{data_number}.txt"))
            self.gt_d1_list.append(osp.join(split_dir, "disp_occ_0", f"{data_number}_10.png"))
            self.gt_d2_list.append(osp.join(split_dir, "disp_occ_1", f"{data_number}_10.png"))
            self.gt_fl_list.append(osp.join(split_dir, "flow_occ", f"{data_number}_10.png"))

        self.intrinsics_list = [read_intrinsics(f, calibration) for f in self.calib_list]

    def __len__(self):
        return len(self.image1_list)

    def __getitem__(self, index):
        # copy: cy is shifted by the crop below, and the cached list must keep the uncropped value.
        intrinsics = self.intrinsics_list[index].copy()
        image1 = cv2.imread(self.image1_list[index])
        image2 = cv2.imread(self.image2_list[index])

        disp1 = cv2.imread(self.disp1_list[index], cv2.IMREAD_ANYDEPTH) / 256.0
        disp2 = cv2.imread(self.disp2_list[index], cv2.IMREAD_ANYDEPTH) / 256.0

        image1 = image1[self.crop:]
        image2 = image2[self.crop:]
        disp1 = disp1[self.crop:]
        disp2 = disp2[self.crop:]
        intrinsics[3] -= self.crop

        image1 = torch.from_numpy(image1).float().permute(2, 0, 1)
        image2 = torch.from_numpy(image2).float().permute(2, 0, 1)
        disp1 = torch.from_numpy(disp1).float()
        disp2 = torch.from_numpy(disp2).float()
        intrinsics = torch.from_numpy(intrinsics).float()

        gt_d1 = flow_IO.readDispFile(self.gt_d1_list[index])
        gt_d2 = flow_IO.readDispFile(self.gt_d2_list[index])
        gt_fl = flow_IO.readFlowFile(self.gt_fl_list[index])

        return image1, image2, disp1, disp2, intrinsics, gt_d1, gt_d2, gt_fl
