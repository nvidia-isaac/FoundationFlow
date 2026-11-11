# Adapted from spring_utils (https://github.com/cv-stuttgart/spring_utils). See THIRD_PARTY_NOTICES.md.

"""Spring scene-flow ``train`` frames with ground truth, for evaluation."""

import os
from glob import glob

import numpy as np
import torch
import torch.utils.data as data
from PIL import Image

from data_tools.io import flow as flow_IO

# Depth units the model sees: metric depth (fx / disparity) times this factor.
DEPTH_SCALE = 0.15

# Evaluated scenes; 26 and 27 carry large motion.
SPRING_VAL_SCENES = (12, 15, 17, 24, 26, 27, 32, 39, 44)


def _spread(frames, count):
    """Pick ``count`` frames spread evenly over the whole scene (all frames when ``None``)."""

    frames = list(frames)
    if count is None or count >= len(frames):
        return frames
    if count == 1:
        return frames[:1]
    step = (len(frames) - 1) / (count - 1)
    return [frames[round(index * step)] for index in range(count)]


class SpringSceneFlowDataset(data.Dataset):
    """Left camera, forward direction samples of the Spring ``train`` split.

    Each sample is ``(image1, image2, depth1, depth2, flow_gt, disp1_gt, disp2_gt,
    intrinsics, (frame, scene, cam, direction))``. Images are 1920x1080 BGR; the 4K
    ground truth is subsampled ``[::2, ::2]`` to image resolution.

    ``disp_path`` is a tree ``<disp_path>/train/<scene>/disp1_left/disp1_left_XXXX.dsp5``
    of 1920x1080 estimated disparity. With ``use_estimated_disp=False`` the input
    disparity is the (subsampled) GT disparity instead, an upper bound.
    """

    def __init__(self, root, disp_path=None, use_estimated_disp=True, max_samples_per_scene=10,
                 scenes=SPRING_VAL_SCENES):
        super().__init__()

        seq_root = os.path.join(root, "train")
        if not os.path.exists(seq_root):
            raise ValueError(f"Spring train directory does not exist: {seq_root}")

        self.use_estimated_disp = use_estimated_disp
        self.seq_root = seq_root
        self.disp_root = os.path.join(disp_path, "train") if use_estimated_disp else seq_root
        self.data_list = []
        excluded_incomplete = 0

        cam, direction = "left", "FW"
        for scene in sorted(os.listdir(seq_root)):
            if scenes is not None and int(scene) not in scenes:
                continue

            intrinsics_list = []
            with open(os.path.join(seq_root, scene, "cam_data", "intrinsics.txt")) as f:
                for row in f:
                    intrinsics_list.append(torch.tensor([float(x) for x in row.split(" ")]))

            images = sorted(glob(os.path.join(seq_root, scene, f"frame_{cam}", "*.png")))
            for frame in _spread(range(1, len(images)), max_samples_per_scene):
                record = (frame, scene, cam, direction, intrinsics_list[frame - 1])
                if self._record_is_complete(record):
                    self.data_list.append(record)
                else:
                    excluded_incomplete += 1

        print(
            f"Spring loaded {len(self.data_list)} complete datapoints"
            f" ({excluded_incomplete} incomplete excluded)"
        )

    def _record_is_complete(self, frame_data):
        """Return whether every input and label needed by one record exists."""

        frame, scene, cam, direction, _ = frame_data
        other_frame = frame + 1 if direction == "FW" else frame - 1
        root, disp = self.seq_root, self.disp_root
        required = [
            os.path.join(root, scene, f"frame_{cam}", f"frame_{cam}_{frame:04d}.png"),
            os.path.join(root, scene, f"frame_{cam}", f"frame_{cam}_{other_frame:04d}.png"),
            os.path.join(disp, scene, f"disp1_{cam}", f"disp1_{cam}_{frame:04d}.dsp5"),
            os.path.join(disp, scene, f"disp1_{cam}", f"disp1_{cam}_{other_frame:04d}.dsp5"),
            os.path.join(root, scene, f"disp1_{cam}", f"disp1_{cam}_{frame:04d}.dsp5"),
            os.path.join(
                root, scene, f"disp2_{direction}_{cam}", f"disp2_{direction}_{cam}_{frame:04d}.dsp5"
            ),
            os.path.join(
                root, scene, f"flow_{direction}_{cam}", f"flow_{direction}_{cam}_{frame:04d}.flo5"
            ),
        ]
        return all(os.path.isfile(path) for path in required)

    def load_images_depth(self, frame_data):
        frame, scene, cam, direction, _ = frame_data
        othertimestep = frame + 1 if direction == "FW" else frame - 1

        img1_path = os.path.join(self.seq_root, scene, f"frame_{cam}", f"frame_{cam}_{frame:04d}.png")
        img2_path = os.path.join(self.seq_root, scene, f"frame_{cam}", f"frame_{cam}_{othertimestep:04d}.png")
        # The model expects BGR (as loaded by cv2); PIL loads RGB.
        img1 = np.asarray(Image.open(img1_path))[..., ::-1].copy()
        img2 = np.asarray(Image.open(img2_path))[..., ::-1].copy()
        img1 = torch.from_numpy(img1).permute(2, 0, 1).float()
        img2 = torch.from_numpy(img2).permute(2, 0, 1).float()

        disp1_path = os.path.join(self.disp_root, scene, f"disp1_{cam}", f"disp1_{cam}_{frame:04d}.dsp5")
        disp2_path = os.path.join(self.disp_root, scene, f"disp1_{cam}", f"disp1_{cam}_{othertimestep:04d}.dsp5")
        disp1 = torch.from_numpy(flow_IO.readDispFile(disp1_path)).float()
        disp2 = torch.from_numpy(flow_IO.readDispFile(disp2_path)).float()

        if not self.use_estimated_disp:
            # 4K GT disparity -> image resolution.
            disp1 = disp1[::2, ::2]
            disp2 = disp2[::2, ::2]
        return img1, img2, disp1, disp2

    def load_ground_truth(self, frame_data):
        frame, scene, cam, direction, _ = frame_data

        disp1_gt_path = os.path.join(self.seq_root, scene, f"disp1_{cam}", f"disp1_{cam}_{frame:04d}.dsp5")
        disp3_gt_path = os.path.join(
            self.seq_root, scene, f"disp2_{direction}_{cam}", f"disp2_{direction}_{cam}_{frame:04d}.dsp5"
        )
        flow_gt_path = os.path.join(
            self.seq_root, scene, f"flow_{direction}_{cam}", f"flow_{direction}_{cam}_{frame:04d}.flo5"
        )
        disp1_gt = torch.from_numpy(flow_IO.readDispFile(disp1_gt_path)).float()
        disp3_gt = torch.from_numpy(flow_IO.readDispFile(disp3_gt_path)).float()
        flow_gt = torch.from_numpy(flow_IO.readFlowFile(flow_gt_path)).float()

        # 4K ground truth -> image resolution (every second value in both directions).
        return flow_gt[::2, ::2], disp1_gt[::2, ::2], disp3_gt[::2, ::2]

    def __getitem__(self, index):
        frame_data = self.data_list[index]
        intrinsics = frame_data[4]

        img1, img2, disp1, disp2 = self.load_images_depth(frame_data)

        # Input disparity is NaN/inf in sky and occluded regions, and clip(min=) passes NaN
        # through: zero it first so it clips to a large but finite far depth.
        disp1 = torch.nan_to_num(disp1, nan=0.0, posinf=0.0, neginf=0.0)
        disp2 = torch.nan_to_num(disp2, nan=0.0, posinf=0.0, neginf=0.0)
        depth1 = intrinsics[0] / disp1.clip(min=0.001)
        depth2 = intrinsics[0] / disp2.clip(min=0.001)

        flow2d_gt, disp1_gt, disp3_gt = self.load_ground_truth(frame_data)
        return img1, img2, depth1, depth2, flow2d_gt, disp1_gt, disp3_gt, intrinsics, frame_data[:4]

    def __len__(self):
        return len(self.data_list)
