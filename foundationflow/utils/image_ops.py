# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Input preparation shared by the inference API and every evaluation script.

A mismatch in preprocessing does not raise, it only changes the numbers, so
there is one implementation.
"""
import torch
import torch.nn.functional as F


def normalize_image(image):
    """ImageNet normalization, with a BGR->RGB channel swap.

    Images enter in BGR order, as loaded by ``cv2.imread``, and are converted to
    RGB here.
    """
    image = image[:, [2, 1, 0]]
    mean = torch.as_tensor([0.485, 0.456, 0.406], device=image.device)
    std = torch.as_tensor([0.229, 0.224, 0.225], device=image.device)
    return (image / 255.0).sub_(mean[:, None, None]).div_(std[:, None, None])


def prepare_images_and_depths(image1, image2, depth1, depth2, depth_scale=0.2, coarsest_scale=16):
    """Pad to the coarsest pyramid level, normalize images, scale depths.

    ``coarsest_scale=16`` is the decoder's coarsest stride, so inputs are padded
    to a multiple of it. ``depth_scale`` converts the input depth into the
    model's depth units (see ``FoundationFlow.predict``).

    Returns the padding used, so callers can crop predictions back to the input size.
    """
    ht, wd = image1.shape[-2:]
    pad_h = (-ht) % coarsest_scale
    pad_w = (-wd) % coarsest_scale

    image1 = F.pad(image1, [0, pad_w, 0, pad_h], mode='replicate')
    image2 = F.pad(image2, [0, pad_w, 0, pad_h], mode='replicate')
    depth1 = F.pad(depth1[:, None], [0, pad_w, 0, pad_h], mode='replicate')[:, 0]
    depth2 = F.pad(depth2[:, None], [0, pad_w, 0, pad_h], mode='replicate')[:, 0]

    depth1 = (depth_scale * depth1).float()
    depth2 = (depth_scale * depth2).float()
    image1 = normalize_image(image1.float())
    image2 = normalize_image(image2.float())

    return image1, image2, depth1, depth2, (pad_w, pad_h)
