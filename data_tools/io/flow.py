# Adapted from flow_library (https://github.com/cv-stuttgart/flow_library). See THIRD_PARTY_NOTICES.md.
# Copyright (c) 2022 Lukas Mehl. MIT License.
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Modifications are licensed under the NVIDIA License (non-commercial), see LICENSE.

"""Read and write optical flow and disparity in the KITTI and Spring formats.

Missing ground truth is returned as ``np.nan``: the metrics treat a non-finite
GT value as "no label", so invalid pixels must never be read back as zero.

- KITTI: 16-bit PNG. Flow is ``(u, v, valid)`` with ``u = (raw - 2**15) / 64``;
  disparity is ``raw / 256`` with ``0`` meaning invalid.
- Spring: HDF5 ``.flo5`` (key ``flow``) and ``.dsp5`` (key ``disparity``).
"""

import h5py
import numpy as np
import png


def readFlowFile(filepath):
    """Read flow as an ``H x W x 2`` array (KITTI ``.png`` or Spring ``.flo5``)."""

    if filepath.endswith(".png"):
        return readPngFlow(filepath)
    if filepath.endswith(".flo5"):
        return readFlo5Flow(filepath)
    raise ValueError(f"readFlowFile: Unknown file format for {filepath}")


def readDispFile(filepath):
    """Read disparity as an ``H x W`` array (KITTI ``.png`` or Spring ``.dsp5``)."""

    if filepath.endswith(".png"):
        return readPngDisp(filepath)
    if filepath.endswith(".dsp5"):
        return readDsp5Disp(filepath)
    raise ValueError(f"readDispFile: Unknown file format for {filepath}")


def writeDispFile(disp, filepath):
    """Write an ``H x W`` disparity (KITTI ``.png`` or Spring ``.dsp5``)."""

    if len(disp.shape) != 2:
        raise IOError(f"writeDispFile {filepath}: expected shape height x width but received {disp.shape}")
    if filepath.endswith(".png"):
        writePngDisp(disp, filepath)
    elif filepath.endswith(".dsp5"):
        writeDsp5File(disp, filepath)
    else:
        raise ValueError(f"writeDispFile: Unknown file format for {filepath}")


def readPngFlow(filepath):
    """KITTI flow PNG; pixels with ``valid == 0`` are ``nan``."""

    flow_object = png.Reader(filename=filepath)
    flow_direct = flow_object.asDirect()
    flow_data = list(flow_direct[2])
    (w, h) = flow_direct[3]["size"]
    flow = np.zeros((h, w, 3), dtype=np.float64)
    for i in range(len(flow_data)):
        flow[i, :, 0] = flow_data[i][0::3]
        flow[i, :, 1] = flow_data[i][1::3]
        flow[i, :, 2] = flow_data[i][2::3]

    invalid_idx = flow[:, :, 2] == 0
    flow[:, :, 0:2] = (flow[:, :, 0:2] - 2 ** 15) / 64.0
    flow[invalid_idx, 0] = np.nan
    flow[invalid_idx, 1] = np.nan
    return flow[:, :, :2]


def readPngDisp(filepath):
    """KITTI disparity PNG; zero (no label) is ``nan``."""

    image_object = png.Reader(filename=filepath)
    image_direct = image_object.asDirect()
    image_data = list(image_direct[2])
    (w, h) = image_direct[3]["size"]
    channel = len(image_data[0]) // w
    if channel != 1:
        raise IOError("read png disp: assumed channels to be 1!")
    disp = np.zeros((h, w), dtype=np.float64)
    for i in range(len(image_data)):
        disp[i, :] = image_data[i][:]
    disp[disp == 0] = np.nan
    return disp[:, :] / 256.0


def writePngDisp(disp, filepath):
    """KITTI disparity PNG (``disp * 256`` as uint16; ``nan`` becomes 0, i.e. invalid)."""

    disp = 256 * disp
    width = disp.shape[1]
    height = disp.shape[0]
    disp = np.clip(disp, 0, 2 ** 16 - 1)
    disp = np.nan_to_num(disp).astype(np.uint16)
    disp = np.reshape(disp, (-1, width))
    with open(filepath, "wb") as f:
        writer = png.Writer(width=width, height=height, bitdepth=16, greyscale=True)
        writer.write(f, disp)


def readFlo5Flow(filename):
    with h5py.File(filename, "r") as f:
        if "flow" not in f.keys():
            raise IOError(f"File {filename} does not have a 'flow' key. Is this a valid flo5 file?")
        return f["flow"][()]


def readDsp5Disp(filename):
    with h5py.File(filename, "r") as f:
        if "disparity" not in f.keys():
            raise IOError(f"File {filename} does not have a 'disparity' key. Is this a valid dsp5 file?")
        return f["disparity"][()]


def writeDsp5File(disp, filename):
    with h5py.File(filename, "w") as f:
        f.create_dataset("disparity", data=disp, compression="gzip", compression_opts=5)
