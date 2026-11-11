# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""MegaSaM depth for the TAPVid-3D Panoptic Studio videos, the input depth of eval.panoptic_studio.

Two steps::

    # 1. Shard manifests: the sorted video list, cut into 4 contiguous shards.
    python data_tools/panoptic_studio_megasam.py manifests --data-root data/pstudio_flow_v1

    # 2. MegaSaM per shard, inside a TAPIP3D checkout's environment (it provides MegaSaM).
    python data_tools/panoptic_studio_megasam.py run --tapip3d /path/to/TAPIP3D \
        --data-root data/pstudio_flow_v1 --shard 0

Step 2 writes ``megasam/shard<k>/<index>.h5`` (``depths``, ``intrinsics``, ``extrinsics``), where
``<index>`` is the video's rank in its sorted shard manifest, and an ``<index>.confirm`` marker so
an interrupted run resumes. MegaSaM runs with the released intrinsics (its focal is fixed from
the dataset), Depth Anything v1 as its depth prior and a 384x512-pixel working resolution; depth
is resized back to the 512x512 frames bilinearly. This file depends only on numpy, h5py, Pillow
and TAPIP3D, so it runs in TAPIP3D's own environment without this repository's dependencies.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

SHARDS = 4
DEPTH_MODEL = "dav1"
RESOLUTION = 384 * 512


def write_manifests(root: Path) -> None:
    """Sorted list of the ``pstudio/*.npz`` videos, split into SHARDS contiguous shards."""

    names = sorted(path.name for path in (root / "pstudio").glob("*.npz"))
    if not names:
        raise FileNotFoundError(f"no videos under {root / 'pstudio'}")
    (root / "pstudio_full.txt").write_text("".join(f"{name}\n" for name in names))
    for shard in range(SHARDS):
        part = names[shard * len(names) // SHARDS:(shard + 1) * len(names) // SHARDS]
        (root / f"pstudio_full_shard{shard}.txt").write_text("".join(f"{name}\n" for name in part))
    print(f"{len(names)} videos in {SHARDS} shards")


def _decode_frames(values: np.ndarray) -> np.ndarray:
    frames = []
    for value in values:
        with Image.open(BytesIO(bytes(value))) as image:
            frames.append(np.asarray(image.convert("RGB")))
    return np.stack(frames)


def _intrinsics(parameters: np.ndarray, frames: int) -> np.ndarray:
    values = np.asarray(parameters, dtype=np.float32)
    if values.shape == (4,):
        values = np.repeat(values[None], frames, axis=0)
    if values.shape != (frames, 4):
        raise ValueError(f"invalid intrinsic parameter shape: {values.shape}")
    matrices = np.repeat(np.eye(3, dtype=np.float32)[None], frames, axis=0)
    matrices[:, 0, 0] = values[:, 0]
    matrices[:, 1, 1] = values[:, 1]
    matrices[:, 0, 2] = values[:, 2]
    matrices[:, 1, 2] = values[:, 3]
    return matrices


def run_megasam(root: Path, tapip3d: Path, shard: int, start: int, stop: int | None) -> None:
    # MegaSaM's driver script launches its stages with the `python` on PATH, so this must run
    # inside the TAPIP3D environment.
    sys.path.insert(0, str(tapip3d.resolve()))
    from annotation.megasam import MegaSAMAnnotator

    manifest = root / f"pstudio_full_shard{shard}.txt"
    names = sorted(line.strip() for line in manifest.read_text().splitlines() if line.strip())
    stop = len(names) if stop is None else stop
    if not 0 <= start < stop <= len(names):
        raise ValueError("invalid start/stop range")
    output_root = root / "megasam" / f"shard{shard}"
    output_root.mkdir(parents=True, exist_ok=True)
    annotator = MegaSAMAnnotator(use_gt_intrinsics=True, depth_model=DEPTH_MODEL, resolution=RESOLUTION)

    for index in range(start, stop):
        source = root / "pstudio" / names[index]
        output = output_root / f"{index}.h5"
        confirm = output_root / f"{index}.confirm"
        if output.is_file() and confirm.is_file():
            print(f"{index + 1}/{len(names)} cached {source.name}", flush=True)
            continue
        with np.load(source, allow_pickle=True) as archive:
            frames = _decode_frames(archive["images_jpeg_bytes"])
            intrinsics = _intrinsics(archive["fx_fy_cx_cy"], len(frames))

        started = time.monotonic()
        depths, estimated_intrinsics, extrinsics = annotator.process_video(
            frames, gt_intrinsics=intrinsics, return_raw_depths=False
        )
        expected_shapes = {
            "depths": frames.shape[:3],
            "intrinsics": (len(frames), 3, 3),
            "extrinsics": (len(frames), 4, 4),
        }
        values = {"depths": depths, "intrinsics": estimated_intrinsics, "extrinsics": extrinsics}
        for key, value in values.items():
            if value.shape != expected_shapes[key]:
                raise ValueError(f"{source}: {key} has {value.shape}, expected {expected_shapes[key]}")
            if not np.isfinite(value).all():
                raise ValueError(f"{source}: {key} contains non-finite values")
        if (depths < 0).any():
            raise ValueError(f"{source}: depths must be non-negative")

        partial = output.with_suffix(".h5.part")
        with h5py.File(partial, "w") as archive:
            for key, value in values.items():
                archive.create_dataset(key, data=value, compression="gzip")
        os.replace(partial, output)
        confirm.touch()
        print(f"{index + 1}/{len(names)} generated frames={len(frames)} "
              f"seconds={time.monotonic() - started:.1f} {source.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    manifests = sub.add_parser("manifests", help="write the sorted shard manifests")
    manifests.add_argument("--data-root", type=Path, required=True)
    run = sub.add_parser("run", help="run MegaSaM on one shard (in the TAPIP3D environment)")
    run.add_argument("--data-root", type=Path, required=True)
    run.add_argument("--tapip3d", type=Path, required=True, help="TAPIP3D checkout with MegaSaM set up")
    run.add_argument("--shard", type=int, required=True, choices=range(SHARDS))
    run.add_argument("--start", type=int, default=0)
    run.add_argument("--stop", type=int)
    args = parser.parse_args()
    if args.command == "manifests":
        write_manifests(args.data_root)
    else:
        run_megasam(args.data_root, args.tapip3d, args.shard, args.start, args.stop)


if __name__ == "__main__":
    main()
