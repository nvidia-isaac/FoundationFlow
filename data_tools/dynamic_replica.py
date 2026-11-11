# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Dynamic Replica valid as a dense two-frame scene-flow benchmark.

Ground truth comes from exact geometry, never from composing optical flow:

* **static** pixels (instance id 0) backproject the rendered source depth, move it
  with the two ground-truth camera poses, and project it into the target camera;
* **dynamic** pixels (humans, animals) backproject the rendered source depth
  and add the 3D displacement of the visible mesh vertices rendering around
  them (Dynamic Replica's per-vertex trajectories), splatted with a sigma-4 px
  Gaussian so most character pixels are covered.

Scene flow is ``X1 - X0`` with ``X0`` in the source camera frame and ``X1`` in
the target camera frame, so projecting ``X0 + flow3d`` with the shared
intrinsics gives the optical flow. A pixel is scored only if its target is
visible: in bounds, matching the target's rendered depth within
``max(1 cm, 1 %)`` and, for static pixels, landing on static geometry. Reliable
pixels also avoid instance boundaries and 3x3 depth discontinuities.

The rendered consecutive-frame ``flow_forward`` is used only to validate this
ground truth (gap 1). Its PNG holds float16 bit patterns, x in the left half of
the image and y in the right half.

Inputs come from ``dynamic-replica-valid-slim``: the left-camera ``trajectories/``
(which embed the RGB frame) and ``depths/`` members of the public valid archives plus
``frame_annotations_valid.jgz``, byte-for-byte. ``slim`` downloads exactly those members;
instance-id maps and rendered flow are range-read from the same archives by ``build``::

    python -m data_tools.dynamic_replica slim --out data/dynamic-replica-valid-slim
    python -m data_tools.dynamic_replica build --slim-root data/dynamic-replica-valid-slim \\
        --output data/dr_sceneflow_valid_v1
"""

from __future__ import annotations

import gzip
import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image

from data_tools.split_files import split_json

ARCHIVE_URL = "https://dl.fbaipublicfiles.com/dynamic_replica_v2/valid/valid_{:03d}.zip"
VALID_ARCHIVES = range(1, 6)
ANNOTATION_ARCHIVE = 0
ANNOTATION_NAME = "frame_annotations_valid.jgz"
GAPS = (1, 3, 6)
SOURCES_PER_GAP = 10
DEPTH_TOLERANCE_M = 0.01
DEPTH_TOLERANCE_REL = 0.01
EROSION_PX = 2
DISCONTINUITY_M = 0.02
DISCONTINUITY_REL = 0.02
# Validated against the rendered gap-1 flow: sigma 4 covers ~80% of character pixels
# at a median 0.1 px disagreement, the same as sigma 1 at ~15% coverage.
SPLAT_SIGMA_PX = 4.0
SPLAT_MIN_WEIGHT = 0.005
SPLAT_KERNEL = 2 * int(np.ceil(2 * SPLAT_SIGMA_PX)) + 1


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests."""

    def __init__(self, url: str, *, retries: int = 8) -> None:
        if urllib.parse.urlsplit(url).scheme != "https":
            raise ValueError(f"expected an https URL, got {url!r}")
        self.url, self.retries, self.position = url, retries, 0
        with self._open(urllib.request.Request(url, method="HEAD")) as response:
            self.size = int(response.headers["Content-Length"])

    def _open(self, request):
        for attempt in range(self.retries):
            try:
                # The URL scheme is checked to be https in __init__.
                return urllib.request.urlopen(request, timeout=120)  # nosec B310
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == self.retries - 1:
                    raise
                time.sleep(min(60, 2**attempt))
        raise AssertionError("unreachable")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        self.position = base[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.position}-{self.position + count - 1}"}
        )
        with self._open(request) as response:
            data = response.read()
        if len(data) != count:
            raise OSError(f"short range read from {self.url}")
        buffer[:count] = data
        self.position += count
        return count


class RemoteArchive:
    """Concurrent member reads; each thread keeps its own archive handle."""

    def __init__(self, index: int, *, workers: int = 16) -> None:
        self.index, self.workers = index, workers
        self._local = threading.local()
        self.names = set(self._archive().namelist())

    def _archive(self) -> zipfile.ZipFile:
        archive = getattr(self._local, "archive", None)
        if archive is None:
            stream = io.BufferedReader(
                RangeFile(ARCHIVE_URL.format(self.index)), buffer_size=64 << 10
            )
            archive = self._local.archive = zipfile.ZipFile(stream)
        return archive

    def read_many(self, names: list[str]) -> list[bytes]:
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(lambda name: self._archive().read(name), names))


def decode_flow(png: bytes | np.ndarray) -> np.ndarray:
    raw = png if isinstance(png, np.ndarray) else cv2.imdecode(
        np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED
    )
    values = raw.view(np.float16).astype(np.float32)
    width = values.shape[1] // 2
    return np.stack((values[:, :width], values[:, width:]), axis=-1)


def left_annotations(slim_root: Path) -> dict[str, list[dict]]:
    """Left-camera frames per archive directory, sorted by frame number."""

    with gzip.open(slim_root / "frame_annotations_valid.jgz", "rt", encoding="utf-8") as stream:
        annotations = json.load(stream)
    grouped: dict[str, list[dict]] = {}
    for annotation in annotations:
        if annotation.get("camera_name") == "left" and annotation.get("trajectories"):
            directory = annotation["trajectories"]["path"].split("/", 1)[0]
            grouped.setdefault(directory, []).append(annotation)
    for frames in grouped.values():
        frames.sort(key=lambda item: int(item["frame_number"]))
    return dict(sorted(grouped.items()))


def select_pairs(frames: int) -> list[tuple[int, int]]:
    """(source, gap) pairs: evenly spaced sources per gap, deterministic."""

    pairs = []
    for gap in GAPS:
        sources = np.linspace(10, frames - 1 - gap - 10, SOURCES_PER_GAP).round().astype(int)
        pairs.extend((int(source), gap) for source in sources)
    return pairs


def _load_float16_depth(path: Path, scale: float) -> np.ndarray:
    """Decode Dynamic Replica's uint16 container holding float16 bit patterns."""

    with Image.open(path) as image:
        encoded = np.asarray(image, dtype=np.uint16)
    depth = encoded.view(np.float16).astype(np.float32) * float(scale)
    depth[~np.isfinite(depth)] = 0.0
    return depth


def _camera_calibration(viewpoint: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pixel intrinsics and OpenCV world-to-camera from a PyTorch3D NDC viewpoint."""

    if viewpoint.get("intrinsics_format") != "ndc_isotropic":
        raise ValueError("Dynamic Replica requires ndc_isotropic intrinsics")
    height, width = viewpoint["image_size"]
    scale = min(height, width)
    fx_ndc, fy_ndc = viewpoint["focal_length"]
    px_ndc, py_ndc = viewpoint["principal_point"]
    intrinsics = np.array(
        (
            (fx_ndc * scale / 2.0, 0.0, -px_ndc * scale / 2.0 + width / 2.0 - 0.5),
            (0.0, fy_ndc * scale / 2.0, -py_ndc * scale / 2.0 + height / 2.0 - 0.5),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )
    # PyTorch3D cameras are row-vector, +X left / +Y up; flip to OpenCV +X right / +Y down.
    rotation = np.asarray(viewpoint["R"], dtype=np.float32).T
    translation = np.asarray(viewpoint["T"], dtype=np.float32)
    axis_change = np.diag(np.asarray((-1.0, -1.0, 1.0), dtype=np.float32))
    world_to_camera = np.eye(4, dtype=np.float32)
    world_to_camera[:3, :3] = axis_change @ rotation
    world_to_camera[:3, 3] = axis_change @ translation
    return intrinsics, world_to_camera


def load_frame(slim_root: Path, annotation: dict) -> dict:
    trajectory = torch.load(
        slim_root / annotation["trajectories"]["path"], map_location="cpu", weights_only=True
    )
    # Trajectory frames are stored RGB; the model input is BGR (prepare_images_and_depths
    # swaps it to RGB), so convert here or the model sees red and blue exchanged.
    image = np.ascontiguousarray(np.asarray(trajectory["img"])[..., ::-1])
    depth = _load_float16_depth(
        slim_root / annotation["depth"]["path"], annotation["depth"].get("scale_adjustment", 1.0)
    )
    viewpoint = dict(annotation["viewpoint"])
    viewpoint["image_size"] = image.shape[:2]
    intrinsics, world_to_camera = _camera_calibration(viewpoint)
    return {
        "image": image,
        "depth": depth,
        "intrinsics": intrinsics.astype(np.float64),
        "world_to_camera": world_to_camera.astype(np.float64),
        "vertices": trajectory["traj_3d_world"].numpy().astype(np.float64),
        "vertices_visible": trajectory["verts_inds_vis"].numpy().astype(bool),
    }


def _project(points_camera: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    z = np.maximum(points_camera[..., 2:3], 1e-9)
    return (points_camera[..., :2] / z) * intrinsics[[0, 1], [0, 1]] + intrinsics[[0, 1], [2, 2]]


def _to_camera(world: np.ndarray, world_to_camera: np.ndarray) -> np.ndarray:
    return world @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]


def _depth_agrees(z: np.ndarray, observed: np.ndarray) -> np.ndarray:
    tolerance = np.maximum(DEPTH_TOLERANCE_M, DEPTH_TOLERANCE_REL * observed)
    return (observed > 0) & np.isfinite(observed) & (np.abs(z - observed) <= tolerance)


def build_ground_truth(source: dict, target: dict, instance0: np.ndarray, instance1: np.ndarray) -> dict:
    """Dense scene-flow ground truth for one frame pair (see module docstring)."""

    height, width = source["depth"].shape
    k0, k1 = source["intrinsics"], target["intrinsics"]
    depth0, depth1 = source["depth"], target["depth"]
    yy, xx = np.mgrid[:height, :width].astype(np.float64)
    flow2d = np.full((height, width, 2), np.nan, np.float32)
    flow3d = np.full((height, width, 3), np.nan, np.float32)

    # Static: camera motion only.
    static = (instance0 == 0) & (depth0 > 0) & np.isfinite(depth0)
    x0 = np.stack(
        ((xx - k0[0, 2]) / k0[0, 0] * depth0, (yy - k0[1, 2]) / k0[1, 1] * depth0, depth0), -1
    )
    source_to_target = target["world_to_camera"] @ np.linalg.inv(source["world_to_camera"])
    x1 = x0[static] @ source_to_target[:3, :3].T + source_to_target[:3, 3]
    uv1 = _project(x1, k1)
    flow2d[static] = uv1 - np.stack((xx[static], yy[static]), -1)
    flow3d[static] = x1 - x0[static]
    static_visible = np.zeros_like(static)
    ui, vi = np.rint(uv1[:, 0]).astype(int), np.rint(uv1[:, 1]).astype(int)
    inside = (x1[:, 2] > 0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    keep = np.zeros(len(x1), bool)
    q = np.flatnonzero(inside)
    keep[q] = _depth_agrees(x1[q, 2], depth1[vi[q], ui[q]]) & (instance1[vi[q], ui[q]] == 0)
    static_visible[static] = keep

    # Dynamic: per-vertex scene flow, splatted densely over the character's pixels.
    v0 = _to_camera(source["vertices"], source["world_to_camera"])
    v1 = _to_camera(target["vertices"], target["world_to_camera"])
    uv0 = _project(v0, k0)
    pu, pv = np.rint(uv0[:, 0]).astype(int), np.rint(uv0[:, 1]).astype(int)
    usable = (
        source["vertices_visible"] & target["vertices_visible"]
        & (v0[:, 2] > 0) & (v1[:, 2] > 0)
        & (pu >= 0) & (pu < width) & (pv >= 0) & (pv < height)
    )
    q = np.flatnonzero(usable)
    q = q[(instance0[pv[q], pu[q]] > 0) & _depth_agrees(v0[q, 2], depth0[pv[q], pu[q]])]
    dynamic_visible = np.zeros((height, width), bool)
    if len(q):
        pixel = pv[q] * width + pu[q]
        weight = np.bincount(pixel, minlength=height * width).reshape(height, width).astype(np.float32)
        sums = np.stack(
            [np.bincount(pixel, (v1 - v0)[q, c], height * width).reshape(height, width) for c in range(3)],
            -1,
        ).astype(np.float32)
        # Character motion is smooth over a few pixels: the splat fills the gaps
        # between rendered vertices; only pixels of the character are kept.
        kernel_size = (SPLAT_KERNEL, SPLAT_KERNEL)
        weight = cv2.GaussianBlur(weight, kernel_size, SPLAT_SIGMA_PX)
        sums = np.stack(
            [cv2.GaussianBlur(sums[..., c], kernel_size, SPLAT_SIGMA_PX) for c in range(3)], -1
        )
        covered = (instance0 > 0) & (weight > SPLAT_MIN_WEIGHT) & (depth0 > 0)
        displacement = sums[covered] / weight[covered, None]
        x0_dynamic = x0[covered]
        x1_dynamic = x0_dynamic + displacement
        uv1_dynamic = _project(x1_dynamic, k1)
        flow2d[covered] = uv1_dynamic - np.stack((xx[covered], yy[covered]), -1)
        flow3d[covered] = displacement
        tu, tv = np.rint(uv1_dynamic[:, 0]).astype(int), np.rint(uv1_dynamic[:, 1]).astype(int)
        inside = (x1_dynamic[:, 2] > 0) & (tu >= 0) & (tu < width) & (tv >= 0) & (tv < height)
        keep = np.zeros(len(x1_dynamic), bool)
        t = np.flatnonzero(inside)
        keep[t] = _depth_agrees(x1_dynamic[t, 2], depth1[tv[t], tu[t]]) & (instance1[tv[t], tu[t]] > 0)
        dynamic_visible[covered] = keep

    # Reliable pixels: away from instance boundaries and depth discontinuities.
    kernel = np.ones((2 * EROSION_PX + 1, 2 * EROSION_PX + 1), np.uint8)
    dynamic_interior = cv2.erode((instance0 > 0).astype(np.uint8), kernel).astype(bool)
    static_interior = cv2.erode((instance0 == 0).astype(np.uint8), kernel).astype(bool)
    valid_depth = np.where(depth0 > 0, depth0, np.nan).astype(np.float32)
    local_max = cv2.dilate(np.nan_to_num(valid_depth, nan=0.0), np.ones((3, 3), np.uint8))
    local_min = cv2.erode(np.nan_to_num(valid_depth, nan=1e6), np.ones((3, 3), np.uint8))
    smooth = (local_max - local_min) <= np.maximum(DISCONTINUITY_M, DISCONTINUITY_REL * depth0)
    return {
        "flow2d": flow2d,
        "flow3d": flow3d,
        "static": static_visible & static_interior & smooth,
        "dynamic": dynamic_visible & dynamic_interior & smooth,
    }


def save_ground_truth(path: Path, gt: dict) -> None:
    """Sparse cache: indices of scored pixels and their flows."""

    scored = gt["static"] | gt["dynamic"]
    index = np.flatnonzero(scored.reshape(-1)).astype(np.int32)
    np.savez_compressed(
        path,
        shape=np.asarray(scored.shape, np.int32),
        index=index,
        dynamic=gt["dynamic"].reshape(-1)[index],
        flow2d=gt["flow2d"].reshape(-1, 2)[index].astype(np.float32),
        flow3d=gt["flow3d"].reshape(-1, 3)[index].astype(np.float32),
    )


def load_ground_truth(path: Path) -> dict:
    with np.load(path) as archive:
        height, width = archive["shape"]
        index, dynamic = archive["index"], archive["dynamic"]
        flow2d = np.full((height * width, 2), np.nan, np.float32)
        flow3d = np.full((height * width, 3), np.nan, np.float32)
        flow2d[index], flow3d[index] = archive["flow2d"], archive["flow3d"]
    static_mask = np.zeros(height * width, bool)
    dynamic_mask = np.zeros(height * width, bool)
    static_mask[index[~dynamic]] = True
    dynamic_mask[index[dynamic]] = True
    return {
        "flow2d": flow2d.reshape(height, width, 2),
        "flow3d": flow3d.reshape(height, width, 3),
        "static": static_mask.reshape(height, width),
        "dynamic": dynamic_mask.reshape(height, width),
    }


def build(slim_root: Path, output: Path, split_path: Path) -> None:
    """Fetch instance maps and gap-1 flows, build ground truth, write the split."""

    annotations = left_annotations(slim_root)
    archives = [RemoteArchive(index) for index in VALID_ARCHIVES]
    (output / "gt").mkdir(parents=True, exist_ok=True)
    samples, validation = [], []
    for directory, frames in annotations.items():
        archive = next(a for a in archives if any(n.startswith(directory + "/") for n in a.names))
        pairs = select_pairs(len(frames))
        needed = sorted({f for s, g in pairs for f in (s, s + g)})
        instance_bytes = archive.read_many([frames[f]["instance_id_map_path"] for f in needed])
        instances = {
            f: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
            for f, b in zip(needed, instance_bytes)
        }
        gap1 = [s for s, g in pairs if g == 1]
        flow_bytes = archive.read_many([frames[s]["flow_forward"]["path"] for s in gap1])
        flows = dict(zip(gap1, flow_bytes))
        loaded = {f: load_frame(slim_root, frames[f]) for f in needed}
        for source, gap in pairs:
            target = source + gap
            gt = build_ground_truth(loaded[source], loaded[target], instances[source], instances[target])
            name = f"{directory}_{source:04d}_g{gap}.npz"
            save_ground_truth(output / "gt" / name, gt)
            scored = gt["static"] | gt["dynamic"]
            magnitude = np.linalg.norm(gt["flow2d"], axis=-1)
            sample = {
                "sequence": directory, "frame": source, "gap": gap, "gt": f"gt/{name}",
                "static_pixels": int(gt["static"].sum()), "dynamic_pixels": int(gt["dynamic"].sum()),
                "dynamic_instances": int(len(np.unique(instances[source])) - 1),
                "median_flow_px": float(np.nanmedian(magnitude[scored])) if scored.any() else 0.0,
            }
            if gap == 1:
                rendered = decode_flow(flows[source])
                for region in ("static", "dynamic"):
                    mask = gt[region]
                    if mask.any():
                        error = np.linalg.norm(rendered[mask] - gt["flow2d"][mask], axis=-1)
                        sample[f"rendered_flow_agreement_{region}_px"] = float(np.median(error))
                        validation.append((region, float(np.median(error)), int(mask.sum())))
            samples.append(sample)
            print(json.dumps(sample), flush=True)
    split = {
        "name": "dr_sceneflow_valid_v1",
        "source": {
            "dataset": "Dynamic Replica valid (left camera)",
            "license": "CC BY-NC 4.0",
            "frames_and_depth": "dynamic-replica-valid-slim-v1 trajectories and depth",
            "instance_maps": ARCHIVE_URL.format(1).rsplit("/", 1)[0],
        },
        "protocol": (
            f"All {len(annotations)} left-camera valid sequences; gaps {list(GAPS)} at 30 fps; "
            f"{SOURCES_PER_GAP} source frames per sequence and gap, evenly spaced over frames "
            "10..T-11-gap. Static GT from rendered depth and GT camera poses; dynamic GT from "
            "per-vertex 3D trajectories splatted (sigma 4 px) over character pixels. Scored "
            "pixels: target visible (in bounds, rendered depth within max(1 cm, 1%), static "
            f"lands on static), {EROSION_PX} px from instance boundaries, no 3x3 depth "
            "discontinuity above max(2 cm, 2%)."
        ),
        "samples": samples,
    }
    split_path.write_text(split_json(split))


def slim(output: Path, *, workers: int = 16) -> None:
    """Download the members ``build`` and the evaluation read, and nothing else.

    Keeps ``frame_annotations_valid.jgz`` and every left-camera ``trajectories/`` and
    ``depths/`` file (about a fifth of the archives); ``zipfile`` checks each CRC-32.
    """

    output.mkdir(parents=True, exist_ok=True)
    annotation = RemoteArchive(ANNOTATION_ARCHIVE, workers=1)
    (output / ANNOTATION_NAME).write_bytes(annotation.read_many([ANNOTATION_NAME])[0])
    for index in VALID_ARCHIVES:
        archive = RemoteArchive(index, workers=workers)
        names = sorted(
            name for name in archive.names
            if not name.endswith("/")
            and name.split("/", 1)[0].endswith("_left")
            and name.split("/")[1] in ("trajectories", "depths")
        )
        names = [name for name in names if not (output / name).is_file()]
        for start in range(0, len(names), 256):
            chunk = names[start:start + 256]
            for name, data in zip(chunk, archive.read_many(chunk)):
                path = output / name
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name + ".part")
                temporary.write_bytes(data)
                temporary.replace(path)
        print(f"valid_{index:03d}: {len(names)} files", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build the Dynamic Replica scene-flow benchmark.")
    commands = parser.add_subparsers(dest="command", required=True)
    slim_parser = commands.add_parser("slim", help="download the left-camera inputs")
    slim_parser.add_argument("--out", type=Path, required=True)
    slim_parser.add_argument("--workers", type=int, default=16)
    build_parser = commands.add_parser("build", help="write ground truth and the split")
    build_parser.add_argument("--slim-root", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    build_parser.add_argument(
        "--split",
        type=Path,
        help="split file to write (default: <output>/dr_sceneflow_valid_v1.json); "
        "compare it with splits/dr_sceneflow_valid_v1.json",
    )
    args = parser.parse_args()
    if args.command == "slim":
        slim(args.out, workers=args.workers)
    else:
        build(
            args.slim_root,
            args.output,
            args.split or args.output / "dr_sceneflow_valid_v1.json",
        )


if __name__ == "__main__":
    main()
