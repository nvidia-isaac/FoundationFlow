# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Two-frame scene flow of real people on TAPVid-3D Panoptic Studio.

TAPVid-3D's Panoptic Studio subset tracks points on people filmed by fixed cameras
in a dome. The 3D tracks come from the dome's multi-view reconstruction, so the
camera-frame track positions of two frames give metric 3D flow, and their
projections give 2D flow, without any model in the loop. The camera is static,
so every displacement is the person's own (non-rigid) motion.

Ground truth is sparse: only tracked points visible in both frames are scored.
Models receive the frames, the dataset intrinsics and MegaSaM depth, which is
monocular and up to scale; each video's depth is scaled once by the median ratio
of track depth to MegaSaM depth at the visible track pixels of every frame, so
EPE3D is in metres. EPE2D does not depend on that scale.

The split is committed (``splits/pstudio_flow_v1.json``); ``build`` regenerates it::

    python -m eval.panoptic_studio build --out splits/pstudio_flow_v1.json
    python -m eval.panoptic_studio eval --out outputs/panoptic_studio.json

``--data-root`` (default ``data/pstudio_flow_v1``) holds ``pstudio/<video>.npz``, the
shard manifests ``pstudio_full_shard{0..3}.txt`` and ``megasam/shard{0..3}/<index>.h5``,
where ``<index>`` is the video's position in its sorted shard manifest.
See docs/benchmarks/panoptic_studio.md.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from data_tools.split_files import split_json
from eval.model_adapter import (
    DATA_ROOT,
    REPO_ROOT,
    add_model_arguments,
    decode_model_output,
    load_model_from_args,
)
from foundationflow.utils.image_ops import prepare_images_and_depths

# Depth enters the network as metres x 10 and is then scaled by 0.2, the indoor
# convention shared with the ADT-Flow evaluator.
DEPTH_INPUT_MULTIPLIER = 10.0
HEAD_DEPTH_SCALE = 0.2
GAPS = (1, 3, 6)
SOURCE_POSITIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
MOTION_STRATA = ((0.0, 2.0), (2.0, 10.0), (10.0, float("inf")))
SHARDS = 4
MOVING_PX = 1.0
MODEL_NAME = "foundationflow"


def _project(points: np.ndarray, fx_fy_cx_cy: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = fx_fy_cx_cy
    z = points[..., 2]
    return np.stack((fx * points[..., 0] / z + cx, fy * points[..., 1] / z + cy), axis=-1)


def video_index(root: Path) -> dict[str, tuple[int, int]]:
    """Map each video to its MegaSaM (shard, index): the index is its sorted rank."""

    index = {}
    for shard in range(SHARDS):
        names = sorted(
            line.strip()
            for line in (root / f"pstudio_full_shard{shard}.txt").read_text().splitlines()
            if line.strip()
        )
        for position, name in enumerate(names):
            index[name] = (shard, position)
    return index


def load_video(root: Path, name: str, shard: int, position: int) -> dict:
    with np.load(root / "pstudio" / name, allow_pickle=True) as archive:
        video = {
            "jpeg": list(archive["images_jpeg_bytes"]),
            "tracks": np.asarray(archive["tracks_XYZ"], dtype=np.float64),
            "visibility": np.asarray(archive["visibility"], dtype=bool),
            "intrinsics": np.asarray(archive["fx_fy_cx_cy"], dtype=np.float64),
            "queries": np.asarray(archive["queries_xyt"], dtype=np.float64),
        }
    with h5py.File(root / "megasam" / f"shard{shard}" / f"{position}.h5", "r") as archive:
        video["depth"] = np.asarray(archive["depths"], dtype=np.float32)
        megasam_intrinsics = np.asarray(archive["intrinsics"][0], dtype=np.float64)
    expected = np.array(
        [megasam_intrinsics[0, 0], megasam_intrinsics[1, 1],
         megasam_intrinsics[0, 2], megasam_intrinsics[1, 2]]
    )
    # A geometry file paired with the wrong clip has the wrong intrinsics.
    if not np.allclose(expected, video["intrinsics"], rtol=1e-4):
        raise ValueError(f"{name}: MegaSaM file {shard}/{position} belongs to another clip")
    return video


def _image(video: dict, frame: int) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(video["jpeg"][frame], np.uint8), cv2.IMREAD_COLOR)


def _in_frame(uv: np.ndarray, height: int, width: int) -> np.ndarray:
    return (
        (uv[..., 0] >= 0) & (uv[..., 0] <= width - 1)
        & (uv[..., 1] >= 0) & (uv[..., 1] <= height - 1)
    )


def depth_scale(video: dict) -> float:
    """Median ratio of track depth to MegaSaM depth over visible in-frame tracks."""

    depth = video["depth"]
    height, width = depth.shape[1:]
    uv = _project(video["tracks"], video["intrinsics"])
    keep = video["visibility"] & _in_frame(uv, height, width) & (video["tracks"][..., 2] > 0)
    frames, points = np.nonzero(keep)
    pixels = np.rint(uv[frames, points]).astype(int)
    sampled = depth[frames, pixels[:, 1], pixels[:, 0]]
    good = sampled > 0
    return float(np.median(video["tracks"][frames, points, 2][good] / sampled[good]))


def pair_points(video: dict, frame: int, gap: int) -> dict:
    height, width = video["depth"].shape[1:]
    source, target = video["tracks"][frame], video["tracks"][frame + gap]
    uv0, uv1 = _project(source, video["intrinsics"]), _project(target, video["intrinsics"])
    keep = (
        video["visibility"][frame] & video["visibility"][frame + gap]
        & (source[:, 2] > 0) & (target[:, 2] > 0)
        & _in_frame(uv0, height, width) & _in_frame(uv1, height, width)
    )
    flow2d = uv1 - uv0
    return {
        "keep": keep,
        "uv0": uv0[keep],
        "flow2d": flow2d[keep],
        "flow3d": (target - source)[keep],
        "moving": np.linalg.norm(flow2d[keep], axis=-1) >= MOVING_PX,
    }


def build_split(root: Path, out: Path) -> None:
    index = video_index(root)
    names = sorted(index)
    samples, videos, query_errors = [], {}, []
    for name in names:
        video = load_video(root, name, *index[name])
        queries = video["queries"]
        frames = queries[:, 2].astype(int)
        projected = _project(video["tracks"][frames, np.arange(len(frames))], video["intrinsics"])
        query_errors.append(np.linalg.norm(projected - queries[:, :2], axis=-1))
        shard, position = index[name]
        videos[name] = {"shard": shard, "index": position, "depth_scale": depth_scale(video)}
        time = len(video["tracks"])
        for gap in GAPS:
            for fraction in SOURCE_POSITIONS:
                frame = int(round(fraction * (time - 1 - gap)))
                points = pair_points(video, frame, gap)
                samples.append({
                    "video": name, "frame": frame, "gap": gap,
                    "points": int(points["keep"].sum()),
                    "moving_points": int(points["moving"].sum()),
                })
    query_error = np.concatenate(query_errors)
    manifest = hashlib.sha256("\n".join(names).encode()).hexdigest()
    split = {
        "name": "pstudio_flow_v1",
        "source": {
            "dataset": "TAPVid-3D Panoptic Studio (full)",
            "videos": len(names),
            "manifest_sha256": manifest,
            "geometry": "tapvid3d-pstudio-megasam-shards-v1",
            "query_projection_error_px": {
                "median": float(np.median(query_error)), "max": float(query_error.max()),
            },
        },
        "protocol": (
            f"Every TAPVid-3D Panoptic Studio full video ({len(names)}), gaps {list(GAPS)} "
            f"frames, source frames at fixed fractions {list(SOURCE_POSITIONS)} of each "
            f"video's valid range (no motion-based selection): {len(samples)} pairs. Scored "
            "points are tracks visible and in frame in both frames. GT 2D flow is the "
            "difference of projected camera-frame tracks; GT 3D flow is their metric "
            "difference (dome multi-view reconstruction). Model depth is MegaSaM scaled per "
            "video by the median track/MegaSaM depth ratio. Headline: video-macro EPE2D "
            "(per-pair mean, averaged over each video's pairs, then over videos), with "
            "point-pooled values, gap, motion-magnitude and activity breakdowns."
        ),
        # Per-video inputs: the MegaSaM shard file and the frozen depth scale.
        "videos": videos,
        "samples": samples,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(split_json(split))
    print(f"{len(samples)} pairs, {sum(s['points'] for s in samples)} points, "
          f"{sum(s['moving_points'] for s in samples)} moving; query projection error "
          f"median {np.median(query_error):.4f} px, max {query_error.max():.4f} px")


def _sample(field: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sample of an (H, W, C) field at subpixel (u, v)."""

    height, width = field.shape[:2]
    u = np.clip(uv[:, 0], 0, width - 1)
    v = np.clip(uv[:, 1], 0, height - 1)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = np.minimum(u0 + 1, width - 1), np.minimum(v0 + 1, height - 1)
    du, dv = (u - u0)[:, None], (v - v0)[:, None]
    return (
        field[v0, u0] * (1 - du) * (1 - dv) + field[v0, u1] * du * (1 - dv)
        + field[v1, u0] * (1 - du) * dv + field[v1, u1] * du * dv
    )


def _fill_holes(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    return np.where(valid, depth, np.median(depth[valid])).astype(np.float32)


def _activity(video: str) -> str:
    return video.rsplit("_", 1)[0]


def _stratum(magnitude: np.ndarray) -> np.ndarray:
    labels = np.empty(magnitude.shape, dtype=object)
    for low, high in MOTION_STRATA:
        label = f"{low:g}-{high:g}px" if np.isfinite(high) else f">{low:g}px"
        labels[(magnitude >= low) & (magnitude < high)] = label
    return labels


def _macro(records: dict[str, np.ndarray], key: str, mask: np.ndarray) -> float:
    """Mean over videos of the mean over that video's pairs of the per-pair mean."""

    pair_means = collections.defaultdict(list)
    values, pairs, videos = records[key][mask], records["pair"][mask], records["video"][mask]
    for pair in np.unique(pairs):
        selected = pairs == pair
        pair_means[videos[selected][0]].append(float(values[selected].mean()))
    return float(np.mean([np.mean(means) for means in pair_means.values()]))


def summarize(records: dict[str, np.ndarray]) -> dict:
    """Headline and breakdowns from per-point errors.

    The headline is the video-macro average, so videos with many tracks or pairs
    with many points do not dominate; point-weighted pooling is also reported.
    """

    def block(mask):
        if not mask.any():
            return None
        epe2d, epe3d = records["epe2d"][mask], records["epe3d"][mask]
        return {
            "points": int(mask.sum()),
            "pairs": int(np.unique(records["pair"][mask]).size),
            "videos": int(np.unique(records["video"][mask]).size),
            "epe2d_macro": _macro(records, "epe2d", mask),
            "epe3d_macro": _macro(records, "epe3d", mask),
            "epe2d_pooled": float(epe2d.mean()),
            "epe3d_pooled": float(epe3d.mean()),
            "within_1px": float(100 * (epe2d < 1).mean()),
            "within_3px": float(100 * (epe2d < 3).mean()),
            "within_5cm": float(100 * (epe3d < 0.05).mean()),
            "within_10cm": float(100 * (epe3d < 0.10).mean()),
        }

    everything = np.ones(records["epe2d"].shape, bool)
    out = {"all": block(everything)}
    for gap in np.unique(records["gap"]):
        out[f"g{gap}"] = block(records["gap"] == gap)
    for label in np.unique(records["stratum"]):
        out[f"motion {label}"] = block(records["stratum"] == label)
    for activity in np.unique(records["activity"]):
        out[f"activity {activity}"] = block(records["activity"] == activity)
    return out


def evaluate(args) -> None:
    root = Path(args.data_root)
    split = json.loads(Path(args.split).read_text())
    samples = split["samples"][: args.limit or None]
    model, config = load_model_from_args(args)
    # Zero flow and OpenCV DIS optical flow are reference rows computed on the same points.
    records = {
        name: collections.defaultdict(list) for name in [MODEL_NAME, "zero_flow", "dis_flow"]
    }
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    by_video = collections.defaultdict(list)
    for sample in samples:
        by_video[sample["video"]].append(sample)
    done = 0
    for name, video_samples in by_video.items():
        inputs = split["videos"][name]
        video = load_video(root, name, inputs["shard"], inputs["index"])
        for sample in video_samples:
            frame, gap = sample["frame"], sample["gap"]
            points = pair_points(video, frame, gap)
            if int(points["keep"].sum()) != sample["points"]:
                raise RuntimeError(f"split drift at {name} frame {frame} gap {gap}")
            pair_id = f"{name}:{frame}:{gap}"
            magnitude = np.linalg.norm(points["flow2d"], axis=-1)
            image0, image1 = _image(video, frame), _image(video, frame + gap)
            depth0 = _fill_holes(video["depth"][frame] * inputs["depth_scale"])
            depth1 = _fill_holes(video["depth"][frame + gap] * inputs["depth_scale"])

            def score(model_name, flow2d, flow3d):
                record = records[model_name]
                count = len(magnitude)
                record["epe2d"].append(np.linalg.norm(flow2d - points["flow2d"], axis=-1))
                record["epe3d"].append(np.linalg.norm(flow3d - points["flow3d"], axis=-1))
                record["video"].append(np.full(count, name, dtype=object))
                record["pair"].append(np.full(count, pair_id, dtype=object))
                record["gap"].append(np.full(count, gap))
                record["stratum"].append(_stratum(magnitude))
                record["activity"].append(np.full(count, _activity(name), dtype=object))

            zeros = np.zeros_like(points["flow2d"])
            score("zero_flow", zeros, np.zeros_like(points["flow3d"]))
            gray0 = cv2.cvtColor(image0, cv2.COLOR_BGR2GRAY)
            gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
            dis_flow = _sample(dis.calc(gray0, gray1, None).astype(np.float64), points["uv0"])
            score("dis_flow", dis_flow, np.full_like(points["flow3d"], np.nan))

            # The network takes BGR images, as decoded by OpenCV.
            tensors = [torch.from_numpy(image).permute(2, 0, 1)[None].float().cuda()
                       for image in (image0, image1)]
            depths = [torch.from_numpy(depth * DEPTH_INPUT_MULTIPLIER)[None].cuda()
                      for depth in (depth0, depth1)]
            intrinsics = torch.from_numpy(video["intrinsics"].astype(np.float32))[None].cuda()
            i0, i1, d0, d1, _ = prepare_images_and_depths(
                tensors[0], tensors[1], depths[0], depths[1], depth_scale=HEAD_DEPTH_SCALE
            )
            height, width = depth0.shape
            with torch.inference_mode():
                output = model(i0, i1, d0, d1, intrinsics, iters=config["iterations"])
                prediction = decode_model_output(output, d0, intrinsics)
            flow2d = prediction.flow2d[0, :height, :width, :2].float().cpu().numpy()
            flow3d = (
                prediction.flow3d[0, :height, :width].float().cpu().numpy()
                / (DEPTH_INPUT_MULTIPLIER * HEAD_DEPTH_SCALE)
            )
            score(MODEL_NAME, _sample(flow2d, points["uv0"]), _sample(flow3d, points["uv0"]))
            done += 1
        print(f"[panoptic_studio] {done}/{len(samples)}", flush=True)

    result = {
        "benchmark": split["name"],
        "protocol": split["protocol"],
        "samples": len(samples),
        "models": {
            name: summarize({key: np.concatenate(value) for key, value in record.items()})
            for name, record in records.items()
        },
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    default_root = str(DATA_ROOT / "pstudio_flow_v1")
    build = sub.add_parser("build", help="regenerate the pair split from the data")
    build.add_argument("--data-root", default=default_root)
    build.add_argument("--out", required=True)
    run = sub.add_parser("eval", help="evaluate a checkpoint")
    run.add_argument("--data-root", default=default_root)
    run.add_argument("--split", default=str(REPO_ROOT / "splits" / "pstudio_flow_v1.json"))
    add_model_arguments(run)
    run.add_argument("--limit", type=int, default=0, help="score only the first N pairs")
    run.add_argument("--out", default="")
    args = parser.parse_args()
    if args.command == "build":
        build_split(Path(args.data_root), Path(args.out))
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
