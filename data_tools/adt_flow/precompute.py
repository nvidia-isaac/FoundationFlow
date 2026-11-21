# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Materialize the ADT-Flow benchmark pairs from raw Aria Digital Twin episodes.

    python -m data_tools.adt_flow.precompute   # $FOUNDATIONFLOW_DATA/adt_raw -> adt_flow_unfiltered

Every pair listed in ``eval/splits/adt_flow.json`` is generated through ``ADTSequence`` and checked against
the timestamps and mask sizes recorded in the split, so a changed dataset or gate fails
loudly instead of producing a different benchmark under the same name. The cache stores
projective flow as ``(du, dv, 1/Z1 - 1/Z0)`` in the scaled depth space consumed by the
model. Run ``data_tools.adt_flow.filter_cache`` afterwards to apply the human-quality gate.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from data_tools.adt_flow import DATA_ROOT, REPO_ROOT, SPLIT_PATH
from data_tools.adt_flow.frames import (
    ADTSequence,
    VISIBILITY_ABS_TOL_M,
    VISIBILITY_REL_TOL,
    VISIBILITY_VERSION,
)


CACHE_SCHEMA_VERSION = 2
BENCHMARK_VALID_MASK = f"rigid_{VISIBILITY_VERSION}"
DEPTH_MUL = 10.0  # ADT is indoor 0.4-4 m; the model's depth units come after a further 0.2
CACHE_FIELDS = (
    "img1", "img2", "d1", "d2", "flow", "valid", "K",
    "valid_rigid", "valid_human", "valid_rigid_static", "valid_rigid_moving",
    "camera_to_world1", "camera_to_world2",
    "world_to_camera1", "world_to_camera2", "camera1_to_camera2",
    "timestamp1_ns", "timestamp2_ns", "frame_index", "gap",
)


def resolve_sequences(adt_root: Path, split: dict) -> list[str]:
    sequences = [os.path.join(adt_root, episode) for episode in split["episodes"]]
    missing = [sequence for sequence in sequences if not os.path.isdir(sequence)]
    if missing:
        raise ValueError(f"missing {len(missing)} ADT sequence directories; first: {missing[0]}")
    tags = [Path(sequence).name for sequence in sequences]
    if len(tags) != len(set(tags)):
        raise ValueError("duplicate ADT episode in input")
    return sequences


def _write_sample(
    path: Path, sample: dict, depth_mul: float, *, valid: np.ndarray | None = None
) -> None:
    d0 = sample["d0"]
    d1 = sample["d1"]
    z1 = d0 + sample["gt3"][..., 2]
    scale = depth_mul * 0.2
    z0_scaled = np.maximum(d0 * scale, 1e-6)
    z1_scaled = np.maximum(z1 * scale, 1e-6)
    flow = np.concatenate(
        [
            sample["gt2"].astype(np.float32),
            (1.0 / z1_scaled - 1.0 / z0_scaled)[..., None].astype(np.float32),
        ],
        axis=-1,
    )
    finite_flow = np.isfinite(flow).all(-1)
    valid_rigid = np.asarray(sample["m_rig"], bool) & finite_flow
    valid_human = np.asarray(sample["m_hum"], bool) & finite_flow
    valid_all = valid_rigid | valid_human
    if valid is None:
        valid = valid_all
    valid = np.asarray(valid, bool) & finite_flow
    if np.any(valid & ~valid_all):
        raise ValueError("selected validity contains pixels outside rigid/human GT")
    # Both GT regions are kept even though `valid` is the rigid headline region; the
    # evaluation reports rigid and human separately from the dedicated masks.
    flow = np.where(valid_all[..., None], flow, 0.0)

    camera_to_world1 = np.asarray(sample["camera_to_world0"], np.float32)
    camera_to_world2 = np.asarray(sample["camera_to_world1"], np.float32)
    if camera_to_world1.shape != (4, 4) or camera_to_world2.shape != (4, 4):
        raise ValueError("ADT camera poses must be 4x4 camera-to-world matrices")
    world_to_camera1 = np.linalg.inv(camera_to_world1).astype(np.float32)
    world_to_camera2 = np.linalg.inv(camera_to_world2).astype(np.float32)
    camera1_to_camera2 = (world_to_camera2 @ camera_to_world1).astype(np.float32)

    rigid_static = np.asarray(sample.get("m_rig_static", valid_rigid), bool) & valid_rigid
    rigid_moving = np.asarray(
        sample.get("m_rig_moving", np.zeros_like(valid_rigid)), bool
    ) & valid_rigid
    np.savez_compressed(
        path,
        img1=sample["rgb0"].astype(np.uint8),
        img2=sample["rgb1"].astype(np.uint8),
        d1=(d0 * depth_mul).astype(np.float16),
        d2=(d1 * depth_mul).astype(np.float16),
        flow=flow.astype(np.float16),
        valid=valid,
        K=sample["K"].astype(np.float32),
        valid_rigid=valid_rigid,
        valid_human=valid_human,
        valid_rigid_static=rigid_static,
        valid_rigid_moving=rigid_moving,
        camera_to_world1=camera_to_world1,
        camera_to_world2=camera_to_world2,
        world_to_camera1=world_to_camera1,
        world_to_camera2=world_to_camera2,
        camera1_to_camera2=camera1_to_camera2,
        timestamp1_ns=np.int64(sample["t0"]),
        timestamp2_ns=np.int64(sample["t1"]),
        frame_index=np.int64(sample["idx"]),
        gap=np.int64(sample["gap"]),
    )


def _generator_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _projectaria_version() -> str:
    try:
        return importlib.metadata.version("projectaria-tools")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def precompute_exact_benchmark(sequences: list[str], split: dict, out: Path) -> int:
    """Materialize the split's pairs without drawing a new subset."""

    samples_by_episode: dict[str, list[dict]] = {}
    for sample in split["samples"]:
        samples_by_episode.setdefault(sample["episode"], []).append(sample)

    written = 0
    for sequence_path in sequences:
        tag = Path(sequence_path).name
        sequence = ADTSequence(sequence_path, res=int(split["res"]))
        episode_kept = 0
        for expected in samples_by_episode.get(tag, []):
            gap = int(expected["gap"])
            index = int(expected["idx"])
            output = out / f"{tag}_g{gap}_{index:05d}.npz"
            sample = sequence.sample(index, gap)
            if sample is None:
                raise RuntimeError(f"benchmark sample failed its gates: {tag}[{index}] gap={gap}")
            for field, got in (
                ("t0", sample["t0"]),
                ("t1", sample["t1"]),
                ("rigid_px", int(sample["m_rig"].sum())),
                ("human_px", int(sample["m_hum"].sum())),
            ):
                if field in expected and expected[field] != got:
                    raise RuntimeError(
                        f"benchmark drift for {tag}[{index}] gap={gap}: "
                        f"{field} {expected[field]} -> {got}"
                    )
            # `valid` is the renderer-exact rigid headline region; the human pseudo-GT
            # stays in `valid_human` as the secondary metric.
            _write_sample(output, sample, DEPTH_MUL, valid=sample["m_rig"])
            written += 1
            episode_kept += 1
        print(f"  {tag}: kept={episode_kept}", flush=True)
    return written


def write_cache_manifest(cache_root: Path, split: dict) -> dict:
    """Count the written samples per episode and pin the split they came from."""

    episodes = list(split["episodes"])
    counts = Counter()
    unknown = []
    for sample in cache_root.glob("*.npz"):
        episode = next((e for e in episodes if sample.name.startswith(f"{e}_g")), None)
        if episode is None:
            unknown.append(sample.name)
        else:
            counts[episode] += 1
    if unknown:
        raise ValueError(f"ADT cache contains samples outside the split: {unknown[:3]}")
    empty_episodes = [episode for episode in episodes if counts[episode] == 0]
    if empty_episodes:
        raise ValueError(f"ADT cache has no samples for episodes: {empty_episodes}")
    total = sum(counts.values())
    if total > split["n_samples"]:
        raise ValueError("ADT cache holds more samples than the split")
    return {
        "schema_version": 1,
        "name": f"{split['name']}_cache",
        "split_name": split["name"],
        "split_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        "episodes": episodes,
        "n_samples": total,
        "samples_per_episode": {episode: counts[episode] for episode in episodes},
    }


def main() -> None:
    out = DATA_ROOT / "adt_flow_unfiltered"
    split = json.loads(SPLIT_PATH.read_text())
    sequences = resolve_sequences(DATA_ROOT / "adt_raw", split)
    out.mkdir(parents=True, exist_ok=True)
    written = precompute_exact_benchmark(sequences, split, out)
    print(f"PRECOMPUTE_DONE written={written} -> {out}")

    manifest = write_cache_manifest(out, split)
    artifact_name = out.name
    manifest["name"] = f"{artifact_name}_cache"
    manifest["artifact_name"] = artifact_name
    manifest["source_split_name"] = split["name"]
    manifest["precompute"] = {
        "res": int(split["res"]),
        "gaps": list(split["gaps"]),
        "depth_mul": DEPTH_MUL,
    }
    manifest.update({
        "schema_version": CACHE_SCHEMA_VERSION,
        "cache_format": "adt_scene_flow_npz_v2",
        "sample_fields": list(CACHE_FIELDS),
        "generator_commit": _generator_commit(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "projectaria_tools_version": _projectaria_version(),
        "visibility": {
            "version": VISIBILITY_VERSION,
            "absolute_tolerance_m": VISIBILITY_ABS_TOL_M,
            "relative_tolerance": VISIBILITY_REL_TOL,
            "requires_same_instance": True,
        },
        "camera_pose": {
            "available": True,
            "world_frame": "ADT metric scene frame",
            "camera_frame": "upright optical frame after the Aria rotation correction",
            "extrinsics": "world_to_camera{1,2}",
            "inverse": "camera_to_world{1,2}",
            "relative": "camera1_to_camera2 maps camera-1 coordinates to camera-2",
        },
        "valid_mask": BENCHMARK_VALID_MASK,
        "sample_selection": "exact_split_samples",
    })
    output = out / "manifest.json"
    temporary = output.with_suffix(".json.tmp")
    with open(temporary, "w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, output)
    print(f"CACHE_MANIFEST_DONE {output} samples={manifest['n_samples']}")


if __name__ == "__main__":
    main()
