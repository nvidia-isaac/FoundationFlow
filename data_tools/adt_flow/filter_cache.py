# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Apply the ADT human-quality gate to a built benchmark cache.

    python -m data_tools.adt_flow.filter_cache --source data/adt_bench_v3 \\
        --out data/adt_bench_v4 --artifact-name adt_bench_v4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np

from data_tools.adt_flow.quality import (
    assess_human_quality,
    human_quality_filter_metadata,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def sample_membership_sha256(names: list[str] | set[str]) -> str:
    """Hash sorted filenames without depending on directory metadata."""

    payload = "".join(f"{name}\n" for name in sorted(names)).encode()
    return hashlib.sha256(payload).hexdigest()


def _sample_episode(filename: str) -> str:
    match = re.fullmatch(r"(.+)_g\d+_\d+\.npz", filename)
    if match is None:
        raise ValueError(f"cannot recover ADT episode from sample filename: {filename}")
    return match.group(1)


def filter_one(paths: tuple[str, str]) -> dict[str, Any]:
    """Assess one sample and materialize it only when the complete sample passes."""

    source = Path(paths[0])
    destination = Path(paths[1])
    with np.load(source) as cached:
        decision = assess_human_quality(
            cached["img1"],
            cached["img2"],
            cached["flow"][..., :2],
            cached["valid_human"],
            cached["valid_rigid"],
        )
        valid = np.asarray(cached["valid"], bool)
        human = np.asarray(cached["valid_human"], bool)
        rigid = np.asarray(cached["valid_rigid"], bool)
        valid_before = int(valid.sum())
    if not decision["reject_sample"]:
        _link_or_copy(source, destination)
    return {
        "sample": source.name,
        "valid_pixels": valid_before,
        "rigid_pixels": int(rigid.sum()),
        "human_mask_pixels": int(human.sum()),
        **decision,
    }


def filter_cache(
    source: Path,
    output: Path,
    artifact_name: str,
    *,
    workers: int,
) -> dict[str, Any]:
    """Filter a cache into a new atomically published local directory."""

    source = source.resolve()
    output = output.resolve()
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"source manifest is missing: {manifest_path}")
    if output.exists():
        raise ValueError(f"refusing to overwrite existing output: {output}")
    incoming = output.with_name(f".{output.name}.filtering")
    if incoming.exists():
        raise ValueError(f"stale incomplete output exists: {incoming}")
    files = sorted(source.glob("*.npz"))
    source_manifest = json.loads(manifest_path.read_text())
    if len(files) != int(source_manifest["n_samples"]):
        raise ValueError(
            f"source sample count mismatch: {len(files)} != {source_manifest['n_samples']}"
        )

    incoming.mkdir(parents=True)
    work = [(str(path), str(incoming / path.name)) for path in files]
    decisions = []
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, decision in enumerate(
                pool.map(filter_one, work, chunksize=8), start=1
            ):
                decisions.append(decision)
                if index % 500 == 0 or index == len(files):
                    rejected = sum(item["reject_sample"] for item in decisions)
                    print(
                        f"FILTER_PROGRESS samples={index}/{len(files)} rejected={rejected}",
                        flush=True,
                    )

        rejected = [item for item in decisions if item["reject_sample"]]
        kept = [item for item in decisions if not item["reject_sample"]]
        kept_names = [item["sample"] for item in kept]
        rejected_names = [item["sample"] for item in rejected]
        metadata = human_quality_filter_metadata()
        report = {
            **metadata,
            "source_cache": source.name,
            "artifact_name": artifact_name,
            "n_samples_assessed": len(decisions),
            "n_samples_rejected": len(rejected),
            "n_samples_kept": len(kept),
            "valid_pixels_excluded": sum(item["valid_pixels"] for item in rejected),
            "rigid_pixels_excluded": sum(item["rigid_pixels"] for item in rejected),
            "human_pixels_excluded": sum(
                item["human_mask_pixels"] for item in rejected
            ),
            "kept_membership_sha256": sample_membership_sha256(kept_names),
            "rejected_membership_sha256": sample_membership_sha256(rejected_names),
            "rejected_samples": rejected,
        }
        (incoming / "human_quality_report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

        manifest = source_manifest.copy()
        if "samples_per_episode" in source_manifest:
            counts = {episode: 0 for episode in source_manifest["samples_per_episode"]}
            for name in kept_names:
                counts[_sample_episode(name)] += 1
            if any(count == 0 for count in counts.values()):
                raise RuntimeError("sample filtering removed a complete ADT episode")
            manifest["samples_per_episode"] = counts
        manifest.update(
            {
                "name": f"{artifact_name}_cache",
                "artifact_name": artifact_name,
                "n_samples": len(kept),
                "sample_selection": "quality_filtered_split_samples",
                "sample_membership_sha256": sample_membership_sha256(kept_names),
                "source_cache": source.name,
                "source_artifact_name": source_manifest.get("artifact_name"),
                "source_manifest_sha256": _sha256(manifest_path),
                "refreshed_utc": datetime.now(timezone.utc).isoformat(),
                "human_quality_filter": {
                    **metadata,
                    "n_source_samples": len(decisions),
                    "n_samples_assessed": len(decisions),
                    "n_samples_rejected": len(rejected),
                    "n_samples_kept": len(kept),
                    "kept_membership_sha256": report["kept_membership_sha256"],
                    "rejected_membership_sha256": report[
                        "rejected_membership_sha256"
                    ],
                    "report": "human_quality_report.json",
                },
            }
        )
        (incoming / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if len(list(incoming.glob("*.npz"))) != len(kept):
            raise RuntimeError("filtered cache membership does not match kept samples")
        os.replace(incoming, output)
    except BaseException:
        shutil.rmtree(incoming, ignore_errors=True)
        raise
    print(
        f"FILTER_DONE assessed={len(decisions)} kept={len(kept)} "
        f"rejected={len(rejected)} -> {output}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifact-name", required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    filter_cache(args.source, args.out, args.artifact_name, workers=args.workers)


if __name__ == "__main__":
    main()
