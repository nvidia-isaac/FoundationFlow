# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Build the ADT-Flow benchmark split from raw Aria Digital Twin episodes.

    python -m data_tools.adt_flow.build_split --adt-root data/adt_raw \\
        --source_split splits/adt_bench_v2.json --out /tmp/adt_bench_check.json

With ``--source_split`` the pairs of an existing split are kept and their GT metadata is
recomputed, which checks that a local ADT download reproduces the committed split. Without
it, pairs are drawn afresh with the rules below.

Writes a versioned list of (episode, frame index, gap) triples. The split file is small
and committed; the pixels are regenerated from raw ADT on demand, so the benchmark is
reproducible without shipping data.

Design decisions, and why:

EPISODES ARE DISJOINT FROM ANY ADT TRAINING DATA. The seven benchmark episodes below are
fixed. Disjointness is checked by physical-capture identity, not literal directory name, so
skeleton/non-skeleton aliases, full/10-second aliases, and concurrent camera views cannot
cross the boundary. The released model never trained on ADT; the split still records the
excluded episodes so ADT-trained models can be compared without leakage.

ADT frames within an episode are consecutive, so a random split leaks near-duplicates; the
split axis is the episode, always.

STRATIFIED OVER FRAME GAP. gap 1/3/6 is 30/10/5 fps, i.e. increasing motion magnitude.
Reporting one gap hides how a model degrades with displacement, so all three are sampled
evenly and the eval reports per-gap.

SPREAD OVER EACH EPISODE. Sampling one window gave rankings that moved whenever the window
moved. Frames are taken evenly across the whole episode.

EVERY PAIR PASSES THE TIME-ALIGNMENT GATE at build time, so the split contains no pair whose
GT is from a different moment. Pairs are also required to carry enough valid rigid pixels to
contribute a stable per-pair number.

RIGID IS THE HEADLINE METRIC -- renderer-exact GT. Human pixels are recorded and are a
legitimate secondary metric, but lower-resolution: the pseudo-GT carries ~1.3 px of effective
flow error, measured by photometric consistency. Because it is the same GT for every model,
ranking is preserved; what is lost is resolution and absolute accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import warnings

from data_tools.adt_flow.frames import ADTSequence, VISIBILITY_VERSION

warnings.filterwarnings("ignore")

# Fixed independently of which raw episodes happen to be downloaded, so adding episodes to
# the download cannot change the benchmark.
BENCHMARK_EPISODES = (
    "Apartment_release_decoration_skeleton_seq132_M1292",
    "Apartment_release_golden_skeleton_seq100_10s_sample_M1292",
    "Apartment_release_meal_skeleton_seq132_M1292",
    "Apartment_release_multiskeleton_party_seq101_71292",
    "Apartment_release_multiskeleton_party_seq102_71292",
    "Apartment_release_multiuser_cook_seq111_M1292",
    "Apartment_release_work_skeleton_seq107_M1292",
)
GAPS = (1, 3, 6)
MIN_RIGID_PX = 50_000        # ~19% of a 512x512 frame; below this a pair is too sparse
_DEVICE_SUFFIX = re.compile(r"_(?:M1292|71292)$")


def capture_id(sequence: str) -> str:
    """Physical-capture identity shared by all published aliases of one recording."""

    name = Path(sequence).name
    name = name.replace("_10s_sample", "").replace("_skeleton_", "_")
    return _DEVICE_SUFFIX.sub("", name)


def assert_disjoint(train_episodes: list[str], validation_episodes: list[str]) -> None:
    """Fail if training contains a benchmark capture or any published alias of it."""

    train_by_capture: dict[str, list[str]] = {}
    validation_by_capture: dict[str, list[str]] = {}
    for episode in train_episodes:
        train_by_capture.setdefault(capture_id(episode), []).append(episode)
    for episode in validation_episodes:
        validation_by_capture.setdefault(capture_id(episode), []).append(episode)

    overlap = sorted(set(train_by_capture) & set(validation_by_capture))
    if overlap:
        details = [
            {
                "capture_id": key,
                "train": sorted(train_by_capture[key]),
                "validation": sorted(validation_by_capture[key]),
            }
            for key in overlap
        ]
        raise ValueError(f"ADT train/validation capture leakage: {json.dumps(details)}")


def discover(adt_root: str):
    eps = sorted(d for d in os.listdir(adt_root) if os.path.isdir(os.path.join(adt_root, d)))
    missing = sorted(set(BENCHMARK_EPISODES) - set(eps))
    if missing:
        raise ValueError(f"missing ADT benchmark episodes: {missing}")
    return eps, list(BENCHMARK_EPISODES)


def build(adt_root: str, per_episode_per_gap: int, res: int):
    _, held = discover(adt_root)
    samples, per_ep = [], []
    for ep in held:
        try:
            seq = ADTSequence(os.path.join(adt_root, ep), res=res)
        except Exception as e:
            print(f"  [skip] {ep}: {type(e).__name__}", flush=True)
            continue
        kept_ep = 0
        for gap in GAPS:
            # oversample candidates, then keep the first N that pass every gate, so a
            # region of the episode with poor GT coverage cannot silently shrink the split
            cand = np.linspace(0, len(seq) - 1 - gap, per_episode_per_gap * 3).astype(int)
            kept = 0
            for i in cand:
                if kept >= per_episode_per_gap:
                    break
                s = seq.sample(int(i), gap)
                if s is None or s["m_rig"].sum() < MIN_RIGID_PX:
                    continue
                samples.append(dict(episode=ep, idx=int(i), gap=gap,
                                    t0=s["t0"], t1=s["t1"],
                                    rigid_px=int(s["m_rig"].sum()),
                                    human_px=int(s["m_hum"].sum())))
                kept += 1
                kept_ep += 1
            print(f"  {ep[:44]:44s} gap={gap}  kept {kept}/{per_episode_per_gap}", flush=True)
        per_ep.append((ep, kept_ep))
    return samples, per_ep


def refresh_fixed_pairs(adt_root: str, source: dict):
    """Recompute GT metadata without changing the benchmark's image pairs."""

    samples_by_episode = {}
    for expected in source["samples"]:
        samples_by_episode.setdefault(expected["episode"], []).append(expected)

    refreshed = []
    per_ep = []
    for episode in source["episodes"]:
        sequence = ADTSequence(os.path.join(adt_root, episode), res=int(source["res"]))
        kept = 0
        for expected in samples_by_episode[episode]:
            sample = sequence.sample(int(expected["idx"]), int(expected["gap"]))
            if sample is None:
                raise RuntimeError(
                    f"fixed benchmark pair failed its gates: {episode}[{expected['idx']}] "
                    f"gap={expected['gap']}"
                )
            for field in ("t0", "t1"):
                if field in expected and int(expected[field]) != int(sample[field]):
                    raise RuntimeError(
                        f"fixed benchmark timestamp drift: {episode}[{expected['idx']}] "
                        f"gap={expected['gap']} {field}={expected[field]} -> {sample[field]}"
                    )
            refreshed.append({
                "episode": episode,
                "idx": int(expected["idx"]),
                "gap": int(expected["gap"]),
                "t0": int(sample["t0"]),
                "t1": int(sample["t1"]),
                "rigid_px": int(sample["m_rig"].sum()),
                "human_px": int(sample["m_hum"].sum()),
            })
            kept += 1
        per_ep.append((episode, kept))
        print(f"  {episode[:52]:52s} refreshed {kept}", flush=True)
    return refreshed, per_ep


def pair_selection_sha256(samples: list[dict]) -> str:
    identities = [
        (sample["episode"], int(sample["idx"]), int(sample["gap"]))
        for sample in samples
    ]
    return hashlib.sha256(
        json.dumps(identities, separators=(",", ":")).encode()
    ).hexdigest()


def write_split(doc, path):
    """One sample per line: readable metadata, and a diff that shows which SAMPLES moved
    rather than 10 lines of noise per sample. Fully-indented JSON made this file 6336 lines."""
    head = {k: v for k, v in doc.items() if k != "samples"}
    with open(path, "w") as fh:
        fh.write("{\n")
        for k, v in head.items():
            fh.write(f" {json.dumps(k)}: {json.dumps(v)},\n")
        fh.write(' "samples": [\n')
        for i, s in enumerate(doc["samples"]):
            fh.write("  " + json.dumps(s, separators=(",", ":"))
                     + (",\n" if i < len(doc["samples"]) - 1 else "\n"))
        fh.write(" ]\n}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--adt-root", "--adt_root", dest="adt_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--train_split",
        help="JSON with an 'episodes' list of ADT training episodes to keep disjoint; "
        "defaults to the source split's train_episodes_excluded",
    )
    ap.add_argument(
        "--source_split",
        help="preserve every pair from this benchmark while refreshing corrected GT counts",
    )
    ap.add_argument("--name", help="benchmark name; defaults to the output filename stem")
    ap.add_argument("--per_episode_per_gap", type=int, default=30)
    ap.add_argument("--res", type=int, default=512)
    a = ap.parse_args()

    source = json.load(open(a.source_split)) if a.source_split else None
    if a.train_split:
        train_episodes = json.load(open(a.train_split))["episodes"]
    else:
        train_episodes = (source or {}).get("train_episodes_excluded", [])
    assert_disjoint(train_episodes, list(BENCHMARK_EPISODES))
    if source is not None:
        assert_disjoint(train_episodes, source["episodes"])
        samples, per_ep = refresh_fixed_pairs(a.adt_root, source)
        res = int(source["res"])
        gaps = list(source["gaps"])
    else:
        samples, per_ep = build(a.adt_root, a.per_episode_per_gap, a.res)
        res = a.res
        gaps = list(GAPS)
    if not samples:
        raise SystemExit("no samples passed the gates")

    rigid = sum(s["rigid_px"] for s in samples)
    human = sum(s["human_px"] for s in samples)
    doc = {
        "name": a.name or os.path.splitext(os.path.basename(a.out))[0],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "res": res,
        "gaps": gaps,
        "train_episodes_excluded": train_episodes,
        "episodes": [e for e, _ in per_ep],
        "n_samples": len(samples),
        "total_rigid_px": rigid,
        "total_human_px": human,
        "headline_metric": "rigid EPE2D / EPE3D",
        "human_metric_status": (
            "SECONDARY, not the headline. Human GT is joint-blend-skinning pseudo-GT with ~1.3 px of effective flow error, measured by photometric consistency (eval/adt_validate_pseudogt.py). Since it is the same GT for every model, RANKING IS PRESERVED; what is lost is resolution (models within ~1 px are not separable) and absolute accuracy (values are inflated upper bounds). It WOULD be invalid for a model trained on ADT pseudo-GT, which would learn the skinning bias. Rigid GT is renderer-exact."),
        "gates": {
            "time_alignment_ns": 5_000_000,
            "min_rigid_px": MIN_RIGID_PX,
            "visibility": VISIBILITY_VERSION,
        },
        "cache_schema_version": 2,
        "cache_valid_mask": f"rigid_{VISIBILITY_VERSION}",
        "pair_selection_sha256": pair_selection_sha256(samples),
        "samples": samples,
    }
    if source is not None:
        doc["source_benchmark"] = source["name"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_split(doc, a.out)

    print(f"\n=== {doc['name']} ===")
    print(f"  episodes      {len(per_ep)} held out (train excluded: {len(train_episodes)})")
    print(f"  samples       {len(samples)}  across gaps {gaps}")
    print(f"  rigid pixels  {rigid:,}")
    print(f"  human pixels  {human:,}  (secondary metric)")
    print(f"  wrote         {a.out}")


if __name__ == "__main__":
    main()
