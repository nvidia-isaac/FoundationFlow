# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""ADT-Flow: real-world indoor scene flow on Aria Digital Twin.

    python -m eval.adt_flow --out outputs/adt_flow.json

The model receives the rendered metric depth of both frames, so no depth error enters
and the score isolates the motion estimate. Reads the filtered benchmark cache
(default ``$FOUNDATIONFLOW_DATA/adt_bench_v4``) built by ``data_tools/adt_flow``; see
docs/benchmarks/adt_flow.md.

RIGID IS THE HEADLINE: its GT is renderer-exact, from each object's own pose delta.
Human pixels are a secondary metric. Their GT is joint-blend-skinning pseudo-GT with
~1.3 px of effective flow error (measured by photometric consistency). Because it is the
same GT for every model, ranking is preserved; what is lost is resolution (models within
~1 px are not separable) and absolute accuracy (values are inflated upper bounds). It is
not valid for a model trained on ADT pseudo-GT, which can learn the skinning bias.

The cache's manifest pins the split it was built from and the retained membership after
the human-quality filter; both are checked before anything is scored, as is every
sample's rigid and human pixel count.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import warnings

from data_tools.adt_flow.filter_cache import sample_membership_sha256
from eval.model_adapter import (
    DATA_ROOT,
    REPO_ROOT,
    add_model_arguments,
    decode_model_output,
    load_model_from_args,
)
from foundationflow.utils.image_ops import prepare_images_and_depths

warnings.filterwarnings("ignore")

DEPTH_MUL = 10.0     # ADT is indoor 0.4-4 m; the model expects ~1-20 after the 0.2 scale
DEPTH_SCALE = 0.2


def aria_rgb_to_reader_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert a Project Aria RGB array into the float32 BGR tensor the model input expects.

    ``prepare_images_and_depths`` takes BGR (the OpenCV convention of the other
    benchmarks) and flips it to RGB; ADT images are already RGB, so they are flipped here
    first. Skipping this feeds the model swapped red and blue channels without any error.
    """

    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected an HxWx3 ADT image, got shape {image.shape}")
    bgr = np.ascontiguousarray(image[..., ::-1])
    return torch.from_numpy(bgr).permute(2, 0, 1).float()


def _summary(accumulator, tag):
    count = accumulator[f"{tag}_n"]
    if not count:
        return None
    return {
        "epe3d": float(accumulator[f"{tag}_e3"] / count),
        "epe2d": float(accumulator[f"{tag}_e2"] / count),
        "1px": float(100 * accumulator[f"{tag}_1px"] / count),
        "pixels": int(count),
    }


def _cache_filename(sample):
    return f"{sample['episode']}_g{int(sample['gap'])}_{int(sample['idx']):05d}.npz"


def _validate_benchmark_cache(cache_root, split_path, split):
    """Validate source-split provenance and return the retained sample membership."""

    root = Path(cache_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"ADT benchmark cache is missing provenance: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_sha256 = hashlib.sha256(Path(split_path).read_bytes()).hexdigest()
    expected = {
        "split_name": split["name"],
        "split_sha256": split_sha256,
        "episodes": split["episodes"],
        "valid_mask": split.get("cache_valid_mask", "renderer_exact_rigid"),
    }
    if "cache_schema_version" in split:
        expected["schema_version"] = int(split["cache_schema_version"])
    mismatches = {
        key: (expected_value, manifest.get(key))
        for key, expected_value in expected.items()
        if manifest.get(key) != expected_value
    }
    if mismatches:
        detail = ", ".join(
            f"{key}: expected {wanted!r}, got {actual!r}"
            for key, (wanted, actual) in mismatches.items()
        )
        raise ValueError(f"ADT benchmark cache provenance mismatch ({detail})")

    source_files = {_cache_filename(sample) for sample in split["samples"]}
    actual_files = {path.name for path in root.glob("*.npz")}
    quality_filter = manifest.get("human_quality_filter")
    if quality_filter is None:
        expected_files = source_files
        selection = "exact_split_samples"
    else:
        if quality_filter.get("action") != "exclude_rejected_samples":
            raise ValueError(
                "ADT benchmark cache uses unsupported mask-only quality filtering"
            )
        report_path = root / quality_filter.get("report", "")
        if not report_path.is_file():
            raise ValueError(f"ADT quality-filter report is missing: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rejected_records = report.get("rejected_samples", [])
        rejected_files = [item.get("sample") for item in rejected_records]
        if any(not isinstance(name, str) for name in rejected_files):
            raise ValueError("ADT quality-filter report has invalid rejected membership")
        rejected_set = set(rejected_files)
        if len(rejected_set) != len(rejected_files) or not rejected_set <= source_files:
            raise ValueError("ADT quality-filter report has invalid rejected membership")
        expected_files = source_files - rejected_set
        selection = "quality_filtered_split_samples"
        expected_filter = {
            "n_source_samples": len(source_files),
            "n_samples_assessed": len(source_files),
            "n_samples_rejected": len(rejected_set),
            "n_samples_kept": len(expected_files),
            "kept_membership_sha256": sample_membership_sha256(expected_files),
            "rejected_membership_sha256": sample_membership_sha256(rejected_set),
        }
        filter_mismatches = {
            key: (wanted, quality_filter.get(key))
            for key, wanted in expected_filter.items()
            if quality_filter.get(key) != wanted
        }
        report_mismatches = {
            key: (wanted, report.get(key))
            for key, wanted in expected_filter.items()
            if key != "n_source_samples" and report.get(key) != wanted
        }
        if filter_mismatches or report_mismatches:
            raise ValueError(
                "ADT quality-filter provenance mismatch "
                f"(manifest={filter_mismatches}, report={report_mismatches})"
            )

    membership_expected = {
        "n_samples": len(expected_files),
        "sample_selection": selection,
    }
    if quality_filter is not None or "sample_membership_sha256" in manifest:
        membership_expected["sample_membership_sha256"] = sample_membership_sha256(
            expected_files
        )
    membership_mismatches = {
        key: (wanted, manifest.get(key))
        for key, wanted in membership_expected.items()
        if manifest.get(key) != wanted
    }
    if membership_mismatches:
        raise ValueError(
            f"ADT benchmark cache membership provenance mismatch ({membership_mismatches})"
        )
    if actual_files != expected_files:
        missing = sorted(expected_files - actual_files)[:3]
        extra = sorted(actual_files - expected_files)[:3]
        raise ValueError(
            "ADT benchmark cache membership mismatch "
            f"(missing={missing}, extra={extra})"
        )
    retained = [
        sample for sample in split["samples"] if _cache_filename(sample) in expected_files
    ]
    return root, retained


def _projective_flow_to_metric_flow3d(depth0_m, flow, intrinsics):
    """Invert the cache's ``(du,dv,d(1/Z_scaled))`` representation."""

    depth0_m = np.asarray(depth0_m, np.float32)
    flow = np.asarray(flow, np.float32)
    fx, fy, cx, cy = map(float, intrinsics)
    height, width = depth0_m.shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    scale = DEPTH_MUL * DEPTH_SCALE
    with np.errstate(divide="ignore", invalid="ignore"):
        depth0_scaled = depth0_m * scale
        inverse_depth1_scaled = 1.0 / depth0_scaled + flow[..., 2]
        depth1_m = (1.0 / inverse_depth1_scaled) / scale
        source = np.stack(
            (
                depth0_m * (xx - cx) / fx,
                depth0_m * (yy - cy) / fy,
                depth0_m,
            ),
            axis=-1,
        )
        target = np.stack(
            (
                depth1_m * (xx + flow[..., 0] - cx) / fx,
                depth1_m * (yy + flow[..., 1] - cy) / fy,
                depth1_m,
            ),
            axis=-1,
        )
    result = target - source
    valid = (
        np.isfinite(result).all(-1)
        & np.isfinite(depth0_m)
        & (depth0_m > 0)
        & np.isfinite(inverse_depth1_scaled)
        & (inverse_depth1_scaled > 0)
    )
    return np.where(valid[..., None], result, np.nan).astype(np.float32)


def _load_cached_sample(cache_root, sample, resolution):
    path = cache_root / _cache_filename(sample)
    with np.load(path) as cached:
        image0 = np.asarray(cached["img1"], np.uint8)
        image1 = np.asarray(cached["img2"], np.uint8)
        depth0 = np.asarray(cached["d1"], np.float32) / DEPTH_MUL
        depth1 = np.asarray(cached["d2"], np.float32) / DEPTH_MUL
        flow = np.asarray(cached["flow"], np.float32)
        rigid = np.asarray(
            cached["valid_rigid"] if "valid_rigid" in cached.files else cached["valid"],
            bool,
        )
        human = (
            np.asarray(cached["valid_human"], bool)
            if "valid_human" in cached.files
            else np.zeros_like(rigid)
        )
        intrinsics = np.asarray(cached["K"], np.float32)
    expected_shape = (int(resolution), int(resolution))
    if depth0.shape != expected_shape or flow.shape != (*expected_shape, 3):
        raise ValueError(
            f"ADT benchmark cache shape mismatch for {path.name}: "
            f"depth={depth0.shape}, flow={flow.shape}, expected={expected_shape}"
        )
    if int(rigid.sum()) != int(sample["rigid_px"]):
        raise ValueError(
            f"ADT benchmark cache rigid-mask drift for {path.name}: "
            f"{int(rigid.sum())} != {int(sample['rigid_px'])}"
        )
    actual_human = int(human.sum())
    expected_human = int(sample.get("human_px", actual_human))
    if actual_human != expected_human:
        raise ValueError(
            f"ADT benchmark cache human-mask drift for {path.name}: "
            f"{actual_human} != {expected_human}"
        )
    if np.any(rigid & human):
        raise ValueError(f"ADT benchmark cache masks overlap: {path.name}")
    gt3 = _projective_flow_to_metric_flow3d(depth0, flow, intrinsics)
    if not np.isfinite(gt3[rigid]).all():
        raise ValueError(f"ADT benchmark cache has invalid rigid geometry: {path.name}")
    if not np.isfinite(gt3[human]).all():
        raise ValueError(f"ADT benchmark cache has invalid human geometry: {path.name}")
    return {
        "rgb0": image0,
        "rgb1": image1,
        "d0": depth0,
        "d1": depth1,
        "gt2": flow[..., :2],
        "gt3": gt3,
        "m_rig": rigid,
        "m_hum": human,
        "K": intrinsics,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default=str(REPO_ROOT / "splits" / "adt_bench_v2.json"))
    ap.add_argument(
        "--cache-root",
        default=None,
        help="filtered benchmark cache (default: $FOUNDATIONFLOW_DATA/adt_bench_v4)",
    )
    ap.add_argument(
        "--adt-root",
        default=None,
        help="regenerate samples from raw ADT episodes instead of the cache "
        "(diagnostics only; scores the unfiltered 630-pair split, not adt_bench_v4)",
    )
    add_model_arguments(ap)
    ap.add_argument("--name", default="foundationflow", help="model key in the output JSON")
    ap.add_argument("--limit", type=int, default=0, help="debug: only N samples")
    ap.add_argument("--allow_drift", action="store_true",
                    help="downgrade split-integrity mismatches from fatal to a warning. "
                         "Results produced this way are NOT benchmark numbers.")
    ap.add_argument("--out", default="", help="write JSON metrics here")
    a = ap.parse_args()
    if a.adt_root and a.cache_root:
        ap.error("--cache-root and --adt-root are mutually exclusive")

    split = json.load(open(a.split))
    if a.adt_root:
        cache_root, samples = None, split["samples"]
    else:
        cache_root, samples = _validate_benchmark_cache(
            a.cache_root or DATA_ROOT / "adt_bench_v4", a.split, split
        )
    benchmark_name = split["name"]
    if cache_root is not None:
        cache_manifest = json.loads(
            (cache_root / "manifest.json").read_text(encoding="utf-8")
        )
        benchmark_name = cache_manifest.get("artifact_name", benchmark_name)
    samples = samples[:a.limit] if a.limit else samples

    model, config = load_model_from_args(a)
    split_suffix = (
        f" (split={split['name']})" if benchmark_name != split["name"] else ""
    )
    print(f"[bench] {benchmark_name}{split_suffix}: {len(samples)} samples", flush=True)

    # acc[gap][field], plus the "all" gap.
    acc = collections.defaultdict(lambda: collections.defaultdict(float))
    seqs, done, drift = {}, 0, []
    for smp in samples:
        ep = smp["episode"]
        if cache_root is not None:
            s = _load_cached_sample(cache_root, smp, split["res"])
        else:
            from data_tools.adt_flow.frames import ADTSequence

            if ep not in seqs:
                seqs = {
                    ep: ADTSequence(os.path.join(a.adt_root, ep), res=split["res"])
                }  # one at a time
            s = seqs[ep].sample(smp["idx"], smp["gap"])
        # SPLIT INTEGRITY. A change in the ADT data or the gates would silently yield
        # different pixels under the same benchmark name, so check that what came back is
        # what the split recorded. A skipped sample is drift too: it changes the denominator.
        if s is None:
            drift.append(f"{ep}[{smp['idx']}] gap={smp['gap']}: sample no longer passes the gates")
            continue
        fields = [("rigid_px", int(s["m_rig"].sum()))]
        if cache_root is None:
            fields.extend(
                (
                    ("t0", s["t0"]),
                    ("t1", s["t1"]),
                    ("human_px", int(s["m_hum"].sum())),
                )
            )
        for field, got in fields:
            if field in smp and smp[field] != got:
                drift.append(
                    f"{ep}[{smp['idx']}] gap={smp['gap']}: {field} "
                    f"{smp[field]} -> {got}"
                )
        # Zero (missing) depth would become 1/0 in the inverse-depth parametrisation.
        med = float(np.median(s["d0"][s["d0"] > 0]))
        d0 = np.where(s["d0"] > 0, s["d0"], med).astype(np.float32)
        d1 = np.where(s["d1"] > 0, s["d1"], med).astype(np.float32)
        i1 = aria_rgb_to_reader_tensor(s["rgb0"])[None].cuda()
        i2 = aria_rgb_to_reader_tensor(s["rgb1"])[None].cuda()
        p1 = torch.from_numpy(d0 * DEPTH_MUL)[None].float().cuda()
        p2 = torch.from_numpy(d1 * DEPTH_MUL)[None].float().cuda()
        it = torch.from_numpy(s["K"])[None].cuda()
        x1, x2, q1, q2, _ = prepare_images_and_depths(
            i1, i2, p1, p2, depth_scale=DEPTH_SCALE
        )
        R = split["res"]
        with torch.no_grad():
            output = model(x1, x2, q1, q2, it, iters=config["iterations"])
            prediction = decode_model_output(output, q1, it)

        f3 = (prediction.flow3d[0, :R, :R] / DEPTH_SCALE / DEPTH_MUL).cpu().numpy()
        f2 = prediction.flow2d[0, :R, :R, :2].cpu().numpy()
        for tag, base_mask in (("rig", s["m_rig"]), ("hum", s["m_hum"])):
            mask = base_mask & np.isfinite(s["gt3"]).all(-1) & np.isfinite(s["gt2"]).all(-1)
            if not mask.any():
                continue
            if not (np.isfinite(f3[mask]).all() and np.isfinite(f2[mask]).all()):
                raise RuntimeError("non-finite ADT predictions on scored pixels")
            e3 = np.linalg.norm(f3 - s["gt3"], axis=-1)[mask]
            e2 = np.linalg.norm(f2 - s["gt2"], axis=-1)[mask]
            for g in (smp["gap"], "all"):
                A = acc[g]
                A[f"{tag}_e3"] += e3.sum()
                A[f"{tag}_e2"] += e2.sum()
                A[f"{tag}_n"] += e3.size
                A[f"{tag}_1px"] += float((e2 < 1).sum())
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{len(samples)}", flush=True)

    if drift:
        head = "\n".join(f"    {d}" for d in drift[:12])
        more = f"\n    ... and {len(drift) - 12} more" if len(drift) > 12 else ""
        msg = (f"split integrity: {len(drift)} of {len(samples)} samples no longer match "
               f"{split['name']}:\n{head}{more}\n"
               f"  These numbers are NOT {split['name']}. Either the ADT data, the gates in "
               f"data_tools/adt_flow/frames.py, or the split itself has changed.")
        if not a.allow_drift:
            raise SystemExit(f"\nFATAL {msg}")
        print(f"\nWARNING {msg}", flush=True)
    if done != len(samples):
        print(f"\nWARNING scored {done} of {len(samples)} samples", flush=True)

    rows = {}
    print(
        f"\n=== {benchmark_name} | {done} samples | "
        f"{len(split['episodes'])} held-out episodes ==="
    )
    print(f"  {'gap':>5}{'RIG EPE2D':>12}{'RIG EPE3D':>12}{'RIG 1px%':>10}"
          f"{'HUM EPE2D':>12}{'HUM EPE3D':>12}")
    for g in (1, 3, 6, "all"):
        rig = _summary(acc[g], "rig")
        hum = _summary(acc[g], "hum")
        if rig is None:
            continue
        # The se3_only / residual_gain keys describe models with a separate SE(3) branch;
        # FoundationFlow predicts flow directly, so they are always null.
        r = {
            "rigid_epe3d": rig["epe3d"],
            "rigid_epe2d": rig["epe2d"],
            "rigid_1px": rig["1px"],
            "rigid_px": rig["pixels"],
            "human_epe3d": hum["epe3d"] if hum else None,
            "human_epe2d": hum["epe2d"] if hum else None,
            "human_px": hum["pixels"] if hum else 0,
            "se3_only_rigid_epe3d": None,
            "se3_only_rigid_epe2d": None,
            "se3_only_human_epe3d": None,
            "se3_only_human_epe2d": None,
            "residual_gain_rigid_epe3d": None,
            "residual_gain_rigid_epe2d": None,
            "residual_gain_human_epe3d": None,
            "residual_gain_human_epe2d": None,
            "has_residual": False,
        }
        rows[str(g)] = r
        nan = float("nan")
        print(f"  {str(g):>5}{r['rigid_epe2d']:>12.3f}{r['rigid_epe3d']:>12.4f}"
              f"{r['rigid_1px']:>10.2f}"
              f"{r['human_epe2d'] if hum else nan:>12.3f}"
              f"{r['human_epe3d'] if hum else nan:>12.4f}")
    print("\n  RIGID is the headline (renderer-exact GT). HUMAN is secondary: its pseudo-GT")
    print("  carries ~1.3 px of effective error, so values are inflated and models within")
    print("  ~1 px are not separable, but ranking holds since every model sees the same GT.")
    if a.out:
        output = Path(a.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({a.name: rows}, indent=1) + "\n", encoding="utf-8")
        print(f"\n  wrote {output}")


if __name__ == "__main__":
    main()
