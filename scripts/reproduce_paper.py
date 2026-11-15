# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Reproduce the zero-shot FoundationFlow row of the paper's main table.

Runs the six benchmark evaluations with the released checkpoint and compares
every number with the paper. Benchmarks are read from their default locations
under $FOUNDATIONFLOW_DATA (default: data/), see docs/benchmarks/.

Each benchmark must score the paper's number of pairs, and each number must be
within TOLERANCE of the paper's.

    python scripts/reproduce_paper.py --out_dir outputs/paper
    python scripts/reproduce_paper.py --only kitti,droid_flow
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# The paper's zero-shot FoundationFlow row, as printed.
PAPER = {
    "kitti": (3.87, 4.23, 5.51),
    "spring": (9.97, 7.28, 13.71),
    "adt_flow": (0.760, 5.77, 83.54),
    "dynamic_replica": (0.347, 1.48, 95.27),
    "panoptic_studio": (1.148, 24.36, 71.75),
    "droid_flow": (2.611, 3.26, 42.04),
}
COLUMNS = {
    "kitti": ("D2 %", "Fl %", "SF %"),
    "spring": ("D2 %", "Fl %", "SF %"),
}
DIGITS = {"kitti": (2, 2, 2), "spring": (2, 2, 2)}
EPE_COLUMNS = ("EPE2D px", "EPE3D mm", "<1px %")
EPE_DIGITS = (3, 2, 2)
PAIRS = {
    "kitti": 43,
    "spring": 90,
    "adt_flow": 536,
    "dynamic_replica": 600,
    "panoptic_studio": 1590,
    "droid_flow": 355,
}
# Spread measured when rebuilding each benchmark from public data (docs/evaluation.md).
TOLERANCE = {
    "kitti": (0.03, 0.03, 0.03),
    "spring": (0.02, 0.02, 0.02),
    "adt_flow": (0.002, 0.02, 0.05),
    "dynamic_replica": (0.002, 0.02, 0.05),
    "panoptic_studio": (0.03, 2.0, 0.5),
    "droid_flow": (0.01, 0.02, 0.1),
}

def headline(benchmark: str, result: dict) -> tuple[float, float, float]:
    """Extract the three numbers the paper reports for one benchmark."""

    if benchmark == "kitti":
        return tuple(result["metrics"][key] for key in ("D2", "Fl", "SF"))
    if benchmark == "spring":
        return tuple(result["metrics"][key]["1px"] for key in ("D2", "Fl", "Sf"))
    if benchmark == "adt_flow":
        scores = result["foundationflow"]["all"]
        return scores["rigid_epe2d"], scores["rigid_epe3d"] * 1e3, scores["rigid_1px"]
    if benchmark == "dynamic_replica":
        scores = result["models"]["foundationflow"]["summary"]["dynamic/all"]
        return (
            scores["epe2d"]["sequence_macro"],
            scores["epe3d"]["sequence_macro"] * 1e3,
            scores["px1"]["sequence_macro"] * 100,
        )
    if benchmark == "panoptic_studio":
        scores = result["models"]["foundationflow"]["all"]
        return scores["epe2d_macro"], scores["epe3d_macro"] * 1e3, scores["within_1px"]
    scores = result["models"]["foundationflow"]["all_robot_moving"]
    return scores["epe2d_px"], scores["epe3d_mm"], scores["within_1px_pct"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--checkpoint",
        default=str(REPO_ROOT / "checkpoints" / "foundationflow" / "foundationflow_v1.pth"),
    )
    parser.add_argument("--dinov3", default=None, help="DINOv3 ViT-L/16 weights (default: checkpoints/dinov3/)")
    parser.add_argument("--out_dir", type=Path, default=REPO_ROOT / "outputs" / "paper")
    parser.add_argument("--only", default=",".join(PAPER), help="comma-separated benchmarks")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = [name.strip() for name in args.only.split(",") if name.strip()]
    rows, failed = [], False
    for benchmark in benchmarks:
        out = args.out_dir / f"{benchmark}.json"
        command = [sys.executable, "-m", f"eval.{benchmark}", "--checkpoint", args.checkpoint, "--out", str(out)]
        if args.dinov3:
            command += ["--dinov3", args.dinov3]
        print(f"[{benchmark}] {' '.join(command)}", flush=True)
        log = args.out_dir / f"{benchmark}.log"
        with log.open("w") as stream:
            code = subprocess.run(command, cwd=REPO_ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code != 0:
            print(f"[{benchmark}] failed with exit code {code}, see {log}")
            failed = True
            continue
        result = json.loads(out.read_text())
        pairs = result["pairs"]
        if pairs != PAIRS[benchmark]:
            print(f"[{benchmark}] scored {pairs} pairs, the paper {PAIRS[benchmark]}: not comparable")
            failed = True
            continue
        values = headline(benchmark, result)
        columns = COLUMNS.get(benchmark, EPE_COLUMNS)
        digits = DIGITS.get(benchmark, EPE_DIGITS)
        for column, value, expected, places, tolerance in zip(
            columns, values, PAPER[benchmark], digits, TOLERANCE[benchmark]
        ):
            if round(value, places) == expected:
                status = "exact"
            elif abs(value - expected) <= tolerance:
                status = f"within {tolerance:g}"
            else:
                status = f"DIFF (tolerance {tolerance:g})"
                failed = True
            rows.append((benchmark, column, f"{value:.{places}f}", f"{expected:.{places}f}", status))

    width = max(len(row[0]) for row in rows) if rows else 10
    print(f"\n{'benchmark':{width}}  {'metric':9} {'ours':>8} {'paper':>8}")
    for benchmark, column, ours, paper, status in rows:
        print(f"{benchmark:{width}}  {column:9} {ours:>8} {paper:>8}  {status}")
    print("\nall numbers reproduce the paper" if not failed else "\nsome numbers do not reproduce the paper")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
