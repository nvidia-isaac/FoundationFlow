# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-License-NC

"""Download the FoundationFlow checkpoint and verify it.

The checkpoint includes Meta's DINOv3 ViT-L/16 weights unmodified; those weights are
governed by the DINOv3 License (see README.md).

    python scripts/download_checkpoints.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FOUNDATIONFLOW_URL = (
    "https://huggingface.co/nvidia/FoundationFlow/resolve/main/foundationflow_v1.pth"
)
FOUNDATIONFLOW_SHA256 = "6e07176e01a659e5598d3b6a465dab65d247c2810aee8187c4d238a3d73f6389"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(path: Path, expected: str) -> bool:
    if not path.is_file():
        print(f"missing   {path}")
        return False
    actual = sha256(path)
    print(f"{'ok' if actual == expected else 'MISMATCH':9} {path}")
    return actual == expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "checkpoints")
    args = parser.parse_args()

    target = args.root / "foundationflow" / "foundationflow_v1.pth"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {FOUNDATIONFLOW_URL}")
        partial = target.with_suffix(".part")
        # Constant https URL. The file is checked against its SHA-256 below.
        urllib.request.urlretrieve(FOUNDATIONFLOW_URL, partial)  # nosec B310
        partial.rename(target)
    return 0 if check(target, FOUNDATIONFLOW_SHA256) else 1


if __name__ == "__main__":
    sys.exit(main())
