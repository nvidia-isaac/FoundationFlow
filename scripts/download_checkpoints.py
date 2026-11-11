# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Download the FoundationFlow checkpoint and verify both checkpoints.

The DINOv3 ViT-L/16 weights are distributed by Meta under the DINOv3 License
and must be downloaded from Meta (see README.md). This script only checks them.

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
FOUNDATIONFLOW_SHA256 = "07ec7f4a5132b76bedd9848e9064fafa09b9f1ae1f051b68ef37bd9ba0cd35d0"
DINOV3_FILE = "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
DINOV3_SHA256 = "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"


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
    ok = check(target, FOUNDATIONFLOW_SHA256)
    dinov3 = args.root / "dinov3" / DINOV3_FILE
    ok = check(dinov3, DINOV3_SHA256) and ok
    if not dinov3.is_file():
        print(
            "Request the DINOv3 ViT-L/16 LVD-1689M weights at "
            "https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/ "
            f"and save them as {dinov3}"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
