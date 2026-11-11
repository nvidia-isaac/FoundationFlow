# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Load the released FoundationStereo checkpoint after checking its SHA-256.

The checkpoint pickles OmegaConf and NumPy objects, so it cannot be read with
``torch.load(weights_only=True)``. Unpickling can run arbitrary code, so only the
released file, identified by its hash, is loaded.
"""

import hashlib
from pathlib import Path

import torch

# FoundationStereo ViT-L ``23-51-11/model_best_bp2.pth`` from the official release.
FOUNDATIONSTEREO_SHA256 = "60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1"


def sha256(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_foundationstereo_checkpoint(path):
    """Return the state dict of the released FoundationStereo checkpoint at ``path``."""

    actual = sha256(path)
    if actual != FOUNDATIONSTEREO_SHA256:
        raise ValueError(
            f"{Path(path)} has SHA-256 {actual}, not the released FoundationStereo 23-51-11 "
            f"checkpoint ({FOUNDATIONSTEREO_SHA256}). Refusing to unpickle an unknown file."
        )
    # Safe to unpickle: the SHA-256 matched the released file above.
    state = torch.load(path, map_location="cpu", weights_only=False)  # nosec B614
    return state["model"] if isinstance(state, dict) and "model" in state else state
