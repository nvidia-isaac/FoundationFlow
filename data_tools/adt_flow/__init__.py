# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Builders for the ADT-Flow benchmark (Aria Digital Twin scene flow)."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Benchmarks live under $FOUNDATIONFLOW_DATA (default: <repo>/data).
DATA_ROOT = Path(os.environ.get("FOUNDATIONFLOW_DATA", REPO_ROOT / "data"))
SPLIT_PATH = REPO_ROOT / "eval" / "splits" / "adt_flow.json"
