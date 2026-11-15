# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""DROID-Flow benchmark construction: episode download, robot model, ground truth, QC."""

import os
from pathlib import Path

# Benchmarks live under $FOUNDATIONFLOW_DATA (default: <repo>/data).
DEFAULT_ROOT = Path(os.environ.get("FOUNDATIONFLOW_DATA", Path(__file__).resolve().parents[2] / "data")) / "droid_flow"
# Episode list written by select_download.py and read by the build steps.
EPISODES = DEFAULT_ROOT / 'bench_episodes.json'
