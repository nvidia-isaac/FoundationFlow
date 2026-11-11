# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Text layout for committed benchmark split files."""

from __future__ import annotations

import json


def split_json(split: dict) -> str:
    """Serialize a split with an indented header and one compact line per sample.

    Splits list hundreds of pairs; indenting every field of every pair roughly doubles
    the file, while one line per pair keeps diffs readable pair by pair.
    """

    header = {key: value for key, value in split.items() if key != "samples"}
    rows = ",\n".join(
        "  " + json.dumps(sample, separators=(",", ":")) for sample in split["samples"]
    )
    return json.dumps(header, indent=1)[:-2] + ',\n "samples": [\n' + rows + "\n ]\n}\n"
