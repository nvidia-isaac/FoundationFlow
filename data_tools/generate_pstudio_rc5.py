# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Generate TAPVid-3D Panoptic Studio with the rc5 annotations the benchmark is built on.

tapnet's ``generate_pstudio`` now downloads the v1.0 annotations, which differ from rc5.

    pip install "git+https://github.com/google-deepmind/tapnet.git"[tapvid3d_eval,tapvid3d_generation]
    python -m data_tools.generate_pstudio_rc5 --split=full_eval --output_dir=data/panoptic_studio/pstudio
"""

from absl import app
from tapnet.tapvid3d.annotation_generation import gcs_utils, generate_pstudio

RC5_URL = "https://storage.googleapis.com/dm-tapnet/tapvid3d/release_files/rc5"

if __name__ == "__main__":
    gcs_utils.TAPVID3D_GCS_URL = RC5_URL
    app.run(generate_pstudio.main)
