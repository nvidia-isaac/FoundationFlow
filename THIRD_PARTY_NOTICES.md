# Third-Party Notices

FoundationFlow is released under the NVIDIA License (see LICENSE). That license covers NVIDIA's
original code and NVIDIA's modifications only. The third-party code below remains under its own
license, reproduced in full in this file or next to the code. Nothing in the NVIDIA License
restricts the rights those licenses grant for that code. The upstream names are used only to
attribute the code; they do not endorse or promote FoundationFlow.

## Code copied or adapted into this repository

| Upstream project and revision | License and copyright | Copied or adapted into |
|---|---|---|
| [RAFT-3D](https://github.com/princeton-vl/RAFT-3D) @ `877eb806cd0261ec828c684b41ecdb2490dccbb3`, as modified in [MS-RAFT-3D](https://github.com/cv-stuttgart/MS-RAFT-3D) @ `418af6b342135231fc9bc1c42ea911998f100bbe` | BSD 3-Clause. Copyright (c) 2020, Princeton Vision & Learning Lab; Copyright (c) 2025 Jakob Schmid | `foundationflow/model/motion/sampling.py` (`bilinear_sampler`, `depth_sampler`, `cvx_upsample`, from `raft3d/sampler_ops.py`); `foundationflow/model/motion/recurrent.py` (`ConvGRU`, from `raft3d/blocks/gru.py`); `data_tools/readers/kitti.py` (`KITTIEval`, from `data_readers/kitti.py`) |
| [flow_library](https://github.com/cv-stuttgart/flow_library) @ `8454aed75172b230304ea9942b95626b99106534` | MIT. Copyright (c) 2022 Lukas Mehl | `data_tools/io/flow.py` |
| [spring_utils](https://github.com/cv-stuttgart/spring_utils) @ `9e9ff9198d8f756a30fa9a81246d461f6c171d0e` | MIT. Copyright (c) 2023 Computer Vision Group | `data_tools/readers/spring.py` (from `dataloader.py`) |
| [DINOv3](https://github.com/facebookresearch/dinov3) @ `6876159a11b4df116f30f667f8c9888617df0751` | DINOv3 License (full text in `foundationflow/model/backbones/dinov3/LICENSE.md`). Copyright (c) Meta Platforms, Inc. and affiliates | `foundationflow/model/backbones/dinov3/vit.py` (inference-only Vision Transformer, trimmed from `dinov3/models/` and `dinov3/layers/`) |

Each of these files keeps the upstream copyright line in its header.

The FoundationFlow checkpoint (`foundationflow_v1.pth`, distributed on Hugging Face) includes Meta's
DINOv3 ViT-L/16 LVD-1689M weights (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`) unmodified,
under the `backbone.dinov3.vit.` keys. Those weights are distributed under the DINOv3 License,
whose full text accompanies the checkpoint.

## Data included in this repository

| Files | Source and license |
|---|---|
| `assets/demo/image1.png`, `assets/demo/image2.png`, `assets/demo/intrinsics.txt` | One frame pair from the [DROID](https://droid-dataset.github.io/) dataset, CC BY 4.0 (see `assets/demo/README.md`) |
| `assets/demo/depth1.png`, `assets/demo/depth2.png` | Depth computed by NVIDIA from the DROID frames above |
| `assets/teaser.jpg`, `assets/architecture.jpg` | Figures from the FoundationFlow paper, including frames from public research datasets credited in the paper |
| `eval/splits/*.json` | Lists of sequence and frame identifiers that define the evaluation splits. They contain no images or labels; the data itself is downloaded from each dataset under its own license (see `eval/benchmarks/`) |

## Dependencies installed separately (not included)

Installed by the user with pip or conda; none is bundled in this repository.

| Package | License | Needed for |
|---|---|---|
| PyTorch (`torch`), `torchvision` | BSD 3-Clause | Inference |
| NumPy | BSD 3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | Inference |
| OpenCV (`opencv-python-headless`) | Apache 2.0 | Inference |
| PyYAML | MIT | Inference |
| h5py | BSD 3-Clause | Evaluation |
| imageio | BSD 2-Clause | Evaluation |
| Pillow | MIT-CMU | Evaluation |
| pypng | MIT | Evaluation |
| SciPy | BSD 3-Clause | Evaluation |
| tqdm | MPL 2.0 and MIT | Evaluation |

Building the benchmarks (`data_tools/`) additionally uses these tools, each installed separately
under its own license: FoundationStereo (NVIDIA License), MegaSaM and TAPIP3D, SAM 2, MuJoCo and
MuJoCo Menagerie, projectaria_tools, TAPNet, Open3D, trimesh, OmegaConf and Abseil. Benchmark
data is subject to the license of each source dataset (see `eval/benchmarks/`).

## RAFT-3D

```
BSD 3-Clause License

Copyright (c) 2020, Princeton Vision & Learning Lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## MS-RAFT-3D

```
Copyright (c) 2025 Jakob Schmid. All Rights Reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 1. Redistribution of source code must retain the above copyright notice, this
    list of conditions and the following disclaimer.

 2. Redistribution in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

 3. Neither the name of the copyright holder nor the names of its contributors
    may be used to endorse or promote products derived from this software without
    specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.

You acknowledge that this software is not designed, licensed or intended for use
in the design, construction, operation or maintenance of any military facility.
```

## flow_library

```
MIT License

Copyright (c) 2022 Lukas Mehl

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## spring_utils

```
MIT License

Copyright (c) 2023 Computer Vision Group

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
