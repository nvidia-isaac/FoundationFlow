# Release TODO

Items held back from the first push until they are decided.

## License

- [ ] Code license. Planned: Apache-2.0. Once approved, add `LICENSE`, restore the
      `SPDX-License-Identifier` line under each NVIDIA copyright header, add `license` to
      `pyproject.toml` and `CITATION.cff`, and update the License sections of `README.md` and
      `model_card.md`.
- [ ] Model weight license. The weights are trained on top of the frozen DINOv3 backbone (DINOv3
      License). Decide the license of `foundationflow_v1.pth` and state it in the model card.
- [ ] MS-RAFT-3D code. `sampling.py`, `recurrent.py`, and `data_tools/readers/kitti.py` are adapted
      from MS-RAFT-3D, whose BSD license carries a nuclear/military-facility use notice
      (`THIRD_PARTY_NOTICES.md`). Confirm it is compatible with the chosen license, or rewrite
      those files.

## Model weights

- [ ] Upload `foundationflow_v1.pth` (sha256 `07ec7f4a5132b76bedd9848e9064fafa09b9f1ae1f051b68ef37bd9ba0cd35d0`)
      to Hugging Face. `scripts/download_checkpoints.py` expects
      `https://huggingface.co/nvidia/FoundationFlow/resolve/main/foundationflow_v1.pth`.
- [ ] Link the weights in the README model table.

## Datasets

- [ ] FoundationFlow Synthetic Dataset (FFSD): decide whether and where to release it, then link it
      in the README.
- [ ] Pre-built benchmark data (ADT-Flow, Dynamic Replica scene flow, Panoptic Studio, DROID-Flow,
      and the FoundationStereo input depth). Each source dataset has its own license. Decide which
      archives can be redistributed and link them in `docs/evaluation.md`. Until then, the
      benchmarks are built from public data with `data_tools/` (see `docs/benchmarks/`).

## Paper

- [ ] Author list and affiliations in the README and `CITATION.cff`.
- [ ] Paper (arXiv) and project-page links in the README header.
- [ ] Venue and BibTeX entry in the README and `CITATION.cff`, once accepted.
- [ ] Maintainer contact.
