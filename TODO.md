# Release TODO

Items held back from the first push until they are decided.

## License

- [ ] OSRB approval of the NVIDIA Source Code License (non-commercial, as for FoundationStereo) for
      the code and the model weights. The repository already carries it in `LICENSE` and the file
      headers.
- [ ] nSpect: set the release type to External: Non-Commercial Research. Confirm with the Security
      PIC that static analysis is then not required.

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
