# EFN–ArcFace Top Quark Tagging

[![Python 3.10 (tested in CI)](https://img.shields.io/badge/python-3.10%20tested-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Latest release](https://img.shields.io/github/v/release/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging)](https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging/releases/latest)

## Manuscript

> 📄 **Paper (PDF): [*Hyperspherical Class Representatives for Top Tagging with EFN–ArcFace*](ArcEFN_preprint_2026-12-31.pdf)** — 30 pages. This repository is the code and artifact record for that manuscript: every number and figure in the paper is produced by the code here and mapped in [`REPRODUCING.md`](REPRODUCING.md).

The paper studies what margin-based training does to a jet tagger's representation. An infrared- and collinear-safe Energy Flow Network with an ArcFace head learns one prototype per class (top vs QCD) on the hypersphere, so the decision is exactly nearest-prototype. Joint margin training concentrates the embeddings onto a one-dimensional arc ordered by physical observables; the same architecture and inference rule without the margin (CosLinear) reaches comparable accuracy without that concentration. Frozen-backbone controls attribute the effect to the joint training, not to the backbone or the decision rule.

## Start here

- **Download** — [latest release](https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging/releases/latest): code + result artifacts as one archive. The `main` branch is the development line.
- **Read the paper first** — [the manuscript PDF](ArcEFN_preprint_2026-12-31.pdf). The table below is the 30-second version.
- **Verify the headline in minutes (no training):**
  ```bash
  pip install -r requirements.txt && pip install .
  python -m scripts.docker_smoke                               # loads the shipped checkpoint, no dataset needed
  python scripts/download_data.py                              # ~1.7 GB Top Tagging dataset
  python -m scripts.analysis.compute_arcface_seed_metrics     # full 404k test inference
  ```
- **Reproduce a specific table or figure** — [`REPRODUCING.md`](REPRODUCING.md) maps every paper number to its command, artifact, and expected value.
- **Retrain** — `python -m scripts.train_arcface --scale 16 --seed 42 --quick` for a sanity run; drop `--quick` for the full run (see REPRODUCING.md for backends and timings).

## Results (404k test set)

| Model | Accuracy | ROC AUC | Rejection @ 50% TPR |
|:------|:--------:|:-------:|:-------------------:|
| EFN + ArcFace (s=16, m=0.5; 3-seed mean) | **91.85% ±0.03** | 0.974 | **124×** |
| EFN + Linear (3-seed mean) | 91.94% ±0.01 | 0.974 | 122× |
| EFN + CosLinear (3-seed mean) | 92.00% ±0.03 | 0.975 | 132× |

Headline geometry (seed 42): ArcFace cum2 >99.99% (participation ratio 1.38) vs CosLinear 48.9% (PR 5.59) — see Table 8 of the manuscript for the full ArcFace-vs-CosLinear comparison, including per-event correlations in all four prediction strata.

## Repository layout

- `arcefn/` — models, data loading, utilities
- `scripts/` — training, evaluation, analysis producers, figures
- `experiments/` — tracked result artifacts backing every number (canonical checkpoint: `experiments/robustness_s16_m05/checkpoint.pt`)
- `data/`, `archive/` — gitignored (dataset; local scratch)
- `docs/` — repository documentation only (not in the release archive)

Verification: this repo's SSOT gate (`scripts/analysis/verify_ssot.py`, 254 entries) checks the code-side claims; the companion paper repository carries the frozen 575-entry gate for the manuscript numbers.

## Citation

```bibtex
@misc{phiankham2026efnarcface,
  author       = {Thirathep N. Phiankham},
  title        = {Hyperspherical Class Representatives for Top Tagging with EFN--ArcFace},
  year         = {2026},
  note         = {Code and artifacts accompanying the paper}
}
```

## License

MIT
