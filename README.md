# EFN–ArcFace Top Quark Tagging — code and artifacts

[![Python 3.10 (tested in CI)](https://img.shields.io/badge/python-3.10%20tested-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Latest release](https://img.shields.io/github/v/release/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging)](https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging/releases/latest)

## Manuscript

> 📄 **Paper (PDF): [*Hyperspherical Class Representatives for Top Tagging with EFN–ArcFace*](ArcEFN_preprint_2026-12-31.pdf)** — 30 pages. This repository is the code and artifact record for that manuscript: every number and figure in the paper is produced by the code here and mapped in [`REPRODUCING.md`](REPRODUCING.md).

**Result map — every number below traced to its artifact and producer:** see [`REPRODUCING.md`](REPRODUCING.md).

## Start here

- **Use the latest stable release** — [Releases](https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging/releases/latest) is the canonical download (code + result artifacts as one archive). The `main` branch is the development line.
- **Read the paper first** — [the manuscript PDF](ArcEFN_preprint_2026-12-31.pdf) is the record for every number; the Results table below is only the 30-second summary.
- **Verify the headline in minutes (no training)** — after `pip install -r requirements.txt && pip install .`: run `python -m scripts.docker_smoke` (loads the shipped checkpoint, no dataset needed), then `python scripts/download_data.py` (~1.7 GB) and `python -m scripts.analysis.compute_arcface_seed_metrics` (full 404k inference; expect the accuracies in the Results table below).
- **Reproduce a specific table or figure** — [`REPRODUCING.md`](REPRODUCING.md) maps every paper number to its command, artifact, and expected value.
- **Retrain from scratch** — `python -m scripts.train_arcface --scale 16 --seed 42 --quick` for a sanity run; drop `--quick` for the full run (hours on GPU; see REPRODUCING.md for backends and timings).

## Citation

If you use this work, please cite the paper:

```bibtex
@misc{phiankham2026efnarcface,
  author       = {Thirathep N. Phiankham},
  title        = {Hyperspherical Class Representatives for Top Tagging with EFN--ArcFace},
  year         = {2026},
  note         = {Code and artifacts accompanying the paper}
}
```

## Intro

Top-quark vs QCD jet classification is a core LHC task where deep taggers are accurate but opaque. The goal of this project is class prototypes: an IRC-safe Energy Flow Network backbone plus an ArcFace head that learns one prototype per class (Top vs QCD), so the binary decision is exactly nearest-prototype on the unit hypersphere S^63. The claim is that `arccos` distance to the model's chosen prototype is an interpretable coordinate along which physics observables vary descriptively within each predicted class — checked for consistency with QCD splitting functions, angular collimation, and Lund topology, at a small measured accuracy cost.

## What was done

- **Primary — Tagger (class prototypes)**: EFN Φ [2→128→128→128] + ρ [128→128→64], 59,072 params, ArcFace margin m=0.5, scale s=16, seed 42. Trained on 1.2M jets, tested on 404k (Top Tagging Reference Dataset).
- **Baselines**: EFN+Linear and EFN+CosLinear (3 seeds each) to isolate the effect of the hypersphere vs the margin.
- **Model-view distance bins**: all 404k test events are binned by arccos distance to the prototype the model chose, within each predicted class arm. Ten equal-frequency bins back the physics-evolution table in the manuscript; produced by `scripts/analysis/prototype_distance_evolution_10bin.py`, `compute_dglap_by_distance.py`, `compute_ds_metrics_by_bin.py` (girth/$n_{SD}$ extras are tracked in `experiments/robustness_s16_m05/table3_extras.json`).
- **Validation battery**: SoftDrop z_g power-law fits, angular collimation, Lund planes, mass-decoupled AUC, 3-head geometry comparison (PR/PCA), JetNet30 out-of-distribution scan, frozen-backbone controls (EFN-CE and JetClass-pretrained ParT with post-hoc ArcFace heads).
- **Verification**: every reported number is tracked to an artifact under `experiments/`. This repo's SSOT gate (`scripts/analysis/verify_ssot.py`, 254 entries, 0 problems) checks the code-side claims; the companion paper repository carries the frozen 575-entry gate for the manuscript numbers.

## Results

| Model | Accuracy (404k test) | ROC AUC | Rejection@50%TPR |
|:------|:--------------------:|:-------:|:----------------:|
| EFN + ArcFace (s=16, m=0.5; 3-seed mean) | **91.85% ±0.03** | 0.974 | **124×** |
| EFN + Linear (3-seed mean) | 91.94% ±0.01 | 0.974 | 122× |
| EFN + CosLinear (3-seed mean) | 92.00% ±0.03 | 0.975 | 132× |

- **Distance-ordered physics** (model-view bins, 10 deciles): QCD arm mass 57 → 166 GeV (ρ=+0.88, multiplicity ρ=+0.96), Top arm τ32 0.374 → 0.701 (ρ=+1.00). Correct-classification purity falls to 0.615/0.606 in the outermost decile.
- **Prototype distance as an uncertainty score**: keeping the 50% of test jets closest to their assigned prototype cuts the error rate from 0.0816 to 0.0048 (17× lower; Appendix B of the manuscript).
- **Geometry**: joint ArcFace training concentrates embeddings in two PCA directions (>99.99% of variance, all three seeds; participation ratio 1.36–1.39); frozen-backbone controls reach only 0.90/0.83 two-PC variance. Prototypes 43.6° apart.

## Discussion

- The margin-free heads are slightly more accurate than EFN+ArcFace on this dataset. The contribution is the readable class-prototype representation, not SOTA accuracy.
- The embedding manifold is continuous and ordered by prototype distance; no discrete-cluster claim is made. Clustering/Dense–Dilute and PySR distillation were removed from this report because they did not add to this claim; those exploratory analyses are not part of this release.
- Known limits, stated openly: simulation-only (Pythia 8 + Delphes detector simulation, single generator), binary task, narrow pT window, exploratory p-values, and the collapse is demonstrated for joint margin training on this backbone (frozen-backbone controls do not reproduce it).

## Conclusion

A 59k-parameter tagger whose decision rule is exactly nearest-class-prototype on a hypersphere, with prototype distance as an interpretable coordinate that orders physics observables descriptively within each predicted class. Every number is traceable to tracked artifacts; no result rests on a single p-value or an unchecked claim.

## Reproduce

```bash
python -m venv .venv        # recommended; then activate it
# install the torch wheel for your backend first (CUDA / Windows GPU / CPU commands: see REPRODUCING.md "Environment")
pip install -r requirements.txt
pip install .               # makes the arcefn package importable for every command below

python scripts/download_data.py   # ~1.7 GB dataset (Zenodo record 2603256); stdlib-only, order does not matter

# Fastest checks first (no training needed, shipped checkpoint):
python -m scripts.docker_smoke                              # load checkpoint + forward pass (no dataset needed)
python -m scripts.analysis.compute_arcface_seed_metrics     # headline accuracies on the full 404k test set

# Training sanity run (small subset, not the paper numbers):
python -m scripts.train_arcface --scale 16 --seed 42 --quick

# Optional speedup: pre-convert H5 -> NumPy (opt-in locally)
# ARCEFN_AUTO_CONVERT=1 python -m scripts.train_arcface --scale 16 --seed 42
# Or manual: python -m scripts.convert_h5_to_npy
```

Layout: `arcefn/` (models, data, utils), `scripts/` (training, evaluation, `analysis/`, `figures/`), `experiments/*.json` (tracked results backing this report; the canonical ArcFace checkpoint is tracked at `experiments/robustness_s16_m05/checkpoint.pt`), `data/` (gitignored), `archive/` (gitignored local scratch, not versioned), `docs/` (repository documentation only; not in the release archive). Live producers stay in `scripts/`.

## License

MIT
