# EFN–ArcFace Top Quark Tagging — GitHub Research Report

[![CI](https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging/actions/workflows/ci.yml/badge.svg)](https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

![Architecture](docs/figures/architecture_schematic.png)

**[🖼️ Results Gallery — experiment figures with captions](docs/RESULTS.md)**

## Citation

If you use this work, please cite the GitHub repository:

```bibtex
@misc{phiankham2026efnarcface,
  author       = {Thirathep N. Phiankham},
  title        = {EFN–ArcFace Top Quark Tagging and Jet Substructure via Hyperspherical Prototypes},
  year         = {2026},
  howpublished = {\url{https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging}},
  note         = {GitHub research report, not submitted for journal publication}
}
```

## Intro

Top-quark vs QCD jet classification is a core LHC task where deep taggers are accurate but opaque. The goal of this project is class prototypes: an IRC-safe Energy Flow Network backbone plus an ArcFace head that learns one prototype per class (Top vs QCD), so the binary decision is exactly nearest-prototype on the unit hypersphere S^63. The claim is that `arccos` distance to the model's chosen prototype is an interpretable coordinate along which physics observables vary continuously — checked against QCD splitting functions, angular collimation, and Lund topology.

## What was done

- **Primary — Tagger (class prototypes)**: EFN Φ [2→128→128→128] + ρ [128→128→64], 59,072 params, ArcFace margin m=0.5, scale s=16, seed 42. Trained on 1.2M jets, tested on 404k (Top Tagging Reference Dataset).
- **Baselines**: EFN+Linear and EFN+CosLinear (3 seeds each) to isolate the effect of the hypersphere vs the margin; random forest on 10 hand-crafted substructure observables.
- **Model-view distance bins**: all 404k test events are binned by arccos distance to the prototype the model chose, within each predicted class arm. Ten equal-frequency bins back the physics-evolution table and the DS-metrics table in the paper; producers are `scripts/analysis/prototype_distance_evolution_10bin.py`, `compute_table3_extras.py`, `compute_table3_nhard.py`, `compute_dglap_by_distance.py`, `compute_ds_metrics_by_bin.py`.
- **Validation battery**: SoftDrop z_g power-law fits, angular collimation, Lund planes, mass-decoupled AUC, 3-head geometry comparison (TwoNN/PR/PCA), JetNet30 out-of-distribution scan, frozen-backbone controls (EFN-CE and JetClass-pretrained ParT with post-hoc ArcFace heads).
- **Verification**: all 123 reported numbers are tracked to artifacts in `experiments/ssot_paper_numbers.json`; run `.\.venv\Scripts\python.exe scripts/analysis/verify_ssot.py`.

## Results

| Model | Accuracy (404k test) | ROC AUC | Rejection@50%TPR |
|:------|:--------------------:|:-------:|:----------------:|
| EFN + ArcFace (s=16, m=0.5) | **91.84% [91.76, 91.92]** | 0.974 | **124×** |
| EFN + Linear (3-seed mean) | 91.94% ±0.01 | 0.974 | 122× |
| EFN + CosLinear (3-seed mean) | 92.00% ±0.03 | 0.975 | 132× |
| RF (10 substructure features) | 92.37% | 0.977 | 150× |

- **Distance-ordered physics** (model-view bins, 10 deciles): QCD arm mass 57 → 166 GeV (ρ=+0.88, multiplicity ρ=+0.96), Top arm τ32 0.374 → 0.701 (ρ=+1.00). Correct-classification purity falls to 0.615/0.606 in the outermost decile.
- **DS metrics along the same coordinate**: accuracy 1.000 → 0.610, ROC AUC 0.957 → 0.642, over 10 equal-frequency bins.
- **Geometry**: joint ArcFace training collapses embeddings to ~2D (PCA 83.6+16.4%, TwoNN 2.21); frozen-backbone controls reach only 0.90/0.83 two-PC variance. Prototypes 43.6° apart.
- **Controls**: fine-tuning from CE weights reaches 0.964 two-PC variance (lr 1e-4); at lr 1e-3 accuracy collapses to 0.516.

## Discussion

- The random forest wins on accuracy: on this dataset, engineered features beat raw-kinematics EFN. The contribution is the readable class-prototype representation, not SOTA accuracy.
- The embedding manifold is continuous and ordered by prototype distance; no discrete-cluster claim is made. Clustering/Dense–Dilute and PySR distillation were removed from the manuscript because they did not add to this claim; their scripts and outputs remain in the ignored `archive/` for provenance.
- Known limits, stated openly: simulation-only (Pythia 8, no detector effects), binary task, narrow pT window, exploratory p-values, and dependence on joint margin training for the 2-D collapse.

## Conclusion

A 59k-parameter tagger whose decision rule is exactly nearest-class-prototype on a hypersphere, with prototype distance as an interpretable coordinate that orders physics observables. Every number is traceable to tracked artifacts; no result rests on a single p-value or an unchecked claim.

## Reproduce

```bash
python scripts/download_data.py   # ~1.7 GB dataset (Zenodo record 2603256)
pip install -e .
python scripts/train_arcface.py --scale 16 --seed 42 --quick   # sanity run

# Optional speedup: pre-convert H5 -> NumPy (auto on Kaggle, opt-in locally)
# ARCEFN_AUTO_CONVERT=1 python scripts/train_arcface.py --scale 16 --seed 42
# Or manual: python -m scripts.convert_h5_to_npy

# Run on Kaggle (free GPU): see KAGGLE.md
```

Layout: `arcefn/` (models, data, utils), `scripts/` (training, evaluation, `analysis/`, `figures/`), `experiments/*.json` (tracked results backing the paper), `configs/`, `data/` (gitignored), `archive/` (gitignored scratch: removed PySR/clustering diagnostics), `docs/` (overview figure + results gallery). Live producers stay in `scripts/`; `archive/` is intentionally unversioned.

## Citation

```bibtex
@misc{phiankham2026efnarcface,
  author = {Thirathep N. Phiankham},
  title = {EFN--ArcFace Top Quark Tagging and Jet Substructure via Hyperspherical Prototypes},
  year = {2026},
  howpublished = {\url{https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging}},
  note = {GitHub research project}
}
```

## License

MIT
