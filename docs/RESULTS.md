# EFN–ArcFace Top Tagging — Research Report

## Abstract

This GitHub research report documents an IRC-safe Energy Flow Network (59,072 parameters) with an ArcFace head that learns one prototype per class (Top vs QCD) on the unit hypersphere S^63. The decision rule is nearest prototype (at inference identical to the cosine-linear rule; the margin acts in training), so `arccos` distance to the chosen prototype is an interpretable coordinate. Physics observables vary descriptively along it within each predicted class, and DGLAP exponents follow the same coordinate; joint margin training concentrates the embedding in two PCA directions in every seed.

This is a GitHub research report accompanying the arXiv preprint. Please cite the GitHub repository if you use this work.

![Architecture](figures/architecture_schematic.png)

## 1. Method

Constituents → angular coordinates (Δη, Δφ, z) → per-particle Φ MLP → energy-weighted sum → ρ MLP → 64-D embedding, L²-normalised to S^63. ArcFace head: s=16, m=0.5, seed 42. Training: 1.2M jets; test: 404k (Top Tagging Reference Dataset). Baselines: EFN+Linear, EFN+CosLinear (3 seeds each).

## 2. Classification performance (404k test)

| Model | Accuracy | ROC AUC | Rejection@50%TPR |
|:------|:--------:|:-------:|:----------------:|
| EFN + ArcFace (3-seed mean) | **91.85% ± 0.03** | 0.974 | **124×** |
| EFN + Linear (3-seed mean) | 91.94% ±0.01 | 0.974 | 122× |
| EFN + CosLinear (3-seed mean) | 92.00% ±0.03 | 0.975 | 132× |
| Random forest (10 observables) | 92.37% | 0.977 | 150× |

AUC and rejection are from the seed-42 run, as in the manuscript. Seed-to-seed
accuracy spread for ArcFace is 0.05 pp (91.83–91.88% over the three seeds 42/123/7). The core
geometry claims (two-PC fractions, TwoNN/PR ranges, DGLAP status ordering, swap
baselines) are replicated across seeds; the remaining single-checkpoint analyses
(embedding-axis correlations/MI, per-stratum correlations) use seed 42 (91.84%).
The embedding norm is *not* inflated by plain cross-entropy:
the coefficient of variation of ‖z‖ is 0.588 (Linear), 0.600 (CosLinear) and 0.550
(ArcFace). What differs is the norm–confidence correlation, +0.714 (Linear, whose
logits scale with ‖z‖) versus −0.285 and −0.180 for the hyperspherical heads.

![ROC](figures/final_roc_curves.png)
![Rejection](figures/final_rejection_rates.png)

The random forest is slightly more accurate; the contribution is the readable prototype rule, not SOTA.

## 3. Model-view distance coordinate

All 404k test events are binned by `arccos` distance to the prototype the **model chose**, within each predicted class arm, 10 equal-frequency bins (correct and incorrect events alike). This replaces the earlier ground-truth-conditioned binning.

**Physics evolution (Top arm):** τ32 rises 0.374 → 0.701 (ρ=+1.00), mass peaks at 184.6 GeV in bin 7 (ρ=+0.78).
**QCD arm:** mass rises 57 → 166 GeV (ρ=+0.88), multiplicity ρ=+0.96.
Purity of the predicted class falls to 0.615 (Top) / 0.606 (QCD) in the outermost bin.

**Classifier metrics on the same bins:** accuracy 1.000 → 0.610, precision 1.000 → 0.623, recall 0.877 → 0.668, F1 0.934 → 0.645, ROC AUC 0.957 → 0.642, PR AUC 0.878 → 0.646. Full table, accuracy bootstrap CIs and confusion counts: `experiments/robustness_s16_m05/ds_metrics_by_bin.json`.

![Lund TP](figures/lund_status_tp.png)
![Lund FN](figures/lund_status_fn.png)

## 4. Geometry and controls

Two PCA components carry 83.6% + 16.4% of the variance (>99.99% together in every seed); TwoNN 1.76–2.21 across three seeds, participation ratio 1.37–1.40; prototypes 43.6° apart. Off-plane residual relative to the 2-D manifold is ≈0.003 (60k subsample, unit sphere).

![Dimensionality](figures/dimensionality_3way.png)
![PCA scatter](figures/pca_scatter_3way.png)

The two-PC concentration is associated with joint margin training (the frozen controls cannot by themselves isolate joint training from objective):

| Setup | Accuracy | 2-PC variance |
|:------|:--------:|:-------------:|
| EFN + ArcFace, joint | 0.9184 | 1.000 |
| Frozen EFN-CE + ArcFace head | 0.9182 | 0.9005 |
| Frozen JetClass-ParT + head | 0.8664 | 0.8337 |

Frozen-control rows: the EFN-CE head was fit on a 20k draw and evaluated on a 10k draw from the test embeddings (overlap stated in the paper); the ParT row uses an external checkpoint that is not redistributed here, evaluated on the matched 404k test labels.

## 5. Physics checks and robustness

DGLAP exponent α of bounded z_g fits follows the prototype-distance coordinate (QCD bins: α from ≈0 in bin 0 through −1.256 in bin 6 to −0.034 in bin 9, with β≈0 in bins 0–8; Top bins: α pinned at 0 with β≈3 in bins 0–3, then β→0). Angular collimation tracks θg ≈ 2M/pT. Injection scan shows fixed prototypes (per-class margins +0.416 / −0.520 across signal fractions); mass-window AUC shows the model uses substructure beyond mass. Robustness: rescaling/rotation 91.84% at all tested values, 20% constituent dropout 89.0%.

![Angular](figures/angular_collimation.png)
![Injection scan](figures/combined_figure.png)
![Mass vs score](figures/mass_vs_score_scatter.png)

## 6. Out-of-distribution (JetNet30, hypothesis-generating)

W/Z bosons fall deeper toward the QCD prototype than gluons, and that placement is
mass-driven: fitting an in-distribution map from five observables to the signed margin
and applying it to each JetNet class reproduces the per-jet margin inside every class
(within-class Spearman +0.21 to +0.81) and the class ordering (ρ = 0.70 on margin;
ρ = 0.90 (exact permutation p = 0.083 two-sided at n=5) on the top-assignment fraction). W/Z sit at 77–87 GeV, a narrow
spike inside the QCD mass bulk, while the gluon sample has a wide mass tail.

JetNet tops land near neither prototype (cos ≈ −0.26 QCD / −0.68 Top). The sample is
1.67× more boosted than training tops (median 991 GeV vs 594 GeV), and the predicted
angular shrinkage 0.60 matches the measured 0.50 (girth) and 0.54 (subjet ΔR).
Truncation to 30 constituents is refuted as the cause: in-distribution it costs only
0.011 of the true-top fraction against the 0.834 collapse (79× short). The residual
runs the *other* way from a simple "cannot cope" reading — the observable map predicts
a margin of −0.03 and a 51% top-assignment, while the model measures −0.43 and 10%, so
something the five observables do not capture pulls these jets QCD-ward.

![OOD](figures/jetnet_ood_similarity.png)

## 7. Discussion

The embedding is continuously ordered by prototype distance; no discrete-substructure claim is made. Clustering / Dense–Dilute and PySR symbolic distillation were removed from this report because they did not add to this claim; those exploratory analyses are not part of the Zenodo archive (they remain in this repository). Limits: simulation-only Pythia 8 (single generator), binary task, narrow pT window, exploratory p-values, collapse associated with the joint margin training package.

## Reproduce

```bash
python scripts/download_data.py
pip install -r requirements.txt   # install your backend's torch wheel first (see REPRODUCING.md)
python scripts/train_arcface.py --scale 16 --seed 42 --quick
.\.venv\Scripts\python.exe -m scripts.analysis.verify_ssot   # code SSOT gate: 265 entries, 0 problems
```

All numbers are traceable to artifacts under `experiments/`; manuscript numbers are additionally frozen by the companion paper repository's gate (349 entries).

Provenance (what is authoritative, what is mirrored, run ledger): see [`docs/PROVENANCE.md`](PROVENANCE.md).
