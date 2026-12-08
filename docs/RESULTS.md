# EFN–ArcFace Top Tagging — Research Report

## Abstract

This GitHub research report documents an IRC-safe Energy Flow Network (59,072 parameters) with an ArcFace head that learns one prototype per class (Top vs QCD) on the unit hypersphere S^63. The decision rule is exactly nearest prototype, so `arccos` distance to the chosen prototype is an interpretable coordinate. Physics observables and DGLAP exponents vary continuously along it; joint margin training collapses the embedding to an effectively 2-D manifold.

This is a GitHub research report, not submitted for journal publication. Please cite the GitHub repository if you use this work.

![Architecture](figures/architecture_schematic.png)

## 1. Method

Constituents → angular coordinates (Δη, Δφ, z) → per-particle Φ MLP → energy-weighted sum → ρ MLP → 64-D embedding, L²-normalised to S^63. ArcFace head: s=16, m=0.5, seed 42. Training: 1.2M jets; test: 404k (Top Tagging Reference Dataset). Baselines: EFN+Linear, EFN+CosLinear (3 seeds each).

## 2. Classification performance (404k test)

| Model | Accuracy | ROC AUC | Rejection@50%TPR |
|:------|:--------:|:-------:|:----------------:|
| EFN + ArcFace (5-seed mean) | **91.85% ± 0.02** | 0.974 | **124×** |
| EFN + Linear (3-seed mean) | 91.94% ±0.01 | 0.974 | 122× |
| EFN + CosLinear (3-seed mean) | 92.00% ±0.03 | 0.975 | 132× |
| Random forest (10 observables) | 92.37% | 0.977 | 150× |

Seed-to-seed spread for ArcFace is 0.05 pp (91.83–91.88% over five seeds), below the
binomial half-width ±0.08 pp at this n, so all geometry analyses use the seed-42
checkpoint (91.84%). The embedding norm is *not* inflated by plain cross-entropy:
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

**Classifier metrics on the same bins:** accuracy 1.000 → 0.610, precision 1.000 → 0.623, recall 0.877 → 0.668, F1 0.934 → 0.645, ROC AUC 0.957 → 0.642, PR AUC 0.878 → 0.646. Full table, bootstrap CIs and confusion counts: `experiments/robustness_s16_m05/ds_metrics_by_bin.json`.

![Lund TP](figures/lund_status_tp.png)
![Lund FN](figures/lund_status_fn.png)

## 4. Geometry and controls

Two PCA components carry 83.7% + 16.3% of the variance (≈100% together); TwoNN 2.21, participation ratio 1.38; prototypes 43.6° apart. Off-plane residual relative to the 2-D manifold is ≈0.0013 (unit sphere).

![Dimensionality](figures/dimensionality_3way.png)
![PCA scatter](figures/pca_scatter_3way.png)

The 2-D collapse needs the margin gradient to reach the backbone:

| Setup | Accuracy | 2-PC variance |
|:------|:--------:|:-------------:|
| EFN + ArcFace, joint | 0.9184 | 1.000 |
| Frozen JetClass-ParT + head | 0.8664 | 0.8337 |
| CE → ArcFace fine-tune (lr 1e-4) | 0.8755 | 0.9642 |
| CE → ArcFace fine-tune (lr 1e-3) | 0.5158 | — |

## 5. Physics checks and robustness

DGLAP exponent α of bounded z_g fits follows the prototype-distance coordinate (QCD ≈0 → −1.8 → 0; Top ≈0 → −0.6). Angular collimation tracks θg ≈ 2M/pT. Injection scan shows fixed prototypes (margins +0.416 / −0.516 across signal fractions); mass-window AUC shows the model uses substructure beyond mass. Robustness: rescaling/rotation 91.84% at all tested values, 20% constituent dropout 89.0%, FGSM/PGD drops ≤0.74%, conformal coverage 90.1% at 90% target.

![Angular](figures/angular_collimation.png)
![Injection scan](figures/poc_combined.png)
![Mass vs score](figures/mass_vs_score_scatter.png)

## 6. Out-of-distribution (JetNet30, hypothesis-generating)

W/Z bosons fall deeper toward the QCD prototype than gluons, and that placement is
mass-driven: fitting an in-distribution map from five observables to the signed margin
and applying it to each JetNet class reproduces the per-jet margin inside every class
(within-class Spearman +0.21 to +0.81) and the class ordering (ρ = 0.70 on margin;
ρ = 0.90, p = 0.037 on the top-assignment fraction). W/Z sit at 77–87 GeV, a narrow
spike inside the QCD mass bulk, while the gluon sample has a wide mass tail.

JetNet tops land near neither prototype (cos ≈ −0.26 QCD / −0.68 Top). The sample is
1.67× more boosted than training tops (median 991 GeV vs 594 GeV), and the predicted
angular shrinkage 0.60 matches the measured 0.50 (girth) and 0.54 (subjet ΔR).
Truncation to 30 constituents is refuted as the cause: in-distribution it costs only
0.011 of the true-top fraction against the 0.834 collapse (79× short). The residual
runs the *other* way from a simple "cannot cope" reading — the observable map predicts
a margin of −0.03 and a 51% top-assignment, while the model measures −0.43 and 10%, so
something the five observables do not capture pulls these jets QCD-ward.

![OOD](figures/poc_ood_similarity.png)

## 7. Discussion

The embedding is continuously ordered by prototype distance; no discrete-substructure claim is made. Clustering / Dense–Dilute and PySR symbolic distillation were removed from this report because they did not add to this claim. Their scripts and outputs remain in the git-ignored `archive/` for provenance. Limits: simulation-only Pythia 8, binary task, narrow pT window, exploratory p-values, collapse depends on joint margin training.

## Reproduce

```bash
python scripts/download_data.py
pip install -e .
python scripts/train_arcface.py --scale 16 --seed 42 --quick
.\.venv\Scripts\python.exe scripts/analysis/verify_ssot.py   # 123/123 numbers
```

All numbers are traceable to `experiments/ssot_paper_numbers.json`; run `.\.venv\Scripts\python.exe scripts/analysis/verify_ssot.py` to verify.

Provenance (what is authoritative, what is mirrored, run ledger): see [`docs/PROVENANCE.md`](PROVENANCE.md).
