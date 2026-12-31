# Reproducing the results (EFN–ArcFace top tagging)

This document maps **every quantitative claim** in the preprint (companion
paper repository) to the exact command, artifact, and expected value needed
to reproduce it.

## Environment

- Python 3.12 venv: `.\\.venv\\Scripts\\python.exe` (Windows; equivalent on Linux/macOS).
- Install: install the torch wheel for your backend first (CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu121`; DirectML on Windows: `pip install torch==2.3.1 torch-directml "numpy<2"`; or CPU-only), then `pip install -r requirements.txt`. Backend selection is automatic (`arcefn/utils/device.py`); `ARCEFN_DEVICE=cuda|dml|cpu` forces one.
- All analysis scripts are run **from the repository root** as modules:
  ```
  .\\.venv\\Scripts\\python.exe -m scripts.analysis.<name> [args]
  ```
  (plain `python scripts/...` fails because the `arcefn` package needs the repo root on `sys.path`).
  On Linux/macOS, replace `.\\.venv\\Scripts\\python.exe` below with your virtualenv's `python`.
- Backends exercised while producing the shipped artifacts: DirectML (Windows) and CPU. The CUDA backend goes through the same device-selection code but was not exercised when producing the shipped artifacts.
- Data: `data/top_tagging/test.h5` (404,000 test events) — download instructions in README.
- Required caches (regenerable, not tracked): `experiments/robustness_s16_m05/embeddings.npz`
  via `scripts/analysis/compute_test_logits.py`,
  `experiments/robustness_s16_m05/test_features.parquet` via
  `scripts/analysis/cache_physics_features.py`, and
  `experiments/robustness_s16_m05/prototype_distance_evolution.npz` via
  `scripts/analysis/compute_prototype_distance_evolution.py` (needed by the
  causal sweep, the 10-bin evolution producer, and the bin-evolution figure
  plotter), plus `experiments/physics_sr/logits.npz` and
  `experiments/paired_scores_cache.npz` via
  `scripts/analysis/rebuild_derived_caches.py` (or
  `compute_test_logits.py` / `compute_bootstrap_ci.py --max-events 404000`
  respectively). Several analysis producers
  (margin grid, baseline-seed accuracies, dim ablation) additionally read
  legacy checkpoints from `ARCEFN_LEGACY_EXPERIMENTS` (default
  `legacy_experiments`, not redistributed); for those
  artifacts the frozen JSONs in the companion paper repository are canonical.
- CPU-only environments: create `checkpoint_cpu.pt` next to a DirectML-saved
  `checkpoint.pt` with `scripts/make_cpu_checkpoint.py`; loaders fall back to
  it automatically.
- Figure producers write either directly to the companion paper figures
  (`ARCEFN_PAPER_FIGURES` or the sibling checkout) or to `experiments/` /
  the repo root (`plot_bin_evolution`, `plot_frozen_controls_pca`,
  `plot_status_hypersphere_3d`, `compute_four_extremes`, `compute_eda`,
  `jetnet_ood_generalization`, `compute_bootstrap_ci`); copy those PNGs into
  `paper/figures/` after running. The Herwig paired check reads
  `data/herwig_top/*` from Zenodo 16986897 (see the producer docstring).
- Unless stated otherwise: **seed 42**, **no replacement**, and **full 404k test set**.
- The canonical ArcFace checkpoint is tracked in git at
  `experiments/robustness_s16_m05/checkpoint.pt` (force-added, 364 KB). Baseline
  seed-42 and ArcFace seed-7/123 checkpoints are also tracked in this release
  (each with a CPU-resident `checkpoint_cpu.pt` copy); baseline checkpoints for
  seeds 123/7 live in the legacy tree and are not redistributed — regenerate
  with `scripts/train_arcface.py`, `scripts/train_baselines.py`.
  All result JSONs (paper-relevant subset) ARE tracked.
- Hyperparameters (what was tuned vs fixed): $s=16.0$, $m=0.5$ from face literature (tested 0.3/0.5/0.7 on val, $m=0.5$ stable); $\Phi$ 128-d, $\rho$ 64-d fixed (Komiske et al.); embedding 64-d primary + 2-d ablation ($\Delta+0.05$~pp $p=0.125$)---no 4/8/16-d sweep (resource ceiling, $\sim$18h/train); Adam $10^{-3}$, OneCycleLR, 50 epochs, batch 128$\to$1024 accum, seed 42 (123/7 stability). No extensive swapping: keeps G4 falsifiable without conflating tuning; full config in each `config.json`.
- Main-run provenance (`experiments/robustness_s16_m05/`): `checkpoint.pt` (2026-06-24) and
  `embeddings.npz` (2026-07-03) are the authoritative model + embedding artifacts behind every
  test-set number (the `.npz` itself is regenerated via `compute_test_logits.py` per the
  caches note above and is not redistributed). `history.json` (2026-08-15) is the training/validation curve (regenerable);
  its final val_acc is 0.9175, and the paper's 0.9184 is the disjoint test-set accuracy.
  `arcefn/config.json` was previously populated from the superseded 100-epoch run
  (`arcface_100ep/metrics.json`, 0.91745 acc / 46,592 params) — corrected 2026-08-15 to the
  main run (59,072 params).

**Fastest verification path (headline numbers only, no training):**
1. `python -m scripts.docker_smoke` — loads the shipped canonical checkpoint (CPU copy included) and runs a forward pass.
2. `python -m scripts.analysis.compute_arcface_seed_metrics` — recomputes the seed accuracies on the full 404k test set from the shipped checkpoints (expect 0.9184 for seed 42; needs the dataset).
3. Regenerate the caches listed under Environment, then `python -m scripts.analysis.compute_prototype_distance_evolution --max-events 404000` followed by `python -m scripts.analysis.prototype_distance_evolution_10bin` for the physics-evolution table.

## Number -> command -> artifact -> expected value

| Paper claim | Command | Artifact | Expected |
|---|---|---|---|
| Accuracy 91.84% [91.76, 91.92] | `compute_paired_stats.py` | `experiments/paired_model_stats.json` | acc=0.9184; 95% binomial CI [0.9176, 0.9192] |
| Table 1 AUC / Rejection@50%TPR (0.974/0.974/0.975; 124/122/132) | `compute_bootstrap_ci.py --max-events 404000` | `experiments/final_analysis_results.json` | arcface AUC 0.9739, rej50 123.6; linear 0.9743/121.6; coslinear 0.9748/131.7 (WARNING: a full run rewrites this file — restore the canonical 404k copy from git afterwards, or use `--replot` to regenerate figures only) |
| McNemar p-values (4.3e-05 / 1.3e-08 / 0.16) | `compute_paired_stats.py` | `experiments/paired_model_stats.json` | pairwise discordants + continuity-corrected chi2 |
| ArcFace seed variability (91.84 / 91.88 / 91.83% for seeds 42/123/7) | `compute_arcface_seed_metrics.py` | `experiments/arcface_seed_metrics.json` | test acc + confusion matrix + best/final val_acc per seed (full 404k forward pass) |
| Robustness 4-momentum (JES) rescaling 91.84% all scales | `compute_robustness_tests.py` (N_EVENTS=404000) | `experiments/robustness_tests_results.json` | 0.9184 at 0.5/0.8/1.0/1.5/2.0x (full E,px,py,pz scaling) |
| Robustness azimuthal rotation 91.84% all angles | same | same | 0.9184 at 0/0.1/0.5/1.0/2.0 rad (phys. phi_i -> phi_i + alpha) |
| Robustness dropout 91.84/91.04/88.95/79.23/55.91% | same | same | at 0/10/20/50/80% |
| Geometry 3-seed ranges (cum2 $\geq$0.99999, PR 1.37--1.40) | `compute_multi_seed_geometry.py` (50k/seed; superseded by the full-set row below) | `experiments/robustness_s16_m05/multi_seed_geometry.json` | per-checkpoint pca_cum2/twonn/PR/off-plane for seeds 42/123/7 (artifact also stores 67/404); seed-42 PR 1.3776; superseded by `multi_seed_geometry_full.json` |
| Prototype separation gamma across 3 seeds (paper, 42/123/7) | `compute_gamma_seed_sweep.py` (centers only) | `experiments/robustness_s16_m05/gamma_seed_sweep.json` | uniform 3-seed summary (42/123/7) gated in SSOT as `gamma_seed_*` (DERIVED `gamma3:`); the artifact also stores seeds 67/404, whose checkpoints are local-only |
| (s, m) grid geometry, 9 checkpoints (50k events each; superseded by full-set row below) | `compute_margin_scale_geometry.py` (env `ARCEFN_LEGACY_EXPERIMENTS`; legacy checkpoints not shipped) | `experiments/robustness_s16_m05/margin_scale_geometry.json` | gamma/cum2/TwoNN/PR/off-plane per (s=8/16/32, m=0/0.3/0.5); s16_m0.50 is the canonical configuration (gamma 43.61 deg, cum2 1.0); artifact shipped, grid checkpoints are legacy-only; superseded by `margin_scale_geometry_full.json` |
| DGLAP α sensitivity (TP +0.32, CI [0.28, 0.36], α∈[-2,2]) | `compute_deferred_additions.py` | `experiments/robustness_s16_m05/dglap_alpha_sensitivity.json` | published-bounds refit reproduces artifact α; widened fit per status |
| Per-stratum Spearman table (Table in Appendix) | `compute_deferred_additions.py` | `experiments/robustness_s16_m05/stratified_spearman_table.json` | ρ per TP/TN/FP/FN × observable |
| Slab AUC Hanley–McNeil SEs (median 0.0038) | `compute_deferred_additions.py` | `experiments/robustness_s16_m05/slab_auc_se.json` | 16 slabs + [172,177] GeV slab SE 0.0027 |
| Swap + DGLAP seed replication | `compute_seed_replication.py` | `experiments/robustness_s16_m05/swap_seed_replication.json`, `experiments/robustness_s16_m05/dglap_seed_replication.json` | swap baselines seeds 7/123 identical at printed precision; DGLAP ordering all 3 seeds (42/123/7 subset used in the paper) |
| Per-stratum correlations + slab AUC seed replication | `compute_seed_replication_physics.py` | `experiments/seed_replication_physics.json` | TN mass $\rho$ +0.86..+0.87, TP $\tau_{32}$ +0.715..+0.718 across seeds 42/7/123; CosLinear seed-42 control weaker |
| Baseline seed accuracies (full 404k, seeds 42/123/7) | `compute_baseline_seed_accs.py` | `experiments/robustness_s16_m05/baseline_seed_accs.json` | CosLinear 0.9198/0.9203/0.9198; Linear 0.9195/0.9195/0.9193 (archived metrics predate the per-chunk scheduler fix; retraining now drifts slightly) |
| SoftDrop failure fractions (QCD 1.0%, top 0.01%: zg≤0.1) | `compute_softdrop_failures.py` | `experiments/robustness_s16_m05/softdrop_failures.json` | per-class and per-status fractions |
| Table 4 PCA 2 comps > 99.9% (83.7/16.3) | `compute_interpretation.py` | `experiments/interpretation_full_results.json` | pca_variance [0.837078, 0.162916, ...] |
| Dim-ablation: 2D training parity (91.89% vs 91.84%, Δ=+0.05pp, p=0.125) | `compute_dim_ablation_eval.py` (evaluation only; the frozen result file has no redistributed training producer) | `experiments/dim_ablation_results.json` | d=2 acc 0.918948 AUC 0.9741 rej50 124.79; d=64 acc 0.918403 AUC 0.9739 rej50 123.65; McNemar chi2=2.359 p=0.125; gate passed (|Δacc|<0.2pp, |ΔAUC|<0.003, |Δrej50|<30) |
| MI top-5 dims > 0.92 with Mass; effect sizes (d=1.73 QCD, 1.11 Top tau32) | `compute_interpretation.py` | same | top_mi_pairs; effect_sizes |
| Mass-decorrelation AUC 0.89 [140,170), 90.2% [150,200) | `mass_decoupled_accuracy.py` (50000) | `experiments/mass_decoupled_results.json` | 0.8873 / 0.9024 |
| ~8% of jets > 160 GeV misclassified as QCD | `verify_misc.py` (full test set) | `experiments/misc_verify.json` | frac_pred_qcd at mass>160 GeV = 0.0758; artifact also stores the per-split EDA moments |
| Injection scan 0.416+-0.003 / -0.520+-0.005 / mean predicted-fraction deviation 0.042 (max 0.095; 19 interior points) | `injection_scan.py` | `experiments/injection_scan_results.json` | margins per 5% step, 20k/step |
| OOD JetNet30 cos values (W/Z 0.58, gluon 0.39, quark 0.45; top < -0.2 / < -0.6) | `jetnet_ood_generalization.py` (JETS_PER_CLASS=None, all events) | `experiments/jetnet_ood_results.json` | per-class cosine similarities |
| Embedding norms by head (means ArcFace 8.91 / CosLinear 6.42 / Linear 4.06; dispersion 0.550/0.600/0.588; r(norm,conf) -0.180/-0.285/+0.714) | `compute_embedding_norm_by_backbone.py` (20000 events) | `experiments/robustness_s16_m05/embedding_norm_by_backbone.json` | per-backbone norm_mean/frac_of_max_norm/corr (paper Table, Appendix) |
| EDA table (train 1,211,000 / val 403,000 / test 404,000; means) | `compute_eda.py` | `experiments/eda/eda_stats.json` | per-split stats |
| EDA supplement sigma(pT)=29, sigma(M)=56, corr 0.94/0.62, tau32 0.55/0.73, mult diff ~11 | `compute_eda_supplement.py` (n=100k, seed 42) | `experiments/eda_supplement_results.json` | pT std 28.738; M std 56.432; corr 0.9436/0.6244; tau32 0.548/0.733; mult 54.70/43.37 |
| Mass-cut 83.8% @ 160 GeV / 88.9% @ 140 GeV (optimal) | `compute_mass_cut.py` (jet masses from summed constituent four-momenta) | `experiments/mass_cut_results.json` | acc per cut: 100->0.8165, 120->0.8682, 140->0.8891, 150->0.8775, 160->0.8379, 172->0.7283 |
| Mass-only null comparison (superseded by the full-set row below) | `compute_mass_window_null.py` | `experiments/mass_window_null.json` | 50k subset; mass_only_auc 0.6963 [140,170) / 0.5484 [150,200) (mass-only ranker + prevalence baseline); superseded by `mass_window_full.json` |
| pT smear 5\% per-constituent Gaussian (404k, seed 42) | `compute_pt_smear.py [--sigma 0.05]` | `experiments/pt_smear_results.json`, `experiments/robustness_s16_m05/pt_smear_results.json` | clean 0.91840 smeared 0.91833 $\Delta=-0.007$~pp (IRC-safe averaging) |
| IRC injection (full 404k test set): mean cos > 0.999 at all levels | `compute_irc_injection.py` | `experiments/irc_injection_results.json` | n_jets 404000; min mean cosine similarity over tests 0.999908 |
| Figures (ROC, rejection rates) | `compute_bootstrap_ci.py --max-events 404000` | `experiments/final_roc_curves.png`, `final_rejection_rates.png` | copied into `paper/figures/` (PNGs are not in this archive; the command regenerates them) |
| Angular collimation | `generate_angular_collimation.py` (404000; repo-only, not in the release archive) | `experiments/robustness_s16_m05/angular_collimation.png` | scaling exponents |
| Embedding axes correlation (PC1 vs mass pearson -0.887, r2 0.79) | `compute_embedding_axes.py` | `experiments/embedding_axes.json` | pca_variance_ratio + per-feature pearson/r2 |
| Code-side SSOT gate (254 entries) | `create_ssot.py`, then `verify_ssot.py` | `experiments/ssot_paper_numbers.json` | regenerate + verify: 254 entries, 0 problems; every gated paper number resolves from its artifact pointer here |
| Prototype-distance 10-bin evolution (paper phys-evol table) | `prototype_distance_evolution_10bin.py` | `experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json` | per-arm 10-bin purity/mass/tau32 vs distance; values gated in SSOT |
| CosLinear prototype-distance 10-bin ladder (seed 42) | `compute_coslinear_distance_evolution_10bin.py` | `experiments/robustness_s16_m05/coslinear_distance_evolution_10bin.json` | mirror of the ArcFace 10-bin producer; validation-gated inside against `seed_replication_physics.json`; top mass −0.78, tau32 +1.00; QCD mass +0.73, tau32 −0.41 (`coslin_ladder_*` in SSOT) |
| Bin figure statistics + medoid representatives | `compute_bin_figure_stats.py`, then `compute_bin_rep_jets.py` | `experiments/robustness_s16_m05/bin_figure_stats.json` | per-bin girth/purity/mass/tau32 + rep medoid fields (rep_* keys added by the second script) |
| Canonical representative jets | `compute_canonical_pair_reps.py` | `experiments/robustness_s16_m05/canonical_pair_reps.json` | most-confident correct/wrong picks by signed margin |
| Four extreme jets + margin-degeneracy ceiling | `compute_four_extremes.py` | `experiments/robustness_s16_m05/four_extremes.json` | TP/TN/FP/FN extremes; unsigned-margin ceiling 2sin(gamma/2) cross-checked |
| Distance-dilute quadrant means | `compute_distance_dilute.py` | `experiments/distance_dilute.json` | quadrant signed-margin means used as the four-extremes cross-check |
| Causal rotation sweep + nulls (needs the PDE cache above) | `compute_causal_sweep.py`; `causal_null_2param.py`; `causal_null_fracmatched.py` | `experiments/robustness_s16_m05/causal_test_explore.json`, `experiments/robustness_s16_m05/causal_null_2param.json`, `experiments/robustness_s16_m05/causal_null_fracmatched.json` | rotation sweep plus the two fair-null summaries (gamma-fixed 2-parameter null; fraction-matched null with degenerate-gamma check) |
| DGLAP by distance bin (paper Table) | `compute_dglap_by_distance.py` | `experiments/robustness_s16_m05/dglap_by_distance.json` | per-bin bounded-fit alpha/beta/R2 per arm |
| TP/FP/TN/FN DGLAP fits | `compute_tpfp_dglap.py` | `experiments/robustness_s16_m05/tpfp_dglap.json` | per-status alpha/beta/R2 (SSOT dglap_tf_*) |
| DGLAP bin-agreement check | `compute_dglap_bin_agreement.py` | `experiments/robustness_s16_m05/dglap_bin_agreement.json` | binned vs per-status fit agreement |
| DS metrics by distance bin | `compute_ds_metrics_by_bin.py` | `experiments/robustness_s16_m05/ds_metrics_by_bin.json` | per-bin accuracy/AUC along the distance coordinate |
| Herwig paired check + ordering bins | `compute_herwig_pair_eval.py`; `compute_herwig_ordering_bins.py` | `experiments/robustness_s16_m05/herwig_pair_eval.json`, `experiments/robustness_s16_m05/herwig_ordering_bins.json` | paired-set accuracy/PCA/off-plane; ordering deciles |
| Herwig tau32 ordering | `compute_herwig_tau32_ordering.py` | `experiments/robustness_s16_m05/herwig_tau32_ordering.json` | per-event Spearman(tau32, own-prototype distance) within predicted arm: top +0.72 (Pythia) / +0.72 (Herwig), QCD −0.25 / −0.24 |
| Mass decorrelation + operating points | `compute_mass_decorrelation.py`; `compute_mass_decorrelation_operating_points.py` | `experiments/robustness_s16_m05/mass_decorrelation.json`, `experiments/robustness_s16_m05/mass_decorrelation_operating_points.json` | slab AUCs, predeclared verdict rule, matched-efficiency mass cut |
| Observable-stratified summaries | `compute_observable_stratified.py` | `experiments/robustness_s16_m05/observable_stratified.json` | per-stratum observable summaries |
| OOD kinematics scan | `compute_ood_kinematics.py` | `experiments/robustness_s16_m05/ood_kinematics.json` | out-of-distribution diagnostics |
| Frozen-backbone controls | `efn_ce_arcface_disjoint.py` (EFN-CE head, train-split fit); `verify_deferred_analyses.py` (frozen-ParT ordering) | `experiments/robustness_s16_m05/frozen_efn_ce_arcface_disjoint.json`, `experiments/robustness_s16_m05/frozen_part_ordering.json`, `experiments/controls/frozen_part_arcface.json`, `experiments/robustness_s16_m05/part_control_source.json` | disjoint frozen-EFN ArcFace-head control: accuracy 0.9185, cum2 0.9005 (head fit on the train split; identical 10k eval draw as the original protocol, whose artifacts remain in the repo but are not part of this archive); the frozen-ParT artifacts (`frozen_part_arcface.json`, `part_control_source.json`, training log) come from the external pipeline and are shipped frozen, SSOT-gated |
| Deferred-analysis checks | `verify_deferred_analyses.py` | `experiments/robustness_s16_m05/quadrant_scan.json`, `experiments/ordered_vs_grouped.json`, `experiments/robustness_s16_m05/mass_matched_dglap.json` | quadrant threshold scan; ordered-vs-grouped density (second artifact's producer archived before this release, artifact SSOT-gated); mass-matched DGLAP controls (FP-minus-matched-QCD alpha difference consistent with 0 under mass matching for the QCD-reservoir variants) |
| Dimensionality suite | `compute_dim_3way_50k.py`; `compute_dim_seed_sweep.py`; `compute_dimensionality.py` | `experiments/dim_3way_50k.json`, `experiments/dim_seed_sweep.json`, `experiments/dimensionality_results.json` | TwoNN/PR/PCA per head and seed (50k prefix artifacts; superseded for the paper numbers by the full-set row above) |
| Laplacian eigenmaps of the embedding arc | `compute_laplacian_eigenmaps.py` | `experiments/robustness_s16_m05/laplacian_eigenmaps.json` | full 404,000-event test embeddings; eigenvalues/gaps gated in SSOT (lap_*) |
| Full-set embedding geometry (PCA/PR per head) | `compute_fullset_geometry.py` | `experiments/dim_3way_full.json`, `experiments/dim_seed_sweep_full.json`, `experiments/robustness_s16_m05/multi_seed_geometry_full.json`, `experiments/robustness_s16_m05/margin_scale_geometry_full.json` | 404k test set, no subsample; PCA 83.7/16.3% (ArcFace), PR 1.38; values gated in SSOT |
| Mass-window discrimination (full test set) | `compute_mass_window_null.py` | `experiments/mass_window_full.json` | 404k test set; AUC 0.89/0.88 vs mass-only 0.69/0.56; values gated in SSOT |
| CosLinear stratified seed replication | `compute_coslinear_stratified_seeds.py` | `experiments/robustness_s16_m05/coslinear_stratified_seed_replication.json` | seeds 7/123 inference from the in-repo recovered checkpoints |
| 2-D ablation ordering check | `dim2_ordering_check.py` | `experiments/ablation_dim_2/dim2_ordering_check.json` | ordering check on the 2-D ablation embeddings |
| Risk-coverage (selective prediction) | `compute_risk_coverage.py` | `experiments/robustness_s16_m05/risk_coverage.json` | coverage-risk curves |
| Wrong-quadrant anatomy | `compute_wrong_quadrants.py` | `experiments/robustness_s16_m05/wrong_quadrants.json` | FP/FN quadrant summaries |
| Status-hypersphere 3D projection data | `plot_status_hypersphere_3d.py` | `experiments/robustness_s16_m05/status_hypersphere_3d.json` | top-3 singular-direction coordinates for the 3D status figure |
| Feature sentinel audit | `audit_feature_sentinels.py` (needs `rebuild_derived_caches.py` outputs incl. rf_cache_test.npz) | `experiments/feature_sentinel_audit.json` | SoftDrop/tau-fallback sentinel census across caches |
| Seed accuracies (all heads) | `eval_seed_accs.py` | `experiments/seed_accs.json` | per-seed accuracies feeding the 3-seed means |

## Statistical claims (Section "Statistical Considerations")

- 95% binomial CI at n=404,000, p=0.9184: `p +- 1.96*sqrt(p(1-p)/n)` = +-0.000844 -> [91.76, 91.92] (analytic; matches bootstrap CI [91.76, 91.92]).
- Subsampled analyses use fixed, deterministic subsets of the test set (the first N events, or a seeded random draw with seed 42 where noted), shared across models -> strictly paired (McNemar valid).
- Power: unpaired two-proportion test on 404k resolves ~0.17 pp at 80% power; McNemar resolves differences below that; per-group n for Cohen d = 15.7/d^2 (393 for d=0.2; ~5 for d=1.75).

## Superseded / NOT to be used

The following artifacts predate the final analysis and contain outdated or
incorrect numbers. They are tracked for completeness only and must not be
cited. No file from the superseded set is included in this release archive;
the files listed below remain in the
project repository only. Superseded/exploratory result files have been **moved to
`experiments/archive/`** (2026-08-18 cleanup); a handful are still listed at the
top level because the paper or this document references them:

- `experiments/archive/comprehensive_analysis_results.json` — orphaned producer script (never in repo); l4 dropout/rotation numbers WRONG
- `experiments/archive/full_analysis_results.json` — old pre-audit numbers
- `experiments/archive/ap_splitting_results.json` — superseded by `dglap_fit_params.json` (bounds change)
- `experiments/archive/robustness_results.json`, `robustness_results_table.md` — old s x m sweep, different n and method
- `experiments/archive/bayesian_results*.json`, `decision_tree_results.json`, `dt_rules_results.json`, `grooming_sweep_results.json`, `onnx_results.json`, `emd_validation_results.json`, `interpretation_results.json` — exploratory, not in paper
- `experiments/archive/alignment_uniformity_results.json` — superseded by `embedding_geometry_results.json`
- `experiments/archive/pgd_attack_results.json` — superseded by `adversarial_results.json` (n=20000)
- `experiments/archive/arcface_100ep/metrics.json` — final-epoch checkpoint metrics differ from best-val checkpoint used for all paper numbers
- `experiments/archive/baselines_coslinear_seed_*_metrics.json` — final-epoch roc_auc anomaly; paper uses best-val checkpoints via `compute_bootstrap_ci.py`
- `experiments/archive/jetnet_poc/*`, `lorentznet_subclasses*.json` — POCs, not in the paper

## Docker (alternative environment)

The repo-root `Dockerfile` builds a Linux CPU image (Python 3.12,
dependencies from `requirements.txt`, CPU-resident
`checkpoint_cpu.pt` included):

```bash
docker build -t arcefn-repro .
docker run --rm arcefn-repro            # smoke test: checkpoint load + forward pass
docker compose run --rm arcefn-repro    # same smoke, with ./data mounted read-only
```

Data files are not in the image; download them on the host as described
above and mount `./data` (compose does this, read-only). Inside the
container the checkpoint smoke test and scripts whose inputs are present
run at CPU speed; producers needing the legacy checkpoints or the
gitignored caches above cannot run from the image alone.
GPU users can swap the torch wheel index in the Dockerfile for the
matching CUDA build.

## Generative-AI disclosure

See the "Use of Generative AI Tools" section at the end of the preprint.

## Git hygiene

- `experiments/*.json` (small result files) ARE tracked; the canonical checkpoint
  `experiments/robustness_s16_m05/checkpoint.pt` and its CPU-resident copy
  `checkpoint_cpu.pt` are tracked (force-added exceptions);
  other checkpoints, `.npz`, `.png`, `.onnx` are ignored (regenerable).
