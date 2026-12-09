# ArcEFN research ledger

Living record of claims, commitments, and their verification status.
Updated 2026-12-03. Nothing here is deleted; retracted items are marked RETRACTED with the reason.

## A. Verified results (gated, reproducible)

| # | Claim | Value | Artifact | Gate |
|---|---|---|---|---|
| A1 | ArcFace accuracy (s=16, m=0.5) | 91.84% | arcface_seed_metrics.json | yes |
| A2 | Baselines: RF 92.37 / CosLinear 92.00 / Linear 91.94 | - | tab:clf | yes |
| A3 | Effective dimension ~2 (cum2 1.000, TwoNN 2.17, PR 1.38) | - | dimensionality_results.json, dim_3way_50k.json | yes |
| A4 | Prototype-prototype angle | 43.61 deg | dimensionality_results.json | yes |
| A5 | Purity vs distance, top arm | 0.996 -> 0.615 (n=210915) | prototype_distance_evolution_10bin.json | yes |
| A6 | Purity vs distance, QCD arm | 1.000 -> 0.606 (n=193085) | prototype_distance_evolution_10bin.json | yes |
| A7 | DGLAP alpha with beta>=0 imposed | TP 0.0 / TN -0.8895 / FP -0.2477 / FN -0.5974 | tpfp_dglap.json | yes |
| A8 | Table 4 classifier metrics per bin | acc 1.000->0.610, AUC 0.957->0.642 | ds_metrics_by_bin.json | yes |
| A9 | Frozen backbone control: ParT+ArcFace 0.8664 | - | controls/frozen_part_arcface.json | yes |
| A10 | Composition-fixed ordering (per-event, within TRUE class) | pred_top/true_top mass rho +0.081, tau32 +0.715; pred_qcd/true_qcd mass +0.865, tau32 -0.006 | observable_stratified.json | yes |
| A11 | No discrete clusters | KDE + eigengap + 60-bin density, no empty bin | ordered_vs_grouped.json | yes |

## B. RETRACTED / FALSIFIED claims (with reasons)

| # | Claim | Status | Reason |
|---|---|---|---|
| B1 | Discrete subclasses exist / clustering finds 2 clusters | RETRACTED | assumed existence, then searched for it. Clustering artifact. Removed from paper. |
| B2 | tau32 monotonicity is the learned signature | RETRACTED | 10-bin rho is degenerate (rank-identical to bin index); per-event rho percentile 43.5. Correct reading: mass-decoupling is the signature. |
| B3 | Checkpoint centers do not reproduce preds (98.5% mismatch) | RETRACTED | that was the different frozen-control head; checkpoint centers reproduce preds 100%. |
| B4 | Margin mislabelled in distance_dilute.json | RETRACTED | signed margin matches abstract (+0.48/+0.15/-0.09/-0.72); Table 3 <d> correctly labelled. |
| B5 | No fraction-matched null can be constructed | RETRACTED | 0/1500 came from holding gamma fixed; solving gamma per draw matches 200/200. |
| B6 | Fraction-matched null SUCCEEDS -> selectivity is causal (p<0.005) | RETRACTED | artifact's own flag: degenerate=True, matched gamma median 2.5 deg vs learned 43.61 deg. Null is a collapsed prototype, not a rotated head. Selectivity causal claim UNRESOLVED and unconstructible by gamma solving. |
| B7 | JetNet tops map to neither prototype because of 30-constituent multiplicity | FALSIFIED 2026-12-03 | in-distribution jets mean 48.9 constituents (min 2, max 140); truncating to 30 hardest-pT changes accuracy -0.23 pp and frac_top -0.8 pp, while JetNet top frac_top is 0.109 vs in-distribution true-top 0.943. Multiplicity is NOT the cause. |
| B9 | Table 3 girth is computed over jet constituents | RETRACTED 2026-12-09 | test.h5 record 200 is the truth-level top four-vector (truthE/PX/PY/PZ), nonzero exactly for the 202,086 signal events, not a constituent. Including it put ~half the energy at Delta-R~0 for true tops only and made the arms incomparable. Corrected Top bin 0 0.163 -> 0.253 (cross-check: the paper's OOD in-distribution top girth is 0.250). |
| B8 | CosLinear/Linear DGLAP exponents and R² in the three-head comparison measure prediction status on the 404k set | RETRACTED 2026-12-09 | `head_geometry_params_3way.json` is a spectral-subgroup fit (~50k, keys QCD_Dense/QCD_Dilute/Top_Dense/Top_Dilute, renamed from Core/Edge in 7e781e3); no status-resolved three-head artifact exists. The R²=0.67 was also paired with the wrong fit (Top_Dense 0.667 vs Top_Dilute 0.984). Comparison removed from main.tex. |

## C. Commitment ledger (promised vs delivered)

| # | Promised | Delivered | Status |
|---|---|---|---|
| C1 | Prototype-swap / angular-sweep causality test | causal_null_200, causal_confound, causal_null_fracmatched | delivered, null design degenerate -> claim withdrawn |
| C2 | Failure triage (near-boundary vs far-from-both) | numbers exist | not yet written into paper |
| C3 | Cost table (RF vs ArcFace vs CosLinear vs Linear) | tab:clf | delivered |
| C4 | Konar et al. positioning paragraph | refs.bib entry exists | delivered (l.206) |
| C5 | Purge subclass/clustering/PySR | done, 0 occurrences | delivered |
| C6 | SSOT unification | 265 entries both repos, 0 drift | delivered |
| C7 | CITATION.cff | present | delivered |
| C8 | JetNet cross-generator validation | multiplicity falsified; kinematics + observable map measured | partly delivered, residual open |
| C9 | K>2 retraining | not done | out of scope, stated as future work |
| C10 | Seed sweep | 5 seeds for accuracy; gamma seed sweep (43.45±0.14°) | delivered for accuracy + geometry |

## D. Open defects

| # | Defect | Severity |
|---|---|---|
| D1 | JetNet OOD explanation | FIXED 2026-12-08 - rewritten around measured kinematics + observable map |
| D2 | tau32-as-signature framing | FIXED - mass-first reframe (A10) |
| D3 | selective causal claim unconstructible with 1-parameter null | MEDIUM - stated as a null result in the text, no p-value quoted |
| D4 | p_acc=0.078 non-significant | RESOLVED - reported as no significant advantage |
| D5 | compute_dglap_fit.py legacy loose bounds (alpha>0.5 in 4/16 fits) | LOW - not SSOT source |
| D6 | paper repo default branch still feat/py-input | LOW - web UI only |
| D7 | tab:phys-evol QCD bin 3 n_SD printed 9.8 (double rounding through 9.75) | FIXED 2026-12-09 - exact 9.746789 -> 9.7 |
| D8 | tab:ds-metrics bootstrap CIs matched a stale frozen mirror, not the current producer | FIXED 2026-12-09 - producer rerun reproduced the working artifact; paper + mirror updated (old mirror archived) |
| D9 | tab:subsample carried five prose SE estimates with no stored source | FIXED 2026-12-09 - replaced by qualitative justification or removed |
| D10 | frozen-ParT numbers (1.21M jets, loss 0.9495-0.9497, s/m, 20 epochs) resolved only to an external log | FIXED 2026-12-09 - log pinned in-repo (sha256 in part_control_source.json) and gated |
| D11 | Figure audit (22 figures): stale composites, effective text 3.4-18 pt, non-colorblind palettes, mislabeled axes (frozen controls PC1/PC2), unbounded beta in the by-distance DGLAP fit, row-2 realign claimed but not implemented, girth defined differently in the 3x3 figures and Table 3 | FIXED 2026-12-09 - all 22 audited; girth now constituent-only (see B9); 3x3 rows realigned and de-mixed; see figure commits |

## E. Venue assessment (evidence-based)

| Venue | Verdict | Basis |
|---|---|---|
| GitHub research report | feasible now | A1-A11 gated, 236 SSOT entries green |
| ML4Jets / workshop proceedings | feasible | honest diagnostic + negative controls |
| SciPost Physics Core | 50-60% | mass-first reframe + D1/D2 fixed + fail/pass results reported |
| Main Q1 journal | not currently | no K>2, no genuine cross-generator validation |
