# Defense notes

What to be able to explain, in one sentence each, before submission or an interview.
Paper section and artifact are given so nothing has to be remembered.

## The core argument

1. **The decision rule is the explanation.** A jet is classified by the nearest
   learned prototype on S^63; there is no post-hoc layer. (Sec. 1, Sec. 2.4)
2. **The prototype is a reference direction, not a density peak.** Median angle to
   the chosen prototype is 68-151 deg, so "near" is only relative. (Sec. 3.3,
   `distance_dilute.json`)
3. **The margin is bounded.** On a two-prototype sphere the signed margin cannot
   exceed 2 sin(gamma/2) = 0.743, which is why the four extremes are near-tied.
   (Sec. 3.3, `four_extremes.json`)
4. **The embedding is effectively 2D.** TwoNN 2.21, two PCs 100% for ArcFace; the
   collapse co-varies with the margin, not with normalisation alone (CosLinear
   stays at TwoNN 4.98). (Sec. 3.2, `dim_3way_50k.json`)
5. **Two arms, two observables.** QCD-assigned jets are ordered by mass; Top-assigned
   jets are ordered by tau32 at roughly fixed mass. Bin-level and per-event
   correlations are different statistics. (Sec. 3.4, `prototype_distance_evolution_10bin.json`)

## The QCD checks

6. **Why z_g ~ 1/z.** The gluon splitting kernel has a soft divergence; a top decay
   is isotropic two-body and lacks it. (Sec. 2.1)
7. **The bounded fit.** P ~ A z^alpha (1-z)^beta with alpha in [-2,0], beta >= 0;
   a parameter at a bound is the constraint's edge, not a measurement. (Sec. 3.5,
   `tpfp_dglap.json`, `dglap_tf_bootstrap.json`)
8. **The mass-matched control changed our claim.** Once mass is matched, QCD
   reproduces the shallow FP exponent, so FP is not shown to have a genuine
   top-like splitting function. (`mass_matched_dglap.json`)
9. **Mass dependence.** The score is not mass-decorrelated: efficiency spread 41/57/58 pp
   at 30/50/70% signal efficiency; fixed-mass-slab AUC 0.828-0.890.
   (Sec. 3.6, `mass_decorrelation_operating_points.json`)

## Statistics and controls

10. **Three different intervals.** Binomial half-width (fixed n, unpaired),
    bootstrap (percentile CI), McNemar (paired, same events). The seed spread is
    training variance, not the binomial error.
11. **The causal sweep is a null result.** Accuracy is maximal at the learned
    orientation but the ordering statistics are not unique; the random-direction
    null is not significant. (Sec. 3.7, `causal_*`)
12. **The frozen control cannot isolate the cause.** A frozen CE backbone differs
    from joint training in both backbone state and objective. (App. C)

## What is ours and what is cited

Ours: the prototype-as-coordinate framing, the two-arm analysis, the failure-mode
analysis (mass-driven FP), the control design, the honest nulls, the pipeline.
Cited: EFN, ArcFace, SoftDrop, DGLAP, TwoNN, mass decorrelation, and the
interpretability lineage.

## Limits to state out loud

Single generator (Pythia 8), simulation only, binary task, one ArcFace seed for the
geometry, one prototype per class, selectivity unidentifiable. Say them before the
referee does.
