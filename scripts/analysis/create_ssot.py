"""Regenerate experiments/ssot_paper_numbers.json: derive every expect from
its artifact pointer instead of hand-typing it.

Every entry is {name, artifact, pointer, scale, tol, paper_text}. The value
written into `expect` is READ FROM the artifact, so a wrong `expect` cannot
survive a regeneration. `paper_text` records what the manuscript currently
prints, so verify_ssot.py can report text-vs-artifact disagreement separately.
"""
import json

ENTRIES = [
    # --- headline classifier performance -----------------------------------
    ("arcface_acc_s16_pct", "experiments/arcface_seed_metrics.json",
     "42.accuracy", 100, 0.005, r"91.84\%"),
    ("arcface_acc_s123_pct", "experiments/arcface_seed_metrics.json",
     "123.accuracy", 100, 0.005, None),
    ("arcface_acc_s7_pct", "experiments/arcface_seed_metrics.json",
     "7.accuracy", 100, 0.005, None),
    ("arcface_seed_mean_pct", "DERIVED", "arcface_seed_mean", 100, 0.005, "91.85\\%"),
    ("arcface_seed_std_pct", "DERIVED", "arcface_seed_std", 100, 0.005, None),
    ("cm_TN", "experiments/arcface_seed_metrics.json",
     "42.confusion_matrix.0.0", 1, 0, "181017"),
    ("cm_FP", "experiments/arcface_seed_metrics.json",
     "42.confusion_matrix.0.1", 1, 0, "20897"),
    ("cm_FN", "experiments/arcface_seed_metrics.json",
     "42.confusion_matrix.1.0", 1, 0, "12068"),
    ("cm_TP", "experiments/arcface_seed_metrics.json",
     "42.confusion_matrix.1.1", 1, 0, "190018"),
    # CANONICAL: experiments/final_analysis_results.json @ git HEAD = 404k.
    # An uncommitted 100k rerun (2026-11-21) overwrote it once and reported
    # rej50 115.17 vs 123.65 on the full set; restored from HEAD. The archive
    # copy is the same 404k run, differing only in the bootstrap RNG draw.
    ("bootstrap_ci_lower_pct", "experiments/final_analysis_results.json",
     "bootstrap_ci.arcface_s16_m05.ci_lower", 100, 0.01, r"91.76\%"),
    ("bootstrap_ci_upper_pct", "experiments/final_analysis_results.json",
     "bootstrap_ci.arcface_s16_m05.ci_upper", 100, 0.01, r"91.92\%"),
    # Rejection and AUC recomputed on the full 404k set from logits.npz,
    # which reproduces 0.91840 / 0.97387 / 123.65 of that same run.
    ("rejection_tpr50", "experiments/physics_sr/logits.npz",
     "logitdiff:rej50", 1, 0.5, "124"),
    ("auc_full_model", "experiments/physics_sr/logits.npz",
     "logitdiff:auc", 1, 0.0005, "0.974"),
    # The bracket the paper prints in Table 1 / App. A is the binomial
    # interval, not the bootstrap one. Computed from n and accuracy.
    ("binom_ci_lower_pct", "DERIVED", "binom_lower", 100, 0.005,
     r"91.76\%"),
    ("binom_ci_upper_pct", "DERIVED", "binom_upper", 100, 0.005,
     r"91.92\%"),
    ("binom_halfwidth_pp", "DERIVED", "binom_halfwidth", 1, 0.005, "0.08"),
    # --- baselines / seeds --------------------------------------------------
    ("coslinear_3seed_mean_pct", "experiments/seed_accs.json",
     "mean:baselines_coslinear_seed_42.accuracy,"
     "baselines_coslinear_seed_123.accuracy,"
     "baselines_coslinear_seed_7.accuracy", 100, 0.005, "92.00"),
    ("coslinear_seed_42_pct", "experiments/seed_accs.json",
     "baselines_coslinear_seed_42.accuracy", 100, 0.005, None),
    ("s22_3seed_mean_pct", "experiments/seed_accs.json",
     "mean:robustness_s22_m05.accuracy,robustness_s22_seed_123.accuracy,"
     "robustness_s22_seed_7.accuracy", 100, 0.005, None),
    # --- embedding geometry -------------------------------------------------
    ("pca_pc1_pct", "experiments/dim_3way_full.json",
     "ArcFace.pca_top6.0", 100, 0.05, "83.7"),
    ("pca_pc2_pct", "experiments/dim_3way_full.json",
     "ArcFace.pca_top6.1", 100, 0.05, "16.3"),
    ("twonn_arcface", "experiments/dim_3way_50k.json", "ArcFace.twonn",
     1, 0.005, "2.21"),
    ("pr_arcface", "experiments/dim_3way_full.json", "ArcFace.pr", 1, 0.005,
     "1.38"),
    ("twonn_coslinear", "experiments/dim_3way_50k.json",
     "CosLinear.twonn", 1, 0.005, "4.98"),
    ("pr_coslinear", "experiments/dim_3way_full.json", "CosLinear.pr", 1,
     0.005, "5.59"),
    ("twonn_linear", "experiments/dim_3way_50k.json", "Linear.twonn", 1,
     0.005, "5.19"),
    ("pca_cum2_coslinear_pct", "experiments/dim_3way_full.json",
     "CosLinear.pca_cum2", 100, 0.05, "48.9"),
    ("pca_cum2_linear_pct", "experiments/dim_3way_full.json",
     "Linear.pca_cum2", 100, 0.05, "90.0"),
    # --- DGLAP by T/F status ------------------------------------------------
    ("dglap_tf_TP_alpha", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "TP.dglap.alpha", 1, 0.001, "-0.0000"),
    ("dglap_tf_TN_alpha", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "TN.dglap.alpha", 1, 0.001, "-0.8895"),
    ("dglap_tf_FP_alpha", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "FP.dglap.alpha", 1, 0.001, "-0.2477"),
    ("dglap_tf_FN_alpha", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "FN.dglap.alpha", 1, 0.001, "-0.5974"),
    ("dglap_tf_TP_r2", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "TP.dglap.r2", 1, 0.001, "0.9638"),
    ("dglap_tf_TN_r2", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "TN.dglap.r2", 1, 0.001, "0.9890"),
    ("dglap_tf_FP_r2", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "FP.dglap.r2", 1, 0.001, "0.8966"),
    ("dglap_tf_FN_r2", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "FN.dglap.r2", 1, 0.001, "0.9714"),
    # beta >= 0 bound (fit-family constraint).
    ("dglap_tf_TP_beta", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "TP.dglap.beta", 1, 0.001, "2.4215"),
    ("dglap_tf_TN_beta", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "TN.dglap.beta", 1, 0.001, "0.0000"),
    ("dglap_tf_FP_beta", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "FP.dglap.beta", 1, 0.001, "0.3938"),
    ("dglap_tf_FN_beta", "experiments/robustness_s16_m05/tpfp_dglap.json",
     "FN.dglap.beta", 1, 0.001, "0.1632"),
    # --- prototype-distance evolution (10 bins, per true class) -------------
    ("proto_evol_top_n",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.n_total", 1, 0, "210{,}915"),
    ("proto_evol_top_purity",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.purity", 1, 0.001, "90.09\\%"),
    ("proto_evol_top_dist_mean",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.dist_own_mean", 1, 0.001, "2.0906"),
    ("proto_evol_top_tau32_rho",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.spearman_across_bins.tau32", 1, 0.001, "+1.00"),
    ("proto_evol_top_mass_first",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.bins.0.mass", 1, 0.05, "171.7"),
    ("proto_evol_top_mass_last",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.bins.9.mass", 1, 0.05, "175.0"),
    ("proto_evol_top_purity_first",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.bins.0.frac_correct", 1, 0.001, "0.996"),
    ("proto_evol_top_purity_last",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.bins.9.frac_correct", 1, 0.001, "0.615"),
    ("proto_evol_qcd_n",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.n_total", 1, 0, "193{,}085"),
    ("proto_evol_qcd_purity",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.purity", 1, 0.001, "93.75\\%"),
    ("proto_evol_qcd_dist_mean",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.dist_own_mean", 1, 0.001, "1.5570"),
    ("proto_evol_qcd_mass_rho",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.spearman_across_bins.mass", 1, 0.005, "+0.88"),
    ("proto_evol_qcd_thetag_rho",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.spearman_across_bins.theta_g", 1, 0.001, "+0.83"),
    ("proto_evol_qcd_nconst_rho",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.spearman_across_bins.n_const", 1, 0.01, "+0.96"),
    ("proto_evol_qcd_mass_first",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.bins.0.mass", 1, 0.05, "57.0"),
    ("proto_evol_qcd_mass_last",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.bins.9.mass", 1, 0.05, "165.7"),
    ("proto_evol_qcd_purity_first",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.bins.0.frac_correct", 1, 0.001, "1.000"),
    ("proto_evol_qcd_purity_last",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.bins.9.frac_correct", 1, 0.001, "0.606"),
    ("proto_evol_top_mass_rho",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.spearman_across_bins.mass", 1, 0.005, "+0.78"),
    ("proto_evol_top_nconst_rho",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.spearman_across_bins.n_const", 1, 0.001, None),
    ("proto_evol_top_dist_std",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.top.dist_own_std", 1, 0.001, None),
    ("proto_evol_qcd_tau32_rho",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.spearman_across_bins.tau32", 1, 0.001, None),
    ("proto_evol_qcd_dist_std",
     "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
     "classes.qcd.dist_own_std", 1, 0.001, None),
    # --- symbolic regression -------------------------------------------------
    ("norm_raw_mean_auc", "experiments/physics_sr/norm_summary.json",
     "mean:cells.norm_raw_s42.auc,cells.norm_raw_s123.auc,"
     "cells.norm_raw_s7.auc", 1, 0.0005, None),
    ("norm_z_mean_auc", "experiments/physics_sr/norm_summary.json",
     "mean:cells.norm_z_s42.auc,cells.norm_z_s123.auc,cells.norm_z_s7.auc",
     1, 0.0005, None),
    ("norm_mm_mean_auc", "experiments/physics_sr/norm_summary.json",
     "mean:cells.norm_mm_s42.auc,cells.norm_mm_s123.auc,"
     "cells.norm_mm_s7.auc", 1, 0.0005, None),
    ("norm_robust_mean_auc", "experiments/physics_sr/norm_summary.json",
     "mean:cells.norm_robust_s42.auc,cells.norm_robust_s123.auc,"
     "cells.norm_robust_s7.auc", 1, 0.0005, None),
    ("norm_sigma_mean_auc", "experiments/physics_sr/norm_summary.json",
     "mean:cells.norm_sigma_s42.auc,cells.norm_sigma_s123.auc,"
     "cells.norm_sigma_s7.auc", 1, 0.0005, None),
    # --- tab:symbolic, one row per complexity ------------------------------
    # Source is symbolic_eval.json, which re-scores every equation of the
    # 404k fit (itself archived in the old repo as fit_full.json).
    # corr(equation, neural logit) quoted in the distillation paragraph.

    # --- compact-form weighting ratio (Eq. eq:symbolic-compact) -------------

    # --- tab:clf baselines (rej50 computed from paired_scores_cache.npz) ----
    ("linear_acc_3seed_mean_pct", "DERIVED", "linear_3seed_mean", 1, 0.005,
     "91.94"),
    ("linear_rej50", "experiments/paired_scores_cache.npz",
     "scores_linear_seed42:rej50", 1, 0.5, "122"),
    ("linear_auc", "experiments/paired_scores_cache.npz",
     "scores_linear_seed42:auc", 1, 0.0005, "0.974"),
    ("coslinear_rej50", "experiments/paired_scores_cache.npz",
     "scores_coslinear_seed42:rej50", 1, 0.5, "132"),
    ("coslinear_auc", "experiments/paired_scores_cache.npz",
     "scores_coslinear_seed42:auc", 1, 0.0005, "0.975"),
    # --- physics paragraphs (50k mass-decoupled subset) ---------------------
    ("qcd_frac_at_mass_gt160_pct", "DERIVED", "qcd_frac_mass160", 100, 0.05,
     "7.6"),
    ("auc_mass_window_140_170", "experiments/mass_window_full.json",
     "windows.0.model_auc", 1, 0.005, "0.89"),
    ("auc_massonly_window_140_170", "experiments/mass_window_full.json",
     "windows.0.mass_only_auc", 1, 0.005, "0.69"),
    ("auc_mass_window_150_200", "experiments/mass_window_full.json",
     "windows.1.model_auc", 1, 0.005, "0.88"),
    ("auc_massonly_window_150_200", "experiments/mass_window_full.json",
     "windows.1.mass_only_auc", 1, 0.005, "0.56"),
    ("acc_mass_window_150_200_pct", "experiments/mass_window_full.json",
     "windows.1.model_acc", 100, 0.05, "90.4"),
    ("majority_acc_window_150_200_pct", "experiments/mass_window_full.json",
     "windows.1.majority_acc", 100, 0.05, "89.1"),
    # --- injection scan (prototypes are fixed points) ----------------------
    ("inject_margin_top", "experiments/injection_scan_results.json",
     "inject:margin_top", 1, 0.005, "0.416"),
    ("inject_margin_qcd", "experiments/injection_scan_results.json",
     "inject:margin_qcd", 1, 0.005, "-0.520"),
    ("inject_calib_err", "experiments/injection_scan_results.json",
     "inject:calib", 1, 0.005, "0.042"),
    # --- embedding geometry extras -----------------------------------------
    ("proto_angle_deg", "experiments/dimensionality_results.json",
     "class_center_angular_distance_deg", 1, 0.05, "43.6"),
    ("conformal_coverage_pct", "experiments/archive/conformal_results.json",
     "arcface_s16_m05.empirical_coverage", 100, 0.05, "90.1"),
    ("eda_mean_mass_train", "experiments/eda/eda_stats.json",
     "dataset_stats.0.mean_mass", 1, 0.05, "135.7"),
    ("eda_mean_mass_val", "experiments/eda/eda_stats.json",
     "dataset_stats.1.mean_mass", 1, 0.05, "135.8"),
    ("eda_mean_ncons_train", "experiments/eda/eda_stats.json",
     "dataset_stats.0.mean_constituents", 1, 0.05, "49.0"),
    # --- tab:robustness (Table 9) -------------------------------------------
    ("robust_rescale_acc_min_pct",
     "experiments/robustness_tests_results.json",
     "min:pt_rescaling.accuracies.0,pt_rescaling.accuracies.1,"
     "pt_rescaling.accuracies.2,pt_rescaling.accuracies.3,"
     "pt_rescaling.accuracies.4", 100, 0.005, r"91.84\%"),
    ("robust_rescale_acc_max_pct",
     "experiments/robustness_tests_results.json",
     "max:pt_rescaling.accuracies.0,pt_rescaling.accuracies.1,"
     "pt_rescaling.accuracies.2,pt_rescaling.accuracies.3,"
     "pt_rescaling.accuracies.4", 100, 0.005, None),
    ("robust_rotate_acc_min_pct",
     "experiments/robustness_tests_results.json",
     "min:jet_rotation.accuracies.0,jet_rotation.accuracies.1,"
     "jet_rotation.accuracies.2,jet_rotation.accuracies.3,"
     "jet_rotation.accuracies.4", 100, 0.005, r"91.84\%"),
    ("robust_rotate_acc_max_pct",
     "experiments/robustness_tests_results.json",
     "max:jet_rotation.accuracies.0,jet_rotation.accuracies.1,"
     "jet_rotation.accuracies.2,jet_rotation.accuracies.3,"
     "jet_rotation.accuracies.4", 100, 0.005, None),
    ("robust_dropout20_acc_pct",
     "experiments/robustness_tests_results.json",
     "constituent_dropout.accuracies.2", 100, 0.05, r"89.0\%"),
    ("adversarial_fgsm_drop_pct", "experiments/adversarial_results.json",
     "fgsm_drop", 100, 0.005, r"0.72\%"),
    ("adversarial_pgd_drop_pct", "experiments/adversarial_results.json",
     "pgd_drop", 100, 0.01, r"0.74\%"),
    # --- tab:frozen-controls (appendix) -------------------------------------
    ("frozen_part_arcface_acc",
     "experiments/controls/frozen_part_arcface.json",
     "accuracy", 1, 0.001, "0.8664"),
    ("frozen_part_arcface_pca_cum2",
     "experiments/controls/frozen_part_arcface.json",
     "pca_cum2", 1, 0.005, "0.8337"),
    ("part_control_n_train",
     "experiments/robustness_s16_m05/part_control_source.json",
     "n_train_jets", 1e-6, 0.005, "1.21"),
    ("part_control_loss_epoch4",
     "experiments/robustness_s16_m05/part_control_source.json",
     "loss_epoch4", 1, 0.00005, "0.9495"),
    ("part_control_loss_epoch20",
     "experiments/robustness_s16_m05/part_control_source.json",
     "loss_epoch20", 1, 0.00005, "0.9497"),
    ("frozen_efn_ce_acc",
     "experiments/robustness_s16_m05/frozen_efn_ce_arcface_disjoint.json",
     "accuracy", 1, 0.0005, "0.9185"),
    ("frozen_efn_ce_pca",
     "experiments/robustness_s16_m05/frozen_efn_ce_arcface_disjoint.json",
     "pca_cum2", 1, 0.0005, "0.9005"),
    ("hw_tau32_top_pythia_rho",
     "experiments/robustness_s16_m05/herwig_tau32_ordering.json",
     "pythia.top.rho_event", 1, 0.005, "+0.72"),
    ("hw_tau32_top_herwig_rho",
     "experiments/robustness_s16_m05/herwig_tau32_ordering.json",
     "herwig.top.rho_event", 1, 0.005, "+0.72"),
    ("hw_tau32_qcd_pythia_rho",
     "experiments/robustness_s16_m05/herwig_tau32_ordering.json",
     "pythia.qcd.rho_event", 1, 0.005, "-0.25"),
    ("hw_tau32_qcd_herwig_rho",
     "experiments/robustness_s16_m05/herwig_tau32_ordering.json",
     "herwig.qcd.rho_event", 1, 0.005, "-0.24"),
    # --- tab:ds-metrics (10 model-view distance bins) -----------------------
    ("ds_acc_bin0", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.0.accuracy", 1, 0.0005, None),
    ("ds_acc_bin1", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.1.accuracy", 1, 0.0005, None),
    ("ds_acc_bin2", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.2.accuracy", 1, 0.0005, None),
    ("ds_acc_bin3", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.3.accuracy", 1, 0.0005, None),
    ("ds_acc_bin4", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.4.accuracy", 1, 0.0005, None),
    ("ds_acc_bin5", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.5.accuracy", 1, 0.0005, None),
    ("ds_acc_bin6", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.6.accuracy", 1, 0.0005, None),
    ("ds_acc_bin7", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.7.accuracy", 1, 0.0005, None),
    ("ds_acc_bin8", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.8.accuracy", 1, 0.0005, None),
    ("ds_acc_bin9", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.9.accuracy", 1, 0.0005, None),
    ("ds_auc_bin0", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.0.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin1", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.1.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin2", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.2.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin3", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.3.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin4", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.4.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin5", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.5.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin6", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.6.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin7", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.7.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin8", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.8.roc_auc", 1, 0.0005, None),
    ("ds_auc_bin9", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.9.roc_auc", 1, 0.0005, None),
    ("ds_precision_bin0", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.0.precision", 1, 0.0005, None),
    ("ds_recall_bin0", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.0.recall", 1, 0.0005, None),
    ("ds_f1_bin0", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.0.f1", 1, 0.0005, None),
    ("ds_mcc_bin0", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.0.mcc", 1, 0.0005, None),
    ("ds_precision_bin9", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.9.precision", 1, 0.0005, None),
    ("ds_recall_bin9", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.9.recall", 1, 0.0005, None),
    ("ds_f1_bin9", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.9.f1", 1, 0.0005, None),
    ("ds_mcc_bin9", "experiments/robustness_s16_m05/ds_metrics_by_bin.json", "bins.9.mcc", 1, 0.0005, None),
    # --- composition-fixed per-event ordering (stratified by TRUE label) ----
    # Bin-level rho is degenerate (frac_correct rank-identical to bin index); these
    # per-event, within-stratum values are the sound form of the ordering claim.
    ("stratif_pred_top_true_top_n",
     "experiments/robustness_s16_m05/observable_stratified.json",
     "arms.pred_top.strata.true_top.n", 1, 0.5, None),
    ("stratif_pred_top_true_top_mass_rho",
     "experiments/robustness_s16_m05/observable_stratified.json",
     "arms.pred_top.strata.true_top.rho.Mass", 1, 0.0015, None),
    ("stratif_pred_top_true_top_tau32_rho",
     "experiments/robustness_s16_m05/observable_stratified.json",
     "arms.pred_top.strata.true_top.rho.tau32", 1, 0.0015, None),
    ("stratif_pred_qcd_true_qcd_n",
     "experiments/robustness_s16_m05/observable_stratified.json",
     "arms.pred_qcd.strata.true_qcd.n", 1, 0.5, None),
    ("stratif_pred_qcd_true_qcd_mass_rho",
     "experiments/robustness_s16_m05/observable_stratified.json",
     "arms.pred_qcd.strata.true_qcd.rho.Mass", 1, 0.0015, None),
    ("stratif_pred_qcd_true_qcd_tau32_rho",
     "experiments/robustness_s16_m05/observable_stratified.json",
     "arms.pred_qcd.strata.true_qcd.rho.tau32", 1, 0.0015, None),
    # --- fair-null causal test (gamma solved per draw to match fracTop) ------
    ("causal_null_n_matched",
     "experiments/robustness_s16_m05/causal_null_fracmatched.json",
     "n_null", 1, 0.5, None),
    ("causal_null_null_acc_mean",
     "experiments/robustness_s16_m05/causal_null_fracmatched.json",
     "null.acc_mean", 1, 0.0005, None),
    ("causal_null_p_acc",
     "experiments/robustness_s16_m05/causal_null_fracmatched.json",
     "p_acc", 1, 0.0005, None),
    ("causal_null_p_abs_rt",
     "experiments/robustness_s16_m05/causal_null_fracmatched.json",
     "p_abs_rt", 1, 0.0005, None),
    ("causal_null_p_sel",
     "experiments/robustness_s16_m05/causal_null_fracmatched.json",
     "p_sel", 1, 0.0005, None),
    # --- P6 risk-coverage: is the coordinate a usable uncertainty score? ------
    ("rc_auc_distance", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.distance.rc_auc", 1, 0.0005, None),
    ("rc_auc_margin", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.margin.rc_auc", 1, 0.0005, None),
    ("rc_auc_massonly", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.massonly.rc_auc", 1, 0.0005, None),
    ("rc_auc_random", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.random.rc_auc", 1, 0.0005, None),
    ("rc_err_distance_20", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.distance.risk.cov20.error_rate", 1, 0.0005, None),
    ("rc_err_distance_50", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.distance.risk.cov50.error_rate", 1, 0.0005, None),
    ("rc_err_distance_80", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.distance.risk.cov80.error_rate", 1, 0.0005, None),
    ("rc_err_distance_90", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.distance.risk.cov90.error_rate", 1, 0.0005, None),
    ("rc_err_massonly_50", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.massonly.risk.cov50.error_rate", 1, 0.0005, None),
    ("rc_capture_distance", "experiments/robustness_s16_m05/risk_coverage.json",
     "scores.distance.err_capture_lowconf20", 1, 0.0005, None),
    # --- prototype-swap / angular-sweep causality test ----------------------
    # Rotating the Top prototype in the (w_QCD, w_Top) plane at fixed gamma:
    # accuracy is maximal at the learned orientation (dphi=0) and the mass
    # ordering flips sign between the two extremes.
    ("causal_sweep_gamma_deg",
     "experiments/robustness_s16_m05/causal_test_explore.json",
     "gamma_deg", 1, 0.005, None),
    ("causal_sweep_base_acc",
     "experiments/robustness_s16_m05/causal_test_explore.json",
     "baseline.acc", 1, 0.0005, None),
    ("causal_sweep_acc_minus90",
     "experiments/robustness_s16_m05/causal_test_explore.json",
     "sweep.0.acc", 1, 0.0005, None),
    ("causal_sweep_rho_mass_minus90",
     "experiments/robustness_s16_m05/causal_test_explore.json",
     "sweep.0.rho_mass", 1, 0.0015, None),
    ("causal_sweep_rho_tau32_minus90",
     "experiments/robustness_s16_m05/causal_test_explore.json",
     "sweep.0.rho_tau32", 1, 0.0015, None),
    ("causal_sweep_acc_plus90",
     "experiments/robustness_s16_m05/causal_test_explore.json",
     "sweep.10.acc", 1, 0.0005, None),
    ("causal_sweep_rho_mass_plus90",
     "experiments/robustness_s16_m05/causal_test_explore.json",
     "sweep.10.rho_mass", 1, 0.0015, None),
    ("causal_sweep_rho_tau32_plus90",
     "experiments/robustness_s16_m05/causal_test_explore.json",
     "sweep.10.rho_tau32", 1, 0.0015, None),
    # --- 2-parameter fair null: RECORDS THE FALSIFICATION --------------------
    # Matched fracTop makes accuracy and selectivity non-significant. These
    # entries exist so the retracted claim cannot be reintroduced silently.
    ("causal_null2_n_matched",
     "experiments/robustness_s16_m05/causal_null_2param.json",
     "n_matched", 1, 0.5, None),
    ("causal_null2_p_acc",
     "experiments/robustness_s16_m05/causal_null_2param.json",
     "p_acc", 1, 0.0005, None),
    ("causal_null2_p_abs_rt",
     "experiments/robustness_s16_m05/causal_null_2param.json",
     "p_abs_rt", 1, 0.0005, None),
    ("causal_null2_p_sel",
     "experiments/robustness_s16_m05/causal_null_2param.json",
     "p_sel", 1, 0.0005, None),
    # --- gamma stability across ArcFace seeds ---------------------------------
    # Supports 'the axis held fixed by the sweep is a data property, not one run'.
    ("gamma_seed_mean_deg", "DERIVED", "gamma3:mean_deg", 1, 0.005, None),
    ("gamma_seed_std_deg", "DERIVED", "gamma3:std_deg", 1, 0.005, None),
    ("gamma_seed_min_deg", "DERIVED", "gamma3:min_deg", 1, 0.005, None),
    ("gamma_seed_max_deg", "DERIVED", "gamma3:max_deg", 1, 0.005, None),
    ("ood_train_pt_median", "experiments/robustness_s16_m05/ood_kinematics.json", "training.all.jet_pt.median", 1, 0.5, "593.6"),
    ("ood_jetnet_top_pt", "experiments/robustness_s16_m05/ood_kinematics.json", "links.A_boost_confirmed.jetnet_top_pt_median_GeV", 1, 0.5, "991"),
    ("ood_pt_ratio", "experiments/robustness_s16_m05/ood_kinematics.json", "links.A_boost_confirmed.pt_ratio_jetnet_over_training", 1, 0.005, "1.67"),
    ("ood_girth_in_dist", "experiments/robustness_s16_m05/ood_kinematics.json", "links.B_angle_shrinks_as_predicted.girth_in_distribution_top", 1, 0.0005, "0.250"),
    ("ood_girth_jetnet", "experiments/robustness_s16_m05/ood_kinematics.json", "links.B_angle_shrinks_as_predicted.girth_jetnet_top", 1, 0.0005, "0.125"),
    ("ood_girth_ratio", "experiments/robustness_s16_m05/ood_kinematics.json", "links.B_angle_shrinks_as_predicted.girth_ratio_observed", 1, 0.005, "0.50"),
    ("ood_subjet_dr_in_dist", "experiments/robustness_s16_m05/ood_kinematics.json", "links.B_angle_shrinks_as_predicted.subjet_dr_in_distribution_top", 1, 0.002, "0.505"),
    ("ood_subjet_dr_jetnet", "experiments/robustness_s16_m05/ood_kinematics.json", "links.B_angle_shrinks_as_predicted.subjet_dr_jetnet_top", 1, 0.0005, "0.271"),
    ("ood_subjet_dr_ratio", "experiments/robustness_s16_m05/ood_kinematics.json", "links.B_angle_shrinks_as_predicted.subjet_dr_ratio_observed", 1, 0.005, "0.54"),
    ("ood_trunc_delta", "experiments/robustness_s16_m05/ood_kinematics.json", "links.C_truncation_insufficient.delta_frac_top_from_truncation", 1, 0.03, "0.011"),
    ("ood_trunc_shortfall", "experiments/robustness_s16_m05/ood_kinematics.json", "links.C_truncation_insufficient.shortfall_factor", 1, 0.5, "79"),
    ("ood_jetnet_top_mass", "experiments/robustness_s16_m05/ood_kinematics.json", "links.D_jetnet_top_is_toplike.jetnet_top_mass_median_GeV", 1, 0.5, "131"),
    ("ood_jetnet_top_mass_file", "experiments/robustness_s16_m05/ood_kinematics.json", "links.D_jetnet_top_is_toplike.jetnet_top_mass_file_median_GeV", 1, 0.5, "159"),
    ("ood_in_dist_top_mass", "experiments/robustness_s16_m05/ood_kinematics.json", "links.D_jetnet_top_is_toplike.in_distribution_top_mass_median_GeV", 1, 0.5, "173.8"),
    ("ood_in_dist_top_mass_30", "experiments/robustness_s16_m05/ood_kinematics.json", "links.D_jetnet_top_is_toplike.in_distribution_top_mass_median_30const_GeV", 1, 0.5, "158.0"),
    ("ood_jetnet_const_pt", "experiments/robustness_s16_m05/ood_kinematics.json", "links.D_jetnet_top_is_toplike.jetnet_top_const_pt_mean_GeV", 1, 0.5, "908"),
    ("ood_in_dist_const_pt", "experiments/robustness_s16_m05/ood_kinematics.json", "links.D_jetnet_top_is_toplike.in_distribution_top_const_pt_mean_GeV", 1, 0.5, "605"),
    ("embnorm_linear_mean", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.linear.norm_mean", 1, 0.006, "4.06"),
    ("embnorm_linear_disp", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.linear.frac_of_max_norm", 1, 0.0006, "0.588"),
    ("embnorm_linear_corr", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.linear.corr_norm_confidence", 1, 0.0006, "+0.714"),
    ("embnorm_linear_acc", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.linear.accuracy", 1, 0.0006, "0.9168"),
    ("embnorm_coslinear_mean", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.coslinear.norm_mean", 1, 0.006, "6.42"),
    ("embnorm_coslinear_disp", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.coslinear.frac_of_max_norm", 1, 0.0006, "0.600"),
    ("embnorm_coslinear_corr", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.coslinear.corr_norm_confidence", 1, 0.0006, "-0.285"),
    ("embnorm_coslinear_acc", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.coslinear.accuracy", 1, 0.0006, "0.9171"),
    ("embnorm_arcface_mean", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.arcface.norm_mean", 1, 0.006, "8.91"),
    ("embnorm_arcface_disp", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.arcface.frac_of_max_norm", 1, 0.0006, "0.550"),
    ("embnorm_arcface_corr", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.arcface.corr_norm_confidence", 1, 0.0006, "-0.180"),
    ("embnorm_arcface_acc", "experiments/robustness_s16_m05/embedding_norm_by_backbone.json", "backbones.arcface.accuracy", 1, 0.0006, "0.9162"),
    ("oodmap_r2_gbm", "experiments/robustness_s16_m05/ood_mechanism.json", "in_dist_fit.r2_gbm_holdout", 1, 0.002, "0.957"),
    ("oodmap_r2_mass_only", "experiments/robustness_s16_m05/ood_mechanism.json", "in_dist_fit.r2_mass_only_isotonic", 1, 0.002, "0.855"),
    ("oodmap_rho_gluon", "experiments/robustness_s16_m05/ood_mechanism.json", "per_jet_agreement.gluon.spearman_predicted_vs_measured", 1, 0.02, "+0.54"),
    ("oodmap_rho_quark", "experiments/robustness_s16_m05/ood_mechanism.json", "per_jet_agreement.light_quark.spearman_predicted_vs_measured", 1, 0.02, "0.53"),
    ("oodmap_rho_w", "experiments/robustness_s16_m05/ood_mechanism.json", "per_jet_agreement.W_boson.spearman_predicted_vs_measured", 1, 0.02, "0.39"),
    ("oodmap_rho_z", "experiments/robustness_s16_m05/ood_mechanism.json", "per_jet_agreement.Z_boson.spearman_predicted_vs_measured", 1, 0.02, "0.19"),
    ("oodmap_rho_top", "experiments/robustness_s16_m05/ood_mechanism.json", "per_jet_agreement.top.spearman_predicted_vs_measured", 1, 0.02, "+0.81"),
    ("oodmap_rho_margin", "experiments/robustness_s16_m05/ood_mechanism.json", "ordering_agreement.spearman_predicted_vs_measured_margin", 1, 0.02, "0.70"),
    ("oodmap_rho_frac_top", "experiments/robustness_s16_m05/ood_mechanism.json", "ordering_agreement.spearman_predicted_vs_measured_frac_top", 1, 0.02, "1.0"),
    ("oodmap_p_frac_top", "DERIVED", "permp:0.9", 1, 0.005, None),
    ("oodmap_w_mass_lo", "experiments/robustness_s16_m05/ood_mechanism.json", "ood_observables.W_boson.Mass.p16", 1, 0.5, "68"),
    ("oodmap_z_mass_hi", "experiments/robustness_s16_m05/ood_mechanism.json", "ood_observables.Z_boson.Mass.p84", 1, 0.5, "91"),
    ("oodmap_mm_gluon", "experiments/robustness_s16_m05/ood_mechanism.json", "mass_matched_control.classes.gluon.measured_margin", 1, 0.003, "-0.719"),
    ("oodmap_mm_w", "experiments/robustness_s16_m05/ood_mechanism.json", "mass_matched_control.classes.W_boson.measured_margin", 1, 0.003, "-0.704"),
    ("oodmap_top_pred_margin", "experiments/robustness_s16_m05/ood_mechanism.json", "predicted_vs_measured.top.predicted_margin", 1, 0.006, "-0.022"),
    ("oodmap_top_meas_margin", "experiments/robustness_s16_m05/ood_mechanism.json", "predicted_vs_measured.top.measured_margin", 1, 0.006, "-0.42"),
    ("oodmap_top_meas_fractop", "experiments/robustness_s16_m05/ood_mechanism.json", "predicted_vs_measured.top.measured_frac_top", 1, 0.004, "0.11"),
    ("oodmap_top_pred_fractop", "experiments/robustness_s16_m05/ood_mechanism.json", "predicted_vs_measured.top.predicted_frac_top", 1, 0.006, "0.51"),
    ("oodmap_gluon_massonly_fractop", "experiments/robustness_s16_m05/ood_mechanism.json", "predicted_vs_measured.gluon.mass_only_predicted_frac_top", 1, 0.002, "0.068"),
    ("oodmap_gluon_meas_fractop", "experiments/robustness_s16_m05/ood_mechanism.json", "predicted_vs_measured.gluon.measured_frac_top", 1, 0.001, "0.0056"),
    ("oodmap_gluon_mass_hi", "experiments/robustness_s16_m05/ood_mechanism.json", "ood_observables.gluon.Mass.p84", 1, 0.5, "105"),
    # --- mass decorrelation (paper: 'separate substructure from mass') ------
    # [160,190) spans two artifact bins, so the printed 62% is their max.
    ("massdec_sig_eff_global_pct",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "decorrelation.global_signal_eff_at_s50", 100, 0.05, r"50\%"),
    ("massdec_sig_eff_100_140_pct",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "decorrelation.signal_eff.0", 100, 0.05, r"11\%"),
    ("massdec_sig_eff_160_190_max_pct",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "max:decorrelation.signal_eff.2,decorrelation.signal_eff.3",
     100, 0.05, r"62\%"),
    ("massdec_spread_pp",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "decorrelation.spread_pp", 1, 0.5, "57"),
    ("massdec_spread30_pp",
     "experiments/robustness_s16_m05/mass_decorrelation_operating_points.json",
     "operating_points.0.spread_pp", 1, 0.5, r"41$ pp at $30\%$"),
    ("massdec_spread70_pp",
     "experiments/robustness_s16_m05/mass_decorrelation_operating_points.json",
     "operating_points.2.spread_pp", 1, 0.5, r"58$ pp at $70\%$"),
    ("massdec_slab172_auc_s",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "narrow_slab.auc_s", 1, 0.001, "0.887"),
    ("massdec_slab172_n_top",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "narrow_slab.n_top", 1, 0, "26{,}508"),
    ("massdec_slab172_n_qcd",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "narrow_slab.n_qcd", 1, 0, "1{,}889"),
    ("massdec_slab5gev_auc_min",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "mass_dependence_shape.slab_auc_s_min", 1, 0.001, "0.828"),
    ("massdec_slab5gev_auc_max",
     "experiments/seed_replication_physics.json",
     "max:models.arcface_seed42.slab_auc_max,"
     "models.arcface_seed7.slab_auc_max,"
     "models.arcface_seed123.slab_auc_max", 1, 0.001, "0.891"),
    ("massdec_slab5gev_auc_median",
     "experiments/robustness_s16_m05/mass_decorrelation.json",
     "mass_dependence_shape.slab_auc_s_median", 1, 0.001, "0.858"),
    ('sph_off_plane_mean', 'experiments/robustness_s16_m05/status_hypersphere_3d.json', 'off_plane_abs_mean', 1, 5e-05, '0.0029'),
    ('sph_off_plane_max', 'experiments/robustness_s16_m05/status_hypersphere_3d.json', 'off_plane_abs_max', 1, 0.0005, '0.0187'),
    ('sph_boundary_deg', 'experiments/robustness_s16_m05/status_hypersphere_3d.json', 'boundary_phi_deg', 1, 0.5, '-158'),
    ('sph_fp_phi_median', 'experiments/robustness_s16_m05/status_hypersphere_3d.json', 'phi_median_deg.FP', 1, 0.5, '-147'),
    ('sph_fn_phi_median', 'experiments/robustness_s16_m05/status_hypersphere_3d.json', 'phi_median_deg.FN', 1, 0.5, '-163'),
    ('dens_n_bins', 'experiments/ordered_vs_grouped.json', 'density.n_bins', 1, 0, None),
    ('dens_n_empty', 'experiments/ordered_vs_grouped.json', 'density.n_empty', 1, 0, None),
    ('dens_min_count', 'experiments/ordered_vs_grouped.json', 'density.min_count', 1, 0.5, None),
    ('lap_lambda2', 'experiments/robustness_s16_m05/laplacian_eigenmaps.json', 'n_components_4.eigenvalues.1', 1, 0.0005, '0.449'),
    ('lap_lambda3', 'experiments/robustness_s16_m05/laplacian_eigenmaps.json', 'n_components_4.eigenvalues.2', 1, 0.0005, '0.919'),
    ('lap_first_gap', 'experiments/robustness_s16_m05/laplacian_eigenmaps.json', 'n_components_4.first_gap', 1, 0.0005, '0.449'),
    ("gamma_seed_n", "DERIVED", "gamma3:n_seeds", 1, 0.5, None),
    # --- why symbolic distillation has no unique form ------------------------
    # Supports 'the data constrain the ordering, not a functional form'.
    ("pysr_ident_top_r2", "experiments/robustness_s16_m05/pysr_identifiability.json",
     "arms.top.r2", 1, 1e-9, None),
    ("pysr_ident_top_degree", "experiments/robustness_s16_m05/pysr_identifiability.json",
     "arms.top.degree", 1, 0.5, None),
    ("pysr_ident_top_slope", "experiments/robustness_s16_m05/pysr_identifiability.json",
     "arms.top.slope_family.mean_slope", 1, 1e-6, None),
    ("pysr_ident_qcd_r2", "experiments/robustness_s16_m05/pysr_identifiability.json",
     "arms.qcd.r2", 1, 1e-9, None),
    ("pysr_ident_qcd_slope", "experiments/robustness_s16_m05/pysr_identifiability.json",
     "arms.qcd.slope_family.mean_slope", 1, 1e-6, None),
    # --- why the model errs: mass-like but not substructure-like --------------
    # Supports the 'what the errors actually are' paragraph in Sec. dist.
    ("wq_quad_mass1_sub0_n", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "quadrants.mass_like_1_substructure_like_0.n", 1, 0.5, None),
    ("wq_quad_mass1_sub0_errfrac", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "quadrants.mass_like_1_substructure_like_0.frac_of_all_errors", 1, 1e-4, None),
    ("wq_quad_mass1_sub0_testfrac", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "quadrants.mass_like_1_substructure_like_0.frac_of_test", 1, 1e-4, None),
    ("wq_quad_mass1_sub0_predtop", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "quadrants.mass_like_1_substructure_like_0.pred_top_frac", 1, 1e-4, None),
    ("wq_quad_mass1_sub0_truetop", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "quadrants.mass_like_1_substructure_like_0.true_top_frac", 1, 1e-4, None),
    ("wq_fp_mass_median", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "groups.FP.mass.median", 1, 0.005, None),
    ("wq_tp_mass_median", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "groups.TP.mass.median", 1, 0.005, None),
    ("wq_fp_tau32_median", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "groups.FP.tau32.median", 1, 0.0005, None),
    ("wq_tp_tau32_median", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "groups.TP.tau32.median", 1, 0.0005, None),
    ("wq_fn_mass_median", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "groups.FN.mass.median", 1, 0.005, None),
    ("wq_fn_tau32_median", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "groups.FN.tau32.median", 1, 0.0005, None),
    ("wq_fp_frac_near_boundary", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "continuity.FP.frac_abs_s_lt_0p10", 1, 1e-4, None),
    ("wq_fp_frac_within_quarter", "experiments/robustness_s16_m05/wrong_quadrants.json",
     "continuity.FP.frac_abs_s_lt_0p25", 1, 1e-4, None),
    # --- four extremes (most/least Top/QCD by signed margin); |margin| saturates.
    ("fe_most_top_mass", "experiments/robustness_s16_m05/four_extremes.json",
     "extremes.most_top.mass", 1, 0.05, None),
    ("fe_most_top_tau32", "experiments/robustness_s16_m05/four_extremes.json",
     "extremes.most_top.tau32", 1, 0.0005, None),
    ("fe_least_qcd_mass", "experiments/robustness_s16_m05/four_extremes.json",
     "extremes.least_qcd.mass", 1, 0.05, None),
    ("fe_least_qcd_tau32", "experiments/robustness_s16_m05/four_extremes.json",
     "extremes.least_qcd.tau32", 1, 0.0005, None),
    ("fe_least_top_mass", "experiments/robustness_s16_m05/four_extremes.json",
     "extremes.least_top.mass", 1, 0.05, None),
    ("fe_most_qcd_mass", "experiments/robustness_s16_m05/four_extremes.json",
     "extremes.most_qcd.mass", 1, 0.05, None),
    ("fe_margin_ceiling", "experiments/robustness_s16_m05/four_extremes.json",
     "margin_ceiling", 1, 1e-6, None),
    ("fe_max_abs_dev_from_ceiling", "experiments/robustness_s16_m05/four_extremes.json",
     "margin_degeneracy.max_abs_deviation_from_ceiling", 1e5, 0.05, None)
]


def _derived(pointer):
    """Quantities computed from raw caches, not stored anywhere as a number."""
    import numpy as np

    if pointer in ("arcface_seed_mean", "arcface_seed_std"):
        import json as _json

        with open("experiments/arcface_seed_metrics.json", encoding="utf-8") as fh:
            mm = _json.load(fh)
        vals = [mm[s]["accuracy"] for s in ("42", "123", "7")]
        assert len(vals) == 3, f"expected 3 seeds, found {len(vals)}"
        return {"arcface_seed_mean": float(np.mean(vals)),
                "arcface_seed_std": float(np.std(vals, ddof=1))}[pointer]

    if pointer in ("binom_lower", "binom_upper", "binom_halfwidth"):
        acc, n = 0.9184034653465346, 404000
        hw = 1.959964 * (acc * (1 - acc) / n) ** 0.5
        return {"binom_lower": acc - hw, "binom_upper": acc + hw,
                "binom_halfwidth": hw * 100}[pointer]

    from sklearn.metrics import roc_auc_score

    def _load_logits_mass():
        # Loaded lazily: pointers that do not need these caches (embedding
        # norms, the linear 3-seed mean) must not fail on their absence.
        lg = np.load("experiments/physics_sr/logits.npz")
        return (lg["labels"].astype(int), lg["logitdiff"].astype(float),
                np.load("experiments/robustness_s16_m05/jet_pt_mpt_cache.npz")["mass"])

    if pointer == "qcd_frac_mass160":
        _, s, mass = _load_logits_mass()
        m = mass > 160
        return float(np.mean(s[m] < 0))

    for lo, up, tag in ((140, 170, "140_170"), (150, 200, "150_200")):
        if tag in pointer:
            y, s, mass = _load_logits_mass()
            m = (mass >= lo) & (mass < up)
            if pointer.startswith("auc_massonly"):
                return float(roc_auc_score(y[m], mass[m]))
            return float(roc_auc_score(y[m], s[m]))

    if pointer in ("emb_median", "emb_std"):
        e = np.load("experiments/robustness_s16_m05/embeddings.npz")
        norms = np.linalg.norm(e["embeddings"], axis=1)
        return float(np.median(norms) if pointer == "emb_median"
                     else norms.std())

    if pointer == "linear_3seed_mean":
        import json as _json
        import os as _os
        accs_path = "experiments/robustness_s16_m05/baseline_seed_accs.json"
        if _os.path.exists(accs_path):
            with open(accs_path, encoding="utf-8") as fh:
                accs = _json.load(fh)
            vals = [accs[f"linear_{s}"]["accuracy"] for s in (42, 7, 123)]
        else:
            vals = [_json.load(open(f"experiments/baselines_linear_seed_{s}/"
                                    "metrics.json", encoding="utf-8"))["accuracy"]
                    for s in (42, 7, 123)]
        return float(np.mean(vals) * 100)

    if pointer in ("tau32_auc", "tau32_auc_neg"):
        y, _, _ = _load_logits_mass()
        tau = np.load("experiments/robustness_s16_m05/"
                      "jet_pt_mpt_cache.npz")["tau32"]
        return float(roc_auc_score(y, -tau if pointer == "tau32_auc_neg"
                                   else tau))

    if pointer.startswith("gamma3:"):
        import json as _json
        _, what = pointer.split(":", 1)
        gd = _json.load(open("experiments/robustness_s16_m05/"
                             "gamma_seed_sweep.json", encoding="utf-8"))["gamma_deg"]
        vals = [gd[s] for s in ("42", "123", "7")]
        return {"mean_deg": float(np.mean(vals)),
                "std_deg": float(np.std(vals, ddof=1)),
                "min_deg": float(min(vals)),
                "max_deg": float(max(vals)),
                "n_seeds": float(len(vals))}[what]

    if pointer.startswith("permp:"):
        import itertools
        thr = float(pointer.split(":")[1])
        x = np.arange(1, 6, dtype=float)
        cnt = sum(abs(np.corrcoef(x, np.array(p, dtype=float))[0, 1])
                  >= thr - 1e-12
                  for p in itertools.permutations(x))
        return cnt / 120

    raise KeyError(pointer)


def resolve(art, pointer, root):
    import os
    if art == "DERIVED":
        return _derived(pointer)
    if art.endswith(".npz"):
        import numpy as np
        key, _, metric = pointer.partition(":")
        zf = np.load(os.path.join(root, art))
        y = zf[key].astype(float)
        if metric == "acc_eq_half":
            lab = zf["labels"].astype(int)
            return float(((zf["P_top"].reshape(-1) >= 0.5).astype(int)
                          == lab).mean())
        lab = zf["labels"].astype(int)
        if metric == "auc":
            from sklearn.metrics import roc_auc_score
            return float(roc_auc_score(lab, y))
        if metric == "rej50":
            cut = np.quantile(y[lab == 1], 0.5)
            return float(1.0 / (y[lab == 0] >= cut).mean())
        raise KeyError(metric)
    obj = json.load(open(os.path.join(root, art), encoding="utf-8"))
    # A JSON key can itself contain dots/parens; try it whole before splitting.
    if isinstance(obj, dict) and pointer in obj:
        return obj[pointer]
    if pointer.startswith("inject:"):
        rows = [r for r in obj if 0 < r["true_signal_frac"] < 1]
        which = pointer.split(":")[1]

        def mean_sd(vals):
            m = sum(vals) / len(vals)
            return m, (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5

        if which == "margin_top":
            return mean_sd([r["margin_mean_top"] for r in rows])[0]
        if which == "margin_qcd":
            return mean_sd([r["margin_mean_qcd"] for r in rows])[0]
        if which == "calib":
            return sum(abs(r["true_signal_frac"] - r["pred_signal_frac"])
                       for r in rows) / len(rows)
        raise KeyError(which)
    head, _, rest = pointer.partition(":")
    if rest:
        vals = []
        for part in rest.split(","):
            cur = obj
            for tok in part.split("."):
                cur = cur[int(tok)] if isinstance(cur, list) else cur[tok]
            vals.append(float(cur))
        return {"mean": sum(vals) / len(vals), "max": max(vals),
                "min": min(vals)}[head]
    cur = obj
    for tok in pointer.split("."):
        cur = cur[int(tok)] if isinstance(cur, list) else cur[tok]
    return cur


def main():
    ROOT = "."
    out = []
    for name, art, ptr, scale, tol, text in ENTRIES:
        val = float(resolve(art, ptr, ROOT)) * scale
        out.append({"name": name, "artifact": art, "pointer": ptr,
                    "scale": scale, "tol": tol,
                    "expect": round(val, 6), "paper_text": text})

    with open("experiments/ssot_paper_numbers.json", "w", encoding="utf-8") as f:
        json.dump({"entries": out}, f, indent=2)

    print(f"wrote {len(out)} entries")
    for e in out:
        if e["paper_text"]:
            try:
                pv = float(e["paper_text"].replace("\\%", "").replace("{", "").replace("}", "").replace(",", ""))
            except ValueError:
                continue
            cands = (pv, pv / 100, pv * 100)
            if min(abs(c - e["expect"]) for c in cands) > e["tol"]:
                print(f'  PAPER MISMATCH {e["name"]}: text={e["paper_text"]} '
                      f'artifact={e["expect"]}')


if __name__ == "__main__":
    main()
