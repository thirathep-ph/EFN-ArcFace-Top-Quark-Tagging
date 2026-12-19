"""Deferred additions for the preprint revision round (2026-12-16):
1. DGLAP alpha>0 sensitivity refit per prediction status (replicates the
   published bounded fit first, then widens alpha bounds to [-2, 2]).
2. Per-stratum Spearman correlations (distance to predicted prototype vs
   observables) for TP/TN/FP/FN.
3. Hanley-McNeil SEs for the 5 GeV slab AUCs and the [172,177] GeV slab.
Inputs are existing artifacts only; no retraining, no new data.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "robustness_s16_m05"
NPZ = EXP / "prototype_distance_evolution.npz"
OUT_DGLAP = EXP / "dglap_alpha_sensitivity.json"
OUT_STRAT = EXP / "stratified_spearman_table.json"
OUT_SLAB = EXP / "slab_auc_se.json"
REF_TPFP = EXP / "tpfp_dglap.json"
REF_MASSDEC = EXP / "mass_decorrelation.json"

ZG_CUT, ZG_MAX, N_BINS = 0.1, 0.5, 30
rng = np.random.default_rng(42)


def ap_power_law(zg, A, alpha, beta):
    return (A * np.power(np.clip(zg, 1e-10, 1 - 1e-10), alpha)
            * np.power(np.clip(1 - zg, 1e-10, 1 - 1e-10), beta))


def fit_bounded(zg_values, alpha_hi):
    valid = zg_values[(zg_values > ZG_CUT) & (zg_values < ZG_MAX)]
    hist, bins = np.histogram(valid, bins=N_BINS, density=True)
    bc = 0.5 * (bins[:-1] + bins[1:])
    mask = hist > 0
    popt, _ = curve_fit(
        ap_power_law, bc[mask], hist[mask],
        p0=[1.0, -1.0, 0.0],
        bounds=([0.0, -2.0, 0.0], [100.0, alpha_hi, 10.0]),
        maxfev=10000,
    )
    A, alpha, beta = popt
    resid = hist[mask] - ap_power_law(bc[mask], *popt)
    ss_tot = float(np.sum((hist[mask] - hist[mask].mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return {"A": float(A), "alpha": float(alpha), "beta": float(beta),
            "r2": float(r2), "n": int(len(valid))}


def bootstrap_alpha(zg_values, alpha_hi, n_boot=200):
    valid = zg_values[(zg_values > ZG_CUT) & (zg_values < ZG_MAX)]
    alphas = []
    for _ in range(n_boot):
        sample = rng.choice(valid, size=len(valid), replace=True)
        try:
            alphas.append(fit_bounded(sample, alpha_hi)["alpha"])
        except Exception:
            continue
    lo, hi = np.percentile(alphas, [2.5, 97.5])
    return float(lo), float(hi), len(alphas)


def hanley_mcneil_se(auc, n_pos, n_neg):
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc ** 2 / (1.0 + auc)
    var = (auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc ** 2)
           + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return float(np.sqrt(max(var, 0.0)))


def main():
    d = np.load(NPZ)
    print("npz keys:", sorted(d.files))
    labels, preds = d["labels"].astype(int), d["preds"].astype(int)
    zg = d["zg"].astype(float)
    statuses = {
        "TP": (labels == 1) & (preds == 1),
        "TN": (labels == 0) & (preds == 0),
        "FP": (labels == 0) & (preds == 1),
        "FN": (labels == 1) & (preds == 0),
    }
    ref = json.load(open(REF_TPFP))

    # ---- 1. DGLAP sensitivity -------------------------------------------
    sens = {"protocol": {
        "fit": "P(zg)=A*zg^alpha*(1-zg)^beta, curve_fit on 30-bin density "
               "histogram over 0.1<zg<0.5 (identical to compute_tpfp_dglap.py)",
        "published_bounds": "alpha in [-2,0], beta in [0,10]",
        "sensitivity_bounds": "alpha in [-2,2], beta in [0,10]",
        "bootstrap": "200 resamples within status, percentile 95% CI, seed 42",
        "source_npz": "prototype_distance_evolution.npz (404k test events)"},
        "statuses": {}}
    for name, m in statuses.items():
        z = zg[m]
        pub = fit_bounded(z, 0.0)
        sen = fit_bounded(z, 2.0)
        lo, hi, nb = bootstrap_alpha(z, 2.0)
        ref_alpha = ref[name]["dglap"]["alpha"]
        sens["statuses"][name] = {
            "n_total": int(m.sum()), "n_in_window": int(sen.pop("n")),
            "published_refit": pub, "published_artifact_alpha": ref_alpha,
            "alpha_diff_vs_artifact": abs(pub["alpha"] - ref_alpha),
            "sensitivity": sen, "alpha_ci95": [lo, hi], "n_boot_ok": nb}
        print(name, "refit alpha", round(pub["alpha"], 5),
              "artifact", round(ref_alpha, 5),
              "| sensitivity alpha", round(sen["alpha"], 4),
              "CI", [round(lo, 3), round(hi, 3)])
        assert sens["statuses"][name]["alpha_diff_vs_artifact"] < 0.01, name
    json.dump(sens, open(OUT_DGLAP, "w"), indent=2)
    print("wrote", OUT_DGLAP)

    # ---- 2. Per-stratum Spearman ----------------------------------------
    dist_own = np.where(preds == 1, d["dist_to_top"], d["dist_to_qcd"]).astype(float)
    obs = {"mass": d["mass"].astype(float), "tau32": d["tau32"].astype(float),
           "zg": d["zg"].astype(float), "theta_g": d["theta_g"].astype(float),
           "n_const": d["n_constituents"].astype(float)}
    strat = {"protocol": "Spearman rho of arccos distance to the predicted-class "
             "prototype vs observable, within each TP/TN/FP/FN stratum "
             "(404k test events, prototype_distance_evolution.npz); "
             "zg/theta_g exclude SoftDrop failures (zg<0 sentinels)",
             "strata": {}}
    for name, m in statuses.items():
        rhos = {}
        for k, v in obs.items():
            mm = m & (zg >= 0) if k in ("zg", "theta_g") else m
            rhos[k] = float(spearmanr(dist_own[mm], v[mm]).statistic)
        row = {"n": int(m.sum()), "rho": rhos}
        strat["strata"][name] = row
        print(name, row["n"], {k: round(v, 3) for k, v in row["rho"].items()})
    json.dump(strat, open(OUT_STRAT, "w"), indent=2)
    print("wrote", OUT_STRAT)

    # ---- 3. Slab SEs -----------------------------------------------------
    md = json.load(open(REF_MASSDEC))
    slabs = []
    for s in md["mass_dependence_shape"]["slab_sweep"]:
        se = hanley_mcneil_se(s["auc_s"], s["n_top"], s["n_qcd"])
        slabs.append({**s, "auc_se_hm": se})
    ns = md["narrow_slab"]
    ns_se = hanley_mcneil_se(ns["auc_s"], ns["n_top"], ns["n_qcd"])
    ses = [s["auc_se_hm"] for s in slabs]
    out = {"protocol": "Hanley-McNeil SE for AUC per 5 GeV slab "
           "(score s = cos_top - cos_qcd; slabs 140-220 GeV from "
           "mass_decorrelation.json slab_sweep) plus the [172,177] GeV slab",
           "slabs": slabs, "narrow_slab": {**ns, "auc_se_hm": ns_se},
           "se_min": min(ses), "se_max": max(ses),
           "se_median": float(np.median(ses))}
    json.dump(out, open(OUT_SLAB, "w"), indent=2)
    print("slab SE min/median/max:", [round(x, 5) for x in
          (out["se_min"], out["se_median"], out["se_max"])],
          "narrow slab SE:", round(ns_se, 5))
    print("wrote", OUT_SLAB)


if __name__ == "__main__":
    main()
