"""Mass-reweighted per-status DGLAP fits (sensitivity to the mass confound).

Question: does the per-status alpha ordering (TN steepest, TP ~flat) survive
when every status is reweighted to a COMMON jet-mass distribution?

Design (registry of choices, fixed before seeing results):
- Source: prototype_distance_evolution.npz (404k test): labels, preds, mass, zg.
- Statuses TP/TN/FP/FN from (label, pred); fit window 0.1 < zg < 0.5 (same as
  the published fits), 30-bin density histogram, model A*zg^a*(1-zg)^b clipped,
  curve_fit p0=[1,-1,0], bounds A[0,100], a[-2,0] (and variant a<=2), b[0,10].
- Reference mass distribution: TP status (the top-correct population), in
  25 GeV mass bins from 0 to 400 GeV. Each status keeps only bins with
  >=200 valid events in that status AND reference probability > 0; event
  weights = ref_prob/status_prob per bin, clipped at 20, renormalised.
- Bootstrap: 200 resamples re-drawing events, weights recomputed per replicate
  (reference fixed). ESS of the weighted sample reported per status.
Sanity assert: unweighted refit reproduces tpfp_dglap.json alphas within 0.01.
Output: experiments/robustness_s16_m05/dglap_mass_reweighted.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "robustness_s16_m05"
EDGES = np.linspace(0.0, 400.0, 17)
NB = 200
SEED = 42


def model(z, A, a, b):
    return A * np.power(np.clip(z, 1e-12, None), a) * np.power(np.clip(1 - z, 1e-12, None), b)


def fit_hist(z, w, ahi):
    hist, edges = np.histogram(z, bins=30, range=(0.1, 0.5), weights=w, density=True)
    c = 0.5 * (edges[:-1] + edges[1:])
    m = hist > 0
    p, _ = curve_fit(model, c[m], hist[m], p0=[1, -1, 0],
                     bounds=([0, -2, 0], [100, ahi, 10]), maxfev=10000)
    pred = model(c[m], *p)
    ss = 1 - np.sum((hist[m] - pred) ** 2) / np.sum((hist[m] - hist[m].mean()) ** 2)
    return float(p[0]), float(p[1]), float(p[2]), float(ss)


def main():
    Z = np.load(EXP / "prototype_distance_evolution.npz")
    print("npz keys:", sorted(Z.files))
    lab, prd = Z["labels"].astype(int), Z["preds"].astype(int)
    mass, zg = Z["mass"].astype(float), Z["zg"].astype(float)
    st = {"TP": (lab == 1) & (prd == 1), "TN": (lab == 0) & (prd == 0),
          "FP": (lab == 0) & (prd == 1), "FN": (lab == 1) & (prd == 0)}
    ref = np.histogram(mass[st["TP"]], bins=EDGES)[0].astype(float)
    refp = ref / ref.sum()
    pub = json.loads((EXP / "tpfp_dglap.json").read_text())
    rng = np.random.default_rng(SEED)
    out = {"protocol": "per-status zg fits reweighted to TP mass distribution "
                       "(0-400 GeV, 25 GeV bins, status bins with >=200 valid events, "
                       "weights clipped at 20); window 0.1<zg<0.5, 30 bins; "
                       "bootstrap 200, seed 42",
           "mass_bins_GeV": [float(x) for x in EDGES], "statuses": {}}
    for name, msk in st.items():
        v = msk & (zg > 0.1) & (zg < 0.5)
        zv, mv = zg[v], mass[v]
        bidx = np.clip(np.digitize(mv, EDGES) - 1, 0, 15)
        cnt = np.bincount(bidx, minlength=16).astype(float)
        keep_bins = (cnt >= 200) & (refp > 0)
        keep = keep_bins[bidx]
        sp = cnt / cnt.sum()
        w_map = np.where(keep_bins & (sp > 0), refp / np.maximum(sp, 1e-12), 0.0)
        w = np.clip(w_map[bidx], 0, 20)
        zvk, wk = zv[keep], w[keep]
        wk = wk / wk.mean()
        ess = float(wk.sum() ** 2 / np.sum(wk ** 2))
        rec = {}
        for tag, ahi in [("alpha_le_0", 0.0), ("alpha_le_2", 2.0)]:
            A, a, b, r2 = fit_hist(zvk, wk, ahi)
            als, bls = [], []
            for _ in range(NB):
                idx = rng.integers(0, len(zvk), len(zvk))
                _, ab, bb, _ = fit_hist(zvk[idx], wk[idx], ahi)
                als.append(ab); bls.append(bb)
            rec[tag] = {"A": A, "alpha": a, "beta": b, "r2": r2,
                        "alpha_ci95": [float(np.percentile(als, 2.5)), float(np.percentile(als, 97.5))],
                        "beta_ci95": [float(np.percentile(bls, 2.5)), float(np.percentile(bls, 97.5))]}
        # unweighted sanity refit
        _, au, _, _ = fit_hist(zv, None, 0.0)
        rec["unweighted_alpha_repro"] = au
        rec["n_valid"] = int(v.sum()); rec["n_kept"] = int(keep.sum())
        rec["kept_fraction"] = float(keep.mean()); rec["ess"] = ess
        rec["published_alpha"] = float(pub[name]["dglap"]["alpha"])
        out["statuses"][name] = rec
        d = abs(au - rec["published_alpha"])
        print(name, "repro dAlpha=", round(d, 5), "kept", rec["n_kept"], "/", rec["n_valid"],
              "ESS", round(ess), "alpha_le0", round(rec["alpha_le_0"]["alpha"], 4),
              rec["alpha_le_0"]["alpha_ci95"])
        assert d < 0.01, (name, au, rec["published_alpha"])
    (EXP / "dglap_mass_reweighted.json").write_text(json.dumps(out, indent=2))
    print("saved", EXP / "dglap_mass_reweighted.json")


if __name__ == "__main__":
    main()
