"""Per-status DGLAP fits inside a common mass window, reweighted to the pooled
in-window mass distribution. Companion to compute_dglap_mass_reweighted.py:
reweighting to the TP distribution collapses ESS for TN/FN (disjoint mass
support), so instead restrict to 120<=m<220 GeV where all statuses have
support and reweight to the pooled in-window distribution (10 GeV bins).
Same fit protocol; unweighted in-window fits also reported.
Output: experiments/robustness_s16_m05/dglap_mass_window.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "robustness_s16_m05"
LO, HI, STEP = 120.0, 220.0, 10.0
EDGES = np.arange(LO, HI + STEP, STEP)
NB = 200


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
    lab, prd = Z["labels"].astype(int), Z["preds"].astype(int)
    mass, zg = Z["mass"].astype(float), Z["zg"].astype(float)
    st = {"TP": (lab == 1) & (prd == 1), "TN": (lab == 0) & (prd == 0),
          "FP": (lab == 0) & (prd == 1), "FN": (lab == 1) & (prd == 0)}
    inwin = (mass >= LO) & (mass < HI) & (zg > 0.1) & (zg < 0.5)
    pooled = np.histogram(mass[inwin], bins=EDGES)[0].astype(float)
    refp = pooled / pooled.sum()
    rng = np.random.default_rng(42)
    out = {"protocol": f"mass window [{LO:.0f},{HI:.0f}) GeV, 10 GeV bins; reweighted to pooled "
                       f"in-window mass distribution (weights clipped at 20); 0.1<zg<0.5, 30 bins; "
                       f"bootstrap 200 seed 42",
           "statuses": {}}
    for name, msk in st.items():
        v = msk & inwin
        zv, mv = zg[v], mass[v]
        bidx = np.clip(np.digitize(mv, EDGES) - 1, 0, len(EDGES) - 2)
        cnt = np.bincount(bidx, minlength=len(EDGES) - 1).astype(float)
        keep_bins = cnt >= 200
        keep = keep_bins[bidx]
        sp = cnt / cnt.sum()
        wmap = np.where(keep_bins & (sp > 0), refp / np.maximum(sp, 1e-12), 0.0)
        wk = np.clip(wmap[bidx[keep]], 0, 20); wk = wk / wk.mean()
        zvk = zv[keep]
        ess = float(wk.sum() ** 2 / np.sum(wk ** 2))
        rec = {"n_in_window": int(v.sum()), "n_kept": int(keep.sum()), "ess": ess}
        for tag, zz, ww in [("unweighted", zv, None), ("reweighted", zvk, wk)]:
            A, a, b, r2 = fit_hist(zz, ww, 0.0)
            als = []
            for _ in range(NB):
                idx = rng.integers(0, len(zz), len(zz))
                als.append(fit_hist(zz[idx], None if ww is None else ww[idx], 0.0)[1])
            rec[tag] = {"A": A, "alpha": a, "beta": b, "r2": r2,
                        "alpha_ci95": [float(np.percentile(als, 2.5)), float(np.percentile(als, 97.5))]}
        out["statuses"][name] = rec
        print(name, "n", rec["n_in_window"], "kept", rec["n_kept"], "ESS", round(ess),
              "unw a=", round(rec["unweighted"]["alpha"], 4),
              "rew a=", round(rec["reweighted"]["alpha"], 4), rec["reweighted"]["alpha_ci95"])
    (EXP / "dglap_mass_window.json").write_text(json.dumps(out, indent=2))
    print("saved", EXP / "dglap_mass_window.json")


if __name__ == "__main__":
    main()
