"""Regenerate prototype-distance evolution with 10 bins, PER PREDICTED CLASS.

Binning follows what the model believes, not ground truth: the prototype is
whichever class the model assigned, and the distance coordinate is arccos
similarity to that predicted prototype. `frac_correct` is therefore the PURITY
of the predicted arm (labels == predicted class within the bin), not the
accuracy, which is trivially 1.0 under predicted-class conditioning.

This matches the manuscript's Table tab:phys-evol / Fig. fig:dglap-distance
(model-view binning, full 404k test set) and the frozen artifacts under
experiments_frozen/.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

D = str(Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05")
z = np.load(f"{D}/prototype_distance_evolution.npz")
labels = z["labels"].astype(int)
preds = z["preds"].astype(int)
d_top = z["dist_to_top"].astype(float)
d_qcd = z["dist_to_qcd"].astype(float)

import pandas as pd

feat = pd.read_parquet(f"{D}/test_features.parquet")

VARS = {
    "mass": feat["Mass"].to_numpy(float),
    "tau32": feat["Tau32"].to_numpy(float),
    "zg": feat["zg"].to_numpy(float),
    "theta_g": feat["theta_g"].to_numpy(float),
    "n_const": feat["Mult"].to_numpy(float),
    "mSD": feat["mSD"].to_numpy(float),
}

fail = VARS["zg"] < 0  # SoftDrop failures: zg/theta_g are -1 sentinels; mSD is a single-constituent fallback (~0)

# Alignment guards for the positional npz<->parquet join below.
assert len(feat) == len(labels), "npz/parquet length mismatch"
assert np.allclose(z["mass"].astype(float), VARS["mass"], atol=1e-3), \
    "npz/parquet mass misaligned"

N_BINS = 10
out = {"protocol": {"n_bins": N_BINS, "binning": "equal-frequency of "
                    "distance to the predicted class prototype, computed "
                    "within each predicted class over all events",
                    "softdrop_failures_excluded_from_zg_theta_g_msd_n": int(fail.sum()),
                    "n_events": int(len(labels))},
       "classes": {}}

for cname, cval in (("top", 1), ("qcd", 0)):
    sel = preds == cval
    own = d_top[sel] if cval == 1 else d_qcd[sel]
    other = d_qcd[sel] if cval == 1 else d_top[sel]
    purity = labels[sel] == cval
    edges = np.quantile(own, np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-9
    idx = np.clip(np.digitize(own, edges) - 1, 0, N_BINS - 1)

    rows = []
    for b in range(N_BINS):
        m = idx == b
        if m.sum() < 10:
            continue
        row = {"bin": b, "n": int(m.sum()),
               "dist_own": float(own[m].mean()),
               "margin": float((own[m] - other[m]).mean()),
               "frac_correct": float(purity[m].mean())}
        for k, v in VARS.items():
            vv = v[sel]
            sub = vv[m & ~fail[sel]] if k in ("zg", "theta_g", "mSD") else vv[m]
            row[k] = float(sub.mean())
        rows.append(row)

    # Spearman between bin index and each observable across bins
    bidx = np.array([r["bin"] for r in rows], float)
    rho = {k: float(spearmanr(bidx, [r[k] for r in rows]).statistic)
           for k in ("mass", "tau32", "zg", "theta_g", "n_const")}
    rho["frac_correct"] = float(
        spearmanr(bidx, [r["frac_correct"] for r in rows]).statistic)

    out["classes"][cname] = {
        "n_total": int(sel.sum()),
        "purity": float(purity.mean()),
        "dist_own_mean": float(own.mean()),
        "dist_own_std": float(own.std()),
        "bin_edges": [float(e) for e in edges],
        "bins": rows,
        "spearman_across_bins": rho,
    }

with open(f"{D}/prototype_distance_evolution_10bin.json", "w",
          encoding="utf-8") as f:
    json.dump(out, f, indent=2)

for cname, c in out["classes"].items():
    print(f"== {cname}: n={c['n_total']} purity={c['purity']:.4f} "
          f"<d>={c['dist_own_mean']:.4f}+-{c['dist_own_std']:.4f}")
    print("  bin      n   <d>     mass   mSD   tau32   zg    thg   nC  "
          "purity")
    for r in c["bins"]:
        print(f"  {r['bin']:>3} {r['n']:>7} {r['dist_own']:6.3f} "
              f"{r['mass']:7.1f} {r['mSD']:6.1f} {r['tau32']:6.3f} "
              f"{r['zg']:.3f} {r['theta_g']:.3f} {r['n_const']:5.1f} "
              f"{r['frac_correct']:.3f}")
    print("  rho:", {k: round(v, 4) for k, v in
                     c["spearman_across_bins"].items()})
print("\nsaved:", f"{D}/prototype_distance_evolution_10bin.json")
