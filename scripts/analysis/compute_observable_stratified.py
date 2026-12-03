"""Which observable really tracks distance-to-prototype, per event, at FIXED composition.

Bin-level (10 bins) is degenerate: frac_correct is rank-identical to bin index (rho=-1.0000),
so partial correlations on 10 points are unidentifiable.

Per-event test, stratified by TRUE label inside each predicted arm. Inside a stratum the
true-class composition is constant, so class balance cannot drive the correlation.

LEAN: exact rho on the full stratum; CI from bootstrap on a 20k subsample only.
"""
import json
import sys

import arcefn  # noqa: F401  must precede pandas/pyarrow
import awkward  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP = "experiments/robustness_s16_m05"
VARS = {"Mass": "Mass", "mSD": "mSD", "Mult": "Mult", "nSD": "nSD",
        "sqrt_d12": "sqrt_d12", "sqrt_d23": "sqrt_d23",
        "Tau21": "Tau21", "tau32": "Tau32", "zg": "zg", "theta_g": "theta_g"}
N_BOOT = 200
N_CI = 20000
RNG = np.random.default_rng(42)


def rho_and_ci(x, y):
    rho = spearmanr(x, y).correlation
    if len(x) > N_CI:
        i = RNG.choice(len(x), N_CI, replace=False)
        x, y = x[i], y[i]
    vals = []
    for _ in range(N_BOOT):
        i = RNG.integers(0, len(x), len(x))
        r = spearmanr(x[i], y[i]).correlation
        if r is not None and np.isfinite(r):
            vals.append(r)
    if not vals:
        return float(rho), None, None
    return float(rho), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    z = np.load(f"{EXP}/prototype_distance_evolution.npz", allow_pickle=True)
    labels = z["labels"].astype(int)
    preds = z["preds"].astype(int)
    dist = np.where(preds == 1, z["dist_to_top"], z["dist_to_qcd"]).astype(float)

    df = pd.read_parquet(f"{EXP}/test_features.parquet")
    feat = {k: df[c].to_numpy().astype(float) for k, c in VARS.items()}

    out = {"protocol": "per-event Spearman(distance to predicted-class prototype, observable), "
                        "stratified by TRUE label within each predicted arm; n=404000; "
                        f"CI from {N_BOOT} bootstrap resamples on a {N_CI}-event subsample; seed 42",
           "note": "10-bin partial correlations are degenerate: frac_correct is rank-identical "
                   "to bin index (rho=-1.0000); this per-event, composition-fixed test is sound.",
           "arms": {}}

    for arm, cval in (("pred_top", 1), ("pred_qcd", 0)):
        sel_arm = preds == cval
        rec = {"n_arm": int(sel_arm.sum()), "strata": {}}
        for tname, tval in (("true_top", 1), ("true_qcd", 0), ("all", None)):
            m = sel_arm if tval is None else (sel_arm & (labels == tval))
            if m.sum() < 200:
                rec["strata"][tname] = {"n": int(m.sum()), "skipped": True}
                continue
            s = {"n": int(m.sum()), "rho": {}, "ci": {}}
            for v in VARS:
                x, y = dist[m], feat[v][m]
                ok = np.isfinite(x) & np.isfinite(y)
                r, lo, hi = rho_and_ci(x[ok], y[ok])
                s["rho"][v] = r
                s["ci"][v] = [lo, hi]
            rec["strata"][tname] = s
        out["arms"][arm] = rec
        print(f"done {arm}", flush=True)

    with open(f"{EXP}/observable_stratified.json", "w") as f:
        json.dump(out, f, indent=2)

    for arm, rec in out["arms"].items():
        print(f"=== {arm}  n_arm={rec['n_arm']}")
        for tname, s in rec["strata"].items():
            if s.get("skipped"):
                print(f"  {tname:10s} n={s['n']} SKIPPED")
                continue
            print(f"  {tname:10s} n={s['n']:7d}")
            for v in VARS:
                r, ci = s["rho"][v], s["ci"][v]
                ci = f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci[0] is not None else "[nan]"
                print(f"      {v:10s} rho={r:+.4f}  {ci}")
    print("saved observable_stratified.json")


if __name__ == "__main__":
    sys.exit(main())
