"""Audit sentinel/placeholder values in the cached physics observables.

SoftDrop failures (no passing splitting) carry zg = theta_g = -1 and
nSD = 1 (FastJet wrapper placeholders) in every downstream cache.
Any producer averaging/correlating zg, theta_g or nSD must exclude
those events; this script pins where the sentinels live, that the
three caches agree, and what else sits at degenerate values
(tau32 fallback = 1, sqrt scales at failures).
Output: experiments/feature_sentinel_audit.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "robustness_s16_m05"

feat = pd.read_parquet(EXP / "test_features.parquet")
z = np.load(EXP / "prototype_distance_evolution.npz")
rf = np.load(ROOT / "experiments" / "rf_cache_test.npz")["features"]
RF_NAMES = ["mass", "m_sd", "multiplicity", "n_sd", "sqrt_d12",
            "sqrt_d23", "tau21", "tau32", "zg", "theta_g"]

zg = feat["zg"].to_numpy(float)
th = feat["theta_g"].to_numpy(float)
fail = zg < 0
out = {"n_events": int(len(zg)), "n_softdrop_failures": int(fail.sum()),
       "fail_by_label": {"qcd": int((fail & (z["labels"] == 0)).sum()),
                         "top": int((fail & (z["labels"] == 1)).sum())},
       "columns": {}}

def col_stats(x):
    return {"min": float(np.nanmin(x)), "max": float(np.nanmax(x)),
            "n_nan": int(np.isnan(x).sum()), "n_inf": int(np.isinf(x).sum())}

for c in feat.columns:
    if c in ("event_idx", "label"):
        continue
    x = feat[c].to_numpy(float)
    s = col_stats(x)
    s["n_negative"] = int((x < 0).sum())
    _u = sorted(set(float(v) for v in np.unique(x[fail])))
    s["at_failures_n_unique"] = len(_u)
    s["at_failures_unique_head"] = _u[:5]
    out["columns"][c] = s

# tau fallbacks (physics.py sets ratio=1.0 when denominator ~0):
# exact ==1.0 is the fallback; >=0.999999 also catches genuine ratio>1 events
_t32 = feat["Tau32"].to_numpy(float)
_t21 = feat["Tau21"].to_numpy(float)
out["tau32_fallback_eq_1"] = int((_t32 == 1.0).sum())
out["tau32_ge_0999999"] = int((_t32 >= 0.999999).sum())
out["tau21_fallback_eq_1"] = int((_t21 == 1.0).sum())
out["tau21_ge_0999999"] = int((_t21 >= 0.999999).sum())

# cross-cache agreement for zg / theta_g
out["zg_parquet_eq_npz"] = bool(np.allclose(zg, z["zg"].astype(float)))
out["theta_g_parquet_eq_npz"] = bool(np.allclose(th, z["theta_g"].astype(float)))
out["zg_parquet_eq_rf"] = bool(np.allclose(zg, rf[:, 8].astype(float)))
out["theta_g_parquet_eq_rf"] = bool(np.allclose(th, rf[:, 9].astype(float)))
out["sentinel_iff"] = bool(np.all((zg < 0) == (th < 0)))

assert out["sentinel_iff"], "zg/theta_g sentinel masks disagree"
assert out["zg_parquet_eq_npz"] and out["zg_parquet_eq_rf"], "zg caches disagree"
assert out["theta_g_parquet_eq_npz"] and out["theta_g_parquet_eq_rf"], "theta_g caches disagree"

dst = ROOT / "experiments" / "feature_sentinel_audit.json"
dst.write_text(json.dumps(out, indent=2))
print(f"n={out['n_events']} failures={out['n_softdrop_failures']} "
      f"(qcd={out['fail_by_label']['qcd']}, top={out['fail_by_label']['top']})")
print(f"tau32 fallback(==1): {out['tau32_fallback_eq_1']} "
      f"(>=0.999999: {out['tau32_ge_0999999']})  "
      f"tau21 fallback(==1): {out['tau21_fallback_eq_1']} "
      f"(>=0.999999: {out['tau21_ge_0999999']})")
print("caches agree; sentinel iff holds")
for c, s in out["columns"].items():
    print(f"{c:10s} min={s['min']:.4g} max={s['max']:.4g} neg={s['n_negative']} "
          f"nan={s['n_nan']} at_failures_head={s['at_failures_unique_head']} "
          f"of {s['at_failures_n_unique']} unique")
print("saved", dst)
