"""SoftDrop failure fractions from the cached canonical observables.

Failures (no splitting passes z_g > z_cut) carry z_g <= 0.1 in
prototype_distance_evolution.npz (sentinel -1). Reports per true class and
per prediction status. Output:
experiments/robustness_s16_m05/softdrop_failures.json
"""
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05"
Z = np.load(EXP / "prototype_distance_evolution.npz")
lab = Z["labels"].astype(int)
prd = Z["preds"].astype(int)
zg = Z["zg"].astype(float)
fail = zg <= 0.1
out = {"definition": "no SoftDrop splitting passes (cached zg <= 0.1)",
       "per_class": {"top": float(fail[lab == 1].mean()), "qcd": float(fail[lab == 0].mean())},
       "per_status": {}}
for nm, m in {"TP": (lab == 1) & (prd == 1), "TN": (lab == 0) & (prd == 0),
              "FP": (lab == 0) & (prd == 1), "FN": (lab == 1) & (prd == 0)}.items():
    out["per_status"][nm] = {"frac": float(fail[m].mean()), "n": int(m.sum())}
print(json.dumps(out, indent=2))
(EXP / "softdrop_failures.json").write_text(json.dumps(out, indent=2))
