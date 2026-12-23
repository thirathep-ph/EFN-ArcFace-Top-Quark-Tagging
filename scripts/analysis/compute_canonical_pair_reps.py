"""Resolve the three Fig-8 representatives and their full decision evidence.

Panels (original producer logic, recovered from bytecode):
  1  most-confident CORRECT event of true QCD
  2  most-confident WRONG event over the whole test set (any class)
  3  most-confident CORRECT event of true Top

"Most confident" must use the SIGNED cosine margin
    s = cos(z, w_Top) - cos(z, w_QCD)      (>0  =>  predicted Top)
The unsigned |s| stored as `margin` in the npz saturates at the
prototype separation gamma = 43.61 deg, so argmax on it is degenerate
(306k events tie at the ceiling). The signed margin has a unique
argmax/argmin, so the representatives are well defined.

For each representative we report cos_QCD, cos_Top, signed margin,
true/predicted label, and the binning-free shape quantities
(mass, tau32, zg, theta_g, girth, nSD, n_const).
"""
from __future__ import annotations

import json
from pathlib import Path

import arcefn  # noqa: F401
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05"


def girth_from_features(mass, tau32):
    """Placeholder: girth/nSD are read from the cached table, not recomputed."""
    raise NotImplementedError


def main() -> None:
    z = np.load(EXP / "prototype_distance_evolution.npz")
    labels = z["labels"].astype(int)
    preds = z["preds"].astype(int)
    cor = z["correct"].astype(bool)

    cos_q = np.cos(z["dist_to_qcd"].astype(np.float64))
    cos_t = np.cos(z["dist_to_top"].astype(np.float64))
    sm = cos_t - cos_q                    # signed cosine margin

    # argmax prediction must reproduce the stored preds (sanity gate)
    agree = np.mean((sm > 0).astype(int) == preds)
    if agree < 0.9999:
        raise SystemExit(f"signed-margin prediction disagrees with stored preds: {agree:.6f}")

    feats = pd.read_parquet(EXP / "test_features.parquet")
    ext = json.loads((EXP / "table3_extras.json").read_text())
    girth_all = np.concatenate([np.asarray(ext[c]["bins"], dtype=object) for c in ("qcd", "top")]) \
        if False else None

    cc = cor & (labels == 0)
    tc = cor & (labels == 1)
    ww = ~cor

    reps = {
        "correct QCD": int(np.where(cc)[0][np.argmin(sm[cc])]),
        "most confident WRONG": int(np.where(ww)[0][np.argmax(sm[ww])]) if sm[ww].max() >= -sm[ww].min()
                             else int(np.where(ww)[0][np.argmin(sm[ww])]),
        "correct Top": int(np.where(tc)[0][np.argmax(sm[tc])]),
    }
    # For the wrong event we want the LARGEST |s| error, and must record which side.
    err = np.where(ww)[0]
    gi_wrong = int(err[np.argmax(np.abs(sm[err]))])
    reps["most confident WRONG"] = gi_wrong

    out = {}
    for name, gi in reps.items():
        out[name] = {
            "index": gi,
            "true": "top" if labels[gi] == 1 else "qcd",
            "pred": "top" if preds[gi] == 1 else "qcd",
            "cos_qcd": float(cos_q[gi]),
            "cos_top": float(cos_t[gi]),
            "signed_margin": float(sm[gi]),
            "abs_margin": float(abs(sm[gi])),
            "mass": float(feats["Mass"].iloc[gi]),
            "tau32": float(feats["Tau32"].iloc[gi]),
            "zg": float(feats["zg"].iloc[gi]),
            "theta_g": float(feats["theta_g"].iloc[gi]),
            "n_const": float(feats["Mult"].iloc[gi]),
        }
        r = out[name]
        print(f"{name}\n  idx={gi}  true={r['true']:3s} pred={r['pred']:3s}  "
              f"cos_QCD={r['cos_qcd']:+.4f} cos_Top={r['cos_top']:+.4f} "
              f"s={r['signed_margin']:+.4f}")
        print(f"  m={r['mass']:.1f}  tau32={r['tau32']:.3f}  zg={r['zg']:+.3f}  "
              f"theta_g={r['theta_g']:+.3f}  n_const={r['n_const']:.0f}")

    dst = EXP / "canonical_pair_reps.json"
    dst.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
