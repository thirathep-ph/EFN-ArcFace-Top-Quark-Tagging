"""Per-bin prong-resolution statistics, keyed by the SAME bins as Table 3.

The Fig-8 panels draw subjet circles only when the physics criterion holds:
    tau32 < 0.5  AND  min pairwise subjet dR > 0.15
This script measures how often that criterion fires inside each of the ten
model-view distance bins, so the table and the figure tell the same story.

Computation is capped per bin (same convention as the bin-evolution figures)
because kt-exclusive-3 clustering is run event by event; the cap is recorded
in the output so the number is never mistaken for a population statistic.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import arcefn  # noqa: F401  (must precede pandas/pyarrow on this venv)
import awkward as ak
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from arcefn.utils.paths import EXPERIMENTS, DATA_DIR  # noqa: E402

EXP = EXPERIMENTS / "robustness_s16_m05"
PER_BIN = 1500
SEED = 42
TAU32_CUT = 0.5
DR_CUT = 0.15


def min_dr_and_ntau(ev):
    import fastjet

    px = np.asarray(ev["px"], dtype=float)
    py = np.asarray(ev["py"], dtype=float)
    pz = np.asarray(ev["pz"], dtype=float)
    e = np.asarray(ev["E"], dtype=float)
    if len(e) < 3:
        return np.nan, 0
    cs = fastjet.ClusterSequence(
        ak.Array({"px": px, "py": py, "pz": pz, "E": e}),
        fastjet.JetDefinition(fastjet.kt_algorithm, 1.0),
    )
    jets = cs.exclusive_jets(3)
    if len(jets) < 3:
        return np.nan, int(len(jets))
    axes = [(float(j.eta), float(j.phi)) for j in jets]
    d = [np.hypot(axes[a][0] - axes[b][0], axes[a][1] - axes[b][1])
         for a in range(3) for b in range(a + 1, 3)]
    return float(min(d)), 3


def main() -> None:
    z = np.load(EXP / "prototype_distance_evolution.npz")
    labels = z["labels"].astype(int)
    preds = z["preds"].astype(int)
    bin_idx = z["bin_idx"].astype(int)
    tau32_all = z["tau32"].astype(np.float64)

    feats = pd.read_parquet(EXP / "test_features.parquet")
    from arcefn.data.loader import load_events_by_indices

    h5 = str(DATA_DIR / "test.h5")
    rng = np.random.default_rng(SEED)
    arms = {"top": 1, "qcd": 0}
    out = {
        "protocol": {
            "binning": "same 10 model-view arccos-distance bins as tab:phys-evol",
            "per_bin_cap": PER_BIN,
            "seed": SEED,
            "criterion": "tau32 < 0.5 and min pairwise subjet dR > 0.15",
            "note": ("capped subsample per bin for kt-exclusive-3 clustering cost; "
                     "bin membership itself uses the full 404k test set"),
        },
        "classes": {},
    }

    for arm, cval in arms.items():
        rows = []
        for b in range(10):
            pool = np.where((preds == cval) & (bin_idx == b))[0]
            take = rng.choice(pool, size=min(PER_BIN, len(pool)), replace=False)
            take.sort()
            evs = load_events_by_indices(h5, take, trim_padding=True)
            drs, ntaus = [], []
            for ev in evs:
                dr, nt = min_dr_and_ntau(ev)
                drs.append(dr)
                ntaus.append(nt)
            drs = np.asarray(drs)
            ok = np.isfinite(drs)
            resolved = ok & (tau32_all[take] < TAU32_CUT) & (drs > DR_CUT)
            rows.append({
                "bin": b,
                "n": int(len(take)),
                "min_dR_median": float(np.median(drs[ok])) if ok.any() else None,
                "min_dR_p16": float(np.percentile(drs[ok], 16)) if ok.any() else None,
                "min_dR_p84": float(np.percentile(drs[ok], 84)) if ok.any() else None,
                "frac_3_resolved": float(resolved.mean()),
                "frac_tau32_lt_half": float((tau32_all[take] < TAU32_CUT).mean()),
            })
            r = rows[-1]
            print("%-3s bin%d n=%d  minΔR %.3f [%.3f,%.3f]  frac3prong %.3f  frac τ32<.5 %.3f"
                  % (arm, b, r["n"], r["min_dR_median"], r["min_dR_p16"],
                     r["min_dR_p84"], r["frac_3_resolved"], r["frac_tau32_lt_half"]),
                  flush=True)
        out["classes"][arm] = {"n_total": int((preds == cval).sum()), "bins": rows}

    dst = EXP / "bin_prong_stats.json"
    dst.write_text(json.dumps(out, indent=2))
    print("wrote", dst)


if __name__ == "__main__":
    main()
