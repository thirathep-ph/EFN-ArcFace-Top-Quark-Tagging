"""CosLinear prototype-distance evolution with 10 bins, PER PREDICTED CLASS.

Mirror of prototype_distance_evolution_10bin.py (ArcFace) for the CosLinear
baseline (same nearest-prototype inference rule, m=0), so the two heads can be
compared on the identical binning statistic. Inference only, seed-42
checkpoint over the canonical 404k test set.

Validation gates inside: accuracy and ladder rhos must match
experiments/seed_replication_physics.json (coslinear_seed42).
Output: experiments/robustness_s16_m05/coslinear_distance_evolution_10bin.json
"""
import arcefn  # noqa: F401  (must precede awkward-sensitive imports)
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "seedrep", ROOT / "scripts/analysis/compute_seed_replication_physics.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

D = M.CANON
CKPT = M.EXP / "baselines_coslinear_seed_42" / "checkpoint.pt"
N_BINS = 10


def main():
    _dev = M.get_device()
    device = _dev[0] if isinstance(_dev, tuple) else _dev
    print("device:", device, flush=True)
    feat = pd.read_parquet(D / "test_features.parquet")
    model, centers = M.load_model("coslinear", CKPT, device)
    emb, labels = M.infer(model, "coslinear", device)
    assert np.array_equal(labels, feat["label"].to_numpy().astype(int)), "label order mismatch"

    cn = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    xn = emb.astype(np.float64) / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    cos = np.clip(xn @ cn.T, -1.0, 1.0)
    score = cos[:, 1] - cos[:, 0]
    preds = (score > 0).astype(int)
    acc = float((preds == labels).mean())
    print(f"accuracy={acc:.6f}", flush=True)

    VARS = {
        "mass": feat["Mass"].to_numpy(float),
        "tau32": feat["Tau32"].to_numpy(float),
        "zg": feat["zg"].to_numpy(float),
        "theta_g": feat["theta_g"].to_numpy(float),
        "n_const": feat["Mult"].to_numpy(float),
        "mSD": feat["mSD"].to_numpy(float),
    }
    fail = VARS["zg"] < 0
    d_top, d_qcd = np.arccos(cos[:, 1]), np.arccos(cos[:, 0])

    out = {"protocol": {"n_bins": N_BINS, "binning": "equal-frequency of "
                       "distance to the predicted class prototype, computed "
                       "within each predicted class over all events",
                       "model": "CosLinear seed 42 (m=0, same inference rule as ArcFace)",
                       "softdrop_failures_excluded_from_zg_theta_g_msd_n": int(fail.sum()),
                       "n_events": int(len(labels)), "accuracy": acc},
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
        bidx = np.array([r["bin"] for r in rows], float)
        rho = {k: float(spearmanr(bidx, [r[k] for r in rows]).statistic)
               for k in ("mass", "tau32", "zg", "theta_g", "n_const")}
        rho["frac_correct"] = float(spearmanr(bidx, [r["frac_correct"] for r in rows]).statistic)
        out["classes"][cname] = {
            "n_total": int(sel.sum()), "purity": float(purity.mean()),
            "dist_own_mean": float(own.mean()), "dist_own_std": float(own.std()),
            "bin_edges": [float(e) for e in edges], "bins": rows,
            "spearman_across_bins": rho}

    # validation against seed_replication_physics.json coslinear_seed42 ladder
    ref = json.load(open(M.EXP / "seed_replication_physics.json"))["models"]["coslinear_seed42"]
    ok = abs(acc - ref["accuracy"]) < 1e-6
    for arm, key in (("top", "pred_top"), ("qcd", "pred_qcd")):
        for var in ("mass", "tau32"):
            got = out["classes"][arm]["spearman_across_bins"][var]
            want = ref["ladder_rho"][key][var]
            ok &= abs(got - want) < 1e-9
            print(f"  {arm} {var}: got {got:+.4f} vs ref {want:+.4f}", flush=True)
    print("accuracy:", acc, "vs ref", ref["accuracy"], flush=True)

    dest = D / "coslinear_distance_evolution_10bin.json"
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", dest, "| validation OK:", ok, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
