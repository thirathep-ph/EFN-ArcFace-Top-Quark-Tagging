"""DGLAP exponent as a function of the model's own coordinate (arccos prototype distance).

The existing T/F DGLAP fit groups jets by prediction status (TP/TN/FP/FN) --
that grouping would exist for any classifier. This script instead bins jets by
the 10 quantile bins of arccos distance to the learned class prototype, i.e.
the coordinate that IS the model's decision rule and the paper's central claim.

Bounded fit P(z_g) = A z_g^alpha (1-z_g)^beta, alpha in [-2,0], beta >= 0,
same as compute_tpfp_dglap.py for comparability.

Output: experiments/robustness_s16_m05/dglap_by_distance.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXP = ROOT / "experiments"
OUT = EXP / "robustness_s16_m05" / "dglap_by_distance.json"
N_BINS = 10


def ap_power_law(zg, A, alpha, beta):
    return A * np.power(np.clip(zg, 1e-10, 1-1e-10), alpha) * np.power(np.clip(1-zg, 1e-10, 1-1e-10), beta)


def fit_bounded(zg, z_cut=0.1, z_max=0.5, n_bins=20):
    valid = zg[(zg > z_cut) & (zg < z_max)]
    if len(valid) < 50:
        return {"A": None, "alpha": None, "beta": None, "r2": None, "n": int(len(valid))}
    hist, edges = np.histogram(valid, bins=n_bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    popt, _ = curve_fit(ap_power_law, centers, hist,
                        p0=[1.0, -1.0, 0.0], bounds=([0.0, -2.0, 0.0], [100.0, 0.0, 10.0]),
                        maxfev=20000)
    pred = ap_power_law(centers, *popt)
    ss = 1 - np.sum((hist - pred)**2) / np.sum((hist - hist.mean())**2)
    return {"A": float(popt[0]), "alpha": float(popt[1]), "beta": float(popt[2]),
            "r2": float(ss), "n": int(len(valid))}


def main():
    emb = np.load(EXP / "robustness_s16_m05" / "embeddings.npz")
    X = emb["embeddings"].astype(np.float32)
    labels = emb["labels"].astype(int)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    import torch
    try:
        import torch_directml
        _map, _path = torch_directml.device(), EXP / "robustness_s16_m05" / "checkpoint.pt"
    except ImportError:
        _map, _path = "cpu", EXP / "robustness_s16_m05" / "checkpoint_cpu.pt"
    sd = torch.load(_path, map_location=_map, weights_only=True)
    cc = sd["arcface_head.class_centers"].detach().cpu().numpy()
    cc = cc / (np.linalg.norm(cc, axis=1, keepdims=True) + 1e-10)
    preds = np.argmax(Xn @ cc.T, axis=1)  # model-view arm

    import pyarrow.parquet as pq
    t = pq.read_table(EXP / "robustness_s16_m05" / "test_features.parquet", columns=["zg"])
    zg_all = t.column("zg").to_numpy(zero_copy_only=False).astype(float)

    out = {}
    for cls in (0, 1):
        cname = "qcd" if cls == 0 else "top"
        m = preds == cls
        cos = np.clip(Xn[m] @ cc[cls], -1, 1)
        dist = np.arccos(cos)
        edges = np.quantile(dist, np.linspace(0, 1, N_BINS+1)); edges[0] -= 1e-9
        bid = np.clip(np.searchsorted(edges[1:], dist, side="right"), 0, N_BINS-1)
        zg_cls = zg_all[m]
        bins = []
        for b in range(N_BINS):
            fit = fit_bounded(zg_cls[bid == b])
            bins.append({"bin": b, "dist_mean": float(dist[bid == b].mean()), **fit})
        out[cname] = bins
        print(cname, [(b["bin"], round(b["alpha"], 3) if b["alpha"] is not None else None,
                       round(b["r2"], 3) if b["r2"] is not None else None) for b in bins])
    OUT.write_text(json.dumps(out, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
