"""Ordering check for the 2-D ablation checkpoint (seed 42, inference artifacts only).

Reuses the cached full-test embeddings (experiments/ablation_dim_2/embeddings.npz)
and test_features.parquet; centers come from the checkpoint via the repo loader.
Reports: accuracy, per-arm 10-bin Spearman (bin index vs bin-mean Mass/Tau32),
and per-stratum per-event Spearman (distance-to-own vs Mass/Tau32) for TP/TN.
"""
import arcefn  # noqa: F401  (must precede pandas/pyarrow-sensitive imports)
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from arcefn.utils.model_loading import load_model_from_dir

ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "experiments/ablation_dim_2/embeddings.npz")
E, y = d["embeddings"].astype(np.float64), d["labels"].astype(int)
model = load_model_from_dir(ROOT / "experiments/ablation_dim_2")
try:
    centers = model.arcface_head.class_centers.detach().cpu().numpy()
except AttributeError:
    centers = model.class_centers.detach().cpu().numpy()
cn = centers / np.linalg.norm(centers, axis=1, keepdims=True)
xn = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-10)
cos = np.clip(xn @ cn.T, -1.0, 1.0)
preds = (cos[:, 1] > cos[:, 0]).astype(int)
acc = float((preds == y).mean())
d_top, d_qcd = np.arccos(cos[:, 1]), np.arccos(cos[:, 0])
own = np.where(preds == 1, d_top, d_qcd)

feat = pd.read_parquet(ROOT / "experiments/robustness_s16_m05/test_features.parquet")
mass = feat["Mass"].to_numpy(float)
tau32 = feat["Tau32"].to_numpy(float)
assert np.array_equal(feat["label"].to_numpy().astype(int), y)

out = {"accuracy": acc, "arms": {}, "strata": {}}
for arm, pv in (("pred_top", 1), ("pred_qcd", 0)):
    sel = preds == pv
    edges = np.quantile(own[sel], np.linspace(0, 1, 11)); edges[-1] += 1e-9
    idx = np.clip(np.digitize(own[sel], edges) - 1, 0, 9)
    bidx = np.arange(10, dtype=float)
    rec = {}
    for name, col in (("mass", mass), ("tau32", tau32)):
        means = np.array([col[sel][idx == b].mean() for b in range(10)])
        rec[name] = float(spearmanr(bidx, means).statistic)
    out["arms"][arm] = rec
for sname, (pv, tv) in {"TP": (1, 1), "TN": (0, 0), "FP": (1, 0), "FN": (0, 1)}.items():
    m = (preds == pv) & (y == tv)
    out["strata"][sname] = {
        "n": int(m.sum()),
        "mass": float(spearmanr(own[m], mass[m]).statistic),
        "tau32": float(spearmanr(own[m], tau32[m]).statistic),
    }

dest = ROOT / "experiments/ablation_dim_2/dim2_ordering_check.json"
dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
print("saved", dest)
