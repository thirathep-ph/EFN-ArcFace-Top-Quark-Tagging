"""Decisive 2-parameter fair null: keep gamma = 43.61 deg, sample the orientation freely.

The 1-parameter nulls failed:
  - fixed gamma on a great circle  -> fracTop unreachable (0/1500)
  - solve gamma to match fracTop   -> gamma collapses to 2.5 deg (degenerate=True)

This null keeps the learned prototype-prototype angle FIXED at 43.61 deg and samples the
orientation in the full embedding space: draw a random unit w'_q, then w'_t at exactly
gamma from it in a random perpendicular direction. Two free parameters (orientation),
gamma preserved. Then accept only draws whose fracTop matches the learned 0.522 within
FT_TOL.

If fraction-matched draws exist AND accuracy/selectivity excess survives, the causal claim
is restored. If no draw matches, the null family is genuinely not identifiable.
"""
import json
import sys
from pathlib import Path

import arcefn  # noqa: F401  must precede pandas/pyarrow
import awkward  # noqa: F401
import numpy as np
import torch

try:
    import torch_directml  # noqa: F401  must precede torch.load for PrivateUse1 checkpoints
except ImportError:
    pass

from scipy.stats import spearmanr

from arcefn.utils.paths import EXPERIMENTS, CHECKPOINT, DATA_DIR

D = str(EXPERIMENTS / "robustness_s16_m05")
N_NULL = 4000
N_ATTEMPT = 20000
FT_TOL = 0.010
N_BINS = 10
SEED = 42

z = np.load(f"{D}/prototype_distance_evolution.npz", allow_pickle=True)
X = z["X_norm"].astype(np.float64)
lab = z["labels"].astype(int)
preds = z["preds"].astype(int)
mass = z["mass"].astype(float)
tau32 = z["tau32"].astype(float)

_ckpt = Path(CHECKPOINT).with_name("checkpoint_cpu.pt")
if not _ckpt.exists():
    _ckpt = Path(CHECKPOINT)
sd = torch.load(str(_ckpt), map_location="cpu", weights_only=False)
cc = sd["arcface_head.class_centers"].detach().cpu().numpy().astype(np.float64)
wq = cc[0] / np.linalg.norm(cc[0])
wt = cc[1] / np.linalg.norm(cc[1])
GAMMA = float(np.arccos(np.clip(wq @ wt, -1, 1)))
FT_LEARNED = float((preds == 1).mean())
ACC_LEARNED = float((preds == lab).mean())


def bin_stats(pred, sel, d_own):
    """rho of mass/tau32 vs bin index, plus selectivity, inside the POSITIVE arm."""
    if sel.sum() < 5000:
        return None
    d = d_own[sel]
    edges = np.quantile(d, np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-9
    idx = np.clip(np.digitize(d, edges) - 1, 0, N_BINS - 1)
    rt = rm = None
    bm = np.array([mass[sel][idx == b].mean() for b in range(N_BINS)])
    bt = np.array([tau32[sel][idx == b].mean() for b in range(N_BINS)])
    rm = float(spearmanr(np.arange(N_BINS), bm).correlation)
    rt = float(spearmanr(np.arange(N_BINS), bt).correlation)
    return rt, rm, abs(rt) - abs(rm)


def stats(w_q, w_t):
    cq, ct = X @ w_q, X @ w_t
    pred = (ct - cq > 0).astype(int)
    frac_top = float(pred.mean())
    acc = float((pred == lab).mean())
    sel = pred == 1
    d_own = np.where(pred == 1, np.arccos(np.clip(ct, -1, 1)), np.arccos(np.clip(cq, -1, 1)))
    b = bin_stats(pred, sel, d_own)
    if b is None:
        return None
    rt, rm, selv = b
    return {"acc": acc, "frac_top": frac_top, "abs_rt": abs(rt),
            "abs_rm": abs(rm), "sel": selv}


def unit(v):
    return v / np.linalg.norm(v)


def orth_basis(w):
    """Two orthonormal vectors perpendicular to w (dim 64, so plenty)."""
    rng = np.random.default_rng(SEED + hash(w.tobytes()) % 10000)
    a = unit(rng.standard_normal(len(w)))
    a = unit(a - (a @ w) * w)
    b = unit(np.cross(a, w) if len(w) == 3 else (rng.standard_normal(len(w))
              - (rng.standard_normal(len(w)) @ w) * w))
    b = unit(b - (b @ w) * w - (b @ a) * a)
    return a, b


rng = np.random.default_rng(SEED)
learned = stats(wq, wt)

matched = []
attempts = 0
while len(matched) < N_NULL and attempts < N_ATTEMPT:
    attempts += 1
    w_q = unit(rng.standard_normal(X.shape[1]))
    perp = unit(rng.standard_normal(X.shape[1]))
    perp = unit(perp - (perp @ w_q) * w_q)
    w_t = np.cos(GAMMA) * w_q + np.sin(GAMMA) * perp
    s = stats(w_q, w_t)
    if s is None:
        continue
    if abs(s["frac_top"] - FT_LEARNED) <= FT_TOL:
        matched.append(s)

out = {
    "protocol": f"2-parameter fair null: gamma fixed at learned {np.degrees(GAMMA):.2f} deg, "
                f"orientation of (w_q,w_t) sampled freely in R^64, accept if "
                f"|fracTop - {FT_LEARNED:.4f}| <= {FT_TOL}. n_target={N_NULL}.",
    "learned": {"acc": ACC_LEARNED, "frac_top": FT_LEARNED,
                "gamma_deg": float(np.degrees(GAMMA)), **(learned or {})},
    "attempts": attempts,
    "n_matched": len(matched),
    "identifiable": bool(len(matched) >= 50),
}
if matched:
    arr = {k: np.array([m[k] for m in matched]) for k in matched[0]}
    out["null"] = {f"{k}_{s}": float(getattr(np, s)(arr[k])) for k in arr for s in ("mean", "max", "min")}
    out["p_acc"] = float((arr["acc"] >= ACC_LEARNED).mean())
    out["p_abs_rt"] = float((arr["abs_rt"] >= learned["abs_rt"]).mean())
    out["p_sel"] = float((arr["sel"] >= learned["sel"]).mean())

with open(f"{D}/causal_null_2param.json", "w") as f:
    json.dump(out, f, indent=2)

print(json.dumps(out, indent=2))
print("saved causal_null_2param.json")
