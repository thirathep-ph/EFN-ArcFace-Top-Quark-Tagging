"""Fraction-matched null: for each random azimuth u, solve gamma so that
fracTop equals the learned value.  This is the only null that controls the
class-balance confound.

If the required gamma collapses toward 0, the matched null is degenerate:
fracTop and the prototype-prototype angle are coupled by the data geometry,
so the comparison is not identifiable and must be reported as such.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

D = Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05"
try:
    import torch_directml  # noqa: F401
except ImportError:
    pass

z = np.load(D / "prototype_distance_evolution.npz")
X = z["X_norm"].astype(np.float64)
lab = z["labels"].astype(int)
mass = z["mass"].astype(float)
tau32 = z["tau32"].astype(float)
zg = z["zg"].astype(float)
nC = z["n_constituents"].astype(float)

_ckpt = D / "checkpoint_cpu.pt"
if not _ckpt.exists():
    _ckpt = D / "checkpoint.pt"
sd = torch.load(str(_ckpt), map_location="cpu", weights_only=False)
cc = sd["arcface_head.class_centers"].detach().cpu().numpy().astype(np.float64)
wq = cc[0] / np.linalg.norm(cc[0])
wt = cc[1] / np.linalg.norm(cc[1])
gamma0 = float(np.arccos(np.clip(wq @ wt, -1, 1)))
N_BINS = 10


def nrm(v):
    return v / np.linalg.norm(v)


def frac_top(w_top):
    return float(((X @ w_top - X @ wq) > 0).mean())


def stats(w_top):
    cos_t = X @ w_top
    cos_q = X @ wq
    pred = (cos_t - cos_q > 0).astype(int)
    acc = float((pred == lab).mean())
    sel = pred == 1
    if sel.sum() < 5000:
        return None
    d = np.arccos(np.clip(cos_t[sel], -1, 1))
    edges = np.quantile(d, np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-9
    idx = np.clip(np.digitize(d, edges) - 1, 0, N_BINS - 1)
    rho = {}
    for nm, v in (("mass", mass[sel]), ("tau32", tau32[sel]),
                  ("zg", zg[sel]), ("n_const", nC[sel])):
        means = np.array([v[idx == b].mean() for b in range(N_BINS)])
        rho[nm] = float(spearmanr(np.arange(N_BINS), means).correlation)
    return dict(acc=acc, frac_top=float(sel.mean()), n=int(sel.sum()), rho=rho)


L = stats(wt)
ft_target = L["frac_top"]
print("learned:", round(L["acc"], 4), round(L["frac_top"], 3),
      "gamma=%.2f deg" % np.degrees(gamma0),
      {k: round(v, 3) for k, v in L["rho"].items()})

rng = np.random.default_rng(42)
B = rng.normal(size=(X.shape[1], X.shape[1]))
B -= np.outer(wq, wq @ B)
Q, _ = np.linalg.qr(B)
Q = Q[:, : X.shape[1] - 1]

# fracTop is monotone increasing in gamma for fixed azimuth.
GAMMA_GRID = np.radians(np.linspace(0.5, 179.5, 180))

rows = []
for i in range(200):
    u = nrm(Q @ rng.normal(size=Q.shape[1]))
    fts = np.array([frac_top(nrm(np.cos(g) * wq + np.sin(g) * u))
                    for g in GAMMA_GRID])
    # find gamma minimizing |fracTop - target| (no interpolation: grid is fine)
    j = int(np.argmin(np.abs(fts - ft_target)))
    g_match = GAMMA_GRID[j]
    w = nrm(np.cos(g_match) * wq + np.sin(g_match) * u)
    s = stats(w)
    if s:
        s["gamma_deg"] = float(np.degrees(g_match))
        rows.append(s)

print(f"\nfraction-matched nulls: {len(rows)}/200")
g = np.array([s["gamma_deg"] for s in rows])
at = np.array([s["acc"] for s in rows])
ft = np.array([s["frac_top"] for s in rows])
rt = np.array([s["rho"]["tau32"] for s in rows])
rm = np.array([s["rho"]["mass"] for s in rows])
seln = np.abs(rt) - np.abs(rm)
sell = abs(L["rho"]["tau32"]) - abs(L["rho"]["mass"])

print(f"matched gamma  mean={g.mean():.2f} median={np.median(g):.2f} "
      f"max={g.max():.2f} deg  (learned {np.degrees(gamma0):.2f})")
print(f"matched fracTop mean={ft.mean():.3f} [{ft.min():.3f},{ft.max():.3f}] "
      f"(target {ft_target:.3f})")
print(f"null acc       mean={at.mean():.4f} max={at.max():.4f} "
      f"(learned {L['acc']:.4f})")
print(f"null |rho_tau32| mean={np.abs(rt).mean():.3f} max={np.abs(rt).max():.3f} "
      f"(learned {abs(L['rho']['tau32']):.3f})")
print(f"null |rho_mass|  mean={np.abs(rm).mean():.3f} min={np.abs(rm).min():.3f} "
      f"(learned {abs(L['rho']['mass']):.3f})")
print(f"null selectivity mean={seln.mean():+.3f} max={seln.max():+.3f} "
      f"(learned {sell:+.3f})")
print(f"beat learned acc: {int((at >= L['acc']).sum())}/{len(at)}  "
      f"p={(at >= L['acc']).mean():.4f}")
print(f"beat learned |rt|: {int((np.abs(rt) >= abs(L['rho']['tau32'])).sum())}/{len(rt)}")
print(f"beat learned sel:  {int((seln >= sell).sum())}/{len(seln)}  "
      f"p={(seln >= sell).mean():.4f}")

out = dict(
    gamma_learned_deg=float(np.degrees(gamma0)),
    ft_target=float(ft_target),
    n_null=int(len(rows)),
    matched_gamma=dict(mean=float(g.mean()), median=float(np.median(g)),
                       max=float(g.max())),
    null=dict(
        acc_mean=float(at.mean()), acc_max=float(at.max()),
        frac_top_mean=float(ft.mean()),
        abs_rt_mean=float(np.abs(rt).mean()), abs_rt_max=float(np.abs(rt).max()),
        abs_rm_mean=float(np.abs(rm).mean()),
        sel_mean=float(seln.mean()), sel_max=float(seln.max()),
    ),
    p_acc=float((at >= L["acc"]).mean()),
    p_abs_rt=float((np.abs(rt) >= abs(L["rho"]["tau32"])).mean()),
    p_sel=float((seln >= sell).mean()),
    degenerate=bool(np.median(g) < 5.0),
)
(D / "causal_null_fracmatched.json").write_text(json.dumps(out, indent=2),
                                                encoding="utf-8")
print("\nwrote causal_null_fracmatched.json")
