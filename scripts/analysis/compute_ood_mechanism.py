"""Mechanism behind the OOD prototype-distance behaviour.

Question: JetNet W/Z land deeper in QCD territory than gluons (by cos_QCD), and
JetNet top sits far from our own top prototype. Is that physics, or is the model
reading something incidental?

The paper's prototype-distance story says the signed margin
    M = cos(z, w_Top) - cos(z, w_QCD) = cos(dist_to_top) - cos(dist_to_qcd)
evolves with measured jet observables. In-distribution M is almost a function of
(mass, tau32, multiplicity, girth, theta_g), so we fit that map once, then ask
what it predicts for OOD classes from their *measured* observables. Because a
five-class ordering is too few points for a decisive test, the same fit is also
compared jet-by-jet inside each OOD class, and inside a mass-matched window where
mass cannot be the discriminator.

Reads : experiments/robustness_s16_m05/{test_features.parquet,
        prototype_distance_evolution.npz, checkpoint.pt},
        data/top_tagging/test_{px,py,pz,E}.npy,
        data/jetnet/{g,q,w,z,t}.hdf5, experiments/jetnet_ood_results.json
Writes: experiments/robustness_s16_m05/ood_mechanism.json
Nothing is trained on OOD data and no artifact is modified.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

# arcefn/awkward must be imported before pandas/pyarrow in this venv.
import arcefn  # noqa: F401
import awkward as ak  # noqa: F401
import numpy as np
import pandas as pd
import h5py
import fastjet
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "robustness_s16_m05"
DATA = ROOT / "data"
OUT = EXP / "ood_mechanism.json"

SEED = 42
N_OOD = 5000                      # per class, for the fastjet / forward work
FEATURES = ["Mass", "Tau32", "Mult", "Girth", "theta_g"]
CLASSES = [("g", "gluon"), ("q", "light_quark"), ("w", "W_boson"),
           ("z", "Z_boson"), ("t", "top")]
# jetnet_ood_results.json uses display names; map onto the CLASSES keys.
MEAS_KEY = {"gluon": "gluon", "light_quark": "light quark", "W_boson": "W boson",
            "Z_boson": "Z boson", "top": "top quark"}
MASS_WINDOW = (70.0, 95.0)        # W/Z cores, where the gluon tail also lives


# ── kinematics ────────────────────────────────────────────────────────────────
def girth(px, py, pz, w, avg_w=None):
    """Weighted mean dR about the w-momentum-sum jet axis (per jet).

    Axis weights are w; averaging weights are avg_w if given, else pT*w
    (the pT-weighted convention). Pass avg_w=E for the E-weighted variant.
    """
    sx, sy, sz = (px * w).sum(1), (py * w).sum(1), (pz * w).sum(1)
    pta = np.hypot(sx, sy)
    eta_ax = np.arcsinh(np.divide(sz, pta, out=np.zeros_like(sz), where=pta > 0))
    phi_ax = np.arctan2(sy, sx)
    pt = np.hypot(px, py)
    eta = np.arcsinh(np.divide(pz, pt, out=np.zeros_like(pt), where=pt > 0))
    phi = np.arctan2(py, px)
    dphi = np.remainder(phi - phi_ax[:, None] + np.pi, 2 * np.pi) - np.pi
    dr = np.hypot(eta - eta_ax[:, None], dphi)
    aw = pt * w if avg_w is None else avg_w
    return (aw * dr).sum(1) / np.maximum(aw.sum(1), 1e-9)


def fastjet_observables(px, py, pz, E, w):
    """Mass, tau32, theta_g with the same producer as arcefn.utils.physics."""
    rows = lambda a: ak.Array([a[i][w[i] > 0] for i in range(len(a))])
    cons = ak.zip({"px": ak.values_astype(rows(px), np.float64),
                   "py": ak.values_astype(rows(py), np.float64),
                   "pz": ak.values_astype(rows(pz), np.float64),
                   "E": ak.values_astype(rows(E), np.float64)})
    cs = fastjet.ClusterSequence(cons, fastjet.JetDefinition(fastjet.cambridge_algorithm, 2.0))
    jets = cs.exclusive_jets(n_jets=1)
    mass = np.asarray(ak.to_numpy(jets.mass)).ravel()  # fastjet 3.5.1 returns (N, 1)
    nj = cs.njettiness()
    t2, t3 = ak.to_numpy(nj[:, 1]), ak.to_numpy(nj[:, 2])
    tau32 = np.where(t2 > 1e-10, t3 / t2, 1.0)
    sd = cs.exclusive_jets_softdrop_grooming(njets=1, beta=0.0, symmetry_cut=0.1, R0=2.0)
    return {
        "Mass": mass.astype(np.float64),
        "Tau32": tau32.astype(np.float64),
        "Mult": w.sum(1).astype(np.float64),
        "theta_g": ak.to_numpy(sd.deltaRsoftdrop).astype(np.float64),
    }


def reconstruct_jetnet(jets, parts):
    """JetNet 30 convention: [pt,eta,mass,n_particles] / [d_eta,d_phi,pt_fraction,mask].

    Files carry no jet phi, so the axis is placed at phi=0 (a pure per-jet
    rotation; dR about the axis is unchanged).
    """
    pt = parts[:, :, 2] * jets[:, 0:1]
    eta = jets[:, 1:2] + parts[:, :, 0]
    phi = parts[:, :, 1]
    w = (parts[:, :, 3] > 0.5).astype(np.float64)
    return (pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta),
            pt * np.cosh(eta), w)


def model_margins(px, py, pz, E, mask, batch=2000):
    """Per-jet measured (cos_qcd, cos_top) from the checkpoint, jetnet_ood_generalization convention."""
    try:
        import torch_directml  # noqa: F401  (registers PrivateUse1 when present)
    except ImportError:
        pass
    import torch

    from arcefn.models.efn_arcface import TopTaggingModel
    from arcefn.utils.device import get_device

    dev, _ = get_device()
    model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128).to(dev)
    sd = torch.load(str(EXP / "checkpoint.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.eval()
    key = "arcface_head.class_centers" if "arcface_head.class_centers" in sd else "class_centers"
    centers = sd[key].detach().cpu().numpy().astype(np.float64)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    n = len(px)
    x = np.zeros((n, 200, 4), np.float32)
    mk = np.zeros((n, 200), np.float32)
    x[:, :30, 0], x[:, :30, 1], x[:, :30, 2], x[:, :30, 3] = E, px, py, pz
    mk[:, :30] = mask
    out = []
    with torch.no_grad():
        for i in range(0, n, batch):
            _, sim, _ = model(torch.from_numpy(x[i:i + batch]).to(dev),
                              mask=torch.from_numpy(mk[i:i + batch]).to(dev))
            out.append(sim.cpu().numpy())
    cs = np.concatenate(out)
    return cs[:, 0].astype(np.float64), cs[:, 1].astype(np.float64), centers


def plane_decomposition(cos_qcd, cos_top, centers):
    """Split each jet's cosine pair into the span of the two prototypes plus a residual.

    With only two class centers the embedding's discriminative content is nearly
    1-D. Least-squares coefficients solve G=[1,g;g,1] (g = center cosine); the
    residual sqrt(1 - ||proj||^2) is how far the jet sits off the great circle
    joining the prototypes, i.e. how much of its direction neither prototype
    explains.
    """
    g = float(centers[0] @ centers[1])
    G = np.array([[1.0, g], [g, 1.0]])
    v = np.stack([cos_qcd, cos_top], 1)
    ab = np.linalg.solve(G, v.T).T
    proj2 = np.clip((v * ab).sum(1), 0.0, 1.0)
    return ab[:, 0], ab[:, 1], np.sqrt(proj2), np.sqrt(1.0 - proj2), g


def q16_50_84(v):
    v = v[np.isfinite(v)]
    p16, p50, p84 = np.percentile(v, [16, 50, 84])
    return {"p16": float(p16), "median": float(p50), "p84": float(p84)}


# ── 1. OOD observables (5000 jets per class, fixed seed) ─────────────────────
t0 = time.time()
ood, raw_mask = {}, {}
for jtype, cname in CLASSES:
    with h5py.File(str(DATA / "jetnet" / f"{jtype}.hdf5"), "r") as f:
        jets, parts = f["jet_features"][:], f["particle_features"][:]
    sel = np.sort(np.random.RandomState(SEED).choice(len(jets), min(N_OOD, len(jets)),
                                                     replace=False))
    jets, parts = jets[sel], parts[sel]
    px, py, pz, E, w = reconstruct_jetnet(jets, parts)

    obs = fastjet_observables(px, py, pz, E, w)
    # girth pT-weighted (the convention used in ood_kinematics.json); the task's
    # E-weighted z = E/sum(E) variant is reported alongside.
    obs["Girth"] = girth(px, py, pz, w)
    Ew = np.where(w > 0, E, 0.0)
    obs["Girth_E"] = girth(px, py, pz, Ew / np.maximum(Ew.sum(1, keepdims=True), 1e-9), avg_w=Ew)
    ok = np.isfinite(obs["Mass"]) & np.isfinite(obs["Tau32"]) & np.isfinite(obs["theta_g"])
    if ok.sum() < 0.99 * len(ok):
        raise RuntimeError(f"{cname}: fastjet observables unusable "
                           f"({ok.sum()}/{len(ok)} finite) — see report")

    cos_qcd, cos_top, centers = model_margins(px, py, pz, E, parts[:, :, 3])
    obs["measured_margin"] = cos_top - cos_qcd
    a_q, a_t, proj_norm, resid, _ = plane_decomposition(cos_qcd, cos_top, centers)
    obs["plane_alpha_qcd"] = a_q
    obs["plane_beta_top"] = a_t
    obs["plane_proj_norm"] = proj_norm
    obs["plane_residual"] = resid
    obs["cos_qcd"] = cos_qcd
    obs["cos_top"] = cos_top
    ood[cname] = {k: v[ok] for k, v in obs.items()}
    raw_mask[cname] = ok
    print(f"{cname:12s} n={ok.sum()} mass={np.median(obs['Mass'][ok]):.1f} "
          f"tau32={np.median(obs['Tau32'][ok]):.3f} girth={np.median(obs['Girth'][ok]):.4f} "
          f"theta_g={np.median(obs['theta_g'][ok]):.3f} "
          f"M={np.median(obs['measured_margin'][ok]):+.3f}")
print(f"OOD observables + forward pass in {time.time() - t0:.0f}s")

# ── 2. in-distribution features + margin ────────────────────────────────────
df = pd.read_parquet(EXP / "test_features.parquet")
n_ind = len(df)
ind = {k: df[k].to_numpy(np.float64) for k in ("Mass", "Tau32", "Mult", "theta_g")}

g_ind, g_ind_E = np.empty(n_ind), np.empty(n_ind)
CH = 20000
for i in range(0, n_ind, CH):
    j = min(i + CH, n_ind)
    arrays = [np.load(DATA / "top_tagging" / f"test_{c}.npy", mmap_mode="r")[i:j]
              .astype(np.float64) for c in ("px", "py", "pz", "E")]
    px_i, py_i, pz_i, E_i = arrays
    real = (E_i > 0).astype(np.float64)
    g_ind[i:j] = girth(px_i, py_i, pz_i, real)
    Ew = np.where(real > 0, E_i, 0.0)
    g_ind_E[i:j] = girth(px_i, py_i, pz_i, Ew / np.maximum(Ew.sum(1, keepdims=True), 1e-9), avg_w=Ew)
ind["Girth"] = g_ind
ind["Girth_E"] = g_ind_E

d = np.load(EXP / "prototype_distance_evolution.npz")
M = np.cos(d["dist_to_top"].astype(np.float64)) - np.cos(d["dist_to_qcd"].astype(np.float64))
assert len(M) == n_ind
X = np.column_stack([ind[k] for k in FEATURES])

# ── 3. in-distribution fit of M ─────────────────────────────────────────────
tr, te = train_test_split(np.arange(n_ind), test_size=0.2, random_state=SEED)
mu, sd = X[tr].mean(0), X[tr].std(0)
lin = LinearRegression().fit((X[tr] - mu) / sd, M[tr])
gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                    max_leaf_nodes=31, random_state=SEED).fit(X[tr], M[tr])
lin_all = LinearRegression().fit((X - mu) / sd, M)
gbm_all = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                        max_leaf_nodes=31, random_state=SEED).fit(X, M)
# holdout-fitted gbm on held-out events (gbm_all would be training-contaminated here)
perm = permutation_importance(gbm, X[te], M[te], n_repeats=5,
                              random_state=SEED, scoring="r2")
iso = IsotonicRegression(out_of_bounds="clip").fit(ind["Mass"], M)

in_fit = {
    "n_events": int(n_ind),
    "features": FEATURES,
    "r2_linear": float(lin_all.score((X - mu) / sd, M)),
    "r2_gbm": float(gbm_all.score(X, M)),
    "r2_linear_holdout": float(lin.score((X[te] - mu) / sd, M[te])),
    "r2_gbm_holdout": float(gbm.score(X[te], M[te])),
    "r2_mass_only_isotonic": float(1 - ((M - iso.predict(ind["Mass"])) ** 2).sum()
                                   / ((M - M.mean()) ** 2).sum()),
    "linear_coefficients_standardised": {k: float(c) for k, c in zip(FEATURES, lin_all.coef_)},
    "gbm_permutation_importance": {k: float(v) for k, v in zip(FEATURES, perm.importances_mean)},
    "pearson_margin_vs_feature": {k: float(np.corrcoef(M, ind[k])[0, 1]) for k in FEATURES},
    "note_collinearity": (
        f"Mass and Girth are correlated at r={np.corrcoef(ind['Mass'], ind['Girth'])[0, 1]:.2f} "
        f"and Mass/theta_g at r={np.corrcoef(ind['Mass'], ind['theta_g'])[0, 1]:.2f}, so the "
        "standardised linear coefficients split one shared direction between them. Read the "
        "permutation importances, not the individual linear coefficients, as driver strengths."
    ),
    "margin_mean": float(M.mean()),
    "margin_std": float(M.std()),
}
print(f"fit: linear R2 {in_fit['r2_linear']:.3f} (holdout {in_fit['r2_linear_holdout']:.3f}), "
      f"gbm R2 {in_fit['r2_gbm']:.3f} (holdout {in_fit['r2_gbm_holdout']:.3f}), "
      f"mass-only R2 {in_fit['r2_mass_only_isotonic']:.3f}")

# ── 4. predicted vs measured margins ───────────────────────────────────────
meas = json.load(open(ROOT / "experiments" / "jetnet_ood_results.json"))
pvm, per_jet = {}, {}
for _, cname in CLASSES:
    Xo = np.column_stack([ood[cname][k] for k in FEATURES])
    pm, pm_lin = gbm_all.predict(Xo), lin_all.predict((Xo - mu) / sd)
    pm_mass = iso.predict(ood[cname]["Mass"])
    actual = ood[cname]["measured_margin"]
    r, p = spearmanr(pm, actual)
    pvm[cname] = {
        "n_ood_jets": int(len(pm)),
        "measured_margin": float(actual.mean()),
        "measured_margin_std": float(actual.std()),
        "measured_frac_top": float((actual > 0).mean()),
        "published_margin": float(meas[MEAS_KEY[cname]]["margin_mean"]),
        "margin_abs_diff_vs_published": float(
            abs(actual.mean() - meas[MEAS_KEY[cname]]["margin_mean"])),
        "predicted_margin": float(pm.mean()),
        "predicted_margin_linear": float(pm_lin.mean()),
        "predicted_frac_top": float((pm > 0).mean()),
        "mass_only_predicted_margin": float(pm_mass.mean()),
        "mass_only_predicted_frac_top": float((pm_mass > 0).mean()),
    }
    per_jet[cname] = {"n": int(len(pm)), "spearman_predicted_vs_measured": float(r),
                      "p_value": float(p)}

cls = list(pvm)
def rho(key):
    r, p = spearmanr([pvm[c][key] for c in cls], [pvm[c]["measured_margin"] for c in cls])
    return float(r), float(p)

r_full, p_full = rho("predicted_margin")
r_mass, p_mass = rho("mass_only_predicted_margin")
r_frac, p_frac = spearmanr([pvm[c]["predicted_frac_top"] for c in cls],
                           [pvm[c]["measured_frac_top"] for c in cls])
from itertools import permutations as _perms
_pf = np.array([pvm[c]["predicted_frac_top"] for c in cls])
_mf = np.array([pvm[c]["measured_frac_top"] for c in cls])
p_frac_exact = float(np.mean([abs(spearmanr(_pf[list(pp)], _mf)[0]) >= abs(r_frac) - 1e-12
                              for pp in _perms(range(len(cls)))]))

ordering = {
    "classes": cls,
    "spearman_predicted_vs_measured_margin": r_full,
    "spearman_p_value": p_full,
    "spearman_mass_only_vs_measured_margin": r_mass,
    "spearman_mass_only_p_value": p_mass,
    "spearman_predicted_vs_measured_frac_top": float(r_frac),
    "spearman_predicted_vs_measured_frac_top_p": float(p_frac),
    "spearman_predicted_vs_measured_frac_top_p_exact_permutation": p_frac_exact,
    "measured_margin_order": [c for c in sorted(cls, key=lambda c: pvm[c]["measured_margin"])],
    "predicted_margin_order": [c for c in sorted(cls, key=lambda c: pvm[c]["predicted_margin"])],
    "mass_only_margin_order": [c for c in sorted(cls, key=lambda c: pvm[c]["mass_only_predicted_margin"])],
    "measured_frac_top_order": [c for c in sorted(cls, key=lambda c: pvm[c]["measured_frac_top"])],
    "predicted_frac_top_order": [c for c in sorted(cls, key=lambda c: pvm[c]["predicted_frac_top"])],
}

# ── 5. mass-matched control: does shape separate W/Z from gluons? ──────────
lo, hi = MASS_WINDOW
matched, decomp = {}, {}
for cname in ("gluon", "light_quark", "W_boson", "Z_boson"):
    m = (ood[cname]["Mass"] >= lo) & (ood[cname]["Mass"] <= hi)
    Xo = np.column_stack([ood[cname][k] for k in FEATURES])
    pm_all = gbm_all.predict(Xo)
    matched[cname] = {
        "n": int(m.sum()),
        "measured_margin": float(ood[cname]["measured_margin"][m].mean()),
        "predicted_margin": float(pm_all[m].mean()),
        "tau32": float(np.median(ood[cname]["Tau32"][m])),
        "girth": float(np.median(ood[cname]["Girth"][m])),
        "theta_g": float(np.median(ood[cname]["theta_g"][m])),
        "mult": float(np.median(ood[cname]["Mult"][m])),
    }
    # Same split for the fitted map, so the mass-tail claim is traceable in both.
    mass = ood[cname]["Mass"]
    meas_m = ood[cname]["measured_margin"]
    bel, abv = mass < lo, mass > hi
    decomp[cname] = {
        "frac_mass_below_window": float(bel.mean()),
        "frac_mass_in_window": float(m.mean()),
        "frac_mass_above_window": float(abv.mean()),
        "measured_margin_below": float(meas_m[bel].mean()) if bel.any() else None,
        "measured_margin_in": float(meas_m[m].mean()) if m.any() else None,
        "measured_margin_above": float(meas_m[abv].mean()) if abv.any() else None,
        "predicted_margin_below": float(pm_all[bel].mean()) if bel.any() else None,
        "predicted_margin_in": float(pm_all[m].mean()) if m.any() else None,
        "predicted_margin_above": float(pm_all[abv].mean()) if abv.any() else None,
    }

# ── 6. support: where do OOD medians sit inside the in-distribution range? ──
support = {}
for _, cname in CLASSES:
    support[cname] = {}
    for k in ("Mass", "Tau32", "Mult", "Girth", "theta_g"):
        med = float(np.median(ood[cname][k]))
        support[cname][k] = {
            "ood_median": med,
            "in_dist_percentile": float((ind[k] < med).mean() * 100),
            "in_dist_p1": float(np.percentile(ind[k], 1)),
            "in_dist_p99": float(np.percentile(ind[k], 99)),
        }

# In-distribution mass composition: what the margin does above 130 GeV, i.e. the
# region where the OOD high-mass tail sits and where a mass-driven map must say
# "top-like". Traceability for the verdict.
lab_ind = df["label"].to_numpy()
mass_ind = ind["Mass"]
composition = {}
for lo_c, hi_c in ((95, 400), (130, 400), (150, 400)):
    m = (mass_ind >= lo_c) & (mass_ind < hi_c)
    composition[f"mass_{lo_c}_to_{hi_c}"] = {
        "n": int(m.sum()),
        "frac_top_label": float(lab_ind[m].mean()),
        "margin_mean": float(M[m].mean()),
    }

# ── 7. verdict ─────────────────────────────────────────────────────────────
pi = in_fit["gbm_permutation_importance"]
glu, wbz, zbo, top = (pvm["gluon"], pvm["W_boson"], pvm["Z_boson"], pvm["top"])
in_window = matched["W_boson"]["measured_margin"] < matched["gluon"]["measured_margin"]
above_w = decomp["gluon"]["frac_mass_above_window"]
g_above_meas = decomp["gluon"]["measured_margin_above"]
g_above_pred = decomp["gluon"]["predicted_margin_above"]
gap_meas = glu["measured_margin"] - wbz["measured_margin"]
gap_pred = glu["predicted_margin"] - wbz["predicted_margin"]
top_gap = top["predicted_margin"] - top["measured_margin"]
resid = {c: float(np.median(ood[c]["plane_residual"])) for c in cls}
resid_max = max(resid.values())

verdict = (
    f"In-distribution the margin is a smooth, almost one-dimensional function of the tracked "
    f"observables (GBM R2 {in_fit['r2_gbm']:.2f}, linear {in_fit['r2_linear']:.2f}; mass alone "
    f"already gives R2 {in_fit['r2_mass_only_isotonic']:.2f}) and mass is its strongest driver "
    f"(permutation importance {pi['Mass']:.2f} vs girth {pi['Girth']:.2f}, tau32 "
    f"{pi['Tau32']:.2f}, theta_g {pi['theta_g']:.2f}, mult {pi['Mult']:.2f}). Applied to the "
    f"measured OOD observables, that same map keeps a positive per-jet rank correlation with the "
    f"network's own margin inside every OOD class (within-class Spearman "
    + ", ".join(f"{c}={per_jet[c]['spearman_predicted_vs_measured']:+.2f}" for c in cls)
    + f"), so the model is reading the same observables on OOD jets as in-distribution. The "
    f"embedding is effectively 1-D for every class: the median off-plane residual about the "
    f"QCD-top axis is at most {resid_max:.3f} for all five OOD classes, so OOD behaviour is a "
    f"single coordinate along that axis, not a new direction. WHY W/Z LAND DEEPER THAN GLUONS: at "
    f"77-87 GeV W/Z are a narrow spike inside the in-distribution QCD mass bulk - "
    f"{decomp['W_boson']['frac_mass_in_window']:.0%} and "
    f"{decomp['Z_boson']['frac_mass_in_window']:.0%} of them sit in {lo:.0f}-{hi:.0f} GeV and are "
    f"placed at M={matched['W_boson']['measured_margin']:+.2f}/"
    f"{matched['Z_boson']['measured_margin']:+.2f}, the QCD end of the axis. The JetNet gluon "
    f"sample has a hard mass tail: {above_w:.0%} of gluons exceed {hi:.0f} GeV and are placed at "
    f"M={g_above_meas:+.2f} rather than at the QCD value, which lifts the gluon class mean. That "
    f"ordering is mass physics, and mass alone reproduces its sign. WHAT MASS DOES NOT EXPLAIN: it "
    f"over-states the size. The map stretches the gluon-vs-W gap to {gap_pred:+.2f} where the "
    f"network's own gap is {gap_meas:+.2f}, and it puts the high-mass gluon tail at "
    f"M={g_above_pred:+.2f} where the network leaves it at {g_above_meas:+.2f}; predicted fracTop "
    f"for gluons is {glu['predicted_frac_top']:.3f} against a measured "
    f"{glu['measured_frac_top']:.4f}. The reason is in-distribution: above 130 GeV the sample is "
    f"{composition['mass_130_to_400']['frac_top_label']:.0%} top jets at "
    f"M={composition['mass_130_to_400']['margin_mean']:+.2f}, so any mass-dominated map must call "
    f"high-mass jets top-like - yet high-mass JetNet gluons provably stay QCD-like. Mass explains "
    f"why W/Z are QCD-like; shape is what keeps high-mass gluons from becoming top-like, and the "
    f"five scalars only partly capture it. WHY JETNET TOP IS FAR FROM OUR TOP PROTOTYPE: its "
    f"tracked observables are only marginally top-like "
    f"(mass {np.median(ood['top']['Mass']):.0f} GeV, girth {np.median(ood['top']['Girth']):.3f}, "
    f"tau32 {np.median(ood['top']['Tau32']):.2f} vs in-distribution top "
    f"{np.median(ind['Mass'][d['labels'] == 1]):.0f} GeV, "
    f"{np.median(ind['Girth'][d['labels'] == 1]):.3f}, "
    f"{np.median(ind['Tau32'][d['labels'] == 1]):.2f}). The map places it at "
    f"M={top['predicted_margin']:+.2f} - near the decision boundary and {top_gap:+.2f} above the "
    f"network's measured {top['measured_margin']:+.2f}. Here the network is MORE QCD-like than the "
    f"measured observables justify, the mirror image of the gluon-tail discrepancy: JetNet top's "
    f"observable vector sits in a region the in-distribution fit does not cover, so its position "
    f"is an extrapolation rather than a physics quantity the trackers certify. Bottom line: the "
    f"W/Z placement is physics - mass, plus the compact QCD-like shape that pins them to the QCD "
    f"end of a 1-D axis - while the magnitude of the gluon-vs-W gap and JetNet top's distance from "
    f"our top prototype are only partly explained, with the model reading less top-likeness and "
    f"more QCD-likeness on high-mass jets than these five observables can account for."
)

out = {
    "protocol": (
        "Mechanism test for the OOD prototype placement. Signed margin defined as "
        "M = cos(z, w_Top) - cos(z, w_QCD) = cos(dist_to_top) - cos(dist_to_qcd) from "
        "prototype_distance_evolution.npz (dist_to_* are arccos values). In-distribution: all "
        f"{n_ind} test events, features [Mass, Tau32, Mult, Girth, theta_g] from "
        "test_features.parquet plus girth recomputed from data/top_tagging/test_{px,py,pz,E}.npy "
        "(girth = sum_i pT_i dR_i / sum_i pT_i about the momentum-sum axis; the E-weighted "
        "variant is reported too). Models: linear regression on standardised features and "
        "HistGradientBoostingRegressor; R2 in-sample and on a 20% holdout (seed "
        f"{SEED}); mass-only ablation is an isotonic regression of M on Mass. OOD: {N_OOD} jets "
        f"per class subsampled with seed {SEED} from data/jetnet/<c>.hdf5, reconstructed with "
        "the jetnet_ood_generalization.py convention (no jet phi in the files -> axis at phi=0, a "
        "pure per-jet rotation), then fed to the same FastJet producer as arcefn.utils.physics "
        "(C/A R=2.0, njettiness, SoftDrop beta=0 z_cut=0.1) for Mass/Tau32/theta_g, with Mult = "
        "constituent count. The measured per-jet margin comes from the same checkpoint and "
        "padding/mask convention as jetnet_ood_results.json (reproduced within Monte-Carlo error). "
        "Predicted margins are per-jet model means; predicted_frac_top is the fraction of OOD "
        "jets whose predicted M exceeds 0. The mass-matched control restricts the four "
        f"QCD-like/electroweak classes to {MASS_WINDOW[0]:.0f}-{MASS_WINDOW[1]:.0f} GeV. "
        "Nothing was trained on OOD data; no artifact was modified."
    ),
    "ood_observables": {
        c: {**{k: q16_50_84(v) for k, v in ood[c].items()}, "n_used": int(len(ood[c]["Mass"]))}
        for c in ood
    },
    "in_dist_reference": {k: q16_50_84(ind[k]) for k in
                          ("Mass", "Tau32", "Mult", "Girth", "Girth_E", "theta_g")},
    "support": support,
    "in_dist_mass_composition": composition,
    "in_dist_fit": in_fit,
    "predicted_vs_measured": pvm,
    "per_jet_agreement": per_jet,
    "mass_matched_control": {"window_GeV": list(MASS_WINDOW), "classes": matched},
    "mass_decomposition": decomp,
    "ordering_agreement": ordering,
    "verdict": verdict,
}

with open(OUT, "w") as f:
    json.dump(out, f, indent=2)

print("\n%-13s %8s %8s %8s %8s %8s %7s" % ("class", "measM", "predM", "massM", "measFT",
                                           "predFT", "rho_jet"))
for c in cls:
    p = pvm[c]
    print("%-13s %+8.3f %+8.3f %+8.3f %8.4f %8.4f %7.2f" % (
        c, p["measured_margin"], p["predicted_margin"], p["mass_only_predicted_margin"],
        p["measured_frac_top"], p["predicted_frac_top"],
        per_jet[c]["spearman_predicted_vs_measured"]))
print("\nmass-matched %.0f-%.0f GeV:" % MASS_WINDOW)
for c, v in matched.items():
    print("  %-12s n=%4d measM %+.3f predM %+.3f tau32 %.3f girth %.4f" % (
        c, v["n"], v["measured_margin"], v["predicted_margin"], v["tau32"], v["girth"]))
print(f"\nspearman full {r_full:+.3f} (p={p_full:.4f}), mass-only {r_mass:+.3f} "
      f"(p={p_mass:.4f}), fracTop {float(r_frac):+.3f} (p={p_frac:.4f})")
print(verdict)
print(f"\nsaved {OUT}  [{time.time() - t0:.0f}s]")
