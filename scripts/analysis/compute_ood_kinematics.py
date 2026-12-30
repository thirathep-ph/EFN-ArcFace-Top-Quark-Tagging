"""Measure the four kinematic links of the "JetNet is just boosted" critique.

A. training jet pT (vector sum of constituents, 20k subset of data/top_tagging/test.h5)
B. opening angle: pT-weighted mean constituent dR about the jet axis ("girth"),
   plus kT-exclusive 2-subjet dR, for in-distribution tops vs JetNet tops
C. truncation to 30 hardest constituents (quote the existing in-distribution control)
D. is the JetNet "top" sample top-like (mass, mean constituent pT)

JetNet 30 convention (data/jetnet/<c>.hdf5):
  jet_features      = [jet_pt, jet_eta, jet_mass, n_particles]
  particle_features = [d_eta about axis, d_phi about axis, pT/ jet_pt, mask]
The files carry no jet phi, so the jet axis is placed at phi=0. That is a pure
rotation per jet and leaves d_phi about the axis (and therefore girth) unchanged.

Writes experiments/robustness_s16_m05/ood_kinematics.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "robustness_s16_m05"
DATA = ROOT / "data"
SEED = 42
N_INDIST = 20000
N_JETNET = None  # use all available jets per class
FASTJET_R = 1.0


def ang_to_axis(px, py, pz):
    pt = np.hypot(px, py)
    eta = np.arcsinh(np.divide(pz, pt, out=np.zeros_like(pz), where=pt > 0))
    phi = np.arctan2(py, px)
    return pt, eta, phi


def girth(px, py, pz, w):
    """Sum pT_i dR_i / sum pT_i about the (p summed) jet axis, per event."""
    sx, sy, sz = (px * w).sum(1), (py * w).sum(1), (pz * w).sum(1)
    _, eta_ax, phi_ax = ang_to_axis(sx, sy, sz)
    _, eta, phi = ang_to_axis(px, py, pz)
    dphi = np.remainder(phi - phi_ax[:, None] + np.pi, 2 * np.pi) - np.pi
    dr = np.hypot(eta - eta_ax[:, None], dphi)
    pt = np.hypot(px, py)
    return (pt * w * dr).sum(1) / np.maximum((pt * w).sum(1), 1e-9)


def keep_topk(px, py, pz, E, w, k):
    """Zero all but the k hardest-pT constituents (JetNet-30 fairness control)."""
    real = w > 0
    order = np.argsort(-(np.hypot(px, py) * w), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(order.shape[1])[None, :], axis=1)
    keep = (rank < k) & real
    assert np.allclose(keep.sum(1), np.minimum(k, real.sum(1)))
    return px, py, pz, E, keep.astype(np.float64)  # order differs from summarize()


def exclusive_subjet_dr(px, py, pz, E, w, max_jets):
    import fastjet

    jetdef = fastjet.JetDefinition(fastjet.kt_algorithm, FASTJET_R)
    out = np.full(len(px), np.nan)
    for i in range(min(max_jets, len(px))):
        m = w[i] > 0
        if m.sum() < 3:
            continue
        parts = [fastjet.PseudoJet(px[i][m][k], py[i][m][k], pz[i][m][k], E[i][m][k])
                 for k in range(int(m.sum()))]
        cs = fastjet.ClusterSequence(parts, jetdef)
        sub = cs.exclusive_jets(2)
        if len(sub) != 2:
            continue
        d_eta = sub[0].eta() - sub[1].eta()
        d_phi = sub[0].phi() - sub[1].phi()
        d_phi = (d_phi + np.pi) % (2 * np.pi) - np.pi
        out[i] = np.hypot(d_eta, d_phi)
    return out


def q(v, lo=16, hi=84):
    return [float(np.percentile(v, lo)), float(np.median(v)), float(np.percentile(v, hi))]


# ── A / B: in-distribution ────────────────────────────────────────────────
import tables

with tables.open_file(str(DATA / "top_tagging" / "test.h5"), "r") as f:
    tab = f.get_node("/table/table")
    n_tot = tab.nrows
    # PyTables rejects fancy row indexing on a compound column, so sample by blocks.
    rng = np.random.RandomState(SEED)
    n_blocks, blk = 20, n_tot // 20
    rows, chunks = [], []
    for b in range(n_blocks):
        lo = b * blk
        hi = n_tot if b == n_blocks - 1 else lo + blk
        block = tab.read(lo, hi)["values_block_0"]
        loc = np.sort(rng.choice(len(block), N_INDIST // n_blocks, replace=False))
        chunks.append(block[loc])
        rows.append(lo + loc)
    B = np.concatenate(chunks)
    idx = np.concatenate(rows)

ind_E = B[:, 0:800:4].astype(np.float64)
ind_px = B[:, 1:800:4].astype(np.float64)
ind_py = B[:, 2:800:4].astype(np.float64)
ind_pz = B[:, 3:800:4].astype(np.float64)
ind_w = (ind_E > 0).astype(np.float64)
assert np.mean(ind_E**2 >= ind_px**2 + ind_py**2 + ind_pz**2 - 1e-3) > 0.99

ind_labels = np.load(DATA / "top_tagging" / "test_labels.npy", mmap_mode="r")[idx]

# leak check: the h5 column layout must match the cached npy copies
chk = np.load(DATA / "top_tagging" / "test_px.npy", mmap_mode="r")[idx[:200], :200]
assert np.allclose(chk, B[:200, 1:800:4], atol=1e-3), "npy/h5 layout mismatch"


def summarize(E, px, py, pz, w):
    sx, sy, sz = (px * w).sum(1), (py * w).sum(1), (pz * w).sum(1)
    se = (E * w).sum(1)
    pt = np.hypot(sx, sy)
    m2 = se**2 - sx**2 - sy**2 - sz**2
    return {
        "n": int(len(pt)),
        "jet_pt": pt,
        "jet_mass": np.sqrt(np.maximum(m2, 0)),
        "n_const": w.sum(1),
        "girth": girth(px, py, pz, w),
    }


ind = {}
top30 = ind_labels == 1
for name, sel in (("all", np.ones(len(ind_w), bool)), ("true_top", ind_labels == 1)):
    d = summarize(ind_E[sel], ind_px[sel], ind_py[sel], ind_pz[sel], ind_w[sel])
    d["subjet_dr"] = exclusive_subjet_dr(ind_px[sel], ind_py[sel], ind_pz[sel],
                                         ind_E[sel], ind_w[sel], 8000)
    if name == "true_top":
        tpx, tpy, tpz, tE, tw = keep_topk(ind_px[top30], ind_py[top30], ind_pz[top30],
                                          ind_E[top30], ind_w[top30], 30)
        d30 = summarize(tE, tpx, tpy, tpz, tw)
        d30["subjet_dr"] = exclusive_subjet_dr(tpx, tpy, tpz, tE, tw, 8000)
        ind["true_top_30const"] = d30
    ind[name] = d

# ── JetNet ────────────────────────────────────────────────────────────────
JETNET_CLASSES = [("g", "gluon"), ("q", "light_quark"), ("w", "W_boson"),
                  ("z", "Z_boson"), ("t", "top")]

jetnet = {}
for jtype, cname in JETNET_CLASSES:
    with h5py.File(str(DATA / "jetnet" / f"{jtype}.hdf5"), "r") as f:
        jets = f["jet_features"][:]
        parts = f["particle_features"][:]
    sel = np.arange(len(jets)) if N_JETNET is None else np.sort(np.random.RandomState(SEED).choice(len(jets), min(N_JETNET, len(jets)), replace=False))
    jets, parts = jets[sel], parts[sel]

    jet_pt = jets[:, 0].astype(np.float64)
    jet_eta = jets[:, 1].astype(np.float64)
    d_eta = parts[:, :, 0].astype(np.float64)
    d_phi = parts[:, :, 1].astype(np.float64)
    pt_frac = parts[:, :, 2].astype(np.float64)
    w = (parts[:, :, 3] > 0.5).astype(np.float64)

    pt = pt_frac * jet_pt[:, None]
    eta = jet_eta[:, None] + d_eta
    px = pt * np.cos(d_phi)
    py = pt * np.sin(d_phi)
    pz = pt * np.sinh(eta)
    E = pt * np.cosh(eta)

    d = summarize(E, px, py, pz, w)
    d["pt_file"] = jet_pt
    d["mass_file"] = jets[:, 2].astype(np.float64)
    d["n_part_file"] = jets[:, 3].astype(np.float64)
    d["const_pt_mean"] = float((pt * w).sum(1).mean())
    d["pt_frac_sum"] = float(pt_frac.sum(1).mean())
    d["part_eta_absmax"] = float(np.abs(d_eta[w > 0]).max())
    d["part_phi_absmax"] = float(np.abs(d_phi[w > 0]).max())
    d["subjet_dr"] = exclusive_subjet_dr(px, py, pz, E, w, 8000)
    # JetNet's pT fractions sum to ~0.925, so the as-stored mass is ~2/3 of the
    # mass with constituents renormalised to sum pT = jet pT. Keep both.
    pt_ren = pt * (jet_pt / np.maximum((pt * w).sum(1), 1e-9))[:, None]
    d["mass_renorm"] = summarize(
        pt_ren * np.cosh(eta), pt_ren * np.cos(d_phi), pt_ren * np.sin(d_phi),
        pt_ren * np.sinh(eta), w)["jet_mass"]
    jetnet[cname] = d
    print(f"{cname:12s} n={d['n']} pt={np.median(jet_pt):.0f} mass={np.median(d['jet_mass']):.1f} "
          f"girth={np.median(d['girth']):.4f}")

# ── links ─────────────────────────────────────────────────────────────────
top = jetnet["top"]
tr = ind["all"]
tr_top = ind["true_top"]

pt_ratio = float(np.median(top["pt_file"]) / np.median(tr["jet_pt"]))
girth_ratio = float(np.median(top["girth"]) / np.median(tr_top["girth"]))
m_ratio = float(np.median(top["jet_mass"]) / np.median(tr_top["jet_mass"]))
pred_same_mass = 1.0 / pt_ratio
pred_scaled = m_ratio / pt_ratio

sub_ratio = float(np.nanmedian(top["subjet_dr"]) / np.nanmedian(tr_top["subjet_dr"]))
pred_sub_same_mass = 1.0 / pt_ratio

# Like-for-like: truncate in-distribution tops to 30 constituents (JetNet's
# multiplicity). At fixed 30 constituents the girth also loses soft wide-angle
# radiation, so B and D are reported as sensitive to which comparison is used.
tr30 = ind["true_top_30const"]
girth_30const = float(np.median(top["girth"]) / np.median(tr30["girth"]))
girth_tot = float(np.median(top["girth"]) / np.median(tr_top["girth"]))
sub_30const = float(np.nanmedian(top["subjet_dr"]) / np.nanmedian(tr30["subjet_dr"]))
sub_tot = float(np.nanmedian(top["subjet_dr"]) / np.nanmedian(tr_top["subjet_dr"]))

# A: training sample really is ~600 GeV and JetNet clearly higher.
A = bool(500 <= float(np.median(tr["jet_pt"])) <= 700 and pt_ratio >= 1.3)

# B: is the observed opening-angle ratio consistent with 1/(pT ratio) = 2m/pT?
# Use the kT-exclusive subjet dR (multiplicity-insensitive: 0.505 vs 0.498 for
# total vs 30-constituent in-distribution tops) as the primary, girth as secondary.
B_tol = 0.35
B_sub_ok = abs(sub_30const / pred_same_mass - 1) < B_tol
B_girth_lo, B_girth_hi = sorted([girth_30const, girth_tot])
B_girth_ok = abs(B_girth_lo / pred_same_mass - 1) < B_tol or abs(B_girth_hi / pred_same_mass - 1) < B_tol
B = bool(B_sub_ok and B_girth_ok)

m_top = float(np.median(top["jet_mass"]))
m_top_ren = float(np.median(top["mass_renorm"]))
m_ind = float(np.median(tr_top["jet_mass"]))
m_ind30 = float(np.median(tr30["jet_mass"]))
# D: top-like means ~172 GeV, not a 25% deficit. Multiplicity-matched in-distribution
# tops are also lighter, so require JetNet top to be within 15% of BOTH.
mass_ok = (abs(m_top - m_ind) / m_ind < 0.15 or abs(m_top_ren - m_ind) / m_ind < 0.15) \
    and abs(m_top - m_ind30) / m_ind30 < 0.15
D = bool(mass_ok)

with open(EXP / "jetnet_multiplicity_control.json") as f:
    mult = json.load(f)
d_frac_full = mult["full_multiplicity"]["frac_top_by_true"]["true_top"]
d_frac_trunc = mult["truncated_to_30"]["frac_top_by_true"]["true_top"]
with open(EXP.parent / "jetnet_ood_results.json") as f:
    jetnet_top_frac = float(json.load(f)["top quark"]["frac_top"])
collapse = d_frac_full - jetnet_top_frac  # in-distribution 0.943 -> JetNet top ~0.109
C = bool(abs(d_frac_trunc - d_frac_full) < 0.25 * collapse)


def pack(d, keys=("jet_pt", "jet_mass", "girth", "n_const", "subjet_dr")):
    out = {"n": d["n"]}
    for k in ("jet_pt", "jet_mass", "girth", "n_const"):
        out[k] = {"p16": q(d[k])[0], "median": q(d[k])[1], "p84": q(d[k])[2]}
    sub = d["subjet_dr"][np.isfinite(d["subjet_dr"])]
    out["subjet_dr"] = {"n": int(len(sub)), "p16": float(np.percentile(sub, 16)),
                        "median": float(np.median(sub)),
                        "p84": float(np.percentile(sub, 84))}
    if "const_pt_mean" in d:
        out["const_pt_mean"] = d["const_pt_mean"]
    if "mass_file" in d:
        out["mass_file"] = {"p16": q(d["mass_file"])[0], "median": q(d["mass_file"])[1],
                            "p84": q(d["mass_file"])[2]}
    return out


result = {
    "protocol": (
        "Kinematic test of the claim that JetNet transfer failure is explained by a "
        "boosted (pT) sample plus 30-constituent truncation. JetNet 30 convention: "
        "jet_features=[pt,eta,mass,n_particles], particle_features=[d_eta,d_phi,pt/pt_jet,mask]; "
        "no jet phi is stored so the axis is placed at phi=0 (a per-jet rotation). "
        f"In-distribution: {N_INDIST} random test events (seed {SEED}) from "
        "data/top_tagging/test.h5 values_block_0, constituents with E>0, jet pT from the "
        f"vector sum. JetNet: {len(jets) if N_JETNET is None else N_JETNET} events per class (seed {SEED}). "
        "girth = sum_i pT_i dR_i / sum_i pT_i about the momentum-sum jet axis. "
        f"subjet_dr = dR between the two kT-exclusive subjets (FastJet kt, R={FASTJET_R}), "
        "first 8000 jets. Mass = invariant mass of the summed constituent four-vectors. "
        "Nothing was trained; no artifact was modified."
    ),
    "training": {
        "source": "in-distribution Top Tagging test split (same generator as training)",
        "n_events": N_INDIST,
        "all": pack(ind["all"]),
        "true_top": pack(ind["true_top"]),
        "true_top_30const": pack(ind["true_top_30const"]),
        "reference_full_test_jet_pt_median": json.load(
            open(EXP / "jet_pt_mpt_cache_meta.json"))["jet_pt_median"],
    },
    "jetnet": {k: pack(v) for k, v in jetnet.items()},
    "jetnet_extras": {
        k: {"const_pt_mean": v["const_pt_mean"], "pt_frac_sum": v["pt_frac_sum"],
            "part_eta_absmax": v["part_eta_absmax"], "part_phi_absmax": v["part_phi_absmax"],
            "n_part_file_median": float(np.median(v["n_part_file"]))}
        for k, v in jetnet.items()
    },
    "links": {
        "A_boost_confirmed": {
            "verdict": A,
            "training_jet_pt_median_GeV": float(np.median(ind["all"]["jet_pt"])),
            "training_top_jet_pt_median_GeV": float(np.median(ind["true_top"]["jet_pt"])),
            "jetnet_top_pt_median_GeV": float(np.median(top["pt_file"])),
            "jetnet_top_pt_median_reconstructed_GeV": float(np.median(top["jet_pt"])),
            "pt_source_note": (
                "pt_median_GeV is the file's own jet_features pt column (used for A, since the "
                "critique is about the dataset's stated boost); the reconstructed vector-sum pT "
                "is ~9% lower because the pT fractions sum to ~0.925. Using either leaves the "
                "ratio above the 1.3 threshold (1.67 vs 1.52)."
            ),
            "pt_ratio_jetnet_over_training": pt_ratio,
            "claim_test": "training ~600 GeV and JetNet >= 1.3x higher",
        },
        "B_angle_shrinks_as_predicted": {
            "verdict": B,
            "girth_in_distribution_top": float(np.median(tr_top["girth"])),
            "girth_in_distribution_top_30const": float(np.median(tr30["girth"])),
            "girth_jetnet_top": float(np.median(top["girth"])),
            "girth_ratio_observed": girth_ratio,
            "girth_ratio_observed_like_for_like_30const": girth_30const,
            "girth_ratio_observed_threshold": B_tol,
            "predicted_ratio_same_mass_2m_over_pT": pred_same_mass,
            "predicted_ratio_mass_scaled": pred_scaled,
            "subjet_dr_in_distribution_top": float(np.nanmedian(tr_top["subjet_dr"])),
            "subjet_dr_in_distribution_top_30const": float(np.nanmedian(tr30["subjet_dr"])),
            "subjet_dr_jetnet_top": float(np.nanmedian(top["subjet_dr"])),
            "subjet_dr_ratio_observed": sub_ratio,
            "subjet_dr_ratio_observed_like_for_like_30const": sub_30const,
            "predicted_subjet_dr_ratio": pred_sub_same_mass,
            "claim_test": "kT-exclusive subjet dR ratio and at least one girth ratio within 35% of 1/pt_ratio",
        },
        "C_truncation_insufficient": {
            "verdict": C,
            "artifact": "experiments/robustness_s16_m05/jetnet_multiplicity_control.json",
            "frac_top_true_top_full": d_frac_full,
            "frac_top_true_top_truncated_to_30": d_frac_trunc,
            "delta_frac_top_from_truncation": d_frac_trunc - d_frac_full,
            "accuracy_full": mult["full_multiplicity"]["accuracy"],
            "accuracy_truncated_to_30": mult["truncated_to_30"]["accuracy"],
            "collapse_to_explain": collapse,
            "jetnet_top_frac_top_measured": jetnet_top_frac,
            "jetnet_top_frac_top_source": "experiments/jetnet_ood_results.json (class 'top quark')",
            "shortfall_factor": float(collapse / max(abs(d_frac_trunc - d_frac_full), 1e-9)),
            "claim_test": "truncation delta < 25% of the 0.834 frac_top collapse",
        },
        "D_jetnet_top_is_toplike": {
            "verdict": D,
            "jetnet_top_mass_median_GeV": m_top,
            "jetnet_top_mass_renormalised_median_GeV": m_top_ren,
            "jetnet_top_mass_file_median_GeV": float(np.median(top["mass_file"])),
            "in_distribution_top_mass_median_GeV": m_ind,
            "in_distribution_top_mass_median_30const_GeV": m_ind30,
            "mass_deficit_fraction_vs_full": float(1 - m_top / m_ind),
            "mass_deficit_fraction_vs_30const": float(1 - m_top / m_ind30),
            "jetnet_top_const_pt_mean_GeV": top["const_pt_mean"],
            "in_distribution_top_const_pt_mean_GeV": float(
                (np.hypot(ind_px, ind_py) * ind_w).sum(1).mean()),
            "note": (
                "The reconstruction does not recover a 172 GeV top: 131 GeV as stored, "
                "149 GeV after renormalising pT fractions (they sum to ~0.925) to sum pT = jet pT, "
                "159 GeV in the file's own jet_features mass column, vs 173.8 GeV full and "
                "158.0 GeV at 30-constituent multiplicity in distribution. Part of the deficit "
                "is the 30-constituent truncation acting on the dataset itself, not on our model, "
                "so the JetNet 'top' label cannot be taken as a resolved 172 GeV top in this "
                "reconstruction. The verdict tests the 15% band against the multiplicity-matched "
                "30-constituent in-distribution reference (158.0 GeV)."
            ),
            "claim_test": "reconstructed JetNet top mass within 15% of 30-constituent in-distribution tops (158.0 GeV)",
        },
    },
}

with open(EXP / "ood_kinematics.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result["links"], indent=2))
print(f"saved {EXP / 'ood_kinematics.json'}")
