"""The four extremes: which jet the model calls MOST Top / MOST QCD / LEAST Top / LEAST QCD.

The stored `margin` field in prototype_distance_evolution.npz is unsigned and
saturates at 2 sin(gamma/2) (gamma = angle between the two ArcFace class
centres), so it cannot rank events.  The signed decision margin used here is

    s = cos(dist_to_top) - cos(dist_to_qcd)      (>0  =>  predicted Top)

which reproduces the stored `preds` on 100% of the 404k test events.  The four
representatives are the two argmax and the two argmin of s inside the four
(true, pred) quadrants, so all four sit at the same |s| ceiling and differ only
in jet content (mass / tau32 / zg / theta_g).

Outputs (cached inputs only, no training, no new inference):
    experiments/robustness_s16_m05/four_extremes.json
    experiments/robustness_s16_m05/four_extremes.png
"""
from __future__ import annotations

import json

import arcefn  # noqa: F401  (must precede pandas/pyarrow in this venv)
import awkward as ak
import fastjet
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

from arcefn.data.loader import load_awkward
from arcefn.utils.figure_style import apply_style, fig_size
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

EXP = EXPERIMENTS / "robustness_s16_m05"
TOL = 1e-6


def prototype_separation() -> float:
    """gamma = angle(w_QCD, w_Top) of the canonical checkpoint, in radians."""
    import torch

    try:
        import torch_directml  # noqa: F401
    except ImportError:
        pass
    sd = torch.load(EXP / "checkpoint.pt", map_location="cpu", weights_only=False)
    W = sd["arcface_head.class_centers"].detach().cpu().numpy().astype(np.float64)
    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    return float(np.arccos(np.clip(W[0] @ W[1], -1.0, 1.0)))


def constituent_frame(ev: ak.Array) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(deta, dphi, pt, z) of constituents about the pT-weighted jet axis, flattened."""
    pt = np.sqrt(ev.px ** 2 + ev.py ** 2)
    phi = np.arctan2(ev.py, ev.px)
    eta = np.arcsinh(np.where(ev.E > 0, ev.pz / np.maximum(ev.E, 1e-12), 0.0))
    ws = ak.sum(pt, axis=1)
    pb = ak.sum(pt * phi, axis=1) / np.maximum(ws, 1e-12)
    eb = ak.sum(pt * eta, axis=1) / np.maximum(ws, 1e-12)
    deta = eta - ak.broadcast_arrays(eb[:, None], eta)[0]
    dphi = phi - ak.broadcast_arrays(pb[:, None], phi)[0]
    dphi = ak.where(dphi > np.pi, dphi - 2 * np.pi, dphi)
    dphi = ak.where(dphi < -np.pi, dphi + 2 * np.pi, dphi)
    etot = ak.sum(ev.E, axis=1)
    z = ev.E / ak.broadcast_arrays(np.maximum(etot, 1e-12)[:, None], ev.E)[0]
    return (ak.to_numpy(ak.flatten(deta, axis=None)),
            ak.to_numpy(ak.flatten(dphi, axis=None)),
            ak.to_numpy(ak.flatten(pt, axis=None)),
            ak.to_numpy(ak.flatten(z, axis=None)))


def three_prong_axes(ev: ak.Array) -> tuple[np.ndarray, np.ndarray, float]:
    """Axes of the 3 exclusive C/A subjets, in the pT-weighted constituent frame."""
    px, py, pz, en = (np.asarray(ak.to_numpy(getattr(ev, k)), dtype=float)[0]
                      for k in ("px", "py", "pz", "E"))
    # the awkward backend of this fastjet build drops subjet constituents, so use PseudoJet
    parts = [fastjet.PseudoJet(px[i], py[i], pz[i], en[i]) for i in range(len(px))]
    cs = fastjet.ClusterSequence(parts, fastjet.JetDefinition(fastjet.cambridge_algorithm, 1.0))
    sub = sorted(cs.exclusive_jets(3), key=lambda s: s.pt(), reverse=True)[:3]
    ax, ay, spts = [], [], []
    for s in sub:
        spts.append(float(s.pt()))
        cons = np.array([[p.px(), p.py(), p.pz(), p.E()] for p in s.constituents()])
        w = np.hypot(cons[:, 0], cons[:, 1])
        eta = np.arcsinh(np.where(cons[:, 3] > 0, cons[:, 2] / np.maximum(cons[:, 3], 1e-12), 0.0))
        phi = np.arctan2(cons[:, 1], cons[:, 0])
        ax.append(float(np.average(eta, weights=w)))
        # vector mean: wrap-safe at phi = +-pi, identical to the plain mean otherwise
        ay.append(float(np.arctan2(np.sum(w * np.sin(phi)), np.sum(w * np.cos(phi)))))
    ax, ay = np.array(ax), np.array(ay)

    # the constituent frame is centred, so shift the axes by the same centroid
    pt = np.sqrt(ev.px ** 2 + ev.py ** 2)
    phi = np.arctan2(ev.py, ev.px)
    eta = np.arcsinh(np.where(ev.E > 0, ev.pz / np.maximum(ev.E, 1e-12), 0.0))
    ws = ak.sum(pt, axis=1)
    pb = float(ak.sum(pt * phi, axis=1)[0] / max(float(ws[0]), 1e-12))
    eb = float(ak.sum(pt * eta, axis=1)[0] / max(float(ws[0]), 1e-12))
    mx = ax - eb
    my = (ay - pb + np.pi) % (2 * np.pi) - np.pi
    sep = [float(np.hypot(mx[a] - mx[b], my[a] - my[b]))
           for a in range(3) for b in range(a + 1, 3)]
    return mx, my, min(sep), np.array(spts)


def draw_rep(ax, deta, dphi, pt, z, title, axes_xy=None):
    order = np.argsort(-pt)  # largest first: small constituents stay visible on top
    sc = ax.scatter(deta[order], dphi[order], c=z[order], s=np.minimum(pt[order] * 4, 120),
                    cmap="plasma", alpha=0.65, edgecolors="white", linewidths=0.45)
    if axes_xy is not None:
        mx, my, sub_pt = axes_xy
        d2 = (deta[None, :] - mx[:, None])**2 + (dphi[None, :] - my[:, None])**2
        memb = np.argmin(d2, axis=0)
        for i, (x, y) in enumerate(zip(mx, my)):
            sel = memb == i
            if sel.any():
                dd = np.sqrt(d2[i][sel])
                ww = pt[sel]
                rms = float(np.sqrt(np.average(dd**2, weights=ww)))
                seps = [float(np.hypot(x - mx[j], y - my[j])) for j in range(len(mx)) if j != i]
                hi = min(0.30, 0.45 * min(seps)) if seps else 0.30
                pr = float(np.clip(1.6 * rms, 0.12, max(hi, 0.12)))
            else:
                pr = 0.15
            if sub_pt[i] < 0.05 * pt.sum():
                continue  # forced leftover axis (e.g. one soft particle): not a prong
            ax.add_patch(plt.Circle((x, y), pr, fill=False, ec="red", lw=1.0, zorder=6))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\eta$")
    ax.set_ylabel(r"$\Delta\phi$")
    ax.set_title(title, fontsize=11)
    cb = plt.colorbar(sc, ax=ax, label="energy fraction $z$", fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=11)


def main() -> None:
    z = np.load(EXP / "prototype_distance_evolution.npz")
    labels = z["labels"].astype(int)
    preds = z["preds"].astype(int)
    cos_qcd = np.cos(z["dist_to_qcd"].astype(np.float64))
    cos_top = np.cos(z["dist_to_top"].astype(np.float64))
    s = cos_top - cos_qcd
    mass = z["mass"].astype(np.float64)
    tau32 = z["tau32"].astype(np.float64)
    zg = z["zg"].astype(np.float64)
    theta_g = z["theta_g"].astype(np.float64)
    n_const = z["n_constituents"].astype(np.float64)

    # --- gates -------------------------------------------------------------
    agree = float(np.mean((s > 0).astype(int) == preds))
    assert agree == 1.0, f"(s>0) != preds for {1 - agree:.2e} of events"

    dilute = json.loads((EXPERIMENTS / "distance_dilute.json").read_text())["margin"]
    quads = {
        "TP": (preds == 1) & (labels == 1),
        "TN": (preds == 0) & (labels == 0),
        "FP": (preds == 1) & (labels == 0),
        "FN": (preds == 0) & (labels == 1),
    }
    for q, m in quads.items():
        d = abs(float(s[m].mean()) - dilute[q]["mean"])
        assert d < TOL, f"{q} signed-margin mean off distance_dilute.json by {d:.2e}"

    gamma = prototype_separation()
    ceiling = 2.0 * np.sin(gamma / 2.0)

    # --- four extremes -----------------------------------------------------
    picks = {
        "most_top": ("TP", np.argmax),
        "most_qcd": ("TN", np.argmin),
        "least_top": ("FN", np.argmin),
        "least_qcd": ("FP", np.argmax),
    }
    idx = {k: int(np.where(quads[q])[0][fn(s[quads[q]])]) for k, (q, fn) in picks.items()}

    expected = {"most_top": 125398, "most_qcd": 318619,
                "least_qcd": 226168, "least_top": 262903}
    for k, want in expected.items():
        assert idx[k] == want, f"{k} index {idx[k]} != expected {want}"

    # cross-artifact gate: same s as canonical_pair_reps.json where they overlap
    cpr = json.loads((EXP / "canonical_pair_reps.json").read_text())
    for k, ref in (("most_top", "correct Top"), ("most_qcd", "correct QCD"),
                   ("least_qcd", "most confident WRONG")):
        gi = idx[k]
        for got, want in ((s[gi], cpr[ref]["signed_margin"]),
                          (cos_qcd[gi], cpr[ref]["cos_qcd"]),
                          (cos_top[gi], cpr[ref]["cos_top"])):
            assert abs(float(got) - float(want)) < TOL, \
                f"{k} disagrees with canonical_pair_reps.json ({got!r} vs {want!r})"

    # --- constituents: the whole test file is loaded once -------------------
    ev_all = load_awkward(DATA_DIR / "test.h5", max_events=None, lazy=False)[0]
    order = ["most_top", "most_qcd", "least_top", "least_qcd"]
    panel = {}
    for k in order:
        one = ev_all[np.array([idx[k]])]
        deta, dphi, pt, zz = constituent_frame(one)
        mx, my, min_dr, sub_pt = three_prong_axes(one)
        marks = bool((tau32[idx[k]] < 0.5) and (min_dr > 0.15))
        panel[k] = dict(deta=deta, dphi=dphi, pt=pt, z=zz,
                        axes_xy=(mx, my, sub_pt) if marks else None,
                        min_dR=min_dr, prongs=marks)

    # --- JSON --------------------------------------------------------------
    extremes = {}
    for k in order:
        gi = idx[k]
        extremes[k] = {
            "index": gi,
            "true_label": int(labels[gi]),
            "pred_label": int(preds[gi]),
            "signed_margin": float(s[gi]),
            "cos_qcd": float(cos_qcd[gi]),
            "cos_top": float(cos_top[gi]),
            "mass": float(mass[gi]),
            "tau32": float(tau32[gi]),
            "zg": float(zg[gi]),
            "theta_g": float(theta_g[gi]),
            "n_const": float(n_const[gi]),
            "flagged_mass_like": bool(mass[gi] > 160.0),
            "flagged_substructure_like": bool(tau32[gi] < 0.5),
            "min_subjet_dR": float(panel[k]["min_dR"]),
            "prong_criterion": bool(panel[k]["prongs"]),
        }

    abs_s = np.abs(np.array([extremes[k]["signed_margin"] for k in order]))
    vals = np.array([extremes[k]["signed_margin"] for k in order])
    max_pair = float(vals.max() - vals.min())
    max_abs_pair = float(abs_s.max() - abs_s.min())
    max_dev = float(ceiling - abs_s.min())
    assert abs_s.max() <= ceiling * (1.0 + TOL), "signed margin exceeds 2 sin(gamma/2)"

    out = {
        "protocol": (
            "signed cosine margin s = cos(dist_to_top) - cos(dist_to_qcd) from the cached "
            "radian prototype distances; (s>0) reproduces `preds` on 100% of the 404000 test "
            "events. The unsigned `margin` field in prototype_distance_evolution.npz is not "
            "used: it saturates at 2 sin(gamma/2) (306k events tie at the ceiling). gamma is "
            "the angle between the two ArcFace class centres of checkpoint.pt."
        ),
        "gamma_deg": float(np.degrees(gamma)),
        "margin_ceiling": float(ceiling),
        "extremes": extremes,
        "margin_degeneracy": {
            "max_pairwise_abs_diff": max_pair,
            "max_pairwise_absmag_diff": max_abs_pair,
            "max_abs_deviation_from_ceiling": max_dev,
            "note": (
                f"The two Top-most and two QCD-most representatives sit on opposite sides of the "
                f"decision plane, so their signed margins differ by up to {max_pair:.4f}; the "
                f"degeneracy that matters is in |s|: all four lie within {max_dev:.1e} of the "
                f"{ceiling:.9f} ceiling (max pairwise |s| difference {max_abs_pair:.1e}). The four "
                "are therefore separated by physics content (mass, tau32, zg, theta_g), not by "
                "confidence."
            ),
        },
    }
    (EXP / "four_extremes.json").write_text(json.dumps(out, indent=2))

    # --- figure ------------------------------------------------------------
    names = {"most_top": "MOST Top", "most_qcd": "MOST QCD",
             "least_top": "LEAST Top", "least_qcd": "LEAST QCD"}
    apply_style()
    fig = plt.figure(figsize=fig_size(6.5, aspect=1.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.60, wspace=0.34,
                           top=0.84, bottom=0.05, left=0.07, right=0.94)
    for pos, k in enumerate(order):
        r = extremes[k]
        ax = fig.add_subplot(gs[pos // 2, pos % 2])
        # three short lines: every line must fit inside its panel
        title = ("%s: %s$\\rightarrow$%s\n"
                 "$s$=%+.3f, m=%.0f GeV\n"
                 "$\\tau_{32}$=%.2f, min$\\Delta R$=%.2f%s"
                 % (names[k], "Top" if r["true_label"] else "QCD",
                    "Top" if r["pred_label"] else "QCD", r["signed_margin"],
                    r["mass"], r["tau32"], panel[k]["min_dR"],
                    " (3 pr)" if panel[k]["prongs"] else " (no pr)"))
        draw_rep(ax, panel[k]["deta"], panel[k]["dphi"], panel[k]["pt"], panel[k]["z"],
                 title, axes_xy=panel[k]["axes_xy"])
    fig.suptitle("Four extremes: every |signed margin| is within %.1e of the ceiling "
                 "%.5f\n\u2014 the four differ in physics, not confidence" % (max_dev, ceiling),
                 fontsize=11.5)
    # 300 dpi keeps the wide canvas well above the previous 1801x1714 px
    fig.savefig(EXP / "four_extremes.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(f"gamma = {np.degrees(gamma):.3f} deg   ceiling = {ceiling:.9f}")
    for k in order:
        r = extremes[k]
        print(f"{names[k]:>9}: idx={r['index']:6d} {r['true_label']}/{r['pred_label']}  "
              f"s={r['signed_margin']:+.9f}  m={r['mass']:6.1f}  tau32={r['tau32']:.3f}  "
              f"minDR={r['min_subjet_dR']:.3f}  prongs={r['prong_criterion']}")
    print(f"max pairwise |ds| = {max_pair:.3e}   max pairwise |d|s|| = {max_abs_pair:.3e}"
          f"   max deviation from ceiling = {max_dev:.3e}")


if __name__ == "__main__":
    main()
