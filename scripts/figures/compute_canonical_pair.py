"""Fig 8: most-confident correct QCD / most-confident wrong / most-confident correct Top, AFTER alignment to leading kt subjet.

Both constituents and the three subjet circles use the SAME rotation
(previous version plotted unrotated constituents with rotated circles -> mismatch).
QCD: single core. Top: three prongs.

Output: experiments/robustness_s16_m05/canonical_pair.png
        paper/figures/canonical_pair.png in the companion paper repository (identical copy)
"""
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import awkward as ak
import fastjet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arcefn.data.loader import load_events_by_indices  # noqa: E402
from arcefn.utils.paths import EXPERIMENTS  # noqa: E402
from arcefn.utils.pred_labels import normalize  # noqa: E402
from arcefn.utils.figure_style import apply_style, fig_size, TICK_SIZE, LABEL_SIZE  # noqa: E402

OUT = EXPERIMENTS / "robustness_s16_m05"
PAPER_FIGURES = Path(os.environ.get(
    "ARCEFN_PAPER_FIGURES", ROOT.parent / "ArcEFN-paper" / "paper" / "figures"))
DPI = 530  # >= previous 4430x1524 px after the smaller markers/fonts trimmed the bbox

# Canvas and native fonts follow the universal figure contract
# (figure_style): authored = printed * 4/3, so text keeps its print size.


def load_prototypes(checkpoint):
    """Normalized ArcFace class centers, shape (2, D)."""
    import torch
    try:
        import torch_directml  # noqa: F401  (registers PrivateUse1 so the checkpoint loads)
    except ImportError:
        pass
    sd = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    key = "arcface_head.class_centers" if "arcface_head.class_centers" in sd else "class_centers"
    return normalize(sd[key].detach().cpu().numpy())


def best_correct(cls, proto, labels, Xn):
    """Most confidently correct event of a true class (largest decision margin)."""
    cos = np.clip(Xn @ np.asarray(proto).T, -1, 1)
    preds = np.argmax(cos, axis=1)
    sel = (preds == cls) & (labels == cls)
    margin = cos[sel, cls] - cos[sel, 1 - cls]
    idx = np.where(sel)[0]
    return int(idx[np.argmax(margin)])


def worst_wrong(proto, labels, Xn):
    """Most confidently wrong event over the whole test set, any class."""
    cos = np.clip(Xn @ np.asarray(proto).T, -1, 1)
    preds = np.argmax(cos, axis=1)
    sel = preds != labels
    idx = np.where(sel)[0]
    wrong_margin = cos[idx, preds[idx]] - cos[idx, labels[idx]]
    return int(idx[np.argmax(wrong_margin)])


def aligned_parts(ev):
    """Return (aligned deta, dphi, pt, z, aligned subjet axes mx, my)."""
    px, py, pz, E = (np.asarray(ev.px, float), np.asarray(ev.py, float),
                     np.asarray(ev.pz, float), np.asarray(ev.E, float))
    ok = E > 1e-8
    px, py, pz, E = px[ok], py[ok], pz[ok], E[ok]
    pt = np.hypot(px, py)
    eta = np.arcsinh(pz/(pt+1e-10)); phi = np.arctan2(py, px)
    jeta = np.arcsinh(pz.sum()/(np.hypot(px.sum(), py.sum())+1e-10))
    jphi = np.arctan2(py.sum(), px.sum())
    de = eta - jeta; dp = (phi - jphi + np.pi) % (2*np.pi) - np.pi

    cons = ak.zip({"px": px, "py": py, "pz": pz, "E": E})
    cs = fastjet.ClusterSequence(cons, fastjet.JetDefinition(fastjet.kt_algorithm, 1.0))
    subs = sorted(cs.exclusive_jets(n_jets=3), key=lambda j: float(j.pt), reverse=True)
    se = np.array([float(j.eta)-jeta for j in subs])
    sp = np.array([(float(j.phi)-jphi+np.pi)%(2*np.pi)-np.pi for j in subs])
    theta = np.arctan2(sp[0], se[0])
    if sp[1]*np.cos(theta) - se[1]*np.sin(theta) < 0:
        theta += np.pi
    c, s = np.cos(theta), np.sin(theta)
    de_a = de*c + dp*s
    dp_a = -de*s + dp*c
    mx = se*c + sp*s
    my = -se*s + sp*c
    return de_a, dp_a, pt, E/(E.sum()+1e-10), mx, my


def main():
    emb = np.load(OUT / "embeddings.npz")
    X = emb["embeddings"].astype(np.float32)
    labels = emb["labels"].astype(int)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    proto = load_prototypes(OUT / "checkpoint.pt")
    ids = [best_correct(0, proto, labels, Xn), worst_wrong(proto, labels, Xn),
           best_correct(1, proto, labels, Xn)]
    evs = load_events_by_indices(str(EXPERIMENTS.parent/"data/top_tagging/test.h5"),
                                ids, trim_padding=True)
    parts = [aligned_parts(ev) for ev in evs]
    masses = []
    for ev in evs:
        px = np.asarray(ev.px, float); py = np.asarray(ev.py, float)
        pz = np.asarray(ev.pz, float); E = np.asarray(ev.E, float)
        ok = E > 1e-8
        px, py, pz, E = px[ok], py[ok], pz[ok], E[ok]
        masses.append(float(np.sqrt(max(E.sum()**2 - px.sum()**2 - py.sum()**2 - pz.sum()**2, 0.0))))
    import pandas as pd  # after arcefn/awkward: pyarrow-first crashes this venv
    tau = pd.read_parquet(OUT / "test_features.parquet", columns=["Tau32"])["Tau32"].to_numpy()

    # Only call something a three-prong jet if the subjets are genuinely
    # resolved: tau32 < 0.5 and all pairwise subjet separations > 0.15.
    marks, dR_min = [], []
    for idx, p in zip(ids, parts):
        mx, my = p[4], p[5]
        dR = [float(np.hypot(mx[a]-mx[b], my[a]-my[b]))
              for a in range(3) for b in range(a+1, 3)]
        m = min(dR)
        dR_min.append(m)
        marks.append(bool(tau[idx] < 0.5 and m > 0.15))

    fig, axes = plt.subplots(1, 3, figsize=fig_size(6.5, aspect=0.47))
    # short titles: each line must fit inside its panel (see layout_guard.py);
    # the caption carries the full left/middle/right description.
    names = ["QCD, confident", "Highest-margin FP", "Top, confident"]
    apply_style()
    for j, (name, mark) in enumerate(zip(names, marks)):
        de, dp, pt, z, mx, my = parts[j]
        ax = axes[j]
        order = np.argsort(-pt)  # largest first: small constituents stay visible on top
        sc = ax.scatter(de[order], dp[order], s=np.minimum(pt[order]*4, 120), c=z[order],
                        cmap="plasma", alpha=0.65, edgecolors="white", linewidth=0.45)
        if mark:
            fallback = [(-1.0, 0.4), (1.0, 0.6), (0.0, -1.0)]
            d2 = (de[None, :] - mx[:, None])**2 + (dp[None, :] - my[:, None])**2
            memb = np.argmin(d2, axis=0)
            radii = []
            for i, (u, v) in enumerate(zip(mx, my)):
                sel = memb == i
                if sel.any():
                    dd = np.sqrt(d2[i][sel])
                    ww = pt[sel]
                    rms = float(np.sqrt(np.average(dd**2, weights=ww)))
                    seps = [float(np.hypot(u - mx[k], v - my[k])) for k in range(len(mx)) if k != i]
                    hi = min(0.30, 0.45 * min(seps)) if seps else 0.30
                    radii.append(float(np.clip(1.6 * rms, 0.12, max(hi, 0.12))))
                else:
                    radii.append(0.14)
            hw, hh = 0.30, 0.055  # approx half-size of a "prong N" label, in data units
            for i, (u, v) in enumerate(zip(mx, my)):
                pr = radii[i]
                ax.add_patch(plt.Circle((u, v), pr, fill=False, color="red", linewidth=1.2, zorder=5))
                rad = float(np.hypot(u, v))
                dx, dy = (u/rad, v/rad) if rad > 0.1 else fallback[i % 3]
                base = float(np.arctan2(dy, dx))
                chosen = None
                for dth in (0.0, np.deg2rad(45), -np.deg2rad(45), np.deg2rad(90),
                            -np.deg2rad(90), np.deg2rad(135), -np.deg2rad(135), np.pi):
                    ang = base + dth
                    cdx, cdy = float(np.cos(ang)), float(np.sin(ang))
                    tx = float(np.clip(u + (pr + 0.30) * cdx, -0.58, 0.58))
                    ty = float(np.clip(v + (pr + 0.30) * cdy, -0.80, 0.80))
                    ok = True
                    for k in range(len(mx)):
                        qx = float(np.clip(mx[k], tx - hw, tx + hw))
                        qy = float(np.clip(my[k], ty - hh, ty + hh))
                        if np.hypot(mx[k] - qx, my[k] - qy) <= radii[k] + 0.02:
                            ok = False
                            break
                    if ok:
                        chosen = (cdx, cdy, tx, ty)
                        break
                if chosen is None:
                    chosen = (dx, dy,
                              float(np.clip(u + (pr + 0.30) * dx, -0.58, 0.58)),
                              float(np.clip(v + (pr + 0.30) * dy, -0.80, 0.80)))
                cdx, cdy, tx, ty = chosen
                ax.annotate(f"prong {i+1}",
                            xy=(u + pr*cdx, v + pr*cdy), xytext=(tx, ty),
                            color="red", fontsize=TICK_SIZE, ha="center", va="center", zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.2),
                            arrowprops=dict(arrowstyle="-|>", color="red", lw=1.0,
                                            mutation_scale=8, shrinkA=0, shrinkB=2))
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=TICK_SIZE)
        cb.set_label("energy fraction $z$", fontsize=LABEL_SIZE)
        verdict = "3 prongs" if mark else "no prongs"
        ax.set_title(f"{name}\n$\\tau_{{32}}={tau[ids[j]]:.2f}$, $m={masses[j]:.1f}$ GeV\n"
                     f"$\\Delta R_{{\\min}}={dR_min[j]:.2f}$ ({verdict})", pad=8)
        ax.set_xlabel(r"$\Delta\eta$")
        if j == 0:  # shared y label; all panels show the same coordinates
            ax.set_ylabel(r"$\Delta\phi$")
        ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.9, 0.9); ax.set_aspect("equal")
        # interior ticks: the extreme corner labels would collide
        ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
    # Manual layout: tight_layout sizes the columns to the 3-line titles and
    # squeezes the square axes to ~1.5 in. Titles may overhang their axes into
    # the gaps here (checked: no title-title collision).
    fig.subplots_adjust(left=0.085, right=0.93, bottom=0.15, top=0.78, wspace=0.50)
    for out in (OUT / "canonical_pair.png", PAPER_FIGURES / "canonical_pair.png"):
        fig.savefig(out, dpi=DPI)
        print("saved", out)


if __name__ == "__main__":
    main()
