"""Fig 6/7: what the model sees as a jet moves away from its prototype.

Rows (one distinct story per row, no duplicated quantity):
  row 1  the single medoid jet of the bin  : its own m, tau32, the bin purity
  row 2  the bin's constituent cloud       : girth, <n_cons>
  row 3  the bin's Lund plane              : <n_SD>, <z_g>, <theta_g>

Row 1 numbers are measured on the ONE jet drawn in the panel (rep sub-dict of
bin_figure_stats.json), not bin means, so the annotation matches the picture.
Rows 2-3 are bin means from bin_figure_stats.json / the gated 10-bin artifact,
the same numbers Table 3 quotes, so figure and table cannot disagree.

Usage
  .\\.venv\\Scripts\\python.exe scripts/figures/plot_bin_evolution.py --arm top
"""
from __future__ import annotations

import argparse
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
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

EXP = EXPERIMENTS / "robustness_s16_m05"
SHOWN_BINS = (0, 5, 9)
R_VIEW = 1.0
N_SAMPLE = 1500


def cluster(ev: ak.Array) -> fastjet.ClusterSequence:
    cons = ak.zip({"px": ak.values_astype(ev.px, np.float64),
                   "py": ak.values_astype(ev.py, np.float64),
                   "pz": ak.values_astype(ev.pz, np.float64),
                   "E": ak.values_astype(ev.E, np.float64)})
    return fastjet.ClusterSequence(cons, fastjet.JetDefinition(fastjet.cambridge_algorithm, 1.0))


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


def lund_points(ev: ak.Array) -> tuple[np.ndarray, np.ndarray]:
    cs = cluster(ev)
    ld = cs.exclusive_jets_lund_declusterings(njets=1)
    d = np.asarray(ak.to_numpy(ak.flatten(ld.Delta, axis=None)), dtype=float)
    k = np.asarray(ak.to_numpy(ak.flatten(ld.kt, axis=None)), dtype=float)
    m = (d > 0) & (k > 0) & np.isfinite(d) & np.isfinite(k)
    x, y = np.log(1.0 / d[m]), np.log(k[m])
    keep = (x > -1) & (x < 9) & (y > -6) & (y < 6)
    return x[keep], y[keep]


def rep_panel(ev: ak.Array):
    """Constituents of the leading C/A jet in its own pT-weighted frame.

    Also returns the axes of that jet's 3 exclusive subjets and their minimum
    pairwise separation, all in the same frame.
    """
    cs = cluster(ev)
    parts = cs.exclusive_jets_constituents(1)
    cx = np.asarray(ak.flatten(parts.px, axis=None), dtype=float)
    cy = np.asarray(ak.flatten(parts.py, axis=None), dtype=float)
    cz = np.asarray(ak.flatten(parts.pz, axis=None), dtype=float)
    ce = np.asarray(ak.flatten(parts.E, axis=None), dtype=float)

    pt = np.hypot(cx, cy)
    eta = np.arcsinh(np.where(ce > 0, cz / np.maximum(ce, 1e-12), 0.0))
    phi = np.arctan2(cy, cx)
    w = np.maximum(pt, 1e-12)
    e_bar, p_bar = float(np.average(eta, weights=w)), float(np.average(phi, weights=w))

    deta, dphi = eta - e_bar, phi - p_bar
    dphi = np.where(dphi > np.pi, dphi - 2 * np.pi, dphi)
    dphi = np.where(dphi < -np.pi, dphi + 2 * np.pi, dphi)
    z = ce / max(float(ce.sum()), 1e-12)

    sub = cs.exclusive_jets_constituents(3)
    nsub = int(ak.to_numpy(ak.num(sub, axis=1))[0])
    ax, ay = [], []
    for s in range(nsub):
        sx = np.asarray(ak.flatten(sub[0, s].px, axis=None), dtype=float)
        sy = np.asarray(ak.flatten(sub[0, s].py, axis=None), dtype=float)
        sz = np.asarray(ak.flatten(sub[0, s].pz, axis=None), dtype=float)
        se = np.asarray(ak.flatten(sub[0, s].E, axis=None), dtype=float)
        sw = np.maximum(np.hypot(sx, sy), 1e-12)
        seta = np.arcsinh(np.where(se > 0, sz / np.maximum(se, 1e-12), 0.0))
        sphi = np.arctan2(sy, sx)
        # wrap the subjet centroid into the same phi branch as the jet axis
        sphi = sphi + 2 * np.pi * np.round((p_bar - sphi) / (2 * np.pi))
        ax.append(float(np.average(seta, weights=sw)) - e_bar)
        ay.append(float(np.average(sphi, weights=sw)) - p_bar)
    ax, ay = np.array(ax), np.array(ay)
    sep = [float(np.hypot(ax[a] - ax[b], ay[a] - ay[b]))
           for a in range(len(ax)) for b in range(a + 1, len(ax))]
    return deta, dphi, pt, z, ax, ay, (min(sep) if sep else 0.0)


def draw_rep(ax, deta, dphi, pt, z, title, axes_xy=None):
    sc = ax.scatter(deta, dphi, c=z, s=np.minimum(pt * 8, 220), cmap="viridis",
                    edgecolors="k", linewidths=0.25)
    if axes_xy is not None:
        mx, my = axes_xy
        for i, (x, y) in enumerate(zip(mx, my)):
            ax.add_patch(plt.Circle((x, y), 0.15, fill=False, ec="red", lw=1.2))
            ox = 0.50 * x / max(np.hypot(x, y), 1e-9)
            oy = 0.50 * y / max(np.hypot(x, y), 1e-9)
            ax.annotate("prong %d" % (i + 1), (x, y),
                        xytext=(np.clip(ox, -0.82, 0.82), np.clip(oy, -0.82, 0.82)),
                        fontsize=7, color="red", ha="center", va="center",
                        arrowprops=dict(arrowstyle="-|>", color="red", lw=0.9,
                                        shrinkA=2, shrinkB=1, mutation_scale=8),
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\eta$")
    ax.set_ylabel(r"$\Delta\phi$")
    ax.set_title(title, fontsize=9)
    plt.colorbar(sc, ax=ax, label="energy fraction $z$", fraction=0.046, pad=0.04)


def draw_density(ax, deta, dphi, title):
    h = ax.hist2d(deta, dphi, bins=60, range=[[-R_VIEW, R_VIEW]] * 2,
                  cmap="viridis", norm=matplotlib.colors.LogNorm())
    ax.set_xlim(-R_VIEW, R_VIEW)
    ax.set_ylim(-R_VIEW, R_VIEW)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\eta$")
    ax.set_ylabel(r"$\Delta\phi$")
    ax.set_title(title, fontsize=9)
    plt.colorbar(h[3], ax=ax, label="constituents / cell", fraction=0.046, pad=0.04)


def draw_lund(ax, x, y, title):
    h = ax.hist2d(x, y, bins=60, cmap="viridis", norm=matplotlib.colors.LogNorm())
    ax.set_xlabel(r"$\ln(1/\Delta)$")
    ax.set_ylabel(r"$\ln(k_T)$")
    ax.set_title(title, fontsize=9)
    plt.colorbar(h[3], ax=ax, label="splittings / cell", fraction=0.046, pad=0.04)


def plot_arm(arm: str) -> None:
    stats = json.loads((EXP / "bin_figure_stats.json").read_text())
    gated = json.loads((EXP / "prototype_distance_evolution_10bin.json").read_text())
    gb = {b["bin"]: b for b in gated["classes"][arm]["bins"]}
    rows = {b["bin"]: b for b in stats["classes"][arm]["bins"]}

    z = np.load(EXP / "prototype_distance_evolution.npz")
    cval = 1 if arm == "top" else 0
    arm_idx = np.where(z["preds"] == cval)[0]
    own = (z["dist_to_top"] if cval == 1 else z["dist_to_qcd"])[arm_idx]
    edges = np.quantile(own, np.linspace(0, 1, 11))
    edges[-1] += 1e-9
    bin_of = np.clip(np.digitize(own, edges) - 1, 0, 9)

    events = load_awkward(DATA_DIR / "test.h5", max_events=None, lazy=False)[0]

    fig = plt.figure(figsize=(11.0, 11.0))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.55,
                           top=0.92, bottom=0.05, left=0.06, right=0.95)
    rng = np.random.RandomState(42)

    for col, b in enumerate(SHOWN_BINS):
        r = rows[b]
        g = gb[b]
        idx = arm_idx[bin_of == b]
        sample = np.sort(rng.choice(idx, size=min(N_SAMPLE, len(idx)), replace=False))
        deta, dphi, _, _ = constituent_frame(events[sample])
        lx, ly = lund_points(events[sample])

        rep = r["rep"]
        r_deta, r_dphi, r_pt, r_z, mx, my, min_dr = rep_panel(
            events[np.array([rep["index"]])])
        marks = (rep["tau32"] < 0.5) and (min_dr > 0.15)

        ax1 = fig.add_subplot(gs[0, col])
        draw_rep(ax1, r_deta, r_dphi, r_pt, r_z,
                 "m=%.0f GeV, $\\tau_{32}$=%.2f, purity=%.2f\nmin$\\Delta R$=%.2f%s"
                 % (rep["mass"], rep["tau32"], r["purity"], min_dr,
                    " (3 prongs)" if marks else " (no prongs)"),
                 axes_xy=(mx, my) if marks else None)

        ax2 = fig.add_subplot(gs[1, col])
        draw_density(ax2, deta, dphi,
                     "girth=%.3f, $n_{cons}$=%.0f" % (r["girth"], r["n_const"]))

        ax3 = fig.add_subplot(gs[2, col])
        draw_lund(ax3, lx, ly,
                  "$n_{SD}$=%.1f, $z_g$=%.3f, $\\theta_g$=%.3f"
                  % (r["n_sd"], g["zg"], g["theta_g"]))

    fig.suptitle(f"{arm.upper()} — representative jet / constituent density / Lund plane "
                 f"by prototype-distance bin", fontsize=13)
    out = EXP / f"bin_evol_{arm}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["top", "qcd"], required=True)
    plot_arm(ap.parse_args().arm)
