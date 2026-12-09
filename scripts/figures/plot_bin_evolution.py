"""Fig 6/7: what the model sees as a jet moves away from its prototype.

Rows (one distinct story per row, no duplicated quantity):
  row 1  medoid jet of the bin  : that jet's m, tau32, min dR, plus the BIN-LEVEL
         purity and prong fraction P(tau32<0.5) kept clearly separate
  row 2  constituent cloud      : E-fraction-weighted girth about the momentum-sum
         axis (the Table 3 definition) and <n_cons>; every jet is rotated so its
         leading kT-exclusive (R=1) subjet sits at a fixed angle
  row 3  C/A primary Lund plane : <ln kT>, <ln(1/Delta)>, <n_splits> computed from
         the same ungroomed points that are drawn

Row 1's m, tau32 and min dR are measured on the ONE jet drawn in the panel; the
purity and prong fraction are bin-level.  Girth and <n_cons> are bin means from
bin_figure_stats.json, the same numbers Table 3 quotes.

Typography is authored at 7.5 in wide and the paper prints the figure at 6.5 in
(textwidth), so effective pt = authored pt * 6.5 / 7.5.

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
from matplotlib.colors import LogNorm, Normalize

from arcefn.utils.figure_style import apply_style
from arcefn.data.loader import load_awkward
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

EXP = EXPERIMENTS / "robustness_s16_m05"
SHOWN_BINS = (0, 5, 9)
R_VIEW = 1.0
LUND_X = (-1.0, 9.0)
LUND_Y = (-6.0, 6.0)
N_SAMPLE = 1500

# Alignment convention: proper rotation of the (dEta, dPhi) plane, leading
# kT-exclusive R=1 subjet mapped onto +dEta (0 deg), handedness preserved.
FIXED_ANGLE = 0.0

# Authored at AUTHOR_W in, printed at PRINTED_W in.
AUTHOR_W, PRINTED_W = 7.5, 6.5
TICK_PT, LABEL_PT, TITLE_PT, ANNOT_PT = 9.0, 10.0, 11.0, 9.0
DPI = 240


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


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


def aligned_constituent_frame(ev: ak.Array):
    """Constituents about the momentum-sum axis, rotated to a fixed leading-subjet angle.

    Each jet is clustered with kT-exclusive R=1 subjets; the leading (highest-pT)
    subjet direction (dEta, dPhi) is rotated onto FIXED_ANGLE (0 deg = +dEta) by a
    proper rotation of the plane.  Returns the flattened coordinates plus the
    leading-subjet angle per jet before and after the rotation.
    """
    deta_out, dphi_out, pt_out, z_out = [], [], [], []
    angle_before, angle_after = [], []
    for one in ev:
        px = np.asarray(one.px, dtype=float)
        py = np.asarray(one.py, dtype=float)
        pz = np.asarray(one.pz, dtype=float)
        en = np.asarray(one.E, dtype=float)
        pt = np.hypot(px, py)
        eta = np.arcsinh(np.divide(pz, pt, out=np.zeros_like(pz), where=pt > 0))
        phi = np.arctan2(py, px)

        jpt = np.hypot(px.sum(), py.sum())
        jeta = np.arcsinh(pz.sum() / jpt) if jpt > 0 else 0.0
        jphi = np.arctan2(py.sum(), px.sum())
        deta = eta - jeta
        dphi = wrap(phi - jphi)

        cons = ak.Array({"px": px, "py": py, "pz": pz, "E": en})
        cs = fastjet.ClusterSequence(cons, fastjet.JetDefinition(fastjet.kt_algorithm, 1.0))
        subs = cs.exclusive_jets(3)
        alpha = 0.0
        if len(subs):
            lead = max(subs, key=lambda j: float(j.pt))
            se = float(lead.eta) - jeta
            sp = wrap(float(lead.phi) - jphi)
            theta = np.arctan2(sp, se)
            angle_before.append(theta)
            alpha = FIXED_ANGLE - theta
            angle_after.append(wrap(theta + alpha))
        c, s = np.cos(alpha), np.sin(alpha)
        deta_out.append(deta * c - dphi * s)
        dphi_out.append(deta * s + dphi * c)
        pt_out.append(pt)
        z_out.append(en / max(en.sum(), 1e-12))

    return (np.concatenate(deta_out), np.concatenate(dphi_out),
            np.concatenate(pt_out), np.concatenate(z_out),
            np.asarray(angle_before), np.asarray(angle_after))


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


def note(ax, text: str, y: float = 0.02, color: str = "black", size: float = ANNOT_PT):
    ax.text(0.02, y, text, transform=ax.transAxes, va="bottom", ha="left",
            fontsize=size, color=color, zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def draw_rep(ax, deta, dphi, pt, z, title, axes_xy=None):
    sc = ax.scatter(deta, dphi, c=z, s=np.minimum(pt * 8, 220), cmap="viridis",
                    norm=Normalize(0, 1), edgecolors="k", linewidths=0.25)
    if axes_xy is not None:
        mx, my = axes_xy
        for i, (x, y) in enumerate(zip(mx, my)):
            ax.add_patch(plt.Circle((x, y), 0.15, fill=False, ec="red", lw=1.2))
            ox = 0.50 * x / max(np.hypot(x, y), 1e-9)
            oy = 0.50 * y / max(np.hypot(x, y), 1e-9)
            ax.annotate("prong %d" % (i + 1), (x, y),
                        xytext=(np.clip(ox, -0.82, 0.82), np.clip(oy, -0.82, 0.82)),
                        fontsize=ANNOT_PT, color="red", ha="center", va="center",
                        arrowprops=dict(arrowstyle="-|>", color="red", lw=0.9,
                                        shrinkA=2, shrinkB=1, mutation_scale=10),
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\eta$")
    ax.set_ylabel(r"$\Delta\phi$")
    ax.set_title(title, fontsize=TITLE_PT, pad=4)
    ax.tick_params(labelsize=TICK_PT)
    return sc


def draw_density(ax, deta, dphi, title, norm):
    h = ax.hist2d(deta, dphi, bins=60, range=[[-R_VIEW, R_VIEW]] * 2,
                  cmap="viridis", norm=norm)
    ax.set_xlim(-R_VIEW, R_VIEW)
    ax.set_ylim(-R_VIEW, R_VIEW)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\eta$")
    ax.set_ylabel(r"$\Delta\phi$")
    ax.set_title(title, fontsize=TITLE_PT, pad=4)
    ax.tick_params(labelsize=TICK_PT)
    return h[3]


def draw_lund(ax, x, y, title, norm):
    h = ax.hist2d(x, y, bins=60, range=[LUND_X, LUND_Y], cmap="viridis", norm=norm)
    ax.set_xlabel(r"$\ln(1/\Delta)$")
    ax.set_ylabel(r"$\ln(k_T)$")
    ax.set_title(title, fontsize=TITLE_PT, pad=4)
    ax.tick_params(labelsize=TICK_PT)
    return h[3]


def plot_arm(arm: str) -> None:
    stats = json.loads((EXP / "bin_figure_stats.json").read_text())
    rows = {b["bin"]: b for b in stats["classes"][arm]["bins"]}

    z = np.load(EXP / "prototype_distance_evolution.npz")
    cval = 1 if arm == "top" else 0
    arm_idx = np.where(z["preds"] == cval)[0]
    own = (z["dist_to_top"] if cval == 1 else z["dist_to_qcd"])[arm_idx]
    edges = np.quantile(own, np.linspace(0, 1, 11))
    edges[-1] += 1e-9
    bin_of = np.clip(np.digitize(own, edges) - 1, 0, 9)

    events = load_awkward(DATA_DIR / "test.h5", max_events=None, lazy=False)[0]
    rng = np.random.RandomState(42)

    cols = []
    for b in SHOWN_BINS:
        r = rows[b]
        idx = arm_idx[bin_of == b]
        sample = np.sort(rng.choice(idx, size=min(N_SAMPLE, len(idx)), replace=False))
        evs = events[sample]

        d1e, d1p, p1, z1 = constituent_frame(evs)
        d2e, d2p, p2, z2, ang_b, ang_a = aligned_constituent_frame(evs)
        lx, ly = lund_points(evs)

        rep = r["rep"]
        r_deta, r_dphi, r_pt, r_z, mx, my, min_dr = rep_panel(events[np.array([rep["index"]])])
        marks = (rep["tau32"] < 0.5) and (min_dr > 0.15)

        dev = np.abs(wrap(ang_a - FIXED_ANGLE))
        assert len(dev) == 0 or dev.max() < 1e-6, dev.max()
        print(f"{arm} bin{b}: leading-subjet angle "
              f"{np.degrees(np.median(ang_b)):+7.2f} -> "
              f"{np.degrees(np.median(ang_a)):+7.2f} deg (median), "
              f"|after-0deg| max {np.degrees(dev).max():.2e} deg, n={len(ang_a)}")

        cols.append(dict(b=b, r=r, n_jets=len(evs), d1e=d1e, d1p=d1p, p1=p1, z1=z1,
                         d2e=d2e, d2p=d2p, p2=p2, z2=z2, lx=lx, ly=ly,
                         r_deta=r_deta, r_dphi=r_dphi, r_pt=r_pt, r_z=r_z,
                         mx=mx, my=my, min_dr=min_dr, marks=marks))

    # one shared norm per row, across the three columns
    h2 = [np.histogram2d(c["d2e"], c["d2p"], bins=60, range=[[-R_VIEW, R_VIEW]] * 2)[0]
          for c in cols]
    h3 = [np.histogram2d(c["lx"], c["ly"], bins=60, range=[LUND_X, LUND_Y])[0] for c in cols]
    norm2 = LogNorm(vmin=1, vmax=max(h.max() for h in h2))
    norm3 = LogNorm(vmin=1, vmax=max(h.max() for h in h3))
    for c, h in zip(cols, h2):
        i, j = np.unravel_index(h.argmax(), h.shape)
        x0 = -R_VIEW + (i + 0.5) * (2 * R_VIEW) / h.shape[0]
        y0 = -R_VIEW + (j + 0.5) * (2 * R_VIEW) / h.shape[1]
        print(f"{arm} bin{c['b']}: aligned density mode at "
              f"(dEta, dPhi)=({x0:+.3f}, {y0:+.3f}), peak {int(h.max())}")

    fig = plt.figure(figsize=(AUTHOR_W, 8.4))
    gs = gridspec.GridSpec(3, 4, figure=fig, width_ratios=[1, 1, 1, 0.045],
                          hspace=0.50, wspace=0.10, top=0.93, bottom=0.055,
                          left=0.075, right=0.945)

    mappable = {}
    for col, c in enumerate(cols):
        r, b = c["r"], c["b"]

        ax1 = fig.add_subplot(gs[0, col])
        mappable[1] = draw_rep(
            ax1, c["r_deta"], c["r_dphi"], c["r_pt"], c["r_z"],
            "bin %d  $\\langle d\\rangle$=%.2f" % (b, r["dist_own"]),
            axes_xy=(c["mx"], c["my"]) if c["marks"] else None)
        note(ax1, "medoid jet (one jet):\n$m$=%.0f GeV, $\\tau_{32}$=%.2f\n"
                  "min$\\Delta R$=%.2f%s"
             % (r["rep"]["mass"], r["rep"]["tau32"], c["min_dr"],
                " (3 prongs)" if c["marks"] else " (no prongs)"), y=0.02)
        ax1.text(0.98, 0.98, "bin-level:\npurity=%.2f\nP($\\tau_{32}$<0.5)=%.1f%%"
                 % (r["purity"], 100 * r["frac_tau32_lt_half"]),
                 transform=ax1.transAxes, ha="right", va="top", fontsize=ANNOT_PT,
                 color="0.25", zorder=6,
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

        ax2 = fig.add_subplot(gs[1, col])
        mappable[2] = draw_density(ax2, c["d2e"], c["d2p"],
                                  "girth=%.3f, $\\langle n_{cons}\\rangle$=%.0f"
                                  % (r["girth"], r["n_const"]), norm2)
        note(ax2, "E-weighted $\\Delta R$, constituents\n"
                  "frame: momentum-sum axis\n"
                  "aligned: lead $k_T$ $\\to 0^\\circ$")

        ax3 = fig.add_subplot(gs[2, col])
        mappable[3] = draw_lund(ax3, c["lx"], c["ly"], "C/A primary (ungroomed)", norm3)
        note(ax3, "$\\langle\\ln k_T\\rangle$=%.2f, $\\langle\\ln(1/\\Delta)\\rangle$=%.2f\n"
                  "$\\langle n_{splits}\\rangle$=%.1f per jet"
             % (c["ly"].mean(), c["lx"].mean(), len(c["lx"]) / c["n_jets"]))

    labels = {1: "energy fraction $z$\n(shared norm across row)",
              2: "constituents / cell\n(shared norm across row)",
              3: "splittings / cell\n(shared norm across row)"}
    for row in (1, 2, 3):
        cax = fig.add_subplot(gs[row - 1, 3])
        cb = fig.colorbar(mappable[row], cax=cax)
        cb.set_label(labels[row], fontsize=LABEL_PT)
        cb.ax.tick_params(labelsize=TICK_PT)

    fig.suptitle(f"{arm.upper()} arm -- prototype-distance bins 0, 5, 9", fontsize=13)
    out = EXP / f"bin_evol_{arm}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["top", "qcd"], required=True)
    args = ap.parse_args()
    apply_style()
    matplotlib.rcParams.update({
        "font.size": ANNOT_PT,
        "axes.labelsize": LABEL_PT,
        "axes.titlesize": TITLE_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": TICK_PT,
        "axes.grid": False,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
    })
    plot_arm(args.arm)


if __name__ == "__main__":
    main()
