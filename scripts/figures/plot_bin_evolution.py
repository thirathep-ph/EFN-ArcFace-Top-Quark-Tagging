"""Fig 6/7: what the model sees as a jet moves away from its prototype.

Restored 3x3 composition from c33389c (per-panel colour scales), with only the
content corrections:

  row 1  medoid jet of the bin : its m, tau32, min dR, bin purity and the
         prong density P(tau32<0.5)
  row 2  constituent cloud     : girth (constituent-only, energy-fraction
         weighted, about the momentum-sum axis) and <n_cons>; every jet is
         rotated so its leading kT-exclusive (R=1) subjet lies at +dEta
         (0 deg), proper rotation with handedness preserved
  row 3  C/A primary Lund plane: <ln kT>, <ln(1/Delta)>, <n_splits> from the
         same ungroomed points that are drawn

Row 1's m, tau32 and min dR are measured on the ONE jet drawn in the panel;
purity and prong density are bin-level.  Girth and <n_cons> are bin means from
bin_figure_stats.json.  The loader exposes the 200 constituent slots only; the
trailing truth-level record of test.h5 is never used.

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
from matplotlib.colors import LogNorm
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator
from matplotlib.transforms import Bbox

from arcefn.utils.figure_style import apply_style
from arcefn.data.loader import load_awkward
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

EXP = EXPERIMENTS / "robustness_s16_m05"
SHOWN_BINS = (0, 5, 9)
R_VIEW = 1.0
N_SAMPLE = 1500

# Alignment convention: proper rotation of the (dEta, dPhi) plane, leading
# kT-exclusive R=1 subjet mapped onto +dEta (0 deg), handedness preserved.
FIXED_ANGLE = 0.0

# Authored at AUTHOR_W in, printed at PRINTED_W in.
AUTHOR_W, PRINTED_W, FIG_H = 7.5, 6.5, 8.0
TICK_PT, LABEL_PT, TITLE_PT, ANNOT_PT, SUPTITLE_PT = 9.0, 10.0, 10.5, 9.0, 11.0
DPI = 240
CBARS: list = []


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def cluster(ev: ak.Array) -> fastjet.ClusterSequence:
    cons = ak.zip({"px": ak.values_astype(ev.px, np.float64),
                   "py": ak.values_astype(ev.py, np.float64),
                   "pz": ak.values_astype(ev.pz, np.float64),
                   "E": ak.values_astype(ev.E, np.float64)})
    return fastjet.ClusterSequence(cons, fastjet.JetDefinition(fastjet.cambridge_algorithm, 1.0))


def aligned_constituent_frame(ev: ak.Array):
    """Constituents about the momentum-sum axis, rotated to a fixed leading angle.

    Each jet is clustered with kT-exclusive R=1 subjets; the leading (highest-pT)
    subjet direction is rotated onto FIXED_ANGLE (0 deg = +dEta) by a proper
    rotation of the plane (handedness preserved).  Returns the flattened
    coordinates and the leading-subjet angle per jet before/after rotation.
    """
    deta_out, dphi_out = [], []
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
        assert len(subs), "sampled jet has no kT-exclusive subjet"
        lead = max(subs, key=lambda j: float(j.pt))
        theta = np.arctan2(wrap(float(lead.phi) - jphi), float(lead.eta) - jeta)
        alpha = FIXED_ANGLE - theta
        angle_before.append(theta)
        angle_after.append(wrap(theta + alpha))

        c, s = np.cos(alpha), np.sin(alpha)
        deta_out.append(deta * c - dphi * s)
        dphi_out.append(deta * s + dphi * c)

    return (np.concatenate(deta_out), np.concatenate(dphi_out),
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
    ax, ay, spts = [], [], []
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
        spts.append(float(np.hypot(sx.sum(), sy.sum())))
    ax, ay = np.array(ax), np.array(ay)
    sep = [float(np.hypot(ax[a] - ax[b], ay[a] - ay[b]))
           for a in range(len(ax)) for b in range(a + 1, len(ax))]
    return deta, dphi, pt, z, ax, ay, (min(sep) if sep else 0.0), np.array(spts)


def draw_rep(ax, deta, dphi, pt, z, title, axes_xy=None):
    order = np.argsort(-pt)  # largest first: small constituents stay visible on top
    sc = ax.scatter(deta[order], dphi[order], c=z[order], s=np.minimum(pt[order] * 8, 220),
                    cmap="viridis", alpha=0.65, edgecolors="white", linewidths=0.45)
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
            ax.add_patch(plt.Circle((x, y), pr, fill=False, ec="red", lw=1.2, zorder=6))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\eta$", labelpad=1)
    ax.set_ylabel(r"$\Delta\phi$", labelpad=1)
    ax.set_title(title, fontsize=TITLE_PT)
    ax.tick_params(labelsize=TICK_PT, pad=1.5)
    cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("energy fraction $z$", fontsize=ANNOT_PT, labelpad=1)
    cb.ax.tick_params(labelsize=TICK_PT, pad=1.5)
    CBARS.append(cb)


def draw_density(ax, deta, dphi, title):
    h = ax.hist2d(deta, dphi, bins=60, range=[[-R_VIEW, R_VIEW]] * 2,
                  cmap="viridis", norm=LogNorm())
    ax.set_xlim(-R_VIEW, R_VIEW)
    ax.set_ylim(-R_VIEW, R_VIEW)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\eta$", labelpad=1)
    ax.set_ylabel(r"$\Delta\phi$", labelpad=1)
    ax.set_title(title, fontsize=TITLE_PT)
    ax.tick_params(labelsize=TICK_PT, pad=1.5)
    ax.tick_params(axis="y", pad=4.5)  # clears the x/y corner tick labels
    cb = plt.colorbar(h[3], ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("constituents / cell", fontsize=ANNOT_PT, labelpad=1)
    cb.ax.tick_params(labelsize=TICK_PT, pad=1.5)
    CBARS.append(cb)


def draw_lund(ax, x, y, title):
    h = ax.hist2d(x, y, bins=60, cmap="viridis", norm=LogNorm())
    xs, ys = float(x.max() - x.min()), float(y.max() - y.min())
    ax.set_xlim(float(x.min()) - 0.05 * xs, float(x.max()) + 0.05 * xs)
    ax.set_ylim(float(y.min()) - 0.05 * ys, float(y.max()) + 0.05 * ys)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    ax.set_xlabel(r"$\ln(1/\Delta)$", labelpad=1)
    ax.set_ylabel(r"$\ln(k_T)$", labelpad=1)
    ax.set_title(title, fontsize=TITLE_PT, pad=10)
    ax.tick_params(labelsize=TICK_PT, pad=1.5)
    cb = plt.colorbar(h[3], ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("splittings / cell", fontsize=ANNOT_PT, labelpad=1)
    cb.ax.tick_params(labelsize=TICK_PT, pad=1.5)
    CBARS.append(cb)


def fix_colorbars(fig, max_ticks: int = 4) -> None:
    """Keep at most max_ticks colourbar labels, all inside the norm range.

    Matplotlib draws tick labels outside the axes view interval too, which at
    7.5 in collides with the neighbouring panel; filtering fixes that.
    """
    fig.canvas.draw()
    for cb in CBARS:
        ax = cb.ax
        lo, hi = ax.get_ylim()
        ticks = [t for t in ax.get_yticks() if lo - 1e-9 <= t <= hi + 1e-9]
        if not ticks:
            ticks = [lo, hi]
        if len(ticks) > max_ticks:
            idx = np.unique(np.linspace(0, len(ticks) - 1, max_ticks).round().astype(int))
            ticks = [ticks[i] for i in idx]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
    fig.canvas.draw()


def clear_colorbars() -> None:
    CBARS.clear()


def audit_text_layout(fig, tag: str) -> None:
    """Numerically check text-text and text-axes overlaps on the real artists."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    extents = [t.get_window_extent(renderer) for t in texts]

    def where(t):
        return "fig" if t.axes is None else (t.axes.get_title() or t.axes.get_label() or "ax")

    problems = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            hit = Bbox.intersection(extents[i], extents[j])
            if hit is not None and hit.width > 0.5 and hit.height > 0.5:
                problems.append(f"text-text: {texts[i].get_text()!r} [{where(texts[i])}] "
                                f"{tuple(extents[i].extents)} <-> "
                                f"{texts[j].get_text()!r} [{where(texts[j])}] "
                                f"{tuple(extents[j].extents)}")
    axes_extents = {ax: ax.get_window_extent(renderer) for ax in fig.axes}
    for t, bb in zip(texts, extents):
        for ax, ab in axes_extents.items():
            if ax is t.axes:
                continue
            hit = Bbox.intersection(bb, ab)
            if hit is not None and hit.width > 0.5 and hit.height > 0.5:
                problems.append(f"text-axes: {t.get_text()!r} [{where(t)}] "
                                f"{tuple(bb.extents)} <-> axes "
                                f"{(ax.get_title() or ax.get_label())!r} "
                                f"{tuple(ab.extents)}")
    if problems:
        for p in problems:
            print("  ", p)
        raise RuntimeError(f"{tag}: {len(problems)} layout overlaps")
    print(f"{tag}: overlap check clean ({len(texts)} texts, {len(fig.axes)} axes)")


def plot_arm(arm: str) -> None:
    clear_colorbars()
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
    assert ak.max(ak.num(events, axis=1)) <= 200, "loader exposed a record past slot 199"
    rng = np.random.RandomState(42)

    fig = plt.figure(figsize=(AUTHOR_W, FIG_H))
    # Old 3x3 composition, opened up so the nine per-panel colourbars fit at 7.5 in.
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.8, wspace=0.9,
                           top=0.88, bottom=0.05, left=0.06, right=0.92)

    for col, b in enumerate(SHOWN_BINS):
        r = rows[b]
        idx = arm_idx[bin_of == b]
        sample = np.sort(rng.choice(idx, size=min(N_SAMPLE, len(idx)), replace=False))
        evs = events[sample]

        d2e, d2p, ang_b, ang_a = aligned_constituent_frame(evs)
        lx, ly = lund_points(evs)

        rep = r["rep"]
        r_deta, r_dphi, r_pt, r_z, mx, my, min_dr, sub_pt = rep_panel(
            events[np.array([rep["index"]])])
        marks = (rep["tau32"] < 0.5) and (min_dr > 0.15)

        dev = np.abs(wrap(ang_a - FIXED_ANGLE))
        assert len(dev) == 0 or dev.max() < 1e-9, dev.max()
        print(f"{arm} bin{b}: leading-subjet angle "
              f"{np.degrees(np.median(ang_b)):+7.2f} -> "
              f"{np.degrees(np.median(ang_a)):+7.2f} deg (median), "
              f"|after-0deg| max {np.degrees(dev).max():.2e} deg, n={len(ang_a)}")

        ax1 = fig.add_subplot(gs[0, col])
        hdr = {0: "near", 5: "middle", 9: "far"}[b]
        draw_rep(ax1, r_deta, r_dphi, r_pt, r_z,
                 "bin %d (%s)\n" % (b, hdr) +
                 "m=%.0f GeV, $\\tau_{32}$=%.2f\n"
                 "purity=%.2f, P($\\tau_{32}$<.5)=%.0f%%\n"
                 "min$\\Delta R$=%.2f%s"
                 % (rep["mass"], rep["tau32"], r["purity"],
                    100 * r["frac_tau32_lt_half"], min_dr,
                    " (3 prongs)" if marks else " (no prongs)"),
                 axes_xy=(mx, my, sub_pt) if marks else None)

        ax2 = fig.add_subplot(gs[1, col])
        t2 = "girth=%.3f, $n_{cons}$=%.0f" % (r["girth"], r["n_const"])
        t2 += "\nlead $k_T$ subjet $\\to 0^\\circ$"
        draw_density(ax2, d2e, d2p, t2)

        ax3 = fig.add_subplot(gs[2, col])
        draw_lund(ax3, lx, ly,
                  "$\\langle\\ln k_T\\rangle$=%.2f, $\\langle\\ln(1/\\Delta)\\rangle$=%.2f\n"
                  "$\\langle n_{splits}\\rangle$=%.1f per jet"
                  % (ly.mean(), lx.mean(), len(lx) / len(evs)))

    fig.suptitle(f"{arm.upper()} arm -- medoid jet / constituent density / "
                 f"C/A primary Lund plane by prototype-distance bin",
                 fontsize=SUPTITLE_PT)
    fix_colorbars(fig)
    audit_text_layout(fig, arm)

    out = EXP / f"bin_evol_{arm}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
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
