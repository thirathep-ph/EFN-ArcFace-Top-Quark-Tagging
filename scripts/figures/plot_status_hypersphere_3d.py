"""Regenerate status_hypersphere_3d.png with an honest z-axis.

The previous figure let matplotlib auto-scale the third axis to +-0.01, which
magnifies a mean off-plane residual of 0.0029 (max 0.0187) into apparent 3-D
structure and contradicts the paper's own "two dimensions are enough" claim.
Here the axes are fixed at +-1.06 with ticks at +-1, and the off-plane residual
is reported as a number in the panel titles instead of being drawn as structure.

Left panel: the data on the unit sphere, coloured by TP/FP/TN/FN.
Right panel: the same points viewed face-on to the prototype plane, so the
reader can see that the coloured points fill a thin band on the circle.
"""
import json
from pathlib import Path

import arcefn  # noqa: F401  (must precede pandas/pyarrow in this venv)
import awkward  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D

from arcefn.utils.figure_style import (apply_style, add_grid, save_fig, fig_size,
                                      STATUS_COLORS, TICK_SIZE, SUPTITLE_SIZE)

EXP = Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05"
OUT_PNG = EXP / "status_hypersphere_3d.png"
OUT_JSON = EXP / "status_hypersphere_3d.json"

# Okabe-Ito status colours from the shared palette, double-coded by marker.
STATUS = {
    "TP": dict(n=190018, color=STATUS_COLORS["TP"], marker="o"),
    "TN": dict(n=181017, color=STATUS_COLORS["TN"], marker="s"),
    "FP": dict(n=20897, color=STATUS_COLORS["FP"], marker="^"),
    "FN": dict(n=12068, color=STATUS_COLORS["FN"], marker="D"),
}


def main() -> int:
    d = np.load(EXP / "prototype_distance_evolution.npz")
    X, labels, preds = d["X_norm"], d["labels"], d["preds"]
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)

    # prototypes from the checkpoint
    import torch
    # Prefer the CPU-resident copy: checkpoint.pt saved from DirectML cannot
    # be unpickled by CPU-only torch builds.
    _cpu = EXP / "checkpoint_cpu.pt"
    _path = _cpu if _cpu.exists() else EXP / "checkpoint.pt"
    ck = torch.load(_path, map_location="cpu", weights_only=True)
    W = ck["arcface_head.class_centers"].detach().cpu().numpy().astype(np.float64)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)

    # plane spanned by the two prototypes; orthonormal basis of the 2-plane
    e1 = W[1] / np.linalg.norm(W[1])
    v2 = W[0] - (W[0] @ e1) * e1
    e2 = v2 / np.linalg.norm(v2)

    # off-plane coordinate = signed residual along a fixed orthonormal direction
    # in the 64-D complement of span{e1, e2}; its magnitude is the distance from
    # the plane, which is the quantity the figure is about.
    rng0 = np.random.default_rng(0)
    e3 = rng0.standard_normal(Xn.shape[1])
    e3 -= (e3 @ e1) * e1 + (e3 @ e2) * e2
    e3 /= np.linalg.norm(e3)

    off = Xn @ e3
    coords = np.stack([Xn @ e1, Xn @ e2], axis=1)
    a1, a2 = coords[:, 0], coords[:, 1]

    # residual distance from the prototype plane (>= |off| overall)
    resid = Xn - np.outer(Xn @ e1, e1) - np.outer(Xn @ e2, e2)
    off_norm = np.linalg.norm(resid, axis=1)

    status = np.empty(len(labels), dtype="<U2")
    for name, (t, p) in {"TP": (1, 1), "TN": (0, 0), "FP": (0, 1), "FN": (1, 0)}.items():
        status[(labels == t) & (preds == p)] = name

    rng = np.random.default_rng(42)
    sample = rng.choice(len(Xn), size=len(Xn), replace=False)  # full test set, seed 42 (no subsample)

    apply_style()
    # The square 3-D/2-D panels trim the tight bbox, so the canvas is widened
    # until the saved content is ~8.6 in: at print width 6.5 in that puts the
    # native sizes at ticks 7.9 / labels 8.3 / title 8.7 pt.
    # Bottom strip: the same signed angle unwrapped on a linear axis.
    fig = plt.figure(figsize=fig_size(7.55, aspect=0.80))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.35, 1.0), hspace=0.45, wspace=0.18)
    ax3 = fig.add_subplot(gs[0, 0], projection="3d")
    ax2 = fig.add_subplot(gs[0, 1])
    axlin = fig.add_subplot(gs[1, :])

    # sphere wireframe, drawn faint
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 24)
    sx, sy, sz = np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.ones_like(u), np.cos(v))
    ax3.plot_wireframe(sx, sy, sz, color="0.6", alpha=0.18, linewidth=0.4, rstride=3, cstride=3)
    # great circle = the prototype plane
    th = np.linspace(0, 2 * np.pi, 200)
    ax3.plot(np.cos(th), np.sin(th), 0 * th, "--", color="0.35", lw=0.8, alpha=0.7)

    # 3-D panel: plot the points ON the sphere (radius 1) at their in-plane
    # angle, because that is what the data are; the off-plane residual is
    # reported as a number in the title, not drawn as z-extent.
    # TN/TP first, then the sparse error classes on top so they are not buried
    for name in ("TN", "TP", "FN", "FP"):
        st = STATUS[name]
        m = sample[status[sample] == name]
        if not m.size:
            continue
        err = name in ("FP", "FN")
        size, alpha = (7.0, 0.85) if err else (3.0, 0.40)
        phi = np.arctan2(coords[m, 1], coords[m, 0])
        ax3.scatter(np.cos(phi), np.sin(phi), np.zeros_like(phi), s=size, lw=0,
                    color=st["color"], marker=st["marker"], alpha=alpha,
                    label=f"{name} ({m.size:,})")
        ax2.scatter(coords[m, 0], coords[m, 1], s=size, lw=0,
                    color=st["color"], marker=st["marker"], alpha=alpha,
                    label=f"{name} ({m.size:,})", zorder=5 if err else 3)
    ax2.plot(np.cos(th), np.sin(th), "--", color="0.35", lw=0.8, alpha=0.7, zorder=2)
    for j, wl in enumerate(("QCD", "Top")):
        c = np.array([W[j] @ e1, W[j] @ e2])
        for a in (ax3, ax2):
            if a is ax3:
                a.scatter([c[0]], [c[1]], [0], marker="*", s=190, color="k", zorder=6, clip_on=False)
            else:
                a.scatter([c[0]], [c[1]], marker="*", s=190, color="k", zorder=6, clip_on=False)
        rad = c / (np.linalg.norm(c) + 1e-12)
        phi_w = float(np.degrees(np.arctan2(c[1], c[0])))
        deg_w = f"{phi_w:+.0f}\u00b0" if abs(phi_w) > 0.5 else "0\u00b0"
        _xy = (0.74, -0.12) if wl == "Top" else (0.66, 0.90)
        ax2.annotate(f"$w_{{{wl}}}$ ({deg_w})", _xy,
                     ha="center", va="center", zorder=9,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.6))

    # ---- face-on angular annotations (right panel only) ----
    # signed in-plane angle from w_Top (e1), atan2 convention of the JSON above:
    # w_Top = 0 deg, w_QCD = +43.61 deg (prototype separation gamma).
    wtop_xy = np.array([W[1] @ e1, W[1] @ e2])
    wqcd_xy = np.array([W[0] @ e1, W[0] @ e2])
    mid_xy = wtop_xy + wqcd_xy
    mid_xy = mid_xy / np.linalg.norm(mid_xy)
    phi_mid = float(np.degrees(np.arctan2(mid_xy[1], mid_xy[0])))  # +21.8 deg
    phi_bnd = phi_mid - 180.0                                       # -158.2 deg branch
    # decision boundary: line through origin along the midpoint direction
    # (both rays equidistant from the two prototypes; -158 deg ray is the
    # branch the populated arc straddles)
    ax2.plot([-1.06 * mid_xy[0], 1.06 * mid_xy[0]],
             [-1.06 * mid_xy[1], 1.06 * mid_xy[1]],
             color="black", lw=1.3, zorder=6)
    _bl = -0.55 * mid_xy + np.array([0.12, 0.08])
    ax2.text(_bl[0], _bl[1], f"decision boundary\n({phi_bnd:.0f}\u00b0)",
             ha="center", va="center", fontsize=9.5, zorder=10,
             bbox=dict(facecolor="white", edgecolor="0.35", alpha=0.9, pad=2.5))
    # median-angle markers: radial tick + ring on the circle per status,
    # keyed by a compact interior legend (FP/FN/boundary crowd on the arc)
    phi_med = {k: float(np.degrees(np.median(np.arctan2(a2[status == k], a1[status == k]))))
               for k in STATUS}
    _handles = []
    for name in ("TP", "TN", "FP", "FN"):
        th_m = np.radians(phi_med[name])
        u = np.array([np.cos(th_m), np.sin(th_m)])
        ax2.plot([0.88 * u[0], 1.05 * u[0]], [0.88 * u[1], 1.05 * u[1]],
                 color=STATUS[name]["color"], lw=2.6, zorder=7, solid_capstyle="round")
        ax2.scatter([u[0]], [u[1]], s=48, marker="o", facecolor=STATUS[name]["color"],
                    edgecolor="black", linewidth=0.8, zorder=8)
        _handles.append(Line2D([0], [0], marker="o", color="w",
                               markerfacecolor=STATUS[name]["color"],
                               markeredgecolor="black", markersize=6,
                               label=f"{name} median {phi_med[name]:+.0f}\u00b0"))
    _leg_med = ax2.legend(handles=_handles, loc="upper center", bbox_to_anchor=(0.50, 0.90),
                          fontsize=9.0, framealpha=0.95, handletextpad=0.3, borderpad=0.4,
                          labelspacing=0.25, title="median angle on circle", title_fontsize=9.0)
    ax2.add_artist(_leg_med)  # keep both legends (counts legend added below)

    lim = 1.06
    ax3.set_xlim(-lim, lim); ax3.set_ylim(-lim, lim); ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect((1, 1, 1))
    ax3.view_init(elev=22, azim=-60)
    ax3.set_xticks([-1, 0, 1]); ax3.set_yticks([-1, 0, 1]); ax3.set_zticks([-1, 0, 1])
    ax3.tick_params(labelsize=TICK_SIZE)
    ax3.set_xlabel("$a_1$"); ax3.set_ylabel("$a_2$"); ax3.set_zlabel("$a_3$")
    # short enough to fit inside the small 3-D axes box (see layout_guard.py)
    # short title: the off-plane mean/max are quoted in the caption and JSON
    ax3.set_title("on the unit sphere")

    ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim, lim)
    ax2.tick_params(pad=4)
    ax2.set_aspect("equal")
    ax2.set_xlabel("$a_1$")
    ax2.set_ylabel("$a_2$")
    ax2.set_title("face-on: classes separate by angle")
    add_grid(ax2)

    # ---- bottom panel: signed angle unwrapped (seam in the empty +20 deg region) ----
    from scipy.ndimage import gaussian_filter1d
    seam = 20.0
    phi_deg_s = np.degrees(np.arctan2(a2[sample], a1[sample]))
    u_s = (phi_deg_s - seam) % 360.0
    nb = 120
    u_edges = np.linspace(0.0, 360.0, nb + 1)
    u_cent = 0.5 * (u_edges[:-1] + u_edges[1:])
    u_fine = np.linspace(0.0, 360.0, 4 * nb, endpoint=False)
    st_s = status[sample]
    for name in ("TN", "TP", "FP", "FN"):  # errors last, on top
        h, _ = np.histogram(u_s[st_s == name], bins=u_edges)
        dens = h / max(h.sum(), 1) / (u_edges[1] - u_edges[0])
        dens = gaussian_filter1d(dens, 5.0, mode="wrap")
        _xs = np.concatenate([u_cent - 360.0, u_cent, u_cent + 360.0])
        dens = np.interp(u_fine, _xs, np.concatenate([dens, dens, dens]))
        axlin.plot(u_fine, dens, color=STATUS[name]["color"], lw=1.8, label=name)
        axlin.fill_between(u_fine, dens, color=STATUS[name]["color"], alpha=0.13, linewidth=0)
    def _u(phi_d):
        return (phi_d - seam) % 360.0
    _marks = [(_u(0.0), "$w_{Top}$ 0°"), (_u(43.61), "$w_{QCD}$ +44°"),
              (_u(float(phi_bnd)), f"boundary {phi_bnd:.0f}°")]
    _ymax = axlin.get_ylim()[1] * 1.15
    axlin.set_ylim(-0.0015, _ymax)
    axlin.axhline(0.0, color="k", lw=1.2, zorder=5)
    for xu, lab in _marks:
        axlin.axvline(xu, color="k", lw=1.1, alpha=0.8)
        axlin.annotate(lab, (xu, _ymax * 0.97), ha="center", va="top", fontsize=9.5, zorder=10,
                       bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.6))
    _ticks = [20.0, 60.0, 120.0, 180.0, -120.0, -60.0, 0.0]
    axlin.set_xticks([_u(t) for t in _ticks])
    axlin.set_xticklabels(["+20°", "60°", "120°", "±180°", "-120°", "-60°", "0°"])
    pass  # zero line + 0.000 tick already mark density=0; edge ticks +20deg/0deg give the symmetry
    axlin.set_xlim(0, 360)
    axlin.set_xlabel("signed in-plane angle from $w_{Top}$ (deg)")
    axlin.set_ylabel("density (per degree)")
    axlin.set_title("unwrapped: density by signed angle")
    add_grid(axlin)

    # one shared status legend under the whole figure (colours are common to all panels)
    _order = ("TP", "TN", "FP", "FN")  # same order as face-on median legend and other figures
    _counts = [int((st_s == k).sum()) for k in _order]
    _shared = [Line2D([0], [0], marker=STATUS[k]["marker"], color="w",
                      markerfacecolor=STATUS[k]["color"], markeredgecolor=STATUS[k]["color"],
                      markersize=6, label=f"{k} ({n:,})")
               for k, n in zip(_order, _counts)]
    fig.legend(handles=_shared, loc="lower center", ncol=4, markerscale=1.6,
               framealpha=0.95, handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("Embedding on $S^{63}$ projected onto the plane spanned by the two prototypes",
             fontsize=SUPTITLE_SIZE, fontweight="bold")
    fig.tight_layout(rect=(0.03, 0.05, 1, 0.94))
    # 271 dpi keeps the width above the previous 2218 px at the same content size
    save_fig(fig, str(OUT_PNG), to_paper=False, dpi=271)
    print("wrote", OUT_PNG)

    OUT_JSON.write_text(json.dumps({
        "protocol": "unit-normalised test embeddings projected onto the orthonormal 2-plane basis {e1 = w_Top, e2 = w_QCD - (w_QCD.e1)e1}; "
                    "points are drawn on the unit sphere at their in-plane angle; the off-plane residual is the distance from span{w_QCD,w_Top}, reported numerically in this JSON (off_plane_abs_mean/max); axes locked to +-1 so no auto-scaled z-axis can exaggerate it",
        "n_events": int(len(labels)),
        "n_sampled": int(len(sample)),
        "prototype_angle_deg": float(np.degrees(np.arccos(np.clip(W[0] @ W[1], -1, 1)))),
        "off_plane_abs_mean": float(off_norm.mean()),
        "off_plane_abs_max": float(off_norm.max()),
        "off_plane_std": float(off_norm.std()),
        "status_counts": {k: int((status == k).sum()) for k in STATUS},
        "phi_median_deg": {k: float(np.degrees(np.median(np.arctan2(a2[status == k], a1[status == k]))))
                           for k in STATUS},
        # decision surface = perpendicular bisector of the two prototypes; the
        # bisector sits at the mean of their angles and we store its antipode,
        # which is the branch the FP/FN clouds actually straddle
        "boundary_phi_deg": float((np.degrees(0.5 * (np.arctan2(W[1] @ e2, W[1] @ e1)
                                                    + np.arctan2(W[0] @ e2, W[0] @ e1)))
                                   + 180.0 + 180.0) % 360.0 - 180.0),
        "unwrapped_panel": {
            "seam_deg": 20.0,
            "bin_width_deg": 3.0,
            "smoothing": "circular Gaussian sigma=5 bins (15 deg), mode=wrap, linearly interpolated to a 4x finer grid for display",
            "normalisation": "per-status density (counts / status sample n / bin width)",
            "sample": "all 404,000 test events (seed 42); no subsample",
        },
    }, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
