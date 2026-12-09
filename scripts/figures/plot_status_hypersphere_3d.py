"""Regenerate status_hypersphere_3d.png with an honest z-axis.

The previous figure let matplotlib auto-scale the third axis to +-0.01, which
magnifies 0.0013 of genuine off-plane thickness into apparent 3-D structure and
contradicts the paper's own "two dimensions are enough" claim. Here the axes are
locked to the unit sphere (+-1) and the off-plane residual is reported as a
number in the panel titles instead of being drawn as if it were structure.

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

from arcefn.utils.figure_style import (apply_style, add_grid, save_fig, fig_size,
                                      FONT_SIZE, LABEL_SIZE, TITLE_SIZE,
                                      TICK_SIZE, LEGEND_SIZE, CLASS_COLORS)

EXP = Path(r"D:\research\ArcEFN\experiments\robustness_s16_m05")
OUT_PNG = EXP / "status_hypersphere_3d.png"
OUT_JSON = EXP / "status_hypersphere_3d.json"

# figure_style contract: authored canvas = printed width * 4/3 and fixed native
# sizes, so effective print size = native * 3/4.  This figure prints at 17 cm;
# scale the contract sizes by 3/4 * authored/printed so the same effective size
# holds on this (wider) canvas.  Titles stay at the native contract size: they
# are the widest artists, and scaling them inflates the tight bbox, which would
# shrink every other element on the page.
PRINTED_IN = 17.0 / 2.54
AUTHORED_IN = fig_size(7.4, aspect=0.52)[0]
FONT_SCALE = 0.75 * AUTHORED_IN / PRINTED_IN

# Okabe-Ito, colourblind safe, and double-coded by marker.
STATUS = {
    "TP": dict(n=190018, color="#D55E00", marker="o"),
    "TN": dict(n=181017, color="#0072B2", marker="s"),
    "FP": dict(n=20897, color="#CC79A7", marker="^"),
    "FN": dict(n=12068, color="#009E73", marker="D"),
}


def main() -> int:
    d = np.load(EXP / "prototype_distance_evolution.npz")
    X, labels, preds = d["X_norm"], d["labels"], d["preds"]
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)

    # prototypes from the checkpoint
    import torch_directml
    import torch
    ck = torch.load(EXP / "checkpoint.pt", map_location=torch_directml.device(), weights_only=False)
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
    sample = rng.choice(len(Xn), size=min(60000, len(Xn)), replace=False)

    apply_style()
    matplotlib.rcParams.update({
        "font.size":        LABEL_SIZE * FONT_SCALE,
        "axes.labelsize":   LABEL_SIZE * FONT_SCALE,
        "axes.titlesize":   TITLE_SIZE,
        "xtick.labelsize":  TICK_SIZE * FONT_SCALE,
        "ytick.labelsize":  TICK_SIZE * FONT_SCALE,
        "legend.fontsize":  LEGEND_SIZE * FONT_SCALE,
        "figure.titlesize": TITLE_SIZE,
    })
    fig = plt.figure(figsize=fig_size(7.4, aspect=0.54))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)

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
                    label=f"{name} ({st['n']:,})")
        ax2.scatter(coords[m, 0], coords[m, 1], s=size, lw=0,
                    color=st["color"], marker=st["marker"], alpha=alpha,
                    label=f"{name} ({st['n']:,})", zorder=5 if err else 3)
    for j, wl in enumerate(("QCD", "Top")):
        c = np.array([W[j] @ e1, W[j] @ e2])
        for a in (ax3, ax2):
            if a is ax3:
                a.scatter([c[0]], [c[1]], [0], marker="*", s=190, color="k", zorder=6)
            else:
                a.scatter([c[0]], [c[1]], marker="*", s=190, color="k", zorder=6)
        rad = c / (np.linalg.norm(c) + 1e-12)
        ax2.annotate(f"$w_{{{wl}}}$",
                     c + 0.14 * rad,
                     ha="center", va="center", zorder=9,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.6))

    lim = 1.0
    ax3.set_xlim(-lim, lim); ax3.set_ylim(-lim, lim); ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect((1, 1, 1))
    ax3.view_init(elev=22, azim=-60)
    ax3.set_xlabel("$a_1$"); ax3.set_ylabel("$a_2$"); ax3.set_zlabel("$a_3$")
    ax3.set_title(f"on the unit sphere: distance from the prototype plane\nmean {off_norm.mean():.4f}, max {off_norm.max():.4f} (axes locked to $\\pm1$)")

    ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim, lim)
    ax2.set_aspect("equal")
    ax2.set_xlabel("$a_1$")
    ax2.set_ylabel("$a_2$")
    ax2.set_title("face-on: classes separate by angle along the circle")
    add_grid(ax2)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
               markerscale=2.2, framealpha=0.95,
               handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("Embedding on $S^{63}$ projected onto the plane spanned by the two prototypes")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    save_fig(fig, str(OUT_PNG), to_paper=False)
    print("wrote", OUT_PNG)

    OUT_JSON.write_text(json.dumps({
        "protocol": "unit-normalised test embeddings projected onto the orthonormal 2-plane basis {e1 = w_Top, e2 = w_QCD - (w_QCD.e1)e1}; "
                    "points are drawn on the unit sphere at their in-plane angle; the off-plane residual is the distance from span{w_QCD,w_Top}, reported numerically in the panel title; axes locked to +-1 so no auto-scaled z-axis can exaggerate it",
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
    }, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
