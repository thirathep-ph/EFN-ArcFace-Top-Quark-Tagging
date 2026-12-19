"""Fig 12: SoftDrop z_g spectra along the prototype-distance coordinate.

For each predicted class (QCD arm, Top arm) the 404k test jets are split into
10 equal-frequency bins of arccos distance to the prototype the model chose.
The figure overlays the nearest, middle and farthest bin of each arm on
log-log axes, with the DGLAP 1/z_g expectation as a dashed guide.  A spectrum
parallel to the guide is soft (QCD-like); one rising with z_g is hard
(top-decay-like).  Read this directly: no fitted exponent is displayed.

Usage (from D:\\research\\ArcEFN):
  .\\.venv\\Scripts\\python.exe scripts/figures/plot_zg_spectra_by_distance.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arcefn.utils.figure_style import apply_style, fig_size, COLORS, LEGEND_SIZE

EXP = Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05"
D = np.load(EXP / "prototype_distance_evolution.npz")
ZG, PRED, DOWN = D["zg"], D["preds"], D["dist_to_own"]

PAPER_FIGURES = Path(os.environ.get(
    "ARCEFN_PAPER_FIGURES",
    Path(__file__).resolve().parents[2].parent / "ArcEFN-paper" / "paper" / "figures"))
PAPER = PAPER_FIGURES / "dglap_spectra_by_distance.png"  # distinct from the alpha/beta paper figure
COPY = EXP / "dglap_by_distance.png"

SHOWN = (0, 5, 9)
COLOURS = plt.cm.viridis(np.linspace(0.15, 0.85, len(SHOWN)))


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=fig_size(6.5, aspect=0.45), sharey=True)
    edges = np.geomspace(0.1, 0.5, 31)
    c = np.sqrt(edges[1:] * edges[:-1])
    for ax, arm, name in zip(axes, (0, 1), ("QCD arm", "Top arm")):
        m = PRED == arm
        dd, z = DOWN[m], ZG[m]
        q = np.quantile(dd, np.linspace(0, 1, 11))
        q[-1] += 1e-12
        idx = np.clip(np.digitize(dd, q) - 1, 0, 9)
        for b, col in zip(SHOWN, COLOURS):
            zz = z[(idx == b) & (z > 0.1) & (z < 0.5)]
            h, _ = np.histogram(zz, bins=edges, density=True)
            ok = h > 0
            ax.plot(np.log(c[ok]), np.log(h[ok]), color=col, lw=1.0,
                    label=f"bin {b} (nearer)" if b == 0 else f"bin {b}")
        x = np.linspace(np.log(0.1), np.log(0.5), 10)
        ax.plot(x, -x - 1.0, "k--", lw=0.8, label=r"$1/z_g$ (DGLAP)")
        ax.set_title(name)
        ax.set_xlabel(r"$\ln z_g$")
    axes[0].set_ylabel(r"$\ln P(z_g)$")
    axes[0].legend()
    axes[1].legend(loc="lower left", fontsize=LEGEND_SIZE)
    fig.tight_layout()
    for out in (PAPER, COPY):
        fig.savefig(out)
    print("wrote", PAPER, "and", COPY)


if __name__ == "__main__":
    main()
