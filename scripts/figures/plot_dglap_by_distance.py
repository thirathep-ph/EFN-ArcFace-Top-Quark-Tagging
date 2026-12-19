"""Paper figure: bounded DGLAP exponents alpha and beta vs prototype-distance bin.

Top panel: alpha (soft divergence exponent); bottom panel: beta (hard-tail
exponent), shared x axis over the 10 distance bins (model view, within the
predicted class). Open markers sit on a fit bound (within 1e-6), filled
markers are free. Reads experiments/robustness_s16_m05/dglap_by_distance.json
(produced by scripts/analysis/compute_dglap_by_distance.py with alpha in
[-2, 0] and beta in [0, 10]) and writes the paper figure plus an identical
copy in experiments/.

Run from D:\\research\\ArcEFN:
  .\\.venv\\Scripts\\python.exe scripts/figures/plot_dglap_by_distance.py
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arcefn.utils.figure_style import (apply_style, add_grid, save_fig, COLORS, DPI,
                                       fig_size, TICK_SIZE, LEGEND_SIZE)

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
JSON = EXP / "robustness_s16_m05" / "dglap_by_distance.json"
PAPER_FIGURES = Path(os.environ.get(
    "ARCEFN_PAPER_FIGURES", ROOT.parent / "ArcEFN-paper" / "paper" / "figures"))
OUT = PAPER_FIGURES / "dglap_by_distance.png"
COPY = EXP / "robustness_s16_m05" / "dglap_by_distance.png"

PRINTED_W_CM = 16.5
TOL = 1e-6
BOUNDS = {"alpha": (-2.0, 0.0), "beta": (0.0, 10.0)}
ARMS = [("qcd", "QCD"), ("top", "Top")]

apply_style()
plt.rcParams.update({"legend.fontsize": LEGEND_SIZE})

d = json.load(open(JSON))


def pinned(values, key):
    lo, hi = BOUNDS[key]
    return [min(abs(v - lo), abs(v - hi)) < TOL for v in values]


n_pins = {key: sum(pinned([r[key] for r in d[arm]], key).count(True)
                  for arm, _ in ARMS) for key in BOUNDS}

fig, (a1, a2) = plt.subplots(2, 1, sharex=True,
                            figsize=fig_size(PRINTED_W_CM / 2.54, aspect=0.8))

for arm, label in ARMS:
    rows = d[arm]
    bins = np.array([r["bin"] for r in rows])
    color = COLORS[arm]
    for ax, key in ((a1, "alpha"), (a2, "beta")):
        vals = np.array([r[key] for r in rows])
        pins = pinned(vals, key)
        ax.plot(bins, vals, "-", color=color, lw=1.2, label=label, zorder=2)
        ax.scatter(bins, vals, s=20, zorder=3,
                   facecolors=["white" if p else color for p in pins],
                   edgecolors=color, linewidths=0.9)

a1.axhline(-0.8895, color="0.35", ls="--", lw=0.9, label="QCD reference (TN)")
a2.axhline(0.0, color="0.35", ls="--", lw=0.9, label=r"bound ($\beta=0$)")

a1.annotate(r"QCD bin 0: grooming-truncated $z_g$ ($R^2\approx 0$)",
            xy=(0, 0), xytext=(1.6, 0.27), fontsize=TICK_SIZE, color="0.25",
            arrowprops=dict(arrowstyle="-", color="0.45", lw=0.6))
a1.text(9.45, -1.9,
        f"open = at bound ({n_pins['beta']} $\\beta$ pins, {n_pins['alpha']} $\\alpha$ pins)",
        ha="right", va="bottom", fontsize=TICK_SIZE, color="0.25")

a1.set_ylabel(r"$\alpha$ (soft divergence exponent)")
a2.set_ylabel(r"$\beta$ (hard-tail exponent)")
a2.set_xlabel("prototype-distance bin (0 = near $\\rightarrow$ 9 = far)")
a1.set_ylim(-2.05, 0.45)
a2.set_ylim(-0.15, 3.6)
a2.set_xticks(range(10))
a1.legend(loc="lower left")
a2.legend(loc="upper right")
add_grid(a1)
add_grid(a2)
fig.tight_layout()

OUT.parent.mkdir(parents=True, exist_ok=True)
save_fig(fig, OUT, dpi=DPI)
shutil.copyfile(OUT, COPY)
print("saved", OUT)
print("copied", COPY)
