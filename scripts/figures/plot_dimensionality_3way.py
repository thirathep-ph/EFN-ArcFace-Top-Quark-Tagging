import json, os, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from arcefn.utils.figure_style import apply_style, add_grid, fig_size, COLORS

inp = pathlib.Path("experiments/dim_3way_full.json")
dat = json.loads(inp.read_text())

heads = ["ArcFace", "CosLinear", "Linear"]
# S=63 is common to all heads (stated in the caption); titles only carry what differs.
labels = [r"ArcFace, $m{=}0.5$", r"CosLinear, $m{=}0$", r"Linear (Euclid.)"]
# Okabe-Ito colours from the shared palette: red / orange / green stay distinct
# from the grey grid and from each other (also separated by ls + marker).
styles = [dict(color=COLORS["top"], ls="-", marker="o"),
          dict(color=COLORS["orange"], ls="--", marker="s"),
          dict(color=COLORS["green"], ls=":", marker="^")]

apply_style()
# canvas = printed width * 4/3 (universal figure contract)
fig, axes = plt.subplots(1, 3, figsize=fig_size(6.5, aspect=2.45 / 6.65), sharey=True)
fig.subplots_adjust(wspace=0.38, left=0.075, right=0.99, top=0.91, bottom=0.16)

# contract type scale raised ~40% from the x0.80 low end (effective at print
# (x3/4): tick 8.6, label 8.9, title 9.2 -- inside tick <=10 / label <=11 bands)
TICK_PT, LABEL_PT, TITLE_PT, ANNOT_PT = 11.5, 11.9, 12.3, 11.5
x = np.arange(1, 7)
for i, (ax, h, lab) in enumerate(zip(axes, heads, labels)):
    cum = np.cumsum(dat[h]["pca_top6"]) * 100
    st = styles[i]
    ax.plot(x, cum, lw=0.9, ms=3, mec="0.25", mew=0.35, **st, zorder=3)
    # PC2 is annotated, not enlarged: same modest marker, thin black ring.
    ax.plot([2], [cum[1]], marker=st["marker"], ms=3.5, mfc=st["color"],
            mec="black", mew=0.5, ls="none", zorder=4)
    ax.annotate(f"2 PCs: {cum[1]:.1f}%", xy=(2, cum[1]),
                xytext=(0.06, 0.05), textcoords="axes fraction",
                ha="left", va="bottom", fontsize=ANNOT_PT)
    ax.set_xlim(0.8, 6.2)
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.tick_params(labelsize=TICK_PT)
    add_grid(ax, axis="y")
    ax.set_title(f"({chr(97+i)}) {lab}", fontsize=TITLE_PT, pad=4)

axes[1].set_xlabel("Principal component rank", fontsize=LABEL_PT)
for ax in axes:
    ax.set_ylabel("Cumulative variance (%)", fontsize=LABEL_PT)
    ax.tick_params(labelleft=True)
# no legend: every panel is titled with its head; ArcFace is the solid red subject curve

PAPER_FIGURES = pathlib.Path(os.environ.get(
    "ARCEFN_PAPER_FIGURES",
    pathlib.Path(__file__).resolve().parents[2].parent / "ArcEFN-paper" / "paper" / "figures"))
out = PAPER_FIGURES / "dimensionality_3way.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"saved to {out} {out.stat().st_size} bytes")
plt.close(fig)
