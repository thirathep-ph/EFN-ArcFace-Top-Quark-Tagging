"""Make combined POC figure for paper."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path

import matplotlib as _mpl
_mpl.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 11,
    "axes.labelsize": 12, "axes.titlesize": 13.5,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
})


_root = Path(__file__).resolve().parents[2]
exp = _root / "experiments" / "poc_injection_scan.png"
mass = _root / "experiments" / "poc_mass_decoupled.png"

# The composite embeds raster panels, so a stale panel silently ships old
# numbers. Refuse to build when a panel predates its results artifact.
for png, res in [(exp, _root / "experiments" / "poc_injection_scan_results.json"),
                 (mass, _root / "experiments" / "poc_mass_decoupled_results.json")]:
    # 60 s tolerance: producers save the PNG just before the JSON.
    if png.stat().st_mtime + 60 < res.stat().st_mtime:
        raise SystemExit(f"STALE: {png.name} older than {res.name}; rerun its producer")

img_exp = mpimg.imread(str(exp))
img_mass = mpimg.imread(str(mass))

h_exp, w_exp = img_exp.shape[:2]
h_mass, w_mass = img_mass.shape[:2]

# Printed at \textwidth (16.5 cm): 6.3 in printed -> 8.4 in authored.
# The tight bbox grows ~0.19 in around the (a)/(b) labels, which still
# leaves the embedded panels' native 11 pt fonts at ~8.3 pt in print.
fig_w = 6.3 * 4 / 3
fig_h_top = fig_w * h_exp / w_exp
fig_h_bot = fig_w * h_mass / w_mass
gap = 0.14
fig_h = fig_h_top + fig_h_bot + gap

fig = plt.figure(figsize=(fig_w, fig_h))

ax_top = fig.add_axes([0, (fig_h_bot + gap) / fig_h, 1, fig_h_top / fig_h])
ax_top.imshow(img_exp)
ax_top.axis('off')

ax_bot = fig.add_axes([0, 0, 1, fig_h_bot / fig_h])
ax_bot.imshow(img_mass)
ax_bot.axis('off')

ax_top.text(-0.01, 1.01, '(a)', transform=ax_top.transAxes,
            fontsize=12, fontweight='bold', va='bottom')
ax_bot.text(-0.01, 1.01, '(b)', transform=ax_bot.transAxes,
            fontsize=12, fontweight='bold', va='bottom')

for out in (_root.parent / "ArcEFN-paper" / "paper" / "figures" / "poc_combined.png",):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=320, bbox_inches='tight', pad_inches=0.05)
    print(f"Saved: {out}")
plt.close()
