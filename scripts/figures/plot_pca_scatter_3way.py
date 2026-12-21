import os, pathlib, json, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from arcefn.data.loader import load_awkward, JetTaggingDataset
from arcefn.utils.device import get_device
from arcefn.utils.paths import DATA_DIR
from arcefn.utils.model_loading import load_model_from_dir
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from arcefn.utils.figure_style import (apply_style, panel_label, add_grid, fig_size,
                                      COLORS, TICK_SIZE, LABEL_SIZE, TITLE_SIZE,
                                      LEGEND_SIZE, FONT_SIZE)
from matplotlib.lines import Line2D

MAX_EVENTS = 5000
MODEL_DIRS = {
    "ArcFace": "experiments/robustness_s16_m05",
    "CosLinear": "experiments/baselines_coslinear_seed_42",
    "Linear": "experiments/baselines_linear_seed_42",
}
# S=63 is common to all heads (stated in the caption); titles carry only the
# margin that differs plus the 2-PC variance.
LABELS = [r"ArcFace ($m{=}0.5$)", r"CosLinear ($m{=}0$)", r"Linear (Euclid.)"]

events, labels, _ = load_awkward(str(DATA_DIR / 'test.h5'), max_events=MAX_EVENTS, lazy=False)
labels_np = labels[:MAX_EVENTS]
ds = JetTaggingDataset(events, labels, _)

# Pass 1: project every head, so all panels can share one scale.
panels = []
for name, mdir in MODEL_DIRS.items():
    device, _ = get_device()
    model = load_model_from_dir(pathlib.Path(mdir), device)
    model.eval()
    loader = DataLoader(ds, batch_size=512, shuffle=False)
    embs = []
    with torch.no_grad():
        for x, y, w, mask, _ in loader:
            x, mask = x.to(device), mask.to(device)
            out = model(x, mask=mask)
            e = F.normalize(out[-1], p=2, dim=1)
            embs.append(e.cpu().numpy())
    embs = np.concatenate(embs, axis=0)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(embs)
    # Class prototypes projected into the same PC plane (ArcFace and
    # CosLinear only; the Linear head has no prototype). Rows are
    # [QCD, Top], L2-normalised as in the forward pass.
    if name == "ArcFace":
        proto = model.arcface_head.class_centers.detach().cpu().numpy()
    elif name == "CosLinear":
        proto = model.class_centers.detach().cpu().numpy()
    else:
        proto = None
    proj_proto = None
    if proto is not None:
        proto = proto / np.linalg.norm(proto, axis=1, keepdims=True)
        proj_proto = pca.transform(proto)
        print(name, "projected prototypes (QCD, Top):\n", np.round(proj_proto, 3))
    panels.append((name, proj, pca.explained_variance_ratio_.sum(), proj_proto))

# Pass 2: draw. Every panel is centred on its own full data bounding box,
# so no panel leaves a large empty band and no point is clipped; the
# half-width `lim` is common to all panels (15% headroom over the largest
# half-extent, so prototype markers near the box edge stay inside) and
# equal aspect keeps one data unit the same length in
# every panel and along both axes.
def _bbox_half(p):
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    return (lo + hi) / 2, (hi - lo) / 2

def _panel_points(proj, proj_proto):
    return proj if proj_proto is None else np.vstack([proj, proj_proto])

_centres_half = [_bbox_half(_panel_points(p, pp)) for _, p, _, pp in panels]
lim = np.ceil(max(h.max() for _, h in _centres_half) * 1.15 * 20) / 20

apply_style()
# authored canvas = printed width * 4/3 (universal figure contract)
fig, axes = plt.subplots(1, 3, figsize=fig_size(6.5, aspect=2.75 / 7.1))
fig.subplots_adjust(wspace=0.32, left=0.09, right=0.985, top=0.90, bottom=0.22)

for col, (name, proj, var2, proj_proto) in enumerate(panels):
    ax = axes[col]
    m_qcd = labels_np == 0
    m_top = labels_np == 1
    ax.scatter(proj[m_qcd, 0], proj[m_qcd, 1], s=7, alpha=0.45, c=COLORS["qcd"], edgecolors="none", rasterized=True)
    ax.scatter(proj[m_top, 0], proj[m_top, 1], s=7, alpha=0.45, c=COLORS["top"], edgecolors="none", rasterized=True)
    if proj_proto is not None:
        for j, key in enumerate(["qcd", "top"]):
            ax.scatter([proj_proto[j, 0]], [proj_proto[j, 1]], marker="*",
                       s=240, c=COLORS[key], edgecolors="black",
                       linewidths=0.7, zorder=6)
    ax.set_xlabel("PC1", fontsize=LABEL_SIZE)
    if col == 0:
        ax.set_ylabel("PC2", fontsize=LABEL_SIZE, labelpad=1)
    add_grid(ax)
    ax.tick_params(labelsize=TICK_SIZE)
    if col > 0:
        ax.tick_params(labelleft=False)
    (cx, cy), _ = _centres_half[col]
    ax.set_xlim(cx - lim, cx + lim)
    ax.set_ylim(cy - lim, cy + lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"({chr(97+col)}) {LABELS[col]}", fontsize=TITLE_SIZE, pad=3)
    bb = (dict(facecolor="white", edgecolor="none", alpha=1.0, pad=2)
          if col == 0 else dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.2))
    ax.text(0.03, 0.90 if col == 0 else 0.97, f"2-PC var: {var2*100:.1f}%", transform=ax.transAxes,
            ha="left", va="top", fontsize=FONT_SIZE, bbox=bb)

# single compact legend just under the panels
handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS["qcd"], markersize=3, alpha=0.8),
           Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS["top"], markersize=3, alpha=0.8),
           Line2D([0], [0], marker='*', color='w', markerfacecolor='white',
                  markeredgecolor='black', markersize=11)]
fig.legend(handles, ["QCD", "Top", "prototype (projected)"], loc="lower center", ncol=3, fontsize=LEGEND_SIZE,
           frameon=True, handlelength=0.8, handletextpad=0.25, borderpad=0.2,
           columnspacing=0.6, bbox_to_anchor=(0.5, 0.005))

PAPER_FIGURES = pathlib.Path(os.environ.get(
    "ARCEFN_PAPER_FIGURES",
    pathlib.Path(__file__).resolve().parents[2].parent / "ArcEFN-paper" / "paper" / "figures"))
out = PAPER_FIGURES / "pca_scatter_3way.png"
out.parent.mkdir(parents=True, exist_ok=True)
# 360 dpi keeps the pixel dimensions above the old 2549x1097 file after the
# empty bottom band was removed (physical layout, hence effective pt, unchanged).
fig.savefig(out, dpi=360, bbox_inches="tight")
print(f"saved {out} {out.stat().st_size}")
plt.close(fig)
