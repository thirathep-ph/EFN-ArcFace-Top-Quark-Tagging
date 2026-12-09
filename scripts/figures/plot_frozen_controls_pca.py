"""2x2 comparison of frozen backbones with and without an ArcFace head.

Rows: EFN (top), ParT (bottom). Columns: frozen embedding geometry (left),
post-hoc head decision geometry in two-prototype cosine coordinates (right).
Embeddings are L2-normalised before PCA, matching the paper's protocol.
PCA is fitted on the full test set; a fixed 6,000-event subsample is drawn
for legibility, so the explained-variance annotation is the full-set value.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arcefn.utils.figure_style import (  # noqa: E402
    apply_style, fig_size, save_fig, CLASS_COLORS, add_grid,
    FONT_SIZE, LABEL_SIZE, TITLE_SIZE, TICK_SIZE, LEGEND_SIZE,
)

OUT = ROOT / "experiments" / "robustness_s16_m05" / "frozen_controls_pca.png"
PAR = ROOT.parent / "ParT-latent-geometry" / "outputs"
EFN = OUT.parent
N = 6000


def load(path: Path, key: str = "emb", normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(path)
    e = z[key].astype(np.float32)
    y = z["labels"].astype(int)
    if normalize:
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-10
    return e, y


def subsample(e: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids = np.random.default_rng(42).choice(len(e), size=min(N, len(e)), replace=False)
    return e[ids], y[ids]


def panel(ax, pts: np.ndarray, y: np.ndarray, label: str, title: str,
          annot: str, show_legend: bool, cosine: bool = False) -> None:
    for cls, name in ((0, "QCD"), (1, "Top")):
        m = y == cls
        ax.scatter(pts[m, 0], pts[m, 1], s=1.6, c=CLASS_COLORS[name],
                   alpha=0.30, linewidths=0, label=name)
    if show_legend:
        ax.legend(loc="upper left", fontsize=LEGEND_SIZE, frameon=False,
                  handletextpad=0.2, borderpad=0.2)
    ax.set_title(f"{label} {title}", fontsize=TITLE_SIZE, loc="left", pad=14)
    ax.text(0.0, 1.015, annot, transform=ax.transAxes,
            fontsize=FONT_SIZE, ha="left", va="bottom")
    if cosine:
        ax.set_xlabel(r"$\cos\theta_{\mathrm{QCD}}$", fontsize=LABEL_SIZE)
        ax.set_ylabel(r"$\cos\theta_{\mathrm{Top}}$", fontsize=LABEL_SIZE)
    else:
        ax.set_xlabel("PC1", fontsize=LABEL_SIZE)
        ax.set_ylabel("PC2", fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    add_grid(ax)


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=fig_size(4.8, aspect=1.0))
    e_efn, y_efn = load(EFN / "efn_ce_plus_arcface.npz")
    e_par, y_par = load(PAR / "part_arcface_full_test_emb.npz")
    cos_efn, y_ce = load(EFN / "frozen_efn_head_cos.npz", key="cos", normalize=False)
    cos_par, y_cp = load(PAR / "part_arcface_head_cos.npz", key="cos", normalize=False)
    pca_efn = PCA(n_components=2, random_state=42).fit(e_efn)
    pca_par = PCA(n_components=2, random_state=42).fit(e_par)
    cum_efn = pca_efn.explained_variance_ratio_.sum()
    cum_par = pca_par.explained_variance_ratio_.sum()
    p_efn, y_efn = subsample(pca_efn.transform(e_efn), y_efn)
    p_par, y_par = subsample(pca_par.transform(e_par), y_par)
    cos_efn, y_ce = subsample(cos_efn, y_ce)
    cos_par, y_cp = subsample(cos_par, y_cp)
    specs = [
        (p_efn, y_efn, "(a)", f"Frozen EFN-CE (N = {N:,})", f"2-PC cum2 = {cum_efn:.4f}", False),
        (cos_efn, y_ce, "(b)", "Frozen EFN-CE + ArcFace", "head cosines (2 prototypes)", True),
        (p_par, y_par, "(c)", f"Frozen ParT (N = {N:,})", f"2-PC cum2 = {cum_par:.4f}", False),
        (cos_par, y_cp, "(d)", "Frozen ParT + ArcFace", "head cosines (2 prototypes)", True),
    ]
    for i, (ax, (pts, y, label, title, annot, cosine)) in enumerate(zip(axes.flat, specs)):
        panel(ax, pts, y, label, title, annot, show_legend=(i == 0), cosine=cosine)
    fig.suptitle("Frozen backbones: embedding geometry and post-hoc head decisions",
                 fontsize=TITLE_SIZE)
    fig.tight_layout(rect=[0, 0, 1, 0.95], pad=0.7)
    save_fig(fig, OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
