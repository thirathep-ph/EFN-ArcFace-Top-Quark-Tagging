"""2x2 comparison of frozen backbones with and without an ArcFace head.

Rows: EFN (top), ParT (bottom). Columns: frozen embedding geometry (left),
post-hoc head decision geometry in two-prototype cosine coordinates (right).
Embeddings are L2-normalised before PCA, matching the paper's protocol.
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
    ids = np.random.default_rng(42).choice(len(e), size=min(N, len(e)), replace=False)
    e = e[ids]
    if normalize:
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-10
    return e, y[ids]


def panel(ax, pts: np.ndarray, y: np.ndarray, label: str, title: str,
          annot: str, show_legend: bool) -> None:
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
    p_efn = PCA(n_components=2, random_state=42).fit_transform(e_efn)
    p_par = PCA(n_components=2, random_state=42).fit_transform(e_par)
    specs = [
        (p_efn, y_efn, "(a)", "Frozen EFN", "2-PC cum2 = 0.9005"),
        (cos_efn, y_ce, "(b)", "Frozen EFN + ArcFace", "head cosines (2 prototypes)"),
        (p_par, y_par, "(c)", "Frozen ParT", "2-PC cum2 = 0.8337"),
        (cos_par, y_cp, "(d)", "Frozen ParT + ArcFace", "head cosines (2 prototypes)"),
    ]
    for i, (ax, (pts, y, label, title, annot)) in enumerate(zip(axes.flat, specs)):
        panel(ax, pts, y, label, title, annot, show_legend=(i == 0))
    fig.suptitle("Frozen backbones: embedding geometry and post-hoc head decisions",
                 fontsize=TITLE_SIZE)
    fig.tight_layout(rect=[0, 0, 1, 0.95], pad=0.7)
    save_fig(fig, OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
