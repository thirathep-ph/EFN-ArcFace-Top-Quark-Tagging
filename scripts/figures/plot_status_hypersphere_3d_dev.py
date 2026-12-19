"""EFN+ArcFace status-colored embeddings on S^2: the 2-D circle seen in 3-D.

Projects the 64-D unit-normalised embeddings onto their top-3 singular
directions, re-normalises to the unit sphere, and colours all 404k test jets
by TP/TN/FP/FN. The left panel shows the 3-D sphere with the best-fit plane;
the right panel views the same points face-on in that plane, making the
effective two-dimensionality explicit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arcefn.utils.figure_style import (  # noqa: E402
    apply_style, fig_size, save_fig, FONT_SIZE, LABEL_SIZE, TITLE_SIZE, LEGEND_SIZE,
)

D = ROOT / "experiments" / "robustness_s16_m05"
OUT = D / "status_hypersphere_3d.png"
COLORS = {"TP": "#c8171f", "TN": "#0053a6", "FP": "#e69f00", "FN": "#009e73"}


def main() -> None:
    e = np.load(D / "embeddings.npz")
    X = e["embeddings"].astype(np.float64)
    y = e["labels"].astype(int)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    try:
        import torch_directml
        _map, _path = torch_directml.device(), D / "checkpoint.pt"
    except ImportError:
        _map, _path = "cpu", D / "checkpoint_cpu.pt"
    sd = torch.load(_path, map_location=_map, weights_only=True)
    cc = sd["arcface_head.class_centers"].detach().cpu().numpy()
    cc /= np.linalg.norm(cc, axis=1, keepdims=True)
    pred = np.argmax(Xn @ cc.T, axis=1)
    status = np.where((y == 1) & (pred == 1), 0,
             np.where((y == 0) & (pred == 0), 1,
             np.where((y == 0) & (pred == 1), 2, 3)))
    names = ["TP", "TN", "FP", "FN"]

    # top-3 uncentred singular directions -> S^2, as in the earlier geometry view
    _, _, Vt = np.linalg.svd(Xn, full_matrices=False)
    P3 = Xn @ Vt[:3].T
    P3 /= np.linalg.norm(P3, axis=1, keepdims=True)
    # best-fit plane through the origin: normal = weakest singular direction
    _, s3, vt3 = np.linalg.svd(P3, full_matrices=False)
    normal = vt3[-1]
    print("off-plane |n.x| mean", float(np.abs(P3 @ normal).mean()),
          "axis ratios", np.round(s3 / s3[0], 4))
    u = vt3[0]
    v = vt3[1]
    face = np.column_stack([P3 @ u, P3 @ v])

    apply_style()
    fig = plt.figure(figsize=fig_size(5.0, aspect=0.62))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y), size=min(40000, len(y)), replace=False)

    for s, name in enumerate(names):
        m = status[idx] == s
        ax3.scatter(P3[idx[m], 0], P3[idx[m], 1], P3[idx[m], 2],
                    s=0.6, c=COLORS[name], alpha=0.25, linewidths=0, label=name)
        ax2.scatter(face[idx[m], 0], face[idx[m], 1],
                    s=0.6, c=COLORS[name], alpha=0.25, linewidths=0, label=name)

    # great circle of the best-fit plane on the sphere
    th = np.linspace(0, 2 * np.pi, 300)
    circle = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
    ax3.plot(circle[:, 0], circle[:, 1], circle[:, 2], "k--", lw=0.8, alpha=0.6)
    ax2.plot(np.cos(th), np.sin(th), "k--", lw=0.8, alpha=0.6)
    for a in (ax3, ax2):
        pass
    ax3.set_xlabel("SVD1", fontsize=LABEL_SIZE)
    ax3.set_ylabel("SVD2", fontsize=LABEL_SIZE)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_title("Projected onto $S^2$ (3-D)", fontsize=TITLE_SIZE)
    ax3.legend(loc="upper left", fontsize=LEGEND_SIZE - 1, markerscale=4)
    ax2.set_xlabel("plane axis 1", fontsize=LABEL_SIZE)
    ax2.set_ylabel("plane axis 2", fontsize=LABEL_SIZE)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_title("Same points, face-on", fontsize=TITLE_SIZE)
    ax2.legend(loc="upper left", fontsize=LEGEND_SIZE - 1, markerscale=4)
    fig.suptitle("A two-dimensional manifold embedded in the hypersphere",
                 fontsize=TITLE_SIZE)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.55)
    save_fig(fig, OUT, dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
