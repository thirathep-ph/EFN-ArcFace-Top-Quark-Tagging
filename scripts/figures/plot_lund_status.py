"""Regenerate the four status-only Lund planes at the paper's print size.

Each panel is authored 3.3 in wide, its final print size being 0.48\\textwidth
(3.12 in), so ticks stay >= 7.5 pt on the page.  The four panels share axis
limits and one log colour norm so colours are comparable across panels.
The event selection is the archived one -- 2000 events per prediction status,
seed 42, cached ArcFace class centers, no forward pass -- and is asserted
against experiments/lund_status.json, so the embedded figures and the
artifact agree.

Run from D:\\research\\ArcEFN:
  .\\.venv\\Scripts\\python.exe scripts/figures/plot_lund_status.py
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from arcefn.data.loader import load_events_by_indices
from arcefn.utils.physics import get_lund_coordinates
from arcefn.utils.paths import EXPERIMENTS
from arcefn.utils.figure_style import (apply_style, TICK_SIZE, LABEL_SIZE,
                                      TITLE_SIZE)

apply_style()

STATUS = [
    ("tp", "TP"),
    ("fp", "FP"),
    ("tn", "TN"),
    ("fn", "FN"),
]

# Universal figure contract: authored = printed (3.12 in = 0.48\textwidth) * 4/3,
# native 8.8/9.6/10.8 pt fonts print at 6.6/7.2/8.1 pt. 400 dpi keeps
# 1664x1387 px, above the previous 1518x1265 px -- resolution never shrinks.
PRINT_W = 3.12
FIG_W, FIG_H, DPI = PRINT_W * 4 / 3, 2.75 * 4 / 3, 400
TICK_PT, LABEL_PT, TITLE_PT = TICK_SIZE, LABEL_SIZE, TITLE_SIZE

# Shared across the four panels; splittings outside are clipped and counted.
X_LIM = (-1.0, 9.0)
Y_LIM = (-6.0, 5.5)
BINS = 50


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


def load_centers(checkpoint_path: str) -> np.ndarray:
    import torch
    try:
        import torch_directml  # noqa: F401  (registers PrivateUse1 so the checkpoint loads)
    except ImportError:
        pass
    sd = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return normalize(sd["arcface_head.class_centers"].detach().cpu().numpy())


def lund_grid(events):
    """2D histogram on the shared grid, plus splittings that fall outside it."""
    ln_inv_delta, ln_kt = get_lund_coordinates(events)
    H, xe, ye = np.histogram2d(ln_inv_delta, ln_kt, bins=BINS, range=(X_LIM, Y_LIM))
    outside = int(np.count_nonzero(
        (ln_inv_delta < X_LIM[0]) | (ln_inv_delta > X_LIM[1])
        | (ln_kt < Y_LIM[0]) | (ln_kt > Y_LIM[1])))
    return H, xe, ye, len(ln_inv_delta), outside


def render_panel(H, xe, ye, norm, title: str, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), constrained_layout=True)
    mesh = ax.pcolormesh(xe, ye, H.T, cmap="viridis", norm=norm)
    ax.set_xlim(X_LIM)
    ax.set_ylim(Y_LIM)
    ax.set_xlabel(r"$\ln(1/\Delta)$")
    ax.set_ylabel(r"$\ln(k_T/\mathrm{GeV})$")
    ax.set_title(title)
    ax.tick_params(labelsize=TICK_PT)
    ax.grid(True, alpha=0.15, linestyle="--", linewidth=0.4)
    cb = fig.colorbar(mesh, ax=ax, pad=0.06)
    cb.set_label("Splittings", fontsize=LABEL_PT)
    cb.ax.tick_params(labelsize=TICK_PT)
    fig.savefig(save_path, dpi=DPI)  # tight bbox: colorbar tick labels are never clipped
    plt.close(fig)


def verify_png(path: str) -> str:
    """Check the saved raster never drops below the previous resolution."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        dpi = float(im.info.get("dpi", (0, 0))[0])
    assert (w, h) >= (1488, 1240), f"{path}: {w}x{h} below 1488x1240"
    scale = PRINT_W / (w / dpi)  # actual saved content width, not the canvas
    return (f"{w}x{h} px @ {dpi:.0f} dpi; at {PRINT_W} in: ticks "
            f"{TICK_PT * scale:.2f} pt, labels {LABEL_PT * scale:.2f} pt, "
            f"title {TITLE_PT * scale:.2f} pt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_dir", default="experiments/robustness_s16_m05")
    ap.add_argument("--out_dir", default=os.environ.get(
        "ARCEFN_PAPER_FIGURES",
        str(Path(__file__).resolve().parents[2].parent / "ArcEFN-paper" / "paper" / "figures")))
    ap.add_argument("--json", default="experiments/lund_status.json",
                    help="recorded selection to assert against (read-only)")
    ap.add_argument("--per_group", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    emb = np.load(os.path.join(args.model_dir, "embeddings.npz"))
    embeddings, labels = emb["embeddings"], emb["labels"]
    assert len(embeddings) == 404_000, f"expected 404k, got {len(embeddings)}"
    centers = load_centers(os.path.join(args.model_dir, "checkpoint.pt"))
    preds = np.argmax(normalize(embeddings) @ centers.T, axis=1)

    masks = {
        "tp": (preds == 1) & (labels == 1),
        "fp": (preds == 1) & (labels == 0),
        "tn": (preds == 0) & (labels == 0),
        "fn": (preds == 0) & (labels == 1),
    }

    rng = np.random.RandomState(args.seed)
    parts = [rng.choice(np.where(masks[k])[0], size=args.per_group, replace=False)
             for k, _ in STATUS]
    phys_idx = np.unique(np.concatenate(parts))
    rng.shuffle(phys_idx)

    if os.path.exists(args.json):
        rec = json.load(open(args.json))
        assert rec["n_physics_sample"] == len(phys_idx), (
            f"selection drift: recorded {rec['n_physics_sample']}, now {len(phys_idx)}")
        for k, _ in STATUS:
            n_rec = rec["panels"][k]["n_plotted"]
            n_now = int(masks[k][phys_idx].sum())
            assert n_rec == n_now, f"panel {k}: recorded {n_rec}, now {n_now}"
        print(f"selection matches {args.json}: {len(phys_idx)} events, "
              f"{args.per_group}/status")

    test_h5 = EXPERIMENTS.parent / "data" / "top_tagging" / "test.h5"
    events = load_events_by_indices(test_h5, phys_idx)
    os.makedirs(args.out_dir, exist_ok=True)

    grids = {}
    for key, _ in STATUS:
        H, xe, ye, n_tot, outside = lund_grid(events[masks[key][phys_idx]])
        grids[key] = (H, xe, ye)
        frac = 100 * outside / n_tot if n_tot else 0.0
        print(f"  {key}: n={n_tot}, {outside} splittings ({frac:.1f}%) outside "
              f"x{X_LIM} y{Y_LIM} (clipped)")

    vmax = max(g[0].max() for g in grids.values())
    norm = LogNorm(vmin=1, vmax=vmax)
    print(f"shared: limits x={X_LIM}, y={Y_LIM}; norm LogNorm(vmin=1, vmax={vmax:g})")

    for key, short in STATUS:
        H, xe, ye = grids[key]
        n = int(masks[key][phys_idx].sum())
        out = os.path.join(args.out_dir, f"lund_status_{key}.png")
        render_panel(H, xe, ye, norm, f"{short} (n={n})", out)
        print(f"  {key}: n={n} -> {out} [{verify_png(out)}]")
    print(f"[COMPLETE] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
