"""Regenerate the four status-only Lund planes at the paper's resolution.

The untracked archive/make_lund_status.py produced 561x481 figures after the
2026-11 plotting restyle (arcefn/utils/plotting.py), while the paper embeds the
2026-08 figures (1502x1240, figsize 9x7).  This script keeps the archived event
selection -- 2000 events per prediction status, seed 42, cached ArcFace class
centers, no forward pass -- and reproduces the paper's figure size and serif
style.  It also asserts that the selection matches the recorded
experiments/lund_status.json, so the embedded figures and the artifact agree.

Run from D:\\research\\ArcEFN:
  .\\.venv\\Scripts\\python.exe scripts/figures/plot_lund_status.py
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arcefn.data.loader import load_events_by_indices
from arcefn.utils.physics import get_lund_coordinates
from arcefn.utils.paths import EXPERIMENTS

_mpl = matplotlib
_mpl.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
})

STATUS = [
    ("tp", "True Positive (top correct)", "tp"),
    ("fp", "False Positive (QCD mistaken)", "fp"),
    ("tn", "True Negative (QCD correct)", "tn"),
    ("fn", "False Negative (top missed)", "fn"),
]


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


def plot_lund_plane_paper(events, label: str, save_path: str) -> bool:
    """The pre-3a9d162 plotting style: figsize 9x7, 200 dpi, tight bbox."""
    ln_inv_delta, ln_kt = get_lund_coordinates(events)
    if len(ln_inv_delta) == 0:
        print(f"Warning: no Lund coordinates for {label}")
        return False
    plt.figure(figsize=(9, 7))
    plt.hist2d(ln_inv_delta, ln_kt, bins=50, cmap="viridis", cmin=1)
    plt.colorbar(label="Splitting Density")
    plt.xlabel(r"$\ln(1/\Delta)$")
    plt.ylabel(r"$\ln(k_t)$")
    plt.title(f"Lund Plane ({label})")
    plt.grid(True, alpha=0.1)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_dir", default="experiments/robustness_s16_m05")
    ap.add_argument("--out_dir", default=r"D:\research\ArcEFN-paper\paper\figures")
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
             for k, _, _ in STATUS]
    phys_idx = np.unique(np.concatenate(parts))
    rng.shuffle(phys_idx)

    if os.path.exists(args.json):
        rec = json.load(open(args.json))
        assert rec["n_physics_sample"] == len(phys_idx), (
            f"selection drift: recorded {rec['n_physics_sample']}, now {len(phys_idx)}")
        for k, _, _ in STATUS:
            n_rec = rec["panels"][k]["n_plotted"]
            n_now = int(masks[k][phys_idx].sum())
            assert n_rec == n_now, f"panel {k}: recorded {n_rec}, now {n_now}"
        print(f"selection matches {args.json}: {len(phys_idx)} events, "
              f"{args.per_group}/status")

    test_h5 = EXPERIMENTS.parent / "data" / "top_tagging" / "test.h5"
    events = load_events_by_indices(test_h5, phys_idx)
    os.makedirs(args.out_dir, exist_ok=True)
    for key, label, stem in STATUS:
        out = os.path.join(args.out_dir, f"lund_status_{stem}.png")
        ok = plot_lund_plane_paper(events[masks[key][phys_idx]], label, out)
        print(f"  {key}: n={int(masks[key][phys_idx].sum())} -> {out} {'OK' if ok else 'SKIP'}")
    print(f"[COMPLETE] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
