"""DGLAP exponents and fit quality versus prototype-distance bin.

Three stacked panels (one per coefficient: alpha, beta, R^2) sharing the
bin axis. Lines: QCD arm (blue), Top arm (red). Open markers denote a
coefficient sitting on its fit bound (alpha = 0 or beta = 0); filled
markers are free. Data: experiments/robustness_s16_m05/dglap_by_distance.json
(per-bin bounded power-law fits, same values as paper Table 8).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arcefn.utils.figure_style import apply_style
from arcefn.utils.paths import EXPERIMENTS

EXP = EXPERIMENTS / "robustness_s16_m05"
COLORS = {"qcd": "#1f77b4", "top": "#d62728"}
LABELS = {"qcd": "QCD", "top": "Top"}


def main() -> None:
    apply_style()
    data = json.loads((EXP / "dglap_by_distance.json").read_text())
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.2), sharex=True)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.94, bottom=0.09, hspace=0.65)

    for arm in ("qcd", "top"):
        rows = sorted(data[arm], key=lambda r: r["bin"])
        bins = np.array([r["bin"] for r in rows], dtype=float)
        alpha = np.array([r["alpha"] for r in rows], dtype=float)
        beta = np.array([r["beta"] for r in rows], dtype=float)
        r2 = np.array([r["r2"] for r in rows], dtype=float)

        ax = axes[0]
        ax.plot(bins, alpha, color=COLORS[arm], lw=1.8, label=LABELS[arm])
        ax.scatter(bins[np.abs(alpha) > 1e-9], alpha[np.abs(alpha) > 1e-9],
                   s=34, color=COLORS[arm], zorder=5)
        ax.scatter(bins[np.abs(alpha) <= 1e-9], alpha[np.abs(alpha) <= 1e-9],
                   s=52, facecolors="none", edgecolors=COLORS[arm], linewidths=1.2, zorder=5)

        ax = axes[1]
        ax.plot(bins, beta, color=COLORS[arm], lw=1.8)
        ax.scatter(bins[beta > 1e-9], beta[beta > 1e-9],
                   s=34, color=COLORS[arm], zorder=5)
        ax.scatter(bins[beta <= 1e-9], beta[beta <= 1e-9],
                   s=52, facecolors="none", edgecolors=COLORS[arm], linewidths=1.2, zorder=5)

        ax = axes[2]
        ax.plot(bins, r2, color=COLORS[arm], lw=1.8)
        ax.scatter(bins, r2, s=34, color=COLORS[arm], zorder=5)

    axes[0].set_ylabel(r"$\alpha$ (soft exponent)")
    axes[0].set_ylim(-1.45, 0.18)
    axes[0].axhline(0.0, color="gray", lw=0.9, ls="--")
    axes[0].axhline(-1.0, color="gray", lw=0.9, ls=":")
    axes[0].legend(loc="lower left", fontsize=9)
    axes[0].annotate("open marker = at bound", xy=(0.98, 0.06), xycoords="axes fraction",
                     ha="right", fontsize=8.5, color="0.3")

    axes[1].set_ylabel(r"$\beta$ (hard-tail exponent)")
    axes[1].set_ylim(-0.18, 3.45)
    axes[1].axhline(0.0, color="gray", lw=0.9, ls="--")

    axes[2].set_ylabel(r"$R^2$ (fit quality)")
    axes[2].set_ylim(-0.08, 1.08)
    axes[2].axhline(1.0, color="gray", lw=0.9, ls="--")
    axes[2].set_xlabel("prototype-distance bin (0 = near, 9 = far)")
    axes[2].set_xticks(range(10))
    for ax in axes:
        ax.set_xlabel("prototype-distance bin (0 = near, 9 = far)")
        ax.set_xticks(range(10))
        ax.tick_params(labelbottom=True)

    fig.suptitle("Bounded DGLAP exponents and fit quality by distance bin", fontsize=12, fontweight="bold")
    out = EXP / "dglap_by_distance.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
