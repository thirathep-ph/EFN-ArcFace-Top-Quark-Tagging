"""KS distance of each distance bin's z_g spectrum from the DGLAP 1/z_g shape.

Reference CDF on [0.1, 0.5] for p(z) ∝ 1/z:  F(z) = ln(z/0.1) / ln(5).
Bootstrap CI by resampling events within the bin; finite-sample null 95% is
1.36/sqrt(n) (Kolmogorov).  Bins flagged with a reason are the ones where the
reference itself is not interpretable.

Writes experiments/robustness_s16_m05/dglap_bin_agreement.json and
experiments/robustness_s16_m05/dglap_agreement.png, and prints LaTeX table rows.

Usage (from D:\\research\\ArcEFN):
  .\\.venv\\Scripts\\python.exe scripts/analysis/compute_dglap_bin_agreement.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arcefn.utils.figure_style import apply_style, fig_size

EXP = Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05"
LO, HI = 0.1, 0.5
LN5 = np.log(HI / LO)

# Bins where the 1/z_g reference is not interpretable, with the reason.
FLAGS = {
    ("QCD", 0): "grooming edge: SoftDrop cuts at z_cut = 0.1",
    ("QCD", 9): "impure: predicted-QCD bin with top-like content",
    ("Top", 8): "impure: predicted-Top bin with QCD-like content",
    ("Top", 9): "impure: predicted-Top bin with QCD-like content",
}

N_BOOT = 1000


def ref_cdf(z, lo=LO, hi=HI):
    return np.log(z / lo) / np.log(hi / lo)


def ks(z, lo=LO, hi=HI):
    z = np.sort(z)
    n = len(z)
    i = np.arange(1, n + 1) / n
    f = ref_cdf(z, lo, hi)
    return float(max(np.max(i - f), np.max(f - (i - 1 / n))))


def ks_two_shapes(p, q, grid):
    """KS between two continuous shapes given their densities on one grid."""
    c1 = np.cumsum(p) / np.sum(p)
    c2 = np.cumsum(q) / np.sum(q)
    return float(np.max(np.abs(c1 - c2)))


def main() -> None:
    D = np.load(EXP / "prototype_distance_evolution.npz")
    zg, pred, down, lab = D["zg"], D["preds"], D["dist_to_own"], D["labels"]
    fits = json.load(open(EXP / "dglap_by_distance.json"))
    rng = np.random.default_rng(42)
    grid = np.linspace(LO, HI, 200001)
    pdf_ref = 1.0 / grid

    out = {"protocol": {
        "z_g_range": [LO, HI],
        "reference": "p(z) proportional to 1/z; KS distance from its CDF",
        "null95": "1.36/sqrt(n) (Kolmogorov)",
        "binning": "equal-frequency of arccos distance to the predicted "
                   "prototype, within each predicted class",
        "n_events": int(len(zg)),
        "flags": {f"{k[0]}-{k[1]}": v for k, v in FLAGS.items()}},
        "arms": {}}

    for arm, name in ((0, "QCD"), (1, "Top")):
        m = pred == arm
        dd, z, l = down[m], zg[m], lab[m]
        q = np.quantile(dd, np.linspace(0, 1, 11))
        q[-1] += 1e-12
        idx = np.clip(np.digitize(dd, q) - 1, 0, 9)
        rows = []
        for b in range(10):
            sel = (idx == b) & (z > LO) & (z < HI)
            zb, lb = z[sel], l[sel]
            same = lb == arm
            point = ks(zb)
            boot = np.array([ks(rng.choice(zb, len(zb), replace=True))
                             for _ in range(N_BOOT)])
            fit = fits["qcd" if arm == 0 else "top"][b]
            pdf_fit = grid ** fit["alpha"] * (1 - grid) ** fit["beta"]
            rows.append({
                "bin": b, "n": int(len(zb)),
                "dist_mean": float(dd[idx == b].mean()),
                "ks": round(point, 4),
                "ks_ci": [round(float(np.percentile(boot, 2.5)), 4),
                          round(float(np.percentile(boot, 97.5)), 4)],
                "null95": round(1.36 / np.sqrt(len(zb)), 4),
                "n_own": int(same.sum()), "n_other": int((~same).sum()),
                "ks_own": round(ks(zb[same]), 4) if same.sum() > 100 else None,
                "ks_other": (round(ks(zb[~same]), 4)
                             if (~same).sum() > 100 else None),
                "ks_fit_vs_ref": round(ks_two_shapes(pdf_fit, pdf_ref, grid), 4),
                "alpha": fit["alpha"], "beta": fit["beta"], "r2_fit": fit["r2"],
                "flag": FLAGS.get((name, b)),
            })
        out["arms"][name] = rows

    # Grooming-edge probe: QCD bin 0, drop the SoftDrop edge and renormalise
    # the reference to the remaining window.
    m = pred == 0
    dd, z = down[m], zg[m]
    q = np.quantile(dd, np.linspace(0, 1, 11))
    q[-1] += 1e-12
    idx = np.clip(np.digitize(dd, q) - 1, 0, 9)
    z0 = z[(idx == 0) & (z > LO) & (z < HI)]
    edge = 0.15
    z0r = z0[z0 > edge]
    out["grooming_probe"] = {
        "bin": "QCD-0", "edge": edge, "n_full": int(len(z0)),
        "ks_full": round(ks(z0), 4), "n_restricted": int(len(z0r)),
        "ks_restricted": round(ks(z0r, edge, HI), 4),
        "reference": "1/z renormalised on [edge, 0.5] after dropping z < edge"}

    # Same reference fixed, per prediction status (T/F analysis).
    tf = json.load(open(EXP / "tpfp_dglap.json"))
    status = np.where(pred == lab, np.where(lab == 1, "TP", "TN"),
                      np.where(lab == 1, "FN", "FP"))
    out["status"] = {}
    for s in ("TP", "TN", "FP", "FN"):
        zs = zg[(status == s) & (zg > LO) & (zg < HI)]
        boot = np.array([ks(rng.choice(zs, len(zs), replace=True))
                         for _ in range(N_BOOT)])
        fit = tf[s]["dglap"]
        pdf_fit = grid ** fit["alpha"] * (1 - grid) ** fit["beta"]
        out["status"][s] = {
            "n": int(len(zs)), "ks": round(ks(zs), 4),
            "ks_ci": [round(float(np.percentile(boot, 2.5)), 4),
                      round(float(np.percentile(boot, 97.5)), 4)],
            "null95": round(1.36 / np.sqrt(len(zs)), 4),
            "ks_fit_vs_ref": round(ks_two_shapes(pdf_fit, pdf_ref, grid), 4)}

    (EXP / "dglap_bin_agreement.json").write_text(json.dumps(out, indent=2))
    print("wrote", EXP / "dglap_bin_agreement.json")

    apply_style()
    fig, ax = plt.subplots(figsize=fig_size(6.5, aspect=0.45))
    for name, col in (("QCD", "#0053a6"), ("Top", "#c8171f")):
        rows = out["arms"][name]
        x = [r["bin"] for r in rows]
        y = [r["ks"] for r in rows]
        lo = [r["ks"] - r["ks_ci"][0] for r in rows]
        hi = [r["ks_ci"][1] - r["ks"] for r in rows]
        ax.errorbar(x, y, yerr=[lo, hi], color=col, lw=1.0, marker="o", ms=3.2,
                    capsize=2, elinewidth=0.7, label=f"{name} arm")
        for r in rows:
            if r["flag"]:
                ax.plot([r["bin"]], [r["ks"]], marker="*", ms=9, color=col,
                        mec="black", mew=0.4, zorder=5)
    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(0, 0.24)
    ax.set_xticks(range(10))
    ax.set_xlabel("prototype-distance bin (0 = nearest, 9 = farthest)")
    ax.set_ylabel(r"KS distance to $1/z_g$")
    ax.legend(frameon=False, loc="upper right")
    ax.annotate("* reference not interpretable:\n  QCD bin 0 grooming edge,\n"
                "  QCD bin 9 and Top bins 8-9 impure", xy=(0.02, 0.62),
                xycoords="axes fraction", fontsize=6, color="0.3", va="top")
    fig.tight_layout()
    fig.savefig(EXP / "dglap_agreement.png")
    print("wrote", EXP / "dglap_agreement.png")

    print("\n% --- table rows ---")
    for name in ("QCD", "Top"):
        for r in out["arms"][name]:
            star = "$^{*}$" if r["flag"] else ""
            own = "---" if r["ks_own"] is None else f"{r['ks_own']:.3f}"
            oth = "---" if r["ks_other"] is None else f"{r['ks_other']:.3f}"
            print(f"{name} & {r['bin']}{star} & {r['n']} & {r['dist_mean']:.3f} & "
                  f"{r['alpha']:.3f} & {r['beta']:.3f} & {r['r2_fit']:.3f} & "
                  f"{r['ks']:.3f} & {r['null95']:.3f} & {own} & {oth} & "
                  f"{r['ks_fit_vs_ref']:.3f} \\\\")
    print("grooming probe:", out["grooming_probe"])


if __name__ == "__main__":
    main()
