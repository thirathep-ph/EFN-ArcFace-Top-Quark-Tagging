"""Prototype-swap / angular-sweep causality test on cached embeddings.

Question: is the prototype distance coordinate merely descriptive geometry, or
does it *cause* the decision? We rotate the Top prototype direction in the
(w_QCD, w_Top) plane and re-evaluate the nearest-prototype decision rule on the
full cached test embeddings. If the coordinate is the decision rule, accuracy
must be maximal at the learned orientation, and the observables that order the
bins must change as the axis moves.

Inputs (cached, no retraining):
  experiments/robustness_s16_m05/prototype_distance_evolution.npz
      keys: X_norm, labels, mass, tau32, zg, n_constituents
  experiments/robustness_s16_m05/checkpoint.pt
      key : arcface_head.class_centers  (2, 64)

Output:
  experiments/robustness_s16_m05/causal_test_explore.json

Protocol: gamma = angle(w_QCD, w_Top) is held fixed; the Top prototype is
rotated by delta-phi in the plane spanned by the two learned prototypes,
re-classified by argmin angular distance, and Spearman rho between the bin
index (10 equal-frequency bins of distance to the rotated prototype) and each
observable is recomputed. A random-direction null with the same norm is sampled
for reference (non-identifiable for selectivity; reported for reference only).

Scope: with two prototypes the magnitude of the margin and the distance are
monotone transforms of one another, so this test measures the *axis direction*,
not a distance-vs-margin advantage. The selectivity null is degenerate: a random
direction at fixed gamma cannot be balanced in fracTop, so the p-values from that
null are NOT used as causal evidence.

Note: this file imports ``arcefn``/``awkward`` before pandas/pyarrow; the reverse
order crashes this venv with an access violation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import arcefn  # noqa: F401  (must precede pandas/pyarrow)
import awkward  # noqa: F401  # noqa: F811
import numpy as np
import torch
from scipy.stats import spearmanr

try:
    import torch_directml  # noqa: F401
except ImportError:
    pass

D = Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05"

N_BINS = 10
SEED = 42


def nrm(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None,
                        help="output JSON (default: canonical "
                             "experiments/robustness_s16_m05/causal_test_explore.json)")
    args = parser.parse_args()
    z = np.load(D / "prototype_distance_evolution.npz")
    X = z["X_norm"].astype(np.float64)
    lab = z["labels"].astype(int)
    mass = z["mass"].astype(float)
    tau32 = z["tau32"].astype(float)
    zg = z["zg"].astype(float)
    nC = z["n_constituents"].astype(float)

    sd = torch.load(str(D / "checkpoint.pt"), map_location="cpu",
                    weights_only=False)
    cc = sd["arcface_head.class_centers"].detach().cpu().numpy().astype(np.float64)
    wq = nrm(cc[0])
    wt = nrm(cc[1])
    gamma = float(np.arccos(np.clip(wq @ wt, -1.0, 1.0)))
    print(f"prototype separation gamma = {np.degrees(gamma):.2f} deg")

    def evaluate(w_top: np.ndarray) -> tuple[float, float, dict[str, float]]:
        cos_t = X @ w_top
        cos_q = X @ wq
        pred = (cos_t - cos_q > 0).astype(int)
        acc = float((pred == lab).mean())
        sel = pred == 1
        dist = np.arccos(np.clip(cos_t, -1.0, 1.0))
        own = dist[sel]
        edges = np.quantile(own, np.linspace(0.0, 1.0, N_BINS + 1))
        edges[-1] += 1e-9
        idx = np.clip(np.digitize(own, edges) - 1, 0, N_BINS - 1)
        rho: dict[str, float] = {}
        for nm, v in (("mass", mass), ("tau32", tau32), ("zg", zg),
                      ("n_const", nC)):
            means = np.asarray([v[sel][idx == b].mean() for b in range(N_BINS)])
            rho[nm] = float(spearmanr(np.arange(N_BINS), means).correlation)
        return acc, float(sel.mean()), rho

    a0, f0, r0 = evaluate(wt)
    print(f"\nbaseline acc={a0:.4f} fracTop={f0:.3f} "
          f"rho={ {k: round(v, 3) for k, v in r0.items()} }")

    u1 = nrm(wt - (wt @ wq) * wq)
    rows = []
    print("\n== in-plane rotation of w_top away from learned position ==")
    for dphi_deg in (-90, -60, -30, -15, -7.5, 0, 7.5, 15, 30, 60, 90):
        th = gamma + np.radians(dphi_deg)
        w = nrm(np.cos(th) * wq + np.sin(th) * u1)
        acc, frac_top, rho = evaluate(w)
        rows.append(dict(dphi=dphi_deg, acc=acc, frac_top=frac_top,
                         **{f"rho_{k}": v for k, v in rho.items()}))
        print(f"  dphi={dphi_deg:+6.1f} acc={acc:.4f} fracTop={frac_top:.3f} "
              f"rho_tau32={rho['tau32']:+.3f} rho_mass={rho['mass']:+.3f}")

    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(20):
        v = nrm(rng.normal(size=X.shape[1]))
        acc, frac_top, rho = evaluate(v)
        null.append((acc, frac_top, abs(rho["tau32"]), abs(rho["mass"])))
    null_a = np.asarray(null, float)

    out = dict(
        protocol=("rotate the Top prototype by delta-phi in the (w_QCD, w_Top) "
                  "plane at fixed gamma; re-classify by nearest prototype on "
                  "S^63; Spearman rho between 10 equal-frequency distance bins "
                  "and each observable; random-direction null incl. but "
                  "degenerate for selectivity (do not quote its p-values)."),
        gamma_deg=float(np.degrees(gamma)),
        baseline=dict(acc=a0, frac_top=f0, rho=r0),
        sweep=rows,
        null_acc_mean=float(null_a[:, 0].mean()),
        null_abs_rho_tau32_mean=float(null_a[:, 2].mean()),
        null_abs_rho_tau32_max=float(null_a[:, 2].max()),
    )
    out_p = args.out or (D / "causal_test_explore.json")
    if out_p == D / "causal_test_explore.json" and out_p.exists():
        print("WARNING: overwriting the canonical artifact; verify_ssot must "
              "stay green afterwards (use --out for exploratory variants).",
              flush=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {out_p}")


if __name__ == "__main__":
    main()
