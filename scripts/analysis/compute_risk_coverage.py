"""P6: is prototype distance a usable uncertainty score?

The paper's claim is that distance to the chosen prototype is interpretable. Core asks for
"technically sound + useful". Interpretable-but-unusable is weak. This test asks whether
the coordinate does work: rank test events by confidence, abstain on the low-confidence
tail, and report risk-coverage.

Scores compared (all computed from cached arrays, no training):
  distance  : d_own = arccos(cos to the predicted prototype)   (smaller = more confident)
  margin    : |cos_Top - cos_QCD|                                (larger  = more confident)
  massonly  : |mass - 172|  (class-blind physics-only baseline: larger = farther
              from the top mass, retained first regardless of predicted class)
  random    : uniform

Metric: at each coverage level c, retain the most-confident c fraction and report error
rate. AUC of the risk-coverage curve summarises it. Also the error rate at 50%/80% coverage
and the fraction of errors captured in the least-confident 20%.

Honest framing: if distance does NOT beat margin, that is reported as a negative result -
it would mean the coordinate is descriptive but not a better uncertainty score.
"""
import json
import sys

import arcefn  # noqa: F401  must precede pandas/pyarrow
import awkward  # noqa: F401
import numpy as np
import torch

try:
    import torch_directml  # noqa: F401
except ImportError:
    pass

from arcefn.utils.paths import EXPERIMENTS, CHECKPOINT, DATA_DIR

D = str(EXPERIMENTS / "robustness_s16_m05")
RNG = np.random.default_rng(42)
COVERAGES = (0.2, 0.5, 0.8, 0.9, 1.0)


def risk_at(score, err, c):
    """Keep the top-c fraction by score (higher score = more confident)."""
    n = len(score)
    k = max(1, int(round(c * n)))
    thr = np.partition(score, n - k)[n - k]
    keep = score >= thr
    return float(err[keep].mean()), int(keep.sum())


def rc_auc(score, err):
    """Area under risk-coverage. Lower is better."""
    n = len(score)
    order = np.argsort(-score)
    cum_err = np.cumsum(err[order]) / np.arange(1, n + 1)
    # mean error over all coverage levels, weighted uniformly -> trapezoid on sorted index
    return float(cum_err.mean())


def main():
    z = np.load(f"{D}/prototype_distance_evolution.npz", allow_pickle=True)
    labels = z["labels"].astype(int)
    preds = z["preds"].astype(int)
    d_top = z["dist_to_top"].astype(float)
    d_qcd = z["dist_to_qcd"].astype(float)
    mass = z["mass"].astype(float)

    d_own = np.where(preds == 1, d_top, d_qcd)
    cos_top = np.cos(d_top)
    cos_qcd = np.cos(d_qcd)
    margin = np.abs(cos_top - cos_qcd)
    err = (preds != labels).astype(float)

    scores = {
        "distance": -d_own,                    # closer to own prototype = more confident
        "margin": margin,
        "massonly": np.abs(mass - 172.0),
        "random": RNG.random(len(err)),
    }

    out = {"protocol": "rank test events by confidence score, retain top-c fraction, "
                        "report error rate; cached arrays only, no retraining; n=404000",
           "n_events": int(len(err)),
           "baseline_error": float(err.mean()),
           "scores": {}}
    for name, s in scores.items():
        rec = {"rc_auc": rc_auc(s, err), "risk": {}}
        for c in COVERAGES:
            r, k = risk_at(s, err, c)
            rec["risk"][f"cov{int(round(c * 100))}"] = {"error_rate": r, "n_kept": k}        # fraction of all errors inside the least-confident 20% of events
        n = len(err)
        k = max(1, int(round(0.2 * n)))
        thr = np.partition(s, k - 1)[k - 1]
        low = s <= thr
        rec["err_capture_lowconf20"] = float(err[low].sum() / err.sum())
        out["scores"][name] = rec

    with open(f"{D}/risk_coverage.json", "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps({k: {"rc_auc": v["rc_auc"],
                          "err@50": v["risk"]["cov50"]["error_rate"],
                          "err@80": v["risk"]["cov80"]["error_rate"],
                          "err@90": v["risk"]["cov90"]["error_rate"],
                          "capture20": v["err_capture_lowconf20"]}
                      for k, v in out["scores"].items()}, indent=2))
    print(f"baseline_error={out['baseline_error']:.4f}")
    print("saved risk_coverage.json")


if __name__ == "__main__":
    sys.exit(main())
