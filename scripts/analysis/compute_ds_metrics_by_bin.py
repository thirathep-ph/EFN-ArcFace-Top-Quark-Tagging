"""Per-bin standard classifier metrics along the model's own coordinate.

Reproduces ``experiments/robustness_s16_m05/ds_metrics_by_bin.json``, the source
of Table~tab:ds-metrics. The 404k test events are binned by equal-frequency
quantile of arccos distance to the prototype the model chose (predicted class,
regardless of correctness), then standard metrics are computed per bin with Top
as the positive class and ``cos_Top - cos_QCD`` as the score.

Usage:
    python scripts/analysis/compute_ds_metrics_by_bin.py --max-events 404000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# NOTE: arcefn imports (which load awkward) must come before sklearn/pyarrow --
# importing pyarrow first crashes the awkward native import in this venv.
from arcefn.data.loader import load_awkward
from arcefn.utils.physics import load_cached_features
from arcefn.utils.paths import EXPERIMENTS
from arcefn.utils.pred_labels import arcface_preds_from_centers

EMBEDDINGS = EXPERIMENTS / "robustness_s16_m05" / "embeddings.npz"
CHECKPOINT = EXPERIMENTS / "robustness_s16_m05" / "checkpoint.pt"
TEST_H5 = EXPERIMENTS.parent / "data" / "top_tagging" / "test.h5"
OUT_JSON = EXPERIMENTS / "robustness_s16_m05" / "ds_metrics_by_bin.json"

# Feature index from compute_features() in arcefn/utils/physics.py:
# [Mass, mSD, Mult, nSD, sqrt(d12), sqrt(d23), Tau21, Tau32, zg, theta_g]
IDX_MASS = 0
N_BINS = 10
N_BOOT = 200
RANDOM_STATE = 42


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


def load_centers(checkpoint: Path) -> np.ndarray:
    import torch
    try:
        import torch_directml  # noqa: F401  (registers PrivateUse1 so the checkpoint loads)
    except ImportError:
        pass
    sd = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    key = "arcface_head.class_centers" if "arcface_head.class_centers" in sd else "class_centers"
    return normalize(sd[key].detach().cpu().numpy().astype(np.float64))


def bin_stats(pred: np.ndarray, y: np.ndarray, score: np.ndarray) -> dict:
    from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                                 roc_auc_score)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    n = tp + fp + fn + tn
    acc = (tp + tn) / n if n else None
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    specificity = tn / (tn + fp) if (tn + fp) else None
    if recall is not None and specificity is not None:
        bal = (recall + specificity) / 2
    else:
        bal = None
    two_class = len(np.unique(y)) > 1
    return dict(n=int(n), TP=tp, FP=fp, TN=tn, FN=fn, accuracy=acc,
                precision=precision, recall=recall, f1=f1,
                specificity=specificity, balanced_accuracy=bal,
                mcc=float(matthews_corrcoef(y, pred)) if two_class else None,
                roc_auc=float(roc_auc_score(y, score)) if two_class else None,
                pr_auc=float(average_precision_score(y, score)) if two_class else None)


def bootstrap_acc_ci(pred: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT,
                     ci: float = 0.95) -> tuple[float, float]:
    rng = np.random.RandomState(RANDOM_STATE)
    n = len(y)
    accs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        accs[b] = np.mean(pred[idx] == y[idx])
    return (float(np.percentile(accs, (1 - ci) / 2 * 100)),
            float(np.percentile(accs, (1 + ci) / 2 * 100)))


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-events", type=int, default=404000)
    args = parser.parse_args()
    max_events = args.max_events

    # 1. Embeddings + labels, then margin-free predictions from the checkpoint
    d = np.load(EMBEDDINGS)
    X = d["embeddings"][:max_events].astype(np.float64)
    y = d["labels"][:max_events].astype(int)
    print(f"Loaded embeddings: {X.shape}")
    pred = arcface_preds_from_centers(X, CHECKPOINT)

    # 2. Distances to both prototypes; the model's coordinate is its own arm
    centers = load_centers(CHECKPOINT)  # rows = QCD, Top (verified)
    cos = np.clip(normalize(X) @ centers.T, -1.0, 1.0)  # cols = QCD, Top
    score = cos[:, 1] - cos[:, 0]
    d_own = np.arccos(np.clip(cos[np.arange(len(pred)), pred], -1.0, 1.0))
    print(f"accuracy = {float((pred == y).mean()):.4f}")

    # 3. Physics features for the mass column (same event order)
    events, _, _ = load_awkward(str(TEST_H5), max_events=max_events, lazy=False)
    mass = load_cached_features(events)[:, IDX_MASS].astype(np.float64)

    # 4. Equal-frequency bins of distance to the predicted prototype
    edges = np.quantile(d_own, np.linspace(0.0, 1.0, N_BINS + 1))
    edges[-1] += 1e-9
    idx = np.clip(np.digitize(d_own, edges) - 1, 0, N_BINS - 1)

    bins = []
    for b in range(N_BINS):
        m = idx == b
        row = {"bin": b, "dist_mean": float(d_own[m].mean()),
               "mass_mean": float(mass[m].mean())}
        row.update(bin_stats(pred[m], y[m], score[m]))
        row["accuracy_ci_lo"], row["accuracy_ci_hi"] = bootstrap_acc_ci(pred[m], y[m])
        bins.append(row)
        def _fmt(v):
            return f"{v:.4f}" if v is not None else "n/a"
        print(f"bin{b}: n={row['n']} acc={_fmt(row['accuracy'])} "
              f"auc={_fmt(row['roc_auc'])} mcc={_fmt(row['mcc'])}")

    out = {"protocol": {"n_bins": N_BINS,
                        "binning": "equal-frequency of arccos distance to the model's "
                                   "predicted class prototype, over all test events",
                        "n_events": int(len(y)),
                        "positive_class": "Top",
                        "score": "cos_Top - cos_QCD"},
           "bin_edges": [float(e) for e in edges],
           "bins": bins}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
