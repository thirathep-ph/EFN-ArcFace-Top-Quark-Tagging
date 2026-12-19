"""SUPERSEDED (uniform 3-seed protocol): retained for provenance, not a paper producer.

Geometry (50k protocol, paper estimators) for CosLinear/Linear at 5 seeds.

Seeds 42/123/7 checkpoints live in the legacy repo; 67/404 are produced by
the queued trainings in this repo. Estimators match multi_seed_geometry:
PCA fractions from covariance eigenvalues; TwoNN cosine with 1e-10 offset.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from arcefn.data.loader import JetTaggingDataset, load_awkward
from arcefn.utils.device import get_device
from arcefn.utils.model_loading import load_model_from_dir
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

LEGACY = Path(os.environ.get(
    "ARCEFN_LEGACY_EXPERIMENTS", r"D:\research\jet_tagging\experiments"))
OUT = EXPERIMENTS / "robustness_s16_m05" / "baseline_geometry_5seed.json"
N = 50000


def ckpt_dir(head, seed):
    if seed in (42, 123, 7):
        return LEGACY / f"baselines_{head}_seed_{seed}"
    return EXPERIMENTS / f"baselines_{head}_seed_{seed}"


def twonn_paper(E):
    nn = NearestNeighbors(n_neighbors=3, metric="cosine").fit(E)
    dist, _ = nn.kneighbors(E)
    r1 = dist[:, 1] + 1e-10
    r2 = dist[:, 2] + 1e-10
    return float(len(E) / np.log(r2 / r1).sum())


def main():
    dev = get_device()
    device = dev[0] if isinstance(dev, tuple) else dev
    events, labels, weights = load_awkward(str(DATA_DIR / "test.h5"), lazy=False)
    events, labels, weights = events[:N], labels[:N], weights[:N]
    results = {}
    for head in ("coslinear", "linear"):
        results[head] = {}
        for seed in (42, 123, 7, 67, 404):
            d = ckpt_dir(head, seed)
            if not (d / "checkpoint.pt").exists():
                results[head][str(seed)] = {"missing": str(d)}
                print(head, seed, "MISSING", flush=True)
                continue
            model = load_model_from_dir(str(d), device)
            ds = JetTaggingDataset(events, labels, weights)
            dl = DataLoader(ds, batch_size=1024, shuffle=False)
            preds, embs = [], []
            with torch.no_grad():
                for x, _y, _w, mask, _i in dl:
                    out = model(x.to(device), mask=mask.to(device))
                    preds.append(out[0].argmax(1).cpu().numpy())
                    e = out[-1].detach().cpu().float().numpy()
                    embs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
            pred = np.concatenate(preds)
            E = np.concatenate(embs)
            Ec = E - E.mean(axis=0, keepdims=True)
            ev = np.linalg.eigvalsh(Ec.T @ Ec / len(Ec))[::-1]
            r = {
                "accuracy_50k": float((pred == labels).mean()),
                "pca_cum2": float(ev[:2].sum() / ev.sum()),
                "pc1_frac": float(ev[0] / ev.sum()),
                "pc2_frac": float(ev[1] / ev.sum()),
                "participation_ratio": float(ev.sum() ** 2 / (ev**2).sum()),
                "twonn_cosine_paper_estimator": twonn_paper(E),
                "checkpoint_dir": str(d),
            }
            results[head][str(seed)] = r
            print(head, seed, {k: round(v, 6) if isinstance(v, float) else v
                               for k, v in r.items()}, flush=True)
    out = {"protocol": "first 50k test events; embeddings out[-1] normalised; "
                       "estimators identical to multi_seed_geometry.json",
           "heads": results}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
