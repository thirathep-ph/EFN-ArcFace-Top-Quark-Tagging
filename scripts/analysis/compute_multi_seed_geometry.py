"""Multi-seed geometry for ArcFace s16 m0.5 checkpoints.

Same protocol as compute_dim_seed_sweep.get_emb (first 50k test events,
unit-normalised embeddings, cosine TwoNN, PCA/PR) plus prototype-plane
off-plane residual and accuracy, for the canonical checkpoint and the
four arcface_seed_* checkpoints. Writes
experiments/robustness_s16_m05/multi_seed_geometry.json.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from arcefn.data.loader import JetTaggingDataset, load_awkward
from arcefn.utils.device import get_device
from arcefn.utils.model_loading import load_model_from_dir
from arcefn.utils.paths import DATA_DIR

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/robustness_s16_m05/multi_seed_geometry.json"
CKPTS = [
    ("canonical_robustness_s16_m05", ROOT / "experiments/robustness_s16_m05"),
    ("arcface_seed_123", ROOT / "experiments/arcface_seed_123"),
    ("arcface_seed_7", ROOT / "experiments/arcface_seed_7"),
    ("arcface_seed_404", ROOT / "experiments/arcface_seed_404"),
    ("arcface_seed_67", ROOT / "experiments/arcface_seed_67"),
]
MAX_EVENTS = 50000


def twonn(E):
    nbrs = NearestNeighbors(n_neighbors=3, metric="cosine").fit(E)
    d, _ = nbrs.kneighbors(E)
    r1, r2 = d[:, 1] + 1e-10, d[:, 2] + 1e-10
    return float(len(E) / np.sum(np.log(r2 / r1)))


def prototypes(model_dir: Path):
    ck = torch.load(model_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    key = next(k for k in sd if k.endswith("class_centers"))
    W = sd[key].detach().cpu().numpy().astype(np.float64)
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def main():
    device, backend = get_device()
    print(f"device={device} backend={backend}", flush=True)
    events, labels, _ = load_awkward(str(DATA_DIR / "test.h5"), max_events=MAX_EVENTS, lazy=False)
    labels = np.asarray(labels)
    ds = JetTaggingDataset(events, labels, _)
    loader = DataLoader(ds, batch_size=1024, shuffle=False)

    results = {}
    for name, mdir in CKPTS:
        if not mdir.exists():
            print(f"skip {name}: {mdir} not present (seeds 67/404 are local-only)", flush=True)
            continue
        model = load_model_from_dir(mdir, device)
        model.eval()
        embs, preds = [], []
        with torch.no_grad():
            for x, y, w, mask, _ in loader:
                out = model(x.to(device), mask=mask.to(device))
                e = F.normalize(out[-1], p=2, dim=1)
                embs.append(e.cpu().numpy())
                preds.append(out[0].argmax(1).cpu().numpy())
        E = np.concatenate(embs)
        pred = np.concatenate(preds)
        acc = float((pred == labels[: len(pred)]).mean())

        pca = PCA().fit(E)
        ev = pca.explained_variance_
        evr = pca.explained_variance_ratio_
        pr = float((ev.sum() ** 2) / (ev ** 2).sum())

        W = prototypes(mdir)
        gamma = float(np.degrees(np.arccos(np.clip(W[0] @ W[1], -1, 1))))
        e1 = W[0]
        e2 = W[1] - (W[1] @ e1) * e1
        e2 /= np.linalg.norm(e2)
        resid = E - np.outer(E @ e1, e1) - np.outer(E @ e2, e2)
        off = np.linalg.norm(resid, axis=1)

        results[name] = {
            "accuracy_50k": round(acc, 6),
            "gamma_deg": round(gamma, 4),
            "pca_cum2": round(float(evr[:2].sum()), 6),
            "pc1_frac": round(float(evr[0]), 6),
            "pc2_frac": round(float(evr[1]), 6),
            "residual_frac_beyond2": round(float(1 - evr[:2].sum()), 8),
            "participation_ratio": round(pr, 4),
            "twonn_cosine": round(twonn(E), 4),
            "off_plane_mean": round(float(off.mean()), 6),
            "off_plane_max": round(float(off.max()), 6),
            "n": int(len(E)),
        }
        print(name, results[name], flush=True)
        del model

    out = {
        "protocol": (
            "First 50000 test events (load_awkward max_events=50000, lazy=False), "
            "unit-normalised 64-d embeddings, batch 1024. PCA/PR/TwoNN identical to "
            "compute_dim_seed_sweep.py (cosine-metric TwoNN). off_plane = mean Euclidean "
            "residual norm from span{w_top,w_qcd} orthonormalised, as in "
            "plot_status_hypersphere_3d.py. accuracy on the same 50k events."
        ),
        "device": str(device),
        "backend": backend,
        "checkpoints": results,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
