"""Warm-up ablation eval: canonical (ramp 10ep) vs constant-margin runs.

Same estimators as multi_seed_geometry.json (TwoNN cosine with 1e-10 offset,
divide by len; geometry on first 50k test events) plus full-test accuracy.
Centers are L2-normalized before any cosine/gamma/off-plane computation
(asserted via logits-vs-prototype agreement > 0.99).
"""
import json

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from arcefn.data.loader import JetTaggingDataset, load_awkward
from arcefn.utils.device import get_device
from arcefn.utils.model_loading import load_model_from_dir
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

OUT = EXPERIMENTS / "robustness_s16_m05" / "warmup_ablation_eval.json"
DIRS = {
    "canonical_m05_ramp10_seed42": EXPERIMENTS / "robustness_s16_m05",
    "nowarm_m05_seed42": EXPERIMENTS / "warmup_m05_nowarm_seed42",
    "nowarm_m03_seed42": EXPERIMENTS / "warmup_m03_nowarm_seed42",
}
N_GEO = 50000


def twonn_paper(E):
    nn = NearestNeighbors(n_neighbors=3, metric="cosine").fit(E)
    dist, _ = nn.kneighbors(E)
    r1 = dist[:, 1] + 1e-10
    r2 = dist[:, 2] + 1e-10
    return float(len(E) / np.log(r2 / r1).sum())


def evaluate(model, events, labels, weights, device):
    ds = JetTaggingDataset(events, labels, weights)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    preds, embs = [], []
    taken = 0
    with torch.no_grad():
        for x, _y, _w, mask, _i in dl:
            out = model(x.to(device), mask=mask.to(device))
            p = out[0].argmax(1).cpu().numpy()
            preds.append(p)
            if taken < N_GEO:
                e = out[-1].detach().cpu().float().numpy()
                take = min(len(p), N_GEO - taken)
                embs.append(e[:take] / np.linalg.norm(e[:take], axis=1, keepdims=True))
                taken += take
    pred = np.concatenate(preds)
    E = np.concatenate(embs)
    centers = None
    for k, v in model.state_dict().items():
        if "class_centers" in k:
            centers = v.detach().cpu().float().numpy()
    assert centers is not None
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    agree = float(((E @ centers[1] > E @ centers[0]) == (pred[:N_GEO] == 1)).mean())
    assert agree > 0.99, f"logits-vs-prototype agreement {agree} (centers not normalized?)"
    Ec = E - E.mean(axis=0, keepdims=True)
    ev = np.linalg.eigvalsh(Ec.T @ Ec / len(Ec))[::-1]
    e1 = centers[1]
    wq = centers[0] - (centers[0] @ e1) * e1
    e2 = wq / np.linalg.norm(wq)
    off = float(np.sqrt(np.maximum(0.0, 1.0 - (E @ e1) ** 2 - (E @ e2) ** 2)).mean())
    return {
        "accuracy_full404k": float((pred == labels).mean()),
        "accuracy_50k": float((pred[:N_GEO] == labels[:N_GEO]).mean()),
        "pca_cum2_50k": float(ev[:2].sum() / ev.sum()),
        "pc1_frac_50k": float(ev[0] / ev.sum()),
        "pc2_frac_50k": float(ev[1] / ev.sum()),
        "participation_ratio_50k": float(ev.sum() ** 2 / (ev**2).sum()),
        "twonn_cosine_paper_estimator_50k": twonn_paper(E),
        "gamma_deg": float(np.degrees(np.arccos(np.clip(centers[0] @ centers[1], -1, 1)))),
        "off_plane_mean_50k": off,
        "logits_prototype_agreement_50k": agree,
    }


def main():
    dev = get_device()
    device = dev[0] if isinstance(dev, tuple) else dev
    events, labels, weights = load_awkward(str(DATA_DIR / "test.h5"), lazy=False)
    results = {}
    for tag, d in DIRS.items():
        model = load_model_from_dir(str(d), device)
        r = evaluate(model, events, labels, weights, device)
        r["checkpoint_dir"] = str(d)
        results[tag] = r
        print(tag, {k: round(v, 6) for k, v in r.items() if isinstance(v, float)}, flush=True)
    out = {
        "protocol": "full-test accuracy; geometry on first 50k test events; "
                    "estimators identical to multi_seed_geometry.json; "
                    "centers L2-normalized (agreement asserted >0.99)",
        "runs": results,
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
