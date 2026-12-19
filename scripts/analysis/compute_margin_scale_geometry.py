"""Geometry (PCA/TwoNN/PR/off-plane) for the (s, m) robustness grid checkpoints.

Checkpoints live in the legacy repo D:\\research\\jet_tagging\\experiments (only
history.json was copied into this repo). Embeddings are taken from the
network output (out[-1]); accuracy uses the nearest-prototype rule from the
checkpoint class centers, which is margin-independent at inference.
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
from arcefn.utils.paths import DATA_DIR

ROOT = Path(os.environ.get(
    "ARCEFN_LEGACY_EXPERIMENTS", r"D:\research\jet_tagging\experiments"))
OUT = Path("experiments/robustness_s16_m05/margin_scale_geometry.json")
GRID = [(s, m) for s in (8, 16, 32) for m in (0.0, 0.3, 0.5)]


def twonn(E):
    nn = NearestNeighbors(n_neighbors=3, metric="cosine").fit(E)
    dists, _ = nn.kneighbors(E)
    r1, r2 = dists[:, 1], dists[:, 2]
    ok = (r1 > 0) & (r2 > r1)
    return float(ok.sum() / np.sum(np.log(r2[ok] / r1[ok])))


def centers_from_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    for k, v in sd.items():
        if k.endswith("class_centers"):
            return v.detach().cpu().float().numpy()
    raise KeyError(f"class_centers not in {path}")


def get_emb(model_dir, events, labels, weights, device):
    model = load_model_from_dir(str(model_dir), device)
    ds = JetTaggingDataset(events, labels, weights)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    embs, preds = [], []
    with torch.no_grad():
        for x, _y, _w, mask, _idx in dl:
            x, mask = x.to(device), mask.to(device)
            out = model(x, mask=mask)
            e = out[-1]
            e = e / e.norm(dim=1, keepdim=True).clamp_min(1e-12)
            embs.append(e.cpu().numpy())
            preds.append(out[0].argmax(1).cpu().numpy())
    return np.vstack(embs), np.concatenate(preds)


def main():
    _dev = get_device()
    device = _dev[0] if isinstance(_dev, tuple) else _dev
    print(f"device: {device}", flush=True)
    events, labels, weights = load_awkward(str(DATA_DIR / "test.h5"), lazy=False)
    events, labels, weights = events[:50000], labels[:50000], weights[:50000]
    results = {}
    if OUT.exists():
        results = json.loads(OUT.read_text(encoding="utf-8")).get("checkpoints", {})
    for s, m in GRID:
        if f"s{s}_m{m:.2f}" in results:
            print(f"skip s{s}_m{m:.2f} (already computed)", flush=True)
            continue
        d = ROOT / f"robustness_s{s}_m{round(m * 10):02d}"
        ckpt = d / "checkpoint.pt"
        if not ckpt.exists():
            print(f"skip {d.name} (no checkpoint)", flush=True)
            continue
        E, _ = get_emb(d, events, labels, weights, device)
        C = centers_from_ckpt(ckpt)
        Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
        cos = E @ Cn.T
        acc_proto = float((cos.argmax(1) == labels).mean())
        gamma = float(np.degrees(np.arccos(np.clip(Cn[0] @ Cn[1], -1, 1))))
        Ec = E - E.mean(0)
        cov = Ec.T @ Ec / len(Ec)
        evals = np.linalg.eigvalsh(cov)[::-1]
        evals = np.clip(evals, 0, None)
        frac = evals / evals.sum()
        pr = float(evals.sum() ** 2 / np.sum(evals ** 2))
        e1 = Cn[0]
        e2 = Cn[1] - (Cn[1] @ e1) * e1
        e2 = e2 / np.linalg.norm(e2)
        off = np.linalg.norm(E - np.outer(E @ e1, e1) - np.outer(E @ e2, e2), axis=1)
        key = f"s{s}_m{m:.2f}"
        results[key] = {
            "accuracy_50k_prototype": acc_proto,
            "gamma_deg": gamma,
            "pca_cum2": float(frac[:2].sum()),
            "pc1_frac": float(frac[0]),
            "pc2_frac": float(frac[1]),
            "residual_frac_beyond2": float(frac[2:].sum()),
            "participation_ratio": pr,
            "twonn_cosine": twonn(E),
            "off_plane_mean": float(off.mean()),
            "off_plane_max": float(off.max()),
            "n": int(len(E)),
        }
        print(key, {k: round(v, 6) if isinstance(v, float) else v
                     for k, v in results[key].items()}, flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(
            {"protocol": "50k test events; embeddings out[-1] L2-normalised; "
                         "accuracy by nearest checkpoint class center; TwoNN cosine",
             "checkpoints": results}, indent=1), encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(
        {"protocol": "50k test events; embeddings out[-1] L2-normalised; "
                     "accuracy by nearest checkpoint class center; TwoNN cosine",
         "checkpoints": results}, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
