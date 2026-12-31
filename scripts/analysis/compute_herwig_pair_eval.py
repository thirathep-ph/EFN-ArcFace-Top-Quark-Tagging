"""Paired generator check: canonical checkpoint on matched Pythia/Herwig files.

Estimand (pre-registered): Herwig minus Pythia differences within the same
file protocol (Zenodo 16986897, files 0), NOT absolute comparison with the
reference-dataset numbers. Conversion: (pt, rapidity, phi, PDG) -> lab-frame
(E, px, py, pz) with PDG masses; unknown codes get pion mass if charged
hadron-like (|pdg| in 100..999 and odd) else 0; coverage recorded.
Subset: Subset: all 100k jets of each class per file (200k per generator)..
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

from arcefn.utils.device import get_device
from arcefn.utils.model_loading import load_model_from_dir
from arcefn.utils.paths import EXPERIMENTS

DATA = Path(__file__).resolve().parents[2] / "data" / "herwig_top"
OUT = EXPERIMENTS / "robustness_s16_m05" / "herwig_pair_eval.json"
CKPT_DIR = EXPERIMENTS / "robustness_s16_m05"
N_PER_CLASS = None  # use all 100k per class

MASS_MEV = {
    22: 0.0, 11: 0.511, -11: 0.511, 13: 105.66, -13: 105.66,
    111: 134.98, 211: 139.57, -211: 139.57, 311: 497.61, -311: 497.61,
    310: 497.61, 130: 497.61, 321: 493.68, -321: 493.68,
    2212: 938.27, -2212: 938.27, 2112: 939.57, -2112: 939.57,
    3222: 1115.68, 3112: 1097.7, -3112: 1097.7, 3312: 1318.3, -3312: 1318.3,
    3322: 1519.5, -3322: 1519.5, 3334: 1672.5, -3334: 1672.5,
    411: 1869.65, -411: 1869.65, 421: 1864.84, -421: 1864.84,
    431: 1968.35, -431: 1968.35, 511: 5279.34, -511: 5279.34,
    521: 5279.34, -521: 5279.34, 531: 5366.88, -531: 5366.88,
}


def convert(arr):
    """(...,200,4) pt,rap,phi,pdg -> (E,px,py,pz) GeV arrays + info."""
    pt = arr[..., 0].astype(np.float64)
    rap = arr[..., 1].astype(np.float64)
    phi = arr[..., 2].astype(np.float64)
    pdg = arr[..., 3].astype(np.int64)
    table = np.array([v for v in MASS_MEV.values()])
    keys = np.array(list(MASS_MEV.keys()))
    mass = np.zeros_like(pt)
    known = np.isin(pdg, keys)
    lut = dict(zip(keys.tolist(), table.tolist()))
    for code in np.unique(pdg[known]):
        mass[pdg == code] = lut[int(code)] / 1000.0
    odd_charged = (~known) & (np.abs(pdg) >= 100) & (np.abs(pdg) <= 999) & (np.abs(pdg) % 2 == 1)
    mass[odd_charged] = 0.13957
    nz = pt > 0
    info = {
        "frac_constituents_unknown_code": float((~known & nz).sum() / max(nz.sum(), 1)),
        "frac_pt_unknown_code": float((pt[~known & nz]).sum() / max(pt[nz].sum(), 1e-12)),
    }
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(rap)
    # E = mT*cosh(y), pz = mT*sinh(y), mT^2 = m^2 + pt^2
    E = np.sqrt(mass**2 + pt**2) * np.cosh(rap)
    x = np.stack([E, px, py, pz], axis=-1).astype(np.float32)
    x[~nz] = 0.0
    return x, nz.astype(np.float32), info


def cum2_and_offplane(E, centers):
    Ec = E - E.mean(axis=0, keepdims=True)
    cov = Ec.T @ Ec / len(Ec)
    ev = np.linalg.eigvalsh(cov)[::-1]
    cum2 = float(ev[:2].sum() / ev.sum())
    e1 = centers[1] / np.linalg.norm(centers[1])
    wq = centers[0] - (centers[0] @ e1) * e1
    e2 = wq / np.linalg.norm(wq)
    off = np.sqrt(np.maximum(0.0, 1.0 - (E @ e1) ** 2 - (E @ e2) ** 2))
    return cum2, float(off.mean()), off


def arm_ordering(pred, dist_own, mass_jet, ncons):
    out = {}
    for arm, sel in (("top", pred == 1), ("qcd", pred == 0)):
        d, m, n = dist_own[sel], mass_jet[sel], ncons[sel]
        edges = np.quantile(d, np.linspace(0, 1, 11))
        edges[0] -= 1e-9; edges[-1] += 1e-9
        idx = np.clip(np.digitize(d, edges[1:-1]), 0, 9)
        bm = np.array([m[idx == b].mean() for b in range(10)])
        bn = np.array([n[idx == b].mean() for b in range(10)])
        out[arm] = {
            "spearman_mass": float(spearmanr(np.arange(10), bm).statistic),
            "spearman_ncons": float(spearmanr(np.arange(10), bn).statistic),
        }
    return out


def evaluate_file(path, model, centers, device):
    d = np.load(path)
    data, labels = d["data"], d["labels"]
    idx = (np.where(labels == 0)[0] if N_PER_CLASS is None else np.where(labels == 0)[0][:N_PER_CLASS])
    idx = np.concatenate([idx, (np.where(labels == 1)[0] if N_PER_CLASS is None else np.where(labels == 1)[0][:N_PER_CLASS])])
    idx.sort()
    arr = data[idx]; lab = labels[idx].astype(np.int64)
    x, mask, info = convert(arr)
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(lab))
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    preds, embs = [], []
    with torch.no_grad():
        for xb, mb, _yb in dl:
            out = model(xb.to(device), mask=mb.to(device))
            preds.append(out[0].argmax(1).cpu().numpy())
            e = out[-1].detach().cpu().float().numpy()
            embs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    pred = np.concatenate(preds); E = np.concatenate(embs)
    acc = float((pred == lab).mean())
    cum2, off_mean, off = cum2_and_offplane(E, centers)
    cos = E @ centers.T
    agree1 = float(((cos[:, 1] > cos[:, 0]) == (pred == 1)).mean())
    top_col = 1 if agree1 >= 0.5 else 0
    agree = agree1 if top_col == 1 else 1.0 - agree1
    print(f"  center orientation: top_col={top_col} agreement={agree:.4f}", flush=True)
    assert agree > 0.99, "logits-vs-prototype agreement low under both orientations"
    dist = np.arccos(np.clip(cos, -1, 1))
    dist_own = np.where(pred == 1, dist[:, top_col], dist[:, 1 - top_col])
    Esum = x[..., 0].sum(axis=1).astype(np.float64)
    psum = x[..., 1:].sum(axis=1).astype(np.float64)
    mass_jet = np.sqrt(np.maximum(Esum**2 - (psum**2).sum(axis=1), 0.0))
    ncons = mask.sum(axis=1)
    ordering = arm_ordering(pred, dist_own, mass_jet, ncons)
    # paired-style bootstrap for accuracy within this file
    rng = np.random.default_rng(42)
    corr = (pred == lab).astype(np.float64)
    boots = [corr[rng.integers(0, len(corr), len(corr))].mean() for _ in range(200)]
    return {
        "n": int(len(lab)), "accuracy": acc,
        "accuracy_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "pca_cum2": cum2, "off_plane_mean": off_mean,
        "ordering": ordering,
        "mean_multiplicity": float(ncons.mean()),
        "conversion": info,
        "center_top_col": int(top_col),
        "logits_prototype_agreement": float(agree),
    }


def main():
    dev = get_device()
    device = dev[0] if isinstance(dev, tuple) else dev
    model = load_model_from_dir(str(CKPT_DIR), device)
    ck = torch.load(CKPT_DIR / "checkpoint.pt", map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    centers = None
    for k, v in sd.items():
        if "class_centers" in k:
            centers = v.detach().cpu().float().numpy()
    assert centers is not None and centers.shape == (2, 64), centers
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    res = {}
    for tag, fname in (("pythia", "top_qcd_0.npz"), ("herwig", "HERWIG_top_qcd_0.npz")):
        r = evaluate_file(DATA / fname, model, centers, device)
        res[tag] = r
        print(tag, {k: r[k] for k in ("accuracy", "pca_cum2", "off_plane_mean")}, flush=True)
    pair = {
        "delta_accuracy_herwig_minus_pythia": res["herwig"]["accuracy"] - res["pythia"]["accuracy"],
        "delta_cum2_herwig_minus_pythia": res["herwig"]["pca_cum2"] - res["pythia"]["pca_cum2"],
        "delta_offplane_herwig_minus_pythia": res["herwig"]["off_plane_mean"] - res["pythia"]["off_plane_mean"],
    }
    out = {
        "protocol": "Zenodo 16986897 files 0; 100k events per class per generator; "
                    "PDG-mass conversion to lab 4-momenta; canonical s16m05 "
                    "checkpoint (robustness_s16_m05), frozen, no retraining; "
                    "estimand = Herwig-Pythia paired difference within same protocol",
        "checkpoint": "experiments/robustness_s16_m05/checkpoint.pt",
        "pair": pair, **res,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
