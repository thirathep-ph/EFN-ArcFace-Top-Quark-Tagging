"""Dump decile bin means behind the Herwig/Pythia ordering Spearmen.

Question: for the top arm under Herwig (mass Spearman ~0), is the pattern
flat (no ordering), reversed, or structured-but-nonmonotonic (e.g. U-shape)?
Same frozen checkpoint, files, conversion, predicted-arm and own-prototype
angular-distance deciles as compute_herwig_pair_eval.py; additionally records
per-bin n, mean and SEM of jet mass and constituent count per arm.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_herwig_pair_eval import DATA, N_PER_CLASS, convert  # noqa: E402

from arcefn.utils.device import get_device
from arcefn.utils.model_loading import load_model_from_dir
from arcefn.utils.paths import EXPERIMENTS

OUT = EXPERIMENTS / "robustness_s16_m05" / "herwig_ordering_bins.json"
CKPT_DIR = EXPERIMENTS / "robustness_s16_m05"


def arm_bins(pred, dist_own, mass_jet, ncons):
    out = {}
    for arm, sel in (("top", pred == 1), ("qcd", pred == 0)):
        d, m, n = dist_own[sel], mass_jet[sel], ncons[sel]
        edges = np.quantile(d, np.linspace(0, 1, 11))
        edges[0] -= 1e-9
        edges[-1] += 1e-9
        idx = np.clip(np.digitize(d, edges[1:-1]), 0, 9)
        bins = []
        for b in range(10):
            s = idx == b
            bins.append({
                "bin": b,
                "dist_lo": float(edges[b]), "dist_hi": float(edges[b + 1]),
                "n": int(s.sum()),
                "mass_mean": float(m[s].mean()),
                "mass_sem": float(m[s].std() / np.sqrt(s.sum())),
                "ncons_mean": float(n[s].mean()),
                "ncons_sem": float(n[s].std() / np.sqrt(s.sum())),
            })
        out[arm] = {
            "spearman_mass": float(spearmanr(np.arange(10), [x["mass_mean"] for x in bins]).statistic),
            "spearman_ncons": float(spearmanr(np.arange(10), [x["ncons_mean"] for x in bins]).statistic),
            "bins": bins,
        }
    return out


def evaluate_bins(path, model, centers, device):
    d = np.load(path)
    data, labels = d["data"], d["labels"]
    idx = np.concatenate([
        np.where(labels == 0)[0][:N_PER_CLASS],
        np.where(labels == 1)[0][:N_PER_CLASS]])
    idx.sort()
    arr = data[idx]
    lab = labels[idx].astype(np.int64)
    x, mask, _info = convert(arr)
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(lab))
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    preds, embs = [], []
    with torch.no_grad():
        for xb, mb, _yb in dl:
            o = model(xb.to(device), mask=mb.to(device))
            preds.append(o[0].argmax(1).cpu().numpy())
            e = o[-1].detach().cpu().float().numpy()
            embs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    pred = np.concatenate(preds)
    E = np.concatenate(embs)
    cos = E @ centers.T
    agree1 = float(((cos[:, 1] > cos[:, 0]) == (pred == 1)).mean())
    top_col = 1 if agree1 >= 0.5 else 0
    dist = np.arccos(np.clip(cos, -1, 1))
    dist_own = np.where(pred == 1, dist[:, top_col], dist[:, 1 - top_col])
    esum = x[..., 0].sum(axis=1).astype(np.float64)
    psum = x[..., 1:].sum(axis=1).astype(np.float64)
    mass_jet = np.sqrt(np.maximum(esum**2 - (psum**2).sum(axis=1), 0.0))
    ncons = mask.sum(axis=1)
    return arm_bins(pred, dist_own, mass_jet, ncons)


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
        res[tag] = evaluate_bins(DATA / fname, model, centers, device)
        print(tag, {a: (round(res[tag][a]["spearman_mass"], 3),
                         round(res[tag][a]["spearman_ncons"], 3)) for a in res[tag]}, flush=True)
    # cross-check against the paired eval already in the repo
    prev_path = CKPT_DIR / "herwig_pair_eval.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        for tag in res:
            for arm in res[tag]:
                for key in ("spearman_mass", "spearman_ncons"):
                    old = prev[tag]["ordering"][arm][key]
                    assert abs(res[tag][arm][key] - old) < 1e-9, (tag, arm, key)
        print("spearman cross-check vs herwig_pair_eval.json OK")
    out = {
        "protocol": "Same frozen s16m05 checkpoint, Zenodo 16986897 files 0, "
                    "first 25k/class/generator, predicted-arm deciles of angular "
                    "distance to own prototype; per-bin mean/SEM of jet mass and ncons.",
        "checkpoint": "experiments/robustness_s16_m05/checkpoint.pt",
        **res,
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
