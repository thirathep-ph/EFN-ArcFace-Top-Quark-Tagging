"""Tau32 ordering on the paired Pythia/Herwig files (same protocol/subset as
compute_herwig_pair_eval.py). The pair check measured mass/multiplicity
ordering only; this adds the tau32 ordering along prototype distance
(predicted-arm per-event and decile-bin Spearman), with tau32 from the
repo's FastJet feature extractor (arcefn.utils.physics.compute_features,
OnePass_KT axes beta=1 R0=0.8) applied identically to both generators, so
the estimand is the Herwig-Pythia paired difference within one protocol.
Output: experiments/robustness_s16_m05/herwig_tau32_ordering.json
"""
import json
import sys
from pathlib import Path

import awkward as ak
import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from compute_herwig_pair_eval import DATA, N_PER_CLASS, convert  # noqa: E402
from arcefn.utils.device import get_device  # noqa: E402
from arcefn.utils.model_loading import load_model_from_dir  # noqa: E402
from arcefn.utils.paths import EXPERIMENTS  # noqa: E402
from arcefn.utils.physics import compute_features  # noqa: E402

OUT = EXPERIMENTS / "robustness_s16_m05" / "herwig_tau32_ordering.json"
CKPT_DIR = EXPERIMENTS / "robustness_s16_m05"


def tau32_of(x, mask):
    counts = mask.sum(axis=1).astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    sel = mask > 0
    def jag(arr):
        flat = arr[sel].astype(np.float64)
        return ak.Array(np.split(flat, offsets[1:-1]))
    events = ak.zip({"px": jag(x[..., 1]), "py": jag(x[..., 2]),
                     "pz": jag(x[..., 3]), "E": jag(x[..., 0])})
    feats = compute_features(events)
    return feats[:, 7].astype(np.float64)  # f32 -> f64


def rho_with_ci(d, t, rng, nboot=200):
    rho = float(spearmanr(d, t).statistic)
    rd, rt = rankdata(d), rankdata(t)
    rd = (rd - rd.mean()) / rd.std()
    rt = (rt - rt.mean()) / rt.std()
    boots = []
    for _ in range(nboot):
        idx = rng.integers(0, len(d), len(d))
        boots.append(float(np.mean(rd[idx] * rt[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return rho, [float(lo), float(hi)]


def bin_rho(d, t):
    edges = np.quantile(d, np.linspace(0, 1, 11))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    idx = np.clip(np.digitize(d, edges[1:-1]), 0, 9)
    bm = np.array([t[idx == b].mean() for b in range(10)])
    return float(spearmanr(np.arange(10), bm).statistic), bm.tolist()


def evaluate(path, model, centers, device):
    d = np.load(path)
    data, labels = d["data"], d["labels"]
    idx = np.concatenate([
        np.where(labels == 0)[0][:N_PER_CLASS],
        np.where(labels == 1)[0][:N_PER_CLASS]])
    idx.sort()
    arr = data[idx]
    lab = labels[idx].astype(np.int64)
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
    pred = np.concatenate(preds)
    E = np.concatenate(embs)
    cos = E @ centers.T
    agree1 = float(((cos[:, 1] > cos[:, 0]) == (pred == 1)).mean())
    top_col = 1 if agree1 >= 0.5 else 0
    agree = agree1 if top_col == 1 else 1.0 - agree1
    assert agree > 0.99, f"logits-vs-prototype agreement low: {agree:.4f}"
    dist = np.arccos(np.clip(cos, -1, 1))
    dist_own = np.where(pred == 1, dist[:, top_col], dist[:, 1 - top_col])
    tau32 = tau32_of(x, mask)
    rng = np.random.default_rng(42)
    res = {"n": int(len(lab)), "tau32_range": [float(tau32.min()), float(tau32.max())],
           "conversion": info}
    rho_all, ci_all = rho_with_ci(dist_own, tau32, rng)
    res["overall"] = {"rho_event": rho_all, "rho_event_ci95": ci_all}
    for arm, sel in (("top", pred == 1), ("qcd", pred == 0)):
        rho, ci = rho_with_ci(dist_own[sel], tau32[sel], rng)
        brho, bm = bin_rho(dist_own[sel], tau32[sel])
        res[arm] = {"rho_event": rho, "rho_event_ci95": ci, "rho_bin": brho,
                    "bin_means_tau32": bm, "n": int(sel.sum())}
        print(f"  {arm}: rho_event={rho:+.4f} CI{ci} rho_bin={brho:+.4f} n={int(sel.sum())}", flush=True)
    return res


def main():
    dev = get_device()
    device = dev[0] if isinstance(dev, tuple) else dev
    model = load_model_from_dir(str(CKPT_DIR), device)
    _ckpt = CKPT_DIR / "checkpoint_cpu.pt"
    if not _ckpt.exists():
        _ckpt = CKPT_DIR / "checkpoint.pt"
    ck = torch.load(_ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    centers = None
    for k, v in sd.items():
        if "class_centers" in k:
            centers = v.detach().cpu().float().numpy()
    assert centers is not None and centers.shape == (2, 64), centers
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    res = {}
    for tag, fname in (("pythia", "top_qcd_0.npz"), ("herwig", "HERWIG_top_qcd_0.npz")):
        print(tag, flush=True)
        res[tag] = evaluate(DATA / fname, model, centers, device)
    out = {
        "protocol": "Zenodo 16986897 files 0; 100k events per class per generator (identical subset and "
                    "PDG-mass conversion as compute_herwig_pair_eval.py); canonical s16m05 "
                    "checkpoint frozen; tau32 from arcefn.utils.physics.compute_features "
                    "(FastJet OnePass_KT axes, beta=1, R0=0.8) applied identically to both "
                    "generators; rho_event = per-event Spearman(tau32, own-prototype distance) "
                    "within predicted arm, 200-resample bootstrap CI; rho_bin = Spearman over "
                    "10 equal-frequency bin means",
        "checkpoint": "experiments/robustness_s16_m05/checkpoint.pt",
        **res,
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
