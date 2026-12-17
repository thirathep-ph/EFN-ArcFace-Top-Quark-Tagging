"""Seed replication of the two seed-42-only physics claims.

1) Prototype-swap (causal sweep) on seeds 7 and 123: identical protocol to
   compute_causal_sweep.py (rotate w_Top in the (w_QCD, w_Top) plane,
   th = gamma + dphi with w_QCD fixed; 10 equal-frequency bins of distance to
   the rotated prototype within the predicted-Top arm; Spearman rho of bin
   index vs bin-mean observables). Canonical seed 42 re-derived as sanity.
2) Per-status DGLAP fits (published bounds alpha[-2,0], beta[0,10], 30 bins,
   0.1<zg<0.5) for all five ArcFace s16 checkpoints: does the TN-steepest /
   TP-bound ordering recur per seed?

One inference pass per checkpoint yields preds (logits) and embeddings
(model output[-1], L2-normalised). Sanity asserts: canonical preds match the
cached npz preds; prototype-argmin preds match logit-argmax preds.

Outputs: experiments/robustness_s16_m05/{swap_seed_replication,
dglap_seed_replication}.json
"""
import json
from pathlib import Path

import arcefn  # noqa: F401  (must precede pandas/pyarrow in this venv)
import awkward  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import curve_fit
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from arcefn.data.loader import load_awkward, JetTaggingDataset
from arcefn.utils.device import get_device
from arcefn.utils.model_loading import load_model_from_dir
from arcefn.utils.paths import DATA_DIR

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "robustness_s16_m05"
CKPTS = {"42": EXP, "7": ROOT / "experiments" / "arcface_seed_7",
         "123": ROOT / "experiments" / "arcface_seed_123",
         "404": ROOT / "experiments" / "arcface_seed_404",
         "67": ROOT / "experiments" / "arcface_seed_67"}


def nrm(v):
    return v / np.linalg.norm(v)


def model_dglap(z, A, a, b):
    return A * np.power(np.clip(z, 1e-12, None), a) * np.power(np.clip(1 - z, 1e-12, None), b)


def fit_dglap(z):
    hist, edges = np.histogram(z, bins=30, range=(0.1, 0.5), density=True)
    c = 0.5 * (edges[:-1] + edges[1:])
    m = hist > 0
    p, _ = curve_fit(model_dglap, c[m], hist[m], p0=[1, -1, 0],
                     bounds=([0, -2, 0], [100, 0, 10]), maxfev=10000)
    pred = model_dglap(c[m], *p)
    r2 = 1 - np.sum((hist[m] - pred) ** 2) / np.sum((hist[m] - hist[m].mean()) ** 2)
    return {"A": float(p[0]), "alpha": float(p[1]), "beta": float(p[2]), "r2": float(r2)}


def swap_sweep(X, lab, obs, cc):
    wq, wt = nrm(cc[0]), nrm(cc[1])
    gamma = float(np.arccos(np.clip(wq @ wt, -1, 1)))
    u1 = nrm(wt - (wt @ wq) * wq)

    def evaluate(w_top):
        cos_t = X @ w_top
        cos_q = X @ wq
        pred = (cos_t - cos_q > 0).astype(int)
        acc = float((pred == lab).mean())
        sel = pred == 1
        dist = np.arccos(np.clip(cos_t, -1.0, 1.0))
        own = dist[sel]
        edges = np.quantile(own, np.linspace(0.0, 1.0, 11))
        edges[-1] += 1e-9
        idx = np.clip(np.digitize(own, edges) - 1, 0, 9)
        rho = {}
        for nm, v in obs.items():
            means = np.asarray([v[sel][idx == b].mean() for b in range(10)])
            rho[nm] = float(spearmanr(np.arange(10), means).correlation)
        return acc, float(sel.mean()), rho

    a0, f0, r0 = evaluate(wt)
    rows = []
    for dphi in (-90, -60, -30, -15, -7.5, 0, 7.5, 15, 30, 60, 90):
        th = gamma + np.radians(dphi)
        w = nrm(np.cos(th) * wq + np.sin(th) * u1)
        acc, ft, rho = evaluate(w)
        rows.append(dict(dphi=dphi, acc=acc, frac_top=ft, **{f"rho_{k}": v for k, v in rho.items()}))
    return {"gamma_deg": float(np.degrees(gamma)),
            "baseline": {"acc": a0, "frac_top": f0, "rho": r0}, "sweep": rows}


def main():
    device, _ = get_device()
    print("device:", device, flush=True)
    Z = np.load(EXP / "prototype_distance_evolution.npz")
    lab_npz = Z["labels"].astype(int)
    prd_npz = Z["preds"].astype(int)
    obs_all = {"mass": Z["mass"].astype(float), "tau32": Z["tau32"].astype(float),
               "zg": Z["zg"].astype(float), "n_const": Z["n_constituents"].astype(float)}
    zg_all = obs_all["zg"]
    events, labels, _ = load_awkward(str(DATA_DIR / "test.h5"), lazy=False)
    labels = np.asarray(labels).astype(int)
    assert np.array_equal(labels, lab_npz), "npz label order mismatch"
    ds = JetTaggingDataset(events, labels, _)
    loader = DataLoader(ds, batch_size=1024, shuffle=False)

    swap_out, dglap_out = {}, {}
    for seed, cdir in CKPTS.items():
        model = load_model_from_dir(cdir, device)
        model.eval()
        pl, el = [], []
        with torch.no_grad():
            for x, y, w, mask, _m in loader:
                out = model(x.to(device), mask=mask.to(device))
                pl.append(out[0].argmax(1).cpu().numpy())
                el.append(F.normalize(out[-1].float(), p=2, dim=1).cpu().numpy())
        preds = np.concatenate(pl)
        X = np.concatenate(el).astype(np.float64)
        acc = float((preds == labels).mean())
        agree = float((preds == prd_npz).mean()) if seed == "42" else None
        # prototypes
        sd = torch.load(str(cdir / "checkpoint.pt"), map_location="cpu", weights_only=False)
        sd = sd.get("model_state_dict", sd)
        cc = sd["arcface_head.class_centers"].detach().cpu().numpy().astype(np.float64)
        # prototype-argmin agreement with logits
        pa = (X @ nrm(cc[1]) - X @ nrm(cc[0]) > 0).astype(int)
        pagree = float((pa == preds).mean())
        print(f"seed {seed}: acc={acc:.6f} npz_agree={agree} proto_agree={pagree:.6f}", flush=True)
        assert pagree > 0.99, (seed, pagree)
        if seed == "42":
            assert agree is not None and agree > 0.999, agree
        # DGLAP per status
        st = {"TP": (labels == 1) & (preds == 1), "TN": (labels == 0) & (preds == 0),
              "FP": (labels == 0) & (preds == 1), "FN": (labels == 1) & (preds == 0)}
        rec = {"accuracy": acc, "statuses": {}}
        for nm, m in st.items():
            v = zg_all[m & (zg_all > 0.1) & (zg_all < 0.5)]
            rec["statuses"][nm] = {**fit_dglap(v), "n": int(len(v))}
        dglap_out[seed] = rec
        # swap sweep (canonical + two replication seeds; others get baselines only via sweep too — cheap)
        sw = swap_sweep(X, labels, obs_all, cc)
        swap_out[seed] = sw
        print(f"seed {seed}: swap baseline acc={sw['baseline']['acc']:.4f} "
              f"rho_mass={sw['baseline']['rho']['mass']:+.3f} rho_tau32={sw['baseline']['rho']['tau32']:+.3f} "
              f"dglap TN_a={rec['statuses']['TN']['alpha']:.3f} TP_a={rec['statuses']['TP']['alpha']:.3f} "
              f"FP_a={rec['statuses']['FP']['alpha']:.3f}", flush=True)
        del model, X
    (EXP / "dglap_seed_replication.json").write_text(json.dumps(
        {"protocol": "per-status DGLAP fits (30 bins, 0.1<zg<0.5, alpha[-2,0], beta[0,10]) "
                     "recomputed per ArcFace s16 seed from full-test preds", "seeds": dglap_out}, indent=2))
    (EXP / "swap_seed_replication.json").write_text(json.dumps(
        {"protocol": "compute_causal_sweep protocol re-run per seed (rotate w_Top, "
                     "th=gamma+dphi, w_QCD fixed; 10 equal-frequency bins, predicted-Top arm)",
         "seeds": swap_out}, indent=2))
    print("saved both JSONs")


if __name__ == "__main__":
    main()
