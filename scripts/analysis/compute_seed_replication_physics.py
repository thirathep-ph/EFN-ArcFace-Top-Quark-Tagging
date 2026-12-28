"""Seed/CosLinear replication of the paper's physics analyses (inference only).

Runs the existing checkpoints (ArcFace seeds 42/7/123, CosLinear seed 42) over
the canonical 404k test set, regenerates predictions/distances, then recomputes
exactly the statistics reported in the manuscript:
  - per-stratum per-event Spearman rho(dist_to_own, observable), strata = TP/TN/FP/FN
    (producer: compute_observable_stratified.py, point estimate only, no bootstrap)
  - fixed-mass slab AUCs, 16 slabs x 5 GeV over 140-220 GeV (score s = cos_top - cos_qcd)
  - two-arm 10-bin ladder Spearman (producer: prototype_distance_evolution_10bin.py)
Validation (seed 42): embeddings vs canonical embeddings.npz, preds/distances vs
prototype_distance_evolution.npz, slab AUCs vs mass_decorrelation.json (abort gate).
Per-stratum rho is cross-checked against stratified_spearman_table.json in the
round-17 traceability audit (max diff 4e-7), not inside this script.
No training. Output: experiments/seed_replication_physics.json
"""
import arcefn  # noqa: F401  (must precede pandas/pyarrow/awkward-sensitive imports)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from arcefn.data.loader import JetTaggingDataset, load_awkward
from arcefn.models.efn_arcface import TopTaggingModel
from arcefn.models.efn_coslinear import TopTaggingCosLinear
from arcefn.utils.device import get_device
from arcefn.utils.paths import EXPERIMENTS

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
CANON = EXP / "robustness_s16_m05"
TEST_H5 = ROOT / "data" / "top_tagging" / "test.h5"
OUT = EXP / "seed_replication_physics.json"
BATCH = 1024
CHUNK = 100000

MODELS = [
    ("arcface_seed42", "arcface", CANON / "checkpoint.pt"),
    ("arcface_seed7", "arcface", EXP / "arcface_seed_7" / "checkpoint.pt"),
    ("arcface_seed123", "arcface", EXP / "arcface_seed_123" / "checkpoint.pt"),
    ("coslinear_seed42", "coslinear", EXP / "baselines_coslinear_seed_42" / "checkpoint.pt"),
    ("coslinear_seed7", "coslinear", EXP / "baselines_coslinear_seed_7" / "checkpoint.pt"),
    ("coslinear_seed123", "coslinear", EXP / "baselines_coslinear_seed_123" / "checkpoint.pt"),
]
VARS = {"Mass": "Mass", "mSD": "mSD", "Mult": "Mult", "nSD": "nSD",
        "sqrt_d12": "sqrt_d12", "sqrt_d23": "sqrt_d23",
        "Tau21": "Tau21", "tau32": "Tau32", "zg": "zg", "theta_g": "theta_g"}


def load_model(kind, ckpt, device):
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    if kind == "arcface":
        model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128)
        centers_key = "arcface_head.class_centers"
    else:
        model = TopTaggingCosLinear(embedding_dim=64, particle_dim=128, s=16.0)
        centers_key = "class_centers"
    model.load_state_dict(sd)
    model.to(device).eval()
    return model, sd[centers_key].detach().cpu().numpy().astype(np.float64)


def infer(model, kind, device):
    embs, labs = [], []
    n_total = 404000
    for start in range(0, n_total, CHUNK):
        n_ev = min(CHUNK, n_total - start)
        ev, lab, w = load_awkward(str(TEST_H5), max_events=n_ev, start_event=start, lazy=True)
        ds = JetTaggingDataset(ev, lab, w)
        loader = DataLoader(ds, batch_size=BATCH, shuffle=False, pin_memory=True)
        with torch.no_grad():
            for x, y, _wb, m, _ in loader:
                x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
                out = model(x, mask=m)
                jet_emb = out[2] if kind == "arcface" else out[1]
                embs.append(jet_emb.detach().cpu().numpy().astype(np.float32))
                labs.append(y.numpy().astype(int))
        print(f"  chunk {start}: done", flush=True)
    return np.concatenate(embs), np.concatenate(labs)


def analyse(name, emb, labels, centers, feat):
    cn = centers / (np.linalg.norm(centers, axis=1, keepdims=True))
    xn = emb.astype(np.float64) / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
    cos = np.clip(xn @ cn.T, -1.0, 1.0)
    score = cos[:, 1] - cos[:, 0]  # centers[0]=QCD, centers[1]=Top
    preds = (score > 0).astype(int)
    d_top, d_qcd = np.arccos(cos[:, 1]), np.arccos(cos[:, 0])
    dist_own = np.where(preds == 1, d_top, d_qcd)
    acc = float((preds == labels).mean())

    strata = {}
    for sname, (pv, tv) in {"TP": (1, 1), "TN": (0, 0), "FP": (1, 0), "FN": (0, 1)}.items():
        m = (preds == pv) & (labels == tv)
        rec = {"n": int(m.sum()), "rho": {}}
        for v in VARS:
            x, y = dist_own[m], feat[v][m]
            ok = np.isfinite(x) & np.isfinite(y)
            rec["rho"][v] = float(spearmanr(x[ok], y[ok]).statistic)
        strata[sname] = rec

    slabs = []
    for lo in range(140, 220, 5):
        m = (feat["Mass"] >= lo) & (feat["Mass"] < lo + 5)
        slabs.append({"lo": lo, "hi": lo + 5, "n": int(m.sum()),
                      "auc": float(roc_auc_score(labels[m], score[m]))})
    aucs = [s["auc"] for s in slabs]

    ladder = {}
    for cname, cval in (("pred_top", 1), ("pred_qcd", 0)):
        sel = preds == cval
        own = d_top[sel] if cval == 1 else d_qcd[sel]
        edges = np.quantile(own, np.linspace(0, 1, 11)); edges[-1] += 1e-9
        idx = np.clip(np.digitize(own, edges) - 1, 0, 9)
        bidx = np.arange(10, dtype=float)
        rec = {}
        for k, col in (("mass", "Mass"), ("tau32", "tau32")):
            means = np.array([feat[col][sel][idx == b].mean() for b in range(10)])
            rec[k] = float(spearmanr(bidx, means).statistic)
        ladder[cname] = rec

    return {"accuracy": acc, "strata": strata, "slab_aucs": slabs,
            "slab_auc_min": min(aucs), "slab_auc_median": float(np.median(aucs)),
            "slab_auc_max": max(aucs), "ladder_rho": ladder}, preds, d_top, d_qcd


def main():
    _dev = get_device()
    device = _dev[0] if isinstance(_dev, tuple) else _dev
    print("device:", device, flush=True)
    feat_df = pd.read_parquet(CANON / "test_features.parquet")
    feat = {k: feat_df[v].to_numpy().astype(float) for k, v in VARS.items()}

    canon_emb = np.load(CANON / "embeddings.npz")
    canon_labels = canon_emb["labels"].astype(int)
    pde = np.load(CANON / "prototype_distance_evolution.npz")
    strat_ref = json.load(open(EXP / "robustness_s16_m05" / "stratified_spearman_table.json")) \
        if (EXP / "robustness_s16_m05" / "stratified_spearman_table.json").exists() else None
    md_ref = json.load(open(CANON / "mass_decorrelation.json"))

    out = {"meta": {"protocol": "inference-only replication from existing checkpoints; "
                               "same 404k test set/order; score s=cos_top-cos_qcd",
                    "models": {n: str(p.relative_to(ROOT)) for n, _, p in MODELS}},
           "models": {}}
    validation = {}
    for name, kind, ckpt in MODELS:
        print(f"== {name} ({ckpt})", flush=True)
        model, centers = load_model(kind, ckpt, device)
        emb, labels = infer(model, kind, device)
        assert emb.shape == (404000, 64), emb.shape
        assert np.array_equal(labels, canon_labels), f"{name}: label order mismatch"
        assert np.array_equal(labels, feat_df["label"].to_numpy().astype(int))
        res, preds, d_top, d_qcd = analyse(name, emb, labels, centers, feat)
        out["models"][name] = res
        print(f"  acc={res['accuracy']:.6f} slab[{res['slab_auc_min']:.4f},"
              f"{res['slab_auc_max']:.4f}] med={res['slab_auc_median']:.4f}", flush=True)
        if name == "arcface_seed42":
            md_diff = float(np.max(np.abs(emb - canon_emb["embeddings"])))
            validation["max_abs_emb_diff_vs_canonical"] = md_diff
            validation["preds_equal_pde"] = bool(np.array_equal(preds, pde["preds"].astype(int)))
            validation["max_abs_disttop_diff_vs_pde"] = float(
                np.max(np.abs(d_top - pde["dist_to_top"].astype(float))))
            ref_slabs = md_ref["mass_dependence_shape"]["slab_sweep"]
            validation["slab_auc_max_abs_diff_vs_paper"] = float(max(
                abs(a["auc"] - r["auc_s"]) for a, r in zip(res["slab_aucs"], ref_slabs)))
            if strat_ref is not None:
                print("strat_ref top-level keys:", list(strat_ref.keys())[:10], flush=True)
                validation["stratified_ref_file"] = "experiments/robustness_s16_m05/stratified_spearman_table.json"
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out["validation_seed42"] = validation
    print("VALIDATION:", json.dumps(validation, indent=1), flush=True)
    ok = (validation["max_abs_emb_diff_vs_canonical"] < 1e-3
          and validation["preds_equal_pde"]
          and validation["max_abs_disttop_diff_vs_pde"] < 1e-3  # float32 inference reproducibility
          and validation["slab_auc_max_abs_diff_vs_paper"] < 2e-3)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", OUT, "| validation OK:", ok, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
