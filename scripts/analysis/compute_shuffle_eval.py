"""Post-hoc eval of the label-shuffle retrain (retrain_shuffled2).

Reports, on the first 50k test events (same protocol as the geometry
numbers in the paper): clean-logit accuracy and geometry for BOTH the
best-val checkpoint.pt (selection-biased, labelled as such) and the final
training_state.pt weights. History val_acc series (clean logits, untouched
val labels) is summarised from history.json when present.
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from arcefn.data.loader import JetTaggingDataset, load_awkward
from arcefn.models.efn_arcface import TopTaggingModel
from arcefn.utils.device import get_device
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

RUN_DIR = EXPERIMENTS / "retrain_shuffled2"
OUT = EXPERIMENTS / "robustness_s16_m05" / "shuffle_retrain_eval.json"
N = 50000


def twonn_paper(E):
    nn = NearestNeighbors(n_neighbors=3, metric="cosine").fit(E)
    dist, _ = nn.kneighbors(E)
    r1 = dist[:, 1] + 1e-10
    r2 = dist[:, 2] + 1e-10
    return float(len(E) / np.log(r2 / r1).sum())


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128)
    model.load_state_dict(sd)
    model.to(device).eval()
    return model, sd


def evaluate(model, sd, events, labels, weights, device):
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
    centers = None
    for k, v in sd.items():
        if "class_centers" in k:
            centers = v.detach().cpu().float().numpy()
    Ec = E - E.mean(axis=0, keepdims=True)
    ev = np.linalg.eigvalsh(Ec.T @ Ec / len(Ec))[::-1]
    cum2 = float(ev[:2].sum() / ev.sum())
    pr = float(ev.sum() ** 2 / (ev**2).sum())
    cn = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    gamma = float(np.degrees(np.arccos(np.clip(cn[0] @ cn[1], -1, 1))))
    e1 = centers[1] / np.linalg.norm(centers[1])
    wq = centers[0] - (centers[0] @ e1) * e1
    e2 = wq / np.linalg.norm(wq)
    off = float(np.sqrt(np.maximum(0.0, 1.0 - (E @ e1) ** 2 - (E @ e2) ** 2)).mean())
    return {
        "accuracy_50k": float((pred == labels).mean()),
        "pca_cum2": cum2,
        "participation_ratio": pr,
        "twonn_cosine_paper_estimator": twonn_paper(E),
        "gamma_deg": gamma,
        "off_plane_mean": off,
    }


def main():
    dev = get_device()
    device = dev[0] if isinstance(dev, tuple) else dev
    events, labels, weights = load_awkward(str(DATA_DIR / "test.h5"), lazy=False)
    events, labels, weights = events[:N], labels[:N], weights[:N]
    results = {}
    p = RUN_DIR / "checkpoint.pt"
    if p.exists():
        model, sd = load_model(p, device)
        results["bestval_checkpoint"] = evaluate(model, sd, events, labels, weights, device)
        print("bestval_checkpoint", results["bestval_checkpoint"], flush=True)
    st_path = RUN_DIR / "training_state.pt"
    results["final_training_state"] = {
        "weights_saved_by_trainer": False,
        "note": "trainer saves weights only on new best val (checkpoint.pt); "
                "training_state.pt holds epoch/best_acc/history/optimizer/scheduler",
    }
    if st_path.exists():
        st = torch.load(st_path, map_location=device, weights_only=False)
        if isinstance(st, dict) and "model_state_dict" in st:
            model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128)
            model.load_state_dict(st["model_state_dict"])
            model.to(device).eval()
            results["final_training_state"] = evaluate(
                model, st["model_state_dict"], events, labels, weights, device)
            results["final_training_state"]["weights_saved_by_trainer"] = True
            print("final_training_state", results["final_training_state"], flush=True)
        hist = st.get("history", {}) if isinstance(st, dict) else {}
        va = (np.array(hist.get("val_acc", []), dtype=float)
              if isinstance(hist, dict) else np.array([]))
        if len(va):
            results["history_val_acc"] = {
                "n_epochs": int(len(va)),
                "final": float(va[-1]),
                "mean_final3": float(va[-3:].mean()),
                "mean_epochs2plus": float(va[1:].mean()) if len(va) > 1 else float(va[-1]),
                "max": float(va.max()), "argmax_epoch": int(va.argmax()) + 1,
                "min": float(va.min()),
                "source": "training_state.pt history (trainer saves no history.json)",
            }
    out = {
        "protocol": "first 50k test events; clean logits (no labels in forward); "
                    "geometry estimator identical to multi_seed_geometry (TwoNN "
                    "with 1e-10 offset); best-val checkpoint is selection-biased",
        "run_dir": "experiments/retrain_shuffled2",
        **results,
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
