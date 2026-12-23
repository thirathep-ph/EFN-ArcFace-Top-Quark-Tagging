"""Test accuracy (first 50k, shared protocol) of the 2-D ablation checkpoints.

Paper currently cites the seed-42 2-D ablation only; seeds 7/123 checkpoints
exist in the legacy repo. Manual model construction with embedding_dim=2;
hyperparameters read from each run's config.json when present.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from arcefn.data.loader import JetTaggingDataset, load_awkward
from arcefn.models.efn_arcface import TopTaggingModel
from arcefn.utils.device import get_device
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

LEGACY = Path(os.environ.get(
    "ARCEFN_LEGACY_EXPERIMENTS", "legacy_experiments"))
OUT = EXPERIMENTS / "robustness_s16_m05" / "dim_ablation_3seed_eval.json"
DIRS = {42: LEGACY / "ablation_dim_2",
        7: LEGACY / "ablation_dim_2_seed_7",
        123: LEGACY / "ablation_dim_2_seed_123"}
N = 50000


def main():
    dev = get_device()
    device = dev[0] if isinstance(dev, tuple) else dev
    events, labels, weights = load_awkward(str(DATA_DIR / "test.h5"), lazy=False)
    events, labels, weights = events[:N], labels[:N], weights[:N]
    ds = JetTaggingDataset(events, labels, weights)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    missing = [str(d) for d in DIRS.values() if not (d / "checkpoint.pt").exists()]
    if missing:
        raise SystemExit(
            "missing 2-D ablation checkpoints (legacy tree, not in the release):\n  "
            + "\n  ".join(missing)
            + "\npoint ARCEFN_LEGACY_EXPERIMENTS at the tree or retrain with "
              "scripts/train_arcface.py --embedding-dim 2 (seeds 42/7/123)."
        )
    results = {}
    for seed, d in DIRS.items():
        cfg = {}
        cfg_path = d / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        emb_dim = int(cfg.get("embedding_dim", 2))
        scale = float(cfg.get("scale", 16.0))
        margin = float(cfg.get("margin") or 0.5)
        ck = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=True)
        sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
        model = TopTaggingModel(s=scale, m=margin, embedding_dim=emb_dim, particle_dim=128)
        model.load_state_dict(sd)
        model.to(device).eval()
        correct = 0
        with torch.no_grad():
            for x, y, _w, mask, _i in dl:
                out = model(x.to(device), mask=mask.to(device))
                correct += int((out[0].argmax(1).cpu() == y).sum())
        acc = correct / N
        results[str(seed)] = {"accuracy_50k": float(acc), "embedding_dim": emb_dim,
                              "scale": scale, "margin": margin,
                              "config_dir": d.name}
        print(seed, results[str(seed)], flush=True)
    out = {"protocol": "first 50k test events, shared across seeds; clean logits",
           "seeds": results}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
