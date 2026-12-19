"""Full-test accuracies for CosLinear/Linear baselines, seeds 42/123/7.

Checkpoints live in the legacy repo (D:\\research\\jet_tagging\\experiments\\
baselines_{coslinear,linear}_seed_{42,123,7}); the ArcEFN copies only carry
seed 42. Purpose: symmetric multi-seed headline comparison on the same
three seeds (42/123/7) used for ArcFace in the paper. Full 404k test set, GPU via
arcefn get_device(). Output:
experiments/robustness_s16_m05/baseline_seed_accs.json
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from arcefn.data.loader import load_awkward, JetTaggingDataset
from arcefn.utils.device import get_device
from arcefn.utils.model_loading import load_model_from_dir
from arcefn.utils.paths import DATA_DIR

LEGACY = Path(os.environ.get(
    "ARCEFN_LEGACY_EXPERIMENTS", r"D:\research\jet_tagging\experiments"))
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "robustness_s16_m05" / "baseline_seed_accs.json"


def main():
    device, _ = get_device()
    print("device:", device)
    events, labels, _ = load_awkward(str(DATA_DIR / "test.h5"), lazy=False)
    labels = np.asarray(labels).astype(int)
    ds = JetTaggingDataset(events, labels, _)
    loader = DataLoader(ds, batch_size=1024, shuffle=False)
    res = {}
    for head in ["coslinear", "linear"]:
        for seed in [42, 123, 7]:
            d = LEGACY / f"baselines_{head}_seed_{seed}"
            model = load_model_from_dir(d, device)
            model.eval()
            pl = []
            with torch.no_grad():
                for x, y, w, mask, _m in loader:
                    out = model(x.to(device), mask=mask.to(device))
                    pl.append(out[0].argmax(1).cpu().numpy())
            preds = np.concatenate(pl)
            acc = float((preds == labels).mean())
            cm = [[int(((labels == 0) & (preds == 0)).sum()), int(((labels == 0) & (preds == 1)).sum())],
                  [int(((labels == 1) & (preds == 0)).sum()), int(((labels == 1) & (preds == 1)).sum())]]
            res[f"{head}_{seed}"] = {"accuracy": acc, "confusion_matrix": cm,
                                    "n_events": int(len(ds)), "checkpoint_dir": str(d)}
            print(head, seed, round(acc, 6), cm, flush=True)
            del model
    OUT.write_text(json.dumps(res, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
