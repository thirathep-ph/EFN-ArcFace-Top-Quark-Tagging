"""CosLinear per-stratum rho replication for seeds 7/123 (inference only).

Reuses load_model/infer/analyse from compute_seed_replication_physics.py so the
statistic is identical to the seed-42 values quoted in the manuscript.
Checkpoints for seeds 7/123 live in the legacy repo
D:\\research\\jet_tagging\\experiments\\baselines_coslinear_seed_{7,123}\\checkpoint.pt
(the new repo copies of those dirs contain only metrics/history).
Output: experiments/robustness_s16_m05/coslinear_stratified_seed_replication.json
"""
import arcefn  # noqa: F401  (must precede awkward-sensitive imports)
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "seedrep", ROOT / "scripts/analysis/compute_seed_replication_physics.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

OLD = Path(r"D:\research\jet_tagging\experiments")
MODELS = [
    ("coslinear_seed42", M.EXP / "baselines_coslinear_seed_42" / "checkpoint.pt"),
    ("coslinear_seed7", M.EXP / "baselines_coslinear_seed_7" / "checkpoint.pt"),
    ("coslinear_seed123", M.EXP / "baselines_coslinear_seed_123" / "checkpoint.pt"),
]


def main():
    _dev = M.get_device()
    device = _dev[0] if isinstance(_dev, tuple) else _dev
    print("device:", device, flush=True)
    feat_df = pd.read_parquet(M.CANON / "test_features.parquet")
    feat = {k: feat_df[v].to_numpy().astype(float) for k, v in M.VARS.items()}
    canon_labels = feat_df["label"].to_numpy().astype(int)
    out = {"meta": {"protocol": "inference-only per-stratum Spearman rho(dist_own, observable) "
                                "replication for CosLinear seeds 7/123 (+42 validation), "
                                "identical producer functions as compute_seed_replication_physics.py",
                    "models": {n: str(p) for n, p in MODELS}},
           "models": {}}
    for name, ckpt in MODELS:
        assert ckpt.exists(), f"missing checkpoint {ckpt}"
        print(f"== {name} ({ckpt})", flush=True)
        model, centers = M.load_model("coslinear", ckpt, device)
        emb, labels = M.infer(model, "coslinear", device)
        assert np.array_equal(labels, canon_labels), f"{name}: label order mismatch"
        res, _, _, _ = M.analyse(name, emb, labels, centers, feat)
        out["models"][name] = res
        s = res["strata"]
        print(f"  acc={res['accuracy']:.6f} TN_mass={s['TN']['rho']['Mass']:+.4f} "
              f"TP_tau32={s['TP']['rho']['tau32']:+.4f} FN_mass={s['FN']['rho']['Mass']:+.4f}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    dest = M.CANON / "coslinear_stratified_seed_replication.json"
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", dest, flush=True)
    # validation against manuscript seed-42 values (+0.43 TN mass, +0.33 TP tau32, +0.05 FN mass)
    s42 = out["models"]["coslinear_seed42"]["strata"]
    ok = (abs(s42["TN"]["rho"]["Mass"] - 0.43) < 0.005
          and abs(s42["TP"]["rho"]["tau32"] - 0.33) < 0.005
          and abs(s42["FN"]["rho"]["Mass"] - 0.05) < 0.005)
    print("seed42 validation vs manuscript (+0.43/+0.33/+0.05):", ok, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
