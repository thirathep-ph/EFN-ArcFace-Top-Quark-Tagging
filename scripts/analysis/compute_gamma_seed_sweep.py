"""Is gamma = angle(w_QCD, w_Top) stable across ArcFace seeds?

This is the decisive, cheap test of provenance R3: the causal sweep holds gamma
fixed at 43.61 deg from one checkpoint. If gamma varies across seeds, the
'learned orientation' is not a single well-defined point.

Only class centers are read, so this needs no embeddings and no GPU inference.
Also reports the seed stability artifact already on disk for cross-check.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

try:
    import torch_directml
    _MAP = torch_directml.device()
except ImportError:
    _MAP = "cpu"

CODE = Path(__file__).resolve().parents[2]
PAPER = CODE.parent / "ArcEFN-paper"

CKPTS = {
    42: CODE / "experiments/robustness_s16_m05/checkpoint.pt",
    7: CODE / "experiments/arcface_seed_7/checkpoint.pt",
    67: CODE / "experiments/arcface_seed_67/checkpoint.pt",
    123: CODE / "experiments/arcface_seed_123/checkpoint.pt",
    404: CODE / "experiments/arcface_seed_404/checkpoint.pt",
}

print("=== per-seed prototype separation gamma ===")
gam = {}
for seed, p in CKPTS.items():
    if not p.exists():
        print(f"  seed {seed:>3}: checkpoint MISSING")
        continue
    sd = torch.load(str(p), map_location=_MAP, weights_only=False)
    key = "arcface_head.class_centers"
    if key not in sd:
        print(f"  seed {seed:>3}: no {key}; keys={[k for k in sd if 'center' in k or 'face' in k]}")
        continue
    cc = sd[key].detach().cpu().numpy().astype(np.float64)
    wq = cc[0] / np.linalg.norm(cc[0])
    wt = cc[1] / np.linalg.norm(cc[1])
    g = float(np.arccos(np.clip(wq @ wt, -1, 1)))
    gam[seed] = g
    print(f"  seed {seed:>3}: gamma = {np.degrees(g):.3f} deg   "
          f"(cos = {wq @ wt:+.4f}, |cc| = {np.linalg.norm(cc, axis=1)})")

if gam:
    v = np.degrees(np.array(list(gam.values())))
    print(f"\n  mean = {v.mean():.3f} deg   std = {v.std(ddof=1):.3f} deg   "
          f"range = [{v.min():.3f}, {v.max():.3f}]  (n={len(v)} seeds)")
    print(f"  spread / mean = {100*v.std(ddof=1)/v.mean():.2f} %")
    print(f"\n  VERDICT: gamma is {'STABLE' if v.std(ddof=1) < 3 else 'SEED-DEPENDENT'}"
          f" across seeds (threshold 3 deg).")

    out = dict(
        protocol="angle between the two learned ArcFace class centers per seed; "
                 "checkpoint class_centers only, no embeddings needed",
        gamma_deg={str(k): float(np.degrees(g)) for k, g in gam.items()},
        mean_deg=float(v.mean()), std_deg=float(v.std(ddof=1)),
        min_deg=float(v.min()), max_deg=float(v.max()), n_seeds=int(len(v)),
    )
    dst = CODE / "experiments/robustness_s16_m05/gamma_seed_sweep.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  wrote {dst}")
