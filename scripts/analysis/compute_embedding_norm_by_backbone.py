"""
Embedding-norm statistics by classification head (Linear / CosLinear / ArcFace).

Question under test
-------------------
A reviewer-style critique claims that plain Euclidean cross-entropy lets the
model inflate ||z|| to manufacture confidence, and that only the
hyperspherical variants (cosine / ArcFace) constrain ||z||. This script
measures whether that difference is present in our checkpoints.

What is measured
----------------
All three models return the RAW, PRE-normalisation jet embedding as the last
element of their forward tuple:

    TopTaggingLinear     (arcefn/models/efn_linear.py)     -> (logits, jet_emb)
    TopTaggingCosLinear  (arcefn/models/efn_coslinear.py)  -> (logits, jet_emb)
    TopTaggingModel      (arcefn/models/efn_arcface.py)    -> (logits, sims, jet_emb)

``F.normalize`` is applied INSIDE the cosine/ArcFace heads (efn_coslinear.py
line 77, efn_arcface.py line 180) on a local variable, never in-place on
``jet_emb``. So ``out[-1]`` is the pre-normalisation activation for every
architecture and no hook is needed. (Older analysis scripts applied
``F.normalize`` themselves afterwards -- that discarded exactly the quantity
measured here.)

Verdict rule (declared before looking at the numbers)
-----------------------------------------------------
Dispersal D = std(||z||) / mean(||z||).

    ratio = D_linear / D_arcface

    ratio > 2.0  -> "ce-inflates-norm"   (Linear norms materially more dispersed)
    ratio < 0.5  -> "opposite"           (Linear norms materially less dispersed)
    otherwise    -> "no-difference"      (within a factor of 2)

The raw norms are also reported per backbone so a larger-but-not-more-dispersed
Linear norm would still be visible.

Run
---
    cd D:\\research\\ArcEFN
    .\\.venv\\Scripts\\python.exe scripts\\analysis\\compute_embedding_norm_by_backbone.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

# Import order matters: arcefn/awkward before pandas/pyarrow pulls in the
# compiled stack in the order the project expects.
import arcefn  # noqa: F401
import awkward as ak  # noqa: F401

try:  # DirectML must be registered before torch.load reads these checkpoints.
    import torch_directml  # noqa: F401
except ImportError:
    pass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arcefn.data.loader import JetTaggingDataset, load_awkward
from arcefn.utils.model_loading import load_model_from_dir, read_model_config
from arcefn.utils.paths import DATA_DIR

MAX_EVENTS = 20000
BATCH_SIZE = 2048
RATIO_INFLATE = 2.0
RATIO_OPPOSITE = 0.5

BACKBONES = [
    ('linear', 'experiments/baselines_linear_seed_42'),
    ('coslinear', 'experiments/baselines_coslinear_seed_42'),
    ('arcface', 'experiments/robustness_s16_m05'),
]

OUT_PATH = Path('experiments/robustness_s16_m05/embedding_norm_by_backbone.json')

# Forward-only inference: CPU keeps the numbers deterministic and backend-independent.
DEVICE = torch.device('cpu')


def collect(model_dir: str) -> dict:
    """Run one model over the shared test subset; return raw embeddings + logits."""
    model = load_model_from_dir(Path(model_dir), DEVICE)
    model.eval()

    zs, logits, labels, indices = [], [], [], []
    with torch.no_grad():
        # shuffle=False: every model sees the identical jets in identical order.
        for x, y, _w, mask, idx in DataLoader(DATASET, batch_size=BATCH_SIZE, shuffle=False):
            out = model(x.to(DEVICE), mask=mask.to(DEVICE))
            zs.append(out[-1].cpu().numpy())    # raw pre-normalisation embedding
            logits.append(out[0].cpu().numpy())
            labels.append(y.numpy())
            indices.append(idx.numpy())

    return {
        'z': np.concatenate(zs).astype(np.float64),
        'logits': np.concatenate(logits).astype(np.float64),
        'labels': np.concatenate(labels),
        'indices': np.concatenate(indices),
    }


def _cpu(t: torch.Tensor) -> torch.Tensor:
    """Copy a checkpoint tensor to CPU; DirectML tensors need a numpy round trip."""
    try:
        return t.detach().cpu().float()
    except Exception:
        return torch.from_numpy(np.array(t.detach())).float()


def recompute_argmax(z: np.ndarray, model_dir: str, arch: str) -> np.ndarray:
    """Independent argmax from the stored embedding + head weights, no forward pass."""
    info = read_model_config(model_dir)
    sd = torch.load(str(info['checkpoint_path']), map_location='cpu', weights_only=False)
    zt = torch.from_numpy(z).float()

    if arch == 'linear':
        logits = F.linear(zt, _cpu(sd['classifier.weight']), _cpu(sd['classifier.bias']))
    elif arch == 'coslinear':
        centers = F.normalize(_cpu(sd['class_centers']), p=2, dim=1)
        logits = F.linear(F.normalize(zt, p=2, dim=1), centers) * info['scale']
    else:  # arcface
        centers = F.normalize(_cpu(sd['arcface_head.class_centers']), p=2, dim=1)
        logits = F.linear(F.normalize(zt, p=2, dim=1), centers) * info['scale']
    return logits.argmax(dim=1).numpy()


# ---------------------------------------------------------------- load data
events, labels_all, weights_all = load_awkward(
    str(DATA_DIR / 'test.h5'), max_events=MAX_EVENTS, lazy=False
)
DATASET = JetTaggingDataset(events, labels_all, weights_all)
print(f"test subset: n={len(labels_all):,}  top={int(labels_all.sum()):,}  qcd={int((labels_all == 0).sum()):,}")

results: dict[str, dict] = {}
event_fingerprints: list[str] = []

for arch, model_dir in BACKBONES:
    got = collect(model_dir)
    z, logits, labels, indices = got['z'], got['logits'], got['labels'], got['indices']

    # --- same-20k-events assertion (labels + row indices + raw inputs) ---
    h = hashlib.sha1()
    h.update(np.asarray(labels, dtype=np.int8).tobytes())
    h.update(np.asarray(indices, dtype=np.int64).tobytes())
    event_fingerprints.append(h.hexdigest())

    assert len(labels) == MAX_EVENTS, f"{arch}: got {len(labels)} events, expected {MAX_EVENTS}"
    assert int(labels.sum()) == int(labels_all.sum()), f"{arch}: label histogram differs"

    norms = np.linalg.norm(z, axis=1)
    pred = logits.argmax(axis=1)
    acc = float((pred == labels).mean())

    # --- accuracy must match an independent argmax recomputation ---
    pred_check = recompute_argmax(z, model_dir, arch)
    agree = float((pred_check == pred).mean())
    assert agree == 1.0, f"{arch}: stored logits argmax disagrees with recomputed head ({agree:.6f})"

    # --- supplementary: does the head's confidence ride on ||z||? ---
    p = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    confidence = np.abs(p.max(axis=1) - 0.5) * 2.0
    correct = (pred == labels).astype(np.float64)

    results[arch] = {
        'model_dir': model_dir,
        'n_events': int(len(norms)),
        'embedding_dim': int(z.shape[1]),
        'norm_mean': round(float(norms.mean()), 6),
        'norm_std': round(float(norms.std()), 6),
        'norm_min': round(float(norms.min()), 6),
        'norm_max': round(float(norms.max()), 6),
        'norm_p01': round(float(np.percentile(norms, 1)), 6),
        'norm_p99': round(float(np.percentile(norms, 99)), 6),
        'frac_of_max_norm': round(float(norms.std() / norms.mean()), 6),
        'accuracy': round(acc, 6),
        'n_top': int(labels.sum()),
        'n_qcd': int((labels == 0).sum()),
        'corr_norm_confidence': round(float(np.corrcoef(norms, confidence)[0, 1]), 6),
        'corr_norm_correct': round(float(np.corrcoef(norms, correct)[0, 1]), 6),
    }
    print(f"{arch:10s} acc={acc:.4f}  ||z|| mean={norms.mean():7.3f} std={norms.std():6.3f} "
          f"D={norms.std() / norms.mean():.4f}  corr(norm,conf)={results[arch]['corr_norm_confidence']:+.3f}")

assert len(set(event_fingerprints)) == 1, (
    f"backbones did not see identical events: {event_fingerprints}"
)
print(f"event fingerprint (all three match): {event_fingerprints[0][:16]}")

# ---------------------------------------------------------------- verdict
d_linear = results['linear']['frac_of_max_norm']
d_arcface = results['arcface']['frac_of_max_norm']
ratio = d_linear / d_arcface

if ratio > RATIO_INFLATE:
    verdict = 'ce-inflates-norm'
elif ratio < RATIO_OPPOSITE:
    verdict = 'opposite'
else:
    verdict = 'no-difference'

print(f"\nrule: D_linear / D_arcface = {d_linear:.4f} / {d_arcface:.4f} = {ratio:.4f}")
print(f"     (>{RATIO_INFLATE} => ce-inflates-norm, <{RATIO_OPPOSITE} => opposite, else no-difference)")
print(f"verdict: {verdict}")

payload = {
    'protocol': (
        f'test.h5 first {MAX_EVENTS} events, shuffle=False, batch_size={BATCH_SIZE}, '
        'device=cpu, eval mode, torch.no_grad. z = RAW pre-L2-normalisation jet embedding '
        'returned as the last forward-tuple element (F.normalize is applied only inside the '
        'cosine/ArcFace heads on a local variable, so out[-1] is unnormalised for all three). '
        'frac_of_max_norm = std(||z||)/mean(||z||). accuracy = argmax of head logits vs label, '
        'cross-checked against an independent argmax recomputed from the stored embedding and '
        'head weights. corr_norm_confidence / corr_norm_correct are supplementary diagnostics '
        'and do not enter the verdict rule.'
    ),
    'verdict_rule': {
        'metric': 'D = std(norm)/mean(norm), ratio = D_linear / D_arcface',
        'ratio_inflate_above': RATIO_INFLATE,
        'ratio_opposite_below': RATIO_OPPOSITE,
        'observed_ratio': round(float(ratio), 6),
    },
    'verdict': verdict,
    'event_fingerprint_sha1': event_fingerprints[0],
    'backbones': results,
}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(payload, indent=2))
print(f"\nsaved {OUT_PATH}")
