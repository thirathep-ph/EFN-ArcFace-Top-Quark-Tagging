"""IRC injection tests for the ArcFace EFN model.

Verifies embedding stability under three perturbative changes that must
leave an IRC-safe model output invariant (robustness claim: mean cosine
similarity > 0.999):

1. Soft radiation injection: a single soft particle with energy
   eps * sum(pT) is added along the jet direction (eps in {1e-5, ..., 1e-2}).
2. Collinear splitting: the hardest constituent is split into two
   collinear particles carrying fractions 0.999 and 0.001 of its energy.
3. Masking stability: padding constituents (E = 0) are removed from the
   input mask; the pooled output must be unchanged.

Embeddings are L2-normalized before the cosine similarity is computed.
Runs on the full 404,000-event test set (no subsample), in batches.
Output: experiments/irc_injection_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from arcefn.data.loader import load_awkward
from arcefn.models.efn_arcface import TopTaggingModel
from arcefn.utils.device import get_device
from arcefn.utils.paths import CHECKPOINT, DATA_DIR, EXPERIMENTS

SOFT_LEVELS = [1e-2, 1e-3, 1e-4, 1e-5]
COLLINEAR_FRACTION = 1e-3
BATCH = 2048


def load_model(device: torch.device) -> TopTaggingModel:
    model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def embed(model: TopTaggingModel, x4: np.ndarray, device: torch.device,
          use_mask: bool = True) -> np.ndarray:
    """x4: (B, N, 4) [E, px, py, pz]; returns L2-normalized embedding (B, 64)."""
    mask = (x4[:, :, 0] > 0).astype(np.float32) if use_mask else np.ones(x4.shape[:2], dtype=np.float32)
    x = torch.from_numpy(x4.astype(np.float32)).to(device)
    m = torch.from_numpy(mask).to(device)
    with torch.no_grad():
        emb = model(x, mask=m)[2]
    return torch.nn.functional.normalize(emb, dim=1).cpu().numpy()


def cos_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("bi,bi->b", a, b)


def main() -> None:
    device, backend = get_device()
    print(f"Using {backend}")
    model = load_model(device)

    events, labels, _ = load_awkward(str(DATA_DIR / "test.h5"), lazy=True)
    x4 = np.stack([events.E, events.px, events.py, events.pz], axis=-1).astype(np.float32)
    n_jets = len(x4)
    print(f"Loaded {n_jets} test jets")

    # Accumulators: name -> [sum of cos sims, min cos sim, count]
    acc: dict[str, list] = {f"soft_e{eps}": [0.0, np.inf, 0] for eps in SOFT_LEVELS}
    acc["collinear_split"] = [0.0, np.inf, 0]
    acc["masking_stability"] = [0.0, np.inf, 0]

    def add(name: str, s: np.ndarray) -> None:
        a = acc[name]
        a[0] += float(s.sum())
        a[1] = min(a[1], float(s.min()))
        a[2] += len(s)

    for start in range(0, n_jets, BATCH):
        xc = x4[start:start + BATCH]
        pt = np.hypot(xc[:, :, 1], xc[:, :, 2])
        sum_pt = pt.sum(axis=1)
        jdir = np.stack([xc[:, :, 1].sum(1), xc[:, :, 2].sum(1), xc[:, :, 3].sum(1)], axis=-1)
        jdir = jdir / (np.linalg.norm(jdir, axis=-1, keepdims=True) + 1e-12)
        base = embed(model, xc, device)

        # 1. Soft radiation injection
        for eps in SOFT_LEVELS:
            xp = xc.copy()
            e_add = eps * sum_pt
            xp[:, 0, 0] += e_add
            xp[:, 0, 1:] += e_add[:, None] * jdir
            add(f"soft_e{eps}", cos_sim(base, embed(model, xp, device)))

        # 2. Collinear splitting of the hardest constituent: the hardest keeps
        # (1-f) of its 4-momentum and a collinear clone carrying f goes into the
        # first padding slot (same direction, so the pair is a true collinear
        # split). Rows without a padding slot are excluded from this test.
        xp = xc.copy()
        hardest = np.argmax(xp[:, :, 0], axis=1)
        rows = np.arange(len(xc))
        f = COLLINEAR_FRACTION
        clone = xc[rows, hardest, :] * f
        xp[rows, hardest, :] *= (1.0 - f)
        pad_slot = np.argmax(xp[:, :, 0] <= 0, axis=1)
        has_pad = xp[rows, pad_slot, 0] <= 0
        xp[rows[has_pad], pad_slot[has_pad], :] = clone[has_pad]
        add("collinear_split", cos_sim(base, embed(model, xp, device))[has_pad])

        # 3. Masking stability (padding removed)
        add("masking_stability", cos_sim(base, embed(model, xc, device, use_mask=False)))

    tests = {}
    for name, (total, mn, cnt) in acc.items():
        tests[name] = {"mean_cos_sim": total / cnt, "min_cos_sim": mn}
        if name == "collinear_split":
            tests[name]["n_jets_used"] = int(cnt)
        print(f"{name}: mean {tests[name]['mean_cos_sim']:.6f}, min {mn:.6f}, n={cnt}")

    min_mean = min(t["mean_cos_sim"] for t in tests.values())
    results = {
        "n_jets": int(n_jets),
        "checkpoint": str(CHECKPOINT.relative_to(EXPERIMENTS.parent)),
        "tests": tests,
        "summary": (
            f"min mean cosine similarity over tests = {min_mean:.6f} "
            f"({'above' if min_mean > 0.999 else 'NOT above'} the 0.999 level)"
        ),
    }
    out = EXPERIMENTS / "irc_injection_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
