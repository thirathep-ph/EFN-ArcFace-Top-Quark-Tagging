"""Normalized-Laplacian eigenvalues of the seed-42 test embeddings.

Eigenvalues of the normalized Laplacian of the global cosine-affinity
graph A_ij = (1 + cos(theta_ij)) / 2, computed with the ARPACK-based
estimate_clusters_eigengap (arcefn.utils.clustering) on the full
404,000-event test embeddings (robustness_s16_m05/embeddings.npz,
row-normalized). No subsample: size of the sample is the test set itself.

Output: experiments/robustness_s16_m05/laplacian_eigenmaps.json
"""
import json
import time
from pathlib import Path

import numpy as np

import arcefn  # noqa: F401  (must precede pandas/pyarrow in this venv)
from arcefn.utils.clustering import estimate_clusters_eigengap
from arcefn.utils.paths import EXPERIMENTS

EXP = EXPERIMENTS / "robustness_s16_m05"


def main() -> None:
    z = np.load(EXP / "embeddings.npz")
    X = z["embeddings"].astype(np.float64)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    t0 = time.time()
    _, ev = estimate_clusters_eigengap(X, max_k=4)
    if ev is None:
        raise RuntimeError("eigengap estimation failed")
    out = {
        "protocol": "normalized-Laplacian eigenvalues (global cosine affinity "
                    "A=(1+cos)/2, ARPACK via estimate_clusters_eigengap, max_k=4) "
                    "on the full 404,000-event seed-42 test embeddings "
                    "(robustness_s16_m05/embeddings.npz, row-normalized); "
                    "recomputed 2026-12-29 to replace the earlier "
                    "20,000-event subsample",
        "subsample": None,
        "n_events": int(len(X)),
        "random_state": 42,
        "runtime_seconds": time.time() - t0,
        "n_components_4": {
            "eigenvalues": [float(v) for v in ev],
            "first_gap": float(ev[1] - ev[0]),
            "embedding_shape": [int(len(X)), 4],
        },
        "n_components_2": {
            "eigenvalues": [float(v) for v in ev[:4]],
            "first_gap": float(ev[1] - ev[0]),
            "embedding_shape": [int(len(X)), 2],
        },
    }
    with open(EXP / "laplacian_eigenmaps.json", "w") as f:
        json.dump(out, f, indent=2)
    print("eigenvalues:", [float(v) for v in ev])
    print(f"wrote {EXP / 'laplacian_eigenmaps.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
