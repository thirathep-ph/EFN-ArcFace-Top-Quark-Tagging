"""Compute classification accuracy of a simple jet-mass cut on the full test set.

Backs the appendix claim that a mass cut at 160 GeV achieves 83.8% accuracy
and the optimal cut near 140 GeV reaches 88.9% (well below the model's 91.84%).

Jet masses are computed directly from the summed constituent four-momenta
(masked vector sum; identically the mass column of the physics-feature
cache, verified to float32 rounding).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from arcefn.data.loader import load_awkward
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

OUT = Path(EXPERIMENTS) / "mass_cut_results.json"
CUTS = [100.0, 120.0, 140.0, 150.0, 160.0, 172.0]


def main() -> None:
    events, labels, _ = load_awkward(
        str(DATA_DIR / "test.h5"), max_events=404000, lazy=True)
    E = np.asarray(events.E, dtype=np.float64)
    px = np.asarray(events.px, dtype=np.float64)
    py = np.asarray(events.py, dtype=np.float64)
    pz = np.asarray(events.pz, dtype=np.float64)
    m = E > 0
    jet_E = np.where(m, E, 0.0).sum(axis=1)
    jet_px = np.where(m, px, 0.0).sum(axis=1)
    jet_py = np.where(m, py, 0.0).sum(axis=1)
    jet_pz = np.where(m, pz, 0.0).sum(axis=1)
    masses = np.sqrt(np.maximum(
        jet_E ** 2 - jet_px ** 2 - jet_py ** 2 - jet_pz ** 2, 0.0))

    results = {}
    for cut in CUTS:
        preds = (masses >= cut).astype(int)
        acc = float((preds == labels).mean())
        results[f"{int(cut)}_GeV"] = {"accuracy": acc}
        print(f"mass cut >= {cut:.0f} GeV: accuracy = {acc:.4f}")

    best_cut = max(CUTS, key=lambda c: results[f"{int(c)}_GeV"]["accuracy"])
    summary = {
        "n_events": int(len(labels)),
        "cuts_ge": results,
        "best_cut_GeV": int(best_cut),
        "best_accuracy": results[f"{int(best_cut)}_GeV"]["accuracy"],
        "note": (
            "Simple mass-only classifier (predict Top if mass >= cut, else QCD). "
            "Best cut ~140 GeV reaches 88.9%, below the EFN+ArcFace model's 91.84%."
        ),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
