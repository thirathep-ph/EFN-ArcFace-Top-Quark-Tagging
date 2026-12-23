"""Add per-jet quantities of the representative (medoid) jet of each bin.

These are the numbers plotted on row 1 of bin_evol_*.png.  They describe the ONE
jet shown in the panel, not the bin mean, so the annotation matches the picture.

Tau32 uses cs.njettiness() exactly as arcefn.utils.physics.compute_features does.

Writes back into experiments/robustness_s16_m05/bin_figure_stats.json as
    classes[arm].bins[i].rep = {index, mass, tau32, n_const, girth, pt}
"""
from __future__ import annotations

import json
from pathlib import Path

import arcefn  # noqa: F401  (must precede pandas/pyarrow in this venv)
import awkward as ak
import fastjet
import numpy as np

from arcefn.data.loader import load_awkward
from arcefn.utils.paths import DATA_DIR

EXP = Path(__file__).resolve().parents[2] / "experiments" / "robustness_s16_m05"


def per_jet(ev: ak.Array) -> dict[str, float]:
    cons = ak.zip({"px": ak.values_astype(ev.px, np.float64),
                   "py": ak.values_astype(ev.py, np.float64),
                   "pz": ak.values_astype(ev.pz, np.float64),
                   "E": ak.values_astype(ev.E, np.float64)})
    cs = fastjet.ClusterSequence(cons, fastjet.JetDefinition(fastjet.cambridge_algorithm, 2.0))
    jet = cs.exclusive_jets(n_jets=1)
    parts = cs.exclusive_jets_constituents(1)
    cx = np.asarray(ak.flatten(parts.px, axis=None), dtype=float)
    cy = np.asarray(ak.flatten(parts.py, axis=None), dtype=float)
    cz = np.asarray(ak.flatten(parts.pz, axis=None), dtype=float)
    ce = np.asarray(ak.flatten(parts.E, axis=None), dtype=float)

    c_pt = np.hypot(cx, cy)
    pt_tot = float(c_pt.sum())
    eta = np.arcsinh(np.where(ce > 0, cz / np.maximum(ce, 1e-12), 0.0))
    phi = np.arctan2(cy, cx)

    if pt_tot > 0:
        e_bar = np.average(eta, weights=c_pt)
        p_bar = np.average(phi, weights=c_pt)
        dphi = np.abs(phi - p_bar)
        dphi = np.where(dphi > np.pi, 2 * np.pi - dphi, dphi)
        girth = float(np.average(np.hypot(eta - e_bar, dphi), weights=c_pt))
    else:
        pt_tot, girth = 0.0, 0.0

    nj = cs.njettiness()
    tau2, tau3 = float(ak.to_numpy(nj[0, 1])), float(ak.to_numpy(nj[0, 2]))

    return {
        "mass": float(np.ravel(ak.to_numpy(jet.mass))[0]),
        "pt": pt_tot,
        "n_const": int(len(cx)),
        "girth": girth,
        "tau32": tau3 / tau2 if tau2 > 1e-10 else 1.0,
    }


def main() -> None:
    path = EXP / "bin_figure_stats.json"
    data = json.loads(path.read_text())

    todo = [(arm, b["bin"], b["rep_index"])
            for arm in ("top", "qcd")
            for b in data["classes"][arm]["bins"]]

    evs = load_awkward(DATA_DIR / "test.h5", max_events=None, lazy=False)[0][
        np.array([t[2] for t in todo])]

    for k, (arm, bnum, rep_idx) in enumerate(todo):
        rep = {"index": rep_idx, **per_jet(evs[k:k + 1])}
        data["classes"][arm]["bins"][bnum]["rep"] = rep
        print(f"  {arm:4s} bin{bnum}: m={rep['mass']:6.1f} tau32={rep['tau32']:.3f} "
              f"n={rep['n_const']:3d} girth={rep['girth']:.3f}")

    data["protocol"]["rep_note"] = ("row-1 quantities are measured on the single medoid jet "
                                    "of the bin, not on the bin mean")
    path.write_text(json.dumps(data, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
