"""Per-bin quantities that the 3x3 bin figures and Table 3 both quote.

Single source of truth: every number printed on bin_evol_{qcd,top}.png and in
Table 3 (phys-evol) comes from THIS artifact, so the two cannot disagree.

Binning is identical to prototype_distance_evolution_10bin.py: the arccos
distance to the prototype the model chose, quantile-binned within each
PREDICTED class over all 404k test events.  (`bin_idx` inside
prototype_distance_evolution.npz is a POOLED binning and is NOT used.)

Row quantities, one per figure row:
  row 1  representative jet : mass, tau32, purity, medoid index
  row 2  constituent density: girth (pT-weighted mean dR), n_constituents
  row 3  Lund splitting     : n_SD (SoftDrop multiplicity, z_cut=0.1), n(kT>1)

Reads : experiments/robustness_s16_m05/prototype_distance_evolution.npz
        experiments/robustness_s16_m05/test_features.parquet
        data/top_tagging/test.h5
Writes: experiments/robustness_s16_m05/bin_figure_stats.json
"""
from __future__ import annotations

import json
from pathlib import Path

import arcefn  # noqa: F401  (must precede pandas/pyarrow in this venv)
import awkward as ak
import numpy as np
import pandas as pd

from arcefn.data.loader import load_awkward
from arcefn.utils.paths import DATA_DIR
from arcefn.utils.physics import get_lund_coordinates

ROOT = Path(r"D:\research\ArcEFN")
EXP = ROOT / "experiments" / "robustness_s16_m05"
N_BINS = 10
KT_CUT = 1.0  # GeV, the n(kT>1) threshold used in Table 3


def quantile_bins(own: np.ndarray) -> np.ndarray:
    edges = np.quantile(own, np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-9
    return np.clip(np.digitize(own, edges) - 1, 0, N_BINS - 1)


def chunked(ev: ak.Array, n: int = 20_000) -> dict[str, np.ndarray]:
    """Per-event quantities: pT-weighted girth and n(kT>1) from primary Lund declusterings.

    arcefn.utils.physics.get_lund_coordinates flattens with axis=None and so loses
    the per-event grouping, hence the direct fastjet call here.
    """
    import fastjet

    jet_def = fastjet.JetDefinition(fastjet.cambridge_algorithm, 2.0)
    girths, n_kt1 = [], []
    for i0 in range(0, len(ev), n):
        sub = ev[i0:i0 + n]

        pt = np.sqrt(sub.px ** 2 + sub.py ** 2)
        phi = np.arctan2(sub.py, sub.px)
        eta = np.arcsinh(np.where(sub.E > 0, sub.pz / np.maximum(sub.E, 1e-12), 0.0))
        ws = ak.sum(pt, axis=1)
        pb = ak.sum(pt * phi, axis=1) / np.maximum(ws, 1e-12)
        eb = ak.sum(pt * eta, axis=1) / np.maximum(ws, 1e-12)
        dphi = np.abs(phi - ak.broadcast_arrays(pb[:, None], phi)[0])
        dphi = ak.where(dphi > np.pi, 2 * np.pi - dphi, dphi)
        deta = eta - ak.broadcast_arrays(eb[:, None], eta)[0]
        dR = np.sqrt(deta ** 2 + dphi ** 2)
        girths.append(ak.to_numpy(ak.sum(pt * dR, axis=1) / np.maximum(ws, 1e-12)).astype(float))

        cons = ak.zip({"px": ak.values_astype(sub.px, np.float64),
                       "py": ak.values_astype(sub.py, np.float64),
                       "pz": ak.values_astype(sub.pz, np.float64),
                       "E": ak.values_astype(sub.E, np.float64)})
        cs = fastjet.ClusterSequence(cons, jet_def)
        ld = cs.exclusive_jets_lund_declusterings(njets=1)
        kt = ak.flatten(ld.kt, axis=2)  # event x (jet*splitting)
        n_kt1.append(np.asarray(ak.sum(kt > KT_CUT, axis=1), dtype=float))

    return {"girth": np.concatenate(girths), "n_kt1": np.concatenate(n_kt1)}


def main() -> None:
    z = np.load(EXP / "prototype_distance_evolution.npz")
    preds = z["preds"]
    labels = z["labels"]
    Xn = z["X_norm"]
    d_top, d_qcd = z["dist_to_top"], z["dist_to_qcd"]

    feats = pd.read_parquet(EXP / "test_features.parquet")
    assert len(feats) == len(preds), f"{len(feats)} vs {len(preds)}"
    n_sd = feats["nSD"].to_numpy()
    n_mult = feats["Mult"].to_numpy()

    ev, _, _ = load_awkward(DATA_DIR / "test.h5", max_events=len(preds), lazy=False)
    extra = chunked(ev)

    out: dict = {
        "protocol": {
            "binning": ("equal-frequency of arccos distance to the predicted class prototype, "
                        "within each predicted class, all 404k test events"),
            "n_bins": N_BINS,
            "girth": "pT-weighted mean dR of constituents about the pT-weighted jet axis",
            "n_SD": "number of constituents surviving SoftDrop (beta=0, z_cut=0.1)",
            "n_kt1": f"number of C/A declusterings with kT > {KT_CUT} GeV",
        },
        "classes": {},
    }

    for arm, cval in (("top", 1), ("qcd", 0)):
        arm_mask = preds == cval
        own = d_top[arm_mask] if cval == 1 else d_qcd[arm_mask]
        idx = quantile_bins(own)
        purity_all = labels[arm_mask] == cval
        Xa = Xn[arm_mask]

        bins = []
        for b in range(N_BINS):
            sel = idx == b
            n = int(sel.sum())
            # medoid = event of the bin closest to the bin centroid in embedding space
            centre = Xa[sel].mean(axis=0)
            centre /= np.linalg.norm(centre) + 1e-12
            local = int(np.argmax(Xa[sel] @ centre))
            global_idx = int(np.where(arm_mask)[0][sel][local])

            bins.append({
                "bin": b,
                "n": n,
                "dist_own": float(own[sel].mean()),
                "rep_index": global_idx,
                "purity": float(purity_all[sel].mean()),
                "girth": float(extra["girth"][arm_mask][sel].mean()),
                "n_const": float(n_mult[arm_mask][sel].mean()),
                "n_sd": float(n_sd[arm_mask][sel].mean()),
                "n_kt1": float(extra["n_kt1"][arm_mask][sel].mean()),
            })
        out["classes"][arm] = {"n_total": int(arm_mask.sum()), "bins": bins}

    dst = EXP / "bin_figure_stats.json"
    dst.write_text(json.dumps(out, indent=2))
    print(f"wrote {dst}")

    for arm in ("top", "qcd"):
        c = out["classes"][arm]
        print(f"\n{arm.upper()}  n_total={c['n_total']}")
        print("%-3s %7s %8s %7s %7s %7s %7s" % ("bin", "d", "girth", "ncons", "nSD", "n(kT>1)", "purity"))
        for b in c["bins"]:
            print("%-3d %7.3f %8.3f %7.1f %7.1f %7.2f %7.3f" % (
                b["bin"], b["dist_own"], b["girth"], b["n_const"], b["n_sd"], b["n_kt1"], b["purity"]))


if __name__ == "__main__":
    main()
