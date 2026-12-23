"""Per-bin quantities that the 3x3 bin figures and Table 3 both quote.

Single source of truth: every number printed on bin_evol_{qcd,top}.png and in
Table 3 (phys-evol) comes from THIS artifact, so the two cannot disagree.

Binning is identical to prototype_distance_evolution_10bin.py: the arccos
distance to the prototype the model chose, quantile-binned within each
PREDICTED class over all 404k test events.  (`bin_idx` inside
prototype_distance_evolution.npz is a POOLED binning and is NOT used.)

Row quantities, one per figure row:
  row 1  representative jet : mass, tau32, purity, medoid index, bin prong fraction
  row 2  constituent density: girth (energy-fraction-weighted mean dR about the
         momentum-sum axis, 200 constituent slots only), n_constituents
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

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "robustness_s16_m05"
N_BINS = 10
KT_CUT = 1.0  # GeV, the n(kT>1) threshold used in Table 3


def quantile_bins(own: np.ndarray) -> np.ndarray:
    edges = np.quantile(own, np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-9
    return np.clip(np.digitize(own, edges) - 1, 0, N_BINS - 1)


def chunked(ev: ak.Array, n: int = 20_000) -> dict[str, np.ndarray]:
    """Per-event quantities: girth and n(kT>1) from primary Lund declusterings.

    Girth = energy-fraction-weighted mean dR of the constituents about the
    momentum-sum jet axis, over the 200 constituent slots the loader exposes.
    The trailing record in test.h5 is the truth-level top four-vector, not a
    constituent, and is deliberately excluded.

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
        eta = np.arcsinh(np.where(pt > 0, sub.pz / np.maximum(pt, 1e-12), 0.0))
        e_tot = ak.to_numpy(ak.sum(sub.E, axis=1))
        px_t = ak.to_numpy(ak.sum(sub.px, axis=1))
        py_t = ak.to_numpy(ak.sum(sub.py, axis=1))
        pz_t = ak.to_numpy(ak.sum(sub.pz, axis=1))
        jpt = np.hypot(px_t, py_t)
        jeta = np.arcsinh(np.where(jpt > 0, pz_t / np.maximum(jpt, 1e-12), 0.0))
        jphi = np.arctan2(py_t, px_t)
        dphi = phi - ak.broadcast_arrays(jphi[:, None], phi)[0]
        dphi = ak.where(dphi > np.pi, dphi - 2 * np.pi, dphi)
        dphi = ak.where(dphi < -np.pi, dphi + 2 * np.pi, dphi)
        deta = eta - ak.broadcast_arrays(jeta[:, None], eta)[0]
        dR = np.sqrt(deta ** 2 + dphi ** 2)
        num = ak.to_numpy(ak.sum(sub.E * dR, axis=1))
        girths.append(ak.to_numpy(num / np.maximum(e_tot, 1e-12)).astype(float))

        cons = ak.zip({"px": ak.values_astype(sub.px, np.float64),
                       "py": ak.values_astype(sub.py, np.float64),
                       "pz": ak.values_astype(sub.pz, np.float64),
                       "E": ak.values_astype(sub.E, np.float64)})
        cs = fastjet.ClusterSequence(cons, jet_def)
        ld = cs.exclusive_jets_lund_declusterings(njets=1)
        kt = ak.flatten(ld.kt, axis=2)  # event x (jet*splitting)
        n_kt1.append(np.asarray(ak.sum(kt > KT_CUT, axis=1), dtype=float))

    return {"girth": np.concatenate(girths), "n_kt1": np.concatenate(n_kt1)}


def check_girth(ev: ak.Array, girth: np.ndarray, n: int = 64) -> None:
    """Self-consistency of the girth column (no external reference values).

    Checks the range, recomputes girth per event with an independent scalar path,
    and checks rotation invariance: girth is a radial mean about the momentum-sum
    axis, which rotates with the event.
    """
    assert np.isfinite(girth).all(), "non-finite girth"
    assert (girth >= 0).all() and (girth < 2).all(), "girth outside [0, 2)"

    def one(px, py, pz, en, rotate: float = 0.0) -> float:
        if rotate:
            c, s = np.cos(rotate), np.sin(rotate)
            px, py = c * px - s * py, s * px + c * py
        pt = np.hypot(px, py)
        eta = np.arcsinh(np.divide(pz, pt, out=np.zeros_like(pz), where=pt > 0))
        phi = np.arctan2(py, px)
        jpt = np.hypot(px.sum(), py.sum())
        jeta = np.arcsinh(pz.sum() / jpt) if jpt > 0 else 0.0
        jphi = np.arctan2(py.sum(), px.sum())
        dr = np.hypot(eta - jeta, (phi - jphi + np.pi) % (2 * np.pi) - np.pi)
        return float((en * dr).sum() / max(en.sum(), 1e-12))

    worst = 0.0
    for i in np.linspace(0, len(ev) - 1, n).astype(int):
        e = ev[int(i)]
        px = np.asarray(e.px, dtype=float)
        py = np.asarray(e.py, dtype=float)
        pz = np.asarray(e.pz, dtype=float)
        en = np.asarray(e.E, dtype=float)
        g0 = one(px, py, pz, en)
        worst = max(worst, abs(g0 - girth[int(i)]))
        assert abs(one(px, py, pz, en, rotate=0.7) - g0) < 1e-6, "girth not rotation invariant"
    assert worst < 1e-6, worst  # float32 inputs: agreement to a few ulp
    print(f"girth self-check: {n} events, max |scalar - vectorised| = {worst:.2e}, rotation invariant")


def main() -> None:
    z = np.load(EXP / "prototype_distance_evolution.npz")
    preds = z["preds"]
    labels = z["labels"]
    Xn = z["X_norm"]
    d_top, d_qcd = z["dist_to_top"], z["dist_to_qcd"]
    tau32_all = z["tau32"].astype(np.float64)

    feats = pd.read_parquet(EXP / "test_features.parquet")
    assert len(feats) == len(preds), f"{len(feats)} vs {len(preds)}"
    n_sd = feats["nSD"].to_numpy()
    n_mult = feats["Mult"].to_numpy()
    fail = feats["zg"].to_numpy() < 0  # SoftDrop failures (nSD is a wrapper placeholder there)

    h5_path = DATA_DIR / "test.h5"
    ev, _, _ = load_awkward(h5_path, max_events=len(preds), lazy=False)
    extra = chunked(ev)
    check_girth(ev, extra["girth"])

    out: dict = {
        "protocol": {
            "binning": ("equal-frequency of arccos distance to the predicted class prototype, "
                        "within each predicted class, all 404k test events"),
            "n_bins": N_BINS,
            "girth": ("energy-fraction-weighted mean dR of constituents about the "
                      "momentum-sum jet axis, over the 200 constituent slots the loader "
                      "exposes (the trailing truth-level record in test.h5 is excluded)"),
            "n_SD": "number of constituents surviving SoftDrop (beta=0, z_cut=0.1); SoftDrop failures (zg<0) excluded",
            "n_kt1": f"number of C/A declusterings with kT > {KT_CUT} GeV",
            "prong_frac": "bin-level fraction of jets with tau32 < 0.5",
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
                "frac_tau32_lt_half": float((tau32_all[arm_mask][sel] < 0.5).mean()),
                "girth": float(extra["girth"][arm_mask][sel].mean()),
                "n_const": float(n_mult[arm_mask][sel].mean()),
                "n_sd": float(n_sd[arm_mask][sel & ~fail[arm_mask]].mean()),
                "n_kt1": float(extra["n_kt1"][arm_mask][sel].mean()),
            })
        out["classes"][arm] = {"n_total": int(arm_mask.sum()), "bins": bins}

    # Self-consistency of the 200-record girth (no external reference values).
    dst = EXP / "bin_figure_stats.json"
    dst.write_text(json.dumps(out, indent=2))
    print(f"wrote {dst}")

    for arm in ("top", "qcd"):
        c = out["classes"][arm]
        print(f"\n{arm.upper()}  n_total={c['n_total']}")
        print("%-3s %7s %8s %7s %7s %7s %7s %7s" % ("bin", "d", "girth", "ncons", "nSD", "n(kT>1)", "purity", "P(t32<.5)"))
        for b in c["bins"]:
            print("%-3d %7.3f %8.3f %7.1f %7.1f %7.2f %7.3f %7.3f" % (
                b["bin"], b["dist_own"], b["girth"], b["n_const"], b["n_sd"], b["n_kt1"],
                b["purity"], b["frac_tau32_lt_half"]))


if __name__ == "__main__":
    main()
