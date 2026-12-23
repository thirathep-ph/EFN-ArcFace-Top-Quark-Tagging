"""Per-mass-bin signal efficiency at overall signal efficiencies 0.30 / 0.50 / 0.70.

Sibling of compute_mass_decorrelation.py (which measures the single 50% operating
point): reuses its score definition, cut and efficiency helpers so the 0.50 row
reproduces experiments/robustness_s16_m05/mass_decorrelation.json exactly.
The 0.50 row is checked against that file BEFORE anything is written.

No retraining, no new data: cached 404k test events only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import arcefn  # noqa: F401  must precede pandas/sklearn/pyarrow
import awkward  # noqa: F401
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_mass_decorrelation import (  # noqa: E402
    EXP,
    MASS_BIN_EDGES,
    NPZ,
    RULE,
    SLAB,
    WINDOWS,
    auc,
    cut_for_eff,
    eff_at,
)

OUT = EXP / "mass_decorrelation_operating_points.json"
REFERENCE = EXP / "mass_decorrelation.json"
TARGETS = (0.30, 0.50, 0.70)
SANITY_TOL = 1e-9


def within_rule(spread_pp: float, slope_pp: float) -> str:
    if spread_pp < 5.0 and abs(slope_pp) < 0.2:
        return "decorrelated"
    if spread_pp < 10.0 and abs(slope_pp) < 0.4:
        return "partially_decorrelated"
    return "not_decorrelated"


def main() -> None:
    d = np.load(NPZ, allow_pickle=True)
    labels = d["labels"].astype(np.int64)
    mass = d["mass"].astype(np.float64)
    s = np.cos(d["dist_to_top"].astype(np.float64)) - np.cos(d["dist_to_qcd"].astype(np.float64))
    is_top = labels == 1

    n = int(s.size)
    assert n == 404000, n
    assert set(np.unique(labels)) == {0, 1}

    edges = MASS_BIN_EDGES
    pairs = list(zip(edges[:-1], edges[1:]))
    centres = [0.5 * (lo + hi) for lo, hi in pairs]

    points = []
    for target in TARGETS:
        thr = cut_for_eff(is_top, s, target)
        sig_global = eff_at(is_top, s, thr)
        bkg_global = eff_at(~is_top, s, thr)
        sig_eff, bkg_eff, n_top_b, n_qcd_b = [], [], [], []
        for lo, hi in pairs:
            w = (mass >= lo) & (mass < hi)
            yt, yq = is_top[w], ~is_top[w]
            ns, nb = int(yt.sum()), int(yq.sum())
            n_top_b.append(ns)
            n_qcd_b.append(nb)
            sig_eff.append(eff_at(yt, s[w], thr) if ns else float("nan"))
            bkg_eff.append(eff_at(yq, s[w], thr) if nb else float("nan"))

        good = [i for i, (a, b) in enumerate(zip(n_top_b, n_qcd_b)) if a >= 100 and b >= 100]
        cx = np.array([centres[i] for i in good])
        cy = np.array([sig_eff[i] for i in good])
        slope_per_gev = float(np.polyfit(cx, cy, 1)[0])
        slope_pp = slope_per_gev * 100.0
        spread_pp = float((np.nanmax(cy) - np.nanmin(cy)) * 100.0)
        imin = int(good[int(np.argmin(cy))])
        imax = int(good[int(np.argmax(cy))])

        row = {
            "target_signal_eff": target,
            "s_cut": thr,
            "global_signal_eff": sig_global,
            "global_background_eff": bkg_global,
            "mass_bin_edges": edges,
            "mass_bin_centres": centres,
            "n_top": n_top_b,
            "n_qcd": n_qcd_b,
            "signal_eff": sig_eff,
            "background_eff": bkg_eff,
            "min_signal_eff_bin": {"mass_lo": pairs[imin][0], "mass_hi": pairs[imin][1],
                                   "signal_eff": sig_eff[imin]},
            "max_signal_eff_bin": {"mass_lo": pairs[imax][0], "mass_hi": pairs[imax][1],
                                   "signal_eff": sig_eff[imax]},
            "spread_pp": spread_pp,
            "slope_signal_eff_per_gev": slope_per_gev,
            "slope_signal_eff_pp_per_gev": slope_pp,
            "bins_used_in_fit": [edges[i] for i in good],
            "within_rule": within_rule(spread_pp, slope_pp),
        }
        points.append(row)
        print(f"\n== target sig eff {target:.2f}: s_cut={thr:.4f} "
              f"(global {sig_global:.4f}, bkg {bkg_global:.4f}) ==")
        print(f"  spread {spread_pp:.2f} pp, slope {slope_pp:+.3f} pp/GeV -> {row['within_rule']}")
        print(f"  min {sig_eff[imin]:.3f} in [{pairs[imin][0]:.0f},{pairs[imin][1]:.0f})  "
              f"max {sig_eff[imax]:.3f} in [{pairs[imax][0]:.0f},{pairs[imax][1]:.0f})")
        print("  per bin: " + "  ".join(f"[{lo:.0f},{hi:.0f})={e:.3f}"
                                       for (lo, hi), e in zip(pairs, sig_eff)))

    # Fixed-mass-slab AUC: operating-point independent, computed once (same slabs as the producer).
    mass_dist = np.abs(mass - 172.0)
    slab_edges = np.arange(140.0, 220.0 + 1e-9, 5.0)
    slab_sweep = []
    for lo, hi in zip(slab_edges[:-1], slab_edges[1:]):
        w = (mass >= lo) & (mass < hi)
        yw = labels[w]
        nt, nq = int((yw == 1).sum()), int((yw == 0).sum())
        both = nt >= 2 and nq >= 2
        slab_sweep.append({
            "mass_lo": float(lo),
            "mass_hi": float(hi),
            "n_top": nt,
            "n_qcd": nq,
            "auc_s": auc(yw, s[w]) if both else float("nan"),
            "auc_mass_only": (1.0 - auc(yw, mass_dist[w])) if both else float("nan"),
        })
    valid_aucs = [r["auc_s"] for r in slab_sweep if np.isfinite(r["auc_s"])]

    # ---------------- sanity gate: the 0.50 row must reproduce mass_decorrelation.json ----------------
    ref = json.loads(REFERENCE.read_text())
    ref_dec = ref["decorrelation"]
    row50 = next(p for p in points if p["target_signal_eff"] == 0.50)
    eff_diff = float(np.max(np.abs(np.array(row50["signal_eff"]) - np.array(ref_dec["signal_eff"]))))
    spread_diff = abs(row50["spread_pp"] - ref_dec["spread_pp"])
    ref_good = [i for i, (a, b) in enumerate(zip(ref_dec["n_top"], ref_dec["n_qcd"]))
                if a >= 100 and b >= 100]
    ref_eff = np.array(ref_dec["signal_eff"])
    ref_min = ref_good[int(np.nanargmin(ref_eff[ref_good]))]
    ref_max = ref_good[int(np.nanargmax(ref_eff[ref_good]))]
    sanity = {
        "reference_file": str(REFERENCE.as_posix()),
        "tolerance": SANITY_TOL,
        "signal_eff_max_abs_diff": eff_diff,
        "spread_pp_recomputed": row50["spread_pp"],
        "spread_pp_reference": ref_dec["spread_pp"],
        "spread_pp_abs_diff": spread_diff,
        "bin_100_140_signal_eff": row50["signal_eff"][0],
        "bin_160_190_signal_eff": [row50["signal_eff"][2], row50["signal_eff"][3]],
        "min_bin_recomputed": row50["min_signal_eff_bin"],
        "min_bin_reference": {"mass_lo": edges[ref_min], "mass_hi": edges[ref_min + 1],
                              "signal_eff": ref_dec["signal_eff"][ref_min]},
        "max_bin_recomputed": row50["max_signal_eff_bin"],
        "max_bin_reference": {"mass_lo": edges[ref_max], "mass_hi": edges[ref_max + 1],
                              "signal_eff": ref_dec["signal_eff"][ref_max]},
    }
    sanity["passed"] = bool(
        eff_diff < SANITY_TOL
        and spread_diff < SANITY_TOL
        and sanity["min_bin_recomputed"]["mass_lo"] == sanity["min_bin_reference"]["mass_lo"]
        and sanity["max_bin_recomputed"]["mass_lo"] == sanity["max_bin_reference"]["mass_lo"]
    )
    if not sanity["passed"]:
        raise SystemExit("SANITY CHECK FAILED -- not writing output:\n" + json.dumps(sanity, indent=2))
    print(f"\nsanity check passed: 50% row matches mass_decorrelation.json "
          f"(max |Δeff| = {eff_diff:.3e}, |Δspread| = {spread_diff:.3e} pp)")

    def spread_txt(p: dict) -> str:
        return f"{p['spread_pp']:.1f} pp ({p['min_signal_eff_bin']['signal_eff']:.1%} in " \
               f"[{p['min_signal_eff_bin']['mass_lo']:.0f},{p['min_signal_eff_bin']['mass_hi']:.0f}) to " \
               f"{p['max_signal_eff_bin']['signal_eff']:.1%} in " \
               f"[{p['max_signal_eff_bin']['mass_lo']:.0f},{p['max_signal_eff_bin']['mass_hi']:.0f}))"

    verdict = (
        "Weakly supervised prototype-angle score is NOT mass-independent at any tested "
        "operating point: signal-efficiency spread across mass is "
        + "; ".join(f"{p['spread_pp']:.1f} pp at {p['target_signal_eff']:.0%}" for p in points)
        + ". Mass decorrelation is needed across the whole efficiency range."
    )

    out = {
        "protocol": {
            "score": "s = cos(dist_to_top) - cos(dist_to_qcd)  [arccos radians]",
            "margin_note": "npz 'margin' is unsigned and saturated; not used",
            "windows": [[a, b] for a, b in WINDOWS],
            "mass_bin_edges": edges,
            "target_signal_effs": list(TARGETS),
            "narrow_slab": [SLAB[0], SLAB[1]],
            "n_events": n,
            "retraining": False,
            "new_data": False,
            "source": str(NPZ.as_posix()),
            "reference": str(REFERENCE.as_posix()),
        },
        "verdict_rule": RULE,
        "sanity_check": sanity,
        "operating_points": points,
        "mass_dependence_shape": {
            "slab_sweep": slab_sweep,
            "slab_auc_s_min": float(min(valid_aucs)),
            "slab_auc_s_median": float(np.median(valid_aucs)),
            "note": (
                "fixed-mass-slab AUC is operating-point independent: inside a 5 GeV slab mass "
                "carries almost nothing, so the remaining AUC(s) is substructure information"
            ),
        },
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")

    back = json.loads(OUT.read_text())
    for key in ("protocol", "sanity_check", "operating_points", "mass_dependence_shape", "verdict"):
        assert key in back, key
    assert len(back["operating_points"]) == len(TARGETS)
    assert back["sanity_check"]["passed"] is True


if __name__ == "__main__":
    main()
