"""What physically distinguishes wrong predictions (FP/FN) from correct ones (TP/TN).

Reads ONLY the cached per-event artifact produced by
compute_prototype_distance_evolution.py; no training, no inference.

Signed decision margin s = cos(dist_to_top) - cos(dist_to_qcd) carries the sign
of the decision (the stored `margin` field is unsigned and saturates).

Output: experiments/robustness_s16_m05/wrong_quadrants.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP = Path("experiments/robustness_s16_m05")
NPZ = EXP / "prototype_distance_evolution.npz"
DILUTE = Path("experiments/distance_dilute.json")
OUT = EXP / "wrong_quadrants.json"

GROUPS = ("TP", "TN", "FP", "FN")
# Pinned by arcface_seed_metrics.json 42.confusion_matrix ([[TN,FP],[FN,TP]]).
GROUP_N = {"TP": 190018, "TN": 181017, "FP": 20897, "FN": 12068}
FEATURES = ("mass", "tau32", "zg", "theta_g", "n_constituents")
QS = (5, 25, 50, 75, 95)
MASS_CUT = 160.0
TAU32_CUT = 0.5


def qstats(v: np.ndarray) -> dict:
    q = np.percentile(v, QS)
    return {
        "mean": float(v.mean()),
        "q05": float(q[0]),
        "q25": float(q[1]),
        "median": float(q[2]),
        "q75": float(q[3]),
        "q95": float(q[4]),
    }


def main() -> int:
    z = np.load(NPZ)
    labels = z["labels"].astype(int)
    preds = z["preds"].astype(int)
    correct = z["correct"].astype(bool)
    n_ev = labels.size

    s = np.cos(z["dist_to_top"].astype(np.float64)) - np.cos(
        z["dist_to_qcd"].astype(np.float64)
    )

    # --- sanity 1: decision sign reproduces the stored prediction ------------
    n_bad_sign = int(((s > 0) != (preds == 1)).sum())
    assert n_bad_sign == 0, f"sign(s) != preds on {n_bad_sign} events"

    groups = {
        "TP": correct & (labels == 1),
        "TN": correct & (labels == 0),
        "FP": ~correct & (preds == 1),
        "FN": ~correct & (preds == 0),
    }
    # --- sanity 2: group sizes are the pinned confusion-matrix entries -------
    for g in GROUPS:
        n = int(groups[g].sum())
        assert n == GROUP_N[g], f"{g}: n={n} expected {GROUP_N[g]}"
    assert sum(GROUP_N.values()) == n_ev, "groups do not cover the test set"

    # --- sanity 3: class means of s match the published dilute margins ------
    dilute = json.loads(DILUTE.read_text(encoding="utf-8"))["margin"]
    for g in GROUPS:
        got = float(s[groups[g]].mean())
        ref = float(dilute[g]["mean"])
        assert abs(got - ref) <= 1e-6, f"{g}: mean s {got!r} != dilute {ref!r}"
        assert int(dilute[g]["n"]) == GROUP_N[g], f"{g}: dilute n mismatch"

    feats = {k: z[k].astype(np.float64) for k in FEATURES}
    # Sentinels from the feature cache: mass < 0 and zg/theta_g == -1 mark jets
    # whose observable is undefined (too few constituents). Excluded per feature.
    invalid = {k: ~np.isfinite(v) | (v < 0.0 if k == "mass" else v == -1.0)
               for k, v in feats.items()}

    out: dict = {
        "meta": {
            "n_events": int(n_ev),
            "artifact": str(NPZ.as_posix()),
            "reference_margins": str(DILUTE.as_posix()),
            "signed_margin": "cos(dist_to_top) - cos(dist_to_qcd), radians",
            "mass_cut_GeV": MASS_CUT,
            "tau32_cut": TAU32_CUT,
            "group_definition": "TP/TN = correct & label 1/0; FP/FN = incorrect & "
                                "pred 1/0",
            "note": "stats per feature exclude undefined sentinels; n_used reports "
                    "the count actually summarised",
        },
        "groups": {},
        "quadrants": {},
        "continuity": {},
    }

    for g in GROUPS:
        m = groups[g]
        rec: dict = {"n": int(m.sum())}
        for k, v in feats.items():
            ok = m & ~invalid[k]
            rec[k] = qstats(v[ok]) | {"n_used": int(ok.sum())}
        rec["signed_margin"] = qstats(s[m])
        rec["frac_mass_gt_160"] = float((feats["mass"][m] > MASS_CUT).mean())
        rec["frac_tau32_lt_0p5"] = float((feats["tau32"][m] < TAU32_CUT).mean())
        out["groups"][g] = rec

    # --- 2x2 quadrant table: is a wrong event top-like in one attribute? ----
    mass_like = feats["mass"] > MASS_CUT
    sub_like = feats["tau32"] < TAU32_CUT
    # Cross-check the reused 160 GeV cut against its published accuracy.
    mass_cut_acc = float(((mass_like).astype(int) == labels).mean())
    published = json.loads(
        (Path("experiments") / "mass_cut_results.json").read_text(
            encoding="utf-8"))["cuts_ge"]["160_GeV"]["accuracy"]
    assert abs(mass_cut_acc - published) <= 1e-6, (
        f"mass>{MASS_CUT} accuracy {mass_cut_acc!r} != published {published!r}")

    wrong = preds != labels
    n_wrong = int(wrong.sum())
    for a in (0, 1):
        for b in (0, 1):
            q = (mass_like == bool(a)) & (sub_like == bool(b))
            n_q = int(q.sum())
            out["quadrants"][f"mass_like_{a}_substructure_like_{b}"] = {
                "n": n_q,
                "frac_of_test": float(n_q / n_ev),
                "true_top_frac": float(labels[q].mean()),
                "pred_top_frac": float(preds[q].mean()),
                "accuracy": float((preds[q] == labels[q]).mean()),
                "n_errors": int((q & wrong).sum()),
                "n_fp": int((q & wrong & (preds == 1)).sum()),
                "n_fn": int((q & wrong & (preds == 0)).sum()),
                "frac_of_all_errors": float((q & wrong).sum() / n_wrong),
            }
    out["meta"]["mass_cut_only_accuracy"] = mass_cut_acc

    # --- continuity: are the errors boundary events? ------------------------
    a_s = np.abs(s)
    for g in GROUPS:
        m = groups[g]
        out["continuity"][g] = {
            "n": int(m.sum()),
            "frac_abs_s_lt_0p10": float((a_s[m] < 0.10).mean()),
            "frac_abs_s_lt_0p25": float((a_s[m] < 0.25).mean()),
            "median_abs_s": float(np.median(a_s[m])),
        }
    out["continuity"]["all"] = {
        "n": int(n_ev),
        "frac_abs_s_lt_0p10": float((a_s < 0.10).mean()),
        "frac_abs_s_lt_0p25": float((a_s < 0.25).mean()),
        "median_abs_s": float(np.median(a_s)),
    }

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ print
    print(f"n_events={n_ev}  sign(s)==preds on all events\n", flush=True)
    hdr = f"{'grp':4s} {'n':>7s} " + " ".join(f"{k[:11]:>11s}" for k in FEATURES)
    print(hdr + f" {'signed_s':>9s}", flush=True)
    for g in GROUPS:
        r = out["groups"][g]
        row = f"{g:4s} {r['n']:7d} " + " ".join(
            f"{r[k]['median']:11.4f}" for k in FEATURES)
        print(row + f" {r['signed_margin']['median']:+9.4f}  (medians)", flush=True)
    print("\nper-group frac mass>160 / tau32<0.5:", flush=True)
    for g in GROUPS:
        r = out["groups"][g]
        print(f"  {g:4s} mass>160 {r['frac_mass_gt_160']:.4f}   "
              f"tau32<0.5 {r['frac_tau32_lt_0p5']:.4f}", flush=True)

    print("\nquadrants (mass_like = mass>160, sub_like = tau32<0.5):", flush=True)
    print(f"  {'mass':>4s} {'sub':>4s} {'n':>7s} {'true_top':>9s} "
          f"{'pred_top':>9s} {'acc':>7s} {'n_err':>7s} {'n_fp':>6s} "
          f"{'n_fn':>6s} {'%err':>6s}", flush=True)
    for a in (0, 1):
        for b in (0, 1):
            q = out["quadrants"][f"mass_like_{a}_substructure_like_{b}"]
            print(f"  {a:4d} {b:4d} {q['n']:7d} {q['true_top_frac']:9.4f} "
                  f"{q['pred_top_frac']:9.4f} {q['accuracy']:7.4f} "
                  f"{q['n_errors']:7d} {q['n_fp']:6d} {q['n_fn']:6d} "
                  f"{100 * q['frac_of_all_errors']:6.1f}", flush=True)
    print(f"  mass>{MASS_CUT:.0f} cut alone: acc {out['meta']['mass_cut_only_accuracy']:.4f}",
          flush=True)

    print("\ncontinuity on |s|:", flush=True)
    for g in (*GROUPS, "all"):
        c = out["continuity"][g]
        print(f"  {g:4s} n={c['n']:7d} |s|<0.10 {c['frac_abs_s_lt_0p10']:.4f}  "
              f"|s|<0.25 {c['frac_abs_s_lt_0p25']:.4f}  "
              f"median|s| {c['median_abs_s']:.4f}", flush=True)

    print(f"\nassertions passed; saved -> {OUT.as_posix()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
