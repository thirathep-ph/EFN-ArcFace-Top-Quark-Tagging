#!/usr/bin/env python
"""Deferred verification analyses for the ArcEFN paper.

Five independent checks, each writing one JSON artifact under
experiments/robustness_s16_m05/:

  bootstrap      event bootstrap CIs for the T/F DGLAP exponents (FP/FN focus)
  mass_matched   mass(- and tau32-)matched QCD control for the FP exponent
  quadrant_scan  mass/tau32 threshold scan of the mass-like/not-prong-like region
  valley         interior-minimum statistics for the 60-bin ordering density
  frozen_part    ordering metrics for the frozen-ParT head cosines

Usage (from the repo root):
    .\\.venv\\Scripts\\python.exe scripts/analysis/verify_deferred_analyses.py --task all
    .\\.venv\\Scripts\\python.exe scripts/analysis/verify_deferred_analyses.py --task bootstrap

Existing output artifacts are moved under archive/deferred_verification/ before
being overwritten; nothing is deleted.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.compute_tpfp_dglap import fit_bounded  # noqa: E402

EXP = ROOT / "experiments" / "robustness_s16_m05"
PDE_NPZ = EXP / "prototype_distance_evolution.npz"
TPFP_NPZ = EXP / "tpfp_dglap.npz"
# Frozen-ParT head-cosine input is not redistributed; point ARCEFN_PART_NPZ
# at a local part_arcface_head_cos.npz to rerun the frozen_part task.
PART_NPZ = Path(os.environ.get(
    "ARCEFN_PART_NPZ", ROOT / "experiments" / "part_arcface_head_cos.npz"))
ARCHIVE = ROOT / "archive" / "deferred_verification"

SEED = 42
N_BOOT = 200
STATUSES = ("TP", "TN", "FP", "FN")


# --------------------------------------------------------------------------- io
def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        dest = ARCHIVE / f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}"
        shutil.move(str(path), str(dest))
        print(f"archived {path} -> {dest}")
    path.write_text(json.dumps(_jsonable(obj), indent=2), encoding="utf-8")
    print(f"saved {path}")


def load_status_data():
    d = np.load(TPFP_NPZ)
    y = d["y_true"].astype(int)
    p = d["preds"].astype(int)
    masks = {
        "TP": (y == 1) & (p == 1),
        "TN": (y == 0) & (p == 0),
        "FP": (y == 0) & (p == 1),
        "FN": (y == 1) & (p == 0),
    }
    return d["zg_all"].astype(float), d["mass_all"].astype(float), masks, y, p


def load_pde():
    return np.load(PDE_NPZ)


# ------------------------------------------------------------------- bootstrap
def ci95(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return None
    lo, med, hi = np.percentile(v, [2.5, 50.0, 97.5])
    return {"lo": float(lo), "median": float(med), "hi": float(hi)}


def bootstrap_alpha_beta(zg, n_boot, rng):
    n = len(zg)
    alphas, betas = [], []
    fails = a_bound = b_bound = 0
    for _ in range(n_boot):
        f = fit_bounded(zg[rng.integers(0, n, n)])
        if f["alpha"] is None:
            fails += 1
            continue
        a, b = f["alpha"], f["beta"]
        alphas.append(a)
        betas.append(b)
        a_bound += int(min(abs(a), abs(a + 2.0)) < 1e-6)
        b_bound += int(min(abs(b), abs(b - 10.0)) < 1e-6)
    a = np.asarray(alphas)
    b = np.asarray(betas)
    summary = {
        "n_boot": int(n_boot),
        "n_valid": int(a.size),
        "n_failed": int(fails),
        "alpha_mean": float(a.mean()) if a.size else None,
        "alpha_ci95": ci95(a),
        "beta_mean": float(b.mean()) if b.size else None,
        "beta_ci95": ci95(b),
        "frac_alpha_at_bound": float(a_bound / a.size) if a.size else None,
        "frac_beta_at_bound": float(b_bound / b.size) if b.size else None,
    }
    return summary, a, b


def diff_summary(a, b, a_point, b_point):
    n = min(len(a), len(b))
    d = np.asarray(a[:n]) - np.asarray(b[:n])
    return {
        "point": float(a_point - b_point),
        "bootstrap_mean": float(d.mean()),
        "ci95": ci95(d),
        "frac_positive": float((d > 0).mean()),
        "excludes_zero_95": bool(d.size and (np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)),
    }


def task_bootstrap():
    zg, _mass, masks, _y, _p = load_status_data()
    rng = np.random.default_rng(SEED)
    out = {
        "meta": {
            "description": "Event bootstrap of the bounded zg power-law fit per prediction status",
            "artifact_input": "experiments/robustness_s16_m05/tpfp_dglap.npz",
            "n_boot": N_BOOT,
            "seed": SEED,
            "fit": "P(zg)=A zg^alpha (1-zg)^beta, alpha in [-2,0], beta in [0,10], 30 bins, zg in (0.1,0.5)",
            "bound_rule": "parameter within 1e-6 of a bound",
            "note": "TP (alpha) and TN (beta) are bound-pinned in the point fit; their "
                    "bootstrap distributions pile on the bound, so difference CIs involving "
                    "them are conservative/edge-distributed, not standard-coverage intervals.",
        },
        "status": {},
        "separations": {},
    }
    draws = {}
    points = {}
    for name in STATUSES:
        point = fit_bounded(zg[masks[name]])
        summary, a, b = bootstrap_alpha_beta(zg[masks[name]], N_BOOT, rng)
        points[name] = point
        draws[name] = a
        out["status"][name] = {
            "n_group": int(masks[name].sum()),
            "point": point,
            "bootstrap": summary,
        }
    a_fp, a_tn, a_tp = draws["FP"], draws["TN"], draws["TP"]
    out["separations"] = {
        "FP_minus_TN": diff_summary(a_fp, a_tn, points["FP"]["alpha"], points["TN"]["alpha"]),
        "FP_minus_TP": diff_summary(a_fp, a_tp, points["FP"]["alpha"], points["TP"]["alpha"]),
        "closeness_margin_2FP_minus_TP_minus_TN": diff_summary(
            2 * a_fp, a_tp + a_tn[: min(len(a_tp), len(a_tn))],
            2 * points["FP"]["alpha"],
            points["TP"]["alpha"] + points["TN"]["alpha"],
        ),
        "definition": {
            "FP_minus_TN": "alpha_FP - alpha_TN; positive means FP is shallower (less QCD-like)",
            "FP_minus_TP": "alpha_FP - alpha_TP; negative means FP is steeper than TP",
            "closeness_margin": "(alpha_FP-alpha_TN) - (alpha_TP-alpha_FP); positive means "
                                "FP is closer to TP than to TN",
        },
    }
    write_json(EXP / "dglap_tf_bootstrap.json", out)
    return out


# --------------------------------------------------------------- mass matching
def match_reservoir(fp_mass, fp_tau, res_idx, all_mass, all_tau, rng, k=200,
                    use_tau=False, tau_top=5):
    """For each FP event draw a reservoir event from its k nearest in mass.

    With use_tau, draw uniformly among the tau_top candidates (within the mass
    window) closest in tau32.
    """
    order = res_idx[np.argsort(all_mass[res_idx])]
    rms = all_mass[order]
    pos = np.searchsorted(rms, fp_mass)
    out = np.empty(len(fp_mass), dtype=int)
    half = k // 2
    for i in range(len(fp_mass)):
        lo = max(0, pos[i] - half)
        hi = min(len(order), pos[i] + half)
        cand = order[lo:hi]
        if cand.size == 0:  # cannot happen with a non-empty reservoir
            cand = order
        if use_tau:
            dt = np.abs(all_tau[cand] - fp_tau[i])
            m = min(tau_top, cand.size)
            top = cand[np.argpartition(dt, m - 1)[:m]]
            out[i] = rng.choice(top)
        else:
            out[i] = rng.choice(cand)
    return out


def task_mass_matched():
    zg, mass, masks, y, p = load_status_data()
    pde = load_pde()
    tau = pde["tau32"].astype(float)
    assert np.array_equal(y, pde["labels"].astype(int)), "tpfp/pde event order mismatch"

    fp = masks["FP"]
    fp_mass, fp_tau = mass[fp], tau[fp]
    reservoirs = {
        "qcd_all": np.flatnonzero(y == 0),
        "tn": np.flatnonzero(masks["TN"]),
    }
    rng = np.random.default_rng(SEED)
    point = {name: fit_bounded(zg[masks[name]]) for name in STATUSES}

    out = {
        "meta": {
            "description": "Mass(- and tau32-)matched QCD control for the FP zg exponent",
            "artifact_inputs": [
                "experiments/robustness_s16_m05/tpfp_dglap.npz",
                "experiments/robustness_s16_m05/prototype_distance_evolution.npz",
            ],
            "matching": "for each FP event, draw one reservoir event from its k=200 nearest "
                        "in jet mass (window shrinks below k at reservoir mass edges); "
                        "tau32 variant draws among the 5 closest in tau32 inside "
                        "that mass window",
            "n_boot": N_BOOT,
            "seed": SEED,
            "reservoirs": {"qcd_all": "all true-QCD jets (includes FP)", "tn": "correctly classified QCD only"},
            "note": "qcd_all contains the FP sample itself; tn is clean but prediction-selected "
                    "and sparse at high mass. unique_reservoir_events reports the effective pool "
                    "used by one matched draw.",
        },
        "point_fits": {
            "FP": point["FP"], "TP": point["TP"], "TN": point["TN"],
            "FP_mass_mean": float(fp_mass.mean()), "FP_mass_median": float(np.median(fp_mass)),
            "FP_tau32_mean": float(fp_tau.mean()), "FP_tau32_median": float(np.median(fp_tau)),
        },
        "variants": {},
    }

    for res_name, res_idx in reservoirs.items():
        for tau_mode in (False, True):
            label = f"{res_name}_{'mass_tau32' if tau_mode else 'mass'}"
            a_fp_draws, a_qcd_draws = [], []
            mass_means, tau_means, uniq = [], [], []
            ks_mass = ks_tau = None  # set on the first successful draw below
            for b in range(N_BOOT):
                idx = match_reservoir(fp_mass, fp_tau, res_idx, mass, tau, rng,
                                      use_tau=tau_mode)
                f_qcd = fit_bounded(zg[idx])
                f_fp = fit_bounded(zg[fp][rng.integers(0, fp.sum(), int(fp.sum()))])
                if f_qcd["alpha"] is None or f_fp["alpha"] is None:
                    continue
                a_qcd_draws.append(f_qcd["alpha"])
                a_fp_draws.append(f_fp["alpha"])
                mass_means.append(float(mass[idx].mean()))
                tau_means.append(float(tau[idx].mean()))
                uniq.append(int(np.unique(idx).size))
                if ks_mass is None:
                    ks_mass = float(ks_2samp(mass[idx], fp_mass).statistic)
                    ks_tau = float(ks_2samp(tau[idx], fp_tau).statistic)
            aq = np.asarray(a_qcd_draws)
            af = np.asarray(a_fp_draws)
            n = min(len(aq), len(af))
            aq, af = aq[:n], af[:n]
            d_fp_qcd = af - aq
            dist_tp = np.abs(af - point["TP"]["alpha"])
            dist_qcd = np.abs(af - aq)
            closer_tp = dist_qcd - dist_tp  # positive => closer to TP than to matched QCD
            out["variants"][label] = {
                "reservoir": res_name,
                "tau32_matched": bool(tau_mode),
                "matched_mass_mean": float(np.mean(mass_means)),
                "matched_tau32_mean": float(np.mean(tau_means)),
                "unique_reservoir_events_per_draw": float(np.mean(uniq)),
                "ks_mass_vs_FP": ks_mass,
                "ks_tau32_vs_FP": ks_tau,
                "matched_qcd_alpha_mean": float(aq.mean()),
                "matched_qcd_alpha_ci95": ci95(aq),
                "matched_qcd_alpha_median": float(np.median(aq)),
                "FP_alpha_mean": float(af.mean()),
                "FP_alpha_ci95": ci95(af),
                "FP_minus_matched_QCD": {
                    "mean": float(d_fp_qcd.mean()),
                    "ci95": ci95(d_fp_qcd),
                },
                "FP_closer_to_TP_than_matched_QCD": {
                    "mean": float(closer_tp.mean()),
                    "ci95": ci95(closer_tp),
                    "frac_positive": float((closer_tp > 0).mean()),
                    "positive_means_closer_to_TP": True,
                },
                "dist_FP_to_TP_point": float(abs(point["FP"]["alpha"] - point["TP"]["alpha"])),
                "dist_FP_to_matched_QCD_mean": float(np.mean(dist_qcd)),
            }
    write_json(EXP / "mass_matched_dglap.json", out)
    return out


# ---------------------------------------------------------------- quadrant scan
def task_quadrant_scan():
    pde = load_pde()
    mass = pde["mass"].astype(float)
    tau = pde["tau32"].astype(float)
    labels = pde["labels"].astype(int)
    preds = pde["preds"].astype(int)
    n = len(labels)
    wrong = preds != labels
    n_wrong = int(wrong.sum())

    mass_cuts = [150, 155, 160, 165, 170, 175, 180]
    tau_cuts = [0.40, 0.45, 0.50, 0.55, 0.60]
    rows = []
    for mc in mass_cuts:
        for tc in tau_cuts:
            region = (mass > mc) & (tau > tc)
            prong = (mass > mc) & (tau < tc)
            rows.append({
                "mass_cut": mc,
                "tau32_cut": tc,
                "region": "mass > cut & tau32 > cut (mass-like, not prong-like)",
                "n": int(region.sum()),
                "frac_of_test": float(region.sum() / n),
                "n_errors": int((region & wrong).sum()),
                "frac_of_all_errors": float((region & wrong).sum() / n_wrong),
                "n_fp": int((region & wrong & (preds == 1)).sum()),
                "n_fn": int((region & wrong & (preds == 0)).sum()),
                "accuracy": float((preds[region] == labels[region]).mean()),
                "error_enrichment": float(((region & wrong).sum() / n_wrong) / (region.sum() / n)),
                "prong_like_complement": {
                    "n": int(prong.sum()),
                    "frac_of_test": float(prong.sum() / n),
                    "n_errors": int((prong & wrong).sum()),
                    "frac_of_all_errors": float((prong & wrong).sum() / n_wrong),
                },
            })
    err = [r["frac_of_all_errors"] for r in rows]
    frac = [r["frac_of_test"] for r in rows]
    imin = int(np.argmin(err))
    imax = int(np.argmax(err))
    out = {
        "meta": {
            "description": "Threshold scan of the mass-like/not-prong-like failure quadrant",
            "artifact_input": "experiments/robustness_s16_m05/prototype_distance_evolution.npz",
            "n_events": n,
            "n_errors": n_wrong,
            "mass_cuts_GeV": mass_cuts,
            "tau32_cuts": tau_cuts,
            "region": "mass > mass_cut AND tau32 > tau32_cut",
        },
        "scan": rows,
        "summary": {
            "frac_of_all_errors_min": err[imin],
            "frac_of_all_errors_min_at": {"mass_cut": rows[imin]["mass_cut"], "tau32_cut": rows[imin]["tau32_cut"]},
            "frac_of_all_errors_max": err[imax],
            "frac_of_all_errors_max_at": {"mass_cut": rows[imax]["mass_cut"], "tau32_cut": rows[imax]["tau32_cut"]},
            "frac_of_test_min": min(frac),
            "frac_of_test_max": max(frac),
        },
    }
    write_json(EXP / "quadrant_scan.json", out)
    return out


# ---------------------------------------------------------------------- valley
def prominence(hist, i):
    h = hist[i]
    left = None
    for j in range(i - 1, -1, -1):
        if hist[j] > h:
            left = hist[j]
            break
    right = None
    for j in range(i + 1, len(hist)):
        if hist[j] > h:
            right = hist[j]
            break
    if left is None and right is None:
        return 0.0
    if left is None:
        return float(right - h)
    if right is None:
        return float(left - h)
    return float(min(left, right) - h)


def valley_stats(hist):
    hist = np.asarray(hist)
    n = len(hist)
    interior = hist[1:-1]
    imin = int(np.argmin(interior)) + 1
    hmax = int(hist.max())
    edge_max = int(max(hist[0], hist[-1]))
    interior_max = int(interior.max())
    proms = []
    for i in range(1, n - 1):
        if hist[i] <= hist[i - 1] and hist[i] <= hist[i + 1]:
            proms.append((prominence(hist, i), i))
    max_prom, prom_i = max(proms) if proms else (0.0, imin)
    strict = []
    for i in range(1, n - 1):
        if hist[i] < hist[i - 1] and hist[i] < hist[i + 1] and hist[i] < 0.5 * max(hist[i - 1], hist[i + 1]):
            strict.append(i)
    return {
        "n_bins": n,
        "counts": hist,
        "min_count": int(hist.min()),
        "max_count": hmax,
        "n_empty": int((hist == 0).sum()),
        "interior_min_count": int(hist[imin]),
        "interior_min_bin": imin,
        "edge_max_count": edge_max,
        "interior_min_over_edge_max": float(hist[imin] / edge_max) if edge_max else None,
        "interior_min_over_interior_max": float(hist[imin] / interior_max) if interior_max else None,
        "max_local_min_prominence": float(max_prom),
        "max_local_min_prominence_bin": int(prom_i),
        "max_local_min_prominence_over_peak": float(max_prom / hmax) if hmax else None,
        "global_interior_min_prominence": prominence(hist, imin),
        "global_interior_min_prominence_over_peak": prominence(hist, imin) / hmax if hmax else None,
        "n_interior_bins_below_1pct_peak": int((interior < 0.01 * hmax).sum()),
        "n_interior_bins_below_5pct_peak": int((interior < 0.05 * hmax).sum()),
        "strict_valley_bins_original_criterion": strict,
        "n_strict_valleys": len(strict),
        "prominence_definition": "nearest bin on each side with a larger count; "
                                 "prominence = min(left,right) - count",
        "interpretation": ("no prominent interior valley" if max_prom / hmax < 0.05
                           else "interior valley is prominent"),
    }


def task_valley():
    pde = load_pde()
    s = np.cos(pde["dist_to_top"].astype(float)) - np.cos(pde["dist_to_qcd"].astype(float))
    u = s[:50000]
    hist, edges = np.histogram(u, bins=60)
    stats = valley_stats(hist)
    out = {
        "meta": {
            "description": "Interior-minimum statistics for the 60-bin ordering density",
            "artifact_input": "experiments/robustness_s16_m05/prototype_distance_evolution.npz",
            "coordinate": "signed margin s = cos(dist_to_top) - cos(dist_to_qcd), proportional "
                          "to the prototype decision axis u (positive scale), first 50k events "
                          "as in experiments/ordered_vs_grouped.json",
            "n_events": int(len(u)),
            "reproduces_original_density": {
                "min_count": int(hist.min()), "max_count": int(hist.max()),
                "n_empty": int((hist == 0).sum()),
                "expected": {"min_count": 279, "max_count": 11580, "n_empty": 0},
            },
        },
        "density": stats,
        "bin_edges": edges,
    }
    write_json(EXP / "ordered_vs_grouped_valley.json", out)
    return out


# ----------------------------------------------------------------- frozen ParT
def spearman(x, y):
    r = spearmanr(x, y)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(x))}


def equal_freq_bins(x, n_bins=10):
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=int)
    ranks[order] = np.arange(len(x))
    return ranks * n_bins // len(x)


def task_frozen_part():
    if not PART_NPZ.exists():
        raise SystemExit(
            f"frozen-ParT input not found: {PART_NPZ} (set ARCEFN_PART_NPZ to a "
            "local part_arcface_head_cos.npz; it is not redistributed)")
    part = np.load(PART_NPZ)
    pde = load_pde()
    cos = part["cos"].astype(float)
    labels = part["labels"].astype(int)
    mass = pde["mass"].astype(float)
    tau = pde["tau32"].astype(float)
    pde_labels = pde["labels"].astype(int)

    matching = {
        "n_events": int(len(labels)),
        "labels_identical_to_arcefn_test_order": bool(np.array_equal(labels, pde_labels)),
        "part_accuracy": float((cos.argmax(1) == labels).mean()),
        "paper_expected_accuracy": 0.8664,
        "mass_tau32_source": "experiments/robustness_s16_m05/prototype_distance_evolution.npz "
                             "(same 404k test order; verified equal to test_features.parquet)",
    }
    if not matching["labels_identical_to_arcefn_test_order"]:
        out = {"meta": {"status": "STOPPED: ParT and ArcEFN events cannot be matched"},
               "matching": matching}
        write_json(EXP / "frozen_part_ordering.json", out)
        return out

    pred = cos.argmax(1)
    dist = np.arccos(np.clip(cos[np.arange(len(pred)), pred], -1.0, 1.0))
    margin = cos[:, 1] - cos[:, 0]
    bins = equal_freq_bins(dist, 10)

    def metrics(mask):
        if mask.sum() < 100:
            return None
        b = equal_freq_bins(dist[mask], 10)
        return {
            "n": int(mask.sum()),
            "bin_vs_mass": spearman(b, mass[mask]),
            "bin_vs_tau32": spearman(b, tau[mask]),
            "distance_vs_mass": spearman(dist[mask], mass[mask]),
            "distance_vs_tau32": spearman(dist[mask], tau[mask]),
            "margin_vs_mass": spearman(margin[mask], mass[mask]),
            "margin_vs_tau32": spearman(margin[mask], tau[mask]),
        }

    bin_rows = []
    for b in range(10):
        m = bins == b
        bin_rows.append({
            "bin": b,
            "n": int(m.sum()),
            "dist_mean": float(dist[m].mean()),
            "mass_mean": float(mass[m].mean()),
            "tau32_mean": float(tau[m].mean()),
            "pred_top_frac": float((pred[m] == 1).mean()),
            "true_top_frac": float((labels[m] == 1).mean()),
        })

    out = {
        "meta": {
            "description": "Ordering metrics for the frozen-ParT post-hoc ArcFace head",
            "artifact_input": PART_NPZ.name,
            "feature_input": "experiments/robustness_s16_m05/prototype_distance_evolution.npz",
            "prototype_distance": "arccos(cos to the ParT-predicted prototype), 10 equal-frequency bins",
            "matching": matching,
        },
        "overall": {
            "bin_vs_mass": spearman(bins, mass),
            "bin_vs_tau32": spearman(bins, tau),
            "distance_vs_mass": spearman(dist, mass),
            "distance_vs_tau32": spearman(dist, tau),
            "margin_vs_mass": spearman(margin, mass),
            "margin_vs_tau32": spearman(margin, tau),
        },
        "by_predicted_class": {
            "QCD": metrics(pred == 0),
            "Top": metrics(pred == 1),
        },
        "by_true_label": {
            "QCD": metrics(labels == 0),
            "Top": metrics(labels == 1),
        },
        "reference_arcefn": {
            "overall": {
                "bin_vs_mass": spearman(pde["bin_idx"].astype(int), mass),
                "bin_vs_tau32": spearman(pde["bin_idx"].astype(int), tau),
            },
            "by_predicted_class": {
                "QCD": {
                    "bin_vs_mass": spearman(pde["bin_idx"][pde["preds"] == 0].astype(int),
                                            mass[pde["preds"] == 0]),
                    "bin_vs_tau32": spearman(pde["bin_idx"][pde["preds"] == 0].astype(int),
                                             tau[pde["preds"] == 0]),
                },
                "Top": {
                    "bin_vs_mass": spearman(pde["bin_idx"][pde["preds"] == 1].astype(int),
                                            mass[pde["preds"] == 1]),
                    "bin_vs_tau32": spearman(pde["bin_idx"][pde["preds"] == 1].astype(int),
                                             tau[pde["preds"] == 1]),
                },
            },
        },
        "bins": bin_rows,
    }
    write_json(EXP / "frozen_part_ordering.json", out)
    return out


TASKS = {
    "bootstrap": task_bootstrap,
    "mass_matched": task_mass_matched,
    "quadrant_scan": task_quadrant_scan,
    "valley": task_valley,
    "frozen_part": task_frozen_part,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[*TASKS, "all"], default="all")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    t0 = time.time()
    chosen = TASKS if args.task == "all" else {args.task: TASKS[args.task]}
    for name, fn in chosen.items():
        print(f"\n=== {name} ===", flush=True)
        fn()
    print(f"\nall done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
