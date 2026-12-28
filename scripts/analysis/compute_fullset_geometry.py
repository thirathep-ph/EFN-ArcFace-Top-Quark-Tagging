"""Overnight full-test-set recomputation of the prefix-50k geometry analyses.

Runs sequentially, each job isolated (failure logged, next job proceeds):
  J1 dim3way      : TwoNN/PR/PCA-cum2 for ArcFace/CosLinear/Linear (seed 42), full 404k
  J2 dim_seed_sweep: CosLinear/Linear seeds 123/7 + ArcFace s22 seeds (if ckpts exist)
  J3 multi_seed   : ArcFace s16 canonical + seeds 123/7 (+404/67 if present): gamma/cum2/PR/TwoNN/off-plane/acc
  J4 margin_grid  : 9 legacy (s,m) checkpoints: cum2/off-plane/gamma/TwoNN/acc-prototype
  J5 mass_window  : mass-window null baselines on full set (cached margins + Mass)
Outputs -> experiments/fullset_geometry/<job>.json ; comparison -> experiments/fullset_geometry/SUMMARY.md
Nothing in the repos is overwritten by this script.
"""
import json, time, traceback
from pathlib import Path

import numpy as np

import arcefn  # noqa: F401  must precede pandas/pyarrow-dependent imports
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from arcefn.data.loader import JetTaggingDataset, load_awkward
from arcefn.utils.device import get_device
from arcefn.utils.model_loading import load_model_from_dir
from arcefn.utils.paths import DATA_DIR, EXPERIMENTS

CODE = Path(r"D:\research\ArcEFN")
LEGACY = Path(r"D:\research\jet_tagging\experiments")
STAGE = CODE / "experiments" / "fullset_geometry"
STAGE.mkdir(parents=True, exist_ok=True)
SUMMARY = []

device, backend = get_device()
print(f"device={device} backend={backend}", flush=True)
EVENTS = LABELS = WEIGHTS = None


def log(*a):
    print(*a, flush=True)


def load_full():
    global EVENTS, LABELS, WEIGHTS
    if EVENTS is None:
        t0 = time.time()
        EVENTS, LABELS, WEIGHTS = load_awkward(str(DATA_DIR / "test.h5"), lazy=False)
        LABELS = np.asarray(LABELS)
        log(f"loaded full test set {len(LABELS)} events in {time.time()-t0:.0f}s")
    return EVENTS, LABELS, WEIGHTS


def embed_model(model_dir: Path):
    """Full-test normalized embeddings + epochs preds via repo loader."""
    events, labels, weights = load_full()
    model = load_model_from_dir(str(model_dir), device)
    model.eval()
    ds = JetTaggingDataset(events, labels, weights)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    embs, preds = [], []
    with torch.no_grad():
        for x, _y, _w, mask, _i in dl:
            out = model(x.to(device), mask=mask.to(device))
            e = torch.nn.functional.normalize(out[-1], dim=1)
            embs.append(e.cpu().numpy())
            preds.append(out[0].argmax(1).cpu().numpy())
    del model
    return np.concatenate(embs).astype(np.float64), np.concatenate(preds)


def centers_from_dir(model_dir: Path):
    ckpt = Path(model_dir) / "checkpoint.pt"
    try:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
        for k, v in sd.items():
            if k.endswith("class_centers"):
                W = v.detach().cpu().float().numpy()
                return W / np.linalg.norm(W, axis=1, keepdims=True)
    except Exception as e:
        log(f"  cpu centers load failed ({e!r}); via model")
    model = load_model_from_dir(str(model_dir), device)
    sd = model.state_dict()
    for k, v in sd.items():
        if k.endswith("class_centers"):
            W = v.detach().cpu().float().numpy()
            del model
            return W / np.linalg.norm(W, axis=1, keepdims=True)
    del model
    raise KeyError(f"class_centers not found in {model_dir}")


def pca_stats(E):
    Ec = E - E.mean(0)
    cov = Ec.T @ Ec / len(Ec)
    ev = np.linalg.eigvalsh(cov)[::-1]
    ev = np.clip(ev, 0, None)
    frac = ev / ev.sum()
    pr = float(ev.sum() ** 2 / np.sum(ev ** 2))
    return frac, pr


def twonn_cos(E, filtered=False, tag=""):
    """TwoNN removed by author decision (2026-12-29): estimator dropped from paper."""
    return None


def canonical_E():
    z = np.load(EXPERIMENTS / "robustness_s16_m05" / "embeddings.npz")
    E = z["embeddings"].astype(np.float64)
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    return E, np.asarray(z["labels"])


def save(name, obj):
    p = STAGE / name
    p.write_text(json.dumps(obj, indent=2))
    log(f"saved {p}")
    return p


def compare_summary(lines):
    (STAGE / "SUMMARY.md").write_text("# Overnight full-set recomputation\n\n" + "\n".join(lines) + "\n")


# ---------------- J1 dim 3-way ----------------
def job_dim3way():
    out = {"protocol": "full 404,000-event test set (no subsample); unit-normalized embeddings; "
                       "PCA covariance spectrum. "
                       "Recomputed 2026-12-29 overnight batch to replace first-50k prefix.",
           "models": {}}
    E, _ = canonical_E()
    frac, pr = pca_stats(E)
    out["models"]["ArcFace"] = {"twonn": twonn_cos(E, tag="ArcFace42"), "pr": pr,
                                "pca_top6": [float(v) for v in frac[:6]],
                                "pca_cum2": float(frac[:2].sum()), "n": int(len(E))}
    log("ArcFace", out["models"]["ArcFace"])
    del E
    for name, d in [("CosLinear", "baselines_coslinear_seed_42"), ("Linear", "baselines_linear_seed_42")]:
        E, _p = embed_model(CODE / "experiments" / d)
        frac, pr = pca_stats(E)
        out["models"][name] = {"twonn": twonn_cos(E, tag=name), "pr": pr,
                               "pca_top6": [float(v) for v in frac[:6]],
                               "pca_cum2": float(frac[:2].sum()), "n": int(len(E))}
        log(name, out["models"][name])
        del E, _p
    save("dim_3way_full.json", out)
    old = json.load(open(CODE / "experiments" / "dim_3way_50k.json"))
    lines = [f"- J1 dim3way: ArcFace cum2 old {old['ArcFace']['pca_cum2']} -> new {out['models']['ArcFace']['pca_cum2']:.6f}; "
             f"PR old {old['ArcFace']['pr']} -> new {out['models']['ArcFace']['pr']:.4f}"]
    for nm in ("CosLinear", "Linear"):
        lines.append(f"  {nm}: cum2 {old[nm]['pca_cum2']} -> {out['models'][nm]['pca_cum2']:.4f}; "
                     f"PR {old[nm]['pr']} -> {out['models'][nm]['pr']:.4f}")
    return lines, out


# ---------------- J2 dim seed sweep ----------------
def job_dim_sweep(j1):
    res = {}
    for seed in (42, 123, 7):
        for name, base in [("CosLinear", f"baselines_coslinear_seed_{seed}"),
                           ("Linear", f"baselines_linear_seed_{seed}")]:
            key = f"{name}_{seed}"
            if seed == 42 and j1:
                res[key] = j1["models"][name]
                continue
            E, _p = embed_model(CODE / "experiments" / base)
            frac, pr = pca_stats(E)
            res[key] = {"twonn": twonn_cos(E, tag=key), "pr": pr,
                        "pca_top6": [float(v) for v in frac[:6]],
                        "pca_cum2": float(frac[:2].sum()), "n": int(len(E))}
            log(key, res[key]); del E, _p
    for seed in (42, 123, 7):
        base = LEGACY / ("robustness_s22_m05" if seed == 42 else f"robustness_s22_m05_seed_{seed}")
        if not (base / "checkpoint.pt").exists():
            log(f"skip ArcFace_s22_{seed}: no checkpoint at {base}")
            continue
        key = f"ArcFace_s22_{seed}"
        E, _p = embed_model(base)
        frac, pr = pca_stats(E)
        res[key] = {"twonn": twonn_cos(E, tag=key), "pr": pr,
                    "pca_top6": [float(v) for v in frac[:6]],
                    "pca_cum2": float(frac[:2].sum()), "n": int(len(E))}
        log(key, res[key]); del E, _p
    save("dim_seed_sweep_full.json", {"protocol": "full 404k test set; same protocol as J1", "sweep": res})
    lines = [f"- J2 dim_seed_sweep: {len(res)} model-seeds computed"]
    try:
        old = json.load(open(CODE / "experiments" / "dim_seed_sweep.json"))
        for k in sorted(set(old) & set(res)):
            lines.append(f"  {k}: cum2 {old[k]['pca_cum2']} -> {res[k]['pca_cum2']:.4f}; PR {old[k]['pr']} -> {res[k]['pr']:.4f}")
    except Exception as e:
        lines.append(f"  (old sweep compare failed: {e!r})")
    return lines, res


# ---------------- J3 multi-seed geometry ----------------
def job_multi_seed():
    ckpts = [("canonical_robustness_s16_m05", CODE / "experiments/robustness_s16_m05"),
             ("arcface_seed_123", CODE / "experiments/arcface_seed_123"),
             ("arcface_seed_7", CODE / "experiments/arcface_seed_7"),
             ("arcface_seed_404", CODE / "experiments/arcface_seed_404"),
             ("arcface_seed_67", CODE / "experiments/arcface_seed_67")]
    _ev, labels, _w = load_full()
    results = {}
    for name, mdir in ckpts:
        if not (Path(mdir) / "checkpoint.pt").exists():
            log(f"skip {name}: no checkpoint"); continue
        E, _p = embed_model(Path(mdir))
        W = centers_from_dir(Path(mdir))
        gamma = float(np.degrees(np.arccos(np.clip(W[0] @ W[1], -1, 1))))
        acc = float(((E @ W.T).argmax(1) == labels).mean())
        frac, pr = pca_stats(E)
        e1 = W[0]
        e2 = W[1] - (W[1] @ e1) * e1
        e2 = e2 / np.linalg.norm(e2)
        off = np.linalg.norm(E - np.outer(E @ e1, e1) - np.outer(E @ e2, e2), axis=1)
        results[name] = {"accuracy_full_prototype": acc, "gamma_deg": gamma,
                         "pca_cum2": float(frac[:2].sum()), "pc1_frac": float(frac[0]),
                         "pc2_frac": float(frac[1]), "residual_frac_beyond2": float(frac[2:].sum()),
                         "participation_ratio": pr, "twonn_cosine": twonn_cos(E, tag=name),
                         "off_plane_mean": float(off.mean()), "off_plane_max": float(off.max()),
                         "n": int(len(E))}
        log(name, results[name]); del E, _p
    save("multi_seed_geometry_full.json",
         {"protocol": "full 404k test set; accuracy by nearest prototype (centers from checkpoint); "
                      "geometry as compute_multi_seed_geometry.py. Replaces first-50k prefix.",
          "device": str(device), "backend": backend, "checkpoints": results})
    lines = [f"- J3 multi_seed: {len(results)} checkpoints"]
    try:
        old = json.load(open(CODE / "experiments/robustness_s16_m05/multi_seed_geometry.json"))["checkpoints"]
        for k in sorted(set(old) & set(results)):
            lines.append(f"  {k}: gamma {old[k]['gamma_deg']} -> {results[k]['gamma_deg']:.4f}; "
                         f"cum2 {old[k]['pca_cum2']} -> {results[k]['pca_cum2']:.6f}; "
                         f"acc50k {old[k]['accuracy_50k']} -> accFullProto {results[k]['accuracy_full_prototype']:.6f}")
    except Exception as e:
        lines.append(f"  (old compare failed: {e!r})")
    return lines, results


# ---------------- J4 margin grid ----------------
def job_margin_grid():
    _ev, labels, _w = load_full()
    results = {}
    for s in (8, 16, 32):
        for m in (0.0, 0.3, 0.5):
            d = LEGACY / f"robustness_s{s}_m{round(m*10):02d}"
            if not (d / "checkpoint.pt").exists():
                log(f"skip s{s}_m{m}: no checkpoint at {d}"); continue
            E, _p = embed_model(d)
            W = centers_from_dir(d)
            acc = float(((E @ W.T).argmax(1) == labels).mean())
            gamma = float(np.degrees(np.arccos(np.clip(W[0] @ W[1], -1, 1))))
            frac, pr = pca_stats(E)
            e1 = W[0]
            e2 = W[1] - (W[1] @ e1) * e1
            e2 = e2 / np.linalg.norm(e2)
            off = np.linalg.norm(E - np.outer(E @ e1, e1) - np.outer(E @ e2, e2), axis=1)
            key = f"s{s}_m{m:.2f}"
            results[key] = {"accuracy_prototype_full": acc, "gamma_deg": gamma,
                            "pca_cum2": float(frac[:2].sum()), "pc1_frac": float(frac[0]),
                            "pc2_frac": float(frac[1]), "residual_frac_beyond2": float(frac[2:].sum()),
                            "participation_ratio": pr, "twonn_cosine": twonn_cos(E, filtered=True, tag=key),
                            "off_plane_mean": float(off.mean()), "off_plane_max": float(off.max()),
                            "n": int(len(E))}
            log(key, results[key]); del E, _p
    save("margin_scale_geometry_full.json",
         {"protocol": "full 404k test events; embeddings out[-1] L2-normalised; accuracy by nearest "
                      "checkpoint class center. "
                      "Replaces first-50k prefix.", "checkpoints": results})
    lines = [f"- J4 margin_grid: {len(results)} checkpoints"]
    try:
        old = json.load(open(CODE / "experiments/robustness_s16_m05/margin_scale_geometry.json"))["checkpoints"]
        for k in sorted(set(old) & set(results), key=lambda x: (int(x[1:].split('_')[0]), float(x.split('_m')[1]))):
            lines.append(f"  {k}: cum2 {old[k]['pca_cum2']:.6f} -> {results[k]['pca_cum2']:.6f}; "
                         f"acc50k {old[k]['accuracy_50k_prototype']:.6f} -> accFull {results[k]['accuracy_prototype_full']:.6f}; "
                         f"gamma {old[k]['gamma_deg']:.4f} -> {results[k]['gamma_deg']:.4f}")
    except Exception as e:
        lines.append(f"  (old compare failed: {e!r})")
    return lines, results


# ---------------- J5 mass windows ----------------
def job_mass_window():
    import pandas as pd
    E, _lab = canonical_E()
    W = centers_from_dir(CODE / "experiments/robustness_s16_m05")
    sim = E @ W.T
    margin = sim[:, 1] - sim[:, 0]
    df = pd.read_parquet(EXPERIMENTS / "robustness_s16_m05" / "test_features.parquet")
    mass = df["Mass"].to_numpy(float)
    y_all = df["label"].to_numpy(int)
    out = {"protocol": "full 404k test set; margin = cosTop-cosQCD from canonical embeddings; "
                       "Mass from canonical cached features. Replaces first-50k prefix.",
           "n_events": int(len(y_all)), "windows": []}
    for lo, hi in [(140, 170), (150, 200), (100, 200)]:
        inw = (mass >= lo) & (mass < hi)
        y, s_model, m_mass = y_all[inw], margin[inw], mass[inw]
        n, n_top = int(inw.sum()), int((y == 1).sum())
        prev = n_top / n
        mass_auc = float(roc_auc_score(y, m_mass))
        best = max(prev, 1 - prev)
        for thr in np.percentile(m_mass, np.linspace(0, 100, 1001)):
            best = max(best, float(((m_mass >= thr).astype(float) == y).mean()))
        model_auc = float(roc_auc_score(y, s_model))
        out["windows"].append({"lo": lo, "hi": hi, "n": n, "n_top": n_top, "prevalence": prev,
                               "majority_acc": max(prev, 1 - prev), "mass_only_auc": mass_auc,
                               "mass_only_best_acc": float(best), "model_auc": model_auc,
                               "model_acc": float(((s_model > 0).astype(float) == y).mean()),
                               "auc_gain_over_mass": model_auc - mass_auc})
        log(out["windows"][-1])
    save("mass_window_full.json", out)
    lines = [f"- J5 mass_window: n_events old -> {out['n_events']}"]
    try:
        old = json.load(open(CODE / "experiments/mass_window_null.json"))
        lines.append(f"  old n_events={old['n_events']}")
        for ow, nw in zip(old["windows"], out["windows"]):
            lines.append(f"  [{nw['lo']},{nw['hi']}): n {ow['n']}->{nw['n']} n_top {ow['n_top']}->{nw['n_top']} "
                         f"prev {ow['prevalence']:.4f}->{nw['prevalence']:.4f} modelAUC {ow['model_auc']:.4f}->{nw['model_auc']:.4f}")
    except Exception as e:
        lines.append(f"  (old compare failed: {e!r})")
    return lines, out


def run_job(name, fn, *args):
    t0 = time.time()
    try:
        lines, obj = fn(*args)
        SUMMARY.extend(lines)
        SUMMARY.append(f"  [{name} OK in {time.time()-t0:.0f}s]")
        return obj
    except Exception:
        SUMMARY.append(f"- {name} FAILED:\n```\n{traceback.format_exc()[-2500:]}\n```")
        log(f"JOB {name} FAILED\n{traceback.format_exc()}")
        return None
    finally:
        compare_summary(SUMMARY)


def main():
    SUMMARY.append(f"started {time.strftime('%Y-%m-%d %H:%M:%S')} device={device} backend={backend}")
    j1 = run_job("J1 dim3way", job_dim3way)
    run_job("J2 dim_seed_sweep", job_dim_sweep, j1)
    run_job("J3 multi_seed", job_multi_seed)
    run_job("J4 margin_grid", job_margin_grid)
    run_job("J5 mass_window", job_mass_window)
    SUMMARY.append(f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}")
    compare_summary(SUMMARY)
    log("ALL DONE")


if __name__ == "__main__":
    main()
