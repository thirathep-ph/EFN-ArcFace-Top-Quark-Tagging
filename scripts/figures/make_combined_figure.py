"""Build the combined POC paper figure (five panels) directly from data.

Re-plots every panel from the underlying numbers instead of embedding the
rasterized panel PNGs produced by ``scripts/analysis/poc_injection_scan.py``
and ``scripts/analysis/poc_mass_decoupled_accuracy.py``:

  top row    Calibration, Accuracy vs signal fraction, Margin vs signal
             fraction  <- experiments/poc_injection_scan_results.json
  bottom row Accuracy per mass bin (+ N-events strip), AUC per mass bin
             <- per-event margins/labels/jet-mass of the same 50k sample
             (cached in experiments/poc_mass_per_event_50k.npz), cross-checked
             against experiments/poc_mass_decoupled_results.json and
             experiments/mass_window_null.json

Printed at \\textwidth (6.5 in); the canvas is authored at 8.66 in = 6.5*4/3,
so the native 11/12/13.5 pt fonts print at 8.25/9.0/10.1 pt exactly
(figure_style universal contract).

Run:  .\\.venv\\Scripts\\python.exe scripts\\figures\\make_combined_figure.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import Collection
from matplotlib.gridspec import GridSpec
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from matplotlib.spines import Spine
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arcefn.utils.figure_style import COLORS, apply_style, fig_size  # noqa: E402

EXPERIMENTS = ROOT / "experiments"
PAPER_FIG = ROOT.parent / "ArcEFN-paper" / "paper" / "figures"
EVENT_CACHE = EXPERIMENTS / "poc_mass_per_event_50k.npz"

PRINTED_W_IN = 6.5
ASPECT = 1.5                      # wider than tall
DPI = 400                         # >= 2746x2072 px at 8.66x5.78 in
MASS_BINS = np.arange(0, 400, 20)  # same bins as the panel script
MIN_COUNT = 50

# In-panel reference values kept identical to the panel scripts.
OVERALL_ACC_50_50 = 0.9184
OVERALL_AUC = 0.974

# Native point sizes; at 6.5/8.667 print scale: 7.65 / 8.25 / 8.85 pt effective.
NATIVE_TICK = 10.2
NATIVE_LABEL = 11.0
NATIVE_TITLE = 11.8


# --------------------------------------------------------------------------
# Per-event arrays for the mass-decoupled panels
# --------------------------------------------------------------------------
def _build_event_cache(path: Path) -> None:
    """One deterministic pass of the 50k test sample through the checkpoint.

    Same data, model, batching and preprocessing as
    scripts/analysis/poc_mass_decoupled_accuracy.py; cached so the figure
    rebuilds without rerunning inference.
    """
    import torch
    from torch.utils.data import DataLoader

    from arcefn.data.loader import JetTaggingDataset, load_awkward
    from arcefn.models.efn_arcface import TopTaggingModel
    from arcefn.utils.device import get_device
    from arcefn.utils.paths import DATA_DIR
    from arcefn.utils.physics import load_cached_features

    device, _ = get_device()
    model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128).to(device)
    ckpt = EXPERIMENTS / "robustness_s16_m05" / "checkpoint.pt"
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.eval()

    events, labels, weights = load_awkward(DATA_DIR / "test.h5", max_events=50000, lazy=False)
    loader = DataLoader(JetTaggingDataset(events, labels, weights),
                        batch_size=512, shuffle=False, num_workers=0)
    margins, ys = [], []
    with torch.no_grad():
        for x, y, _, mask, _ in loader:
            _, sim, _ = model(x.to(device), mask=mask.to(device))
            margins.append((sim[:, 1] - sim[:, 0]).cpu().numpy())
            ys.append(y.numpy())
    mass = load_cached_features(events)[:, 0]
    np.savez_compressed(path, margins=np.concatenate(margins),
                        labels=np.concatenate(ys).astype(np.int8), mass=mass)
    print(f"cached per-event arrays: {path}")


def _event_arrays():
    if not EVENT_CACHE.exists():
        _build_event_cache(EVENT_CACHE)
    z = np.load(EVENT_CACHE)
    return z["margins"], z["labels"].astype(int), z["mass"]


def _bin_metrics(margins, labels, mass):
    """Per-20-GeV-bin metrics, identical formulas to the panel script."""
    centers = 0.5 * (MASS_BINS[:-1] + MASS_BINS[1:])
    rows = []
    for lo, hi in zip(MASS_BINS[:-1], MASS_BINS[1:]):
        sel = (mass >= lo) & (mass < hi)
        n = int(sel.sum())
        if n < MIN_COUNT:
            rows.append((0.5 * (lo + hi), n, 0.0, 0.0, 0.0, 0.0))
            continue
        y, s, mm = labels[sel], margins[sel], mass[sel]
        n_pos = int((y == 1).sum())
        n_neg = n - n_pos
        acc = float(((s > 0) == y).mean())
        auc = float((s[y == 1][:, None] > s[y == 0][None, :]).mean()) if n_pos and n_neg else 0.5
        mass_auc = float((mm[y == 1][:, None] > mm[y == 0][None, :]).mean()) if n_pos and n_neg else 0.5
        rows.append((0.5 * (lo + hi), n, acc, auc, mass_auc, max(n_pos, n_neg) / n))
    return centers, np.array(rows)


def _check(name: str, got: float, expected: float, tol: float = 1e-9) -> None:
    if not np.isclose(got, expected, rtol=0, atol=tol):
        raise SystemExit(f"DATA MISMATCH {name}: recomputed {got!r} != artifact {expected!r}")
    print(f"  OK {name:<34} {got:.10f}")


def _cross_check(centers, rows, margins, labels, mass) -> None:
    """Prove the re-plotted numbers are the shipped ones (no refit/resample)."""
    print("data cross-checks (recomputed vs artifacts):")
    shipped = json.loads((EXPERIMENTS / "poc_mass_decoupled_results.json").read_text())
    for (center, n, acc, auc, _, _), entry in zip(rows, shipped["per_bin_20gev"]):
        if entry["n"] < MIN_COUNT:
            continue
        _check(f"bin {entry['lo']:.0f}-{entry['hi']:.0f} n", n, entry["n"], 0)
        _check(f"bin {entry['lo']:.0f}-{entry['hi']:.0f} acc", acc, entry["acc"])
        _check(f"bin {entry['lo']:.0f}-{entry['hi']:.0f} auc", auc, entry["auc"])

    from sklearn.metrics import roc_auc_score

    null = json.loads((EXPERIMENTS / "mass_window_null.json").read_text())
    _check("50k sample size", len(mass), null["n_events"], 0)
    for w in null["windows"]:
        sel = (mass >= w["lo"]) & (mass < w["hi"])
        y, s, mm = labels[sel], margins[sel], mass[sel]
        n_pos = int((y == 1).sum())
        _check(f"window [{w['lo']:.0f},{w['hi']:.0f}) n", int(sel.sum()), w["n"], 0)
        _check(f"window [{w['lo']:.0f},{w['hi']:.0f}) majority",
               max(n_pos, len(y) - n_pos) / len(y), w["majority_acc"])
        _check(f"window [{w['lo']:.0f},{w['hi']:.0f}) model acc",
               float(((s > 0) == y).mean()), w["model_acc"])
        _check(f"window [{w['lo']:.0f},{w['hi']:.0f}) model auc",
               roc_auc_score(y, s), w["model_auc"])
        _check(f"window [{w['lo']:.0f},{w['hi']:.0f}) mass auc",
               roc_auc_score(y, mm), w["mass_only_auc"])


# --------------------------------------------------------------------------
# Overlap check (numeric, on the real rendered figure)
# --------------------------------------------------------------------------
def _seg_rect(p0, p1, bb) -> bool:
    """Exact segment / axis-aligned rectangle intersection (Liang-Barsky)."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - bb.x0), (dx, bb.x1 - x0), (-dy, y0 - bb.y0), (dy, bb.y1 - y0)):
        if p == 0:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return True


def _data_artists(ax):
    for artist in ax.get_children():
        if not artist.get_visible() or isinstance(artist, (Spine, Legend)):
            continue
        if artist is ax.patch:
            continue
        if isinstance(artist, (Line2D, Collection, Patch)):
            yield artist


def _artist_hits(artist, bb, renderer) -> bool:
    if isinstance(artist, Line2D):
        pts = artist.get_transform().transform(artist.get_xydata())
        if len(pts) == 1:
            return bb.contains(pts[0][0], pts[0][1])
        return any(_seg_rect(p0, p1, bb) for p0, p1 in zip(pts[:-1], pts[1:]))
    if isinstance(artist, Collection):
        corners = np.array([[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x0, bb.y1], [bb.x1, bb.y1]])
        for path in artist.get_paths():
            if not len(path.vertices):
                continue
            verts = artist.get_transform().transform(path.vertices)
            if ((verts[:, 0] >= bb.x0) & (verts[:, 0] <= bb.x1)
                    & (verts[:, 1] >= bb.y0) & (verts[:, 1] <= bb.y1)).any():
                return True
            if any(_seg_rect(p0, p1, bb) for p0, p1 in zip(verts[:-1], verts[1:])):
                return True
            if MplPath(verts).contains_points(corners).any():
                return True
        return False
    return artist.get_window_extent(renderer).overlaps(bb)


def _overlap_report(fig, axes, names, tolerance_px=1.0) -> list[str]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems = []

    def _intersect(bb_a, bb_b):
        inter = mpl.transforms.Bbox.intersection(bb_a, bb_b)
        if inter is None or inter.width <= tolerance_px or inter.height <= tolerance_px:
            return None
        return inter

    def _axes_hits(bb, owner, kind, what):
        for ax in axes:
            if ax is owner:
                continue
            inter = _intersect(bb, ax.get_window_extent(renderer))
            if inter is not None:
                problems.append(f"{kind}: {what} enters axes [{names[ax]}] "
                                f"({inter.width:.1f}x{inter.height:.1f} px)")

    texts = []
    for ax in axes:
        tag = names[ax]
        items = [(ax.xaxis.label, "xlabel"), (ax.yaxis.label, "ylabel")]
        items += [(t, "text") for t in ax.texts]
        for loc, tick in zip(ax.get_xticks(), ax.xaxis.get_major_ticks()):
            if ax.get_xlim()[0] <= loc <= ax.get_xlim()[1]:
                items.append((tick.label1, "xtick"))
        for loc, tick in zip(ax.get_yticks(), ax.yaxis.get_major_ticks()):
            if ax.get_ylim()[0] <= loc <= ax.get_ylim()[1]:
                items.append((tick.label2, "ytick"))
        leg = ax.get_legend()
        if leg is not None:
            items += [(t, "legend") for t in leg.get_texts()]
            items.append((leg.get_title(), "legend-title"))
        for t, kind in items:
            if t.get_visible() and t.get_text().strip():
                texts.append((t, t.get_window_extent(renderer), f"{tag}/{kind}", ax))
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            texts.append((t, t.get_window_extent(renderer), "figure", None))

    for i, (ti, bi, si, _) in enumerate(texts):
        for tj, bj, sj, _ in texts[i + 1:]:
            inter = _intersect(bi, bj)
            if inter is not None:
                problems.append(f"text-text: {ti.get_text()!r} [{si}] <-> "
                                f"{tj.get_text()!r} [{sj}] "
                                f"({inter.width:.1f}x{inter.height:.1f} px)")
    print(f"  text-text   : {len(problems)} overlaps among {len(texts)} text objects")

    n_before = len(problems)
    for t, bb, _src, owner in texts:
        _axes_hits(bb, owner, "text-axes", repr(t.get_text()))
    print(f"  text-axes   : {len(problems) - n_before} hits (every text vs every other axes)")

    n_before = len(problems)
    n_legends = 0
    for ax in axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        n_legends += 1
        bb = leg.get_window_extent(renderer)
        _axes_hits(bb, ax, "legend-axes", f"[{names[ax]}]")
        ax_bb = ax.get_window_extent(renderer)
        if bb.width > ax_bb.width + 0.5:
            problems.append(f"legend-too-wide: [{names[ax]}] {bb.width:.0f}px > axes "
                            f"{ax_bb.width:.0f}px")
        padded = bb.expanded(1.04, 1.04)  # marker-radius slack
        for artist in _data_artists(ax):
            if _artist_hits(artist, padded, renderer):
                label = artist.get_label() or type(artist).__name__
                problems.append(f"legend-data [{names[ax]}] covers {label!r}")
    print(f"  legend-data : {len(problems) - n_before} hits ({n_legends} legends: box vs "
          f"other axes, width, data)")

    n_before = len(problems)
    for ax in axes:
        for t in ax.texts:
            if not (t.get_visible() and t.get_text().strip()):
                continue
            bb = t.get_window_extent(renderer)
            for artist in _data_artists(ax):
                if _artist_hits(artist, bb, renderer):
                    problems.append(f"label-data: {t.get_text()!r} covers "
                                    f"{(artist.get_label() or type(artist).__name__)!r}")
    print(f"  label-data  : {len(problems) - n_before} overlaps")

    n_before = len(problems)
    fig_bb = fig.bbox
    for t, bb, src, _ in texts:
        if (bb.x0 < fig_bb.x0 - 0.5 or bb.y0 < fig_bb.y0 - 0.5
                or bb.x1 > fig_bb.x1 + 0.5 or bb.y1 > fig_bb.y1 + 0.5):
            problems.append(f"clipped: {t.get_text()!r} [{src}] {bb} outside canvas")
    print(f"  clipping    : {len(problems) - n_before} clipped")
    return problems


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def _legend(ax, title, ncol=1, **kwargs):
    """Header block above the axes: panel title + entries, outside the data."""
    kw = dict(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=ncol,
              fontsize=NATIVE_TICK, title=title, title_fontsize=NATIVE_TITLE,
              frameon=False, borderpad=0.0, borderaxespad=0.1,
              labelspacing=0.25, handlelength=1.2, handletextpad=0.4,
              columnspacing=0.6)
    kw.update(kwargs)
    return ax.legend(**kw)


def main() -> int:
    apply_style()
    # Small, crisp print text: at 6.5/8.667 scale this gives ~7.7 pt ticks and
    # legends, ~8.3 pt labels, ~8.9 pt titles.
    mpl.rcParams.update({"legend.fontsize": NATIVE_TICK, "axes.titlepad": 14,
                         "axes.labelsize": NATIVE_LABEL, "axes.titlesize": NATIVE_TITLE,
                         "xtick.labelsize": NATIVE_TICK, "ytick.labelsize": NATIVE_TICK,
                         "lines.linewidth": 1.0, "lines.markersize": 3,
                         "savefig.bbox": "standard"})

    width, height = fig_size(PRINTED_W_IN, aspect=1 / ASPECT)
    fig = plt.figure(figsize=(width, height))
    gs = GridSpec(2, 6, figure=fig, left=0.075, right=0.98, top=0.90,
                  bottom=0.105, wspace=0.95, hspace=0.68, height_ratios=[1, 1.15])
    ax_cal = fig.add_subplot(gs[0, 0:2])
    ax_acc = fig.add_subplot(gs[0, 2:4])
    ax_mrg = fig.add_subplot(gs[0, 4:6])
    sub = gs[1, 0:4].subgridspec(2, 1, height_ratios=[3.5, 1], hspace=0.2)
    ax_bin = fig.add_subplot(sub[0])
    ax_cnt = fig.add_subplot(sub[1], sharex=ax_bin)
    ax_auc = fig.add_subplot(gs[1, 4:6])
    axes = [ax_cal, ax_acc, ax_mrg, ax_bin, ax_cnt, ax_auc]
    names = {ax_cal: "calibration", ax_acc: "accuracy-frac", ax_mrg: "margin",
             ax_bin: "accuracy-mass", ax_cnt: "counts", ax_auc: "auc-mass"}

    # ---- top row: injection scan -----------------------------------------
    inj = json.loads((EXPERIMENTS / "poc_injection_scan_results.json").read_text())
    tsf = np.array([r["true_signal_frac"] for r in inj])
    psf = np.array([r["pred_signal_frac"] for r in inj])
    acc_f = np.array([r["accuracy"] for r in inj])
    m_top = np.array([r["margin_mean_top"] for r in inj])
    m_qcd = np.array([r["margin_mean_qcd"] for r in inj])

    ax_cal.plot(tsf, psf, "o-", color=COLORS["qcd"], ms=3, label="Predicted")
    ax_cal.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Ideal")
    ax_cal.set(xlabel="True Signal Fraction", ylabel="Predicted Signal Fraction",
               xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax_cal.set_aspect("equal")
    _legend(ax_cal, "Calibration Curve", ncol=2)

    ax_acc.plot(tsf, acc_f, "s-", color=COLORS["top"], ms=3)
    ax_acc.axhline(OVERALL_ACC_50_50, color="gray", ls=":", alpha=0.7,
                   label="Full test set (50:50)")
    ax_acc.set(xlabel="True Signal Fraction", ylabel="Accuracy", ylim=(0.888, 0.947))
    _legend(ax_acc, "Accuracy vs Signal Fraction")

    ax_mrg.plot(tsf, m_top, "^-", color=COLORS["top"], ms=3, label="Top")
    ax_mrg.plot(tsf, m_qcd, "s-", color=COLORS["qcd"], ms=3, label="QCD")
    ax_mrg.axhline(0, color="gray", ls="--", alpha=0.5)
    ax_mrg.set(xlabel="True Signal Fraction", ylabel="Mean Margin", ylim=(-0.62, 0.55))
    _legend(ax_mrg, "Margin vs Signal Fraction", ncol=2)

    # ---- bottom row: mass-decoupled --------------------------------------
    margins, labels, mass = _event_arrays()
    centers, rows = _bin_metrics(margins, labels, mass)
    _cross_check(centers, rows, margins, labels, mass)
    keep = rows[:, 1] >= MIN_COUNT
    x = centers[keep]
    acc_b = rows[keep, 2]
    auc_b = rows[keep, 3]
    mass_auc_b = rows[keep, 4]
    majority_b = rows[keep, 5]
    counts = rows[keep, 1]

    ax_bin.plot(x, acc_b, "o-", ms=3, color=COLORS["qcd"], label="Model")
    ax_bin.plot(x, majority_b, "^--", ms=2.8, alpha=0.8, color=COLORS["green"],
                label="Mass-only null")
    ax_bin.axhline(OVERALL_ACC_50_50, color="gray", ls="--", alpha=0.6,
                   label="Overall 91.84%")
    ax_bin.fill_between(x, majority_b, acc_b, alpha=0.1, color=COLORS["qcd"],
                        label="Beyond mass")
    ax_bin.set(xlabel="", ylabel="Accuracy", xlim=(0, 300), ylim=(0.55, 1.03))
    ax_bin.tick_params(labelbottom=False)
    _legend(ax_bin, "Accuracy per Mass Bin", ncol=4)

    ax_cnt.bar(x, counts, width=18, color="0.55", alpha=0.5, lw=0)
    ax_cnt.set(xlabel="Jet Mass [GeV]", ylim=(0, counts.max() * 1.25))
    ax_cnt.set_yticks([0, 10000])
    ax_cnt.xaxis.set_major_locator(MultipleLocator(50))
    ax_cnt.grid(False)
    ax_cnt.text(0.98, 0.85, "N events", color="0.4", transform=ax_cnt.transAxes,
                ha="right", va="top")

    ax_auc.plot(x, auc_b, "s-", ms=3, color=COLORS["top"], label="Model")
    ax_auc.plot(x, mass_auc_b, "^--", ms=2.8, alpha=0.8, color=COLORS["green"],
                label="Mass-only")
    ax_auc.axhline(OVERALL_AUC, color="gray", ls="--", alpha=0.6,
                   label=f"Overall {OVERALL_AUC:.3f}")
    ax_auc.set(xlabel="Jet Mass [GeV]", ylabel="AUC", xlim=(0, 300), ylim=(0.40, 1.0))
    ax_auc.xaxis.set_major_locator(MultipleLocator(50))
    _legend(ax_auc, "AUC per Mass Bin", ncol=2)

    # group labels (a)/(b) as in the caption, in the left margin
    for ax, tag in ((ax_cal, "(a)"), (ax_bin, "(b)")):
        pos = ax.get_position()
        fig.text(0.012, pos.y1 + 0.03, tag, fontweight="bold", fontsize=NATIVE_TITLE,
                 va="bottom", ha="left")

    problems = _overlap_report(fig, axes, names)
    if problems:
        for p in problems:
            print("  FAIL", p)
        return 1

    out_code = EXPERIMENTS / "poc_combined.png"
    out_paper = PAPER_FIG / "poc_combined.png"
    fig.savefig(out_code, dpi=DPI)
    plt.close(fig)
    out_paper.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_code, out_paper)

    from PIL import Image
    px = Image.open(out_code).size
    content_in = px[0] / DPI
    scale = PRINTED_W_IN / content_in
    print(f"size {px[0]}x{px[1]} px @ {DPI} dpi "
          f"({px[0] / DPI:.3f}x{px[1] / DPI:.3f} in)")
    print(f"effective at {PRINTED_W_IN} in: ticks/legend {NATIVE_TICK * scale:.2f} pt, "
          f"labels {NATIVE_LABEL * scale:.2f} pt, titles {NATIVE_TITLE * scale:.2f} pt")
    for out in (out_code, out_paper):
        print(f"{hashlib.md5(out.read_bytes()).hexdigest()}  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
