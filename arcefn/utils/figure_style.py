"""Shared Figure Composition Standards for Publication Figures
==========================================================
All paper figures should import and use these constants/functions
for visual consistency (font, color, legend, panel labels, grid).

UNIVERSAL FIGURE CONTRACT (the one rule for every paper figure)
---------------------------------------------------------------
Authored canvas width = printed width * AUTHOR_FACTOR (4/3), and the
native font sizes below are fixed.  Then EVERY figure prints its text at
the SAME physical size, whatever width the paper gives it:

    effective_pt = native_pt * printed_in / authored_in
                = native_pt * 3/4
    ->  ticks 6.6pt, labels 7.2pt, titles 8.1pt, suptitle 9.6pt bold

Hierarchy by level, in size AND weight (suptitle bold > panel title >
axis label > ticks/legend), following journal figure practice (e.g. the
Nature Research Figure Guide prints panel labels at 8pt bold against
5-7pt for other text at final size).  Smallest text (ticks/legend) prints
at 6.6pt, above that guide's 5pt legibility floor; reading speed falls
off below a critical print size (Legge & Bigelow 2011, J Vis 11(5):8),
so the scale is not reduced further.

So a figure printed at 0.48\\textwidth and one printed at 1.0\\textwidth
are typographically identical, and re-sizing a figure in LaTeX can
never make its text illegible.  Use fig_size() to get the canvas:

    fig, ax = plt.subplots(figsize=fig_size(PRINTED_W_IN, aspect))

The gate script scripts/paper_checks/check_figures.py enforces this
for every \\includegraphics in the paper (effective font in band, spec
entry present, printed width matching the registry).

Every figure generator MUST call apply_style() -- plots rendered without
it fall back to a different font and break the paper's single-font rule.
Display-only refonts never touch JSON.
"""
import matplotlib as mpl

# ── Fonts ─────────────────────────────────────────────────────────────────
# One sans family for the whole paper: Arial when installed, DejaVu Sans
# otherwise (matplotlib ships it, so the fallback is always deterministic).
FONT_FAMILY = "sans-serif"
FONT_SANS_SERIF = ["Arial", "DejaVu Sans"]
FONT_SIZE = 8.8
LABEL_SIZE = 9.6
TITLE_SIZE = 10.8
SUPTITLE_SIZE = 12.8
TICK_SIZE = 8.8
LEGEND_SIZE = 8.8
AUTHOR_FACTOR = 4.0 / 3.0

# ── Color Palette (CERN/HEP official) ──────────────────────────────────────
# CERN blue (#0053a6) for QCD/signal, CERN red (#c8171f) for Top/background.
# Background: white, Grid: light gray (#cccccc), Text: black.
# Follows CERN Graphics Guidelines and CMS/ATLAS plotting conventions.
COLORS = {
    "qcd":       "#0053a6",   # CERN blue (signal/QCD)
    "top":       "#c8171f",   # CERN red (background/Top)
    "qcd_dilute":  "#7aa6d9", # light CERN blue
    "top_dense":   "#e88a8f", # light CERN red
    # Okabe-Ito, colourblind safe -- categorical / status encoding
    "orange":    "#E69F00",
    "sky":       "#56B4E9",
    "green":     "#009E73",
    "yellow":    "#F0E442",
    "blue":      "#0072B2",
    "vermillion": "#D55E00",
    "purple":    "#CC79A7",
    "brown":     "#a65628",   # not Okabe-Ito; retained for legacy callers
    "gray":      "#cccccc",   # grid/axes gray
}
CLASS_COLORS = {"QCD": COLORS["qcd"], "Top": COLORS["top"]}
# TP/TN/FP/FN: Okabe-Ito, double-coded by marker in the status figures.
STATUS_COLORS = {
    "TP": COLORS["vermillion"],
    "TN": COLORS["blue"],
    "FP": COLORS["purple"],
    "FN": COLORS["green"],
}
SUBCLASS_COLORS = {
    "QCD dense":  COLORS["qcd"],
    "QCD dilute":  COLORS["qcd_dilute"],
    "Top dilute":  COLORS["top"],
    "Top dense":  COLORS["top_dense"],
}

# ── Line / Marker Defaults ───────────────────────────────────────────────
LINEWIDTH = 0.9
MARKERSIZE = 3
ALPHA = 0.7

# ── Legend ─────────────────────────────────────────────────────────────────
PAPER_FIGURES = {}

LEGEND_KWARGS = dict(
    frameon=True,
    fancybox=False,
    framealpha=0.95,
    edgecolor="0.45",
    facecolor="white",
    fontsize=LEGEND_SIZE,
    ncol=1,
    # compact: small handles, tight padding -- never a bulky legend
    handlelength=1.4,
    handletextpad=0.4,
    borderpad=0.3,
    labelspacing=0.25,
    columnspacing=0.8,
)

# ── Grid ───────────────────────────────────────────────────────────────────
GRID_KWARGS = dict(alpha=0.3, linestyle="--", linewidth=0.5, color="#c5c5c5")

# ── Figure DPI ─────────────────────────────────────────────────────────────
DPI = 200


# ═══════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════

def apply_style():
    """Call once at top of script to set global rcParams."""
    mpl.rcParams.update({
        "font.family":      FONT_FAMILY,
        "font.sans-serif":  FONT_SANS_SERIF,
        "mathtext.fontset": "dejavusans",
        "font.size":        FONT_SIZE,
        "axes.labelsize":   LABEL_SIZE,
        "axes.titlesize":   TITLE_SIZE,
        "axes.titleweight": "normal",
        "xtick.labelsize":  TICK_SIZE,
        "ytick.labelsize":  TICK_SIZE,
        "legend.fontsize":  LEGEND_SIZE,
        "figure.dpi":       DPI,
        "savefig.dpi":      DPI,
        "savefig.bbox":     "tight",
        "axes.linewidth":   0.5,
        "lines.linewidth":  LINEWIDTH,
        "lines.markersize": MARKERSIZE,
        "axes.grid":        True,
        "grid.alpha":       0.3,
        "grid.linestyle":   "--",
        "grid.linewidth":   0.4,
        "grid.color":       "#c5c5c5",
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
    })


def add_grid(ax, **kwargs):
    """Add consistent grid to an axes."""
    kw = {**GRID_KWARGS, **kwargs}
    ax.grid(**kw)


def save_fig(fig, path, dpi=None, to_paper=False, **kwargs):
    """Save figure with consistent settings.

    With ``to_paper=True``, also copy the file into the paper repo's
    ``paper/figures/`` directory (resolved via ``ARCEFN_PAPER_FIGURES``
    or the sibling ``ArcEFN-paper`` checkout; silently skipped when that
    directory does not exist, e.g. in a standalone clone).
    """
    import os
    import shutil
    from pathlib import Path

    import matplotlib.pyplot as plt
    if dpi is None:
        dpi = DPI
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)
    if to_paper:
        env = os.environ.get("ARCEFN_PAPER_FIGURES")
        paper_dir = (Path(env) if env else
                     Path(__file__).resolve().parents[2].parent
                     / "ArcEFN-paper" / "paper" / "figures")
        dst = paper_dir / Path(path).name
        if paper_dir.is_dir() and Path(path).resolve() != dst.resolve():
            shutil.copyfile(path, dst)


def panel_label(ax, label, fontsize=TITLE_SIZE, loc="left", pad=6):
    """Add a panel label like (a): bold, one level above axis text."""
    if loc == "left":
        ax.set_title(label, fontsize=fontsize, loc="left", pad=pad, fontweight="bold")
    else:
        ax.set_title(label, fontsize=fontsize, loc=loc, pad=pad, fontweight="bold")


def style_legend(ax, **kwargs):
    """Apply consistent legend styling. Pass extra kwargs to override defaults."""
    kw = {**LEGEND_KWARGS, **kwargs}
    leg = ax.get_legend()
    if leg is not None:
        leg.set_frame(**{k: v for k, v in kw.items()
                         if k in ("frameon", "fancybox", "framealpha", "edgecolor", "facecolor")})
        if "fontsize" in kw:
            for t in leg.get_texts():
                t.set_fontsize(kw["fontsize"])
        if "ncol" in kw:
            leg._ncols = kw["ncol"]


def fig_size(printed_w_in, aspect=1.0):
    """Return authored canvas size for a given printed width."""
    authored_w = printed_w_in * AUTHOR_FACTOR
    authored_h = authored_w * aspect
    return (authored_w, authored_h)
