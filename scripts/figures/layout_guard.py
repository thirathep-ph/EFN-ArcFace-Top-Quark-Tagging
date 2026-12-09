"""Numeric layout gate for paper figures.

Runs a figure-producing script with ``Figure.savefig`` patched: before each
figure is written, the live artists are measured and these conditions are
checked (in display coordinates, so tight-bbox saving does not hide them):

  * no title is wider than its axes;
  * no text (title, label, tick, annotation, legend text) leaves the canvas;
  * no two text objects overlap;
  * no legend box covers plotted data (line vertices / scatter offsets).

Usage:
  .\\.venv\\Scripts\\python.exe scripts/figures/layout_guard.py scripts/figures/<producer>.py
"""
from __future__ import annotations

import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mfig


def _texts(ax):
    out = [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
    out += list(ax.texts)
    if getattr(ax, "name", "") != "3d":
        # 3-D tick labels are projected at draw time; their reported window
        # extent is not the drawn position, so they cannot be checked this way.
        out += list(ax.get_xticklabels()) + list(ax.get_yticklabels())
    for leg in [ax.get_legend()] + list(ax.get_figure().legends):
        if leg is not None:
            out += list(leg.get_texts())
    return [t for t in out if t.get_visible() and t.get_text()]


def _data_points(ax):
    pts = []
    for ln in ax.lines:
        xy = ln.get_xydata()
        if len(xy):
            pts.append(ax.transData.transform(xy))
    for coll in ax.collections:
        try:
            off = coll.get_offsets()
        except Exception:
            continue
        if off is not None and len(off):
            pts.append(ax.transData.transform(off))
    return pts


def check_figure(fig, name: str) -> list[str]:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    bad: list[str] = []

    for ax in fig.axes:
        if ax.get_visible() is False:
            continue
        title = ax.title
        if title.get_text():
            tb = title.get_window_extent(r)
            if tb.width > ax.bbox.width + 1:
                bad.append(f"{name}: title wider than axes ({tb.width:.0f} > "
                           f"{ax.bbox.width:.0f} px): {title.get_text()[:40]!r}")

        # texts attached to no axes are not drawn by the figure renderer;
        # Annotation extents include their arrow, so measure the text only
        from matplotlib.text import Annotation, Text
        ts = [((t, Text.get_window_extent(t, r)) if isinstance(t, Annotation)
               else (t, t.get_window_extent(r)))
              for t in _texts(ax) if t.axes is not None]
        for t, b in ts:
            if b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1 or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1:
                dx = max(fb.x0 - b.x0, b.x1 - fb.x1, 0)
                dy = max(fb.y0 - b.y0, b.y1 - fb.y1, 0)
                bad.append(f"{name}: text leaves canvas by ({dx:.0f},{dy:.0f}) px: "
                           f"{t.get_text()[:40]!r}")
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                a, b = ts[i][1], ts[j][1]
                if a.overlaps(b):
                    inter = a.intersection(a, b)
                    if inter is not None and inter.width > 1 and inter.height > 1:
                        bad.append(f"{name}: text overlap: "
                                   f"{ts[i][0].get_text()[:25]!r} {tuple(round(v) for v in a.bounds)} / "
                                   f"{ts[j][0].get_text()[:25]!r} {tuple(round(v) for v in b.bounds)}")

        legends = [leg for leg in [ax.get_legend()] + list(fig.legends) if leg is not None]
        if legends:
            pts = _data_points(ax)
            for leg in legends:
                lb = leg.get_window_extent(r)
                if lb.x0 < fb.x0 - 1 or lb.x1 > fb.x1 + 1 or lb.y0 < fb.y0 - 1 or lb.y1 > fb.y1 + 1:
                    bad.append(f"{name}: legend leaves canvas {tuple(round(v) for v in lb.bounds)} "
                               f"vs fig {tuple(round(v) for v in fb.bounds)}")
                covered = 0
                for p in pts:
                    inside = ((p[:, 0] >= lb.x0) & (p[:, 0] <= lb.x1)
                              & (p[:, 1] >= lb.y0) & (p[:, 1] <= lb.y1))
                    covered += int(inside.sum())
                for patch in ax.patches:  # bars / histograms
                    pb = patch.get_window_extent(r)
                    if pb.overlaps(lb):
                        covered += 1
                if covered:
                    bad.append(f"{name}: legend covers {covered} data artists")
    return bad


_reports: list[str] = []
_orig = mfig.Figure.savefig


def _guarded_savefig(self, fname, *a, **kw):
    name = str(fname).replace("\\", "/").split("/")[-1]
    _reports.extend(check_figure(self, name))
    return _orig(self, fname, *a, **kw)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mfig.Figure.savefig = _guarded_savefig
    script = sys.argv[1]
    sys.argv = [script] + sys.argv[2:]  # argparse producers must not see the runner arg
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        pass  # producers end with raise SystemExit(main()) -- report anyway
    print("\n=== layout guard ===")
    if _reports:
        print("\n".join(_reports))
        print(f"VIOLATIONS: {len(_reports)}")
        sys.exit(1)
    print("OK: no title overflow, no clipped text, no text overlap, no legend over data")
