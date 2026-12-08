"""Print-size style and label placement for the main figures (Figures 1-7).

Figures are drawn at print size (183 mm wide): ticks and model names 7 pt, axis titles 8 pt, panel letters 9 pt.
Every model name is joined to its marker by a thin line. Labels are placed in rank order (highest on the page first)
and never sit above the label of a better-ranked neighbour; dense clusters are placed by hand through `manual`.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

import style as HS

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("LNPFM_RESULTS", ROOT / "results"))
OUT = Path(os.environ.get("LNPFM_OUTPUT", ROOT / "output")) / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
FS_TICK, FS_LABEL, FS_NAME, FS_PANEL = 7, 8, 7, 9          # print size, points

HS.apply_house_style()
plt.rcParams.update({"font.size": FS_TICK, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK,
                     "ytick.labelsize": FS_TICK, "legend.fontsize": FS_TICK, "axes.linewidth": 1.0,
                     "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.minor.width": 1.0,
                     "ytick.minor.width": 1.0, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "hatch.linewidth": 1.0})

# Journal artwork minimums: lettering at least 7 pt and no rules thinner than 1 pt. Every main figure script calls
# ki_finalize(fig) before saving.
KI_MIN_PT, KI_MIN_LW = 7.0, 1.0

FAM = {"Pathology foundation model": "Pathology FM", "Pathology FM": "Pathology FM",
       "Natural-image ViT": "Natural-image ViT", "ImageNet CNN": "ImageNet CNN"}
NAME = {"ViT-g/14 DINOv2": "ViT-g/14 (DINOv2)", "ViT-H/14 MAE": "ViT-H/14 (MAE)", "ViT-L/16 MAE": "ViT-L/16 (MAE)",
        "ViT-B/16 MAE": "ViT-B/16 (MAE)", "ViT-Ti/16 supervised": "ViT-Ti/16 (supervised)"}
COLOR, MARKER = HS.FAMILY_COLOR, HS.FAMILY_MARKER


def name(m):
    return NAME.get(m, m)


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=HS.RULE, lw=KI_MIN_LW, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def family_handles(size=5):
    return [Line2D([], [], ls="", marker=MARKER[f], ms=size * (0.9 if MARKER[f] == "s" else 1), mfc=COLOR[f],
                   mec="white", mew=0.4, label=f) for f in HS.FAMILY_ORDER]


def label_xy(side, rad, dy):
    """Offset (points) and alignment of a label relative to its marker."""
    return {"right": ((rad, dy), "left", "center"), "left": ((-rad, dy), "right", "center"),
            "above": ((0, rad + 0.5), "center", "bottom"), "below": ((0, -rad - 0.5 + dy), "center", "top"),
            "below_right": ((-2, -rad - 0.5 + dy), "left", "top"),
            "below_left": ((2, -rad - 0.5 + dy), "right", "top")}[side]


REL = {"right": (0, 0.5), "left": (1, 0.5), "above": (0.5, 0), "below": (0.5, 1), "below_right": (0, 1),
       "below_left": (1, 1)}


# Leader lines run only parallel or perpendicular to the axes: horizontal from the name and, when the name is
# displaced, one right-angle turn into the marker vertically.
ELBOW = "angle,angleA=0,angleB=90,rad=0"


def leader(color, side, rad):
    """Thin line from the label to the edge of its marker, so every name points to its own marker."""
    return dict(arrowstyle="-", color=color, lw=KI_MIN_LW, shrinkA=0.8, shrinkB=rad + 0.8, relpos=REL[side],
                connectionstyle=ELBOW)


def place_labels(ax, xs, ys, labels, colors, sizes, obstacles=(), pad=8.0, manual=None, better="up"):
    """Greedy label placement in rank order (highest marker first, so the best models get the clearest positions).

    Candidates: right or left of the marker at its height or lowered (up to 12 pt), or centred directly above or below
    it; every label is joined to its marker by a thin leader line. Rank rule: a label may not sit higher than the label of a better-ranked model
    beside it (horizontal overlap), so a lower-ranked model never looks higher than a better one. Cost: overlaps with
    labels, markers and legends, leaving the axes, and displacement. `manual` ({label: (side, dy, step_out)}) fixes the
    position of labels in clusters too dense for the greedy search, or ("at", x, y, ha) puts it at fixed data
    coordinates; they are placed first and respected as obstacles. For a lower-is-better axis (better="down") the
    rules are mirrored: the best (lowest) models are placed first and labels move up or sideways, never down, so a
    worse model's name never sits lower (better-looking) than a better neighbour's."""
    sgn = 1 if better == "up" else -1
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    P = ax.transData.transform(np.c_[xs, ys])
    rads = np.sqrt(sizes) / 2
    marks = [Bbox.from_extents(x - s * pt, y - s * pt, x + s * pt, y + s * pt) for (x, y), s in zip(P, rads + 0.6)]
    fixed = list(obstacles)
    ranked = []                      # (bbox) of labels already placed, all better ranked than the current one
    axbox = ax.get_window_extent(r)

    def overlap(a, b):
        w = min(a.x1, b.x1) - max(a.x0, b.x0)
        h = min(a.y1, b.y1) - max(a.y0, b.y0)
        return w * h if w > 0 and h > 0 else 0.0

    cands = [("right", 0, 0), ("left", 0, 0), ("above", 0, 0), ("below", 0, 0)] + \
            [(side, -d * sgn, 0) for d in (2, 4, 6, 8, 10) for side in ("right", "left")] + \
            [(side, -d * sgn, 6) for d in (0, 4, 8, 12) for side in ("right", "left")]   # stepped further out
    side_cost = {"right": 0, "left": 3, "above": 9, "below": 6} if sgn > 0 else {"right": 0, "left": 3, "above": 6, "below": 9}
    manual = manual or {}
    for i, lab in enumerate(labels):        # hand-placed labels first
        if lab in manual and manual[lab][0] == "at":
            # ("at", x, y, ha): label at fixed data coordinates (a column beside a dense cluster), joined by a line
            _, x0, y0, ha = manual[lab]
            t = ax.annotate(lab, (xs[i], ys[i]), xytext=(x0, y0), textcoords="data", ha=ha, va="center",
                            fontsize=FS_NAME, color=colors[i], zorder=6,
                            arrowprops=leader(colors[i], "right" if ha == "left" else "left", rads[i]))
            fixed.append(t.get_window_extent(r))
            continue
        if lab in manual:
            side, dy, out_dx = manual[lab]
            xy, ha, va = label_xy(side, rads[i] + pad + out_dx, dy)
            t = ax.annotate(lab, (xs[i], ys[i]), xytext=xy, textcoords="offset points", ha=ha, va=va, fontsize=FS_NAME,
                            color=colors[i], zorder=6, arrowprops=leader(colors[i], side, rads[i]))
            fixed.append(t.get_window_extent(r))
    for i in np.argsort(-sgn * P[:, 1]):   # best first: highest on the page, or lowest for a lower-is-better axis
        if labels[i] in manual:
            continue
        best = None
        for side, dy, out_dx in cands:
            xy, ha, va = label_xy(side, rads[i] + pad + out_dx, dy if side in ("right", "left") else 0)
            t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=xy, textcoords="offset points", ha=ha, va=va,
                            fontsize=FS_NAME, color=colors[i], zorder=6)
            bb = t.get_window_extent(r)
            t.remove()
            box = Bbox.from_extents(bb.x0 - 1, bb.y0 - 0.5, bb.x1 + 1, bb.y1 + 0.5)
            yc = (box.y0 + box.y1) / 2
            if any(min(box.x1, b.x1 + 40 * pt) - max(box.x0, b.x0 - 40 * pt) > 0
                   and sgn * (yc - (b.y0 + b.y1) / 2) > 1.0 * pt for b in ranked):
                continue             # would look better ranked than a better neighbour
            cost = sum(overlap(box, b) for b in fixed + ranked) * 20
            cost += sum(overlap(box, m) for j, m in enumerate(marks) if j != i) * 20
            out = (max(0, axbox.x0 - box.x0) + max(0, box.x1 - axbox.x1) + max(0, axbox.y0 - box.y0)
                   + max(0, box.y1 - axbox.y1))
            cost += out * 500 + (abs(dy) * 4 + out_dx * 3) * pt + side_cost[side] * pt
            if best is None or cost < best[0]:
                best = (cost, xy, ha, va, side, dy, box, out_dx)
        if best is None:             # every candidate breaks the rank rule: keep the label beside its marker
            best = (0, (rads[i] + pad, 0), "left", "center", "right", 0, None, 0)
            for side in ("right", "left"):
                t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=((1 if side == "right" else -1) * (rads[i] + pad), 0),
                                textcoords="offset points", ha="left" if side == "right" else "right", va="center",
                                fontsize=FS_NAME)
                bb = t.get_window_extent(r); t.remove()
                c = sum(overlap(bb, b) for b in fixed + ranked) + sum(overlap(bb, m) for j, m in enumerate(marks) if j != i)
                if c < best[0] or best[6] is None:
                    best = (c, ((1 if side == "right" else -1) * (rads[i] + pad), 0), "left" if side == "right" else "right",
                            "center", side, 0, bb, 0)
        _, xy, ha, va, side, dy, box, out_dx = best
        t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=xy, textcoords="offset points", ha=ha, va=va,
                        fontsize=FS_NAME, color=colors[i], zorder=6, arrowprops=leader(colors[i], side, rads[i]))
        ranked.append(box if box is not None else t.get_window_extent(r))




def _plain(v):
    """Log-axis tick label without a superscript exponent (10^5 -> 100k), so no tick text is below 7 pt."""
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e5, "k")):
        if v >= div:
            return f"{v / div:g}{suf}" if suf != "k" else f"{v / 1e3:g}k"
    return f"{v:,.10g}"


from matplotlib.ticker import LogFormatterSciNotation  # noqa: E402


class _PlainLog(LogFormatterSciNotation):
    """Matplotlib's log formatter (same choice of labelled ticks) with plain-number labels."""
    def __call__(self, x, pos=None):
        return _plain(x) if super().__call__(x, pos) else ""


def ki_finalize(fig):
    """Enforce the KI minimums on a finished figure: text >= 7 pt, visible lines >= 1 pt, log axes in plain numbers.

    White strokes (marker outlines, gaps between heatmap cells) are separators, not printed rules, and are left as
    drawn."""
    from matplotlib import colors as mcolors
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D as L2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    def printed(c):
        r, g, b, a = mcolors.to_rgba(c)
        return a > 0 and min(r, g, b) < 0.95

    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "log":
                for which, get, setf in (("major", axis.get_major_formatter, axis.set_major_formatter),
                                         ("minor", axis.get_minor_formatter, axis.set_minor_formatter)):
                    f = get()
                    if isinstance(f, LogFormatterSciNotation) and not isinstance(f, _PlainLog):
                        setf(_PlainLog(base=f._base, labelOnlyBase=f.labelOnlyBase,
                                       minor_thresholds=f.minor_thresholds, linthresh=f._linthresh))
        ax.tick_params(which="both", width=KI_MIN_LW)
        for axn, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            lab = [t for t in axis.get_ticklabels(which="both") if t.get_text()]
            if any(t.get_fontsize() < KI_MIN_PT for t in lab) or not lab:
                ax.tick_params(axis=axn, which="both", labelsize=max(KI_MIN_PT, min([t.get_fontsize() for t in lab] or [KI_MIN_PT])))
    fig.canvas.draw()
    for t in fig.findobj(Text):
        if t.get_text().strip() and t.get_fontsize() < KI_MIN_PT:
            t.set_fontsize(KI_MIN_PT)
        ap = getattr(t, "arrow_patch", None)           # annotation leader lines
        if ap is not None and 0 < ap.get_linewidth() < KI_MIN_LW and printed(ap.get_edgecolor()):
            ap.set_linewidth(KI_MIN_LW)
    for a in fig.findobj(L2D):
        if 0 < a.get_linewidth() < KI_MIN_LW and a.get_linestyle() not in ("None", "", " ") and printed(a.get_color()):
            a.set_linewidth(KI_MIN_LW)
        if 0 < a.get_markeredgewidth() < KI_MIN_LW and a.get_marker() not in (None, "None", "", " ") \
                and printed(a.get_markeredgecolor()):
            a.set_markeredgewidth(KI_MIN_LW)
    for a in fig.findobj(Patch):
        if 0 < a.get_linewidth() < KI_MIN_LW and printed(a.get_edgecolor()):
            a.set_linewidth(KI_MIN_LW)
    for a in fig.findobj(Collection):
        lw, ec = np.atleast_1d(a.get_linewidths()), a.get_edgecolors()
        if len(ec) and any(0 < w < KI_MIN_LW for w in lw) and any(printed(c) for c in ec):
            a.set_linewidths([max(w, KI_MIN_LW) if w > 0 else w for w in lw])
