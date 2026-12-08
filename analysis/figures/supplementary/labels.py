"""Direct model labels with strictly horizontal or vertical leader lines."""
import re

import matplotlib.patheffects as pe
import numpy as np

from common import HS

FS_LAB = 7.5    # model-label size (pt)
MS = 13.0       # default marker area (pt^2)


def _overlap(a, b, pad=1.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _thin(p0, p1, w=1.0):
    """A leader segment as a thin box, so that leaders can be tested for crossings."""
    return (min(p0[0], p1[0]) - w, min(p0[1], p1[1]) - w, max(p0[0], p1[0]) + w, max(p0[1], p1[1]) + w)


def _seg_box(p0, p1, box) -> bool:
    """Axis-aligned segment p0-p1 intersects the box (x0, y0, x1, y1)?"""
    x0, x1 = sorted((p0[0], p1[0]))
    y0, y1 = sorted((p0[1], p1[1]))
    return not (x1 < box[0] or box[2] < x0 or y1 < box[1] or box[3] < y0)


def label_orthogonal(ax, xs, ys, labels, colours=None, fontsize=FS_LAB, marker_area=MS, extra_obstacles=()):
    """Place one label per point with a horizontal or vertical leader line (or none when the label sits next
    to its marker). Labels avoid each other, all markers, the axes frame and leaders already drawn; candidates are
    tried from the shortest distance outwards, in the order right, left, above, below. Natural-image ViTs are
    labelled by their short name (ViT-g/14 rather than ViT-g/14 (DINOv2))."""
    labels = [re.sub(r"^(ViT-\S+) \((?:MAE|DINOv2|supervised)\)$", r"\1", str(l)) for l in labels]
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    pts = ax.transData.transform(np.column_stack([np.asarray(xs, float), np.asarray(ys, float)]))
    radv = np.broadcast_to(np.sqrt(np.asarray(marker_area, float) / np.pi) * px + 1.0, (len(pts),)).copy()
    bb = ax.get_window_extent(r)
    frame = (bb.x0 + 2, bb.y0 + 2, bb.x1 - 2, bb.y1 - 2)
    sizes = []
    for lab in labels:
        tt = ax.text(0, 0, lab, fontsize=fontsize)
        e = tt.get_window_extent(r)
        sizes.append((e.width, e.height))
        tt.remove()
    markers = [(p[0] - r_, p[1] - r_, p[0] + r_, p[1] + r_) for p, r_ in zip(pts, radv)]
    placed, leaders = [], []
    obstacles = list(extra_obstacles)
    # crowded points first
    dens = [sum(np.hypot(*(pts[i] - pts[j])) < 40 * px for j in range(len(pts))) for i in range(len(pts))]
    order = np.argsort(-np.asarray(dens), kind="stable")
    steps = [1.5, 4, 8, 13, 19, 26, 34, 43, 53, 64, 76, 90, 105, 120, 135]
    out = [None] * len(pts)
    for i in order:
        (w, h), (cx, cy) = sizes[i], pts[i]
        rad = radv[i]
        best = None
        for st in steps:
            d = rad + st * px
            for direction in ("E", "W", "N", "S"):
                if direction == "E":
                    box = (cx + d, cy - h / 2, cx + d + w, cy + h / 2); anchor = (cx + d, cy); lead = ((cx + rad, cy), (cx + d - 1, cy))
                elif direction == "W":
                    box = (cx - d - w, cy - h / 2, cx - d, cy + h / 2); anchor = (cx - d, cy); lead = ((cx - rad, cy), (cx - d + 1, cy))
                elif direction == "N":
                    box = (cx - w / 2, cy + d, cx + w / 2, cy + d + h); anchor = (cx, cy + d); lead = ((cx, cy + rad), (cx, cy + d - 1))
                else:
                    box = (cx - w / 2, cy - d - h, cx + w / 2, cy - d); anchor = (cx, cy - d); lead = ((cx, cy - rad), (cx, cy - d + 1))
                if box[0] < frame[0] or box[1] < frame[1] or box[2] > frame[2] or box[3] > frame[3]:
                    continue
                if any(_overlap(box, b) for b in placed) or any(_overlap(box, m, 0.5) for m in markers):
                    continue
                if any(_overlap(box, o) for o in obstacles):
                    continue
                long_lead = st > 3
                if long_lead and (any(_seg_box(*lead, m) for j, m in enumerate(markers) if j != i)
                                  or any(_seg_box(*lead, b) for b in placed)
                                  or any(_seg_box(*lead, o) for o in obstacles)
                                  or any(_seg_box(*lead, _thin(l0, l1)) for l0, l1 in leaders)):
                    continue
                if any(_seg_box(l0, l1, box) for l0, l1 in leaders):
                    continue
                best = (box, anchor, lead if long_lead else None, direction)
                break
            if best:
                break
        if best is None:                       # perpendicular (elbow) leader: vertical, then horizontal
            for sy in steps[1:]:
                for sx in steps[1:]:
                    for vx, vy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                        ly = cy + vy * (rad + sy * px)
                        lx = cx + vx * (rad + sx * px)
                        box = (lx, ly - h / 2, lx + w, ly + h / 2) if vx > 0 else (lx - w, ly - h / 2, lx, ly + h / 2)
                        if box[0] < frame[0] or box[1] < frame[1] or box[2] > frame[2] or box[3] > frame[3]:
                            continue
                        segs = (((cx, cy + vy * rad), (cx, ly)), ((cx, ly), (lx - vx * 1, ly)))
                        if any(_overlap(box, b_) for b_ in placed) or any(_overlap(box, m, 0.5) for m in markers):
                            continue
                        if any(_overlap(box, o) for o in obstacles):
                            continue
                        if any(_seg_box(a_, b_, m) for a_, b_ in segs for j, m in enumerate(markers) if j != i):
                            continue
                        if any(_seg_box(a_, b_, pb) for a_, b_ in segs for pb in placed):
                            continue
                        if any(_seg_box(a_, b_, o) for a_, b_ in segs for o in obstacles):
                            continue
                        if any(_seg_box(a_, b_, _thin(l0, l1)) for a_, b_ in segs for l0, l1 in leaders):
                            continue
                        if any(_seg_box(l0, l1, box) for l0, l1 in leaders):
                            continue
                        best = (box, (lx, ly), segs, "E" if vx > 0 else "W")
                        break
                    if best:
                        break
                if best:
                    break
        if best is None:                       # perpendicular leader, horizontal first, label above or below
            for sx in steps[1:]:
                for sy in steps[1:]:
                    for vx, vy in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
                        lx = cx + vx * (rad + sx * px)
                        ly = cy + vy * (rad + sy * px)
                        box = (lx - w / 2, ly, lx + w / 2, ly + h) if vy > 0 else (lx - w / 2, ly - h, lx + w / 2, ly)
                        if box[0] < frame[0] or box[1] < frame[1] or box[2] > frame[2] or box[3] > frame[3]:
                            continue
                        segs = (((cx + vx * rad, cy), (lx, cy)), ((lx, cy), (lx, ly - vy * 1)))
                        if any(_overlap(box, b_) for b_ in placed) or any(_overlap(box, m, 0.5) for m in markers):
                            continue
                        if any(_overlap(box, o) for o in obstacles):
                            continue
                        if any(_seg_box(a_, b_, m) for a_, b_ in segs for j, m in enumerate(markers) if j != i):
                            continue
                        if any(_seg_box(a_, b_, pb) for a_, b_ in segs for pb in placed):
                            continue
                        if any(_seg_box(a_, b_, o) for a_, b_ in segs for o in obstacles):
                            continue
                        if any(_seg_box(a_, b_, _thin(l0, l1)) for a_, b_ in segs for l0, l1 in leaders):
                            continue
                        if any(_seg_box(l0, l1, box) for l0, l1 in leaders):
                            continue
                        best = (box, (lx, ly), segs, "N" if vy > 0 else "S")
                        break
                    if best:
                        break
                if best:
                    break
        if best is None:                       # fall back: the candidate with the fewest collisions
            cands = []
            for st in steps:
                d = rad + st * px
                for direction, box, anchor, lead in (
                        ("E", (cx + d, cy - h / 2, cx + d + w, cy + h / 2), (cx + d, cy), ((cx + rad, cy), (cx + d - 1, cy))),
                        ("W", (cx - d - w, cy - h / 2, cx - d, cy + h / 2), (cx - d, cy), ((cx - rad, cy), (cx - d + 1, cy))),
                        ("N", (cx - w / 2, cy + d, cx + w / 2, cy + d + h), (cx, cy + d), ((cx, cy + rad), (cx, cy + d - 1))),
                        ("S", (cx - w / 2, cy - d - h, cx + w / 2, cy - d), (cx, cy - d), ((cx, cy - rad), (cx, cy - d + 1)))):
                    inside = frame[0] <= box[0] and frame[1] <= box[1] and box[2] <= frame[2] and box[3] <= frame[3]
                    bad = (sum(_overlap(box, b_) for b_ in placed) * 3 + sum(_overlap(box, m, 0.5) for m in markers)
                           + sum(_seg_box(l0, l1, box) for l0, l1 in leaders) * 3
                           + sum(_overlap(box, o) for o in obstacles) + (0 if inside else 10) + st / 100.0)
                    cands.append((bad, box, anchor, lead if st > 3 else None, direction))
            _, box, anchor, lead, direction = min(cands, key=lambda c: c[0])
            best = (box, anchor, lead, direction)
        box, anchor, lead, direction = best
        placed.append(box)
        if lead:
            if isinstance(lead[0][0], tuple):          # elbow: two segments
                leaders.extend(lead)
            else:
                leaders.append(lead)
        out[i] = (anchor, lead, direction)
    inv = ax.transData.inverted()
    col = colours or [HS.INK] * len(pts)
    for i, (anchor, lead, direction) in enumerate(out):
        ha = {"E": "left", "W": "right", "N": "center", "S": "center"}[direction]
        va = {"E": "center", "W": "center", "N": "bottom", "S": "top"}[direction]
        ax.text(*inv.transform(anchor), labels[i], fontsize=fontsize, ha=ha, va=va, color=col[i], zorder=6,
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
        if lead:
            segs = lead if isinstance(lead[0][0], tuple) else (lead,)
            for seg in segs:
                (a0, a1) = inv.transform(seg[0]), inv.transform(seg[1])
                ax.plot([a0[0], a1[0]], [a0[1], a1[1]], color="#8C8C8C", lw=0.45, zorder=2,
                        solid_capstyle="butt")


def marker_boxes(ax, x, y, area=MS, pad_pt=1.0):
    """Pixel boxes of unlabelled markers, passed to label_orthogonal as obstacles."""
    ax.figure.canvas.draw()
    px = ax.figure.dpi / 72.0
    r = np.sqrt(area / np.pi) * px + pad_pt * px
    pts = ax.transData.transform(np.column_stack([np.asarray(x, float), np.asarray(y, float)]))
    return [(p_[0] - r, p_[1] - r, p_[0] + r, p_[1] + r) for p_ in pts]


# ------------------------------------------------------------- drawing ----
