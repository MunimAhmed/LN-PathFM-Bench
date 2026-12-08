"""Shared figure style: palette, type sizes, model and family names, and a direct-label placer."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

MM = 1 / 25.4
WIDTH_SINGLE = 89 * MM
WIDTH_MID = 120 * MM
WIDTH_DOUBLE = 183 * MM
MAX_HEIGHT = 170 * MM

FS_PANEL = 8
FS_LABEL = 7
FS_TICK = 6
FS_CELL = 5.5
FS_MIN = 5

INK = "#222222"
MUTED = "#4A4A4A"
RULE = "#E6E2E8"
REF_LINE = "#8C8C8C"

PATH_FM = "#704080"
VIT = "#2878A8"
CNN = "#8A8A8A"
PROLIF = "#BD4A88"
NONPROLIF = "#D99BBE"
HELDOUT = "#333333"
DEVELOPMENT = "#9A9A9A"
CORRECT = "#9A9A9A"
ERROR = "#222222"
BUBBLE_EDGE = "#4A3A44"

# Canonical family names. The ViT family is "Natural-image ViT", not "ImageNet ViT": DINOv2 ViT-g/14
# is pretrained on LVD-142M, not ImageNet. CNNs are ImageNet-pretrained and keep "ImageNet CNN".
FAMILY_COLOR = {"Pathology FM": PATH_FM, "Natural-image ViT": VIT, "ImageNet CNN": CNN}
FAMILY_MARKER = {"Pathology FM": "o", "Natural-image ViT": "s", "ImageNet CNN": "^"}
FAMILY_ORDER = ("Pathology FM", "Natural-image ViT", "ImageNet CNN")
# Equal-area markers: matplotlib's s is the bounding-box area, so squares/triangles are scaled down/up.
MARKER_AREA = {"o": 1.0, "s": math.pi / 4, "^": math.pi / 2, "D": math.pi / 2, "h": 1.0}

FAMILY_RENAME = {
    "Pathology foundation model": "Pathology FM",
    "Pathology FM": "Pathology FM",
    "Natural-image ViT": "Natural-image ViT",
    "ImageNet ViT": "Natural-image ViT",  # legacy label
    "Vision transformer (ImageNet)": "Natural-image ViT",  # legacy label
    "Supervised natural-image ViT (supplementary)": "Natural-image ViT",
    "ImageNet CNN": "ImageNet CNN",
    "CNN (ImageNet)": "ImageNet CNN",
}
# Legacy keys stay resolvable so cached tables that still carry "ImageNet ViT" keep their colour/marker.
for _old, _new in FAMILY_RENAME.items():
    FAMILY_COLOR.setdefault(_old, FAMILY_COLOR[_new])
    FAMILY_MARKER.setdefault(_old, FAMILY_MARKER[_new])

# Display labels preserve architecture and identify pretraining in parentheses.
MODEL_RENAME = {}
for _size, _patch in (("B", 16), ("L", 16), ("H", 14)):
    _base = f"ViT-{_size}/{_patch}"
    for _alias in (_base, f"{_base} MAE", f"MAE {_base}", f"{_base} (MAE)"):
        MODEL_RENAME[_alias] = f"{_base} (MAE)"
    for _alias in (f"{_base} supervised", f"Supervised {_base}", f"{_base} (supervised)", f"{_base} IN-21k"):
        MODEL_RENAME[_alias] = f"{_base} (supervised)"
for _alias in ("ViT-g/14", "ViT-g/14 DINOv2", "DINOv2 ViT-g/14", "ViT-g/14 (DINOv2)"):
    MODEL_RENAME[_alias] = "ViT-g/14 (DINOv2)"
for _alias in ("ViT-Ti/16", "ViT-Ti/16 supervised", "Supervised ViT-Ti/16", "ViT-Ti/16 (supervised)"):
    MODEL_RENAME[_alias] = "ViT-Ti/16 (supervised)"

# Ordered by trainable fraction: grey (fewest trainable parameters) to teal (all).
# The frozen-encoder condition of the adaptation and data-efficiency benchmarks trains an MLP
# head on a frozen encoder; it is NOT a linear probe (the few-shot logistic-regression
# baseline is, and keeps its own labels).
FROZEN_LABEL = "Frozen encoder + MLP head"
FROZEN_LABEL_WRAPPED = "Frozen encoder\n+ MLP head"  # heatmap columns, legends, direct labels
METHOD_ORDER = (FROZEN_LABEL, "LayerNorm tuning", "BitFit", "LoRA", "DoRA",
                "Partial fine-tuning", "Full fine-tuning")
METHOD_COLOR = dict(zip(METHOD_ORDER, ("#9E9E9E", "#D9C6E3", "#C3A5D3", "#A67FBF", "#8A5BA6",
                                       "#6E3D8C", "#3E1F55")))   # grey + standard purple ramp (fewest -> most trained)
METHOD_MARKER = dict(zip(METHOD_ORDER, ("o", "v", "^", "s", "D", "P", "X")))
METHOD_RENAME = {
    "Linear probing": FROZEN_LABEL, "Linear probe": FROZEN_LABEL, "Frozen-encoder": FROZEN_LABEL,
    "frozen": FROZEN_LABEL,
    "LayerNorm-only": "LayerNorm tuning", "layernorm": "LayerNorm tuning",
    "bitfit": "BitFit", "lora": "LoRA", "dora": "DoRA",
    "Partial FT": "Partial fine-tuning", "partial": "Partial fine-tuning",
    "Full FT": "Full fine-tuning", "full": "Full fine-tuning",
}

STAIN_ORDER = ("PAS", "H&E", "Trichrome", "Jones silver")
CENTER_ORDER = ("Cologne", "Stanford", "Chicago")

# One colour theme throughout; sequential ramp in the pathology FM purple.
BUBBLE_CMAP = LinearSegmentedColormap.from_list(
    "fm_purple", ["#EFE7F3", "#C7AED6", "#9C74B5", "#704080", "#3E1F55"])
BUBBLE_CMAP_R = BUBBLE_CMAP.reversed()
SEQ_CMAP = "Purples"
DIV_CMAP = LinearSegmentedColormap.from_list(  # purple = higher (first-named better), steel blue = lower
    "bluegrey_white_purple", ["#2C5F8A", "#8DB3D3", "#F7F7F7", "#C2A5CF", "#40004B"])
# One standard purple ramp for every ordered category (light = least, dark = most); grey = reference/none
PURPLE_RAMP = ["#D9C6E3", "#B79AC8", "#8A5BA6", "#5E3477", "#2E1640"]
# one hue per adaptation strategy: frozen, LayerNorm, BitFit, LoRA, DoRA, partial, full
STRATEGY_COLORS = ["#8A8A8A", "#56B4E9", "#009E73", "#1F3A93", "#D25A93", "#8250A6", "#A6761D"]
CENTRE_COLOR = {"Cologne": "#5E3477", "Stanford": "#A67FBF", "Chicago": "#D9C6E3"}
STAIN_COLOR = {"H&E": "#D25A93", "PAS": "#8250A6", "Trichrome": "#2F78B5", "Jones silver": "#4F4F4F"}

# Liberation Sans (SIL Open Font License) is bundled so that figures render the same on every machine.
_FONT_DIR = Path(__file__).resolve().parent / "fonts"


def _register_fonts() -> str:
    try:
        for f in _FONT_DIR.glob("LiberationSans-*.ttf"):
            font_manager.fontManager.addfont(str(f))
        font_manager.findfont("Liberation Sans", fallback_to_default=False)
        return "Liberation Sans"
    except Exception:
        return "DejaVu Sans"


def apply_house_style() -> None:
    family = _register_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family, "DejaVu Sans"],
        "font.size": FS_TICK,
        "axes.titlesize": FS_LABEL,
        "axes.titleweight": "regular",
        "axes.titlelocation": "left",
        "axes.labelsize": FS_LABEL,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_TICK,
        "legend.title_fontsize": FS_TICK,
        "legend.frameon": False,
        "figure.titlesize": FS_LABEL,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.grid": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "errorbar.capsize": 0,
        "patch.linewidth": 0.5,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def panel_letter(ax, letter: str, x: float = -0.02, y: float = 1.0, fig_coords: bool = False) -> None:
    """Lowercase bold panel letter at the top-left of the axes bounding box (incl. tick labels)."""
    if fig_coords:
        ax.figure.text(x, y, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
        return
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = ax.get_tightbbox(r).transformed(fig.transFigure.inverted())
    ax_bb = ax.get_position()
    fig.text(bb.x0 + x, max(ax_bb.y1, bb.y1) + 0.005 + (y - 1.0), letter,
             fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="left")


def _rel_luminance(rgb) -> float:
    c = np.asarray(mpl.colors.to_rgb(rgb), float)
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def cell_text_color(face, dark: str = INK, light: str = "white") -> str:
    """Annotation colour for a filled cell: whichever of white / near-black has the higher
    WCAG contrast ratio against the cell colour (white on dark cells, ink on light cells)."""
    lf = _rel_luminance(face)
    c_light = (_rel_luminance(light) + 0.05) / (lf + 0.05)
    c_dark = (lf + 0.05) / (_rel_luminance(dark) + 0.05)
    return light if c_light >= c_dark else dark


def family_of(name: str) -> str:
    return FAMILY_RENAME.get(name, name)


def model_name(name: str) -> str:
    return MODEL_RENAME.get(name, name)


def family_shape_handles(families=FAMILY_ORDER, size=5.0):
    return [Line2D([], [], marker=FAMILY_MARKER[f], ls="", markerfacecolor="white",
                   markeredgecolor=BUBBLE_EDGE, markeredgewidth=0.6, markersize=size, label=f)
            for f in FAMILY_ORDER if f in set(families)]


def family_colour_handles(families=FAMILY_ORDER, size=5.0):
    return [Line2D([], [], marker=FAMILY_MARKER[f], ls="", markerfacecolor=FAMILY_COLOR[f],
                   markeredgecolor="white", markeredgewidth=0.4, markersize=size, label=f)
            for f in FAMILY_ORDER if f in set(families)]


# ---------------------------------------------------------------- direct-label placement
def _rect_overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if (w > 0 and h > 0) else 0.0


def _rect_point_dist(rect, p) -> float:
    dx = max(rect[0] - p[0], 0, p[0] - rect[2])
    dy = max(rect[1] - p[1], 0, p[1] - rect[3])
    return math.hypot(dx, dy)


def _seg_hits_circle(p0, p1, c, r) -> bool:
    p0, p1, c = map(np.asarray, (p0, p1, c))
    d = p1 - p0
    l2 = float(d @ d)
    if l2 == 0:
        return False
    u = np.clip(((c - p0) @ d) / l2, 0, 1)
    return float(np.linalg.norm(p0 + u * d - c)) < r


def _segs_cross(a, b, c, d) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _seg_hits_rect(p0, p1, rect) -> bool:
    for u in np.linspace(0.05, 0.9, 12):
        x = p0[0] + u * (p1[0] - p0[0])
        y = p0[1] + u * (p1[1] - p0[1])
        if rect[0] < x < rect[2] and rect[1] < y < rect[3]:
            return True
    return False


def _seg_hits_rect_exact(p0, p1, rect) -> bool:
    """Exact segment-rectangle intersection (Liang-Barsky clipping); _seg_hits_rect samples 12 points
    and can miss a thin text box crossed by a long leader."""
    x0, y0 = p0
    dx, dy = p1[0] - x0, p1[1] - y0
    lo, hi = 0.0, 1.0
    for p, q in ((-dx, x0 - rect[0]), (dx, rect[2] - x0), (-dy, y0 - rect[1]), (dy, rect[3] - y0)):
        if p == 0:
            if q <= 0:
                return False
            continue
        t = q / p
        if p < 0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
        if lo >= hi:
            return False
    return True


def artist_boxes(ax, pad_px: float = 4.0) -> list:
    """Pixel boxes of legends and texts already on the axes, to pass as obstacles to place_labels."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    out = []
    for art in list(ax.texts) + [c for c in ax.get_children() if isinstance(c, mpl.legend.Legend)]:
        try:
            bb = art.get_window_extent(r)
        except Exception:
            continue
        out.append((bb.x0 - pad_px, bb.y0 - pad_px, bb.x1 + pad_px, bb.y1 + pad_px))
    return out


def marker_radius_px(fig, s) -> np.ndarray:
    """Pixel radius of a scatter marker of area s (pt^2)."""
    return np.sqrt(np.asarray(s, float) / np.pi) * fig.dpi / 72.0


def place_labels(ax, xs, ys, radii_px, labels, obstacles=(), fontsize=FS_TICK, colours=None,
                 min_gap_pt=1.2, leader_min_pt=3.0, max_leader_pt=24.0, strict_leaders=False, order=None):
    """Greedy collision-avoiding direct labels with short leader lines.

    Labels avoid each other, every marker, the obstacles and existing leader lines; leaders never cross.
    `strict_leaders=True` also applies the leader checks (leader through a placed label, crossing
    leaders) to leaders shorter than `leader_min_pt` (default False keeps the original behaviour).
    `order`: optional placement order (label indices); default = densest neighbourhood first.
    Returns the list of label pixel rectangles.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    min_gap = min_gap_pt * px_per_pt
    trans = ax.transData
    pts = trans.transform(np.column_stack([np.asarray(xs, float), np.asarray(ys, float)]))
    radii_px = np.asarray(radii_px, float)
    axbb = ax.get_window_extent(renderer)
    ax_rect = (axbb.x0 + 1, axbb.y0 + 1, axbb.x1 - 1, axbb.y1 - 1)
    obst = [tuple(o) for o in obstacles]
    sizes = []
    for lab in labels:
        tt = ax.text(0, 0, lab, fontsize=fontsize)
        bb = tt.get_window_extent(renderer)
        sizes.append((bb.width, bb.height))
        tt.remove()
    n = len(labels)
    dens = np.array([np.sum(np.linalg.norm(pts - pts[i], axis=1) < 25 * px_per_pt) for i in range(n)])
    order = np.argsort(-dens, kind="stable") if order is None else list(order)
    angles = np.deg2rad(np.arange(0, 360, 15))
    near = max(8.0, leader_min_pt)
    steps = np.unique(np.clip(np.array([near, near + 6, near + 12, near + 18, max_leader_pt], float),
                              near, max(max_leader_pt, near))) * px_per_pt
    if strict_leaders:  # finer search so a conflict-free position is found when one exists
        angles = np.deg2rad(np.arange(0, 360, 10))
        steps = np.unique(np.append(np.arange(near, max(max_leader_pt, near) + 1e-9, 4.0),
                                    max(max_leader_pt, near))) * px_per_pt
    placed, leaders, result = [], [], {}
    seg_hits_rect = _seg_hits_rect_exact if strict_leaders else _seg_hits_rect
    lead_cost = 2e5 if strict_leaders else None  # strict: a crossed label/leader outweighs a longer leader
    for i in order:
        w, h = sizes[i]
        cx, cy = pts[i]
        r = radii_px[i]
        best = None
        for d in steps:
            for a in angles:
                ca, sa = math.cos(a), math.sin(a)
                axx, ayy = cx + (r + d) * ca, cy + (r + d) * sa
                x0 = axx if ca > 0.35 else (axx - w if ca < -0.35 else axx - w / 2)
                y0 = ayy if sa > 0.35 else (ayy - h if sa < -0.35 else ayy - h / 2)
                rect = (x0 - min_gap, y0 - min_gap, x0 + w + min_gap, y0 + h + min_gap)
                cost = 0.0
                if rect[0] < ax_rect[0] or rect[2] > ax_rect[2] or rect[1] < ax_rect[1] or rect[3] > ax_rect[3]:
                    cost += 1e7
                for p in placed:
                    cost += 50 * _rect_overlap(rect, p)
                for o in obst:
                    cost += 50 * _rect_overlap(rect, o)
                for j in range(n):
                    rj = radii_px[j] + 1.5
                    cj = pts[j]
                    sq = (cj[0] - rj, cj[1] - rj, cj[0] + rj, cj[1] + rj)
                    cost += (4000 if j != i else 8000) * _rect_overlap(rect, sq)
                anchor = (min(max(cx, rect[0]), rect[2]), min(max(cy, rect[1]), rect[3]))
                own_gap = _rect_point_dist(rect, (cx, cy)) - r
                for j in range(n):
                    if j != i and _rect_point_dist(rect, pts[j]) - radii_px[j] < own_gap + 3 * px_per_pt:
                        cost += 900 if d <= leader_min_pt * px_per_pt else 250
                for end_a, end_b in leaders:
                    if seg_hits_rect(end_a, end_b, rect):
                        cost += lead_cost or 3000
                if d > leader_min_pt * px_per_pt or strict_leaders:
                    for j in range(n):
                        if j != i and _seg_hits_circle((cx, cy), anchor, pts[j], radii_px[j]):
                            cost += lead_cost or 4000
                    for p in placed + obst:
                        if seg_hits_rect((cx, cy), anchor, p):
                            cost += lead_cost or 4000
                    for end_a, end_b in leaders:
                        if _segs_cross((cx, cy), anchor, end_a, end_b):
                            cost += lead_cost or 4000
                cost += d * 6 + (0 if abs(sa) < 0.95 else 15)
                if best is None or cost < best[0]:
                    best = (cost, rect, d, anchor)
            if best[0] < d * 6 + 20:
                break
        _, rect, d, anchor = best
        placed.append(rect)
        leaders.append(((cx, cy), anchor))
        result[i] = (rect, d)
    inv = trans.inverted()
    for i in range(n):
        rect, d = result[i]
        tx, ty = inv.transform((rect[0] + min_gap, rect[1] + min_gap))
        col = INK if colours is None else colours[i]
        ax.text(tx, ty, labels[i], fontsize=fontsize, ha="left", va="bottom", color=col, zorder=6)
        cx, cy = pts[i]
        ex = min(max(cx, rect[0] + min_gap), rect[2] - min_gap)
        ey = min(max(cy, rect[1] + min_gap), rect[3] - min_gap)
        vec = np.array([ex - cx, ey - cy], float)
        nv = np.linalg.norm(vec)
        if nv > radii_px[i] + 1.5:
            start = np.array([cx, cy]) + vec / nv * (radii_px[i] + 0.8)
            end = np.array([cx, cy]) + vec / nv * (nv - 1.0)
            s_d = inv.transform(start)
            e_d = inv.transform(end)
            ax.plot([s_d[0], e_d[0]], [s_d[1], e_d[1]], color="#6B6B6B", lw=0.45,
                    solid_capstyle="round", zorder=1.5, clip_on=False)
    return [result[i][0] for i in range(n)]
