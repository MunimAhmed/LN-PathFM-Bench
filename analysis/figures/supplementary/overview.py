"""Supplementary Figures S1 and S2: study overview and cohort.

  S1  schematic of the study: a cohort, b the 23 encoders, c biopsy-level split, d classification pipeline and
      adaptation strategies, e the analyses
  S2  development cohort and held-out test set: glomerulus class, centre (glomeruli) and the stain groups
      available in each biopsy

Both read results/cohort/biopsy_composition.csv (one row per biopsy: set, centre, glomeruli, proliferative glomeruli
and glomeruli per stain). The thumbnails in S1 are real held-out glomeruli that every pathology FM classified
correctly (results/cohort/overview_example_glomeruli.csv gives their HDF5 rows); S1 therefore needs
data/images_224_new.hdf5 (or the path in LNPFM_HDF5), which is not shared, and is skipped without it.

    python figures/supplementary/overview.py
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from common import DATA, HS, OUT, RESULTS, apply_style, save

HDF5 = Path(os.environ.get("LNPFM_HDF5", DATA / "images_224_new.hdf5"))
STAINS = ("H&E", "PAS", "Trichrome", "Jones silver")
STAIN_COLS = {"H&E": "he_glomeruli", "PAS": "pas_glomeruli", "Trichrome": "trichrome_glomeruli",
              "Jones silver": "jones_glomeruli"}
CENTRES = ("Cologne", "Stanford", "Chicago")
CENTRE_COL = {"Cologne": "#4F6D8A", "Stanford": "#C08A3E", "Chicago": "#7E9F6A"}


def stain_sets(bx):
    """Stain groups present in each biopsy."""
    return [{s for s in STAINS if r[STAIN_COLS[s]] > 0} for _, r in bx.iterrows()]


# ================================================================================================ S1
W, H = 183.0, 167.0
FS, FS_S, FS_T = 6.5, 5.8, 7.5
INK, MUTED, LINE = HS.INK, "#5A5A5A", "#4A4A4A"
FIRE, FIRE_IN, ICE = "#E4572E", "#F6B042", "#5B9BD5"
ENC_FROZEN, ENC_TRAIN = "#DCE6F2", "#F9D3C2"
P_C, NP_C = HS.PROLIF, "#8C8C8C"
FAM = {"fm": HS.PATH_FM, "vit": HS.VIT, "cnn": "#7A7A7A"}
GROUP = [("Performance", "#3F5E86", "#EEF2F8"), ("Adaptation and label efficiency", "#4F7F45", "#EEF5EC"),
         ("Stain and resolution", "#A9771F", "#FBF4E6"), ("Reliability", "#9A4436", "#F8ECEA"),
         ("Computational cost", "#2E6E73", "#EAF3F3")]

FMS = ["UNI2-h", "Virchow2", "H-Optimus-0", "Midnight", "CONCH", "GPFM", "mSTAR", "Phikon-v2", "Prov-GigaPath",
       "Hibou-L", "GloPath"]
VITS = ["ViT-Ti/16 (supervised)", "ViT-B/16 (MAE)", "ViT-L/16 (MAE)", "ViT-H/14 (MAE)", "ViT-g/14 (DINOv2)"]
CNNS = ["ResNet-18", "ResNet-101", "ResNet-152", "DenseNet-201", "EfficientNet-B0", "EfficientNet-B5",
        "MobileNetV3-Small"]

FIG = AX = None
D, IM = {}, {}


def load(bx, examples):
    test = bx.set == "Held-out test"
    per_c = bx.groupby("centre").size()
    D.update(stain_sets=stain_sets(bx), n=int(bx.glomeruli.sum()), n_p=int(bx.proliferative.sum()), b=len(bx),
             dev_b=int((~test).sum()), te_b=int(test.sum()), centres=[(c, int(per_c[c])) for c in CENTRES])
    import h5py
    with h5py.File(HDF5, "r") as f:
        for (st, c), g in examples.groupby(["stain", "y_true"]):
            IM[(st, c)] = [f["images"][i] for i in g.sort_values("draw").hdf5_index]


def im(st, c, k=0):
    return IM[(st, c)][k]


# ------------------------------------------------------------------------------------------ primitives
def mm_axes(x, y, w, h):
    return FIG.add_axes([x / W, y / H, w / W, h / H])


def t(x, y, s, **kw):
    kw.setdefault("fontsize", FS); kw.setdefault("color", INK)
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    return AX.text(x, y, s, **kw)


def frame(x, y, w, h, title, ec="#8C8C8C", fc="white", tc=INK, dashed=True, title_fs=FS_T):
    AX.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.0", fc=fc, ec=ec,
                                lw=0.8, ls=(0, (3, 2)) if dashed else "-", zorder=0))
    if title:
        t(x + w / 2, y + h - 3.2, title, fontsize=title_fs, fontweight="bold", color=tc)


def rbox(x, y, w, h, fc="white", ec=LINE, lw=0.6, r=1.0, z=2):
    AX.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def arrow(p0, p1, lw=1.2, color="#333333", ms=8):
    AX.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=6))


def image(img, x, y, s, edge="#7A7A7A", lw=0.5, circle=False, grid=0):
    a = mm_axes(x, y, s, s)
    h = a.imshow(img, interpolation="lanczos")
    a.set_xticks([]); a.set_yticks([]); a.patch.set_alpha(0)
    for sp in a.spines.values():
        sp.set_visible(not circle); sp.set_linewidth(lw); sp.set_edgecolor(edge)
    if circle:
        c = Circle((0.5, 0.5), 0.5, transform=a.transAxes)
        h.set_clip_path(c)
        a.add_patch(Circle((0.5, 0.5), 0.497, transform=a.transAxes, fc="none", ec=edge, lw=lw))
    if grid:
        n = img.shape[0]
        for k in range(1, grid):
            a.axhline(k * n / grid - 0.5, color="white", lw=0.6); a.axvline(k * n / grid - 0.5, color="white", lw=0.6)
    return a


def flame(x, y, s=2.2):
    """Trainable marker: a small flame centred at (x, y)."""
    u = np.linspace(0, 2 * np.pi, 80)
    px = 0.42 * np.sin(u) * np.abs(np.sin(u / 2)) ** 1.3       # teardrop with the tip at the top
    py = 0.5 * np.cos(u)
    for scale, c, dy in ((1.0, FIRE, 0.0), (0.52, FIRE_IN, -0.22)):
        AX.add_patch(Polygon(np.c_[x + px * s * scale, y + (dy + py * scale) * s], closed=True, fc=c, ec="none",
                             zorder=8))


def snow(x, y, s=2.2):
    """Frozen marker: a small snowflake centred at (x, y)."""
    r = s * 0.5
    for k in range(3):
        a = np.pi / 3 * k + np.pi / 2
        dx, dy = np.cos(a) * r, np.sin(a) * r
        AX.plot([x - dx, x + dx], [y - dy, y + dy], color=ICE, lw=0.8, solid_capstyle="round", zorder=8)
        for sgn in (1, -1):
            bx, by = x + sgn * dx * 0.62, y + sgn * dy * 0.62
            for b in (0.6, -0.6):
                aa = a + b + (0 if sgn > 0 else np.pi)
                AX.plot([bx, bx + np.cos(aa) * r * 0.3], [by, by + np.sin(aa) * r * 0.3], color=ICE, lw=0.6,
                        zorder=8)


def encoder(x, y, w, h, fc=ENC_FROZEN, label="Encoder", split=None, fs=FS_S):
    """Trapezoid encoder narrowing to the right; `split` in (0, 1) colours the right part as trained."""
    top_r, bot_r = y + h * 0.82, y + h * 0.18
    if split is None:
        AX.add_patch(Polygon([(x, y), (x, y + h), (x + w, top_r), (x + w, bot_r)], fc=fc, ec=LINE, lw=0.6, zorder=3))
    else:
        xs = x + w * split
        f = lambda xx: (y + (bot_r - y) * (xx - x) / w, y + h - (y + h - top_r) * (xx - x) / w)
        b0, t0 = f(xs)
        AX.add_patch(Polygon([(x, y), (x, y + h), (xs, t0), (xs, b0)], fc=ENC_FROZEN, ec="none", zorder=3))
        AX.add_patch(Polygon([(xs, b0), (xs, t0), (x + w, top_r), (x + w, bot_r)], fc=ENC_TRAIN, ec="none", zorder=3))
        AX.add_patch(Polygon([(x, y), (x, y + h), (x + w, top_r), (x + w, bot_r)], fc="none", ec=LINE, lw=0.6,
                             zorder=4))
    if label:
        t(x + w * 0.45, y + h / 2, label, fontsize=fs, fontweight="bold")


def head(x, y, w, h, fc=ENC_TRAIN, label="MLP\nhead"):
    rbox(x, y, w, h, fc=fc, ec=LINE, r=0.6, z=3)
    t(x + w / 2, y + h / 2, label, fontsize=FS_S - 0.3, linespacing=1.0)


def cylinder(x, y, w, h, c):
    e = h * 0.18
    AX.add_patch(Rectangle((x, y), w, h - e, fc=c, ec="none", zorder=2))
    AX.add_patch(Ellipse((x + w / 2, y), w, e * 2, fc=c, ec="none", zorder=2))
    AX.add_patch(Ellipse((x + w / 2, y + h - e), w, e * 2, fc=mpl.colors.to_hex(np.clip(np.array(
        mpl.colors.to_rgb(c)) * 1.18, 0, 1)), ec="white", lw=0.4, zorder=3))
    for k in (0.35, 0.65):
        AX.add_patch(mpl.patches.Arc((x + w / 2, y + (h - e) * k), w, e * 2, theta1=180, theta2=360, ec="white",
                                     lw=0.4, zorder=3))


def network(x, y, s, color):
    """Graph overlay drawn in its own axes on top of an image at (x, y, s)."""
    a = mm_axes(x, y, s, s); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
    pts = [(0.5 + 0.32 * np.cos(t_), 0.5 + 0.32 * np.sin(t_)) for t_ in np.linspace(0, 2 * np.pi, 7)[:-1]]
    pts.append((0.5, 0.5))
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (2, 6), (4, 6), (1, 3), (3, 5)]
    for i, j in edges:
        a.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=color, lw=0.8)
    for p in pts:
        a.add_patch(Circle(p, 0.07, fc="white", ec=color, lw=0.8, zorder=3))


def landscape(x, y, s):
    rbox(x, y, s, s, fc="#DCE9F3", ec="#8A8A8A", lw=0.4, r=0.3, z=3)
    AX.add_patch(Circle((x + s * 0.72, y + s * 0.72), s * 0.12, fc="#E8B84A", ec="none", zorder=4))
    AX.add_patch(Polygon([(x, y), (x + s * 0.38, y + s * 0.55), (x + s * 0.62, y + s * 0.3), (x + s * 0.8, y + s * 0.45),
                          (x + s, y + s * 0.2), (x + s, y)], fc="#7FA36B", ec="none", zorder=4))


def conv_icon(x, y, s, c):
    for k in range(4):
        d = k * s * 0.13
        sz = s * (0.8 - k * 0.13)
        AX.add_patch(Rectangle((x + d, y + d * 0.6), sz, sz, fc="white", ec=c, lw=0.7, zorder=3 + k))


def mark(x, y, ok, s=1.3):
    if ok:
        AX.plot([x - s * 0.5, x - s * 0.1, x + s * 0.6], [y, y - s * 0.45, y + s * 0.5], color="#3C8C5A", lw=1.0,
                solid_capstyle="round", zorder=9)
    else:
        for d in (1, -1):
            AX.plot([x - s * 0.45, x + s * 0.45], [y - d * s * 0.45, y + d * s * 0.45], color="#C0392B", lw=1.0,
                    solid_capstyle="round", zorder=9)


def letter(x, y, s):
    AX.text(x, y, s, fontsize=8, fontweight="bold", color=INK, ha="left", va="baseline")


# ------------------------------------------------------------------------------------------ a: cohort
def panel_cohort(x, y, w, h):
    """Dataset summary: pie charts of centres (biopsies) and of the two classes (glomeruli), and a Venn
    diagram of the stain groups available in each biopsy."""
    frame(x, y, w, h, "Lupus nephritis cohort")
    ccol = {"Cologne": "#4F6D8A", "Stanford": "#C08A3E", "Chicago": "#7E9F6A"}
    # a1: centres (biopsies)
    d = 12.5
    py = y + h - 9.0 - d
    names = [n for n, _ in D["centres"]]
    nb = [b_ for _, b_ in D["centres"]]
    a = mm_axes(x + 5.5, py, d, d)
    a.pie(nb, colors=[ccol[n] for n in names], startangle=90, counterclock=False,
          wedgeprops=dict(linewidth=0.6, edgecolor="white"))
    a.set_aspect("equal"); a.axis("off")
    t(x + 5.5 + d / 2, py + d + 1.6, "Centres (biopsies)", fontsize=FS_S, fontweight="bold")
    for k, (n, b_) in enumerate(D["centres"]):
        ly = py + d - 2.5 - k * 3.4
        AX.add_patch(Rectangle((x + 18.9, ly - 0.9), 1.8, 1.8, fc=ccol[n], ec="none", zorder=3))
        t(x + 21.3, ly, f"{n} {b_}", fontsize=FS_S - 0.6, ha="left")
    # a2: classes (glomeruli)
    a = mm_axes(x + 33.0, py, d, d)
    n_np = D["n"] - D["n_p"]
    a.pie([D["n_p"], n_np], colors=[P_C, "#C9C9C9"], startangle=90, counterclock=False,
          wedgeprops=dict(linewidth=0.6, edgecolor="white"))
    a.set_aspect("equal"); a.axis("off")
    t(x + 33.0 + d / 2, py + d + 1.6, "Glomeruli", fontsize=FS_S, fontweight="bold")
    t(x + 33.0 + d + 0.6, py + d - 3.2, f"P {D['n_p']:,}\n({100 * D['n_p'] / D['n']:.1f}%)", fontsize=FS_S - 0.6,
      ha="left", color=P_C)
    t(x + 33.0 + d + 0.6, py + 2.8, f"NP {n_np:,}\n({100 * n_np / D['n']:.1f}%)", fontsize=FS_S - 0.6, ha="left",
      color=MUTED)
    # a3: Venn diagram of stain groups per biopsy (classic four-ellipse layout; empty regions left blank)
    sets = ("H&E", "PAS", "Trichrome", "Jones silver")
    scol = ("#D25A93", "#8250A6", "#2F78B5", "#4F4F4F")
    vh = py - y - 4.5
    vw = w - 2.0
    v = mm_axes(x + 1.0, y + 3.0, vw, vh)
    v.set_xlim(-0.02, 1.02); v.set_ylim(0.04, 0.96); v.axis("off")
    geo = ((0.350, 0.400, 140), (0.450, 0.500, 140), (0.544, 0.500, 40), (0.644, 0.400, 40))
    for (cx, cy, ang), c in zip(geo, scol):
        v.add_patch(Ellipse((cx, cy), 0.72, 0.45, angle=ang, fc=c, ec="none", alpha=0.14, zorder=1))
    for (cx, cy, ang), c in zip(geo, scol):
        v.add_patch(Ellipse((cx, cy), 0.72, 0.45, angle=ang, fc="none", ec=c, lw=1.0, zorder=2))
    pos = {"1000": (0.14, 0.42), "0100": (0.32, 0.72), "0010": (0.68, 0.72), "0001": (0.85, 0.42),
           "1100": (0.23, 0.59), "1010": (0.29, 0.30), "1001": (0.50, 0.17), "0110": (0.50, 0.66),
           "0101": (0.71, 0.30), "0011": (0.77, 0.59), "1110": (0.35, 0.50), "1101": (0.61, 0.24),
           "1011": (0.39, 0.24), "0111": (0.65, 0.50), "1111": (0.50, 0.40)}
    for key, (px, py_) in pos.items():
        want = {sname for sname, bit in zip(sets, key) if bit == "1"}
        n = sum(1 for st in D["stain_sets"] if st == want)
        if not n:
            continue
        if key == "1111":
            v.text(px, py_ + 0.025, str(n), ha="center", va="center", fontsize=FS + 2.0, fontweight="bold",
                   color=INK, zorder=4)
            v.text(px, py_ - 0.075, "all four", ha="center", va="center", fontsize=FS_S - 0.8, color=MUTED, zorder=4)
        else:
            v.text(px, py_, str(n), ha="center", va="center", fontsize=FS_S, color=INK, zorder=4)
    # set names in the corner next to each ellipse, with the number of biopsies that have the stain
    corners = ((0.02, 0.10, "left"), (0.06, 0.90, "left"), (0.94, 0.90, "right"), (0.98, 0.10, "right"))
    for (lx, ly, ha), sname, c in zip(corners, sets, scol):
        nb_ = sum(1 for st in D["stain_sets"] if sname in st)
        v.text(lx, ly, f"{sname} ({nb_})", ha=ha, va="center", fontsize=FS_S - 0.2, color=c, fontweight="bold",
               zorder=4)
    t(x + w / 2, y + 1.6, f"Stain groups per biopsy (number of biopsies; {D['b']} in total)", fontsize=FS_S - 0.3, color=MUTED)


# ------------------------------------------------------------------------------------------ b: model pool
def panel_models(x, y, w, h):
    frame(x, y, w, h, "Model pool (23 pretrained encoders)")
    cw = (w - 4.0) / 3
    groups = [("Pathology FMs", FMS, "fm"), ("Natural-image ViTs", VITS, "vit"), ("ImageNet CNNs", CNNS, "cnn")]
    for gi, (gname, names, key) in enumerate(groups):
        gx = x + 2.0 + gi * cw
        c = FAM[key]
        ic = 8.0
        icx = gx + cw / 2 - ic / 2
        icy = y + h - 15.0
        if key == "fm":
            image(im("PAS", 1, 1), icx, icy, ic, circle=True, edge=c, lw=0.9)
            network(icx, icy, ic, c)
        elif key == "vit":
            landscape(icx, icy, ic)
            for k in range(1, 3):
                AX.plot([icx + k * ic / 3] * 2, [icy, icy + ic], color="white", lw=0.6, zorder=5)
                AX.plot([icx, icx + ic], [icy + k * ic / 3] * 2, color="white", lw=0.6, zorder=5)
        else:
            conv_icon(icx, icy, ic, c)
        t(gx + cw / 2, icy - 2.2, f"{gname} ({len(names)})", fontsize=FS_S + 0.2, fontweight="bold", color=c)
        for k, n in enumerate(names):
            t(gx + cw / 2, icy - 5.0 - k * 2.2, n, fontsize=FS_S - 0.4)


# ------------------------------------------------------------------------------------------ c: protocol
def panel_protocol(x, y, w, h):
    frame(x, y, w, h, "Biopsy-level split")
    bw = w - 8.0
    bx = x + 4.0
    # biopsies as dots, coloured by partition
    pitch = bw / 13
    for k in range(78):
        r_, c_ = divmod(k, 13)
        test = k >= 66
        AX.add_patch(Circle((bx + pitch / 2 + c_ * pitch, y + h - 9.5 - r_ * pitch * 0.95), pitch * 0.36,
                            fc="#3A3A3A" if test else "#B4B4B4", ec="none", zorder=3))
    yb = y + h - 9.5 - 6 * pitch * 0.95 - 1.0
    t(bx, yb, f"● Development ({D['dev_b']})", ha="left", fontsize=FS_S, color="#8C8C8C")
    t(bx + bw, yb, f"Test ({D['te_b']}) ●", ha="right", fontsize=FS_S, color="#3A3A3A")
    # development folds -> train / validate; test -> evaluate only
    fy = y + 9.0
    for i in range(5):
        AX.add_patch(Rectangle((bx + i * bw * 0.62 / 5, fy), bw * 0.62 / 5 - 0.5, 3.0,
                               fc="#E3B8A6" if i == 2 else "#C9C9C9", ec="none", zorder=3))
    t(bx + bw * 0.31, fy - 1.8, "5 folds: train / validate", fontsize=FS_S - 0.3)
    AX.add_patch(Rectangle((bx + bw * 0.7, fy), bw * 0.3, 3.0, fc="#3A3A3A", ec="none", zorder=3))
    t(bx + bw * 0.85, fy - 1.8, "evaluate", fontsize=FS_S - 0.3)
    t(x + w / 2, y + 2.4, "Proliferative vs non-proliferative", fontsize=FS_S - 0.2, fontweight="bold")


# ------------------------------------------------------------------------------------------ d: pipeline + adaptation
def panel_adaptation(x, y, w, h):
    frame(x, y, w, h, "")
    # classification pipeline: transformers (patch tokens) and CNNs (whole image) share only the task
    t(x + 36.0, y + h - 3.2, "Classification pipeline", fontsize=FS_T, fontweight="bold")
    s = 9.5
    rows = [(y + h - 13.5, "FMs and ViTs: patch tokens", 4, "trf"), (y + 8.0, "CNNs: whole image", 0, "cnn")]
    ends = []
    for cy, lab, grid, kind in rows:
        t(x + 3.0, cy + s / 2 + 1.6, lab, fontsize=FS_S - 0.4, ha="left",
          color=FAM["vit"] if kind == "trf" else FAM["cnn"], fontweight="bold")
        image(im("PAS", 1, 2), x + 3.0, cy - s / 2, s, grid=grid)
        arrow((x + 13.2, cy), (x + 16.0, cy))
        if kind == "trf":
            encoder(x + 16.4, cy - 5.5, 13.0, 11.0, label="Encoder", fs=FS_S - 0.4)
            for k in range(4):                                   # embedding (one vector per image)
                rbox(x + 33.0, cy + 3.3 - k * 2.2, 2.6, 1.8, fc="#ECECEC", ec="#8A8A8A", lw=0.4, r=0.3)
            head(x + 39.2, cy - 4.5, 7.0, 9.0, label="MLP\nhead")
        else:
            conv_icon(x + 17.5, cy - 4.6, 9.0, FAM["cnn"])
            t(x + 23.0, cy - 6.4, "Conv. layers", fontsize=FS_S - 0.8, color=MUTED)
            for k in range(4):                                   # pooled feature vector
                rbox(x + 33.0, cy + 3.3 - k * 2.2, 2.6, 1.8, fc="#ECECEC", ec="#8A8A8A", lw=0.4, r=0.3)
            head(x + 39.2, cy - 3.5, 7.0, 7.0, label="Linear\nhead")
        arrow((x + 30.0, cy), (x + 32.6, cy))
        arrow((x + 36.0, cy), (x + 38.8, cy))
        ends.append((x + 46.4, cy))
    my = (rows[0][0] + rows[1][0]) / 2
    for ex_, ey_ in ends:
        arrow((ex_ + 0.3, ey_), (x + 51.6, my + (1.2 if ey_ > my else -1.2)), lw=0.8, ms=6)
    for k, (lab, v, c) in enumerate((("Proliferative", 0.8, P_C), ("Non-proliferative", 0.2, NP_C))):
        yy = my + 4.0 - k * 6.4
        t(x + 52.6, yy, lab, fontsize=FS_S - 0.5, fontweight="bold", color=c, ha="left")
        AX.add_patch(Rectangle((x + 52.6, yy - 3.0), 12.0 * v, 1.6, fc=c, ec="none", zorder=3))
    AX.plot([x + 72.5, x + 72.5], [y + 3.0, y + h - 3.0], color="#C9C9C9", lw=0.6, ls=(0, (3, 2)))
    # adaptation alternatives
    ax0 = x + 75.0
    t(ax0 + (x + w - ax0) / 2 - 12.0, y + h - 3.2, "Model adaptation", fontsize=FS_T,
      fontweight="bold")
    lx = ax0 + (x + w - ax0) / 2 + 3.0                        # icon legend
    flame(lx, y + h - 3.2, s=2.4)
    t(lx + 1.8, y + h - 3.2, "trained", fontsize=FS_S, ha="left")
    snow(lx + 13.0, y + h - 3.2, s=2.4)
    t(lx + 14.8, y + h - 3.2, "frozen", fontsize=FS_S, ha="left")
    specs = [("Frozen encoder", "head only", "frozen"), ("Partial fine-tuning", "last N blocks", "partial"),
             ("Full fine-tuning", "all blocks", "full"), ("Selective tuning", "LayerNorm, BitFit", "selective"),
             ("Low-rank adapters", "LoRA, DoRA", "lowrank")]
    cw = (x + w - ax0 - 1.0) / len(specs)
    for i, (lab, sub, kind) in enumerate(specs):
        ex = ax0 + i * cw + 1.0
        ey = y + 11.5
        ew, eh = cw - 9.2, 15.0
        fc = ENC_TRAIN if kind == "full" else ENC_FROZEN
        encoder(ex, ey, ew, eh, fc=fc, label="", split=0.55 if kind == "partial" else None)
        head(ex + ew + 0.9, ey + 3.5, 5.8, 8.0, label="Head")
        flame(ex + ew + 3.8, ey + eh + 1.0)
        if kind == "full":
            flame(ex + ew * 0.45, ey + eh / 2, s=2.8)
        elif kind == "partial":
            snow(ex + ew * 0.24, ey + eh / 2)
            flame(ex + ew * 0.78, ey + eh / 2)
        else:
            snow(ex + ew * 0.45, ey + eh / 2)
        if kind == "selective":                                  # existing norm / bias parameters trained
            for xi in np.linspace(ex + ew * 0.12, ex + ew * 0.9, 5):
                f = (xi - ex) / ew
                y_lo = ey + (eh * 0.18) * f
                y_hi = ey + eh - (eh * 0.18) * f
                AX.plot([xi, xi], [y_lo + 0.3, y_hi - 0.3], color=FIRE, lw=0.9, alpha=0.85, zorder=6)
            AX.add_patch(Rectangle((ex + ew * 0.3, ey + eh / 2 - 1.6), ew * 0.3, 3.2, fc=ENC_FROZEN, ec="none",
                                   zorder=7))
            snow(ex + ew * 0.45, ey + eh / 2)
        if kind == "lowrank":                                    # new low-rank matrices A and B
            ax_, ay = ex + ew * 0.45, ey + eh + 3.2
            AX.add_patch(Polygon([(ax_ - 2.2, ay + 2.0), (ax_ + 2.2, ay + 2.0), (ax_ + 0.5, ay), (ax_ - 0.5, ay)],
                                 fc=ENC_TRAIN, ec=LINE, lw=0.5, zorder=5))
            AX.add_patch(Polygon([(ax_ - 0.5, ay), (ax_ + 0.5, ay), (ax_ + 2.2, ay - 2.0), (ax_ - 2.2, ay - 2.0)],
                                 fc=ENC_TRAIN, ec=LINE, lw=0.5, zorder=5))
            t(ax_ + 3.0, ay + 1.0, "A", fontsize=FS_S - 0.6, ha="left")
            t(ax_ + 3.0, ay - 1.0, "B", fontsize=FS_S - 0.6, ha="left")
        t(ex + (ew + 5.8) / 2, y + 8.0, lab, fontsize=FS_S - 0.4, fontweight="bold")
        t(ex + (ew + 5.8) / 2, y + 5.6, sub, fontsize=FS_S - 0.5, color=MUTED, va="top")


# ------------------------------------------------------------------------------------------ e: analyses
def p_benchmark(x, y, w, h):
    hts = [0.95, 0.88, 0.82, 0.72, 0.66, 0.58]
    cols = [FAM["fm"]] * 3 + [FAM["vit"]] * 2 + [FAM["cnn"]]
    bw = w / (len(hts) + 1)
    for i, (v, c) in enumerate(zip(hts, cols)):
        AX.add_patch(Rectangle((x + bw * (i + 0.5), y), bw * 0.7, v * h, fc=c, ec="none", zorder=3))



def p_classwise(x, y, w, h):
    s = min(h - 5.4, w / 2 - 1.5)
    for i, c in enumerate((1, 0)):
        gx = x + w / 2 - s - 0.8 + i * (s + 1.6)
        image(im("Trichrome", c, 0), gx, y + 5.4, s, edge=P_C if c else NP_C, lw=0.9 if c else 0.5)
        t(gx + s / 2, y + 4.6, "Proliferative" if c else "Non-\nproliferative", fontsize=FS_S - 0.6, va="top", linespacing=1.0, color=P_C if c else NP_C, fontweight="bold")


def p_pretraining(x, y, w, h):
    s = h * 0.42
    for i in range(2):
        gx = x + w * 0.12 + i * w * 0.5
        if i == 0:
            image(im("H&E", 1, 1), gx, y + h - s, s)
        else:
            landscape(gx, y + h - s, s)
        arrow((gx + s / 2, y + h - s - 0.4), (gx + s / 2, y + h - s - 2.6), lw=0.6, ms=5)
        encoder(gx - 0.6, y, s + 1.4, h - s - 3.2, fc="#E6DDEB" if i == 0 else "#DCE9F3", label="")
    t(x + w / 2, y + (h - s) / 2 - 0.5, "=", fontsize=7, color=MUTED)


def p_depth(x, y, w, h):
    for i, sp in enumerate((None, 0.75, 0.5, 0.0)):
        ex = x + i * w / 4 + 0.6
        encoder(ex, y, w / 4 - 1.6, h, fc=ENC_FROZEN, label="", split=sp if sp is not None else None)
        if sp == 0.0:
            encoder(ex, y, w / 4 - 1.6, h, fc=ENC_TRAIN, label="")


def p_adaptation(x, y, w, h):
    for i, (fc, v) in enumerate(((ENC_FROZEN, 0.2), (ENC_FROZEN, 0.35), (ENC_FROZEN, 0.55), (ENC_TRAIN, 1.0))):
        bx = x + i * w / 4 + 1.0
        AX.add_patch(Rectangle((bx, y), w / 4 - 2.0, h * 0.25 + h * 0.7 * v, fc=ENC_TRAIN if i == 3 else "#E8C9BC",
                               ec="none", zorder=3))
    flame(x + w * 0.88, y + h + 0.6, s=1.8)


def p_fewshot(x, y, w, h):
    """Growing piles of whole glomerulus images (1, 4, many), each card edged in its class colour, so the icon
    reads as more labelled examples rather than one image cut into patches."""
    decks, gap, fx, fy = (1, 4, 8), 1.3, 0.07, 0.13   # stacked cards step mostly upwards, keeping the cards large
    s = min((w - 2 * gap) / (3 + fx * sum(k - 1 for k in decks)), (h - 2.6) / (1 + fy * (max(decks) - 1)))
    dx, dy = fx * s, fy * s
    cx = x + (w - 3 * s - dx * sum(k - 1 for k in decks) - 2 * gap) / 2
    for k in decks:
        for i in range(k):                         # back card first, so the front card is drawn on top
            o, c = k - 1 - i, (i + k) % 2
            image(im("PAS", c, (i + k) % len(IM[("PAS", c)])), cx + o * dx, y + 2.6 + o * dy, s,
                  edge=P_C if c else NP_C, lw=0.6)
        cx += s + (k - 1) * dx + gap
    t(x + w / 2, y + 0.5, "1 → 32 per class", fontsize=FS_S - 0.5, color=MUTED)


def p_data(x, y, w, h):
    gw = w / 4
    for i, n_on in enumerate((1, 3, 5, 10)):
        for k in range(10):
            r_, c_ = divmod(k, 2)
            AX.add_patch(Circle((x + i * gw + gw / 2 - 0.85 + c_ * 1.7, y + h - 1.0 - r_ * 1.7), 0.6,
                                fc="#5E5E5E" if k < n_on else "#E2E2E2", ec="none", zorder=3))
    t(x + w / 2, y + 0.5, "10 → 100% biopsies", fontsize=FS_S - 0.5, color=MUTED)


def p_stain(x, y, w, h):
    s = (h - 0.8) / 2
    for i, st in enumerate(("H&E", "PAS", "Trichrome", "Jones silver")):
        r_, c_ = divmod(i, 2)
        image(im(st, 0, 1), x + w / 2 - s - 0.4 + c_ * (s + 0.8), y + h - (r_ + 1) * s - r_ * 0.8, s, lw=0.3)


def p_resolution(x, y, w, h):
    img = im("Jones silver", 1, 0)
    k = min(1.0, (w - 2.0) / (h * (0.45 + 0.66 + 0.88)))
    sizes = (h * 0.45 * k, h * 0.66 * k, h * 0.88 * k)
    cx = x + (w - sum(sizes) - 2.0) / 2
    for s, lab in zip(sizes, ("224", "384", "512")):
        image(img, cx, y + h - s, s, lw=0.3)
        t(cx + s / 2, y + h - s - 1.4, lab, fontsize=FS_S - 0.5, color=MUTED)
        cx += s + 1.0


def p_uncertainty(x, y, w, h):
    """Monte Carlo dropout: T stochastic passes through the head give a distribution of predictions."""
    c = GROUP[3][1]
    cw, ch = w * 0.42, h * 0.72
    cx0, cy0 = x + 0.5, y + h * 0.16
    for k in (2, 1, 0):                                   # stacked cards = repeated passes
        rbox(cx0 + k * 1.3, cy0 + k * 1.3, cw, ch, fc="white", ec="#C9A9A2", lw=0.5, r=0.5, z=3 + (2 - k))
    cols = [3, 3, 2]
    pos = [[(cx0 + cw * (0.2 + 0.3 * li), cy0 + ch * (0.5 + (k - (m - 1) / 2) * 0.27)) for k in range(m)]
           for li, m in enumerate(cols)]
    dropped = {(0, 1), (1, 0)}
    for a_, b_ in zip(pos[:-1], pos[1:]):
        for i, node_a in enumerate(a_):
            for j, node_b in enumerate(b_):
                if (pos.index(a_), i) not in dropped and (pos.index(b_), j) not in dropped:
                    AX.plot([node_a[0], node_b[0]], [node_a[1], node_b[1]], color="#D9C4C0", lw=0.35, zorder=6)
    for li, layer in enumerate(pos):
        for k, (px, py) in enumerate(layer):
            off = (li, k) in dropped
            AX.add_patch(Circle((px, py), 0.8, fc="white" if off else c, ec="#B5A5A2" if off else c, lw=0.5,
                                ls=(0, (1, 1)) if off else "-", zorder=7))
    t(cx0 + cw / 2 + 1.3, y + 0.8, "T passes", fontsize=FS_S - 0.6, color=MUTED)
    ax_ = x + w * 0.52
    arrow((ax_ - 0.2, cy0 + ch / 2), (ax_ + 2.2, cy0 + ch / 2), lw=0.6, ms=5)
    # histogram of the T predicted probabilities
    a = mm_axes(ax_ + 2.8, cy0, w - (ax_ + 2.8 - x), ch)
    a.bar([0.55, 0.65, 0.75, 0.85, 0.95], [1, 3, 5, 4, 2], width=0.09, color=c, alpha=0.8)
    a.set_xlim(0, 1); a.set_ylim(0, 6); a.set_xticks([]); a.set_yticks([])
    for k, sp in a.spines.items():
        sp.set_visible(k == "bottom"); sp.set_linewidth(0.5); sp.set_color(LINE)
    a.patch.set_alpha(0)
    t(ax_ + 2.8 + (w - (ax_ + 2.8 - x)) / 2, y + 0.8, "p(proliferative)", fontsize=FS_S - 0.6, color=MUTED)


def p_ensembles(x, y, w, h):
    for i, c in enumerate((FAM["fm"], "#9C7AAE", "#C3AFCD")):
        ex = x + w / 2 - 6.6 + i * 4.6
        encoder(ex, y + h - 7.0, 3.6, 7.0, fc=c, label="")
        arrow((ex + 1.8, y + h - 7.4), (x + w / 2 + (i - 1) * 0.8, y + 4.2), lw=0.5, ms=4, color="#8A8A8A")
    AX.add_patch(Circle((x + w / 2, y + 2.4), 1.8, fc="white", ec=FAM["fm"], lw=0.8, zorder=7))
    t(x + w / 2, y + 2.4, "Σ", fontsize=6.5, color=FAM["fm"], zorder=10)


def p_cost(x, y, w, h):
    """Inference cost: a stopwatch beside a GPU and a CPU chip (time per image and per biopsy on each)."""
    c = GROUP[4][1]
    r = min(h * 0.36, w * 0.24)
    cx, cy = x + r + 0.6, y + h * 0.52
    AX.add_patch(Rectangle((cx - 0.7, cy + r + 0.1), 1.4, 1.0, fc=c, ec="none", zorder=3))       # crown
    AX.add_patch(Circle((cx, cy), r, fc="white", ec=c, lw=0.9, zorder=3))
    for k in range(12):                                                                          # ticks
        a_ = 2 * np.pi * k / 12
        AX.plot([cx + np.cos(a_) * r * 0.78, cx + np.cos(a_) * r * 0.92],
                [cy + np.sin(a_) * r * 0.78, cy + np.sin(a_) * r * 0.92], color=c, lw=0.5, zorder=4)
    AX.add_patch(Polygon([(cx, cy), (cx, cy + r * 0.85), (cx + r * 0.85 * np.sin(np.pi / 3), cy + r * 0.85 * 0.5)],
                         closed=True, fc=c, ec="none", alpha=0.25, zorder=3.5))                  # elapsed
    AX.plot([cx, cx + r * 0.62 * np.sin(np.pi / 3)], [cy, cy + r * 0.62 * 0.5], color=INK, lw=0.8, zorder=5)
    AX.add_patch(Circle((cx, cy), 0.35, fc=INK, ec="none", zorder=6))
    # chips
    s_ = min(h * 0.30, (w - 2 * r - 2.6) * 0.62)
    chx = x + 2 * r + 2.6
    for k, (lab, fc) in enumerate((("GPU", c), ("CPU", "#9DB8BA"))):
        chy = y + h * 0.56 - k * (s_ + 2.2)
        for j in range(3):                                                                       # pins
            for side in (-1, 1):
                px = chx + s_ * (0.25 + 0.25 * j)
                AX.plot([px, px], [chy + (s_ if side > 0 else 0), chy + (s_ + 0.6 if side > 0 else -0.6)],
                        color="#7A7A7A", lw=0.5, zorder=3)
        rbox(chx, chy, s_, s_, fc=fc, ec=LINE, lw=0.5, r=0.3, z=4)
        t(chx + s_ / 2, chy + s_ / 2, lab, fontsize=FS_S - 1.2, color="white", fontweight="bold", zorder=6)
    t(x + w / 2, y + 0.5, "time · memory", fontsize=FS_S - 0.5, color=MUTED)


ANALYSES = [                     # (group, tiles); first row five tiles, second row seven
    (0, [("Model ranking", p_benchmark), ("Class-wise", p_classwise), ("Pretraining source", p_pretraining)]),
    (3, [("Model uncertainty", p_uncertainty), ("Ensembles", p_ensembles)]),
    (1, [("Fine-tuning depth", p_depth), ("Adaptation", p_adaptation), ("Few-shot", p_fewshot),
         ("Data efficiency", p_data)]),
    (2, [("Stain", p_stain), ("Resolution", p_resolution)]),
    (4, [("Inference cost", p_cost)]),
]


def panel_analyses(x, y, w, h):
    gap = 3.0
    gh = (h - gap) / 2
    rows = [ANALYSES[:2], ANALYSES[2:]]
    for r_, row in enumerate(rows):
        n_row = sum(len(tiles) for _, tiles in row)
        tw = (w - gap * (len(row) - 1) - 6.0 * len(row)) / n_row
        gx = x
        gy = y + (1 - r_) * (gh + gap)
        for gi, tiles in row:
            name, ec, fc = GROUP[gi]
            gw = len(tiles) * tw + 6.0
            frame(gx, gy, gw, gh, name, ec=ec, fc=fc, tc=ec)
            for i, (lab, fn) in enumerate(tiles):
                tx = gx + 3.0 + i * tw
                fn(tx + 2.0, gy + 6.5, tw - 4.0, gh - 13.5)
                t(tx + tw / 2, gy + 3.2, lab, fontsize=FS_S + 0.2, fontweight="bold")
            gx += gw + gap


def fig_overview(bx, examples):
    global FIG, AX
    load(bx, examples)
    FIG = plt.figure(figsize=(W * HS.MM, H * HS.MM))
    AX = FIG.add_axes([0, 0, 1, 1])
    AX.set_xlim(0, W)
    AX.set_ylim(0, H)
    AX.axis("off")
    top_y, top_h = 111.0, 52.0
    letter(1.0, top_y + top_h + 0.6, "a")
    panel_cohort(1.0, top_y, 56.0, top_h)
    arrow((57.6, top_y + top_h / 2), (61.0, top_y + top_h / 2))
    letter(61.6, top_y + top_h + 0.6, "b")
    panel_models(61.6, top_y, 76.0, top_h)
    arrow((138.2, top_y + top_h / 2), (141.6, top_y + top_h / 2))
    letter(142.2, top_y + top_h + 0.6, "c")
    panel_protocol(142.2, top_y, 40.0, top_h)
    letter(1.0, 106.6, "d")
    panel_adaptation(1.0, 70.0, 181.2, 36.0)
    letter(1.0, 65.6, "e")
    t(91.0, 66.4, "Benchmark analyses (evaluated on the held-out test set)", fontsize=FS_T + 0.3, fontweight="bold")
    panel_analyses(1.0, 0.8, 181.2, 62.8)
    # full page, not trimmed: the panel frames run to the edges
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.savefig(OUT / "figS01_study_overview.pdf", facecolor="white")
    FIG.savefig(OUT / "figS01_study_overview.png", dpi=600, facecolor="white")
    plt.close(FIG)
    print("wrote", OUT / "figS01_study_overview.pdf")


# ================================================================================================ S2
FS_LAB = 6.8
VENN_GEO = ((0.350, 0.400, 140), (0.450, 0.500, 140), (0.544, 0.500, 40), (0.644, 0.400, 40))
VENN_POS = {"1000": (0.14, 0.42), "0100": (0.32, 0.72), "0010": (0.68, 0.72), "0001": (0.85, 0.42),
            "1100": (0.23, 0.59), "1010": (0.29, 0.30), "1001": (0.50, 0.17), "0110": (0.50, 0.66),
            "0101": (0.71, 0.30), "0011": (0.77, 0.59), "1110": (0.35, 0.50), "1101": (0.61, 0.24),
            "1011": (0.39, 0.24), "0111": (0.65, 0.50), "1111": (0.50, 0.40)}


def _mm(fig, l, b, w, h):
    W, H = fig.get_size_inches() / HS.MM
    return fig.add_axes([l / W, b / H, w / W, h / H])


def _venn(ax, sets, title):
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.04, 0.96)
    ax.axis("off")
    for (cx, cy, ang), sn in zip(VENN_GEO, STAINS):
        c = HS.STAIN_COLOR[sn]
        ax.add_patch(Ellipse((cx, cy), 0.72, 0.45, angle=ang, fc=c, ec="none", alpha=0.14, zorder=1))
        ax.add_patch(Ellipse((cx, cy), 0.72, 0.45, angle=ang, fc="none", ec=c, lw=1.0, zorder=2))
    for key, (px, py) in VENN_POS.items():
        want = {sn for sn, bit in zip(STAINS, key) if bit == "1"}
        n = sum(1 for st in sets if st == want)
        if n:
            ax.text(px, py, str(n), ha="center", va="center", fontsize=FS_LAB + (1.5 if key == "1111" else 0),
                    fontweight="bold" if key == "1111" else "normal", color=HS.INK, zorder=4)
    for (lx, ly, ha), sn in zip(((0.02, 0.10, "left"), (0.06, 0.90, "left"), (0.94, 0.90, "right"),
                                 (0.98, 0.10, "right")), STAINS):
        nb = sum(1 for st in sets if sn in st)
        ax.text(lx, ly, f"{sn} ({nb})", ha=ha, va="center", fontsize=FS_LAB - 0.4, color=HS.STAIN_COLOR[sn],
                fontweight="bold")
    ax.set_title(title, fontsize=FS_LAB, pad=2)


def _pie(ax, vals, cols, labels, title):
    tot = sum(vals)
    ax.pie(vals, colors=cols, startangle=90, counterclock=False, wedgeprops=dict(linewidth=0.8, edgecolor="white"))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=FS_LAB, pad=2)
    return [f"{l}: {v:,} ({100 * v / tot:.1f}%)" for l, v in zip(labels, vals)]


def fig_dataset(bx):
    fig = plt.figure(figsize=(HS.WIDTH_DOUBLE, 132 * HS.MM))
    W, H = fig.get_size_inches() / HS.MM
    for j, (name, key) in enumerate((("Development cohort", "Development"), ("Held-out test set", "Held-out test"))):
        g = bx[bx.set == key]
        x0 = 6 + j * 92
        n = int(g.glomeruli.sum())
        fig.text((x0 + 42) / W, 127 / H, f"{name} ({len(g)} biopsies, {n:,} glomeruli)", ha="center",
                 va="center", fontsize=FS_LAB, fontweight="bold")
        a = _mm(fig, x0, 76, 38, 38)
        n1 = int(g.proliferative.sum())
        lab = _pie(a, [n1, n - n1], [HS.PROLIF, "#C9C9C9"], ["Proliferative", "Non-proliferative"], "Glomerulus class")
        for k, (t_, c) in enumerate(zip(lab, [HS.PROLIF, HS.MUTED])):
            a.text(0.5, -0.12 - k * 0.12, t_, transform=a.transAxes, ha="center", fontsize=FS_LAB - 0.8, color=c)
        b = _mm(fig, x0 + 46, 76, 38, 38)
        cs = [c for c in CENTRES if c in set(g.centre)]
        vals = [int(g.glomeruli[g.centre == c].sum()) for c in cs]
        lab = _pie(b, vals, [CENTRE_COL[c] for c in cs], cs, "Centre (glomeruli)")
        for k, (t_, c) in enumerate(zip(lab, cs)):
            b.text(0.5, -0.12 - k * 0.12, "■ ", transform=b.transAxes, ha="right", fontsize=FS_LAB - 0.8,
                   color=CENTRE_COL[c])
            b.text(0.5, -0.12 - k * 0.12, t_, transform=b.transAxes, ha="left", fontsize=FS_LAB - 0.8, color=HS.INK)
        _venn(_mm(fig, x0, 4, 84, 50), stain_sets(g), "Stain groups available per biopsy")
    for let, (x, y) in zip("abc", ((2, 116), (48, 116), (2, 58))):
        fig.text(x / W, y / H, let, fontsize=HS.FS_PANEL, fontweight="bold", va="top")
    save(fig, "figS02_dataset")


def main():
    apply_style()
    bx = pd.read_csv(RESULTS / "cohort" / "biopsy_composition.csv")
    fig_dataset(bx)
    if HDF5.exists():
        fig_overview(bx, pd.read_csv(RESULTS / "cohort" / "overview_example_glomeruli.csv"))
    else:
        print(f"S1 skipped: {HDF5} not found (the glomerulus images are not shared)")


if __name__ == "__main__":
    main()
