"""Supplementary Figures S16-S22: data efficiency (partial fine-tuning on 10-100% of the training biopsies).

  S16  pathology FM minus its size-matched natural-image ViT, by training size
  S17  ranking stability: rank of every encoder at each training size and Spearman correlation with the full-data rank
  S18  balanced accuracy with 4 against all 44 training biopsies
  S19  learning curves, one panel per encoder
  S20  balanced-accuracy heatmap, encoders x training size
  S21  balanced accuracy against the number of proliferative training glomeruli; the two 10% draws
  S22  validation balanced accuracy and training loss per epoch for four encoders

Inputs: results/data_efficiency/all_runs.csv (one row per run) and training_history.csv (per-epoch records of the
runs drawn in S22). The 100% points are the development-selected fold of the benchmark.

    python figures/supplementary/data_efficiency.py
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator, NullLocator
from scipy.stats import spearmanr

from common import HS, RESULTS, apply_style, save
from labels import label_orthogonal

FMS = ("uni2", "virchow2", "hoptimus", "midnight", "conch", "gpfm", "mstar", "phikon", "prov_gigapath", "hibou",
       "glopath")
REFS = ("vit_base_mae", "vit_large_baseline", "vit_huge_mae", "vit_giant_baseline")
FR = [10, 25, 50, 75, 100]
NBIO = {10: 4, 25: 11, 50: 22, 75: 33, 100: 44}
DE_METHOD = "partial"
INK = HS.INK
NAME = {"uni2": "UNI2-h", "virchow2": "Virchow2", "hoptimus": "H-Optimus-0", "midnight": "Midnight",
        "conch": "CONCH", "gpfm": "GPFM", "mstar": "mSTAR", "phikon": "Phikon-v2", "prov_gigapath": "Prov-GigaPath",
        "hibou": "Hibou-L", "glopath": "GloPath", "vit_base_mae": "ViT-B/16 (MAE)", "vit_large_baseline": "ViT-L/16 (MAE)",
        "vit_huge_mae": "ViT-H/14 (MAE)", "vit_giant_baseline": "ViT-g/14 (DINOv2)"}
FAMCOL = {m: (HS.PATH_FM if m in FMS else HS.VIT) for m in NAME}
DIV_CMAP = HS.DIV_CMAP
CURVE_COL = {10: "#56B4E9", 25: "#009E73", 50: "#D25A93", 75: "#40195A"}   # one hue per training size
PANEL_FACE, GRID = "#F2F2F2", "white"
FM_REF_PAIRS = [("conch", "vit_base_mae"), ("glopath", "vit_base_mae"), ("uni2", "vit_huge_mae"),
                ("virchow2", "vit_huge_mae"), ("gpfm", "vit_large_baseline"), ("mstar", "vit_large_baseline"),
                ("phikon", "vit_large_baseline"), ("hibou", "vit_large_baseline"), ("hoptimus", "vit_giant_baseline"),
                ("midnight", "vit_giant_baseline"), ("prov_gigapath", "vit_giant_baseline")]


def show(m):
    return HS.model_name(NAME[m])


def mean_table(df, col="ba"):
    """Mean over runs (the two 10% draws) for every model, method and training size."""
    return df.groupby(["model", "method", "frac"])[col].mean().unstack("frac")[FR]


def fraction_for_95pct(T):
    """Smallest tested training size reaching >=95% of each model's full-data balanced accuracy."""
    p = T.xs(DE_METHOD, level="method")
    return pd.Series({m: next(f for f in FR if r[f] >= 0.95 * r[100]) for m, r in p.iterrows()})


# ---------------------------------------------------------------- layout helpers
def _fig(w_mm, h_mm):
    return plt.figure(figsize=(w_mm * HS.MM, h_mm * HS.MM))


def _ax(fig, x, y, w, h, **kw):
    """Axes placed in millimetres from the bottom-left corner of the canvas."""
    W, H = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def _letter(fig, x, y, s):
    W, H = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    fig.text(x / W, y / H, s, fontsize=HS.FS_PANEL, fontweight="bold", ha="left", va="top")

def _limits(values, step=0.01):
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    return np.floor(v.min() / step) * step, np.ceil(v.max() / step) * step


def _xaxis(ax, label=True):
    ax.set_xlim(0, 112)
    ax.xaxis.set_major_locator(FixedLocator(FR))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    if label:
        ax.set_xlabel("Training data (%)")


def _offset(ax, x=True, y=True, lw=0.7):
    """Light grey panel face with white gridlines at the major ticks; no spines or tick marks."""
    ax.set_facecolor(PANEL_FACE)
    ax.set_axisbelow(True)
    if x:
        ax.grid(True, axis="x", which="major", color=GRID, lw=lw)
    if y:
        ax.grid(True, axis="y", which="major", color=GRID, lw=lw)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=2)


def _family_label_colours(ax, models, axis="y"):
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for t, m in zip(labels, models):
        t.set_color(FAMCOL[m])


def _colourbar(fig, im, cax, label, nbins=5):
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(label, fontsize=HS.FS_LABEL)
    cb.ax.tick_params(labelsize=HS.FS_TICK, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    cb.ax.yaxis.set_major_locator(MaxNLocator(nbins))
    return cb


def _heatmap(ax, M, cmap, vmin, vmax, fmt, light_text=0.55):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    norm = plt.Normalize(vmin, vmax)
    for (i, j), v in np.ndenumerate(M):
        dark = abs(norm(v) - 0.5) * 2 > light_text if cmap == DIV_CMAP else norm(v) > light_text
        ax.text(j, i, fmt(v), ha="center", va="center", fontsize=HS.FS_CELL, color="white" if dark else INK)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    return im



# ---------------------------------------------------------------- figures
def fig_learning_curves(df, T):
    """Small multiples: one panel per model (bold) over every other model (grey), then the family medians."""
    p = T.xs(DE_METHOD, level="method")
    x = list(FR)
    lo, hi = _limits(pd.concat([p.stack(), df[df.method == DE_METHOD].ba]), step=0.05)
    order = (sorted(FMS, key=lambda m: -p.loc[m, 100]) + sorted(REFS, key=lambda m: -p.loc[m, 100]))
    W, Hc = 178.5, 128
    x0, y0, w, h, gap, pitch = 11, 9.5, 38.6, 24, 4, 29.5
    ncol, nrow = 4, 4
    fig = _fig(W, Hc)
    axes = []
    for i in range(nrow):
        for j in range(ncol):
            kw = dict(sharex=axes[0], sharey=axes[0]) if axes else {}
            axes.append(_ax(fig, x0 + j * (w + gap), y0 + (nrow - 1 - i) * pitch, w, h, **kw))
    grey = "#C6C6C6"
    for k, ax in enumerate(axes):
        ax.set_ylim(lo, hi)
        _xaxis(ax, label=False)
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}"))
        _offset(ax)
        ax.tick_params(axis="x", labelbottom=k >= ncol * (nrow - 1))
        ax.tick_params(axis="y", labelleft=k % ncol == 0)
        if k < len(order):
            m = order[k]
            col = FAMCOL[m]
            for o in order:
                if o != m:
                    ax.plot(x, p.loc[o, FR], lw=0.5, color=grey, zorder=1, solid_capstyle="round")
            d10 = df[(df.model == m) & (df.method == DE_METHOD) & (df.frac == 10)]
            ax.scatter([10] * len(d10), d10.ba, s=5, color=col, alpha=0.55, lw=0, zorder=2)
            ax.plot(x, p.loc[m, FR], marker="o", ms=2.6, lw=1.2, color=col, zorder=3)
            ax.set_title(show(m), loc="left", pad=2, fontweight="bold", fontsize=HS.FS_LABEL)
        else:
            for keys, col in ((FMS, HS.PATH_FM), (REFS, HS.VIT)):
                q = p.loc[list(keys), FR]
                ax.fill_between(x, q.quantile(0.25), q.quantile(0.75), color=col, alpha=0.18, lw=0)
                ax.plot(x, q.median(), marker="o", ms=2.6, lw=1.2, color=col)
            ax.set_title("Family median", loc="left", pad=2, fontweight="bold", fontsize=HS.FS_LABEL)
            ax.legend(handles=[Line2D([], [], marker="o", ms=2.6, lw=1.2, color=HS.PATH_FM, label="Pathology FM"),
                               Line2D([], [], marker="o", ms=2.6, lw=1.2, color=HS.VIT, label="Natural-image ViT")],
                      loc="lower right", frameon=False, borderpad=0.2, borderaxespad=0.3, handlelength=1.6,
                      handletextpad=0.4, labelspacing=0.3)
    W_, H_ = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    fig.text(0.6 / W_, (y0 + (pitch * (nrow - 1) + h) / 2) / H_, "Balanced accuracy", rotation=90, ha="left",
             va="center", fontsize=HS.FS_LABEL)
    fig.text((x0 + (ncol * w + (ncol - 1) * gap) / 2) / W_, 0.4 / H_, "Training data (%)", ha="center",
             va="bottom", fontsize=HS.FS_LABEL)
    save(fig, "figS19_learning_curves")


def fig_heatmaps(T):
    """Annotated balanced-accuracy heatmap at full page width. Cell text is white or ink, whichever has the higher
    WCAG contrast with the cell (white below a relative luminance of ~0.2, i.e. perceived lightness ~0.5)."""
    order = list(FMS) + list(REFS)
    M = T.xs(DE_METHOD, level="method").loc[order, FR].to_numpy()
    vmin, vmax = _limits(M)
    cmap, norm = plt.get_cmap(HS.SEQ_CMAP), plt.Normalize(vmin, vmax)
    INK_LUM = 0.0160  # relative luminance of HS.INK (#222222)
    gap = 0.35  # white gap between the pathology FMs and the natural-image ViTs
    ys = np.array([i + (gap if i >= len(FMS) else 0) for i in range(len(order))], float)
    fig = _fig(185, 100)
    ax = _ax(fig, 21, 8, 142, 90)
    for i, y in enumerate(ys):
        for j in range(len(FR)):
            v = M[i, j]
            rgb = np.asarray(cmap(norm(v))[:3])
            lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            lum = float(lin @ [0.2126, 0.7152, 0.0722])
            ax.add_patch(plt.Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor=cmap(norm(v)), edgecolor="none"))
            ax.text(j, y, f"{v:.3f}".lstrip("0"), ha="center", va="center", fontsize=HS.FS_LABEL,
                    color="white" if 1.05 / (lum + 0.05) > (lum + 0.05) / (INK_LUM + 0.05) else INK)
    ax.set_xlim(-0.5, len(FR) - 0.5)
    ax.set_ylim(ys[-1] + 0.5, -0.5)
    ax.set_xticks(range(len(FR))); ax.set_xticklabels([f"{f}%" for f in FR], fontsize=HS.FS_LABEL)
    ax.set_yticks(ys); ax.set_yticklabels([show(m) for m in order], fontsize=HS.FS_LABEL)
    ax.set_xlabel("Training data")
    ax.tick_params(length=0, pad=2.5)
    for s in ax.spines.values():
        s.set_visible(False)
    im = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    _colourbar(fig, im, _ax(fig, 168, 26, 3.2, 54), "Balanced accuracy")
    save(fig, "figS20_ba_heatmap")


def fig_small_vs_full(T):
    """Held-out balanced accuracy with 4 training biopsies (10%) against all 44 (100%), partial
    fine-tuning; marker area = smallest tested training size reaching >=95% of the full-data value.
    Shows that the best model with few labelled biopsies is not the best with all of them."""
    p = T.xs(DE_METHOD, level="method")
    nd = fraction_for_95pct(T)
    models = [m for m in list(FMS) + list(REFS) if m in p.index]
    x, y = p.loc[models, 10].to_numpy(float), p.loc[models, 100].to_numpy(float)
    AREA = {25: 14.0, 50: 34.0, 75: 62.0, 100: 95.0}
    area = np.array([AREA[int(nd[m])] for m in models])
    fig = _fig(120, 92)
    ax = _ax(fig, 15, 11, 101, 66)
    for m, xi, yi, a in sorted(zip(models, x, y, area), key=lambda t: -t[3]):   # large markers first
        fam = "Pathology FM" if m in FMS else "Natural-image ViT"
        ax.scatter(xi, yi, s=a * HS.MARKER_AREA[HS.FAMILY_MARKER[fam]], marker=HS.FAMILY_MARKER[fam],
                   c=HS.FAMILY_COLOR[fam], edgecolors=HS.BUBBLE_EDGE, linewidths=0.4, zorder=4)
    px, py = (x.max() - x.min()) * 0.12, (y.max() - y.min()) * 0.14
    ax.set_xlim(x.min() - px, x.max() + px); ax.set_ylim(y.min() - py, y.max() + py)
    ax.set_xlabel("Balanced accuracy with 4 training biopsies (10%)")
    ax.set_ylabel("Balanced accuracy with all 44 training biopsies")
    ax.grid(True, color=HS.RULE, lw=0.5); ax.set_axisbelow(True)
    label_orthogonal(ax, x, y, [show(m) for m in models], colours=[FAMCOL[m] for m in models], marker_area=area,
                     fontsize=7.5)
    fam_h = [Line2D([], [], ls="none", marker=HS.FAMILY_MARKER[f], ms=4.2, markerfacecolor=HS.FAMILY_COLOR[f],
                    markeredgecolor=HS.BUBBLE_EDGE, markeredgewidth=0.4, label=f) for f in ("Pathology FM", "Natural-image ViT")]
    used = sorted(set(int(nd[m]) for m in models))
    size_h = [Line2D([], [], ls="none", marker="o", ms=2 * np.sqrt(AREA[f] / np.pi), markerfacecolor="#D9D9D9",
                     markeredgecolor=HS.BUBBLE_EDGE, markeredgewidth=0.4, label=f"{f}% ({NBIO[f]})") for f in used]
    W, H = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    fig.legend(handles=fam_h, loc="lower left", bbox_to_anchor=(15 / W, 80 / H), ncol=1, frameon=False,
               borderaxespad=0, borderpad=0, handletextpad=0.3, fontsize=HS.FS_TICK)
    leg = fig.legend(handles=size_h, loc="lower right", bbox_to_anchor=(116 / W, 80 / H), ncol=len(size_h),
                     frameon=False, borderaxespad=0, borderpad=0, handletextpad=0.6, columnspacing=1.2,
                     fontsize=HS.FS_TICK, title="Training data (biopsies) to reach ≥95% of full-data balanced accuracy",
                     title_fontsize=HS.FS_TICK)
    leg._legend_box.align = "left"
    save(fig, "figS18_ba_4_vs_44_biopsies")


def fig_ba_vs_prolif(df):
    d = df[(df.frac < 100) & (df.method == DE_METHOD) & df.model.isin(list(FMS) + list(REFS))]
    lo, hi = _limits(d.ba, step=0.05)
    fig = _fig(177, 70)
    ax = _ax(fig, 14, 11, 88, 48)
    for keys, color, name in ((FMS, HS.PATH_FM, "Pathology FM"), (REFS, HS.VIT, "Natural-image ViT")):
        s = d[d.model.isin(keys)]
        ax.scatter(s.n_prolif, s.ba, s=7, color=color, edgecolor=INK, lw=0.2, alpha=0.85, label=name)
    ax.legend(frameon=False, loc="lower right")
    ax.set_xscale("log"); ax.set_xlim(15, 1000)
    ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Proliferative glomeruli in training set")
    ax.set_ylabel("Balanced accuracy"); ax.set_ylim(lo, hi)
    _letter(fig, 1, 64, "a")
    bx = _ax(fig, 121, 11, 52, 48, sharey=ax)
    t = d[d.frac == 10].pivot_table(index="model", columns="draw", values="ba")
    for m, r in t.iterrows():
        bx.plot([0, 1], [r[0], r[1]], color=FAMCOL[m], lw=0.5, alpha=0.6, zorder=1)
    for keys, color in ((FMS, HS.PATH_FM), (REFS, HS.VIT)):
        q = t.loc[t.index.isin(keys)]
        bx.plot([0, 1], q.mean(), color=color, lw=1.6, marker="o", ms=4, mec=INK, mew=0.3, zorder=3)
    bx.set_xticks([0, 1]); bx.set_xticklabels(["Draw 1", "Draw 2"])
    bx.set_xlim(-0.2, 1.2)
    bx.tick_params(axis="y", labelleft=False)
    # no in-panel title: "two draws of 10% of training data" is stated in the figure legend
    _letter(fig, 115, 64, "b")
    save(fig, "figS21_ba_vs_proliferative_glomeruli")



def fig_rank_stability(T):
    """a: annotated rank heatmap (rank 1 = highest balanced accuracy; dark = top rank), rows in full-data order.
    b: Spearman correlation of each smaller-data ranking with the full-data ranking."""
    p = T.xs(DE_METHOD, level="method").loc[list(FMS) + list(REFS), FR]
    ranks = p.rank(ascending=False, method="min").astype(int)
    order = list(ranks[100].sort_values(kind="stable").index)
    R = ranks.loc[order, FR].to_numpy()
    n = len(order)
    cmap = plt.get_cmap(HS.SEQ_CMAP)

    def face(r):  # rank 1 -> darkest, rank n -> palest (still distinct from white)
        return cmap(0.12 + 0.86 * (n - r) / (n - 1))

    fig = _fig(181, 84)
    ax = _ax(fig, 24, 11, 62, 63)
    for i in range(n):
        for j in range(len(FR)):
            c = face(R[i, j])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=c, edgecolor="white", lw=0.6))
            ax.text(j, i, f"{R[i, j]}", ha="center", va="center", fontsize=HS.FS_LABEL, color=HS.cell_text_color(c))
    ax.set_xlim(-0.5, len(FR) - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(len(FR))); ax.set_xticklabels([f"{f}%" for f in FR])
    ax.set_yticks(range(n)); ax.set_yticklabels([show(m) for m in order], fontsize=HS.FS_LABEL)
    _family_label_colours(ax, order)
    ax.set_xlabel("Training data")
    ax.tick_params(length=0, pad=2.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(handles=[Patch(color=HS.PATH_FM, label="Pathology FM"), Patch(color=HS.VIT, label="Natural-image ViT")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, borderaxespad=0.5,
              handlelength=1.0, handleheight=0.8, columnspacing=1.2)
    _letter(fig, 1, 83, "a")
    bx = _ax(fig, 118, 11, 60, 63)
    rho = [spearmanr(p[f], p[100])[0] for f in FR[:-1]]
    bx.bar(range(4), rho, color="#6B6B6B", width=0.62, lw=0)
    for k, r in enumerate(rho):
        bx.text(k, r + 0.02, f"{r:.2f}", ha="center", va="bottom", fontsize=HS.FS_LABEL, color=INK)
    bx.set_xticks(range(4)); bx.set_xticklabels([f"{f}%" for f in FR[:-1]])
    bx.set_xlim(-0.6, 3.6); bx.set_ylim(0, 1)
    bx.yaxis.set_major_locator(MultipleLocator(0.2))
    bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}"))
    bx.tick_params(axis="x", length=0)
    bx.set_xlabel("Training data")
    bx.set_ylabel("Spearman ρ with full-data ranking")
    _letter(fig, 104, 83, "b")
    save(fig, "figS17_ranking_stability")
    return rho



def fig_training_curves(df, hist):
    """Validation balanced accuracy and training loss per epoch for representative models, one line per training
    size (Draw 1). The 100% runs are reused from the depth-probe benchmark, which kept no per-epoch training loss,
    so only the reduced-data runs are drawn. Dots mark the selected (best-validation) epoch."""
    models = ["virchow2", "conch", "uni2", "vit_huge_mae"]
    fracs = FR[:-1]
    W, H = 187, 98
    x0, w, pitch = 16, 36.5, 44
    fig = _fig(W, H)
    axes = np.empty((2, 4), dtype=object)
    for j in range(4):
        axes[0, j] = _ax(fig, x0 + j * pitch, 50, w, 36)
        axes[1, j] = _ax(fig, x0 + j * pitch, 11, w, 34, sharex=axes[0, j], sharey=axes[1, 0] if j else None)
    for j, m in enumerate(models):
        s = df[(df.model == m) & (df.method == DE_METHOD) & (df.frac < 100) & (df.draw == 0)].sort_values("frac")
        ba = []
        for r in s.itertuples():
            h = hist[(hist.model == m) & (hist.frac == r.frac)]
            col = CURVE_COL[r.frac]
            b = h.loc[h.epoch == r.best_epoch].iloc[0]
            for a, key in ((axes[0, j], "ba"), (axes[1, j], "train_loss")):
                a.plot(h.epoch, h[key], color=col, lw=1.4, solid_capstyle="round", solid_joinstyle="round", zorder=2)
                a.scatter([b.epoch], [b[key]], color=col, s=16, zorder=4, edgecolor="white", lw=0.6)
            ba.extend(h.ba)
        lo, hi = min(ba), max(ba)
        pad = 0.06 * (hi - lo)
        top = axes[0, j]
        top.set_ylim(lo - pad, hi + pad)
        top.yaxis.set_major_locator(MultipleLocator(0.05 if hi - lo > 0.12 else 0.02))
        top.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.2f}"))
        top.set_title(show(m), loc="left", pad=3, fontweight="bold", fontsize=HS.FS_LABEL)
        top.tick_params(axis="x", labelbottom=False)
        bot = axes[1, j]
        bot.set_ylim(0, 1.35)
        bot.yaxis.set_major_locator(MultipleLocator(0.4))
        bot.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}"))
        bot.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        bot.set_xlim(0.3, max(((hist.model == m) & (hist.frac == f)).sum() for f in s.frac) + 0.7)
        bot.set_xlabel("Epoch")
        if j:
            bot.tick_params(axis="y", labelleft=False)
        for a in (top, bot):
            _offset(a)
    axes[0, 0].set_ylabel("Validation balanced accuracy")
    axes[1, 0].set_ylabel("Training loss")
    Wf, Hf = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    lab = fig.text(x0 / Wf, (H - 2.2) / Hf, "Training data", ha="left", va="center", fontsize=HS.FS_LABEL,
                   fontweight="bold")
    fig.canvas.draw()
    x_leg = lab.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 1.5 / Wf
    handles = [Line2D([], [], color=CURVE_COL[f], lw=1.6, label=f"{f}% ({NBIO[f]} biopsies)") for f in fracs]
    handles.append(Line2D([], [], color="#6B6B6B", ls="", marker="o", ms=4, mec="white", mew=0.6,
                          label="Selected epoch"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(x_leg, (H - 2.2) / Hf), ncol=len(handles),
               frameon=False, borderpad=0, borderaxespad=0, handletextpad=0.4, columnspacing=1.3, handlelength=1.8,
               fontsize=HS.FS_TICK)
    save(fig, "figS22_training_curves")



def fm_minus_ref(T):
    p = T.xs(DE_METHOD, level="method")
    return pd.DataFrame({NAME[a]: p.loc[a, FR] - p.loc[b, FR] for a, b in FM_REF_PAIRS}).T


def fig_fm_vs_ref(D):
    vmin, vmax = np.floor(D.to_numpy().min() * 100) / 100, np.ceil(D.to_numpy().max() * 100) / 100
    fig = _fig(114, 76)
    ax = _ax(fig, 37, 12, 52, 60)   # same sequential purple scale as the other heatmaps
    im = _heatmap(ax, D.to_numpy(), plt.get_cmap(HS.SEQ_CMAP), vmin, vmax, lambda v: f"{v:+.3f}".replace("-", "−"))
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{f}%" for f in FR])
    ax.set_xlabel("Training data")
    ax.set_yticks(range(len(D))); ax.set_yticklabels([f"{show(a)} − {show(b)}" + (" †" if a in {"gpfm", "phikon", "hibou", "hoptimus"} else "") for a, b in FM_REF_PAIRS])
    _colourbar(fig, im, _ax(fig, 93, 20, 2.8, 44), "Δ Balanced accuracy")
    save(fig, "figS16_fm_minus_reference")



def main():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    df = pd.read_csv(RESULTS / "data_efficiency/all_runs.csv")
    hist = pd.read_csv(RESULTS / "data_efficiency/training_history.csv")
    T = mean_table(df)
    fig_small_vs_full(T)           # published with matplotlib's default font, so drawn before the house style
    apply_style()
    fig_fm_vs_ref(fm_minus_ref(T))
    fig_rank_stability(T)
    fig_learning_curves(df, T)
    fig_heatmaps(T)
    fig_ba_vs_prolif(df)
    fig_training_curves(df, hist)


if __name__ == "__main__":
    main()
