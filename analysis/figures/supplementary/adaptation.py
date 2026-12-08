"""Supplementary Figures S10-S13: adaptation strategies for the 11 pathology FMs (one run per FM and strategy on
its development-selected fold, scored on the held-out test set).

  S10  held-out balanced accuracy, FM x strategy; the partial fine-tuning depth is printed beside each FM
  S11  balanced accuracy against trainable parameters, one panel per FM
  S12  paired differences in balanced accuracy (LayerNorm, BitFit, LoRA, DoRA minus the frozen encoder, partial
       and full fine-tuning) with 12-biopsy cluster-bootstrap 95% CIs
  S13  macro F1 and AUROC, FM x strategy

Inputs: results/adaptation/summary.csv and paired_differences.csv.

    python figures/supplementary/adaptation.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import ScaledTranslation
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator, NullLocator

from common import HS, RESULTS, apply_style, save

INK, MUTED = HS.INK, HS.MUTED
FM_KEYS = ("uni2", "virchow2", "hoptimus", "midnight", "conch",
           "gpfm", "mstar", "phikon", "prov_gigapath", "hibou", "glopath")
DISPLAY = {"uni2": "UNI2-h", "virchow2": "Virchow2", "phikon": "Phikon-v2", "hoptimus": "H-Optimus-0",
           "prov_gigapath": "Prov-GigaPath", "conch": "CONCH", "gpfm": "GPFM", "midnight": "Midnight",
           "mstar": "mSTAR", "hibou": "Hibou-L", "glopath": "GloPath"}
ORDER = ("frozen", "layernorm", "bitfit", "lora", "dora", "partial", "full")    # by trainable fraction
NEW, REFS = ("layernorm", "bitfit", "lora", "dora"), ("frozen", "partial", "full")


def mname(m: str) -> str:
    return HS.METHOD_RENAME[m]


def mname_short(m: str) -> str:
    """Display name where space is tight (legends, wrapped tick labels): the frozen-encoder
    condition (MLP head on a frozen encoder, not a linear probe) goes on two lines."""
    return HS.FROZEN_LABEL_WRAPPED if m == "frozen" else mname(m)



MMARK = {m: HS.METHOD_MARKER[mname(m)] for m in ORDER}
STRATEGY_COLOR = dict(zip(ORDER, HS.STRATEGY_COLORS))      # one hue per strategy
PANEL_BG, PANEL_GRID = "#F2F2F2", "white"
MSIZE = {"lora": 30, "dora": 14}  # scatter areas (pt^2) in S11; default 17
METRIC_LABEL = {"ba": "Balanced accuracy", "f1_macro": "Macro F1", "auroc": "AUROC"}


# ---------------------------------------------------------------- layout helpers
def _fig(w_mm: float, h_mm: float):
    return plt.figure(figsize=(w_mm * HS.MM, h_mm * HS.MM))


def _ax(fig, x, y, w, h, **kw):
    """Axes placed in millimetres from the bottom-left corner of the canvas."""
    W, H = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def _letter(fig, x, y, s):
    W, H = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    fig.text(x / W, y / H, s, fontsize=HS.FS_PANEL, fontweight="bold", ha="left", va="top")


def _legend_row(fig, handles, y_mm, x_mm=None, ncol=None, **kw):
    W, H = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    x = 0.5 if x_mm is None else x_mm / W
    return fig.legend(handles=handles, loc="upper center" if x_mm is None else "upper left",
                      bbox_to_anchor=(x, y_mm / H), ncol=ncol or len(handles), frameon=False, borderpad=0,
                      borderaxespad=0, handletextpad=0.3, columnspacing=1.1, handlelength=1.4, **kw)




def _strategy_handles(methods, line=False, ms=4.0):
    return [Line2D([], [], marker=MMARK[m], ls="-" if line else "", lw=0.9, color=STRATEGY_COLOR[m],
                   mfc=STRATEGY_COLOR[m], mec="white", mew=0.4, ms=ms, label=mname_short(m)) for m in methods]


def _offset_panel(ax, x=True, y=True):
    """Light grey panel with white gridlines and no frame, so values can be read off."""
    ax.set_facecolor(PANEL_BG)
    for s in ax.spines.values():
        s.set_visible(False)
    if x:
        ax.grid(True, axis="x", which="major", color=PANEL_GRID, lw=0.7)
    if y:
        ax.grid(True, axis="y", which="major", color=PANEL_GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5, color=MUTED, pad=1.5)




def _fmt_params_short(x, _pos=None):
    return f"{x / 1e9:g}B" if x >= 1e9 else f"{x / 1e6:g}M"



def _limits(values, step=0.01):
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    return np.floor(v.min() / step) * step, np.ceil(v.max() / step) * step



# ---------------------------------------------------------------- figures
def _grid(summ, metric):
    return summ.pivot(index="fm", columns="method", values=f"heldout_{metric}_mean").reindex(
        index=list(FM_KEYS), columns=list(ORDER)).to_numpy(dtype=float)


def _luminance(rgb):
    """WCAG relative luminance of an sRGB colour."""
    c = np.asarray(to_rgb(rgb), float)
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(c @ [0.2126, 0.7152, 0.0722])


def _text_on(rgb):
    """White or near-black annotation, whichever has the higher contrast with the cell."""
    L, Lk = _luminance(rgb), _luminance(INK)
    return "white" if 1.05 / (L + 0.05) >= (L + 0.05) / (Lk + 0.05) else INK


# Two-word strategy names are wrapped onto two lines so column labels stay horizontal.
WRAP = {HS.FROZEN_LABEL: HS.FROZEN_LABEL_WRAPPED, "LayerNorm tuning": "LayerNorm\ntuning",
        "Partial fine-tuning": "Partial\nfine-tuning", "Full fine-tuning": "Full\nfine-tuning"}


def _heatmap(ax, arr, vmin, vmax, show_y=True, fs_cell=7.5, fs_tick=7.0, wrap=True):
    """Annotated heatmap: white cell separators, luminance-matched numbers and an outline on
    the highest value in each row (ties at the printed precision are all outlined)."""
    cmap = plt.get_cmap(HS.SEQ_CMAP).copy(); cmap.set_bad("#F2F2F2")
    norm = Normalize(vmin, vmax)
    nr, nc = arr.shape
    im = ax.imshow(arr, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    for i, j in np.ndindex(nr, nc):
        v = arr[i, j]
        if not np.isfinite(v):
            ax.text(j, i, "–", ha="center", va="center", fontsize=fs_cell, color=MUTED)
            continue
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=fs_cell, color=_text_on(cmap(norm(v))))
    for k in range(1, nc):
        ax.axvline(k - 0.5, color="white", lw=0.8, zorder=2)
    for k in range(1, nr):
        ax.axhline(k - 0.5, color="white", lw=0.8, zorder=2)
    shown = np.round(arr, 3)
    lw, halo_lw = 1.1, 2.6  # dark line inside a white halo: visible on light and dark cells alike
    halo = [pe.Stroke(linewidth=halo_lw, foreground="white"), pe.Normal()]
    bb = ax.get_position(); W, H = ax.figure.get_size_inches()
    dx = halo_lw / 2 / 72 / (bb.width * W / nc)   # inset so the halo ends at the cell edge
    dy = halo_lw / 2 / 72 / (bb.height * H / nr)
    for i in range(nr):
        if not np.isfinite(shown[i]).any():
            continue
        for j in np.flatnonzero(shown[i] == np.nanmax(shown[i])):
            r = Rectangle((j - 0.5 + dx, i - 0.5 + dy), 1 - 2 * dx, 1 - 2 * dy, fill=False, ec=INK, lw=lw, zorder=3,
                          joinstyle="miter")
            r.set_path_effects(halo)
            ax.add_patch(r)
    ax.set_xticks(range(nc))
    names = [mname(m) for m in ORDER]
    if wrap:
        ax.set_xticklabels([WRAP.get(n, n) for n in names], fontsize=fs_tick, color=INK, linespacing=1.05)
    else:
        ax.set_xticklabels([mname_short(m) for m in ORDER], fontsize=fs_tick, color=INK, rotation=40, ha="right",
                           rotation_mode="anchor", linespacing=1.0)
    ax.set_yticks(range(nr))
    ax.set_yticklabels([DISPLAY[f] for f in FM_KEYS] if show_y else [], fontsize=fs_tick, color=INK)
    ax.tick_params(length=0, pad=2.5)
    if not wrap:  # shift two-line rotated labels left so their second line clears the next column's label
        for t, m in zip(ax.get_xticklabels(), ORDER):
            if "\n" in mname_short(m):
                t.set_transform(t.get_transform() + ScaledTranslation(-5 / 72, 0, ax.figure.dpi_scale_trans))
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def _slim_colourbar(fig, im, cax, label, fs=7.0):
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(label, fontsize=fs, labelpad=3)
    cb.ax.tick_params(labelsize=fs - 0.5, width=0.5, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.yaxis.set_major_locator(MaxNLocator(5))
    return cb


def fig_heatmap(summ, metric, name):
    """Full page width (183 mm after the export margin); the partial fine-tuning depth beside each FM."""
    arr = _grid(summ, metric)
    vmin, vmax = _limits(arr)
    W = 185.5
    fig = _fig(W, 98)
    x0 = 27
    ax = _ax(fig, x0, 10.5, W - x0 - 17.5, 87)
    im = _heatmap(ax, arr, vmin, vmax)
    depth = summ[summ.method == "partial"].set_index("fm").unfrozen_blocks
    for i, f in enumerate(FM_KEYS):
        ax.annotate(f"{int(depth[f])}", xy=(0, i), xycoords=ax.get_yaxis_transform(),
                    xytext=(-2.5, 0), textcoords="offset points", ha="right", va="center_baseline",
                    fontsize=6.5, color=MUTED, annotation_clip=False)
    ax.tick_params(axis="y", pad=15)
    _slim_colourbar(fig, im, _ax(fig, W - 14.5, 20, 2.4, 67), METRIC_LABEL[metric])
    save(fig, name)


def fig_heatmaps_f1_auroc(summ):
    """Macro F1 (a) and AUROC (b) side by side at full page width, one shared colour scale."""
    a1, a2 = _grid(summ, "f1_macro"), _grid(summ, "auroc")
    vmin, vmax = _limits(np.concatenate([a1.ravel(), a2.ravel()]))
    W = 178.9
    fig = _fig(W, 100)
    x0, gap, cbw = 19, 3.5, 16
    pw = (W - x0 - gap - cbw) / 2
    axes = [_ax(fig, x0, 20, pw, 72), _ax(fig, x0 + pw + gap, 20, pw, 72)]
    for ax, arr, title, letter, show_y in zip(axes, (a1, a2), ("Macro F1", "AUROC"), "ab", (True, False)):
        im = _heatmap(ax, arr, vmin, vmax, show_y=show_y, fs_cell=7.0, fs_tick=6.5, wrap=False)
        ax.set_title(title, loc="left", pad=3, fontsize=7.0)
    _letter(fig, 1, 99.5, "a"); _letter(fig, x0 + pw + gap - 4.5, 99.5, "b")
    _slim_colourbar(fig, im, _ax(fig, W - cbw + 3.5, 28, 2.4, 56), "Macro F1 or AUROC")
    save(fig, "figS13_adaptation_f1_auroc")


def fig_paired(pairs):
    """Paired held-out BA differences (PEFT strategy minus reference) with 12-biopsy cluster-
    bootstrap 95% CIs; one colour and marker per strategy, as in S11."""
    fig = _fig(183, 100)
    ypos = np.arange(len(FM_KEYS))[::-1]
    off = dict(zip(NEW, np.linspace(0.28, -0.28, len(NEW))))
    lo, hi = _limits(pd.concat([pairs.ci_low, pairs.ci_high]), step=0.05)
    titles = {"frozen": "vs Frozen encoder", "partial": "vs Partial fine-tuning", "full": "vs Full fine-tuning"}
    pw, gap, x_first = 46.5, 7.5, 21.0
    for j, ref in enumerate(REFS):
        x0 = x_first + j * (pw + gap)
        ax = _ax(fig, x0, 11, pw, 75)
        _offset_panel(ax, y=False)
        for yb in np.arange(len(FM_KEYS) - 1) + 0.5:   # white separators between FMs
            ax.axhline(yb, color=PANEL_GRID, lw=0.7, zorder=0.5)
        ax.axvline(0, color="#5A5A5A", lw=0.6, ls=(0, (3, 2)), zorder=1.5)
        for new in NEW:
            g = pairs[(pairs.method == new) & (pairs.reference == ref)].set_index("fm").reindex(list(FM_KEYS))
            y = ypos + off[new]
            ax.hlines(y, g.ci_low, g.ci_high, color=STRATEGY_COLOR[new], lw=0.9, zorder=2)
            ax.plot(g.delta_ba, y, ls="", marker=MMARK[new], ms=3.4, color=STRATEGY_COLOR[new],
                    mec="white", mew=0.35, zorder=3)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: "0" if abs(v) < 1e-9 else f"{v:+.1f}".replace("-", "\u2212")))
        ax.xaxis.set_minor_locator(MultipleLocator(0.05))
        ax.grid(True, axis="x", which="minor", color=PANEL_GRID, lw=0.35)
        ax.set_ylim(-0.5, len(FM_KEYS) - 0.5)
        ax.set_yticks(ypos)
        ax.set_yticklabels([DISPLAY[f] for f in FM_KEYS] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", which="minor", length=0)
        ax.set_xlabel("Δ Balanced accuracy")
        ax.set_title(titles[ref], loc="left", pad=3)
        _letter(fig, 2 if j == 0 else x0 - 3.5, 92.5, "abc"[j])
    _legend_row(fig, _strategy_handles(NEW, line=True, ms=3.6), 99.5)
    save(fig, "figS12_adaptation_paired_differences")


def fig_ba_vs_params(summ):
    """Held-out balanced accuracy against trainable parameters, one panel per FM and one point
    per adaptation strategy; open ring = best strategy of that FM. Every panel carries its own
    x and y tick labels on a grey, gridded background."""
    fig = _fig(183, 146)
    pw, ph, gx, x_first = 34.5, 30.0, 9.0, 13.0
    row_y = (103.5, 59.0, 14.5)
    ylo, yhi = _limits(summ.heldout_ba_mean, step=0.02)
    axes = []
    for k, fm in enumerate(FM_KEYS):
        i, j = divmod(k, 4)
        ax = _ax(fig, x_first + j * (pw + gx), row_y[i], pw, ph)
        axes.append(ax)
        _offset_panel(ax)
        g = summ[summ.fm == fm].set_index("method")
        g = g[np.isfinite(g.heldout_ba_mean)]
        for m in ORDER:
            if m in g.index:
                # LoRA and DoRA share almost the same parameter count: the larger LoRA square stays
                # visible around the smaller DoRA diamond drawn on top.
                ax.scatter(g.loc[m, "n_trainable"], g.loc[m, "heldout_ba_mean"], s=MSIZE.get(m, 17), marker=MMARK[m],
                           color=STRATEGY_COLOR[m], edgecolor="white", lw=0.4, zorder=3)
        best = g.heldout_ba_mean.idxmax()
        ax.scatter(g.loc[best, "n_trainable"], g.loc[best, "heldout_ba_mean"], s=62, marker="o",
                   facecolor="none", edgecolor=INK, lw=0.7, zorder=4)
        ax.set_title(DISPLAY[fm], loc="left", pad=2)
        ax.set_xscale("log"); ax.set_xlim(3e5, 2.5e9)
        ax.xaxis.set_major_locator(FixedLocator([1e6, 1e7, 1e8, 1e9]))
        ax.xaxis.set_major_formatter(FuncFormatter(_fmt_params_short))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(ylo, yhi)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.2f}"))
        ax.set_xlabel("Trainable parameters", labelpad=1.5)
        if j == 0:
            ax.set_ylabel("Balanced accuracy", labelpad=2)
    handles = _strategy_handles(ORDER, ms=4.2) + [
        Line2D([], [], marker="o", ls="", mfc="none", mec=INK, mew=0.7, ms=7.0, label="Best strategy")]
    W, H = fig.get_figwidth() / HS.MM, fig.get_figheight() / HS.MM
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=((x_first + 3 * (pw + gx)) / W, (row_y[2] + ph / 2) / H),
               frameon=False, borderpad=0, borderaxespad=0, handletextpad=0.5, labelspacing=0.55, handlelength=1.2)
    save(fig, "figS11_adaptation_vs_parameters")


def main():
    apply_style()
    summ = pd.read_csv(RESULTS / "adaptation/summary.csv")
    fig_heatmap(summ, "ba", "figS10_adaptation_ba")
    fig_ba_vs_params(summ)
    fig_paired(pd.read_csv(RESULTS / "adaptation/paired_differences.csv"))
    fig_heatmaps_f1_auroc(summ)


if __name__ == "__main__":
    main()
