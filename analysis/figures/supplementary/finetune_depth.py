"""Supplementary Figures S8 and S9: choice of the fine-tuning depth.

  S8  validation balanced accuracy for every model (rows) and number of fine-tuned transformer blocks (columns);
      boxes mark the selected depth
  S9  the same validation curves as small multiples (mean +- s.d. over the inner folds), with the selected depth
      and the tie band used by the selection rule

Both read results/finetune_depth/validation_ba_by_depth.csv.

    python figures/supplementary/finetune_depth.py
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import HS, RESULTS, apply_style, save

TIE = 0.005    # depths within this BA of the best are ties; the shallowest one is selected


def family_color(model):
    return HS.VIT if model.startswith("ViT-") else HS.PATH_FM


def fig_heatmap(d):
    models = list(pd.unique(d.model))
    depths = sorted(d.unfrozen_blocks.unique())
    grid = d.pivot(index="model", columns="unfrozen_blocks", values="ba_mean").reindex(index=models, columns=depths)
    arr = grid.to_numpy(dtype=float)
    W, H = 183, 108
    fig = plt.figure(figsize=(HS.WIDTH_DOUBLE, H * HS.MM))
    left, right, bottom, top = 19.0, 16.5, 9.5, 1.5
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - bottom - top) / H])
    cmap = plt.get_cmap(HS.SEQ_CMAP).copy()
    cmap.set_bad("#EEEEEE")         # grey: depth not probed (deeper than the encoder)
    norm = plt.Normalize(0.65, 0.90)
    im = ax.imshow(np.ma.masked_invalid(arr), aspect="auto", cmap=cmap, norm=norm, origin="upper",
                   interpolation="nearest")
    for i in range(len(models)):
        for j in range(len(depths)):
            v = arr[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}".lstrip("0"), ha="center", va="center", fontsize=HS.FS_TICK,
                        color=HS.cell_text_color(cmap(norm(v))), zorder=4)
    ax.set_xticks(range(len(depths)))
    ax.set_xticklabels([str(x) for x in depths], fontsize=HS.FS_TICK)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=HS.FS_TICK)
    for t in ax.get_yticklabels():
        t.set_color(family_color(t.get_text()))
    ax.set_xlabel("Fine-tuned transformer blocks", fontsize=HS.FS_LABEL, labelpad=3)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    for r in d[d.selected].itertuples():
        i, j = models.index(r.model), depths.index(r.unfrozen_blocks)
        ax.add_patch(Rectangle((j - .46, i - .44), .92, .88, fill=False, edgecolor="#111111", linewidth=1.0, zorder=5))
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 2.5 / W, pos.y0 + pos.height * 0.2, 2.2 / W, pos.height * 0.6])
    cbar = fig.colorbar(im, cax=cax)
    cbar.outline.set_linewidth(0.4)
    cbar.set_ticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
    cbar.set_label("Balanced accuracy", fontsize=HS.FS_LABEL, labelpad=3)
    cbar.ax.tick_params(labelsize=HS.FS_TICK, width=0.4, length=2)
    save(fig, "figS08_depth_validation")


def fig_curves(d):
    models = list(pd.unique(d.model))
    ncol = 4
    nrow = math.ceil(len(models) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(178 * HS.MM, 158 * HS.MM), sharey=True, squeeze=False)
    for ax, m in zip(axes.flat, models):
        g = d[d.model == m].sort_values("unfrozen_blocks")
        x, y, sd = g.unfrozen_blocks.to_numpy(), g.ba_mean.to_numpy(), g.ba_sd.fillna(0).to_numpy()
        c = family_color(m)
        best = float(np.nanmax(y))
        ax.axhspan(best - TIE, best, color=c, alpha=.12, lw=0)
        ax.fill_between(x, y - sd, y + sd, color=c, alpha=.18, lw=0)
        ax.plot(x, y, color=c, marker="o", ms=2.6, lw=1.0)
        hit = g[g.selected]
        ax.scatter(hit.unfrozen_blocks, hit.ba_mean, s=34, facecolors="none", edgecolors=HS.INK, linewidths=0.9,
                   zorder=6)
        ax.set_title(m, fontsize=HS.FS_LABEL, loc="left", pad=2)
        ax.set_ylim(0.62, 0.93)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
        max_d = int(x.max())
        step = 4 if max_d <= 24 else 8
        ax.set_xticks(list(range(0, max_d + 1, step)) + ([max_d] if max_d % step else []))
        ax.set_xlim(-1.2, max_d + max(2, max_d * 0.08))
        ax.tick_params(labelsize=HS.FS_TICK)
        if ax not in axes[:, 0]:
            ax.tick_params(axis="y", labelleft=False)
    spare = list(axes.flat)[len(models):]
    for ax in spare:
        ax.set_visible(False)
    handles = [Line2D([], [], color=HS.INK, marker="o", ms=2.6, lw=1.0, label="Validation (mean ± s.d.)"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=HS.INK, mew=0.9, ms=5.5, label="Selected depth"),
               plt.Rectangle((0, 0), 1, 1, color=HS.PATH_FM, alpha=.15, label="Validation selection tolerance")]
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.075, top=0.975, hspace=0.62, wspace=0.10)
    # legend in the first empty panel
    fig.legend(handles=handles, loc="center", ncol=1, fontsize=HS.FS_TICK, frameon=False,
               bbox_to_anchor=spare[0].get_position().bounds, bbox_transform=fig.transFigure)
    fig.supxlabel("Fine-tuned transformer blocks", fontsize=HS.FS_LABEL, y=0.012)
    fig.supylabel("Balanced accuracy", fontsize=HS.FS_LABEL, x=0.008)
    save(fig, "figS09_finetune_depth")


def main():
    apply_style()
    d = pd.read_csv(RESULTS / "finetune_depth" / "validation_ba_by_depth.csv")
    fig_heatmap(d)
    fig_curves(d)


if __name__ == "__main__":
    main()
