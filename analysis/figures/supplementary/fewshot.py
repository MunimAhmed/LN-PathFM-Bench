"""Supplementary Figures S23 and S24: few-shot classification with frozen encoders.

A logistic-regression probe is trained on k labelled glomeruli per class and tested on the held-out biopsies
(mean over draws), for the 11 pathology FMs and 5 natural-image ViTs.

  S23  balanced accuracy against k: thin lines for single models, bold lines for the family medians; the best
       model at the largest k is highlighted
  S24  held-out balanced accuracy of every model at the largest k

Both read results/fewshot/patch_shot_logreg.csv.

    python figures/supplementary/fewshot.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common import HS, RESULTS, apply_style, save

FM, VIT = "Pathology FM", "Natural-image ViT"
FAM_COL = {FM: HS.PATH_FM, VIT: HS.VIT}


def fig_curves(g):
    fig, ax = plt.subplots(figsize=(3.55, 3.0))
    for fam in (VIT, FM):
        for _, gg in g[g.family == fam].groupby("model", sort=False):
            ax.plot(gg.k, gg.ba_mean, color=FAM_COL[fam], lw=1.15, alpha=0.38, marker="o", ms=3.6,
                    markerfacecolor="white", markeredgewidth=0.8)
    for fam in (FM, VIT):
        med = g[g.family == fam].groupby("k").ba_mean.median()
        ax.plot(med.index, med.values, color=FAM_COL[fam], lw=2.5, marker="o", ms=6.2, markerfacecolor="white",
                markeredgewidth=1.3, label=f"{fam} median")
    # highlight the best model at the largest k
    top = g[g.k == g.k.max()].sort_values("ba_mean").iloc[-1]
    gt = g[g.model == top.model]
    col = FAM_COL[top.family]
    ax.plot(gt.k, gt.ba_mean, color=col, lw=1.8, marker="o", ms=4, markerfacecolor="white", markeredgewidth=1.0,
            zorder=4)
    # its name goes in the empty upper-left corner with a short leader to the 2-shot point
    k2 = gt.iloc[min(1, len(gt) - 1)]
    ax.annotate(top.model, xy=(float(k2.k), float(k2.ba_mean)), xytext=(float(gt.k.iloc[0]), float(k2.ba_mean) + 0.04),
                textcoords="data", ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=1, shrinkB=3,
                                connectionstyle="angle,angleA=0,angleB=90,rad=0"))
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _p: f"{int(x)}"))
    ax.set_xlabel("Labelled glomeruli per class")
    ax.set_ylabel("Balanced accuracy")
    ax.yaxis.grid(True, color=HS.RULE, lw=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.24))
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    save(fig, "figS23_fewshot_curves")


def fig_ranking(g):
    end = g[g.k == g.k.max()].sort_values("ba_mean")
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    y = np.arange(len(end))
    ax.bar(y, end.ba_mean, color=end.family.map(FAM_COL).tolist(), width=0.72, edgecolor="white", linewidth=0.4)
    ax.set_xticks(y)
    ax.set_xticklabels(end.model, rotation=55, ha="right", fontsize=7)
    for t, fam in zip(ax.get_xticklabels(), end.family):
        t.set_color(FAM_COL[fam])
    ax.yaxis.grid(True, color=HS.RULE, lw=0.6)
    ax.set_ylabel("Held-out test balanced accuracy")
    # family key in the top-right corner
    items = [(FM, HS.PATH_FM), (VIT, HS.VIT)]
    leg = fig.legend(handles=[Patch(facecolor=c, edgecolor="none", label=n) for n, c in items], loc="upper right",
                     bbox_to_anchor=(0.99, 0.99), fontsize=6, frameon=False, ncol=2, handlelength=1.0,
                     columnspacing=.8, title_fontsize=6)
    for t, (_, c) in zip(leg.get_texts(), items):
        t.set_color(c)
    ax.xaxis.grid(True, color=HS.RULE, lw=0.55)
    ax.set_axisbelow(True)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    save(fig, "figS24_fewshot_ranking")


def main():
    apply_style()
    g = pd.read_csv(RESULTS / "fewshot" / "patch_shot_logreg.csv").rename(columns={"glomeruli_per_class": "k"})
    fig_curves(g)
    fig_ranking(g)


if __name__ == "__main__":
    main()
