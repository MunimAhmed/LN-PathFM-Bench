"""Supplementary Figures S6 and S7: stains.

  S6  example held-out glomeruli from one test biopsy, non-proliferative and proliferative, in H&E, PAS, trichrome
      and Jones silver (results/stain/example_glomeruli.csv gives the HDF5 row of each image; in each stain and
      class the glomerulus whose fine-tuned Virchow2 probability is closest to the median was chosen)
  S7  balanced accuracy per stain for the 16 transformers, frozen-encoder linear probe against fine-tuned
      five-fold mean; stars mark the fine-tuning gain (paired biopsy bootstrap, Holm across the 64 model-stain
      gains) (results/stain/frozen_vs_finetuned_by_stain.csv)

S6 needs the image file data/images_224_new.hdf5 (or the path in LNPFM_HDF5), which is not shared; without it only S7
is drawn.

    python figures/supplementary/stain.py
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common import DATA, HS, RESULTS, apply_style, save

HDF5 = Path(os.environ.get("LNPFM_HDF5", DATA / "images_224_new.hdf5"))
STAINS = ("H&E", "PAS", "Trichrome", "Jones silver")
STAIN_SHORT = {"H&E": "H&E", "PAS": "PAS", "Trichrome": "TRI", "Jones silver": "JS"}
FROZEN_FACE = {"Pathology FM": "#C9B3D1", "Natural-image ViT": "#A9CBE0"}


def holm(p):
    p = np.asarray(p, float)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def stars(p):
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))


def light_axes(ax):
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9A9A9A")
        ax.spines[s].set_linewidth(0.5)
    ax.tick_params(colors=HS.MUTED, width=0.5, length=2)
    ax.grid(axis="y", color="#ECECEC", lw=0.5)
    ax.set_axisbelow(True)


def fig_examples(ex):
    head_w, head_h, tile, gap = 7.0, 6.0, 41.5, 1.6
    W = head_w + 4 * tile + 3 * gap + 0.5
    H = head_h + 2 * tile + gap + 0.5
    fig = plt.figure(figsize=(W * HS.MM, H * HS.MM))
    import h5py
    with h5py.File(HDF5, "r") as f:
        imgs = f["images"]
        for ri, c in enumerate((0, 1)):
            for ci, s in enumerate(STAINS):
                r = ex[(ex.y_true == c) & (ex.stain == s)].iloc[0]
                x0 = head_w + ci * (tile + gap)
                y0 = H - head_h - (ri + 1) * tile - ri * gap
                ax = fig.add_axes([x0 / W, y0 / H, tile / W, tile / H])
                ax.imshow(imgs[int(r.hdf5_index)], interpolation="lanczos")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(0.6)
                    sp.set_edgecolor("#6B6B6B")
                if ri == 0:
                    fig.text((x0 + tile / 2) / W, (H - head_h + 1.2) / H, s, ha="center", va="bottom",
                             fontsize=HS.FS_LABEL, color=HS.INK)
            yc = H - head_h - ri * (tile + gap) - tile / 2
            fig.text((head_w - 2.0) / W, yc / H, ("Non-proliferative", "Proliferative")[c], rotation=90, ha="center",
                     va="center", fontsize=HS.FS_LABEL, color=HS.PROLIF if c == 1 else HS.INK)
    save(fig, "figS06_stain_examples")


def fig_frozen_vs_finetuned(lt):
    lt = lt.assign(family=lt.family.where(lt.family == "Pathology FM", "Natural-image ViT"))
    d = lt[(lt.metric == "ba") & lt.subset.isin(STAINS)].copy()
    d["stars"] = [stars(p) for p in holm(d.gain_p.to_numpy())]
    overall = lt[(lt.metric == "ba") & (lt.subset == "All")].set_index("model")
    # pathology FMs first, then the ViTs, each by overall fine-tuned balanced accuracy
    order = list(overall.assign(fm=overall.family == "Pathology FM")
                 .sort_values(["fm", "finetuned_fold_mean"], ascending=[False, False], kind="stable").index)
    plt.rcParams["hatch.linewidth"] = 0.45
    fig, axes = plt.subplots(4, 4, figsize=(179 * HS.MM, 158 * HS.MM), sharey=True, sharex=True)
    w = 0.38
    for ax, m in zip(axes.ravel(), order):
        fam = overall.family[m]
        c = HS.FAMILY_COLOR[fam]
        sub = d[d.model == m].set_index("subset")
        for j, s in enumerate(STAINS):
            r = sub.loc[s]
            ax.bar(j - w / 2 - 0.01, 100 * r.frozen, width=w, color=FROZEN_FACE[fam], edgecolor=c, lw=0.5,
                   hatch="////", zorder=2)
            ax.bar(j + w / 2 + 0.01, 100 * r.finetuned_fold_mean, width=w, color=c, lw=0, zorder=2)
            if r.stars:
                top = 100 * max(r.frozen, r.finetuned_fold_mean)
                ax.text(j, top + 1.0, r.stars, ha="center", va="bottom", fontsize=HS.FS_TICK, color=HS.INK)
        ax.set_title(HS.model_name(m), fontsize=HS.FS_LABEL, color=c, pad=2, loc="center")
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.6, len(STAINS) - 0.4)
        ax.set_xticks(range(len(STAINS)), [STAIN_SHORT[s] for s in STAINS], fontsize=HS.FS_TICK)
        light_axes(ax)
        ax.spines["left"].set_bounds(0, 100)
        ax.tick_params(axis="x", length=0)
    fig.text(0.012, 0.52, "Balanced accuracy (%)", rotation=90, ha="left", va="center", fontsize=HS.FS_LABEL)
    for ax in axes[:, 1:].ravel():
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor="#DDDDDD", edgecolor="#555555", hatch="////", lw=0.5, label="Frozen encoder"),
               Patch(facecolor="#555555", lw=0, label="Fine-tuned"),
               Patch(facecolor=HS.FAMILY_COLOR["Pathology FM"], lw=0, label="Pathology FMs"),
               Patch(facecolor=HS.FAMILY_COLOR["Natural-image ViT"], lw=0, label="Natural-image ViTs")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.035), ncol=4, fontsize=HS.FS_TICK,
               handlelength=1.6, handleheight=1.0, columnspacing=1.6)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.965, bottom=0.075, hspace=0.36, wspace=0.08)
    save(fig, "figS07_stain_frozen_vs_finetuned")


def main():
    apply_style()
    fig_frozen_vs_finetuned(pd.read_csv(RESULTS / "stain" / "frozen_vs_finetuned_by_stain.csv"))
    if HDF5.exists():
        fig_examples(pd.read_csv(RESULTS / "stain" / "example_glomeruli.csv"))
    else:
        print(f"S6 skipped: {HDF5} not found (the glomerulus images are not shared)")


if __name__ == "__main__":
    main()
