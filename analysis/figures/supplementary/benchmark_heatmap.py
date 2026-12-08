"""Supplementary Figure S3: all five-fold metrics of the 23 encoders.

Cells give the mean over the five fold models; each column is rescaled across models so that darker means better
(ECE, NLL and Brier score reversed). Rows are ordered by balanced accuracy. Mean confidence is left out.

Reads results/benchmark/per_fold_metrics.csv and encoder_overview.csv.

    python figures/supplementary/benchmark_heatmap.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import HS, RESULTS, save

METRICS = {"acc": "Accuracy", "ba": "Bal. acc.", "f1_macro": "Macro-F1", "f1_weighted": "Weighted F1",
           "f1_0": "F1 (non-prolif.)", "f1_1": "F1 (prolif.)", "rec_0": "Specificity", "rec_1": "Sensitivity",
           "prec_0": "NPV", "prec_1": "PPV", "auroc": "AUROC", "auprc": "PR-AUC", "mcc": "MCC", "ece": "ECE",
           "nll": "NLL", "brier": "Brier"}
LOWER_BETTER = {"ece", "brier", "nll"}
FAMILY_SHORT = {"Pathology foundation model": "Pathology FM", "Natural-image ViT": "Natural-image ViT",
                "ImageNet CNN": "ImageNet CNN"}


def fig_heatmap(folds, overview):
    overview = overview.assign(model=overview.model.map(HS.model_name)).set_index("model")
    order = list(overview.sort_values("ba_mean", ascending=False).index)
    metrics = list(METRICS)
    mean = folds.assign(model=folds.model.map(HS.model_name)).groupby("model")[metrics].mean().reindex(order)
    show = mean.copy()
    for m in metrics:
        show[m] = (mean[m] - mean[m].min()) / (mean[m].max() - mean[m].min() + 1e-12)
        if m in LOWER_BETTER:
            show[m] = 1 - show[m]
    W, H = 183.0, 118.0
    fig = plt.figure(figsize=(W * HS.MM, H * HS.MM))
    left, right, bottom, top = 23.5, 1.5, 14.0, 1.0
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - bottom - top) / H])
    cmap = plt.get_cmap(HS.SEQ_CMAP)
    ax.imshow(show.values, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(METRICS.values(), rotation=45, ha="right", rotation_mode="anchor", fontsize=HS.FS_TICK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=HS.FS_TICK)
    for tick, name in zip(ax.get_yticklabels(), order):
        tick.set_color(HS.FAMILY_COLOR.get(FAMILY_SHORT.get(overview.family[name], ""), HS.INK))
    for i in range(len(order)):
        for j, m in enumerate(metrics):
            v = mean.iloc[i][m]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=HS.FS_CELL,
                        color=HS.cell_text_color(cmap(show.iloc[i][m])))
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "figS03_metric_heatmap")


def main():
    # published with matplotlib's default font, so the house style is not applied here
    fig_heatmap(pd.read_csv(RESULTS / "benchmark" / "per_fold_metrics.csv"),
                pd.read_csv(RESULTS / "benchmark" / "encoder_overview.csv"))


if __name__ == "__main__":
    main()
