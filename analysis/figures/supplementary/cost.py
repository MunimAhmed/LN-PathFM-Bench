"""Supplementary Figures S14 and S15: computational cost.

  S14  cost profile of the 23 encoders: GFLOPs per image, GPU latency, peak GPU memory and training GPU-hours per
       fold model (results/cost/efficiency_summary.csv, training_cost.csv)
  S15  held-out balanced accuracy (five-fold mean +- s.d.) against trainable parameters at the selected
       fine-tuning depth (results/cost/parameters_vs_performance.csv)

    python figures/supplementary/cost.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter

from common import HS, RESULTS, apply_style, save
from labels import MS, FS_LAB, label_orthogonal

COST = RESULTS / "cost"
FAM_ORDER = ("Pathology foundation model", "Natural-image ViT", "ImageNet CNN")
FAM_COL = {"Pathology foundation model": HS.PATH_FM, "Natural-image ViT": HS.VIT, "ImageNet CNN": HS.CNN}
FAM_SHORT = ("Pathology FM", "Natural-image ViT", "ImageNet CNN")


def _mm(fig, l, b, w, h):
    W, H = fig.get_size_inches() / HS.MM
    return fig.add_axes([l / W, b / H, w / W, h / H])


# ---------------------------------------------------------------- S14
def _rows(d: pd.DataFrame):
    """Family blocks (FMs, ViTs, CNNs), each ordered by balanced accuracy; a header gap between blocks."""
    d = d.copy()
    d["fam_rank"] = d.family.map({f: i for i, f in enumerate(FAM_ORDER)})
    d = d.sort_values(["fam_rank", "balanced_accuracy"], ascending=[True, False]).reset_index(drop=True)
    y, pos, heads = [], 0.0, []
    for k, fam in enumerate(FAM_ORDER):
        heads.append((pos, {0: "Pathology FMs", 1: "Natural-image ViTs", 2: "ImageNet CNNs"}[k], FAM_COL[fam]))
        pos += 1.0
        for _ in range(int((d.fam_rank == k).sum())):
            y.append(pos)
            pos += 1.0
        pos += 0.35
    return d, -np.asarray(y), [(-p, t, c) for p, t, c in heads]


def _fmt(v: float) -> str:
    if not np.isfinite(v):
        return ""
    return f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 1 else f"{v:.2f}")


def bar_figure(d: pd.DataFrame, panels, name: str, height_mm: float, label_mm=30.0) -> None:
    d, y, heads = _rows(d)
    col = [FAM_COL[f] for f in d.family]
    fig = plt.figure(figsize=(HS.WIDTH_DOUBLE, height_mm * HS.MM))
    W, H = fig.get_size_inches() / HS.MM
    gap = 5.0
    w = (W - label_mm - 3 - gap * (len(panels) - 1)) / len(panels)
    axes = [_mm(fig, label_mm + i * (w + gap), 10, w, height_mm - 19) for i in range(len(panels))]
    best = int(d.balanced_accuracy.idxmax())
    for i, (ax, p) in enumerate(zip(axes, panels)):
        v = d[p["col"]].to_numpy(float)
        ax.axhspan(y[best] - 0.5, y[best] + 0.5, color="#F1ECF4", zorder=0, lw=0)   # most accurate model
        if p.get("kind") == "dot":
            e = d[p["err"]].to_numpy(float) * p.get("scale", 1)
            v = v * p.get("scale", 1)
            ax.errorbar(v, y, xerr=e, fmt="none", ecolor="#BDBDBD", elinewidth=0.6, zorder=2)
            ax.scatter(v, y, s=14, c=col, edgecolor=HS.BUBBLE_EDGE, linewidths=0.3, zorder=3)
            ax.set_xlim(*p["xlim"])
            ax.xaxis.set_major_locator(MultipleLocator(5))
            for yi, vi, ei in zip(y, v, e):
                ax.text(p["xlim"][1], yi, f"{vi:.1f}", ha="right", va="center", fontsize=HS.FS_MIN, color=HS.INK)
        else:
            err = d[p["err"]].to_numpy(float) if p.get("err") else None
            ax.barh(y, v, height=0.68, color=col, edgecolor="none", zorder=2)
            if err is not None:
                ax.errorbar(v, y, xerr=np.nan_to_num(err), fmt="none", ecolor=HS.INK, elinewidth=0.45, zorder=3)
            top = np.nanmax(v + (np.nan_to_num(err) if err is not None else 0))
            ax.set_xlim(0, top * 1.30)
            for yi, vi, ei in zip(y, v, np.nan_to_num(err) if err is not None else np.zeros_like(v)):
                ax.text(vi + ei + top * 0.02, yi, f"{vi:.{p['dec']}f}" if "dec" in p else _fmt(vi), ha="left",
                        va="center", fontsize=HS.FS_MIN, color=HS.INK)
        ax.set_ylim(min(y) - 0.7, max(h[0] for h in heads) + 0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([HS.model_name(m) + ("*" if k == "conch" else "") for m, k in zip(d.model, d.model_key)]
                           if i == 0 else [])
        if i == 0:
            for t, c in zip(ax.get_yticklabels(), col):
                t.set_color(c)
            for hy, txt, c in heads:
                ax.text(-0.02, hy, txt, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=HS.FS_CELL, fontweight="bold", color=c)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=HS.RULE, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(p["title"], fontsize=HS.FS_LABEL, loc="left", pad=4)
        ax.set_xlabel(p["xlabel"])
        HS.panel_letter(ax, "abcdefg"[i])
    save(fig, name)


def fig_costs(s: pd.DataFrame, tc: pd.DataFrame) -> None:
    d = s.merge(tc[["model_key", "gpu_hours_mean", "gpu_hours_sd"]], on="model_key", how="left")
    panels = [dict(col="gflops_per_image", title="Computation", xlabel="GFLOPs per image"),
              dict(col="latency_ms_b1_fp16", title="GPU latency", xlabel="ms per image (batch size 1)"),
              dict(col="peak_gib_b32_fp16", title="GPU memory", xlabel="Peak memory (GiB, batch size 32)"),
              dict(col="gpu_hours_mean", err="gpu_hours_sd", title="Training", xlabel="GPU-hours per fold model",
                   dec=2)]
    bar_figure(d, panels, "figS14_cost_breakdown", height_mm=110)



# ---------------------------------------------------------------- S15
def fig_parameters(d):
    """Balanced accuracy against trainable parameters (log axis), direct labels."""
    d = d.rename(columns={"balanced_accuracy": "ba"})
    d["family"] = d.family.map(HS.family_of)
    d["label"] = [HS.model_name(m) for m in d.model]
    fig = plt.figure(figsize=(HS.WIDTH_DOUBLE, 110 * HS.MM)); W, H = fig.get_size_inches() / HS.MM
    ax = _mm(fig, 14, 12, 165, 86)
    x, yv, sd = d.trainable_parameters_m.to_numpy(float), 100 * d.ba.to_numpy(float), 100 * d.balanced_accuracy_sd
    ax.errorbar(x, yv, yerr=sd, fmt="none", ecolor="#C9C9C9", elinewidth=0.6, zorder=2)
    for fam in FAM_SHORT:
        sel = (d.family == fam).to_numpy()
        ax.scatter(x[sel], yv[sel], s=MS * HS.MARKER_AREA[HS.FAMILY_MARKER[fam]], marker=HS.FAMILY_MARKER[fam],
                   c=HS.FAMILY_COLOR[fam], edgecolors=HS.BUBBLE_EDGE, linewidths=0.4, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(x.min() / 1.8, x.max() * 2.2)
    ax.set_ylim(yv.min() - 1.2, yv.max() + 1.2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Trainable parameters at the selected depth (millions)"); ax.set_ylabel("Balanced accuracy (%)")
    ax.grid(True, color=HS.RULE, lw=0.5); ax.set_axisbelow(True)
    label_orthogonal(ax, x, yv, list(d.label), colours=[HS.FAMILY_COLOR[f] for f in d.family])
    h = [Line2D([], [], ls="none", marker=HS.FAMILY_MARKER[f], ms=4.2, markerfacecolor=HS.FAMILY_COLOR[f],
                markeredgecolor=HS.BUBBLE_EDGE, markeredgewidth=0.4, label=f) for f in FAM_SHORT]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(14 / W, 102 / H), ncol=3, frameon=False, fontsize=FS_LAB,
               handletextpad=0.3, columnspacing=1.4, borderaxespad=0, borderpad=0)
    save(fig, "figS15_parameters_vs_performance")


def main():
    apply_style()
    fig_costs(pd.read_csv(COST / "efficiency_summary.csv"), pd.read_csv(COST / "training_cost.csv"))
    fig_parameters(pd.read_csv(COST / "parameters_vs_performance.csv"))


if __name__ == "__main__":
    main()
