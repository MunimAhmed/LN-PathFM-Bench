"""Supplementary Figures S4 and S5: input size (224, 384 and 512 px of the same field of view).

  S4  a, b  held-out balanced accuracy by input size, fine-tuned and frozen encoders, with Holm-adjusted tests
            against 224 px (results/resolution/balanced_accuracy_by_input_size.csv, input_size_contrasts.csv)
      c     pathology FMs at 224 px against the natural-image references at their best input size
            (results/resolution/references_at_best_size.csv)
  S5  control experiments: image detail, upsampling, fine-tuning depth at 512 px, tiling, the 224-px model at
      larger inputs and a head re-fitted at 512 px (input_size_contrasts.csv, virchow2_depth_at_512.csv)

All models use the development-selected fold; held-out set of 1,707 glomerular images.

    python figures/supplementary/resolution.py
"""
import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from common import HS, RESULTS, apply_style, save

RES = RESULTS / "resolution"
NAME = {"virchow2": "Virchow2", "uni2": "UNI2-h", "conch": "CONCH", "glopath": "GloPath",
        "vit_giant_baseline": "ViT-g/14 (DINOv2)", "efficientnet_b5": "CNN (EfficientNet-B5)"}
FAMILY = {"virchow2": "Pathology FM", "uni2": "Pathology FM", "conch": "Pathology FM", "glopath": "Pathology FM",
          "vit_giant_baseline": "Natural-image ViT", "efficientnet_b5": "ImageNet CNN"}
PANEL = ("virchow2", "uni2", "conch", "glopath", "vit_giant_baseline", "efficientnet_b5")     # fine-tuned
FROZEN = ("virchow2", "uni2", "conch", "glopath", "vit_giant_baseline")
TILED = ("virchow2", "uni2")
SIZES_ALL = ("r224", "r384", "r512")


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def _p_vs_224(df, arm, m, v):
    r = df[(df["table"] == f"{arm}_vs_224") & (df["model"] == m) & (df["a"].str.endswith(v))]
    if not len(r):
        return np.nan
    r = r.iloc[0]
    return r["ba_p_holm"] if r["family_complete"] else r["ba_p_holm_present"]


# ---------------------------------------------------------------- S4
SIZE_SHADE = {"r224": 0.38, "r384": 0.68, "r512": 1.0}


def _shade(hex_col, f):
    rgb = np.array(matplotlib.colors.to_rgb(hex_col))
    return tuple(1 - f * (1 - rgb))


SIZE_TXT = {"r224": "224 px", "r384": "384 px", "r512": "512 px"}
FM4 = ("virchow2", "uni2", "conch", "glopath")
NAME2 = {**NAME, "vit_giant_baseline": "ViT-g/14\n(DINOv2)", "efficientnet_b5": "CNN\n(EfficientNet-B5)"}


def _bracket(ax, x1, x2, y, text, h=0.6):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=HS.INK, lw=0.6, clip_on=False)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", fontsize=HS.FS_TICK, color=HS.INK,
            fontweight="bold")


def _family_axis(ax, models, xs):
    ax.set_xticks(xs); ax.set_xticklabels([NAME2[m] for m in models], fontsize=HS.FS_TICK)
    for t_, m in zip(ax.get_xticklabels(), models):
        t_.set_color(HS.FAMILY_COLOR[FAMILY[m]])
    n_fm = sum(m in FM4 for m in models)
    if 0 < n_fm < len(models):
        mid = (xs[n_fm - 1] + xs[n_fm]) / 2
        ax.axvline(mid, color=HS.RULE, lw=0.8, zorder=0)
        ax.text((xs[0] + xs[n_fm - 1]) / 2, 1.0, "Pathology foundation models", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=HS.FS_TICK, color=HS.FAMILY_COLOR["Pathology FM"])
        ax.text((xs[n_fm] + xs[-1]) / 2, 1.0, "Natural-image references", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=HS.FS_TICK, color=HS.FAMILY_COLOR["Natural-image ViT"])


def _titles(ax, letter, title, subtitle=None, x=-0.10):
    """Nature-style panel heading: bold letter, descriptive title, muted one-line subtitle."""
    ax.text(x, 1.20 if subtitle else 1.10, letter, transform=ax.transAxes, fontsize=HS.FS_PANEL, fontweight="bold",
            color=HS.INK, ha="left", va="bottom")
    ax.text(0.0, 1.20 if subtitle else 1.10, title, transform=ax.transAxes, fontsize=HS.FS_LABEL, color=HS.INK,
            ha="left", va="bottom")
    if subtitle:
        ax.text(0.0, 1.115, subtitle, transform=ax.transAxes, fontsize=HS.FS_TICK, color=HS.MUTED, ha="left",
                va="bottom")


def _grouped_size_bars(ax, absba, df, arm, models, title, letter, subtitle=None):
    width = 0.26
    xs = np.arange(len(models), dtype=float)
    top = {}
    for i, m in enumerate(models):
        for j, v in enumerate(SIZES_ALL):
            r = absba[(absba["arm"] == arm) & (absba["model"] == m) & (absba["variant"] == v)]
            if r.empty or r.iloc[0]["status"] != "done":
                continue
            r = r.iloc[0]; x = xs[i] + (j - 1) * width
            ax.bar(x, 100 * r["ba"] - 50, width * 0.92, bottom=50, color=_shade(HS.FAMILY_COLOR[FAMILY[m]],
                   SIZE_SHADE[v]), edgecolor="white", lw=0.4, zorder=2)
            ax.errorbar(x, 100 * r["ba"], yerr=[[100 * (r["ba"] - r["lo"])], [100 * (r["hi"] - r["ba"])]],
                        fmt="none", ecolor=HS.INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
            top[(m, v)] = 100 * r["hi"]
        # brackets: significant changes vs 224 px
        level = max([top.get((m, v), 0) for v in SIZES_ALL] + [0]) + 0.8
        for j, v in enumerate(SIZES_ALL[1:], start=1):
            st = stars(_p_vs_224(df, arm, m, v))
            if st and st != "n.s." and (m, v) in top:
                _bracket(ax, xs[i] - width, xs[i] + (j - 1) * width, level, st)
                level += 4.4
        if all(stars(_p_vs_224(df, arm, m, v)) in ("n.s.", "") for v in SIZES_ALL[1:]):
            ax.text(xs[i], max(top.get((m, v), 0) for v in SIZES_ALL) + 1.0, "n.s.", ha="center", va="bottom",
                    fontsize=HS.FS_TICK, color=HS.MUTED)
    ax.set_ylim(50, 100); ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_ylabel("Held-out balanced accuracy (%)", fontsize=HS.FS_TICK)
    ax.grid(axis="y", color=HS.RULE, lw=0.4); ax.set_axisbelow(True)
    _family_axis(ax, models, xs)
    _titles(ax, letter, title, subtitle)


def story_figure(df, absba, refs):
    fig = plt.figure(figsize=(175 * HS.MM, 114 * HS.MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[6, 5], height_ratios=[1.0, 0.8], hspace=0.62, wspace=0.22,
                          left=0.07, right=0.99, top=0.88, bottom=0.09)
    _grouped_size_bars(fig.add_subplot(gs[0, 0]), absba, df, "R2", list(PANEL), "Fine-tuning", "a")
    _grouped_size_bars(fig.add_subplot(gs[0, 1]), absba, df, "R1", list(FROZEN), "Frozen encoder (MLP probing)", "b")
    leg = [matplotlib.patches.Patch(facecolor=_shade(HS.FAMILY_COLOR["Pathology FM"], SIZE_SHADE[v]),
                                    edgecolor="white", label=SIZE_TXT[v]) for v in SIZES_ALL]
    fig.legend(handles=leg, loc="upper center", ncol=3, fontsize=HS.FS_TICK, frameon=False,
               bbox_to_anchor=(0.5, 0.998), handlelength=1.2, columnspacing=1.6,
               title="Input size (lighter to darker shade of each model's family colour)",
               title_fontsize=HS.FS_TICK)

    # c: FMs at 224 px against the natural-image references at their validation-best size (fine-tuning)
    ax = fig.add_subplot(gs[1, :])
    bars = [(r.model, f"r{r.input_size}") for r in refs.itertuples()]
    vals = list(zip(refs.ba_pct, refs.ci95_lo_pct, refs.ci95_hi_pct))
    xs = np.arange(len(bars), dtype=float)
    for x, (m, v), (b, lo, hi) in zip(xs, bars, vals):
        col = HS.FAMILY_COLOR[FAMILY[m]]
        ax.bar(x, b - 50, 0.5, bottom=50, color=col, edgecolor="white", lw=0.4, zorder=2)
        ax.errorbar(x, b, yerr=[[b - lo], [hi - b]], fmt="none", ecolor=HS.INK, elinewidth=0.6, capsize=1.8, zorder=3)
        ax.text(x, 51.2, f"{b:.1f}", ha="center", va="bottom", fontsize=HS.FS_TICK, color="white", fontweight="bold")
    ymax = max(h for _, _, h in vals) + 0.8
    tested = refs[refs.diff_vs_virchow2_pp.notna()]
    REF_TXT = {"vit_giant_baseline": "ViT-g/14 (DINOv2)", "efficientnet_b5": "EfficientNet-B5"}
    for k, (x, r) in enumerate(zip(xs[-2:], tested.itertuples())):   # reference minus Virchow2, Holm-adjusted
        st = stars(r.holm_p)
        _bracket(ax, xs[0], x, ymax + 1.5 + 6.5 * k, f"{REF_TXT[r.model]} − Virchow2: "
                 + f"{r.diff_vs_virchow2_pp:+.1f}".replace("-", "−") + f" pp  {st if st else 'n.s.'}")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{NAME2[m]}\n{SIZE_TXT[v]}" for m, v in bars], fontsize=HS.FS_TICK)
    ax.set_ylim(50, 111); ax.set_yticks([50, 60, 70, 80, 90, 100]); ax.spines["left"].set_bounds(50, 100)
    ax.set_ylabel("Held-out balanced\naccuracy (%)", fontsize=HS.FS_TICK)
    ax.grid(axis="y", color=HS.RULE, lw=0.4); ax.set_axisbelow(True)
    ax.set_xlim(-0.6, len(bars) - 0.4)
    _family_axis(ax, [m for m, _ in bars], xs)
    ax.set_xticklabels([f"{NAME[m]}\n{SIZE_TXT[v]}" for m, v in bars], fontsize=HS.FS_TICK)
    for t_, (m, _) in zip(ax.get_xticklabels(), bars):
        t_.set_color(HS.FAMILY_COLOR[FAMILY[m]])
    _titles(ax, "c", "Pathology FMs at 224 px vs natural-image references at their best input size", x=-0.085)
    save(fig, "figS04_input_size")


# ---------------------------------------------------------------- S5
CNN_SHARED = "CNN (EfficientNet-B5)\u2020"      # controls use the shared transformer recipe for the CNN


def _forest(ax, rows, title, xlim=8.0, xlabel="\u0394 balanced accuracy (pp)"):
    """rows: list of (label, family, diff, lo, hi, p_holm[, marker_override, color_alpha])."""
    ys = list(range(len(rows)))[::-1]
    ax.axvline(0, color=HS.REF_LINE, lw=0.6, ls=(0, (3, 2)), zorder=0)
    for y, r in zip(ys, rows):
        lab, fam, d, lo, hi, p = r[:6]
        col = HS.FAMILY_COLOR[fam]; mk = HS.FAMILY_MARKER[fam]
        ax.axhline(y, color=HS.RULE, lw=0.4, zorder=0)
        sig = np.isfinite(p) and p < 0.05
        ax.plot([max(lo, -xlim), min(hi, xlim)], [y, y], color=col, lw=1.0, zorder=2)
        if -xlim <= d <= xlim:
            ax.plot(d, y, marker=mk, ms=4.4, mfc=col if sig else "white", mec=col, mew=1.0, zorder=3)
        else:
            xd = xlim if d > 0 else -xlim
            ax.annotate("", xy=(xd, y), xytext=(xd - np.sign(d) * 0.2 * xlim, y),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, mutation_scale=7))
        ax.text(xlim * 1.08, y, f"{d:+.1f} {stars(p)}", ha="left", va="center", fontsize=HS.FS_TICK,
                color=HS.INK if sig else HS.MUTED, fontweight="bold" if sig else "regular", clip_on=False)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=HS.FS_TICK)
    ax.set_xlim(-xlim, xlim); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks(np.linspace(-xlim, xlim, 5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=HS.FS_TICK, color=HS.MUTED, labelpad=2)
    ax.set_title(title, fontsize=HS.FS_LABEL, color=HS.INK, pad=3, loc="left")


def _rows(df, table, models, size_suffix=None, label_fn=None):
    out = []
    for m in models:
        r = df[(df["table"] == table) & (df["model"] == m)]
        if size_suffix:
            r = r[r["a"].str.endswith(size_suffix)]
        if not len(r):
            continue
        r = r.iloc[0]
        p = r["ba_p_holm"] if r["family_complete"] else r["ba_p_holm_present"]
        name = label_fn(m) if label_fn else (CNN_SHARED if m == "efficientnet_b5" else NAME[m])
        out.append((name, FAMILY[m], 100 * r["ba_diff"], 100 * r["ba_diff_lo"], 100 * r["ba_diff_hi"], p))
    return out


def controls_figure(df, depth):
    fig = plt.figure(figsize=(172 * HS.MM, 160 * HS.MM))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.6], hspace=0.62, wspace=0.95, left=0.16, right=0.93,
                          top=0.96, bottom=0.06)
    panel = list(PANEL)
    ax = fig.add_subplot(gs[0, 0])
    _forest(ax, _rows(df, "C1_real512_vs_up512", panel), "a  Image detail")
    ax = fig.add_subplot(gs[0, 1])
    _forest(ax, _rows(df, "C1_up512_vs_224", panel), "b  Input size", xlim=14)
    # c: Virchow2 at 512 px with different numbers of unfrozen blocks; dashed line, 224 px
    ax = fig.add_subplot(gs[1, 0])
    depths = [10, 14, 18, 22, 26]
    pts = depth[depth.input_size == 512]
    rb = depth[depth.input_size == 224].ba_pct.iloc[0]
    col = HS.FAMILY_COLOR["Pathology FM"]
    ax.axhline(rb, color=HS.REF_LINE, lw=0.8, ls=(0, (3, 2)))
    ax.text(depths[-1] + 1.2, rb + 0.25, "224 px", va="bottom", fontsize=HS.FS_TICK, color=HS.MUTED)
    ax.plot(pts.unfrozen_blocks.tolist(), pts.ba_pct.tolist(), color=col, lw=1.0)
    for r in pts.itertuples():
        ax.plot([r.unfrozen_blocks, r.unfrozen_blocks], [r.ci95_lo_pct, r.ci95_hi_pct], color=col, lw=0.8)
        ax.plot(r.unfrozen_blocks, r.ba_pct, marker="o", ms=4.4, mfc=col if r.selected_depth else "white", mec=col,
                mew=1.0)
    ax.set_xticks(depths); ax.set_xlim(8, 32)
    ax.set_xlabel("Unfrozen blocks (Virchow2, 512 px)", fontsize=HS.FS_TICK, color=HS.MUTED)
    ax.set_ylabel("Held-out BA (%)", fontsize=HS.FS_TICK)
    ax.grid(axis="y", color=HS.RULE, lw=0.4); ax.set_axisbelow(True)
    ax.set_title("c  Fine-tuning depth at 512 px", fontsize=HS.FS_LABEL, color=HS.INK, pad=3, loc="left")
    # d: 2 x 2 tiles of the 512-px image against the whole image
    ax = fig.add_subplot(gs[1, 1])
    _forest(ax, _rows(df, "C4_tiles_vs_whole512", list(TILED)), "d  Tiles vs whole image")
    # e: the fine-tuned 224-px model applied unchanged to larger inputs
    ax = fig.add_subplot(gs[2, 0])
    rows = []
    for size, tag in (("r384", "384"), ("r512", "512")):
        rows += [(f"{x[0]}  @{tag}",) + tuple(x[1:]) for x in _rows(df, "E1_224model_at_size_vs_224", panel, size)]
    _forest(ax, rows, "e  224-px model at larger inputs", xlim=20)
    # f: the same model with its MLP head re-fitted at 512 px
    ax = fig.add_subplot(gs[2, 1])
    _forest(ax, _rows(df, "E2_refit512_vs_224", panel), "f  Head re-fitted at 512 px")
    save(fig, "figS05_input_size_controls")


def main():
    apply_style()
    df = pd.read_csv(RES / "input_size_contrasts.csv")
    story_figure(df, pd.read_csv(RES / "balanced_accuracy_by_input_size.csv"), pd.read_csv(RES / "references_at_best_size.csv"))
    controls_figure(df, pd.read_csv(RES / "virchow2_depth_at_512.csv"))


if __name__ == "__main__":
    main()
