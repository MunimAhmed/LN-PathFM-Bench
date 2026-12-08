"""Figure 4: robustness to backbone, input size and stain.

  a  pathology FM against its size-matched natural-image reference, fold ensembles   results/robustness/matched_reference_comparison.csv
     (95% biopsy-bootstrap CIs, paired difference, Holm-adjusted stars)
  b  input size 224/384/512 px, fine-tuned and frozen encoders                       results/resolution/balanced_accuracy_by_input_size.csv
     (development-selected fold; stars against 224 px, Holm-adjusted)                 results/resolution/input_size_contrasts.csv
  c-e  balanced accuracy, AUROC and accuracy by stain; encoders and family mean +- s.d. results/stain/metrics_by_stain.csv
  f  frozen encoder against fine-tuned, family means by stain                         results/stain/frozen_vs_finetuned_by_stain.csv
                                                                                      results/stain/finetuning_gain_tests.csv

    python figures/fig4_robustness.py
"""
from print_style import *   # noqa: F401,F403

FM_C, VIT_C, CNN_C = COLOR["Pathology FM"], COLOR["Natural-image ViT"], COLOR["ImageNet CNN"]
STAINS = ["H&E", "PAS", "Trichrome", "Jones silver"]
FAMX = {**FAM, "ImageNet ViT": "Natural-image ViT"}       # the stain tables call the natural-image ViTs "ImageNet ViT"
STAIN_TXT = {"H&E": "H&E", "PAS": "PAS", "Trichrome": "Trichrome", "Jones silver": "Jones\nsilver"}
SIZE_SHADE = {"r224": 0.38, "r384": 0.68, "r512": 1.0}     # input size shown as a lighter-to-darker family colour


def _shade(hex_col, f):
    rgb = np.array(matplotlib.colors.to_rgb(hex_col))
    return tuple(1 - f * (1 - rgb))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


W_MM, H_MM = 183, 170
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))


def axes_mm(left, top, width, height):
    return fig.add_axes([left / W_MM, 1 - (top + height) / H_MM, width / W_MM, height / H_MM])


def mm_text(x, y, s, **kw):
    fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


# ---------------------------------------------------------------- a: FM vs size-matched reference (fold ensembles)
fa = pd.read_csv(RESULTS / "robustness/matched_reference_comparison.csv").sort_values("ba_fm", ascending=False)
REFN = {"ViT-H/14": "ViT-H/14 (MAE)", "ViT-g/14": "ViT-g/14 (DINOv2)", "ViT-L/16": "ViT-L/16 (MAE)", "ViT-B/16": "ViT-B/16 (MAE)"}
n = len(fa); assert n == 11
TOP_A, ROW = 9, 3.0
H_A = n * ROW
ax_l = axes_mm(60, TOP_A, 64, H_A)
ax_r = axes_mm(131, TOP_A, 38, H_A)
yy = np.arange(n)[::-1]
for ax in (ax_l, ax_r):
    for k in range(n):
        if k % 2 == 0:
            ax.axhspan(yy[k] - 0.5, yy[k] + 0.5, color="#F3F1F4", lw=0, zorder=0)
    ax.set_ylim(-0.5, n - 0.5); ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", labelsize=FS_TICK)
off = 0.17
for k, r in enumerate(fa.itertuples()):
    y = yy[k]
    ax_l.plot([100 * r.ba_fm_ci95_lo, 100 * r.ba_fm_ci95_hi], [y + off] * 2, color=FM_C, lw=0.9, zorder=2)
    ax_l.scatter([100 * r.ba_fm], [y + off], s=18, color=FM_C, edgecolor="white", lw=0.4, zorder=3)
    ax_l.plot([100 * r.ba_vit_ci95_lo, 100 * r.ba_vit_ci95_hi], [y - off] * 2, color=VIT_C, lw=0.9, zorder=2)
    ax_l.scatter([100 * r.ba_vit], [y - off], s=16, facecolor="white", edgecolor=VIT_C, lw=0.9, zorder=3)
    sig = r.holm_adjusted_p < 0.05
    col = HS.INK if sig else "#8C8C8C"
    ax_r.plot([100 * r.delta_ci95_lo, 100 * r.delta_ci95_hi], [y] * 2, color=col, lw=0.9, zorder=2)
    ax_r.scatter([100 * r.delta_ba], [y], s=22 if sig else 16, marker="D" if sig else "o",
                 facecolor=HS.INK if sig else "white", edgecolor=col, lw=0.8, zorder=3)
    # one name column: "Virchow2 vs ViT-H/14 (MAE)"; bold when significant
    yfig = TOP_A + (n - 1 - y + 0.5) * ROW
    w = "bold" if sig else "normal"
    mm_text(30.5, yfig, r.foundation_model, ha="right", va="center", fontsize=FS_NAME, color=FM_C, fontweight=w)
    mm_text(32, yfig, "vs", ha="left", va="center", fontsize=FS_NAME, color=HS.MUTED)
    mm_text(35.5, yfig, REFN[r.imagenet_vit], ha="left", va="center", fontsize=FS_NAME, color=VIT_C, fontweight=w)
    st = stars(r.holm_adjusted_p)
    mm_text(176, yfig, st, ha="center", va="center", fontsize=FS_LABEL if st != "n.s." else FS_TICK,
            color=HS.INK if sig else "#8C8C8C", fontweight="bold" if sig else "normal")
ax_l.set_xlim(75, 95); ax_l.set_xticks([75, 80, 85, 90, 95])
ax_r.set_xlim(-6, 10); ax_r.set_xticks([-5, 0, 5, 10])
ax_r.axvline(0, ls="--", color=HS.REF_LINE, lw=0.6, zorder=1)
for ax in (ax_l, ax_r):
    ax.grid(True, axis="x", color=HS.RULE, lw=0.5, zorder=0); ax.set_axisbelow(True)
mm_text(31.5, TOP_A - 1.3, "Pathology FM vs size-matched reference", ha="center", va="bottom", fontsize=FS_LABEL)
mm_text(92, TOP_A - 1.3, "Fold-ensemble balanced accuracy (%)", ha="center", va="bottom", fontsize=FS_LABEL)
mm_text(150, TOP_A - 1.3, "FM − reference (pp)", ha="center", va="bottom", fontsize=FS_LABEL)
mm_text(176, TOP_A - 1.3, "Holm", ha="center", va="bottom", fontsize=FS_TICK, color=HS.MUTED)
# no marker key: the filled purple marker is the FM named in purple, the open blue one its reference

# ---------------------------------------------------------------- b: input size
absba = pd.read_csv(RESULTS / "resolution/balanced_accuracy_by_input_size.csv")
forest = pd.read_csv(RESULTS / "resolution/input_size_contrasts.csv")   # EfficientNet-B5 at its native recipe
SIZES = ["r224", "r384", "r512"]
RES_NAME = {"virchow2": "Virchow2", "uni2": "UNI2-h", "conch": "CONCH", "glopath": "GloPath",
            "vit_giant_baseline": "ViT-g/14\n(DINOv2)", "efficientnet_b5": "EfficientNet-\nB5"}
RES_FAM = {"virchow2": "Pathology FM", "uni2": "Pathology FM", "conch": "Pathology FM", "glopath": "Pathology FM",
           "vit_giant_baseline": "Natural-image ViT", "efficientnet_b5": "ImageNet CNN"}


def p_vs_224(arm, m, v):
    r = forest[(forest.table == f"{arm}_vs_224") & (forest.model == m) & forest.a.str.endswith(v)]
    if not len(r):
        return np.nan
    r = r.iloc[0]
    return r.ba_p_holm if r.family_complete else r.ba_p_holm_present


TOP_B, H_B = 55, 28
res_axes = []
for k, (arm, models, title, left, width) in enumerate((
        ("R2", ["virchow2", "uni2", "conch", "glopath", "vit_giant_baseline", "efficientnet_b5"], "Fine-tuning", 13, 90),
        ("R1", ["virchow2", "uni2", "conch", "glopath", "vit_giant_baseline"], "Frozen encoder (MLP probing)", 110, 71))):
    ax = axes_mm(left, TOP_B, width, H_B)
    res_axes.append(ax)
    wbar = 0.27
    for i, m in enumerate(models):
        tops = {}
        for j, v in enumerate(SIZES):
            r = absba[(absba.arm == arm) & (absba.model == m) & (absba.variant == v)].iloc[0]
            x = i + (j - 1) * wbar
            ax.bar(x, 100 * r.ba - 50, wbar * 0.9, bottom=50, color=_shade(COLOR[RES_FAM[m]], SIZE_SHADE[v]),
                   edgecolor="white", lw=0.3, zorder=2)
            ax.plot([x, x], [100 * r.lo, 100 * r.hi], color=HS.INK, lw=0.55, zorder=3)
            tops[v] = 100 * r.hi
        level = max(tops.values()) + 1.0
        sig_any = False
        for j, v in enumerate(SIZES[1:], start=1):
            st = stars(p_vs_224(arm, m, v))
            if st != "n.s.":
                sig_any = True
                xa, xb = i - wbar, i + (j - 1) * wbar
                ax.plot([xa, xa, xb, xb], [level - 0.8, level, level, level - 0.8], color=HS.INK, lw=0.5)
                ax.text((xa + xb) / 2, level - 0.3, st, ha="center", va="bottom", fontsize=FS_TICK, color=HS.INK)
                level += 3.6
        if not sig_any:
            ax.text(i, max(tops.values()) + 0.8, "n.s.", ha="center", va="bottom", fontsize=FS_TICK - 0.5, color="#8C8C8C")
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_ylim(50, 100); ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([RES_NAME[m].replace("-\nB5", "-B5") for m in models], fontsize=FS_NAME - 0.5)
    for t, m in zip(ax.get_xticklabels(), models):
        t.set_color(COLOR[RES_FAM[m]])
    ax.set_title(title, fontsize=FS_LABEL, pad=2)
    grid(ax, "y")
    if k == 0:
        ax.set_ylabel("Balanced accuracy (%)")
    else:
        ax.tick_params(axis="y", labelleft=False)
# size key: lighter to darker shade of each family colour
for j, v in enumerate(SIZES):
    x0 = 50 + j * 14
    fig.patches.append(plt.Rectangle(((x0) / W_MM, 1 - (TOP_B - 6.4) / H_MM), 3 / W_MM, 2.2 / H_MM,
                                     transform=fig.transFigure, color=_shade(FM_C, SIZE_SHADE[v]), lw=0))
    mm_text(x0 + 3.8, TOP_B - 5.3, f"{v[1:]} px", ha="left", va="center", fontsize=FS_TICK)
mm_text(48.5, TOP_B - 5.3, "Input size:", ha="right", va="center", fontsize=FS_TICK)

# ---------------------------------------------------------------- c-e: by stain and family
t1 = pd.read_csv(RESULTS / "stain/metrics_by_stain.csv")
t1 = t1[t1.subset.isin(STAINS)].copy()
t1["fam"] = t1.family.map(FAMX)
assert t1.fam.notna().all() and t1[t1.metric == "ba"].groupby("subset").size().eq(23).all()
FAMS3 = ["Pathology FM", "Natural-image ViT", "ImageNet CNN"]
TOP_C, H_C = 97, 28


def stain_panel(ax, metric, scale, ylabel, ylim, ticks, title):
    """Faint markers, encoders (five-fold means); large markers, family mean +- s.d. across encoders."""
    rng = np.random.default_rng(3)
    d = t1[t1.metric == metric]
    for si, st_ in enumerate(STAINS):
        for fi, f in enumerate(FAMS3):
            v = scale * d[(d.subset == st_) & (d.fam == f)].fold_mean.to_numpy()
            x = si + (fi - 1) * 0.26
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=5, marker=MARKER[f], color=COLOR[f], alpha=0.35,
                       lw=0, zorder=2)
            ax.plot([x, x], [v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1)], color=COLOR[f], lw=0.9, zorder=3)
            ax.scatter([x], [v.mean()], s=22, marker=MARKER[f], color=COLOR[f], edgecolor="white", lw=0.5, zorder=4)
    ax.set_xlim(-0.55, 3.55); ax.set_ylim(*ylim); ax.set_yticks(ticks)
    ax.set_xticks(range(4)); ax.set_xticklabels([STAIN_TXT[s] for s in STAINS], fontsize=FS_NAME - 0.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=FS_LABEL, pad=2)
    for xv in (0.5, 1.5, 2.5):
        ax.axvline(xv, color=HS.RULE, lw=0.5, zorder=0)
    grid(ax, "y")


ax_c = axes_mm(13, TOP_C, 47, H_C)
stain_panel(ax_c, "ba", 100, "Balanced accuracy (%)", (70, 91.5), [75, 80, 85, 90], "Balanced accuracy")
key_c = [Line2D([], [], ls="", marker=MARKER[f], ms=4.2 * (0.9 if MARKER[f] == "s" else 1), color=COLOR[f], mec="white",
                mew=0.4, label=f) for f in FAMS3]
ax_c.legend(handles=key_c, loc="lower center", ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.8,
            borderaxespad=0.15, labelspacing=0.2, fontsize=FS_TICK - 0.5)     # the family key of the whole figure
ax_d = axes_mm(74, TOP_C, 47, H_C)
stain_panel(ax_d, "auroc", 1, "AUROC", (0.845, 0.97), [0.86, 0.90, 0.94], "AUROC")
ax_e = axes_mm(134, TOP_C, 47, H_C)
stain_panel(ax_e, "acc", 100, "Accuracy (%)", (80, 92.5), [80, 84, 88, 92], "Accuracy")

# ---------------------------------------------------------------- f: frozen vs fine-tuned
ft = pd.read_csv(RESULTS / "stain/frozen_vs_finetuned_by_stain.csv")
ft = ft[(ft.metric == "ba") & ft.subset.isin(STAINS)].copy()
ft["fam"] = ft.family.map(FAMX)
assert ft.fam.notna().all()
sig_ft = pd.read_csv(RESULTS / "stain/finetuning_gain_tests.csv")
sig_ft["fam"] = sig_ft.family.map(FAMX)
assert sig_ft.fam.notna().all()
FROZEN_FACE = {"Pathology FM": "#C9B3D1", "Natural-image ViT": "#A9CBE0"}
plt.rcParams["hatch.linewidth"] = KI_MIN_LW
TOP_F, H_F = 139, 24
ax_f = axes_mm(13, TOP_F, 168, H_F)
FAMS2 = ["Pathology FM", "Natural-image ViT"]
wb = 0.19
for si, st_ in enumerate(STAINS):
    for fi, f in enumerate(FAMS2):
        sub = ft[(ft.subset == st_) & (ft.fam == f)]
        c = COLOR[f]
        tops = []
        for bi, (col, frozen) in enumerate((("frozen", True), ("finetuned_fold_mean", False))):
            v = 100 * sub[col].to_numpy()
            m, sd = v.mean(), v.std(ddof=1)
            x = si + (fi - 0.5) * 0.44 + (bi - 0.5) * wb * 1.04
            ax_f.bar(x, m, width=wb, color=FROZEN_FACE[f] if frozen else c, edgecolor=c if frozen else None,
                     lw=0.6 if frozen else 0, hatch="////" if frozen else None, zorder=2)
            ax_f.plot([x, x], [m - sd, m + sd], color="#4A4A4A", lw=0.55, zorder=4)
            ax_f.text(x, m + sd + 1.0, f"{m:.1f}", ha="center", va="bottom", fontsize=FS_TICK - 1, color=HS.INK,
                      zorder=5)
            tops.append(m + sd + 16.0)            # bracket clears the value label (scaled to the 24-mm panel)
        p = sig_ft[(sig_ft.stain == st_) & (sig_ft.fam == f)].holm_p.iloc[0]
        xa = si + (fi - 0.5) * 0.44 - 0.5 * wb * 1.04
        xb = si + (fi - 0.5) * 0.44 + 0.5 * wb * 1.04
        yb = max(tops)
        ax_f.plot([xa, xa, xb, xb], [yb - 1.2, yb, yb, yb - 1.2], color=HS.INK, lw=0.5)
        ax_f.text((xa + xb) / 2, yb - 0.4, stars(p), ha="center", va="bottom", fontsize=FS_TICK, color=HS.INK)
ax_f.set_xlim(-0.5, 3.5); ax_f.set_ylim(0, 126); ax_f.set_yticks([0, 25, 50, 75, 100])
ax_f.set_xticks(range(4)); ax_f.set_xticklabels([s.replace("\n", " ") for s in (STAIN_TXT[s] for s in STAINS)],
                                                 fontsize=FS_NAME)
for xv in (0.5, 1.5, 2.5):
    ax_f.axvline(xv, color=HS.RULE, lw=0.6, zorder=0)
ax_f.set_ylabel("Balanced accuracy (%)")
ax_f.set_title("Frozen encoder versus fine-tuned, by stain", fontsize=FS_LABEL, pad=2)
grid(ax_f, "y")
key_f = [plt.Rectangle((0, 0), 1, 1, facecolor="#E6E6E6", edgecolor=HS.MUTED, hatch="////", lw=0.6,
                       label="Frozen encoder (hatched)"),
         plt.Rectangle((0, 0), 1, 1, facecolor=HS.MUTED, label="Fine-tuned (solid)")]     # family by colour (key in c)
ax_f.legend(handles=key_f, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, handlelength=1.4,
            handleheight=0.9, handletextpad=0.35, columnspacing=1.2, borderaxespad=0.1, fontsize=FS_TICK - 0.5)

for letter, left, top in (("a", 0.5, 1), ("b", 0.5, TOP_B - 7), ("c", 0.5, TOP_C - 4.5), ("d", 62, TOP_C - 4.5),
                          ("e", 122, TOP_C - 4.5), ("f", 0.5, TOP_F - 4.5)):
    mm_text(left, top, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
ki_finalize(fig)
fig.savefig(OUT / "fig4_robustness.pdf", dpi=600)
fig.savefig(OUT / "fig4_robustness.png", dpi=200)

# numbers quoted in the legend
print("a:", [(r.foundation_model, round(100 * r.ba_fm, 1), round(100 * r.ba_vit, 1), round(100 * r.delta_ba, 1),
              stars(r.holm_adjusted_p)) for r in fa.itertuples()])
for met in ("ba", "auroc", "acc"):
    print(met, "family means by stain:", t1[t1.metric == met].groupby(["fam", "subset"]).fold_mean.mean().round(3).to_dict())
print("f:", [(r.stain, r.fam, round(100 * r.gain, 1), stars(r.holm_p)) for r in sig_ft.itertuples()])
print("wrote", OUT / "fig4_robustness.pdf")
