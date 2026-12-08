"""Figure 1: threshold-based performance of the 23 encoders on the held-out test set.

  a  balanced accuracy of each encoder's five fold models        results/benchmark/fold_balanced_accuracy.csv
  b  sensitivity against specificity, marker area = parameters    results/benchmark/operating_points.csv
  c  proliferative precision against sensitivity                  results/benchmark/classwise_recall_precision.csv
  d  negative predictive value against specificity                (same file)

    python figures/fig1_threshold_performance.py
"""
from print_style import *   # noqa: F401,F403


# ---------------------------------------------------------------- data (shown in percent)
ba = pd.read_csv(RESULTS / "benchmark/fold_balanced_accuracy.csv")
op = pd.read_csv(RESULTS / "benchmark/operating_points.csv")
cw = pd.read_csv(RESULTS / "benchmark/classwise_recall_precision.csv")
SHORT_VIT = {"ViT-g/14 (DINOv2)": "ViT-g/14", "ViT-H/14 (MAE)": "ViT-H/14", "ViT-L/16 (MAE)": "ViT-L/16",
             "ViT-B/16 (MAE)": "ViT-B/16", "ViT-Ti/16 (supervised)": "ViT-Ti/16"}
for d in (ba, op, cw):
    d["fam"] = d.family.map(FAM)
    d["name"] = d.model.map(name)
    d["short"] = d.name.map(lambda n: SHORT_VIT.get(n, n))   # scatter labels: the blue colour marks the natural-image ViTs
assert len(ba) == 115 and len(op) == 23 and len(cw) == 23

W_MM, H_MM = 183, 178
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))


def axes_mm(left, top, width, height):
    """Axes from millimetres measured from the top-left corner of the figure."""
    return fig.add_axes([left / W_MM, 1 - (top + height) / H_MM, width / W_MM, height / H_MM])


ax_a = axes_mm(13, 3, 168, 33)          # model names below, to ~54 mm
ax_b = axes_mm(13, 57, 168, 40)         # x label below, to ~107 mm
ax_c1 = axes_mm(13, 115, 86, 52)       # c: the proliferative class spreads over a wider recall range
ax_c2 = axes_mm(114, 115, 67, 52)      # d

# ---------------------------------------------------------------- a: balanced accuracy, five fold models
order = ba.drop_duplicates("model").sort_values("plot_position")
pos = {m: k for k, m in enumerate(order.model)}
rng = np.random.default_rng(7)
for m, g in ba.groupby("model"):
    x, f = pos[m], FAM[g.family.iloc[0]]
    v = 100 * g.balanced_accuracy.to_numpy()
    p25, med, p75 = np.percentile(v, [25, 50, 75])
    lo = v[v >= p25 - 1.5 * (p75 - p25)].min(); hi = v[v <= p75 + 1.5 * (p75 - p25)].max()
    ax_a.add_patch(plt.Rectangle((x - 0.32, p25), 0.64, p75 - p25, facecolor=COLOR[f], alpha=0.35, lw=0, zorder=2))
    ax_a.plot([x - 0.32, x + 0.32], [med, med], color=HS.INK, lw=1.1, zorder=3)
    ax_a.plot([x, x], [lo, p25], color=HS.INK, lw=0.7, zorder=2); ax_a.plot([x, x], [p75, hi], color=HS.INK, lw=0.7, zorder=2)
    ax_a.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, s=11, marker=MARKER[f], color=COLOR[f], edgecolor="white",
                 linewidth=0.35, zorder=4)
ax_a.set_xlim(-0.6, len(pos) - 0.4)
ax_a.set_ylim(77.5, 91.5)
ax_a.set_yticks(range(78, 91, 2))
ax_a.set_xticks(range(len(pos)))
ax_a.set_xticklabels([name(m) for m in order.model], rotation=35, ha="right", rotation_mode="anchor", fontsize=FS_NAME)
for t, f in zip(ax_a.get_xticklabels(), order.family.map(FAM)):
    t.set_color(COLOR[f])
ax_a.set_ylabel("Balanced accuracy (%)")
grid(ax_a, "y")
for f in HS.FAMILY_ORDER:
    xs = [pos[m] for m in order.model[order.family.map(FAM) == f]]
    a0, a1 = min(xs), max(xs)
    if a0 > 0:
        ax_a.axvline(a0 - 0.5, color=HS.REF_LINE, lw=0.5, ls=":", zorder=1)
    lab = {"Pathology FM": "Pathology foundation models", "Natural-image ViT": "Natural-image ViTs",
           "ImageNet CNN": "ImageNet CNNs"}[f]
    ax_a.text((a0 + a1) / 2, 91.3, lab, ha="center", va="top", fontsize=FS_LABEL, color=COLOR[f], fontweight="bold")

# ---------------------------------------------------------------- b: sensitivity against specificity
lp = np.log10(op.parameters_m)
SMIN, SMAX = 12, 110


def area(p):
    return SMIN + (np.log10(p) - lp.min()) / (lp.max() - lp.min()) * (SMAX - SMIN)


op["s"] = area(op.parameters_m) * op.fam.map(lambda f: HS.MARKER_AREA[MARKER[f]])
for f in HS.FAMILY_ORDER:
    d = op[op.fam == f]
    ax_b.scatter(100 * d.rec_0_mean, 100 * d.rec_1_mean, s=d.s, marker=MARKER[f], color=COLOR[f], edgecolor="white",
                 linewidth=0.5, zorder=4)
ax_b.set_xlim(83.6, 92.6); ax_b.set_ylim(64.5, 91)
ax_b.plot([60, 100], [60, 100], ls="--", color=HS.REF_LINE, lw=0.7, zorder=1)
ax_b.set_xlabel("Specificity, non-proliferative recall (%)")
ax_b.set_ylabel("Sensitivity, proliferative recall (%)")
grid(ax_b)
# legends in the empty lower-left region
lg1 = ax_b.legend(handles=family_handles() + [Line2D([], [], ls="--", color=HS.REF_LINE, lw=0.7, label="Sensitivity = specificity")],
                  loc="lower left", bbox_to_anchor=(0.005, 0.01), frameon=False, handletextpad=0.4, labelspacing=0.45,
                  borderaxespad=0.2)
ax_b.add_artist(lg1)
size_h = [Line2D([], [], ls="", marker="o", ms=np.sqrt(area(v)), mfc="#CCCCCC", mec=HS.MUTED, mew=0.4,
                 label=f"{v:,} M") for v in (10, 100, 1000)]
lg2 = ax_b.legend(handles=size_h, title="Parameters (marker area)", loc="lower left", bbox_to_anchor=(0.245, 0.01),
                  frameon=False, handletextpad=0.5, labelspacing=0.75, borderaxespad=0.2, title_fontsize=FS_TICK)
lg2._legend_box.align = "left"
fig.canvas.draw()
r = fig.canvas.get_renderer()
MANUAL_B = {"Virchow2": ("right", 0, 0), "UNI2-h": ("right", 0, 0), "Hibou-L": ("right", 0, 6), "CONCH": ("left", 0, 0),
            "Prov-GigaPath": ("left", -3, 0), "GloPath": ("left", 0, 0), "ResNet-101": ("right", -6, 0),
            "ViT-H/14": ("right", 0, 0), "ViT-L/16": ("left", 0, 0), "ViT-B/16": ("right", 0, 0),
            "ResNet-152": ("left", 0, 0), "DenseNet-201": ("right", 0, 0), "EfficientNet-B5": ("above", 0, 0),
            "Phikon-v2": ("right", 0, 0)}
place_labels(ax_b, 100 * op.rec_0_mean.to_numpy(), 100 * op.rec_1_mean.to_numpy(), op.short.tolist(),
             op.fam.map(COLOR).tolist(), op.s.to_numpy(), manual=MANUAL_B,
             obstacles=[lg1.get_window_extent(r), lg2.get_window_extent(r)])

# ---------------------------------------------------------------- c: precision against recall, per class
# Hand placement for the dense clusters: (side, vertical offset in points, step-out on a leader line in points).
# Labels move sideways or down only, so none sits above a better-ranked model.
MANUAL_C1 = {"Virchow2": ("right", 0, 0), "UNI2-h": ("right", 0, 0), "H-Optimus-0": ("right", 0, 0),
             "Hibou-L": ("right", -6, 0), "CONCH": ("right", -6, 0), "Prov-GigaPath": ("below_left", -12, 0),
             "GPFM": ("left", 0, 0), "Midnight": ("below", 0, 0),
             "ViT-g/14": ("above", 0, 0), "ViT-B/16": ("left", -13, 0), "ViT-L/16": ("left", -6, 0),
             "ResNet-152": ("left", -6, 0), "DenseNet-201": ("left", 0, 0)}
MANUAL_C2 = {"H-Optimus-0": ("right", 0, 0), "Virchow2": ("right", 0, 0), "UNI2-h": ("left", 0, 0),
             "Midnight": ("right", 0, 0), "Hibou-L": ("right", 0, 0), "CONCH": ("left", 0, 0), "GPFM": ("right", -8, 3),
             "mSTAR": ("right", 0, 0), "Prov-GigaPath": ("left", -4, 0), "ViT-g/14": ("right", -6, 0),
             "ViT-H/14": ("left", 0, 0), "ResNet-101": ("right", 0, 0), "GloPath": ("left", 0, 0),
             "ViT-B/16": ("right", 0, 0), "ViT-L/16": ("right", -2, 0), "ResNet-18": ("below_right", 0, 0),
             "MobileNetV3-Small": ("below_right", -8, 0), "ResNet-152": ("left", 0, 0),
             "EfficientNet-B5": ("right", 0, 0), "DenseNet-201": ("right", 0, 0), "EfficientNet-B0": ("right", 0, 0),
             "Phikon-v2": ("right", 0, 0), "ViT-Ti/16": ("right", 0, 0)}
for ax, rec, prec, title, xl, yl, lim in (
        (ax_c1, "proliferative_recall", "proliferative_precision", "Proliferative lupus nephritis",
         "Sensitivity, proliferative recall (%)", "Precision, proliferative (%)", ((66, 94.5), (69.5, 82))),
        (ax_c2, "nonproliferative_recall", "nonproliferative_precision", "Non-proliferative lupus nephritis",
         "Specificity, non-proliferative recall (%)", "Negative predictive value (%)", ((84.5, 95.0), (86.3, 95.6)))):
    s = np.where(cw.fam == "Natural-image ViT", 24 * HS.MARKER_AREA["s"], np.where(cw.fam == "ImageNet CNN", 24 * HS.MARKER_AREA["^"], 24))
    for f in HS.FAMILY_ORDER:
        m = (cw.fam == f).to_numpy()
        ax.scatter(100 * cw[rec][m], 100 * cw[prec][m], s=s[m], marker=MARKER[f], color=COLOR[f], edgecolor="white",
                   linewidth=0.4, zorder=4)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1])
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_title(title, fontsize=FS_LABEL, fontweight="bold", loc="left", pad=3)
    grid(ax)
    # the family key is given once for the whole figure, in panel b
    place_labels(ax, 100 * cw[rec].to_numpy(), 100 * cw[prec].to_numpy(), cw.short.tolist(),
                 cw.fam.map(COLOR).tolist(), s, manual=MANUAL_C1 if ax is ax_c1 else MANUAL_C2)

for letter, left, top in (("a", 0.5, 1), ("b", 0.5, 55), ("c", 0.5, 108.5), ("d", 101.5, 108.5)):
    fig.text(left / W_MM, 1 - top / H_MM, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
ki_finalize(fig)
fig.savefig(OUT / "fig1_threshold_performance.pdf")
fig.savefig(OUT / "fig1_threshold_performance.png", dpi=200)

# numbers quoted in the legend
fm = ba.drop_duplicates("model")
med = fm.groupby(fm.family.map(FAM)).ba_mean_over_folds.median() * 100
print("family medians of five-fold mean BA (%):", med.round(1).to_dict())
pf = cw[cw.fam == "Pathology FM"]
print("FM mean sensitivity / specificity (%%): %.1f / %.1f" % (100 * pf.proliferative_recall.mean(), 100 * pf.nonproliferative_recall.mean()))
print("proliferative precision range: %.1f-%.1f; non-proliferative precision range: %.1f-%.1f" % (
    100 * cw.proliferative_precision.min(), 100 * cw.proliferative_precision.max(),
    100 * cw.nonproliferative_precision.min(), 100 * cw.nonproliferative_precision.max()))
print("wrote", OUT / "fig1_threshold_performance.pdf")
