"""Figure 2: threshold-independent performance of the 23 encoders on the held-out test set.

  a  proliferative-class PR-AUC against AUROC            results/benchmark/threshold_independent_metrics.csv
  b  ROC curves; best encoder of each family in bold      results/benchmark/roc_curves.csv
  c  log loss against AUROC (lower is better)             results/benchmark/threshold_independent_metrics.csv
  d  proliferative precision-recall curves                results/benchmark/pr_curves.csv

Each curve is the average of the encoder's five fold models at common false-positive rates (ROC) or recalls (PR),
so the area under it equals the five-fold mean AUROC or PR-AUC; this is checked when the curves are read. The curves
are computed from the per-glomerulus predictions by experiments/benchmark/curves.py.

    python figures/fig2_discrimination.py
"""
from print_style import *   # noqa: F401,F403

SHORT_VIT = {"ViT-g/14 (DINOv2)": "ViT-g/14", "ViT-H/14 (MAE)": "ViT-H/14", "ViT-L/16 (MAE)": "ViT-L/16",
             "ViT-B/16 (MAE)": "ViT-B/16", "ViT-Ti/16 (supervised)": "ViT-Ti/16"}
LONG_VIT = {v: k for k, v in SHORT_VIT.items()}

# ---------------------------------------------------------------- data
ti = pd.read_csv(RESULTS / "benchmark/threshold_independent_metrics.csv")
ti["fam"] = ti.family.map(FAM)
ti["full"] = ti.model.map(lambda m: LONG_VIT.get(name(m), name(m)))
ti["short"] = ti.full.map(lambda n: SHORT_VIT.get(n, n))
assert len(ti) == 23

GRID = np.linspace(0, 1, 1001)
RGRID = np.linspace(0, 1, 2001)[1:]      # recalls (0, 1]; uniform step, so the mean of a curve is its area
fam_of = ti.set_index("full").fam


def read_curves():
    roc = pd.read_csv(RESULTS / "benchmark/roc_curves.csv")
    pr = pd.read_csv(RESULTS / "benchmark/pr_curves.csv")
    curves, prcurves, dev = {}, {}, []
    src = ti.set_index("full")
    for m, g in roc.groupby("model", sort=False):
        assert np.allclose(g.fpr.to_numpy(), GRID, atol=1e-5), m
        curves[m] = g.tpr.to_numpy()
        dev.append(abs(np.trapezoid(curves[m], GRID) - src.auroc[m]))
    for m, g in pr.groupby("model", sort=False):
        assert np.allclose(g.recall.to_numpy(), RGRID, atol=1e-5), m
        prcurves[m] = g.precision.to_numpy()
        dev.append(abs(prcurves[m].mean() - src.auprc[m]))
    assert set(curves) == set(prcurves) == set(src.index), "curve tables do not cover the 23 encoders"
    print(f"area under the curves vs five-fold mean AUROC / PR-AUC: max deviation {max(dev):.1e}")
    assert max(dev) < 1e-3, max(dev)
    return curves, prcurves


curves, prcurves = read_curves()
best = ti.sort_values("auroc", ascending=False).groupby("fam", sort=False).head(1).set_index("fam").full
print("best of each family by AUROC:", best.to_dict())
best_pr = ti.sort_values("auprc", ascending=False).groupby("fam", sort=False).head(1).set_index("fam").full
print("best of each family by PR-AUC:", best_pr.to_dict())
PREV = 504 / 1707                        # proliferative prevalence of the test set: precision of a random classifier

# ---------------------------------------------------------------- layout
W_MM, H_MM = 183, 163
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))


def axes_mm(left, top, width, height):
    return fig.add_axes([left / W_MM, 1 - (top + height) / H_MM, width / W_MM, height / H_MM])


ax_a = axes_mm(13, 4, 104, 64)           # left column wider: the scatters carry 23 names each
ax_b = axes_mm(129, 4, 51, 64)
ax_c = axes_mm(13, 85, 104, 64)
ax_d = axes_mm(129, 85, 51, 64)
s = np.where(ti.fam == "Natural-image ViT", 26 * HS.MARKER_AREA["s"], np.where(ti.fam == "ImageNet CNN", 26 * HS.MARKER_AREA["^"], 26))


def scatter(ax, y):
    for f in HS.FAMILY_ORDER:
        m = (ti.fam == f).to_numpy()
        ax.scatter(ti.auroc[m], ti[y][m], s=s[m], marker=MARKER[f], color=COLOR[f], edgecolor="white", linewidth=0.4,
                   zorder=4)
    ax.set_xlim(0.85, 0.975)
    ax.set_xlabel("AUROC")
    grid(ax)


# ---------------------------------------------------------------- a: PR-AUC against AUROC
scatter(ax_a, "auprc")
ax_a.set_ylim(0.775, 0.925)
ax_a.set_ylabel("PR-AUC, proliferative class")
key = [Line2D([], [], ls="-", lw=1.0, marker=MARKER[f], ms=4.5 * (0.9 if MARKER[f] == "s" else 1), color=COLOR[f],
              mfc=COLOR[f], mec="white", mew=0.4, label=f) for f in HS.FAMILY_ORDER]
lg = ax_a.legend(handles=key, loc="upper left", frameon=False, handletextpad=0.5, labelspacing=0.45, borderaxespad=0.3,
                 handlelength=1.8)
fig.canvas.draw()
# columns beside the dense clusters, in rank order (higher PR-AUC higher on the page)
MANUAL_A = {"mSTAR": ("at", 0.957, 0.8906, "left"), "Midnight": ("at", 0.957, 0.8846, "left"),
            "UNI2-h": ("at", 0.957, 0.8786, "left"), "GPFM": ("at", 0.957, 0.8726, "left"),
            "CONCH": ("left", 0, 0), "Prov-GigaPath": ("at", 0.926, 0.8755, "right"),
            "Hibou-L": ("at", 0.957, 0.8666, "left"), "H-Optimus-0": ("right", 0, 0), "ViT-g/14": ("above", 0, 0),
            "EfficientNet-B5": ("left", 0, 0), "ViT-L/16": ("at", 0.927, 0.8495, "left"),
            "ViT-B/16": ("at", 0.927, 0.8435, "left"), "ViT-H/14": ("at", 0.927, 0.8375, "left"),
            "DenseNet-201": ("left", 0, 0), "Phikon-v2": ("at", 0.906, 0.8360, "right"),
            "GloPath": ("at", 0.927, 0.8310, "left"), "ResNet-152": ("at", 0.906, 0.8295, "right"),
            "ResNet-101": ("right", 0, 0)}
place_labels(ax_a, ti.auroc.to_numpy(), ti.auprc.to_numpy(), ti.short.tolist(), ti.fam.map(COLOR).tolist(), s,
             obstacles=[lg.get_window_extent(fig.canvas.get_renderer())], manual=MANUAL_A)

# ---------------------------------------------------------------- b: ROC curves
order = ti.sort_values("auroc").full.tolist()                  # best drawn last (on top)
for m in order:
    hi = m in best.values
    ax_b.plot(GRID, curves[m], color=COLOR[fam_of[m]], lw=1.7 if hi else 0.6, alpha=1 if hi else 0.55,
              zorder=5 if hi else 3, solid_capstyle="butt")
ax_b.plot([0, 1], [0, 1], ls="--", color=HS.REF_LINE, lw=0.6, zorder=1)
ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1.01)
ax_b.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax_b.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax_b.set_xlabel("False-positive rate")
ax_b.set_ylabel("True-positive rate")
grid(ax_b)
# zoom on the top-left corner, in the empty region below the diagonal
ZX, ZY = (0.0, 0.25), (0.70, 1.0)
ins = ax_b.inset_axes([0.47, 0.06, 0.50, 0.50])
for m in order:
    hi = m in best.values
    ins.plot(GRID, curves[m], color=COLOR[fam_of[m]], lw=1.5 if hi else 0.5, alpha=1 if hi else 0.55, zorder=5 if hi else 3)
ins.set_xlim(*ZX); ins.set_ylim(*ZY)
ins.set_xticks([0, 0.1, 0.2]); ins.set_yticks([0.7, 0.8, 0.9, 1.0])
ins.tick_params(labelsize=6.5, length=2, pad=1.5)
for sp in ins.spines.values():
    sp.set_linewidth(0.5); sp.set_color(HS.MUTED)
ins.grid(True, color=HS.RULE, lw=0.4)
for t_ in ins.get_yticklabels():                 # the diagonal passes behind the inset's tick labels
    t_.set_bbox(dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
ax_b.add_patch(plt.Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec=HS.MUTED, lw=0.6, ls="-",
                              zorder=6))
ins.text(0.98, 0.04, "Enlarged", transform=ins.transAxes, ha="right", va="bottom", fontsize=6.5, color=HS.MUTED)
# direct labels for the highlighted curves, stacked in rank order and joined to the curve at FPR 0.10
hl = ti[ti.full.isin(best.values)].sort_values("auroc", ascending=False)
for k, (_, r) in enumerate(hl.iterrows()):
    xq = 0.31 - 0.025 * k                # staggered anchors, so the right-angle leaders never cross
    yq = np.interp(xq, GRID, curves[r.full])
    ax_b.annotate(f"{r.full} ({r.auroc:.3f})", (xq, yq), xytext=(0.33, 0.80 - 0.075 * k), textcoords="data",
                  ha="left", va="center", fontsize=FS_NAME, color=COLOR[r.fam], fontweight="bold", zorder=7,
                  bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"),
                  arrowprops=dict(arrowstyle="-", color=COLOR[r.fam], lw=0.5, shrinkA=1, shrinkB=1, relpos=(0, 0.5),
                                  connectionstyle=ELBOW))

# ---------------------------------------------------------------- c: log loss against AUROC (lower is better)
scatter(ax_c, "nll")
ax_c.set_ylim(0.33, 0.76)
ax_c.set_ylabel("Log loss \u2193 (lower is better)")
# right-hand column spaced so that no horizontal leader crosses another marker (Midnight's passes 2 mm above mSTAR)
# right-hand column in rank order (better = lower); each horizontal leader clears the other markers
# right-hand column in rank order (better = lower); each horizontal leader clears the other markers
MANUAL_C = {"Virchow2": ("right", 0, 0), "GPFM": ("at", 0.9535, 0.392, "left"), "UNI2-h": ("at", 0.9535, 0.410, "left"),
            "Midnight": ("at", 0.9535, 0.428, "left"), "mSTAR": ("at", 0.9535, 0.446, "left"),
            "Prov-GigaPath": ("left", 0, 0), "Hibou-L": ("left", 5, 0), "CONCH": ("right", 0, 2),
            "ViT-g/14": ("right", 0, 0), "ViT-B/16": ("left", 0, 0), "Phikon-v2": ("left", 0, 0),
            "ViT-L/16": ("right", 0, 0), "ViT-H/14": ("above", 0, 0), "GloPath": ("left", 0, 0),
            "H-Optimus-0": ("right", 0, 0), "ViT-Ti/16": ("right", 0, 0),
            "DenseNet-201": ("right", 8, 0), "MobileNetV3-Small": ("at", 0.8895, 0.672, "right"),
            "ResNet-18": ("at", 0.8895, 0.690, "right"), "EfficientNet-B0": ("left", 0, 0),
            "ResNet-152": ("right", 0, 0), "ResNet-101": ("right", 0, 0), "EfficientNet-B5": ("right", 0, 0)}
ax_c.set_xlim(0.858, 0.97)               # narrower panel: a slightly tighter range for the dense middle cluster
place_labels(ax_c, ti.auroc.to_numpy(), ti.nll.to_numpy(), ti.short.tolist(), ti.fam.map(COLOR).tolist(), s,
             manual=MANUAL_C, better="down")

# ---------------------------------------------------------------- d: proliferative precision-recall curves
order_pr = ti.sort_values("auprc").full.tolist()               # best drawn last (on top)
for m in order_pr:
    hi = m in best_pr.values
    ax_d.plot(RGRID, prcurves[m], color=COLOR[fam_of[m]], lw=1.7 if hi else 0.6, alpha=1 if hi else 0.55,
              zorder=5 if hi else 3, solid_capstyle="butt")
ax_d.axhline(PREV, ls="--", color=HS.REF_LINE, lw=0.6, zorder=1)
ax_d.set_xlim(0, 1); ax_d.set_ylim(0.25, 1.01)
ax_d.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax_d.set_yticks([0.25, 0.5, 0.75, 1])
ax_d.set_xlabel("Proliferative recall")
ax_d.set_ylabel("Proliferative precision")
grid(ax_d)
# bold curves labelled in the empty lower-left region, stacked in rank order; anchors staggered so leaders never cross
hl = ti[ti.full.isin(best_pr.values)].sort_values("auprc", ascending=False)
for k, (_, r) in enumerate(hl.iterrows()):
    xq = 0.70 + 0.05 * k
    yq = np.interp(xq, RGRID, prcurves[r.full])
    ax_d.annotate(f"{r.full} ({r.auprc:.3f})", (xq, yq), xytext=(0.04, 0.62 - 0.065 * k), textcoords="data",
                  ha="left", va="center", fontsize=FS_NAME, color=COLOR[r.fam], fontweight="bold", zorder=7,
                  arrowprops=dict(arrowstyle="-", color=COLOR[r.fam], lw=0.5, shrinkA=1, shrinkB=1, relpos=(1, 0.5),
                                  connectionstyle=ELBOW))

for letter, left, top in (("a", 0.5, 1), ("b", 117, 1), ("c", 0.5, 80), ("d", 117, 80)):
    fig.text(left / W_MM, 1 - top / H_MM, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
ki_finalize(fig)
fig.savefig(OUT / "fig2_discrimination.pdf")
fig.savefig(OUT / "fig2_discrimination.png", dpi=200)

# numbers quoted in the legend
v = ti.set_index("full")
cnn = v[v.fam == "ImageNet CNN"].nll
print("Virchow2 AUROC %.3f PR-AUC %.3f log loss %.3f; best AUROC %s, best PR-AUC %s, lowest log loss %s" % (
    v.loc["Virchow2", "auroc"], v.loc["Virchow2", "auprc"], v.loc["Virchow2", "nll"], v.auroc.idxmax(), v.auprc.idxmax(),
    v.nll.idxmin()))
print("ImageNet CNN log loss %.3f-%.3f; highest seven log losses all CNNs: %s" % (
    cnn.min(), cnn.max(), set(v.nll.nlargest(7).index) == set(cnn.index)))
print("wrote", OUT / "fig2_discrimination.pdf")
