"""Figure 3: calibration and predictive uncertainty.

  a  expected calibration error (ECE) against balanced accuracy, 23 encoders;    results/calibration/calibration.csv
     marker area = mean predicted-class confidence
  b  Monte Carlo dropout in the classifier head (20 passes), 11 pathology FMs     results/calibration/mc_dropout_uncertainty.csv

Mean confidence is used for marker size because it adds information to ECE (correlation with ECE across the 23
encoders 0.25, against 0.91 for the Brier score and 0.94 for log loss). ECE is lower-is-better, so its axis keeps the
normal direction and the labels follow the mirrored rank rule.

    python figures/fig3_calibration_uncertainty.py
"""
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from print_style import *   # noqa: F401,F403

SHORT_VIT = {"ViT-g/14 (DINOv2)": "ViT-g/14", "ViT-H/14 (MAE)": "ViT-H/14", "ViT-L/16 (MAE)": "ViT-L/16",
             "ViT-B/16 (MAE)": "ViT-B/16", "ViT-Ti/16 (supervised)": "ViT-Ti/16"}
LONG_VIT = {v: k for k, v in SHORT_VIT.items()}

# ---------------------------------------------------------------- data
cal = pd.read_csv(RESULTS / "calibration/calibration.csv")
cal["fam"] = cal.family.map(FAM)
cal["full"] = cal.model.map(lambda m: LONG_VIT.get(name(m), name(m)))
cal["short"] = cal.full.map(lambda n: SHORT_VIT.get(n, n))
cal["ba"] = 100 * cal.ba_mean
assert len(cal) == 23

mc = pd.read_csv(RESULTS / "calibration/mc_dropout_uncertainty.csv")
mc["full"] = mc.model.map(name)
mc = mc.merge(cal[["full", "ba_mean"]], on="full").sort_values("ba_mean", ascending=False)   # Table 1 order
assert len(mc) == 11

# ---------------------------------------------------------------- layout
W_MM, H_MM = 183, 144
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))


def axes_mm(left, top, width, height):
    return fig.add_axes([left / W_MM, 1 - (top + height) / H_MM, width / W_MM, height / H_MM])


ax_a = axes_mm(13, 4, 168, 62)

# ---------------------------------------------------------------- a: ECE against balanced accuracy, area = confidence
C_LO, C_HI, S_LO, S_HI = 0.93, 0.99, 10, 110


def area(c):
    return S_LO + (np.asarray(c) - C_LO) / (C_HI - C_LO) * (S_HI - S_LO)


s = area(cal.conf_mean) * cal.fam.map(lambda f: HS.MARKER_AREA[MARKER[f]]).to_numpy()
for f in HS.FAMILY_ORDER:
    m = (cal.fam == f).to_numpy()
    ax_a.scatter(cal.ba[m], cal.ece_mean[m], s=s[m], marker=MARKER[f], color=COLOR[f], edgecolor="white",
                 linewidth=0.5, zorder=4)
ax_a.set_xlim(77.5, 91)
ax_a.set_ylim(0.066, 0.136)
ax_a.set_xlabel("Balanced accuracy (%) for proliferative LN classification ↑")
ax_a.set_ylabel("ECE ↓ (lower is better)")
grid(ax_a)
# keys in the empty lower-left region: family (shape and colour) and mean confidence (marker area)
key = [Line2D([], [], ls="", marker=MARKER[f], ms=5 * (0.9 if MARKER[f] == "s" else 1), mfc=COLOR[f], mec="white",
              mew=0.4, label=f) for f in HS.FAMILY_ORDER]
lg1 = ax_a.legend(handles=key, loc="lower left", bbox_to_anchor=(0.005, 0.01), frameon=False, handletextpad=0.4,
                  labelspacing=0.45, borderaxespad=0.2)
ax_a.add_artist(lg1)
size_h = [Line2D([], [], ls="", marker="o", ms=np.sqrt(area(c)), mfc="#CCCCCC", mec=HS.MUTED, mew=0.4, label=f"{c:.2f}")
          for c in (0.94, 0.96, 0.98)]
lg2 = ax_a.legend(handles=size_h, title="Mean confidence (marker area)", loc="lower left", bbox_to_anchor=(0.205, 0.01),
                  frameon=False, ncol=3, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2, title_fontsize=FS_TICK)
lg2._legend_box.align = "left"
fig.canvas.draw()
r = fig.canvas.get_renderer()
MANUAL_A = {}
place_labels(ax_a, cal.ba.to_numpy(), cal.ece_mean.to_numpy(), cal.short.tolist(), cal.fam.map(COLOR).tolist(), s,
             obstacles=[lg1.get_window_extent(r), lg2.get_window_extent(r)], manual=MANUAL_A, better="down")

# ---------------------------------------------------------------- b: Monte Carlo dropout, 11 pathology FMs
PANELS = [("mean_confidence", "Confidence", False), ("mean_predictive_entropy", "Predictive entropy ↓", False),
          ("mean_mutual_information", "Mutual information ↓", True), ("mean_predictive_variance", "Predictive variance ↓", True),
          ("ece", "ECE ↓", False)]
left0, gap, wpan, top_c, h_c = 31, 3.4, 27.2, 81, 50   # standard gap below the x label of a
yy = np.arange(len(mc))[::-1]
for k, (col, title, logx) in enumerate(PANELS):
    ax = axes_mm(left0 + k * (wpan + gap), top_c, wpan, h_c)
    mu, sd = mc[col + "_mean"].to_numpy(), mc[col + "_sd"].to_numpy()
    lo = np.maximum(mu - sd, mu * 0.2) if logx else mu - sd
    ax.hlines(yy, lo, mu + sd, color=COLOR["Pathology FM"], lw=0.8, zorder=3)
    ax.scatter(mu, yy, s=14, color=COLOR["Pathology FM"], edgecolor="white", linewidth=0.4, zorder=4)
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 3.0)))   # plain labels at 1x and 3x each decade (KI: no
        ax.xaxis.set_minor_formatter(NullFormatter())             # superscript tick text below 6 pt)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_ylim(-0.6, len(mc) - 0.4)
    ax.set_yticks(yy)
    ax.set_yticklabels(mc.full if k == 0 else [], fontsize=FS_NAME, color=COLOR["Pathology FM"])
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=FS_LABEL, pad=3)
    ax.tick_params(axis="x", labelsize=FS_TICK - 0.5)
    ax.locator_params(axis="x", nbins=3) if not logx else None
    grid(ax, "x")

uncertainty_center = left0 + 2 * (wpan + gap) + wpan / 2
fig.text(uncertainty_center / W_MM, 1 - 138 / H_MM,
         "↓ means less uncertainty for entropy, mutual information and variance.",
         fontsize=FS_TICK, ha="center", va="top")

# the dropout and whisker definitions are given in the legend
for letter, left, top in (("a", 0.5, 1), ("b", 0.5, 76.5)):
    fig.text(left / W_MM, 1 - top / H_MM, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
ki_finalize(fig)
fig.savefig(OUT / "fig3_calibration_uncertainty.pdf")
fig.savefig(OUT / "fig3_calibration_uncertainty.png", dpi=200)

# numbers quoted in the legend
v = cal.set_index("full")
fm, cnn = v[v.fam == "Pathology FM"], v[v.fam == "ImageNet CNN"]
print("Virchow2 BA %.1f%% ECE %.3f; highest BA %s, lowest ECE %s" % (v.loc["Virchow2", "ba"], v.loc["Virchow2", "ece_mean"],
                                                                     v.ba.idxmax(), v.ece_mean.idxmin()))
print("FM ECE %.3f-%.3f; CNN ECE %.3f-%.3f; CNNs the 7 highest ECEs: %s" % (fm.ece_mean.min(), fm.ece_mean.max(),
      cnn.ece_mean.min(), cnn.ece_mean.max(), set(v.ece_mean.nlargest(7).index) == set(cnn.index)))
print("confidence: all %.3f-%.3f; CNN %.3f-%.3f; FM %.3f-%.3f; most confident %s" % (
    v.conf_mean.min(), v.conf_mean.max(), cnn.conf_mean.min(), cnn.conf_mean.max(), fm.conf_mean.min(),
    fm.conf_mean.max(), v.conf_mean.idxmax()))
print("MC: confidence %.2f-%.2f; MI %.4f-%.3f; ECE %.3f-%.3f" % (
    mc.mean_confidence_mean.min(), mc.mean_confidence_mean.max(), mc.mean_mutual_information_mean.min(),
    mc.mean_mutual_information_mean.max(), mc.ece_mean.min(), mc.ece_mean.max()))
print("wrote", OUT / "fig3_calibration_uncertainty.pdf")
