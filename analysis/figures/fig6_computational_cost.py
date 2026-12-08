"""Figure 6: computational cost.

  a  balanced accuracy against GPU throughput, with the Pareto frontier     results/cost/accuracy_vs_throughput.csv
  b  ensemble cost relative to one Virchow2 model                          results/cost/ensemble_cost.csv
  c  time to classify a median biopsy on GPU and CPU, encoders ranked       results/cost/time_per_biopsy.csv
     by balanced accuracy

    python figures/fig6_computational_cost.py
"""
from print_style import *   # noqa: F401,F403

FM_C, VIT_C, CNN_C = COLOR["Pathology FM"], COLOR["Natural-image ViT"], COLOR["ImageNet CNN"]
FAMX = {**FAM, "ImageNet ViT": "Natural-image ViT"}
SHORT_VIT = {"ViT-g/14 (DINOv2)": "ViT-g/14", "ViT-H/14 (MAE)": "ViT-H/14", "ViT-L/16 (MAE)": "ViT-L/16",
             "ViT-B/16 (MAE)": "ViT-B/16", "ViT-Ti/16 (supervised)": "ViT-Ti/16"}


def short(m):
    return SHORT_VIT.get(name(m), name(m))


W_MM, H_MM = 183, 151
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))


def axes_mm(left, top, width, height):
    return fig.add_axes([left / W_MM, 1 - (top + height) / H_MM, width / W_MM, height / H_MM])


def mm_text(x, y, s, **kw):
    fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


TOP3, H3 = 5, 62
# ---------------------------------------------------------------- a: BA against GPU throughput
e1 = pd.read_csv(RESULTS / "cost/accuracy_vs_throughput.csv")
e1["fam"] = e1.family.map(FAMX)
e1["short"] = e1.model.map(short)
assert len(e1) == 23 and e1.fam.notna().all()
lp = np.log10(e1.parameters_m)
sd_ = 10 + (lp - lp.min()) / (lp.max() - lp.min()) * 80
sd_ = sd_ * e1.fam.map(lambda f: HS.MARKER_AREA[MARKER[f]]).to_numpy()
ax_a = axes_mm(13, TOP3, 112, H3)
for f in HS.FAMILY_ORDER:
    m = (e1.fam == f).to_numpy()
    xs_, ys_ = e1.throughput_b32_fp16[m], 100 * e1.balanced_accuracy[m]
    ax_a.vlines(xs_, ys_ - 100 * e1.balanced_accuracy_sd[m], ys_ + 100 * e1.balanced_accuracy_sd[m], color="#B5B5B5",
                lw=0.6, zorder=2)
    ax_a.scatter(xs_, ys_, s=sd_[m], marker=MARKER[f], color=COLOR[f], edgecolor="white", lw=0.4, zorder=4)
pf_ = e1[e1.pareto_frontier].sort_values("throughput_b32_fp16")
ax_a.step(pf_.throughput_b32_fp16, 100 * pf_.balanced_accuracy, where="post", ls="--", color=HS.REF_LINE, lw=0.7,
          zorder=1)
ax_a.set_xscale("log"); ax_a.set_xlim(20, 20000); ax_a.set_ylim(77.5, 90.5)
ax_a.set_xlabel("GPU throughput (images/s)"); ax_a.set_ylabel("Balanced accuracy (%)")
grid(ax_a)
# name columns beside the dense groups, in rank order; each horizontal leader passes between the other markers
MANUAL_A = {"H-Optimus-0": ("at", 70, 88.95, "right"), "Midnight": ("at", 70, 88.25, "right"),
            "Hibou-L": ("at", 70, 87.3, "right"), "Prov-GigaPath": ("at", 70, 86.6, "right"),
            "ViT-g/14": ("at", 70, 85.8, "right"), "ViT-H/14": ("at", 70, 85.0, "right"),
            "Virchow2": ("right", 0, 0), "UNI2-h": ("right", 0, 0), "mSTAR": ("at", 600, 87.9, "left"),
            "GPFM": ("at", 600, 86.7, "left"), "CONCH": ("at", 600, 85.95, "left"), "Phikon-v2": ("at", 450, 79.75, "left"),
            "ViT-L/16": ("left", 0, 0), "EfficientNet-B5": ("at", 2300, 86.2, "left"),
            "ViT-B/16": ("at", 2300, 85.5, "left"), "ResNet-101": ("at", 2300, 84.55, "left"),
            # below the CNN cluster: names that span their marker's x drop a vertical leader from the text
            "ResNet-152": ("at", 1100, 83.15, "right"), "GloPath": ("at", 2300, 82.95, "left"),
            "DenseNet-201": ("at", 1100, 82.35, "left"), "ResNet-18": ("right", 0, 0),
            "MobileNetV3-Small": ("at", 4100, 81.05, "left"), "EfficientNet-B0": ("at", 3946, 80.35, "center"),
            "ViT-Ti/16": ("left", 0, 0)}
place_labels(ax_a, e1.throughput_b32_fp16.to_numpy(), 100 * e1.balanced_accuracy.to_numpy(), e1.short.tolist(),
             e1.fam.map(COLOR).tolist(), sd_, manual=MANUAL_A)
for t in ax_a.texts:                       # the Pareto line passes behind the names of frontier models
    t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9)); t.set_zorder(6)

# ---------------------------------------------------------------- b: ensemble cost
e2 = pd.read_csv(RESULTS / "cost/ensemble_cost.csv")
assert len(e2) == 6
ax_b = axes_mm(138, TOP3, 43, H3)
ref = e2[e2.kind == "ref"].iloc[0]
ax_b.axhline(ref.ba, ls="--", color=HS.REF_LINE, lw=0.7, zorder=1)
for r in e2.itertuples():
    s_ = 8 + 1.6 * r.n
    if r.kind == "ref":
        ax_b.scatter([r.cost], [r.ba], s=s_, facecolor="white", edgecolor=FM_C, lw=0.9, zorder=4)
    else:
        if np.isfinite(r.lo):
            ax_b.plot([r.cost, r.cost], [r.lo, r.hi], color="#8C8C8C", lw=0.7, zorder=2)
        ax_b.scatter([r.cost], [r.ba], s=s_, color=FM_C, alpha=0.85 if r.kind == "fm" else 1, edgecolor="white",
                     lw=0.4, zorder=4)
ax_b.set_xscale("log"); ax_b.set_xlim(0.7, 60); ax_b.set_ylim(87.6, 91.4); ax_b.set_yticks([88, 89, 90, 91])
ax_b.set_xticks([1, 3, 10, 30]); ax_b.set_xticklabels(["1×", "3×", "10×", "30×"])
ax_b.set_xlabel("Inference cost (× one Virchow2)"); ax_b.set_ylabel("Balanced accuracy (%)")
grid(ax_b)
lab_b = [("Virchow2" if r.kind == "single" else "Virchow2 fold ensemble" if r.kind == "ref" else r.label) for r in e2.itertuples()]
# names of the top-k ensembles in a column to the left of the group, in rank order
MANUAL_B = {"Virchow2": ("right", 0, 0), "Virchow2 fold ensemble": ("at", 0.8, 90.85, "left"), "Top-3 FMs": ("at", 13, 90.05, "right"),
            "Top-4 FMs": ("at", 13, 89.75, "right"), "Top-5 FMs*": ("at", 13, 89.45, "right"),
            "Top-6 FMs*": ("at", 13, 89.15, "right")}
place_labels(ax_b, e2.cost.to_numpy(), e2.ba.to_numpy(), lab_b, [FM_C] * 6, (8 + 1.6 * e2.n).to_numpy(), manual=MANUAL_B)
for t in ax_b.texts:
    t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9)); t.set_zorder(6)


# ---------------------------------------------------------------- c: time per median biopsy
ZONES = ((0.0, 1.0, "under 1 s"), (1.0, 10.0, "seconds"), (10.0, 60.0, "under 1 min"), (60.0, 1e4, "over 1 min"))
ZONE_FILL = ("#F4F1F6", "#FFFFFF", "#F4F1F6", "#FFFFFF")
HILITE = "#E9E0EE"


def tfmt(v):
    return f"{v:.0f} s" if v >= 10 else (f"{v:.1f} s" if v >= 1 else f"{v:.2f} s")


e3 = pd.read_csv(RESULTS / "cost/time_per_biopsy.csv")
e3["fam"] = e3.family.map(FAMX)
e3 = e3.sort_values("balanced_accuracy", ascending=False).reset_index(drop=True)   # ranked by accuracy
assert len(e3) == 23 and e3.fam.notna().all()
n = len(e3)
TOPC, HC = 80, 60
ax_c = axes_mm(40, TOPC, 141, HC)
ax_c.set_xscale("log"); ax_c.set_xlim(0.0055, 260); ax_c.set_ylim(-0.8, n + 0.5)
for (a_, b_, lab), fc in zip(ZONES, ZONE_FILL):
    a_, b_ = max(a_, 0.0055), min(b_, 260)
    ax_c.axvspan(a_, b_, color=fc, zorder=0, lw=0)
    ax_c.text(np.sqrt(a_ * b_), n - 0.2, lab, ha="center", va="bottom", fontsize=FS_TICK - 0.5, color=HS.MUTED,
              style="italic")
for t in (1.0, 10.0, 60.0):
    ax_c.axvline(t, color="#D5CDDA", lw=0.6, zorder=0.5)
yy = np.arange(n)[::-1].astype(float)
ax_c.axhspan(yy[0] - 0.5, yy[0] + 0.5, color=HILITE, zorder=0.6, lw=0)       # most accurate encoder
for y, r in zip(yy, e3.itertuples()):
    c = COLOR[r.fam]
    g, cp = r.seconds_per_biopsy_gpu, r.seconds_per_biopsy_cpu
    ax_c.plot([g, cp], [y, y], color=c, lw=1.4, alpha=0.35, solid_capstyle="round", zorder=2)
    ax_c.scatter([g], [y], s=14, color=c, edgecolor="white", lw=0.3, zorder=3)
    ax_c.scatter([cp], [y], s=14, facecolor="white", edgecolor=c, lw=0.8, zorder=3)
    ax_c.text(g / 1.16, y, tfmt(g), ha="right", va="center", fontsize=FS_TICK - 0.5, color=HS.MUTED)
    ax_c.text(cp * 1.16, y, tfmt(cp), ha="left", va="center", fontsize=FS_TICK - 0.5, color=HS.MUTED)
ax_c.set_yticks(yy)
ax_c.set_yticklabels([name(m) + ("*" if name(m) == "CONCH" else "") for m in e3.model], fontsize=FS_NAME)
for t, f in zip(ax_c.get_yticklabels(), e3.fam):
    t.set_color(COLOR[f])
ax_c.tick_params(axis="y", length=0, pad=19)
for y, r in zip(yy, e3.itertuples()):                 # accuracy column between the names and the plot
    ax_c.text(-0.008, y, f"{100 * r.balanced_accuracy:.1f}", transform=ax_c.get_yaxis_transform(), ha="right",
              va="center", fontsize=FS_TICK - 0.5, color=HS.INK)
ax_c.text(-0.008, n - 0.2, "Bal. acc. (%)", transform=ax_c.get_yaxis_transform(), ha="right", va="bottom",
          fontsize=FS_TICK - 0.5, color=HS.INK, fontweight="bold")
ax_c.spines["left"].set_visible(False)
ax_c.set_xticks([0.01, 0.1, 1, 10, 100]); ax_c.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
ax_c.set_xlabel("Time to classify a median biopsy, 103 glomeruli (s, log scale)")
# how-to-read key in the empty lower-right corner (rows there finish within 12 s on the CPU)
k = ax_c.inset_axes([0.765, 0.02, 0.23, 0.43])
k.set_xlim(0, 1); k.set_ylim(0, 1); k.set_xticks([]); k.set_yticks([])
for sp in k.spines.values():
    sp.set_visible(True); sp.set_linewidth(0.5); sp.set_edgecolor(HS.MUTED)
k.set_facecolor("white"); k.set_zorder(5)
kt = dict(fontsize=FS_TICK - 0.5, va="center", ha="left")
k.text(0.05, 0.88, "How to read", fontweight="bold", color=HS.INK, **kt)
x0, x1, yk = 0.14, 0.66, 0.70
k.plot([x0, x1], [yk, yk], color=HS.MUTED, lw=1.4, alpha=0.35, solid_capstyle="round")
k.scatter([x0], [yk], s=14, color=HS.MUTED, edgecolor="white", lw=0.3, zorder=3)
k.scatter([x1], [yk], s=14, facecolor="white", edgecolor=HS.MUTED, lw=0.8, zorder=3)
k.text(x0, yk - 0.15, "GPU", color=HS.INK, **{**kt, "ha": "center"})
k.text(x1, yk - 0.15, "CPU only", color=HS.INK, **{**kt, "ha": "center"})
k.text(0.05, 0.34, "Longer line: slower\nwithout a GPU", color=HS.MUTED, linespacing=1.1, **kt)
k.add_patch(plt.Rectangle((0.05, 0.07), 0.09, 0.08, color=HILITE, lw=0))
k.text(0.18, 0.11, "Most accurate model", color=HS.MUTED, **kt)

# family key once, in a
key = [Line2D([], [], ls="", marker=MARKER[f], ms=4.4 * (0.9 if MARKER[f] == "s" else 1), color=COLOR[f], mec="white",
              mew=0.4, label=f) for f in HS.FAMILY_ORDER]
key.append(Line2D([], [], ls="--", color=HS.REF_LINE, lw=KI_MIN_LW, label="Pareto frontier"))   # dashed line in a
lg_fam = ax_a.legend(handles=key, loc="lower left", frameon=False, handletextpad=0.2, labelspacing=0.3,
                     borderaxespad=0.2, fontsize=FS_TICK - 0.5, handlelength=1.6)
ax_a.add_artist(lg_fam)
# marker-size keys: a, parameters (same scale as Figure 5a); b, models run
size_a = [Line2D([], [], ls="", marker="o", ms=np.sqrt(10 + (np.log10(v) - lp.min()) / (lp.max() - lp.min()) * 80),
                 mfc="#CCCCCC", mec=HS.MUTED, mew=KI_MIN_LW, label=f"{v:,}") for v in (10, 100, 1000)]
lg = ax_a.legend(handles=size_a, title="Parameters (M)", loc="upper right", frameon=False, ncol=3, handletextpad=0.2,
                 columnspacing=0.8, borderaxespad=0.3, fontsize=FS_TICK, title_fontsize=FS_TICK)
lg._legend_box.align = "left"
size_b = [Line2D([], [], ls="", marker="o", ms=np.sqrt(8 + 1.6 * v), mfc="#CCCCCC", mec=HS.MUTED, mew=KI_MIN_LW,
                 label=str(v)) for v in (1, 5, 30)]
lg = ax_b.legend(handles=size_b, title="Models run", loc="lower right", frameon=False, ncol=3, handletextpad=0.1,
                 columnspacing=0.6, borderaxespad=0.3, fontsize=FS_TICK, title_fontsize=FS_TICK)
lg._legend_box.align = "left"


for letter, left, top in (("a", 0.5, 2), ("b", 127, 2), ("c", 0.5, TOPC - 4)):
    mm_text(left, top, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
ki_finalize(fig)
fig.savefig(OUT / "fig6_computational_cost.pdf")
fig.savefig(OUT / "fig6_computational_cost.png", dpi=200)
print("wrote", OUT / "fig6_computational_cost.pdf")
