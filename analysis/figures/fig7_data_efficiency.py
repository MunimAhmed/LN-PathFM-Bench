"""Figure 7: data efficiency (partial fine-tuning; one run on each encoder's development-selected fold).

  a  balanced accuracy with 4, 11, 22, 33 and 44 training biopsies; right column, 11-biopsy value as % of 44-biopsy value
  b  balanced accuracy at each reduced fraction as % of the full-data value; the line marks the smallest tested
     fraction reaching >=95%
  c  mean proliferative sensitivity and specificity by training size, by family
  d  mean balanced accuracy of the 11 pathology FMs by adaptation method and training size

Inputs: results/data_efficiency/{ba_by_model_method_fraction, data_needed_95pct_and_auc, all_runs}.csv

    python figures/fig7_data_efficiency.py
"""
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from print_style import *   # noqa: F401,F403

DE = RESULTS / "data_efficiency"
FR = [10, 25, 50, 75, 100]
NBIO = {10: 4, 25: 11, 50: 22, 75: 33, 100: 44}
FM_C, VIT_C = COLOR["Pathology FM"], COLOR["Natural-image ViT"]
# lighter = less data; the lightest step is kept a clear mid purple so it stays visible
FRAC_COL = dict(zip(FR, ["#B48CCB", "#9566B5", "#74419A", "#55276F", "#2E1640"]))
FRAC_MARK = {10: "o", 25: "D", 50: "^", 75: "v", 100: "s"}
FRAC_MS = {10: 4.2, 25: 3.7, 50: 4.3, 75: 4.3, 100: 4.0}
KEY2DISP = {"conch": "CONCH", "glopath": "GloPath", "gpfm": "GPFM", "hibou": "Hibou-L", "hoptimus": "H-Optimus-0",
            "midnight": "Midnight", "mstar": "mSTAR", "phikon": "Phikon-v2", "prov_gigapath": "Prov-GigaPath",
            "uni2": "UNI2-h", "virchow2": "Virchow2", "vit_base_mae": "ViT-B/16 MAE",
            "vit_giant_baseline": "ViT-g/14 DINOv2", "vit_huge_mae": "ViT-H/14 MAE", "vit_large_baseline": "ViT-L/16 MAE"}

ba = pd.read_csv(DE / "ba_by_model_method_fraction.csv")
ba = ba[ba.method == "partial"].set_index("model")[[str(f) for f in FR]].rename(columns=int) * 100
need = pd.read_csv(DE / "data_needed_95pct_and_auc.csv")
need = need[need.method == "partial"].assign(disp=lambda d: d.model.map(KEY2DISP)).set_index("disp")
runs = pd.read_csv(DE / "all_runs.csv")
runs = runs[runs.method == "partial"]
assert len(ba) == 15 and len(need) == 15 and set(ba.index) == set(need.index)
fam = {m: "Natural-image ViT" if m.startswith("ViT") else "Pathology FM" for m in ba.index}

W_MM, H_MM = 183, 151
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))


def axes_mm(left, top, width, height):
    return fig.add_axes([left / W_MM, 1 - (top + height) / H_MM, width / W_MM, height / H_MM])


def mm_text(x, y, s, **kw):
    fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


TOP1, H1 = 12, 66
# ---------------------------------------------------------------- a: BA with 4, 11, 22, 33 and 44 biopsies
fms = sorted([m for m in ba.index if fam[m] == "Pathology FM"], key=lambda m: -ba.loc[m, 100])
vits = sorted([m for m in ba.index if fam[m] != "Pathology FM"], key=lambda m: -ba.loc[m, 100])
order_a = fms + vits
ya = np.array([i + (0.6 if i >= len(fms) else 0) for i in range(len(order_a))])
ax_a = axes_mm(28, TOP1, 58, H1)
for y, m in zip(ya, order_a):
    v = ba.loc[m, FR].to_numpy(float)
    ax_a.plot([v.min(), v.max()], [y, y], color="#A0A0A0", lw=KI_MIN_LW, zorder=2, solid_capstyle="butt")
    for k, f in enumerate((100, 75, 50, 10, 25)):             # 4 and 11 biopsies drawn last (they rarely overlap)
        ax_a.plot(ba.loc[m, f], y, ls="", marker=FRAC_MARK[f], ms=FRAC_MS[f], mfc=FRAC_COL[f], mec="white",
                  mew=0.5, zorder=3 + k)
    ax_a.text(1.03, y, f"{need.loc[m, 'pct_of_full_25']:.0f}%", transform=ax_a.get_yaxis_transform(), ha="left",
              va="center", fontsize=FS_TICK, color=HS.INK)
ax_a.text(1.03, -0.75, "11 of 44\nbiopsies", transform=ax_a.get_yaxis_transform(), ha="left", va="bottom",
          fontsize=FS_TICK, color=HS.MUTED, linespacing=1.0)
ax_a.set_xlim(57, 93); ax_a.set_ylim(ya[-1] + 0.6, -0.6)
ax_a.set_xticks([60, 70, 80, 90])
ax_a.set_yticks(ya); ax_a.set_yticklabels([name(m) for m in order_a], fontsize=FS_NAME)
for t, m in zip(ax_a.get_yticklabels(), order_a):
    t.set_color(COLOR[fam[m]])
ax_a.tick_params(axis="y", length=0, pad=2)
ax_a.set_xlabel("Balanced accuracy (%)")
grid(ax_a, "x")
key_a = [Line2D([], [], ls="", marker=FRAC_MARK[f], ms=FRAC_MS[f], mfc=FRAC_COL[f], mec="white", mew=0.5,
                label=f"{NBIO[f]}" + (" biopsies" if f == 100 else "")) for f in FR]
fig.legend(handles=key_a, loc="lower center", bbox_to_anchor=((28 + 27) / W_MM, 1 - (TOP1 - 1.5) / H_MM), ncol=5,
           frameon=False, borderpad=0, borderaxespad=0, handletextpad=0.1, columnspacing=0.8, fontsize=FS_TICK)

# ---------------------------------------------------------------- b: % of full-data BA, >=95% border
# Rows grouped by the smallest tested fraction reaching >=95% of the model's full-data BA, the best model (44
# biopsies) on top within each group; the border separates the fractions below 95% (left) from the first that
# reaches it, so the staircase shows how much data each model needs.
nb = need.assign(ba100=ba[100]).sort_values(["fraction_for_95pct", "ba100"], ascending=[True, False])
order_b = nb.index.tolist()
M = nb[[f"pct_of_full_{f}" for f in FR[:-1]]].to_numpy()
first = np.array([FR.index(f) for f in nb.fraction_for_95pct])
assert all((M[i, first[i]] >= 95) and (M[i, :first[i]] < 95).all() for i in range(len(M)))
base = LinearSegmentedColormap.from_list("de", ["#FFFFFF", "#D9C6E3", "#8A5BA6"])
cmap = ListedColormap(base(np.linspace(0.12, 1, 256)))
vmin, vmax = 70, 101
ax_b = axes_mm(124, TOP1, 40, H1)
im = ax_b.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax_b.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=FS_TICK, color=HS.INK)
ax_b.set_xticks(range(4)); ax_b.set_xticklabels([f"{f}%\n({NBIO[f]})" for f in FR[:-1]], linespacing=1.0)
ax_b.set_yticks(range(len(order_b))); ax_b.set_yticklabels([name(m) for m in order_b], fontsize=FS_NAME)
for t, m in zip(ax_b.get_yticklabels(), order_b):
    t.set_color(COLOR[fam[m]])
ax_b.set_xticks(np.arange(-0.5, 4), minor=True); ax_b.set_yticks(np.arange(-0.5, len(M)), minor=True)
ax_b.grid(which="minor", color="white", lw=KI_MIN_LW); ax_b.tick_params(which="both", length=0, pad=2)
for sp in ax_b.spines.values():
    sp.set_visible(False)
ax_b.set_xlabel("Training data (biopsies)")
# border at the right edge of each row's first cell reaching >=95%, joined between rows; the cells before it in
# that row are below 95%
px, py = [], []
for i, j in enumerate(first):
    px += [j + 0.5, j + 0.5]; py += [i - 0.5, i + 0.5]
ax_b.plot(px, py, color=HS.INK, lw=1.8, solid_joinstyle="miter", solid_capstyle="butt", zorder=5, clip_on=False)
cax = axes_mm(167, TOP1 + 8, 2.6, H1 - 16)
cb = fig.colorbar(im, cax=cax, ticks=[70, 80, 90, 100])
cb.outline.set_visible(False); cb.ax.tick_params(length=2, pad=1.5)
cb.set_label("% of full-data balanced accuracy", fontsize=FS_TICK, labelpad=2)
mm_text(124 + 20, TOP1 - 4.5, "Balanced accuracy as % of the 44-biopsy value", ha="center", va="bottom",
        fontsize=FS_LABEL)
bkey = [Line2D([], [], color=HS.INK, lw=1.8,
               label="Smallest tested training fraction reaching ≥95%\nof full-data balanced accuracy (line at its right edge)")]
fig.legend(handles=bkey, loc="upper center", bbox_to_anchor=((124 + 20) / W_MM, 1 - (TOP1 + H1 + 11.5) / H_MM),
           frameon=False, borderpad=0, borderaxespad=0, handlelength=1.6, handletextpad=0.4, fontsize=FS_TICK)
# centred under the heatmap, since the key belongs to b only

# ---------------------------------------------------------------- c: sensitivity and specificity
TOPC, HC = TOP1 + H1 + 22, 40
ax_c = axes_mm(15, TOPC, 70, HC)
x = np.array(FR, float)
sens_spec = {}
for col, ls, filled, dx in (("rec1", "-", True, -1.0), ("rec0", (0, (4, 2)), False, 1.0)):
    for f_, color in (("Pathology FM", FM_C), ("Natural-image ViT", VIT_C)):
        d = runs[runs.model.map(KEY2DISP).map(fam) == f_]
        R = 100 * d.groupby(["frac", "model"])[col].mean().groupby("frac").agg(["mean", "sem"]).reindex(FR)
        sens_spec[(col, f_)] = R
        ax_c.errorbar(x + dx, R["mean"], yerr=R["sem"], marker="o", ms=3.4, lw=1.2, ls=ls, elinewidth=KI_MIN_LW,
                      capsize=0, color=color, mfc=color if filled else "white", mec=color, mew=KI_MIN_LW, zorder=3)
ax_c.set_xlim(3, 107); ax_c.set_xticks(FR)
ax_c.set_xticklabels([f"{f}%\n({NBIO[f]})" for f in FR], linespacing=1.0)
ax_c.set_ylim(45, 93); ax_c.set_yticks([50, 60, 70, 80, 90])
ax_c.set_xlabel("Training data (biopsies)"); ax_c.set_ylabel("Mean over encoders (%)")
grid(ax_c)
cls_h = [Line2D([], [], color=HS.INK, lw=1.2, marker="o", ms=3.4, label="Sensitivity (proliferative)"),
         Line2D([], [], color=HS.INK, lw=1.2, ls=(0, (4, 2)), marker="o", ms=3.4, mfc="white",
                label="Specificity (non-proliferative)")]
fam_h = [Line2D([], [], color=FM_C, lw=1.4, label="Pathology FM"),
         Line2D([], [], color=VIT_C, lw=1.4, label="Natural-image ViT")]
ax_c.legend(handles=cls_h + fam_h, loc="lower right", frameon=False, fontsize=FS_TICK, handlelength=2.6,
            borderaxespad=0.3, labelspacing=0.3)

# ---------------------------------------------------------------- d: adaptation method x training size
# Mean BA of the 11 pathology FMs for each adaptation method and training size, styled like the strategy table of
# Figure 5: shading within each column, best in bold.
# Computed from the per-run records rather than the rounded summary table (LoRA at 44 biopsies: 87.25, not 87.2);
# the 4-biopsy values average each FM's two draws first.
allr = pd.read_csv(DE / "all_runs.csv")
allr = allr[allr.model.map(KEY2DISP).map(fam) == "Pathology FM"]
mo = 100 * allr.groupby(["method", "model", "frac"]).ba.mean().groupby(["method", "frac"]).mean().unstack()[FR]
assert (allr.groupby(["method", "frac"]).model.nunique() == 11).all()
METH_D = [("frozen", "Frozen + MLP"), ("lora", "LoRA"), ("dora", "DoRA"), ("partial", "Partial FT"), ("full", "Full FT")]
MD = mo.loc[[k for k, _ in METH_D]].round(1).to_numpy()
ax_d = axes_mm(120, TOPC + 7, 58, HC - 9)
for j in range(MD.shape[1]):
    col = MD[:, j]
    nrm = (col - col.min()) / (col.max() - col.min())
    for i in range(MD.shape[0]):
        ax_d.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=base(0.15 + 0.85 * nrm[i]), edgecolor="white",
                                     lw=0.8))
        ax_d.text(j + 0.5, i + 0.5, f"{col[i]:.1f}", ha="center", va="center", fontsize=FS_TICK, color=HS.INK,
                  fontweight="bold" if col[i] == col.max() else "normal")
ax_d.set_xlim(0, MD.shape[1]); ax_d.set_ylim(MD.shape[0], 0)
ax_d.set_xticks(np.arange(MD.shape[1]) + 0.5)
ax_d.set_xticklabels([f"{f}%\n({NBIO[f]})" for f in FR], linespacing=1.0)
ax_d.set_yticks(np.arange(MD.shape[0]) + 0.5); ax_d.set_yticklabels([l for _, l in METH_D], fontsize=FS_NAME)
ax_d.tick_params(length=0, pad=2)
for sp in ax_d.spines.values():
    sp.set_visible(False)
ax_d.set_xlabel("Training data (biopsies)")
mm_text(120 + 29, TOPC + 1.5, "Mean balanced accuracy (%) of 11 pathology FMs", ha="center", va="center",
        fontsize=FS_LABEL)

for letter, left, top in (("a", 0.5, 2), ("b", 96, 2), ("c", 0.5, TOPC - 6), ("d", 93, TOPC - 6)):
    mm_text(left, top, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

# values quoted in the legend
for (col, f_), R in sens_spec.items():
    print(f"c {col} {f_}: " + ", ".join(f"{f}% {R.loc[f, 'mean']:.1f}" for f in FR))
print("a 4 / 11 / 44 biopsies:", {m: tuple(ba.loc[m, [10, 25, 100]].round(1)) for m in order_a[:3] + ["CONCH"]})
print("a 11-of-44 %:", {m: round(need.loc[m, "pct_of_full_25"]) for m in order_a})
print("d methods x size:", dict(zip([l for _, l in METH_D], MD.tolist())))
print("b groups:", {f: nb[nb.fraction_for_95pct == f].index.tolist() for f in (25, 50, 75)})
ki_finalize(fig)
fig.savefig(OUT / "fig7_data_efficiency.pdf")
fig.savefig(OUT / "fig7_data_efficiency.png", dpi=200)
print("wrote", OUT / "fig7_data_efficiency.pdf")
