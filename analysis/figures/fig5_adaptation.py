"""Figure 5: encoder adaptation.

  a  frozen encoder against fine-tuned balanced accuracy, 16 transformers           results/adaptation/frozen_vs_finetuned.csv
  b  adaptation strategies, balanced accuracy against trainable parameters         results/adaptation/strategies_vs_trainable_parameters.csv
  c  strategy x metric matrix, means of the 11 pathology FMs                       results/adaptation/summary.csv
  d  balanced accuracy of each pathology FM under each strategy                    results/adaptation/summary.csv

    python figures/fig5_adaptation.py
"""
from matplotlib.colors import LinearSegmentedColormap

from print_style import *   # noqa: F401,F403

FM_C, VIT_C, CNN_C = COLOR["Pathology FM"], COLOR["Natural-image ViT"], COLOR["ImageNet CNN"]
FAMX = {**FAM, "ImageNet ViT": "Natural-image ViT"}
SHORT_VIT = {"ViT-g/14 (DINOv2)": "ViT-g/14", "ViT-H/14 (MAE)": "ViT-H/14", "ViT-L/16 (MAE)": "ViT-L/16",
             "ViT-B/16 (MAE)": "ViT-B/16", "ViT-Ti/16 (supervised)": "ViT-Ti/16"}


def short(m):
    return SHORT_VIT.get(name(m), name(m))


W_MM, H_MM = 183, 114
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))


def axes_mm(left, top, width, height):
    return fig.add_axes([left / W_MM, 1 - (top + height) / H_MM, width / W_MM, height / H_MM])


def mm_text(x, y, s, **kw):
    fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


TOP1, H1 = 5, 48
TOP2, H2 = 67, 36
P_LO, P_HI = 2.5, 1135      # parameter range (M) of all 23 encoders; same marker-area scale as Figure 6a


def p_area(pm):
    lp = np.log10(np.asarray(pm, float))
    return 10 + (lp - np.log10(P_LO)) / (np.log10(P_HI) - np.log10(P_LO)) * 80


# ---------------------------------------------------------------- a: frozen vs fine-tuned, each transformer
b4 = pd.read_csv(RESULTS / "adaptation/frozen_vs_finetuned.csv")
b4["fam"] = b4.family.map(FAMX)
b4["short"] = b4.model.map(short)
assert len(b4) == 16 and b4.fam.notna().all()
ax_a = axes_mm(13, TOP1, 88, H1)
xa, ya = 100 * b4.frozen_ba.to_numpy(), 100 * b4.ba_mean.to_numpy()
# marker area = parameter count, which links adaptation to cost (Figure 6)
sa = p_area(b4.parameters_m) * np.where(b4.fam == "Natural-image ViT", HS.MARKER_AREA["s"], 1)
for f in ("Pathology FM", "Natural-image ViT"):
    m = (b4.fam == f).to_numpy()
    ax_a.scatter(xa[m], ya[m], s=sa[m], marker=MARKER[f], color=COLOR[f], edgecolor="white", lw=0.4, zorder=4)
ax_a.plot([50, 100], [50, 100], ls=(0, (4, 2)), color="#6E6E6E", lw=1.0, zorder=1)
# key with a line sample in the empty upper-left corner (above the line, fine-tuning helped; stated in the legend)
ax_a.legend(handles=[Line2D([], [], ls=(0, (4, 2)), color="#6E6E6E", lw=1.0, label="Fine-tuned = frozen")],
            loc="upper left", frameon=False, handlelength=2.2, handletextpad=0.5, borderaxespad=0.3,
            fontsize=FS_TICK - 0.5)
ax_a.add_artist(ax_a.get_legend())
ax_a.set_xlim(51, 95.5); ax_a.set_ylim(77.5, 90.7)
ax_a.set_xticks([60, 70, 80, 90]); ax_a.set_yticks([78, 82, 86, 90])
ax_a.set_xlabel("Frozen encoder, bal. acc. (%)"); ax_a.set_ylabel("Fine-tuned, bal. acc. (%)")
grid(ax_a)
MANUAL_A = {"Virchow2": ("at", 86, 90.0, "left"), "H-Optimus-0": ("at", 86, 89.0, "left"),
            "UNI2-h": ("at", 86, 88.0, "left"), "mSTAR": ("at", 86, 87.0, "left"), "GPFM": ("at", 86, 86.0, "left"),
            "CONCH": ("at", 86, 85.0, "left"), "GloPath": ("at", 86, 83.8, "left"),
            "Midnight": ("at", 75.5, 88.6, "right"), "Hibou-L": ("at", 75.5, 87.4, "right"),
            "Prov-GigaPath": ("at", 75.5, 82.8, "right"), "Phikon-v2": ("right", 0, 0),
            "ViT-H/14": ("at", 62.5, 86.2, "left"), "ViT-B/16": ("at", 62.5, 85.1, "left"),
            "ViT-L/16": ("at", 62.5, 83.6, "left"), "ViT-g/14": ("right", 0, 0), "ViT-Ti/16": ("right", 0, 0)}
place_labels(ax_a, xa, ya, b4.short.tolist(), b4.fam.map(COLOR).tolist(), sa, manual=MANUAL_A)
for t in ax_a.texts:                       # names stay legible where the dashed diagonal passes behind them
    t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9)); t.set_zorder(6)

# ---------------------------------------------------------------- b: adaptation strategies
b5 = pd.read_csv(RESULTS / "adaptation/strategies_vs_trainable_parameters.csv")
ada = pd.read_csv(RESULTS / "adaptation/summary.csv")
assert len(ada) == 77 and ada.fm.nunique() == 11
METH = [("frozen", "Frozen encoder + MLP head", "Frozen + MLP"), ("layernorm", "LayerNorm tuning", "LayerNorm"),
        ("bitfit", "BitFit", "BitFit"), ("lora", "LoRA", "LoRA"), ("dora", "DoRA", "DoRA"),
        ("partial", "Partial fine-tuning", "Partial FT"), ("full", "Full fine-tuning", "Full FT")]
assert set(ada.method) == {m for m, *_ in METH}, set(ada.method)
ax_b = axes_mm(115, TOP1, 66, H1)
MCOL = "#5B3A6E"
for key, lab, short_lab in METH:
    r = b5[b5.method == lab].iloc[0]
    v = 100 * ada[ada.method == key].heldout_ba_mean.to_numpy()
    assert abs(v.mean() / 100 - r.y) < 1e-9
    ax_b.scatter(np.full(len(v), r.x), v, s=6, color=FM_C, alpha=0.3, lw=0, zorder=2)
    ax_b.plot([r.x, r.x], [100 * (r.y - r.sd), 100 * (r.y + r.sd)], color=FM_C, lw=0.9, zorder=3)
    ax_b.scatter([r.x], [100 * r.y], s=34, color=FM_C, edgecolor="white", lw=0.6, zorder=4)
ax_b.set_xscale("log"); ax_b.set_xlim(5e4, 2.5e9); ax_b.set_ylim(72, 93); ax_b.set_yticks([75, 80, 85, 90])
ax_b.set_xlabel("Trainable parameters (median)"); ax_b.set_ylabel("Balanced accuracy (%)")
grid(ax_b)
MANUAL_B = {"Frozen + MLP": ("right", 0, 0), "LayerNorm": ("left", 0, 0), "BitFit": ("right", 0, 0),
            "LoRA": ("left", 0, 0), "DoRA": ("right", 0, 0), "Partial FT": ("left", -6, 0), "Full FT": ("right", 0, 0)}
bx = np.array([b5[b5.method == lab].x.iloc[0] for _, lab, _ in METH])
by = np.array([100 * b5[b5.method == lab].y.iloc[0] for _, lab, _ in METH])
place_labels(ax_b, bx, by, [s for *_, s in METH], [MCOL] * 7, np.full(7, 34.0), manual=MANUAL_B)

# ---------------------------------------------------------------- c: strategy x metric matrix
COLS = [("heldout_ba_mean", "Bal. acc.", 100, 1), ("heldout_sens_proliferative_mean", "Sens.", 100, 1),
        ("heldout_sens_nonproliferative_mean", "Spec.", 100, 1), ("heldout_f1_macro_mean", "F1", 1, 3),
        ("heldout_auroc_mean", "AUROC", 1, 3), ("heldout_prolif_auprc_mean", "PR-AUC", 1, 3)]
full_n = ada[ada.method == "full"].set_index("fm").n_trainable
pct = {k: 100 * (ada[ada.method == k].set_index("fm").n_trainable / full_n).median() for k, *_ in METH}
mat = np.array([[ada[ada.method == k][c].mean() for c, *_ in COLS] for k, *_ in METH])
ax_c = axes_mm(20, TOP2 + 9, 57, H2)
cmap = LinearSegmentedColormap.from_list("strat", ["#FFFFFF", "#D9C6E3", "#8A5BA6"])
def shade(n):                                 # c and d: same shading, scaled within each column
    return cmap(0.15 + 0.85 * n)


for j, (c, head, sc, dp) in enumerate(COLS):
    col = mat[:, j]
    norm = (col - col.min()) / (col.max() - col.min())
    for i in range(len(METH)):
        ax_c.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=shade(norm[i]), edgecolor="white", lw=0.8))
        best = col[i] == col.max()
        ax_c.text(j + 0.5, i + 0.5, f"{sc * col[i]:.{dp}f}", ha="center", va="center", fontsize=FS_TICK - 0.5,
                  color=HS.INK, fontweight="bold" if best else "normal")
ax_c.set_xlim(0, len(COLS)); ax_c.set_ylim(len(METH), 0)
ax_c.set_xticks(np.arange(len(COLS)) + 0.5)
ax_c.set_xticklabels([h for _, h, _, _ in COLS], fontsize=FS_TICK - 0.5)
ax_c.xaxis.tick_top()
ax_c.set_yticks(np.arange(len(METH)) + 0.5)
ax_c.set_yticklabels([f"{s}" for *_, s in METH], fontsize=FS_NAME)
ax_c.tick_params(length=0, pad=2)
for sp in ax_c.spines.values():
    sp.set_visible(False)
for i, (k, *_r) in enumerate(METH):          # trainable share on the right
    ax_c.text(len(COLS) + 0.12, i + 0.5, f"{pct[k]:.1f}%" if pct[k] < 10 else f"{pct[k]:.0f}%", ha="left",
              va="center", fontsize=FS_TICK - 0.5, color=HS.MUTED)
ax_c.text(len(COLS) + 0.12, -0.15, "Trained", ha="left", va="bottom", fontsize=FS_TICK - 0.5, color=HS.MUTED)
mm_text(48.5, TOP2 + 1.5, "Mean of 11 pathology FMs (all metrics \u2191)", ha="center", va="center", fontsize=FS_LABEL)

# family key once, in the empty lower-left corner of a (two families: CNNs have no frozen-feature classifier)
key = [Line2D([], [], ls="", marker=MARKER[f], ms=4.4 * (0.9 if MARKER[f] == "s" else 1), color=COLOR[f], mec="white",
              mew=0.4, label=f) for f in ("Pathology FM", "Natural-image ViT")]
lg_fam = ax_a.legend(handles=key, loc="lower left", bbox_to_anchor=(0, 0.25), frameon=False, handletextpad=0.2,
                     labelspacing=0.3, borderaxespad=0.2, fontsize=FS_TICK - 0.5)
ax_a.add_artist(lg_fam)
size_h = [Line2D([], [], ls="", marker="o", ms=np.sqrt(p_area(v)), mfc="#CCCCCC", mec=HS.MUTED, mew=0.4,
                 label=f"{v:,}") for v in (10, 100, 1000)]
lg_size = ax_a.legend(handles=size_h, title="Parameters (M)", loc="lower left", bbox_to_anchor=(0, 0), frameon=False,
                      ncol=3, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2, fontsize=FS_TICK - 0.5,
                      title_fontsize=FS_TICK - 0.5)
lg_size._legend_box.align = "left"

# ---------------------------------------------------------------- d: each FM under each strategy
# FMs in Table 1 order, held-out BA in every cell, shading scaled within each column as in c, and each FM's best
# strategy in bold (ties at the printed precision count as best). The share of parameters trained is in c.
fm_order = b4[b4.fam == "Pathology FM"].sort_values("ba_mean", ascending=False).model.tolist()
assert len(fm_order) == 11 and set(fm_order) == set(ada.model)
ba_fm = ada.pivot(index="model", columns="method", values="heldout_ba_mean").loc[fm_order, [k for k, *_ in METH]]
ax_d = axes_mm(115, TOP2 + 9, 60, H2)
vals = (100 * ba_fm).round(1).to_numpy()
nrm = (vals - vals.min(0)) / (vals.max(0) - vals.min(0))
for i in range(len(fm_order)):
    for j, v in enumerate(vals[i]):
        best = v == vals[i].max()
        ax_d.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=shade(nrm[i, j]), edgecolor="white", lw=0.8))
        ax_d.text(j + 0.5, i + 0.5, f"{v:.1f}", ha="center", va="center", fontsize=FS_TICK - 0.5,
                  color=HS.INK, fontweight="bold" if best else "normal")
ax_d.set_xlim(0, len(METH)); ax_d.set_ylim(len(fm_order), 0)
ax_d.set_xticks(np.arange(len(METH)) + 0.5)
ax_d.set_xticklabels(["Frozen\n+ MLP", "Layer-\nNorm", "BitFit", "LoRA", "DoRA", "Partial\nFT", "Full\nFT"],
                     fontsize=FS_TICK - 0.5, linespacing=1.0)
ax_d.xaxis.tick_top()
ax_d.set_yticks(np.arange(len(fm_order)) + 0.5)
ax_d.set_yticklabels(fm_order, fontsize=FS_NAME, color=FM_C)
ax_d.tick_params(length=0, pad=2)
for sp in ax_d.spines.values():
    sp.set_visible(False)
mm_text(145, TOP2 + 1.5, "Balanced accuracy (%) of each pathology FM", ha="center", va="center", fontsize=FS_LABEL)
best_by_fm = {f: [k for k, v in (100 * ba_fm.loc[f]).round(1).items() if v == (100 * ba_fm.loc[f]).round(1).max()]
              for f in fm_order}
print("d best strategy per FM (printed precision):", best_by_fm)

for letter, left, top in (("a", 0.5, 2), ("b", 104, 2), ("c", 0.5, TOP2 - 1), ("d", 91, TOP2 - 1)):
    mm_text(left, top, letter, fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
ki_finalize(fig)
fig.savefig(OUT / "fig5_adaptation.pdf")
fig.savefig(OUT / "fig5_adaptation.png", dpi=200)

print("trained % of full FT (median):", {k: round(v, 1) for k, v in pct.items()})
print("matrix (rows strategies):"); print(pd.DataFrame(mat, index=[s for *_, s in METH], columns=[h for _, h, _, _ in COLS]).round(3).to_string())
print("wrote", OUT / "fig5_adaptation.pdf")
