"""Supplementary Figure S25: ensembles of pathology FMs.

  a  held-out balanced accuracy and proliferative sensitivity of every combination rule (voting, stacking,
     boosting) applied to the top 3-6 FMs, minus the Virchow2 fold ensemble, in percentage points
  b  sensitivity and specificity of each rule at the number of FMs with the highest out-of-fold development
     balanced accuracy, and of the single FMs
  c  per family, the best single model against the ensemble of the family's top models (95% CI)

Every FM enters as the mean probability of its five fold models. Inputs: results/ensembles/ensemble_methods.csv
and family_ensembles.csv.

    python figures/supplementary/ensembles.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import HS, RESULTS, apply_style, save

ENS = RESULTS / "ensembles"
GROUPS = [("Voting", ["Mean probability", "Weighted mean probability", "Median probability", "Trimmed mean probability",
                      "Mean log-odds", "Majority vote", "Weighted majority vote", "Most confident FM"]),
          ("Stacking", ["Logistic regression", "L1 logistic regression", "Balanced logistic regression",
                        "Random forest"]),
          ("Boosting", ["Gradient boosting", "AdaBoost"])]
# rule-family colours after the stains: hematoxylin purple, eosin pink, Masson trichrome blue
RULE_COLOR = {"Voting": "#5B2C6F", "Stacking": "#C2477F", "Boosting": "#2E6E9E"}
SENS_C, SPEC_C = HS.PROLIF, "#5B2C6F"


def _row_axis(ax, labels, headers):
    y = np.arange(len(labels))[::-1]
    ax.set_yticks(y); ax.set_yticklabels(labels)
    for t, lab in zip(ax.get_yticklabels(), labels):
        if lab in headers:
            t.set_fontweight("bold"); t.set_color(HS.INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    return y




SHORT_RULE = {"Weighted mean probability": "Weighted mean", "Median probability": "Median",
              "Trimmed mean probability": "Trimmed mean", "Weighted majority vote": "Weighted majority",
              "Most confident FM": "Most confident", "Balanced logistic regression": "Class-balanced logistic"}
SAVE_PAD = 0.24  # inches of export margin allowed for in the canvas sizes


def _signed(v):
    s = f"{v:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s.replace("-", "−")


def _sym_limit(values, step=0.5):
    """Symmetric colour limit: max |value| rounded up to `step` (never clipped)."""
    return max(step, float(np.ceil(np.nanmax(np.abs(values)) / step - 1e-9) * step))


def _sym_ticks(vmax):
    t = 2.0 if vmax >= 5 else (1.0 if vmax >= 2 else 0.5)
    half = np.arange(t, vmax + 1e-9, t)
    return [float(x) for x in np.concatenate([-half[::-1], [0.0], half])]


def fig_bubbles(m, ref):
    """Annotated heatmaps: held-out balanced accuracy and proliferative sensitivity of every ensemble minus the
    reference (the Virchow2 fold ensemble); rows = combination rules grouped by family, columns = number of FMs.
    Symmetric diverging scale fitted to the data."""
    ks, gap, fs = (3, 4, 5, 6), 0.45, 6.5
    rows = []  # (group index, method, y)
    y = 0.0
    for gi, (fam, methods) in enumerate(GROUPS):
        for meth in methods:
            rows.append((gi, fam, meth, y)); y += 1
        y += gap
    ymax = y - gap
    ens = m[m.method_family.isin([f for f, _ in GROUPS]) & m.k.isin(ks)]
    name = ref.method
    panels = []
    for col, lab in (("ba", f"ΔBA vs {name} (pp)"), ("sensitivity", f"ΔSensitivity vs {name} (pp)")):
        vmax = _sym_limit((ens[col] - ref[col]) * 100)
        panels.append((col, lab, vmax, _sym_ticks(vmax)))
    cmap = HS.DIV_CMAP  # low = steel blue, high = purple (purple = better)
    W, H = HS.WIDTH_DOUBLE + 7.9 * HS.MM - SAVE_PAD, 92 * HS.MM - SAVE_PAD  # tight bbox trims ~8 mm of the left margin
    fig = plt.figure(figsize=(W, H))
    left, mid, right = 34 * HS.MM, 7 * HS.MM, 1 * HS.MM
    pw = (W - left - mid - right) / 2
    top, ph = 7 * HS.MM, H - 7 * HS.MM - 19 * HS.MM
    axes = []
    for pi, (col, cblab, vmax, ticks) in enumerate(panels):
        x0 = left + pi * (pw + mid)
        ax = fig.add_axes([x0 / W, 1 - (top + ph) / H, pw / W, ph / H])
        axes.append(ax)
        norm = TwoSlopeNorm(0, -vmax, vmax)
        for gi, fam, meth, yy in rows:
            for xi, k in enumerate(ks):
                r = m[(m.method_family == fam) & (m.method == meth) & (m.k == k)].iloc[0]
                v = (r[col] - ref[col]) * 100
                face = cmap(norm(np.clip(v, -vmax, vmax)))
                ax.add_patch(Rectangle((xi - 0.5, yy - 0.5), 1, 1, facecolor=face, edgecolor="white", lw=0.8))
                ax.text(xi, yy, _signed(v), ha="center", va="center", fontsize=fs, color=HS.cell_text_color(face))
        ax.set_xlim(-0.5, len(ks) - 0.5); ax.set_ylim(ymax - 0.5, -0.5)
        ax.xaxis.tick_top()
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"{k} FMs" for k in ks], fontsize=fs)
        ax.set_yticks([r[3] for r in rows])
        ax.set_yticklabels([SHORT_RULE.get(r[2], r[2]) for r in rows] if pi == 0 else [], fontsize=fs)
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cw = pw * 0.62
        cax = fig.add_axes([(x0 + (pw - cw) / 2) / W, 1 - (top + ph + 6.5 * HS.MM) / H, cw / W, 1.8 * HS.MM / H])
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks)
        cb.ax.set_xticklabels([(_signed(t)[:-2] if float(t).is_integer() else _signed(t)) if t else "0"
                               for t in ticks], fontsize=fs)
        cb.ax.tick_params(length=2, width=0.5, pad=1.5)
        cb.outline.set_linewidth(0.4)
        cb.set_label(cblab, fontsize=HS.FS_LABEL, labelpad=2)
    # Rule-family labels, rotated, left of the rule names.
    ax = axes[0]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    x_min = min(t.get_window_extent(r).x0 for t in ax.get_yticklabels())
    x_fig = fig.transFigure.inverted().transform((x_min - 4, 0))[0]
    for gi, (fam, methods) in enumerate(GROUPS):
        ys = [rr[3] for rr in rows if rr[0] == gi]
        yc = fig.transFigure.inverted().transform(ax.transData.transform((0, np.mean(ys))))[1]
        fig.text(x_fig, yc, fam, rotation=90, ha="right", va="center", fontsize=HS.FS_LABEL, fontweight="bold",
                 color=RULE_COLOR[fam])
    for a, letter in zip(axes, "ab"):
        HS.panel_letter(a, letter, x=-0.005)
    save(fig, "figS25a_ensemble_bubbles")


def fig_sens_spec(m, ref):
    """Reference first, then the other single FMs, then each rule at the number of FMs with the highest
    development (out-of-fold) balanced accuracy."""
    single = m[m.method_family == "Single model"]
    rows = [("Single FM", None), (ref.method, ref)]
    rows += [(r.method, r) for _, r in single.iterrows() if r.method != ref.method]
    for fam, methods in GROUPS:
        rows.append((fam, None))
        for meth in methods:
            s = m[(m.method_family == fam) & (m.method == meth)]
            r = s.loc[s.dev_ba.idxmax()]
            rows.append((f"{meth} ({int(r.k)} FMs)", r))
    labels = [a for a, _ in rows]
    fig, ax = plt.subplots(figsize=(HS.WIDTH_MID, 118 * HS.MM))
    y = _row_axis(ax, labels, {a for a, b in rows if b is None})
    for yi, (_, r) in zip(y, rows):
        if r is None:
            continue
        ax.plot([r.sensitivity, r.specificity], [yi, yi], color=HS.RULE, lw=2.0, zorder=1, solid_capstyle="round")
        ax.scatter(r.sensitivity, yi, s=22, color=SENS_C, edgecolor="white", lw=0.4, zorder=3)
        ax.scatter(r.specificity, yi, s=22, marker="s", color=SPEC_C, edgecolor="white", lw=0.4, zorder=3)
    for t, lab in zip(ax.get_yticklabels(), labels):
        if lab in RULE_COLOR:
            t.set_color(RULE_COLOR[lab])
    vals = np.concatenate([[r.sensitivity, r.specificity] for _, r in rows if r is not None])
    ax.set_xlim(np.floor(vals.min() / 0.01) * 0.01 - 0.005, np.ceil(vals.max() / 0.01) * 0.01 + 0.005)
    ax.tick_params(axis="y", labelsize=8.0); ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel("Sensitivity or specificity (held-out test set)", fontsize=8.0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=SENS_C, markersize=4.5, label="Sensitivity (proliferative)"),
                       Line2D([], [], marker="s", ls="", color=SPEC_C, markersize=4.5, label="Specificity")],
              loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, handletextpad=0.2, columnspacing=1.2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "figS25b_ensemble_sens_spec")


def fig_family(d):
    """Per family: best single model against the ensemble of the family's top models (the members are named in the
    figure legend)."""
    fams = [("Pathology FMs", "Pathology FM"), ("Natural-image ViTs", "Natural-image ViT"), ("ImageNet CNNs", "ImageNet CNN")]
    labels, rows, headers = [], [], set()
    for raw, fam in fams:
        s = d[d.family == raw]
        single = s[s.kind == "best single"].iloc[0]
        ens = s[s.kind == "best ensemble"].iloc[0]
        labels.append(fam); rows.append((fam, None, None)); headers.add(fam)
        labels.append("Best single\n({})".format(HS.model_name(single.members)))
        rows.append((fam, single, "single"))
        labels.append(f"Ensemble of {int(ens.n_members)}"); rows.append((fam, ens, "ens"))
    fig, ax = plt.subplots(figsize=(68 * HS.MM - SAVE_PAD, 108 * HS.MM - SAVE_PAD))
    y = _row_axis(ax, labels, headers)
    for yi, (fam, r, kind) in zip(y, rows):
        if r is None:
            continue
        c, mk = HS.FAMILY_COLOR[fam], HS.FAMILY_MARKER[fam]
        ax.plot([r.ci95_lo, r.ci95_hi], [yi, yi], color=c, lw=0.9, zorder=2, solid_capstyle="butt")
        ax.scatter(r.ba, yi, s=26, marker=mk, facecolor="white" if kind == "single" else c, edgecolor=c, lw=0.9,
                   zorder=3)
        ax.annotate(f"{r.ba:.3f}", (r.ci95_hi, yi), xytext=(3, 0), textcoords="offset points", va="center",
                    ha="left", fontsize=HS.FS_TICK, color=HS.INK)
    for t, lab in zip(ax.get_yticklabels(), labels):
        if lab in headers:
            t.set_color(HS.FAMILY_COLOR[lab])
    ax.set_xlim(0.81, 0.94)
    ax.set_xticks([0.82, 0.86, 0.90, 0.94])
    ax.spines["bottom"].set_bounds(0.81, 0.94)
    ax.set_xlabel("Balanced accuracy,\nheld-out test set (95% CI)", fontsize=8.0)
    ax.tick_params(axis="y", labelsize=8.0); ax.tick_params(axis="x", labelsize=7.5)
    fig.tight_layout(pad=0.2)
    save(fig, "figS25c_family_ensembles")


def reference_row(m):
    """The single-model row named in its `reference` column ("Virchow2 (five-fold fold ensemble)")."""
    name = str(m["reference"].iloc[0]).split(" (")[0]
    single = m[m.method_family == "Single model"]
    hit = single[single.method == name]
    if len(hit) != 1 or abs(float(hit.delta_vs_top_cv_fm.iloc[0])) > 1e-12:
        raise RuntimeError(f"reference row {name!r} not found or delta != 0")
    return hit.iloc[0]


def main():
    apply_style()
    m = pd.read_csv(ENS / "ensemble_methods.csv")
    ref = reference_row(m)
    fig_bubbles(m, ref)
    fig_sens_spec(m, ref)
    fig_family(pd.read_csv(ENS / "family_ensembles.csv"))


if __name__ == "__main__":
    main()
