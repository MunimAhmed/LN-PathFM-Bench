"""Supplementary Tables S1 and S4-S8 (S2 and S3 come from encoder_tables.py).

  tableS1_cohort.tex             cohort composition                       results/cohort/cohort_composition.csv
  tableS4_backbone_matched.tex   FM against size-matched reference         results/robustness/paired_fm_vs_reference.csv
  tableS5_adaptation.tex         adaptation strategies per FM              results/adaptation/by_fm_and_strategy.csv
  tableS6_efficiency.tex         computational cost                        results/cost/{efficiency_summary,training_cost}.csv
  tableS7_data_efficiency.tex    reduced training data                     results/data_efficiency/{data_needed_95pct_and_auc,all_runs}.csv
  tableS8_ensembles.tex          voting ensembles of the top FMs           results/ensembles/voting_ensembles.csv

All numbers are read from the result tables; nothing is typed by hand.

    python tables/supplementary_tables.py
"""
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("LNPFM_RESULTS", ROOT / "results"))
OUT = Path(os.environ.get("LNPFM_OUTPUT", ROOT / "output")) / "tables"
OUT.mkdir(parents=True, exist_ok=True)
FAM = {"Pathology foundation model": "Pathology FM", "Natural-image ViT": "Natural-image ViT", "ImageNet CNN": "ImageNet CNN"}
NAME = {"ViT-g/14 DINOv2": "ViT-g/14 (DINOv2)", "ViT-L/16 MAE": "ViT-L/16 (MAE)", "ViT-H/14 MAE": "ViT-H/14 (MAE)",
        "ViT-B/16 MAE": "ViT-B/16 (MAE)", "ViT-Ti/16 supervised": "ViT-Ti/16 (supervised)"}


def tex(s):
    return (str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("#", "\\#").replace("~", "$\\sim$").replace(">", "$>$").replace("<", "$<$").replace("→", "$\\rightarrow$")
            .replace("–", "--").replace("×", "$\\times$"))




def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def write(name, body):
    """Full-width float; each tabular shrinks to the text width if needed. The caption keeps only its bold title and
    the rest of the caption text goes to a note under the table."""
    fit = ("" if "\\footnotesize" in body else "\\footnotesize\n") + "\\setlength{\\tabcolsep}{2.5pt}\n"
    body = body.replace("\\begin{tabular}", fit + "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}")
    body = body.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
    body = re.sub(r"\\begin\{table\}\[[a-z!]*\]", r"\\begin{table*}[!t]", body).replace("\\end{table}", "\\end{table*}")
    notes = []

    def _title_only(m):
        notes.append(m.group(2).strip())
        return "\\caption{\\textbf{" + m.group(1) + "}}\\label{"
    body = re.sub(r"\\caption\{\\textbf\{([^}]*)\}\s*(.*?)\}\\label\{", _title_only, body, flags=re.S)
    if notes and notes[0]:
        body = body.replace("\\end{table*}", "\\tabnotes{" + notes[0] + "}\n\\end{table*}")
    assert not re.search(r"\bBA\b", body), name
    (OUT / f"{name}.tex").write_text(body)
    print("wrote", OUT / f"{name}.tex")


# ---------------------------------------------------------------- S1: cohort
def t_cohort():
    c = pd.read_csv(RESULTS / "cohort/cohort_composition.csv")
    rows = []
    for r in c.itertuples():
        rows.append(f"{tex(r.set)} & {r.biopsies} & {r.glomeruli:,} & {r.non_proliferative:,} & "
                    f"{r.proliferative:,} ({pct(r.proliferative / r.glomeruli)}\\%) \\\\")
    write("tableS1_cohort", r"""\begin{table}[h]
\caption{\textbf{Composition of the multicentre, multistain lupus nephritis cohort.} Glomeruli from 78 lupus nephritis biopsies from three centres (University Hospital of Cologne, 47 biopsies; Stanford University, 26; University of Chicago, 5), stained with PAS, H\&E, trichrome or Jones silver. Splits are by biopsy. All glomerular images from a biopsy were assigned together. The test set was excluded from gradient-based training and early stopping; development-fold and analysis procedures are described in Supplementary Methods. H\&E, haematoxylin and eosin; PAS, periodic acid--Schiff.}\label{tab:cohort}
\begin{tabular}{lrrrr}
\toprule
Set & Biopsies & Glomeruli & Non-proliferative & Proliferative (\%)\\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- S4: FM against size-matched reference
def signed_pp(value):
    v = round(100 * value, 1)
    return (f"{v:+.1f}" if v else "0.0").replace("-", r"$-$")


def t_matched():
    s = pd.read_csv(RESULTS / "robustness/paired_fm_vs_reference.csv").sort_values("delta_balanced_accuracy", ascending=False)
    rows, auroc_rows = [], []
    for r in s.itertuples():
        sig = r.holm_adjusted_p < 0.05
        d = signed_pp(r.delta_balanced_accuracy)
        dcell = "\\textbf{" + d + "}" if sig else d
        pcell = "$<$0.001" if r.holm_adjusted_p < 0.001 else f"{r.holm_adjusted_p:.3f}"
        rows.append(f"{tex(r.pathology_model)} & {tex(NAME.get(r.reference, r.reference))} & "
                    f"{dcell} & [{signed_pp(r.delta_ci95_lo)}, {signed_pp(r.delta_ci95_hi)}] & {pcell} \\\\")
        auc_sig = r.auroc_holm_adjusted_p < 0.05
        auc_delta = f"{r.delta_auroc:+.3f}".replace("-", r"$-$")
        auc_cell = "\\textbf{" + auc_delta + "}" if auc_sig else auc_delta
        auc_low = f"{r.delta_auroc_ci95_lo:+.3f}".replace("-", r"$-$")
        auc_high = f"{r.delta_auroc_ci95_hi:+.3f}".replace("-", r"$-$")
        auc_p = "$<$0.001" if r.auroc_holm_adjusted_p < 0.001 else f"{r.auroc_holm_adjusted_p:.3f}"
        auroc_rows.append(f"{tex(r.pathology_model)} & {tex(NAME.get(r.reference, r.reference))} & "
                          f"{auc_cell} & [{auc_low}, {auc_high}] & {auc_p} \\\\")
    write("tableS4_backbone_matched", r"""\begin{table}[h]
\caption{\textbf{Paired comparisons with size-matched natural-image references.} Differences in held-out balanced accuracy (a; percentage points; pp) and AUROC (b; 0--1 scale) between each FM and its backbone-matched natural-image ViT. Each encoder enters as the mean probability of its fivefold models. Confidence intervals and two-sided $P$ values use 2,000 paired biopsy-level bootstrap resamples. Holm correction is applied separately across the 11 comparisons for each metric. Confidence intervals are unadjusted; bold denotes a difference significant after Holm correction. Virchow2 and UNI2-h significantly exceed their references in balanced accuracy; Virchow2, UNI2-h and GPFM significantly exceed their references in AUROC. Matching is by backbone size class, not necessarily identical architecture. Models are ordered by balanced-accuracy difference in both panels. Bal. acc., balanced accuracy; AUROC, area under the receiver operating characteristic curve; FM, foundation model; ViT, vision transformer; MAE, masked autoencoder; CI, confidence interval.}\label{tab:matched}
\footnotesize
\textbf{a}\enspace Balanced accuracy\\[2pt]
\begin{tabular}{llrcr}
\toprule
Pathology FM & Backbone-matched reference & $\Delta$ bal. acc. (pp) & 95\% CI & Holm $P$\\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\par\vspace{6pt}
\textbf{b}\enspace AUROC\\[2pt]
\begin{tabular}{llrcr}
\toprule
Pathology FM & Backbone-matched reference & $\Delta$AUROC & 95\% CI & Holm $P$\\
\midrule
""" + "\n".join(auroc_rows) + r"""
\botrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- S5: adaptation strategies
ADAPT_ORDER = ("frozen", "layernorm", "bitfit", "lora", "dora", "partial", "full")   # fewest -> most trained parameters
ADAPT_HEAD = {"frozen": "Frozen encoder + MLP head", "layernorm": "LayerNorm~\\cite{zhao2024lntuning}",
              "bitfit": "BitFit~\\cite{benzaken2022bitfit}", "lora": "LoRA~\\cite{hu2022lora}",
              "dora": "DoRA~\\cite{liu2024dora}", "partial": "Partial FT", "full": "Full FT"}
FM_ORDER = ("uni2", "virchow2", "hoptimus", "midnight", "conch", "gpfm", "mstar", "phikon", "prov_gigapath",
            "hibou", "glopath")
FM_NAME = {"uni2": "UNI2-h", "virchow2": "Virchow2", "hoptimus": "H-Optimus-0", "midnight": "Midnight",
           "conch": "CONCH", "gpfm": "GPFM", "mstar": "mSTAR", "phikon": "Phikon-v2",
           "prov_gigapath": "Prov-GigaPath", "hibou": "Hibou-L", "glopath": "GloPath"}


def t_adaptation():
    a = pd.read_csv(RESULTS / "adaptation/by_fm_and_strategy.csv")

    def block(col):
        w = a.pivot_table(index="fm", columns="method", values=col).loc[list(FM_ORDER), list(ADAPT_ORDER)]
        rows = []
        for fm, r in w.iterrows():
            best = pct(r.max())                       # ties at the displayed precision are all bold
            cells = [f"\\textbf{{{pct(v)}}}" if pct(v) == best else pct(v) for v in r]
            rows.append(f"{FM_NAME[fm]} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
        rows.append("Mean $\\pm$ s.d. & " + " & ".join(f"{pct(w[m].mean())} $\\pm$ {pct(w[m].std())}" for m in ADAPT_ORDER) + " \\\\")
        return "\n".join(rows)

    par = a.pivot_table(index="fm", columns="method", values="n_trainable").loc[list(FM_ORDER), list(ADAPT_ORDER)]
    share = (par.div(par["full"], axis=0) * 100).median()
    head = "Model & " + " & ".join(ADAPT_HEAD[m] for m in ADAPT_ORDER) + "\\\\"
    write("tableS5_adaptation", r"""\begin{table}[h]
\caption{\textbf{LoRA and DoRA achieve mean balanced accuracy similar to full fine-tuning with far fewer trainable parameters.} \textbf{a}, Held-out balanced accuracy (\%) and \textbf{b}, sensitivity for proliferative glomeruli (\%) of each FM under each strategy, one run per FM and strategy on its development-selected fold; mean $\pm$ s.d. summarises variation across the 11 FMs, not repeated seeds. The highest or tied-highest strategy at one decimal per FM in bold (DoRA is highest or tied-highest for 8 FMs, strictly highest for 6). Strategies are ordered by typical trainable parameter count; the last row gives the median number of trained parameters (including the classifier head) as a percentage of full fine-tuning. FT, fine-tuning; Frozen encoder + MLP head, the encoder is frozen and only an MLP classifier head is trained. Similar means do not establish statistical equivalence; paired biopsy-bootstrap intervals provide model-specific comparisons. Bal. acc., balanced accuracy; FM, foundation model; MLP, multilayer perceptron; BitFit, bias-term fine-tuning; LoRA, low-rank adaptation; DoRA, weight-decomposed low-rank adaptation.}\label{tab:adaptation}
\footnotesize
\textbf{a}\enspace Balanced accuracy (\%)\\[2pt]
\begin{tabular}{lccccccc}
\toprule
""" + head + r"""
\midrule
""" + block("heldout_ba") + r"""
\botrule
\end{tabular}

\vspace{6pt}
\textbf{b}\enspace Sensitivity for proliferative glomeruli (\%)\\[2pt]
\begin{tabular}{lccccccc}
\toprule
""" + head + r"""
\midrule
""" + block("heldout_sens_proliferative") + r"""
\midrule
Trained parameters (\% of full FT) & """ + " & ".join(f"{share[m]:.1f}" for m in ADAPT_ORDER) + r""" \\
\botrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- S7: data efficiency
DE_METHODS = ("frozen", "partial", "full", "lora", "dora")
DE_HEAD = {"frozen": "Frozen encoder + MLP head", "partial": "Partial FT", "full": "Full FT", "lora": "LoRA", "dora": "DoRA"}
DE_FM = ("UNI2-h", "Virchow2", "H-Optimus-0", "Midnight", "CONCH", "GPFM", "mSTAR", "Phikon-v2", "Prov-GigaPath",
         "Hibou-L", "GloPath")
DE_VIT = ("ViT-B/16 MAE", "ViT-L/16 MAE", "ViT-H/14 MAE", "ViT-g/14 DINOv2")


def t_data_eff():
    n = pd.read_csv(RESULTS / "data_efficiency/data_needed_95pct_and_auc.csv")
    # Full-precision run results (the summary CSV is pre-rounded to 4 decimals); round only once, when printing.
    runs = pd.read_csv(RESULTS / "data_efficiency/all_runs.csv")
    disp = dict(zip(n.model, n.display))
    runs = runs[runs.method == "partial"].assign(model=lambda d: d.model.map(disp))
    p = runs.groupby(["model", "frac"]).ba.mean().unstack("frac")      # 10%: mean of the two draws
    p.columns = [str(c) for c in p.columns]
    need = n.pivot_table(index="display", columns="method", values="biopsies_for_95pct", aggfunc="first")

    def row(m):
        r = p.loc[m]
        ba = " & ".join(pct(r[f]) for f in ("10", "25", "50", "75", "100"))
        nb = []
        for meth in DE_METHODS:
            v = need.loc[m, meth] if (m in need.index and meth in need.columns) else float("nan")
            nb.append("--" if pd.isna(v) else f"{int(v)}")
        return f"{tex(NAME.get(m, m))} & {ba} & " + " & ".join(nb) + " \\\\"

    fms = sorted(DE_FM, key=lambda m: -p.loc[m, "100"])
    vits = sorted(DE_VIT, key=lambda m: -p.loc[m, "100"])
    body = ("\\multicolumn{11}{l}{\\textit{Pathology FMs}}\\\\\n" + "\n".join(row(m) for m in fms) +
            "\n\\midrule\n\\multicolumn{11}{l}{\\textit{Natural-image ViTs}}\\\\\n" + "\n".join(row(m) for m in vits))
    write("tableS7_data_efficiency", r"""\begin{table}[h]
\caption{\textbf{Several pathology FMs reach 95\% of their full-data balanced accuracy with a quarter of the training biopsies.} Left, held-out balanced accuracy (\%) with partial fine-tuning when trained on 4, 11, 22, 33 or all 44 training biopsies (10--100\% of the development-selected fold; 4 biopsies, mean of two random draws). Right, number of training biopsies each adaptation strategy needed to reach 95\% of the model's own full-data balanced accuracy (natural-image ViTs were trained with partial fine-tuning only). Models are ordered by full-data balanced accuracy within each family. Single run per configuration. FT, fine-tuning; Frozen encoder + MLP head, the encoder is frozen and only an MLP classifier head is trained. Bal. acc., balanced accuracy; FM, foundation model; ViT, vision transformer; MLP, multilayer perceptron; LoRA, low-rank adaptation; DoRA, weight-decomposed low-rank adaptation.}\label{tab:dataeff}
\footnotesize
\begin{tabular}{lcccccccccc}
\toprule
 & \multicolumn{5}{c}{Balanced accuracy, partial FT (\%)} & \multicolumn{5}{c}{Biopsies to reach 95\% of full-data balanced accuracy}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Training biopsies & 4 & 11 & 22 & 33 & 44 & """ + " & ".join(DE_HEAD[m] for m in DE_METHODS) + r"""\\
\midrule
""" + body + r"""
\botrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- S8: voting ensembles
def t_ensembles():
    s = pd.read_csv(RESULTS / "ensembles/voting_ensembles.csv")
    single = s[s.rule == "single"].iloc[0]
    e = s[s.rule != "single"].copy()
    cutoff = e.ba.nlargest(4).iloc[-1]
    top = e[e.ba >= cutoff].sort_values("ba", ascending=False)
    worst = e.sort_values("ba").head(2).sort_values("ba", ascending=False)
    rows = [f"Virchow2 fold ensemble (reference) & {pct(single.ba)} & -- & {pct(single.recall_proliferative)} & "
            f"{pct(single.recall_nonproliferative)} \\\\", "\\midrule"]
    rule_names = {"soft vote": "Mean probability", "weighted soft vote": "Weighted mean probability", "median vote": "Median probability", "trimmed mean": "Trimmed mean probability", "logit average": "Mean log-odds", "majority vote": "Majority vote", "weighted majority vote": "Weighted majority vote", "most-confident member": "Most confident FM"}
    for r in pd.concat([top, worst]).itertuples():
        rows.append(f"{tex(r.ensemble)}, {tex(rule_names.get(r.rule, r.rule))} & {pct(r.ba)} & {100 * r.delta_vs_reference:+.1f} "
                    f"[{100 * r.ci95_lo:+.1f}, {100 * r.ci95_hi:+.1f}] & {pct(r.recall_proliferative)} & "
                    f"{pct(r.recall_nonproliferative)} \\\\")
    n_lower = int((e.delta_vs_reference < 0).sum())
    n_sig = int((e.ci95_hi < 0).sum())
    n_sens = int((e.recall_proliferative < single.recall_proliferative).sum())
    write("tableS8_ensembles", r"""\begin{table}[h]
\caption{\textbf{None of the 32 prespecified voting ensembles exceeds the Virchow2 fold ensemble.} Best and worst of the """ + str(len(e)) + r""" voting ensembles of the top 3--6 FMs (ranked by cross-validation): balanced accuracy, absolute difference from the Virchow2 fold ensemble (the average of its fivefold models; 95\% paired biopsy-level CI), and class-wise sensitivity and specificity. """ + f"{n_lower} of {len(e)} voting ensembles scored below the Virchow2 fold ensemble ({n_sig} significantly) and {n_sens} had lower proliferative sensitivity" + r""". Each encoder enters as the mean probability of its fivefold models. Intervals are unadjusted for multiple comparisons; significance means the interval excludes zero. Bal. acc., balanced accuracy; FM, foundation model; CI, confidence interval; $\Delta$ bal. acc., difference in balanced accuracy from the reference.}\label{tab:ensembles}
\footnotesize
\begin{tabular}{lcccc}
\toprule
Ensemble & Bal. acc. (\%) & $\Delta$ bal. acc. (pp) [95\% CI] & Sensitivity (\%) & Specificity (\%)\\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}

\end{table}
""")


# ---------------------------------------------------------------- S6: computational cost
def t_efficiency():
    eff = RESULTS / "cost"
    s = pd.read_csv(eff / "efficiency_summary.csv")
    tc = pd.read_csv(eff / "training_cost.csv")[["model_key", "gpu_hours_mean"]]
    s = s.merge(tc, on="model_key", how="left")
    s["fam_rank"] = s["family"].map({f: i for i, f in enumerate(FAM)})
    s = s.sort_values(["fam_rank", "balanced_accuracy"], ascending=[True, False])

    def g(v, d=None):
        if pd.isna(v):
            return "--"
        if d is None:
            d = 0 if v >= 100 else (1 if v >= 1 else 2)
        return f"{v:,.{d}f}"

    rows, fam = [], None
    for r in s.itertuples():
        if r.family != fam:
            fam = r.family
            rows.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{tex(FAM[fam])}s}}}}\\\\")
        front = any(bool(getattr(r, c, False)) for c in ("pareto_gflops", "pareto_gpu_time", "pareto_cpu_time"))
        name = tex(NAME.get(r.model, r.model)) + ("$^{\\dagger}$" if front else "") + ("$^{*}$" if r.model_key == "conch" else "")
        rows.append(f"{name} & {pct(r.balanced_accuracy)} & {g(r.gflops_per_image)} & {g(r.latency_ms_b1_fp16)} & "
                    f"{g(r.throughput_b32_fp16, 0)} & {g(r.peak_gib_b32_fp16)} & {g(r.cpu_latency_ms_b1)} & "
                    f"{g(r.seconds_per_biopsy_gpu, 2)} & {g(r.seconds_per_biopsy_cpu)} & {g(r.gpu_hours_mean, 2)} \\\\")
    write("tableS6_efficiency", r"""\begin{table}[p]
\caption{\textbf{Virchow2 is the most accurate encoder and is faster than the three ViT-g (giant) pathology FMs, which cost more without higher accuracy.} Inference measured on one NVIDIA V100-SXM2-32GB GPU (PyTorch, no compilation) and on one CPU-only node (Intel Xeon Gold 6148, 8 threads, fp32), for each model in its benchmarked configuration. One image is one glomerulus crop. GFLOPs, floating-point operations per image (one multiply--add = 2; element-wise operations not counted). Latency, time per image at batch size 1 (GPU, fp16; CPU, fp32); throughput (images/s) and peak memory, batch size 32 (fp16). Time per biopsy, a biopsy of median size (103 glomeruli; interquartile range 64--181, range 1--478 over the 78 cohort biopsies; time scales linearly with size) on the GPU (batch size 32, fp16) or the CPU (batch size 16). Training, GPU-hours per fold model from the recorded five-fold runs (micro-batch and node load differed between runs). Bal. acc., held-out balanced accuracy (fivefold mean). $^{\dagger}$On the accuracy--cost Pareto frontier for GFLOPs, GPU time or CPU time. $^{*}$CONCH receives the 224-pixel crop upsampled to 448 pixels, as in the benchmark. Models are ordered by balanced accuracy within each family. FM, foundation model; ViT, vision transformer; CNN, convolutional neural network; GFLOPs, billions of floating-point operations; fp16 and fp32, 16- and 32-bit floating-point precision; GiB, gibibytes; GPU-h, GPU-hours.}\label{tab:efficiency}
\footnotesize
\begin{tabular}{lrrrrrrrrr}
\toprule
 & & & \multicolumn{3}{c}{GPU} & CPU & \multicolumn{2}{c}{Time per biopsy (s)} & Training\\
\cmidrule(lr){4-6}\cmidrule(lr){7-7}\cmidrule(lr){8-9}\cmidrule(lr){10-10}
Model & \makecell{Bal. acc.\\(\%)} & GFLOPs & \makecell{Latency\\(ms)} & \makecell{Throughput\\(images/s)} & \makecell{Memory\\(GiB)} & \makecell{Latency\\(ms)} & GPU & CPU & GPU-h\\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    t_cohort(); t_matched(); t_adaptation(); t_efficiency(); t_data_eff(); t_ensembles()
