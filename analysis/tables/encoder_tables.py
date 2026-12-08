"""Table 1 and Supplementary Tables S2 and S3: the 23 encoders, their pretraining data and held-out performance.

  table1.tex               Table 1: pretraining data, image types, backbone-matched reference and 10 metrics
  tableS2_encoders.tex     backbone, parameters, the Table 1 descriptors and the reported pretraining scale
  tableS3_benchmark.tex    parameters, encoder blocks fine-tuned and five metrics

Rows are grouped by family and ranked by balanced accuracy within each family. Metrics are means of the five fold
models on the held-out test set (results/benchmark/per_fold_metrics.csv); balanced accuracy is mean +- s.d. Encoder
descriptions were checked against the original papers and model cards (DESC, condensed in SHORT).

    python tables/encoder_tables.py
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("LNPFM_RESULTS", ROOT / "results"))
OUT = Path(os.environ.get("LNPFM_OUTPUT", ROOT / "output")) / "tables"
OUT.mkdir(parents=True, exist_ok=True)
pf = pd.read_csv(RESULTS / "benchmark/per_fold_metrics.csv")
ov = pd.read_csv(RESULTS / "benchmark/encoder_overview.csv").set_index("model")
assert pf.groupby("model").size().eq(5).all() and pf.model.nunique() == 23

NAME = {"ViT-g/14 DINOv2": "ViT-g/14 (DINOv2)", "ViT-H/14 MAE": "ViT-H/14 (MAE)", "ViT-L/16 MAE": "ViT-L/16 (MAE)",
        "ViT-B/16 MAE": "ViT-B/16 (MAE)", "ViT-Ti/16 supervised": "ViT-Ti/16 (supervised)"}
FAMILIES = [("Pathology foundation model", "Pathology foundation models"),
            ("Natural-image ViT", "Natural-image vision transformers"),
            ("ImageNet CNN", "ImageNet-pretrained convolutional neural networks")]
# BibTeX keys of the encoder papers (references.bib of the manuscript)
CITE = {
    "UNI2-h": "chen2024uni", "Virchow2": "zimmermann2024virchow2", "H-Optimus-0": "saillard2024hoptimus",
    "Midnight": "karasikov2025midnight", "CONCH": "lu2024conch", "GPFM": "ma2025gpfm", "mSTAR": "xu2025mstar",
    "Phikon-v2": "filiot2024phikonv2", "Prov-GigaPath": "xu2024gigapath", "Hibou-L": "nechaev2024hibou",
    "GloPath": "he2026glopath", "ViT-Ti/16 (supervised)": "steiner2022augreg", "ViT-B/16 (MAE)": "he2022mae",
    "ViT-L/16 (MAE)": "he2022mae", "ViT-H/14 (MAE)": "he2022mae", "ViT-g/14 (DINOv2)": "oquab2024dinov2",
    "MobileNetV3-Small": "howard2019mobilenetv3", "EfficientNet-B0": "tan2019efficientnet", "ResNet-18": "he2016resnet",
    "DenseNet-201": "huang2017densenet", "EfficientNet-B5": "tan2019efficientnet", "ResNet-101": "he2016resnet",
    "ResNet-152": "he2016resnet",
}

# Encoder descriptions: (backbone, pretraining method, pretraining data, image types, reported scale, matched reference),
# checked against the original papers, model cards and the checkpoints we load (e.g. EfficientNet-B5 is timm
# efficientnet_b5.sw_in12k_ft_in1k). Table 1 shows the data, image types and matched reference; the other fields are
# used in Supplementary Table S2. Footnote letters follow the row order; their text is in NOTES1 and NOTES_S2.
DESC = {
    "UNI2-h": ("ViT-H/14", "DINOv2", "Mass General Brigham (institutional)", "H\\&E, IHC", ">300,000 slides; >200M tiles", "ViT-H/14 (MAE)"),
    "Virchow2": ("ViT-H/14", "DINOv2 (modified)", "MSKCC (85\\%) and external consultations", "H\\&E, IHC", "3.1M slides; 225,401 patients", "ViT-H/14 (MAE)"),
    "H-Optimus-0": ("ViT-g/14", "DINOv2-style", "Proprietary (institutions not disclosed)", "H\\&E", ">500,000 slides", "ViT-g/14 (DINOv2)"),
    "Midnight": ("ViT-g/14", "DINOv2 (from DINOv2-g)", "TCGA (Midnight-12k checkpoint)", "H\\&E (FFPE)", "$\\sim$12,000 slides", "ViT-g/14 (DINOv2)"),
    "CONCH": ("ViT-B/16", "iBOT, then CoCa", "In-house slides; PubMed Central and educational captions", "H\\&E, IHC, special stains; captions", "16M tiles; 1.17M image--caption pairs", "ViT-B/16 (MAE)"),
    "GPFM": ("ViT-L/14", "Knowledge distillation", "33 public datasets (TCGA, GTEx, CPTAC, others)\\textsuperscript{b}", "H\\&E", "72,280 slides; 190.2M tiles", "ViT-L/16 (MAE)"),
    "mSTAR": ("ViT-L/16", "Multimodal (from UNI)", "TCGA (32 cancer types)", "H\\&E (FFPE)\\textsuperscript{a}", "11,765 slides; 26,169 modality pairs", "ViT-L/16 (MAE)"),
    "Phikon-v2": ("ViT-L/16", "DINOv2", "PANCAN-XL: 132 public, 4 internal datasets\\textsuperscript{c}", "H\\&E (FFPE, frozen)", "58,359 slides; 456M tiles", "ViT-L/16 (MAE)"),
    "Prov-GigaPath": ("ViT-g/16", "DINOv2 (tile encoder)", "Providence Health, 28 cancer centers", "H\\&E, IHC", "171,189 slides; 1.38B tiles", "ViT-g/14 (DINOv2)"),
    "Hibou-L": ("ViT-L/14", "DINOv2", "Proprietary (HistAI); human and veterinary", "H\\&E, other stains, cytology", "1.14M slides; 1.2B tiles", "ViT-L/16 (MAE)"),
    "GloPath": ("ViT-B/16", "DINO (glomerulus-centric)", "Xijing Hospital renal biopsies (XJ-Light-2)", "H\\&E, PAS, MT, PASM", "14,049 slides; >1M glomeruli", "ViT-B/16 (MAE)"),
    "ViT-Ti/16 (supervised)": ("ViT-Ti/16", "Supervised (AugReg)", "ImageNet-21k, then ImageNet-1k", "Natural images", "$\\sim$14M, then 1.28M images", "--"),
    "ViT-B/16 (MAE)": ("ViT-B/16", "MAE", "ImageNet-1k", "Natural images", "1.28M images", "CONCH, GloPath"),
    "ViT-L/16 (MAE)": ("ViT-L/16", "MAE", "ImageNet-1k", "Natural images", "1.28M images", "GPFM, mSTAR, Phikon-v2, Hibou-L"),
    "ViT-H/14 (MAE)": ("ViT-H/14", "MAE", "ImageNet-1k", "Natural images", "1.28M images", "UNI2-h, Virchow2"),
    "ViT-g/14 (DINOv2)": ("ViT-g/14", "DINOv2", "LVD-142M", "Natural images", "142M images", "H-Optimus-0, Midnight, Prov-GigaPath"),
}
for cnn in ("MobileNetV3-Small", "EfficientNet-B0", "ResNet-18", "DenseNet-201", "ResNet-101", "ResNet-152"):
    DESC[cnn] = (cnn, "Supervised", "ImageNet-1k", "Natural images", "1.28M images", "--")
DESC["EfficientNet-B5"] = ("EfficientNet-B5", "Supervised", "ImageNet-12k subset, then ImageNet-1k", "Natural images", "11,821 classes, then 1.28M images", "--")
# Condensed descriptors shared by Table 1 and Supplementary Table S2: (pretraining data, image types,
# backbone-matched reference). Shortened from DESC without changing what is said; every ImageNet variant is "ImageNet".
# The natural-image ViTs are themselves the references, so their reference cell is a dash.
SHORT = {
    "Virchow2": ("MSKCC and consultations", "H\\&E, IHC", "ViT-H/14 (MAE)"),
    "UNI2-h": ("Mass General Brigham", "H\\&E, IHC", "ViT-H/14 (MAE)"),
    "H-Optimus-0": ("Proprietary (undisclosed)", "H\\&E", "ViT-g/14 (DINOv2)"),
    "Midnight": ("TCGA", "H\\&E", "ViT-g/14 (DINOv2)"),
    "Prov-GigaPath": ("Providence Health", "H\\&E, IHC", "ViT-g/14 (DINOv2)"),
    "mSTAR": ("TCGA", "H\\&E", "ViT-L/16 (MAE)"),
    "GPFM": ("33 public datasets", "H\\&E", "ViT-L/16 (MAE)"),
    "Hibou-L": ("Proprietary (HistAI)", "H\\&E, other stains, cytology", "ViT-L/16 (MAE)"),
    "Phikon-v2": ("PANCAN-XL", "H\\&E", "ViT-L/16 (MAE)"),
    "CONCH": ("In-house; image--caption pairs", "H\\&E, IHC, special stains", "ViT-B/16 (MAE)"),
    "GloPath": ("Xijing renal biopsies", "H\\&E, PAS, MT, PASM", "ViT-B/16 (MAE)"),
    "ViT-g/14 (DINOv2)": ("LVD-142M", "Natural", "--"),
}
for nat in ("ViT-H/14 (MAE)", "ViT-L/16 (MAE)", "ViT-B/16 (MAE)", "ViT-Ti/16 (supervised)", "EfficientNet-B5",
            "MobileNetV3-Small", "EfficientNet-B0", "ResNet-18", "DenseNet-201", "ResNet-101", "ResNet-152"):
    SHORT[nat] = ("ImageNet", "Natural", "--")
FIELD = {"data": 0, "img": 1, "ref": 2, "scale": 3}


def cell(name, field, marks):
    """Descriptor cell with its footnote letter; scale comes from DESC for the foundation models, a dash otherwise."""
    txt = DESC[name][4] if field == "scale" else SHORT[name][FIELD[field]]
    if field == "scale" and SHORT[name][1] == "Natural":
        txt = "--"
    return txt + ("\\textsuperscript{%s}" % marks[(name, field)] if (name, field) in marks else "")


MSTAR = ("The mSTAR image encoder was initialized from UNI and trained on TCGA H\\&E images only; its multimodal data "
         "(reports, RNA) trained only the slide-level teacher.")
PHIKON = "132 public and 4 internal datasets in the paper; the model card lists public data only."
MARKS1 = {("mSTAR", "data"): "a", ("Phikon-v2", "data"): "b"}
NOTES1 = "\\textsuperscript{a}%s \\textsuperscript{b}%s" % (MSTAR, PHIKON)
MARKS_S2 = {("UNI2-h", "scale"): "a", ("mSTAR", "data"): "b", ("GPFM", "data"): "c", ("Hibou-L", "scale"): "d",
            ("GloPath", "scale"): "e", ("Phikon-v2", "data"): "f"}
NOTES_S2 = ("\\textsuperscript{a}The UNI2-h model card (\\url{https://huggingface.co/MahmoodLab/UNI2-h}, accessed November 27, 2026) reports both $>$350,000 (model description) and $>$300,000 slides "
            "(training details). \\textsuperscript{b}%s The published study collected 11,765 diagnostic slides; "
            "26,169 slide--report, slide--RNA and report--RNA pairs remained after quality control. \\textsuperscript{c}The GPFM "
            "paper also reports 47 datasets and about 86,000 slides in its abstract. \\textsuperscript{d}Sum of the reported "
            "H\\&E (936,441), other-stain (202,464) and cytology (2,676) slides; Hibou-L was trained on about one-sixth of "
            "this dataset. \\textsuperscript{e}Size of the published GloPath cohort; the composition of the public "
            "preliminary checkpoint is not reported. \\textsuperscript{f}%s" % (MSTAR, PHIKON))

# Core metrics: (column, header, unit scale, decimals, higher is better). Each header
# is one line with its arrow; the unit of the percentage metrics sits in a spanner above them.
METRICS = [("ba", "Bal. acc.", 100, 1, True), ("acc", "Acc.", 100, 1, True),
           ("sens", "Sens.", 100, 1, True), ("spec", "Spec.", 100, 1, True),
           ("prec_1", "Prec.", 100, 1, True), ("f1_macro", "F1", 100, 1, True),
           ("auroc", "AUROC", 1, 3, True), ("auprc", "PR-AUC", 1, 3, True), ("mcc", "MCC", 1, 3, True),
           ("ece", "ECE", 1, 3, False)]
MET = {m[0]: m for m in METRICS}
g = pf.groupby("model")
mean, ba_sd = g[[m for m, *_ in METRICS]].mean(), g["ba"].std(ddof=1)
for col, ocol in (("ba", "ba_mean"), ("auroc", "auroc_mean"), ("ece", "ece_mean")):   # consistent with the overview table
    assert (mean[col] - ov.loc[mean.index, ocol]).abs().max() < 1e-12
best = {m: (mean[m].round(d + (2 if s == 100 else 0)).max() if hi else mean[m].round(d).min()) for m, _, s, d, hi in METRICS}


def fmt(model, m):
    _, _, s, d, hi = MET[m]
    v = mean.loc[model, m]
    txt = f"{s * v:.{d}f}"
    if m == "ba":
        txt += f"\\,$\\pm$\\,{100 * ba_sd[model]:.1f}"
    rounded = round(v, d + (2 if s == 100 else 0))
    return f"\\textbf{{{txt}}}" if rounded == best[m] else txt


def mhead(m):
    _, h, _, _, hi = MET[m]
    return "%s~%s" % (h, "$\\uparrow$" if hi else "$\\downarrow$")


def label(model):
    return NAME.get(model, model)


def body(ncol, row):
    """Rows grouped by family (header rows), ranked by balanced accuracy within each family, as in Table 1."""
    rows = []
    for fam, head in FAMILIES:
        members = ov[ov.family == fam].sort_values("ba_mean", ascending=False)
        rows.append("\\multicolumn{%d}{@{}l}{\\textbf{%s (n = %d)}}\\\\" % (ncol, head, len(members)))
        rows += [" & ".join(row(model, label(model), r, fam)) + " \\\\" for model, r in members.iterrows()]
        rows.append("\\midrule")
    rows[-1] = "\\bottomrule"
    assert sum(r.endswith(" \\\\") for r in rows) == 23
    return "\n".join(rows)


def cite(name):
    return "~\\cite{%s}" % CITE[name] if name in CITE else ""


def params(r):
    return f"{r.parameters_m:,.0f}" if r.parameters_m >= 10 else f"{r.parameters_m:.1f}"


ABBR_ALL = {
    "Acc.": "accuracy", "AUROC": "area under the receiver operating characteristic curve", "Bal. acc.": "balanced accuracy",
    "ECE": "expected calibration error", "F1": "macro-averaged F1 score", "H\\&E": "hematoxylin and eosin",
    "IHC": "immunohistochemistry", "MAE": "masked autoencoder", "MCC": "Matthews correlation coefficient",
    "MSKCC": "Memorial Sloan Kettering Cancer Center", "MT": "Masson's trichrome", "PAS": "periodic acid--Schiff",
    "PASM": "periodic acid--silver methenamine", "PR-AUC": "area under the precision--recall curve", "Prec.": "precision",
    "Sens.": "sensitivity", "Spec.": "specificity", "TCGA": "The Cancer Genome Atlas", "ViT": "vision transformer"}


def abbr(*keys):
    return "; ".join("%s, %s" % (k, ABBR_ALL[k]) for k in sorted(keys, key=str.lower)) + "."


NOTE = "\\par\\vspace{3pt}{\\scriptsize\\raggedright\\noindent %s\\par}"
NCOLTYPE = "\\newcolumntype{N}[1]{>{\\raggedright\\arraybackslash\\hyphenpenalty=10000\\exhyphenpenalty=10000}p{#1}}% wrap descriptors at spaces only\n"
EVAL = ("Values are means of the fivefold models of each encoder on the held-out test set (threshold 0.5); "
        "balanced accuracy is mean $\\pm$ s.d. across the fivefold models. "
        "Models are grouped by family and ordered by balanced accuracy.")
KEY = "$\\uparrow$, higher is better; $\\downarrow$, lower is better; bold, best value."
REF = "Backbone-matched reference: the natural-image ViT of the same backbone size."
DESC_HDR = ["\\makecell[lb]{Pretraining\\\\data}", "\\makecell[lb]{Image\\\\types}", "\\makecell[lb]{Backbone-\\\\matched\\\\reference}"]

# ---- Table 1 (main): pretraining data, image types, matched reference and the 10 core metrics
T1 = [m[0] for m in METRICS]
tex = r"""%% Generated by tables/encoder_tables.py; do not edit.
\begin{table}[!htbp]
\caption{\textbf{Held-out test performance of the 23 encoders in classifying proliferative versus non-proliferative glomeruli in lupus nephritis.}}\label{tab:main}
\scriptsize
\setlength{\tabcolsep}{1.6pt}
""" + NCOLTYPE + r"""\renewcommand{\arraystretch}{1.05}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}l N{18mm} N{13mm} N{13mm} *{10}{c}@{}}
\toprule
& & & \textbf{Backbone-} & \multicolumn{10}{c}{\textbf{Held-out test performance}} \\[-1pt]
\cmidrule(lr){5-14}
""" + " & ".join("\\textbf{%s}" % h for h in ["Model", DESC_HDR[0], DESC_HDR[1], "\\makecell[lb]{matched\\\\reference}"]
                 + [mhead(m) for m in T1]) + r""" \\
\midrule
""" + body(4 + len(T1), lambda model, name, r, fam: [name + cite(name)] + [cell(name, f, MARKS1) for f in ("data", "img", "ref")]
           + [fmt(model, m) for m in T1]) + r"""
\end{tabular}
\end{adjustbox}
""" + NOTE % ('Values are means of the fivefold models of each encoder on the held-out test set; balanced accuracy is '
              'mean $\\pm$ SD across the fivefold models. A probability threshold of 0.5 was used for threshold-based '
              'metrics. Encoders are grouped by family and ordered by balanced accuracy. Balanced accuracy, accuracy, '
              'sensitivity, specificity, precision and F1 are percentages; AUROC, PR-AUC and ECE range from 0 to 1, and '
              'MCC from $-$1 to 1. Sensitivity, precision and PR-AUC refer to proliferative glomeruli, and specificity '
              'to non-proliferative glomeruli. $\\uparrow$, higher is better; $\\downarrow$, lower is better; bold, best '
              'value. Backbone-matched reference, the natural-image ViT of the same backbone family and size class. '
              'Pretraining data and image types are as reported by the developers; parameters and pretraining scale are '
              'in Supplementary Table~S2. ' + NOTES1 + " "
              + abbr("Acc.", "AUROC", "Bal. acc.", "ECE", "F1", "H\\&E", "IHC", "MAE", "MCC", "MSKCC", "MT", "PAS", "PASM",
                     "PR-AUC", "Prec.", "Sens.", "Spec.", "TCGA", "ViT")) + r"""
\end{table}
"""
(OUT / "table1.tex").write_text(tex)

# ---- Supplementary Table S2: backbone, parameters, the Table 1 descriptor columns and the reported pretraining scale
tex = r"""%% Generated by tables/encoder_tables.py; do not edit.
\begin{table*}[!htbp]
\caption{\textbf{The 23 pretrained encoders and their reported pretraining data.}}\label{tab:models}
\scriptsize
\setlength{\tabcolsep}{3pt}
""" + NCOLTYPE + r"""\renewcommand{\arraystretch}{1.05}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}l l r N{27mm} N{19mm} N{30mm} N{17mm}@{}}
\toprule
Model & Backbone & \makecell[rb]{Parameters\\(M)} & """ + " & ".join(DESC_HDR[:2]) + r""" & \makecell[lb]{Reported\\pretraining scale} & """ + DESC_HDR[2] + r""" \\
\midrule
""" + body(7, lambda model, name, r, fam: [name + cite(name), DESC[name][0], params(r)]
           + [cell(name, f, MARKS_S2) for f in ("data", "img", "scale", "ref")]) + r"""
\end{tabular}
\end{adjustbox}
""" + NOTE % ("Models are grouped and ordered as in Table~1. " + REF + " Pretraining data, image types and scale are as "
              "reported by the developers and use different units (slides, tiles or image--text pairs), so they are not "
              "directly comparable. Model labels give the ViT size and patch size, followed by the pretraining method in "
              "parentheses. Parameters: encoder only for the transformers; for the convolutional networks, as published. "
              + NOTES_S2 + " " + abbr("H\\&E", "IHC", "MAE", "MSKCC", "MT", "PAS", "PASM", "TCGA", "ViT")
              [:-1] + "; M, million.") + r"""
\end{table*}
"""
(OUT / "tableS2_encoders.tex").write_text(tex)

# ---- Supplementary Table S3: parameters, encoder blocks fine-tuned and five metrics, formatted like Table 1
T3 = ["ba", "sens", "spec", "auroc", "ece"]
tex = r"""%% Generated by tables/encoder_tables.py; do not edit.
\begin{table*}[!htbp]
\caption{\textbf{Encoder size, fine-tuning depth and held-out performance of the 23 encoders.}}\label{tab:benchmark}
\footnotesize
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.05}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}l r c c c c c c@{}}
\toprule
& Parameters & Encoder blocks & \multicolumn{3}{c}{Percentage (\%)} & & \\
\cmidrule(lr){4-6}
Model & (M) & fine-tuned & """ + " & ".join(mhead(m) for m in T3) + r""" \\
\midrule
""" + body(8, lambda model, name, r, fam: [name, params(r),
                                          "All" if fam == "ImageNet CNN" else "%d of %d" % (r.finetuned_blocks, r.total_blocks)]
           + [fmt(model, m) for m in T3]) + r"""
\end{tabular}
\end{adjustbox}
""" + NOTE % (EVAL + " Encoder blocks fine-tuned: the last $k$ of the encoder's transformer blocks were updated (depth "
              "selected by cross-validation); ImageNet convolutional networks were fully fine-tuned. AUROC and ECE "
              "are on a 0--1 scale. Sensitivity refers to "
              "proliferative glomeruli, specificity to non-proliferative glomeruli. " + KEY + " "
              + abbr("AUROC", "Bal. acc.", "ECE", "MAE", "Sens.", "Spec.", "ViT")[:-1] + "; M, million.") + r"""
\end{table*}
"""
(OUT / "tableS3_benchmark.tex").write_text(tex)
print("wrote", OUT / "table1.tex", "tableS2_encoders.tex", "tableS3_benchmark.tex")
