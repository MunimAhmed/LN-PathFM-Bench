"""Five-fold mean ROC and precision-recall curves of the 23 encoders on the held-out biopsies.

ROC: each fold model's curve is interpolated at 1,001 common false-positive rates and the five are averaged
(vertical averaging), so the area under the mean curve equals the five-fold mean AUROC.
PR: each fold model's curve is taken as the step function that defines average precision (the precision of the
first operating point that reaches each recall), read at 2,000 common recalls in (0, 1] and averaged; the mean of
the averaged curve equals the five-fold mean PR-AUC. Both identities are checked before writing.

Inputs: the five-fold test predictions of the 16 transformers (runs/benchmark/predictions/fivefold/) and the test
logits saved by src/train.py for the 7 CNN baselines (metrics/default_config_<cnn>_grouped/).

    python -m benchmark.curves [--out results/benchmark] [--metrics metrics]
writes roc_curves.csv (model, family, fpr, tpr) and pr_curves.csv (model, family, recall, precision).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from core.paths import METRICS_ROOT, RESULTS_ROOT

GRID = np.linspace(0, 1, 1001)
RGRID = np.linspace(0, 1, 2001)[1:]      # recalls (0, 1]; uniform step, so the mean of a curve is its area
N_FOLDS = 5

FM, VIT, CNN = "Pathology FM", "Natural-image ViT", "ImageNet CNN"
ENCODERS = {
    "uni2": ("UNI2-h", FM), "virchow2": ("Virchow2", FM), "hoptimus": ("H-Optimus-0", FM),
    "midnight": ("Midnight", FM), "conch": ("CONCH", FM), "gpfm": ("GPFM", FM), "mstar": ("mSTAR", FM),
    "phikon": ("Phikon-v2", FM), "prov_gigapath": ("Prov-GigaPath", FM), "hibou": ("Hibou-L", FM),
    "glopath": ("GloPath", FM),
    "vit_base_mae": ("ViT-B/16 (MAE)", VIT), "vit_large_baseline": ("ViT-L/16 (MAE)", VIT),
    "vit_huge_mae": ("ViT-H/14 (MAE)", VIT), "vit_giant_baseline": ("ViT-g/14 (DINOv2)", VIT),
    "vit_tiny_augreg": ("ViT-Ti/16 (supervised)", VIT),
    "efficientnet_b5": ("EfficientNet-B5", CNN), "efficientnet_b0": ("EfficientNet-B0", CNN),
    "mobilenetv3_small_100": ("MobileNetV3-Small", CNN), "resnet18": ("ResNet-18", CNN),
    "resnet101": ("ResNet-101", CNN), "resnet152": ("ResNet-152", CNN), "densenet201": ("DenseNet-201", CNN),
}


def fold_predictions(key: str, depths: dict, metrics_root: Path):
    """[(y_true, p_proliferative)] for the five fold models of one encoder."""
    out = []
    for k in range(1, N_FOLDS + 1):
        if ENCODERS[key][1] == CNN:
            run = f"default_config_{key}_grouped"
            path = metrics_root / run / f"default_config_training_dict_{key}_grouped_fold{k}.json"
            t = json.loads(path.read_text())["all_testing_dict"]
            lg = np.asarray(t["all_logits"][0], float)
            e = np.exp(lg - lg.max(1, keepdims=True))
            out.append((np.asarray(t["all_labels"], int), e[:, 1] / e.sum(1)))
        else:
            from benchmark.fivefold import paths
            d = pd.read_csv(paths(key, int(depths[key]), k)[1])
            out.append((d.y_true.to_numpy(), d.prob.to_numpy()))
    return out


def mean_curves(folds):
    tprs, aucs, precs, aps = [], [], [], []
    for y, p in folds:
        fpr, tpr, _ = roc_curve(y, p)
        tprs.append(np.interp(GRID, fpr, tpr))
        aucs.append(roc_auc_score(y, p))
        prec, rec, _ = precision_recall_curve(y, p)
        rec, prec = rec[::-1], prec[::-1]                                  # ascending recall
        precs.append(prec[np.searchsorted(rec, RGRID, side="left")])       # the step function of average precision
        aps.append(average_precision_score(y, p))
    mean_tpr = np.mean(tprs, 0)
    mean_tpr[0] = 0.0
    return mean_tpr, float(np.mean(aucs)), np.mean(precs, 0), float(np.mean(aps))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RESULTS_ROOT / "benchmark")
    ap.add_argument("--metrics", type=Path, default=METRICS_ROOT, help="src/train.py metrics folder (CNNs)")
    a = ap.parse_args()
    from benchmark.fivefold import DEPTH_PATH
    depths = json.loads(DEPTH_PATH.read_text())["depths"]

    roc, pr, dev_roc, dev_pr = [], [], 0.0, 0.0
    for key, (name, family) in sorted(ENCODERS.items(), key=lambda kv: kv[1][0]):
        tpr, auroc, prec, auprc = mean_curves(fold_predictions(key, depths, a.metrics))
        dev_roc = max(dev_roc, abs(np.trapezoid(tpr, GRID) - auroc))
        dev_pr = max(dev_pr, abs(prec.mean() - auprc))
        roc.append(pd.DataFrame({"model": name, "family": family, "fpr": GRID, "tpr": tpr}))
        pr.append(pd.DataFrame({"model": name, "family": family, "recall": RGRID, "precision": prec}))
    print(f"{len(roc)} encoders; area under mean curve vs five-fold mean: ROC max dev {dev_roc:.1e}, "
          f"PR max dev {dev_pr:.1e}")
    assert dev_roc < 5e-4 and dev_pr < 5e-4, (dev_roc, dev_pr)

    a.out.mkdir(parents=True, exist_ok=True)
    pd.concat(roc).to_csv(a.out / "roc_curves.csv", index=False)
    pd.concat(pr).to_csv(a.out / "pr_curves.csv", index=False)
    print("wrote", a.out / "roc_curves.csv", "and", a.out / "pr_curves.csv")


if __name__ == "__main__":
    main()
