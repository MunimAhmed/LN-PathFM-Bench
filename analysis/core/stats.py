"""Held-out metrics and the statistics shared by the summary steps.

metrics_from_p   every threshold-0.5 metric of one set of predictions (y, P(proliferative))
ece_score        15-bin expected calibration error
bootstrap_indices / holm / BOOT_SEED / N_BOOT
                 biopsy-level bootstrap (2,000 resamples of the held-out biopsies) and Holm correction
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

THR = 0.5
N_BOOT = 2000
BOOT_SEED = 20260928


def softmax_p1(logits) -> np.ndarray:
    """P(class 1) from (N, 2) logits; a leading axis of length 1 is dropped."""
    L = np.asarray(logits, dtype=float)
    if L.ndim == 3:
        L = L[0]
    e = np.exp(L - L.max(1, keepdims=True))
    return e[:, 1] / e.sum(1)


def ece_score(y, p, n_bins=15):
    """(ECE, per-bin accuracy, per-bin confidence, per-bin count); the last bin is closed."""
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    n = len(y)
    bin_acc, bin_conf, bin_n = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & ((p < hi) if i < n_bins - 1 else (p <= hi))
        if m.sum() == 0:
            bin_acc.append(np.nan)
            bin_conf.append(np.nan)
            bin_n.append(0)
            continue
        acc = float(y[m].mean())
        conf = float(p[m].mean())
        total += (m.sum() / n) * abs(acc - conf)
        bin_acc.append(acc)
        bin_conf.append(conf)
        bin_n.append(int(m.sum()))
    return float(total), np.array(bin_acc), np.array(bin_conf), np.array(bin_n)


def metrics_from_p(y, p, thr=THR, heavy=True) -> dict:
    """Threshold metrics, AUROC/AUPRC and MCC; with heavy=True also confidence, ECE, NLL, Brier and the counts."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= thr).astype(int)
    rec0 = recall_score(y, pred, pos_label=0, zero_division=0.0)
    rec1 = recall_score(y, pred, pos_label=1, zero_division=0.0)
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        auc = np.nan
    try:
        ap = average_precision_score(y, p)
    except ValueError:
        ap = np.nan
    try:
        mcc = matthews_corrcoef(y, pred)
    except ValueError:
        mcc = np.nan
    out = dict(
        ba=balanced_accuracy_score(y, pred), acc=accuracy_score(y, pred),
        acc_0=rec0, acc_1=rec1, rec_0=rec0, rec_1=rec1, sens=rec1, spec=rec0,
        prec_0=precision_score(y, pred, pos_label=0, zero_division=0.0),
        prec_1=precision_score(y, pred, pos_label=1, zero_division=0.0),
        f1_0=f1_score(y, pred, pos_label=0, zero_division=0.0),
        f1_1=f1_score(y, pred, pos_label=1, zero_division=0.0),
        f1_macro=f1_score(y, pred, average="macro", zero_division=0.0),
        f1_weighted=f1_score(y, pred, average="weighted", zero_division=0.0),
        auroc=auc, auprc=ap, mcc=mcc,
    )
    if not heavy:
        return out
    try:
        nll = log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])
    except ValueError:
        nll = np.nan
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update(conf=np.maximum(p, 1.0 - p).mean(), ece=ece_score(y, p)[0], nll=nll, brier=brier_score_loss(y, p),
               tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))
    return out


def ba(y, p, thr=THR) -> float:
    return balanced_accuracy_score(y, (p >= thr).astype(int))


def bootstrap_indices(biopsies: np.ndarray, rng, n_boot: int = N_BOOT) -> list:
    """n_boot resamples of the biopsies with replacement; each is the concatenated row index of its biopsies."""
    uniq = np.unique(biopsies)
    rows = {b: np.where(biopsies == b)[0] for b in uniq}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        out.append(np.concatenate([rows[b] for b in pick]))
    return out


def two_sided_p(d: np.ndarray) -> float:
    """Bootstrap two-sided p of a difference: twice the smaller tail mass at zero, capped at 1."""
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p values, in input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def as_published(df: pd.DataFrame) -> pd.DataFrame:
    """The table as read back from its CSV text (tables derived from a written table use these values)."""
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))
