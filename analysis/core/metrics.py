"""Glomerulus-level classification metrics (used on development folds for early stopping and selection)."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)


def _safe_prob(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)
    return np.clip(p, 1e-7, 1 - 1e-7)


def classification_metrics(y: np.ndarray, logits: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    p = _safe_prob(logits)[:, 1]
    pred = (p >= threshold).astype(int)
    nll = float(log_loss(y, np.stack([1 - p, p], axis=1), labels=[0, 1]))
    try:
        auroc = float(roc_auc_score(y, p))
    except ValueError:
        auroc = float("nan")
    try:
        auprc = float(average_precision_score(y, p))
    except ValueError:
        auprc = float("nan")
    # Confidence-ranked AURC (error as risk).
    conf = np.maximum(p, 1 - p)
    order = np.argsort(-conf)
    err = (pred != y).astype(np.float64)[order]
    cov = np.arange(1, len(err) + 1) / len(err)
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    if len(err) > 1:
        trap = getattr(np, "trapezoid", None) or np.trapz
        aurc = float(trap(risk, cov))
    else:
        aurc = float(err.mean())
    return {
        "ba": float(balanced_accuracy_score(y, pred)),
        "prolif_f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "prolif_auprc": auprc,
        "nll": nll,
        "aurc": aurc,
        "auroc": auroc,
        "acc": float((pred == y).mean()),
    }


def selection_tuple(m: Dict[str, float], n_trainable: int, ba_std: float) -> tuple:
    """Higher is better except NLL/AURC/std/params (negated)."""
    return (
        m["ba"],
        m["prolif_f1"],
        m["prolif_auprc"],
        -m["nll"],
        -m["aurc"],
        -ba_std,
        -float(n_trainable),
    )
