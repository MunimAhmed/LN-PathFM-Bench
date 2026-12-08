"""Prototype and logistic classifiers on cached frozen embeddings."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from core.metrics import classification_metrics


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, eps, None)


def load_embedding_table(path) -> Dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    index = z["index"].astype(np.int64)
    lookup = {int(i): j for j, i in enumerate(index)}
    return {
        "embeddings": z["embeddings"].astype(np.float32),
        "y": z["y"].astype(np.int64),
        "index": index,
        "biopsy_id": z["biopsy_id"].astype(str),
        "lookup": lookup,
    }


def _gather(table: dict, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rows = np.asarray([table["lookup"][int(i)] for i in indices], dtype=np.int64)
    return table["embeddings"][rows], table["y"][rows]


def prototype_logits(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    x_tr = l2_normalize(x_tr)
    x_te = l2_normalize(x_te)
    mus = []
    for c in (0, 1):
        xc = x_tr[y_tr == c]
        if len(xc) == 0:
            raise ValueError(f"prototype: no class {c} in shot")
        mu = xc.mean(axis=0)
        mu = mu / max(float(np.linalg.norm(mu)), 1e-8)
        mus.append(mu)
    mus = np.stack(mus, axis=0)
    return x_te @ mus.T


def logreg_logits(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    x_tr = l2_normalize(x_tr)
    x_te = l2_normalize(x_te)
    n_tr = int(len(y_tr))
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=4000,
        solver="liblinear" if n_tr < 64 else "lbfgs",
    )
    clf.fit(x_tr, y_tr)
    if hasattr(clf, "decision_function"):
        s = clf.decision_function(x_te)
        if s.ndim == 1:
            return np.stack([-s, s], axis=1)
        return s
    p = clf.predict_proba(x_te)
    return np.log(np.clip(p, 1e-7, 1 - 1e-7))


def eval_shot(table: dict, train_idx: np.ndarray, test_idx: np.ndarray, clf: str) -> dict:
    x_tr, y_tr = _gather(table, train_idx)
    x_te, y_te = _gather(table, test_idx)
    if clf == "prototype":
        logits = prototype_logits(x_tr, y_tr, x_te)
    elif clf == "logreg":
        logits = logreg_logits(x_tr, y_tr, x_te)
    else:
        raise ValueError(clf)
    metrics = classification_metrics(y_te, logits)
    metrics["n_train"] = int(len(train_idx))
    metrics["n_test"] = int(len(test_idx))
    metrics["n_train_pos"] = int((y_tr == 1).sum())
    metrics["n_train_neg"] = int((y_tr == 0).sum())
    return metrics
