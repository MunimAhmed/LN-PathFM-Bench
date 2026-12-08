"""One model: extract frozen embeddings, then all k-shot draws on CPU."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import numpy as np

from core.protocol import models_by_key
from core.splits import load_index_table

from . import protocol as P
from .classify import eval_shot, load_embedding_table
from .extract import extract_embeddings
from .paths import embedding_path, ensure_dirs, metrics_path
from .shots import full_train_indices, sample_biopsy_shot, sample_patch_shot, test_indices
from .splits import load_locked

logger = logging.getLogger("fewshot")


def run_model(model_key: str) -> str:
    ensure_dirs()
    out = metrics_path(model_key)
    if out.exists():
        logger.info("Skip %s: %s", model_key, out)
        return str(out)

    locked = load_locked()
    extract_embeddings(model_key)
    table = load_embedding_table(embedding_path(model_key))
    df = load_index_table()
    df["biopsy_id"] = df["biopsy_id"].astype(str)
    train_bios = locked["train_biopsies"]
    test_bios = set(locked["test_biopsies"])
    te_idx = test_indices(df, locked["test_biopsies"])
    spec = models_by_key()[model_key]
    rows = []

    def _assert_clean(idx: np.ndarray, tag: str) -> None:
        used = set(df.loc[df["index"].isin(idx), "biopsy_id"].astype(str))
        leak = used & test_bios
        if leak:
            raise RuntimeError(f"{tag} leaked test biopsies: {sorted(leak)}")

    for k in P.PATCH_K:
        for seed in P.SHOT_SEEDS:
            tr = sample_patch_shot(df, train_bios, k, seed)
            _assert_clean(tr, f"patch k={k} seed={seed}")
            for clf in P.CLASSIFIERS:
                try:
                    m = eval_shot(table, tr, te_idx, clf)
                    err = None
                except Exception as exc:  # sklearn 1-shot edge cases
                    logger.warning("%s patch k=%s seed=%s %s failed: %s", model_key, k, seed, clf, exc)
                    m = {}
                    err = str(exc)
                rows.append(
                    {
                        "model_key": model_key,
                        "regime": "patch_shot",
                        "k": int(k),
                        "seed": int(seed),
                        "clf": clf,
                        "error": err,
                        **{kk: float(vv) for kk, vv in m.items() if isinstance(vv, (int, float, np.integer, np.floating))},
                    }
                )

    for k in P.BIOPSY_K:
        for seed in P.SHOT_SEEDS:
            tr = sample_biopsy_shot(df, train_bios, k, seed)
            _assert_clean(tr, f"biopsy k={k} seed={seed}")
            n_bio = int(df.loc[df["index"].isin(tr), "biopsy_id"].nunique())
            for clf in P.CLASSIFIERS:
                try:
                    m = eval_shot(table, tr, te_idx, clf)
                    err = None
                except Exception as exc:
                    logger.warning("%s biopsy k=%s seed=%s %s failed: %s", model_key, k, seed, clf, exc)
                    m = {}
                    err = str(exc)
                rows.append(
                    {
                        "model_key": model_key,
                        "regime": "biopsy_shot",
                        "k": int(k),
                        "seed": int(seed),
                        "clf": clf,
                        "n_train_biopsies": n_bio,
                        "error": err,
                        **{kk: float(vv) for kk, vv in m.items() if isinstance(vv, (int, float, np.integer, np.floating))},
                    }
                )

    tr_all = full_train_indices(df, train_bios)
    _assert_clean(tr_all, "full_linear")
    for clf in P.CLASSIFIERS:
        m = eval_shot(table, tr_all, te_idx, clf)
        rows.append(
            {
                "model_key": model_key,
                "regime": "full_linear",
                "k": "all",
                "seed": int(P.SPLIT_SEED),
                "clf": clf,
                "n_train_biopsies": int(len(train_bios)),
                "error": None,
                **{kk: float(vv) for kk, vv in m.items()},
            }
        )

    rec = {
        "protocol": "fewshot_frozen_locked_holdout",
        "model_key": model_key,
        "display": spec["display"],
        "category": spec["category"],
        "embed_dim": int(table["embeddings"].shape[1]),
        "n_patches": int(table["embeddings"].shape[0]),
        "n_test": int(len(te_idx)),
        "test_biopsies": locked["test_biopsies"],
        "note": P.PROTOCOL_NOTE,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    }
    out.write_text(json.dumps(rec, indent=2))
    logger.info("Wrote %s (%d rows)", out, len(rows))
    return str(out)
