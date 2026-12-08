"""Copy the locked 12-biopsy hold-out of the benchmark into the few-shot configs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from core.splits import biopsy_majority_labels, load_index_table

from . import protocol as P
from .paths import RUN_DIR, HOLDOUT_LOCK, ensure_dirs


def lock_splits() -> Path:
    ensure_dirs()
    if not HOLDOUT_LOCK.exists():
        raise FileNotFoundError(
            f"Need the benchmark split at {HOLDOUT_LOCK}. Run: python -m benchmark lock"
        )
    rec = json.loads(HOLDOUT_LOCK.read_text())["locked"]
    df = load_index_table()
    df["biopsy_id"] = df["biopsy_id"].astype(str)
    test_set = set(map(str, rec["test_biopsies"]))
    train_set = set(map(str, rec["train_biopsies"]))
    if train_set & test_set:
        raise RuntimeError("Train/test biopsy overlap in the benchmark split")
    bio = biopsy_majority_labels(df)
    bio["biopsy_id"] = bio["biopsy_id"].astype(str)
    tr_bio = bio[bio["biopsy_id"].isin(train_set)]
    te_bio = bio[bio["biopsy_id"].isin(test_set)]

    out = {
        "protocol": "fewshot_frozen_locked_holdout",
        "source_lock": str(HOLDOUT_LOCK),
        "split_seed": P.SPLIT_SEED,
        "train_biopsies": rec["train_biopsies"],
        "test_biopsies": rec["test_biopsies"],
        "n_train_biopsies": int(len(train_set)),
        "n_test_biopsies": int(len(test_set)),
        "n_train_patches": int(rec["n_train_patches"]),
        "n_test_patches": int(rec["n_test_patches"]),
        "train_biopsy_pos": int(tr_bio["y_biopsy"].sum()),
        "train_biopsy_neg": int((tr_bio["y_biopsy"] == 0).sum()),
        "test_biopsy_pos": int(te_bio["y_biopsy"].sum()),
        "test_biopsy_neg": int((te_bio["y_biopsy"] == 0).sum()),
        "patch_class_train": {str(k): int(v) for k, v in Counter(df.loc[df["biopsy_id"].isin(train_set), "y"]).items()},
        "biopsy_k": list(P.BIOPSY_K),
        "patch_k": list(P.PATCH_K),
        "shot_seeds": list(P.SHOT_SEEDS),
        "note": P.PROTOCOL_NOTE,
    }
    path = RUN_DIR / "configs" / "fewshot_splits.json"
    path.write_text(json.dumps(out, indent=2))
    pd.DataFrame([
        {
            "split": "train",
            "n_biopsies": out["n_train_biopsies"],
            "n_patches": out["n_train_patches"],
            "n_pos_biopsies": out["train_biopsy_pos"],
            "n_neg_biopsies": out["train_biopsy_neg"],
        },
        {
            "split": "test",
            "n_biopsies": out["n_test_biopsies"],
            "n_patches": out["n_test_patches"],
            "n_pos_biopsies": out["test_biopsy_pos"],
            "n_neg_biopsies": out["test_biopsy_neg"],
        },
    ]).to_csv(RUN_DIR / "configs" / "split_manifest.csv", index=False)
    return path


def load_locked() -> dict:
    path = RUN_DIR / "configs" / "fewshot_splits.json"
    if not path.exists():
        lock_splits()
    return json.loads(path.read_text())
