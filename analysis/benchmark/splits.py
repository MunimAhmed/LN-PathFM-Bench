"""Lock the 12-biopsy hold-out and build the 3 biopsy-grouped development folds of the other 66 biopsies."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from core.splits import (
    _grouped_kfold,
    biopsy_majority_labels,
    indices_for_biopsies,
    load_index_table,
)

from . import protocol as P
from .paths import RUN_DIR, ensure_dirs


def lock_splits() -> Path:
    ensure_dirs()
    df = load_index_table()
    df["biopsy_id"] = df["biopsy_id"].astype(str)
    expected = set(P.HELD_OUT_BIOPSIES)
    all_bios = set(df["biopsy_id"].unique())
    missing = expected - all_bios
    if missing:
        raise RuntimeError(f"held-out biopsy IDs missing from the HDF5 file: {sorted(missing)}")

    # GroupShuffleSplit of src/train.py is rerun as a check only; the split is locked
    # by the ID list, so a different scikit-learn version cannot move biopsies.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=P.SPLIT_SEED)
    y = df["y"].to_numpy()
    groups = df["biopsy_id"].to_numpy()
    tr_pos, te_pos = next(gss.split(X=df["index"].to_numpy(), y=y, groups=groups))
    gss_test = set(df.loc[te_pos, "biopsy_id"].astype(str))
    gss_matches = gss_test == expected

    test_set = set(P.HELD_OUT_BIOPSIES)
    train_set = all_bios - test_set
    assert train_set.isdisjoint(test_set)
    if len(train_set) != 66 or len(test_set) != 12:
        raise RuntimeError(f"Expected 66/12 train/test biopsies, got {len(train_set)}/{len(test_set)}")

    bio = biopsy_majority_labels(df)
    tr_mask = df["biopsy_id"].isin(train_set)
    te_mask = df["biopsy_id"].isin(test_set)
    tr_idx = df.loc[tr_mask, "index"].to_numpy()
    te_idx = df.loc[te_mask, "index"].to_numpy()
    tr_y = df.loc[tr_mask, "y"].to_numpy()
    te_y = df.loc[te_mask, "y"].to_numpy()
    bio_tr = bio[bio["biopsy_id"].astype(str).isin(train_set)]
    bio_te = bio[bio["biopsy_id"].astype(str).isin(test_set)]

    inner = _grouped_kfold(
        df.loc[tr_mask, "biopsy_id"].to_numpy(),
        tr_y,
        P.N_INNER_FOLDS,
        P.SPLIT_SEED,
    )
    inner_spec = []
    inner_rows = []
    for inner_i, (in_tr, in_va) in enumerate(inner, start=1):
        in_tr_s = set(map(str, in_tr))
        in_va_s = set(map(str, in_va))
        assert in_tr_s.isdisjoint(in_va_s)
        assert in_tr_s.union(in_va_s) == set(map(str, train_set))
        assert in_tr_s.isdisjoint(test_set) and in_va_s.isdisjoint(test_set)
        inner_spec.append(
            {
                "inner_fold": inner_i,
                "train_biopsies": sorted(in_tr_s, key=lambda x: int(x)),
                "val_biopsies": sorted(in_va_s, key=lambda x: int(x)),
            }
        )
        inner_rows.append(
            {
                "inner_fold": inner_i,
                "n_train_biopsies": len(in_tr_s),
                "n_val_biopsies": len(in_va_s),
                "n_train_patches": int(df["biopsy_id"].isin(in_tr_s).sum()),
                "n_val_patches": int(df["biopsy_id"].isin(in_va_s).sum()),
            }
        )

    rec = {
        "protocol": "locked_holdout_total_ce",
        "split_seed": P.SPLIT_SEED,
        "n_train_patches": int(len(tr_idx)),
        "n_test_patches": int(len(te_idx)),
        "n_train_biopsies": int(len(train_set)),
        "n_test_biopsies": int(len(test_set)),
        "train_class0": int((tr_y == 0).sum()),
        "train_class1": int((tr_y == 1).sum()),
        "test_class0": int((te_y == 0).sum()),
        "test_class1": int((te_y == 1).sum()),
        "train_biopsy_pos": int(bio_tr["y_biopsy"].sum()),
        "train_biopsy_neg": int((bio_tr["y_biopsy"] == 0).sum()),
        "test_biopsy_pos": int(bio_te["y_biopsy"].sum()),
        "test_biopsy_neg": int((bio_te["y_biopsy"] == 0).sum()),
        "overlap_biopsies": [],
        "gss_reproduced_holdout": gss_matches,
        "gss_test_biopsies": sorted(gss_test, key=lambda x: int(x)),
        "train_biopsies": sorted(map(str, train_set), key=lambda x: int(x)),
        "test_biopsies": sorted(map(str, test_set), key=lambda x: int(x)),
        "train_indices": tr_idx.tolist(),
        "test_indices": te_idx.tolist(),
        "inner_folds": inner_spec,
    }

    out_dir = RUN_DIR / "configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([ {k: rec[k] for k in rec if k not in ("train_indices", "test_indices", "inner_folds", "train_biopsies", "test_biopsies", "gss_test_biopsies")} ]).to_csv(
        out_dir / "fold_manifest.csv", index=False
    )
    pd.DataFrame(inner_rows).to_csv(out_dir / "inner_fold_manifest.csv", index=False)

    leak = {
        "grouping_unit": "biopsy_id",
        "n_patches": int(len(df)),
        "n_biopsies": int(df["biopsy_id"].nunique()),
        "class_counts": {str(k): int(v) for k, v in Counter(df["y"]).items()},
        "outer_test": "GroupShuffleSplit 15% biopsy hold-out, seed 42 (IDs locked)",
        "test_biopsies": rec["test_biopsies"],
        "inner_created_from": "66 development biopsies only; StratifiedGroupKFold n=3 seed 42",
        "gss_reproduced_holdout": gss_matches,
    }
    (out_dir / "leakage_audit.json").write_text(json.dumps(leak, indent=2))
    (out_dir / "fold_splits.json").write_text(json.dumps({"locked": rec}))
    return out_dir / "fold_splits.json"


def load_locked_splits() -> dict:
    path = RUN_DIR / "configs" / "fold_splits.json"
    if not path.exists():
        lock_splits()
    return json.loads(path.read_text())["locked"]


def inner_indices(df, locked: dict, inner_fold: int):
    inner = locked["inner_folds"][inner_fold - 1]
    tr = indices_for_biopsies(df, inner["train_biopsies"])
    va = indices_for_biopsies(df, inner["val_biopsies"])
    y_tr = df.loc[df["index"].isin(tr), "y"].to_numpy()
    return tr, va, y_tr
