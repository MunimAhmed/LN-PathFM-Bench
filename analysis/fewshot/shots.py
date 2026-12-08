"""Draw k-shot train subsets from the 66 train biopsies. Test never sampled."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd

from core.splits import biopsy_majority_labels


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def sample_biopsy_shot(
    df: pd.DataFrame,
    train_biopsies: Sequence[str],
    k: int,
    seed: int,
) -> np.ndarray:
    """k majority-positive and k majority-negative train biopsies; all their patches."""
    bio = biopsy_majority_labels(df)
    bio["biopsy_id"] = bio["biopsy_id"].astype(str)
    train = set(map(str, train_biopsies))
    bio = bio[bio["biopsy_id"].isin(train)]
    pos = bio.loc[bio["y_biopsy"] == 1, "biopsy_id"].to_numpy()
    neg = bio.loc[bio["y_biopsy"] == 0, "biopsy_id"].to_numpy()
    if k > len(pos) or k > len(neg):
        raise ValueError(f"biopsy-shot k={k} needs {k} pos/{k} neg; have {len(pos)}/{len(neg)}")
    rng = _rng(seed)
    chosen = list(rng.choice(pos, size=k, replace=False)) + list(rng.choice(neg, size=k, replace=False))
    return df.loc[df["biopsy_id"].astype(str).isin(chosen), "index"].to_numpy()


def _one_per_biopsy(sub: pd.DataFrame, k: int, rng: np.random.Generator) -> List[int]:
    bios = sub["biopsy_id"].astype(str).unique()
    rng.shuffle(bios)
    picked = []
    used = set()
    for b in bios:
        if len(picked) >= k:
            break
        rows = sub.loc[sub["biopsy_id"].astype(str) == b, "index"].to_numpy()
        picked.append(int(rng.choice(rows)))
        used.add(b)
    if len(picked) < k:
        rest = sub.loc[~sub["index"].isin(picked), "index"].to_numpy()
        need = k - len(picked)
        if need > len(rest):
            raise ValueError(f"Not enough patches to fill k={k}")
        picked.extend(int(x) for x in rng.choice(rest, size=need, replace=False))
    return picked


def sample_patch_shot(
    df: pd.DataFrame,
    train_biopsies: Sequence[str],
    k: int,
    seed: int,
) -> np.ndarray:
    """k positive and k negative patches from train biopsies.

    Prefer one patch per biopsy when k is at most the number of class biopsies.
    """
    train = set(map(str, train_biopsies))
    sub = df[df["biopsy_id"].astype(str).isin(train)].copy()
    rng = _rng(seed)
    out = []
    for lab in (0, 1):
        cls = sub[sub["y"] == lab]
        if len(cls) < k:
            raise ValueError(f"patch-shot k={k} class {lab}: only {len(cls)} patches")
        out.extend(_one_per_biopsy(cls, k, rng))
    return np.asarray(out, dtype=np.int64)


def full_train_indices(df: pd.DataFrame, train_biopsies: Sequence[str]) -> np.ndarray:
    train = set(map(str, train_biopsies))
    return df.loc[df["biopsy_id"].astype(str).isin(train), "index"].to_numpy()


def test_indices(df: pd.DataFrame, test_biopsies: Sequence[str]) -> np.ndarray:
    test = set(map(str, test_biopsies))
    return df.loc[df["biopsy_id"].astype(str).isin(test), "index"].to_numpy()
