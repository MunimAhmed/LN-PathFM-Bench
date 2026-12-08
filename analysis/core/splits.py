"""Index table of the image file and biopsy-grouped fold helpers."""

from __future__ import annotations

from typing import List, Tuple

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from .paths import HDF5_PATH


def _decode(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind in ("S", "O", "U"):
        out = []
        for x in arr:
            if isinstance(x, bytes):
                out.append(x.decode("utf-8", errors="replace"))
            else:
                out.append(str(x))
        return np.asarray(out)
    return arr


def load_index_table() -> pd.DataFrame:
    with h5py.File(HDF5_PATH, "r") as f:
        n = f["images"].shape[0]
        y = f["labels"]["class"][:].astype(int)
        biopsy = _decode(f["meta"]["biopsy_id"][:])
        stain = _decode(f["meta"]["stain_compressed"][:]) if "stain_compressed" in f["meta"] else np.array(["?"] * n)
        scanner = _decode(f["meta"]["scanner"][:]) if "scanner" in f["meta"] else (
            _decode(f["meta"]["center"][:]) if "center" in f["meta"] else np.array(["?"] * n)
        )
    return pd.DataFrame(
        {
            "index": np.arange(n),
            "y": y,
            "biopsy_id": np.asarray(biopsy).astype(str),
            "stain": np.asarray(stain).astype(str),
            "scanner": np.asarray(scanner).astype(str),
        }
    )


def biopsy_majority_labels(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("biopsy_id").agg(
        n=("y", "size"),
        n_pos=("y", "sum"),
        y_mean=("y", "mean"),
    )
    g["y_biopsy"] = (g["y_mean"] >= 0.5).astype(int)
    return g.reset_index()


def _grouped_kfold(groups: np.ndarray, y: np.ndarray, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return list of (train_group_idx, test_group_idx) over unique groups."""
    uniq, inv = np.unique(groups, return_inverse=True)
    y_g = np.zeros(len(uniq), dtype=int)
    for i in range(len(uniq)):
        y_g[i] = int(np.mean(y[inv == i]) >= 0.5)
    try:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(cv.split(np.zeros(len(uniq)), y_g, groups=np.arange(len(uniq))))
    except Exception:
        cv = GroupKFold(n_splits=n_splits)
        splits = list(cv.split(np.zeros(len(uniq)), y_g, groups=np.arange(len(uniq))))
    return [(uniq[tr], uniq[te]) for tr, te in splits]




def indices_for_biopsies(df: pd.DataFrame, biopsies: List[str]) -> np.ndarray:
    wanted = set(map(str, biopsies))
    return df.loc[df["biopsy_id"].astype(str).isin(wanted), "index"].to_numpy()
