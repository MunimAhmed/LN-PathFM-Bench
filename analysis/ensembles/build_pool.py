"""Assemble the 55 cached checkpoints into aligned 11-FM prediction pools.

OOF: every development glomerulus scored by the fold-k checkpoint of each FM, where fold k is the
fold that held out its biopsy. All 11 FMs share fold_splits_5fold.json, so one fold id per image.
TEST (final evaluation only): 5 fold-replicate pools of 11 FMs on the locked 1,707 patches.

Writes runs/ensembles/meta/{oof,test}.npz and state_histograms.csv.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from core.paths import study_dirs

FMS = ("phikon", "uni2", "hoptimus", "virchow2", "prov_gigapath", "gpfm", "mstar", "conch",
       "midnight", "glopath", "hibou")                                # must match extract_predictions.FMS
CACHE = study_dirs("ensembles")[0] / "cache"
META = CACHE.parent / "meta"


def _load(fm, k):
    return np.load(CACHE / f"{fm}_fold{k}.npz", allow_pickle=False)


def build():
    META.mkdir(parents=True, exist_ok=True)
    K = len(FMS)
    # ---- OOF
    rows, logits, mc, emb, repro = [], {}, {}, {fm: [] for fm in FMS}, []
    ref_idx = None
    for k in range(1, 6):
        per = [_load(fm, k) for fm in FMS]
        idx = per[0]["val_idx"]
        for d in per:
            assert np.array_equal(d["val_idx"], idx), "val order differs across FMs"
            assert int(d["repro_pred_mismatch"]) == 0 or float(d["repro_max_abs_prob_err"]) < 5e-3
            repro.append({"fm": str(d["fm"]), "fold": k, "max_abs_prob_err": float(d["repro_max_abs_prob_err"]),
                          "pred_mismatch": int(d["repro_pred_mismatch"])})
        rows.append(pd.DataFrame({"index": idx, "biopsy": per[0]["val_biopsy"], "y": per[0]["val_y"], "fold": k}))
        logits[k] = np.stack([d["val_logits"] for d in per], 2)      # [V, n, K, 2]
        mc[k] = np.stack([d["val_mc_p1"] for d in per], 2)           # [T, n, K]
        for fm, d in zip(FMS, per):
            emb[fm].append(d["val_emb"])
    tab = pd.concat(rows, ignore_index=True)
    assert tab["index"].is_unique
    oof = {"index": tab["index"].to_numpy(), "biopsy": tab["biopsy"].to_numpy().astype(str),
           "y": tab["y"].to_numpy(), "fold": tab["fold"].to_numpy(),
           "logits": np.concatenate([logits[k] for k in range(1, 6)], 1).astype(np.float32),
           "mc_p1": np.concatenate([mc[k] for k in range(1, 6)], 1).astype(np.float16),
           "fms": np.array(FMS)}
    for fm in FMS:
        oof[f"emb_{fm}"] = np.concatenate(emb[fm], 0)
    np.savez_compressed(META / "oof.npz", **oof)

    # ---- TEST: replicate r uses fold-r checkpoint of every FM
    test = {"fms": np.array(FMS)}
    lg, mcs = [], []
    for k in range(1, 6):
        per = [_load(fm, k) for fm in FMS]
        if k == 1:
            test.update(index=per[0]["test_idx"], biopsy=per[0]["test_biopsy"].astype(str), y=per[0]["test_y"])
        for d in per:
            assert np.array_equal(d["test_idx"], test["index"])
        lg.append(np.stack([d["test_logits"] for d in per], 2))
        mcs.append(np.stack([d["test_mc_p1"] for d in per], 2))
        for fm, d in zip(FMS, per):
            test[f"emb_{fm}_r{k}"] = d["test_emb"]
    test["logits"] = np.stack(lg, 0).astype(np.float32)               # [R=5, V, n, K, 2]
    test["mc_p1"] = np.stack(mcs, 0).astype(np.float16)               # [R, T, n, K]
    np.savez_compressed(META / "test.npz", **test)
    pd.DataFrame(repro).to_csv(META / "reproduction_check.csv", index=False)

    # ---- 11-FM state histograms S = #correct hard votes (identity view, threshold 0.5)
    def S(lgt, y):
        return ((lgt[..., 1] > lgt[..., 0]).astype(int) == y[:, None]).sum(1)
    hist = [pd.Series(S(oof["logits"][0], oof["y"])).value_counts().rename("oof")]
    for r in range(5):
        hist.append(pd.Series(S(test["logits"][r, 0], test["y"])).value_counts().rename(f"test_r{r+1}"))
    h = pd.concat(hist, axis=1).reindex(range(K + 1)).fillna(0).astype(int)
    h.index.name = "S_correct"
    h.to_csv(META / "state_histograms.csv")
    print(h.to_string())
    print("OOF n", len(oof["y"]), "biopsies", len(set(oof["biopsy"])), "class1", int(oof["y"].sum()))


if __name__ == "__main__":
    build()
