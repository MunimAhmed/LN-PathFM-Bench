"""Pre-specified comparisons of the input-resolution study from the saved predictions (CPU).

Every model is compared on its best development fold only (the 224
selected-depth fold with the highest validation BA; fold 2 for every model of the reduced set),
for the 224 reference and every resolution arm alike.

Paired held-out comparisons: balanced accuracy (and proliferative recall, AUROC), difference
A - B with a 95% biopsy-cluster bootstrap (10,000 resamples of the 12 held-out biopsies; the same
resample for both arms) and a two-sided bootstrap p-value; Holm across the models of one
comparison family, only when the family is complete. Validation BA of the same fold is reported
next to every held-out value.

    python -m resolution.analyze
Writes runs/resolution/tables/*.csv (only for comparisons whose runs exist).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from resolution import common as C
from resolution.run_res import selected_depth

N_BOOT = 10_000
SEED = 20261013
TABLES = C.OUT / "tables"
REF_PRED = C.PROBE / "predictions/locked_test_eval"


# ----------------------------------------------------------------- loading ----
def ref_224(model: str, depth: int):
    """{fold: test predictions}, {fold: validation BA} of the 224 depth-probe run."""
    preds, val = {}, {}
    rec = json.loads((C.PROBE / "metrics/locked_test_eval" / f"{model}_d{depth}_locked_test.json").read_text())
    for f in rec["inner_folds"]:
        k = int(f["inner_fold"])
        if k != C.best_fold(model):
            continue
        p = REF_PRED / f"{model}_d{depth}_inner{k}.csv.gz"
        if p.exists():
            preds[k] = pd.read_csv(p)[["patch_index", "biopsy_id", "y_true", "prob"]]
            val[k] = float(f["val_ba"])
    return preds, val


def run_preds(arm: str, model: str, variant: str, depth: int | None = None):
    preds, val = {}, {}
    if arm == "RN":                                  # native-recipe CNN: its own best fold
        from resolution.native_cnn import best_fold as rn_best
        k_rn = rn_best()
        ks = (k_rn,) if k_rn else ()
    else:
        ks = (C.best_fold(model),)
    for k in ks:
        s = f"{variant}_fold{k}" + (f"_d{depth}" if arm in ("C3", "E1") else "")
        j = C.OUT / "runs" / arm / model / f"{s}.json"
        p = C.OUT / "predictions" / arm / model / f"{s}.csv.gz"
        if j.exists() and p.exists():
            d = pd.read_csv(p)
            preds[k] = d[d["split"] == "test"][["patch_index", "biopsy_id", "y_true", "prob"]]
            val[k] = float(json.loads(j.read_text())["validation"]["ba"])
    return preds, val


# --------------------------------------------------------------- bootstrap ----
def _per_biopsy_counts(df: pd.DataFrame, bios: np.ndarray) -> np.ndarray:
    """(n_biopsies, 4) counts TP, FN, TN, FP at threshold 0.5, rows in `bios` order."""
    pred = (df["prob"].to_numpy() >= 0.5).astype(int); y = df["y_true"].to_numpy().astype(int)
    b = df["biopsy_id"].astype(str).to_numpy()
    out = np.zeros((len(bios), 4))
    for i, bb in enumerate(bios):
        m = b == bb
        out[i] = [((pred == 1) & (y == 1) & m).sum(), ((pred == 0) & (y == 1) & m).sum(),
                  ((pred == 0) & (y == 0) & m).sum(), ((pred == 1) & (y == 0) & m).sum()]
    return out


def _ba(c: np.ndarray) -> np.ndarray:          # c[..., 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (c[..., 0] / (c[..., 0] + c[..., 1]) + c[..., 2] / (c[..., 2] + c[..., 3]))


def _rec1(c: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return c[..., 0] / (c[..., 0] + c[..., 1])


def paired(a: dict, b: dict, weights: np.ndarray, bios: np.ndarray) -> dict:
    """A - B over the folds both arms have; weights (N_BOOT, n_biopsies) multinomial counts."""
    folds = sorted(set(a) & set(b))
    if not folds:
        return {}
    out = {"n_folds": len(folds)}
    ca = np.stack([_per_biopsy_counts(a[k], bios) for k in folds])      # (F, B, 4)
    cb = np.stack([_per_biopsy_counts(b[k], bios) for k in folds])
    for name, fn in (("ba", _ba), ("prolif_recall", _rec1)):
        pa = fn(ca.sum(1)).mean(); pb = fn(cb.sum(1)).mean()
        ba_ = fn(np.einsum("nb,fbk->nfk", weights, ca)).mean(1)
        bb_ = fn(np.einsum("nb,fbk->nfk", weights, cb)).mean(1)
        d = ba_ - bb_
        d = d[np.isfinite(d)]
        out.update({f"{name}_a": pa, f"{name}_b": pb, f"{name}_diff": pa - pb,
                    f"{name}_diff_lo": float(np.percentile(d, 2.5)), f"{name}_diff_hi": float(np.percentile(d, 97.5)),
                    f"{name}_p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
    auc = lambda dd: np.mean([roc_auc_score(dd[k]["y_true"], dd[k]["prob"]) for k in folds])
    out.update({"auroc_a": auc(a), "auroc_b": auc(b)})
    return out


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
    return adj


# ------------------------------------------------------------- comparisons ----
def comparisons():
    """(table, label_a, label_b, model, loader_a, loader_b, holm family) for the reduced model set."""
    rows = []
    for v in C.STAGE1_SIZES:                                                    # R2 vs 224 (primary: r512)
        for m in C.PLAN_PANEL:
            d = selected_depth(m)
            rows.append(("R2_vs_224", f"R2 {v}", "224", m, lambda m=m, v=v: run_preds("R2", m, v),
                         lambda m=m, d=d: ref_224(m, d), f"R2_{v}"))
            rows.append(("E1_224model_at_size_vs_224", f"E1 {v}", "224", m,
                         lambda m=m, v=v, d=d: run_preds("E1", m, v, d), lambda m=m, d=d: ref_224(m, d), f"E1_{v}"))
        for m in C.PLAN_FROZEN:                                          # R1 vs depth-0 224
            rows.append(("R1_vs_224", f"R1 {v}", "224 frozen", m, lambda m=m, v=v: run_preds("R1", m, v),
                         lambda m=m: ref_224(m, 0), f"R1_{v}"))
    for v in C.STAGE1_SIZES:                                             # native-recipe CNN
        rows.append(("RN_vs_224", f"RN {v}", "RN 224", "efficientnet_b5",
                     lambda v=v: run_preds("RN", "efficientnet_b5", v),
                     lambda: run_preds("RN", "efficientnet_b5", "r224"), f"RN_{v}"))
    for m in C.PLAN_PANEL:
        d = selected_depth(m)
        rows.append(("C1_real512_vs_up512", "R2 r512", "C1 up512", m, lambda m=m: run_preds("R2", m, "r512"),
                     lambda m=m: run_preds("C1", m, "up512"), "C1"))
        rows.append(("C1_up512_vs_224", "C1 up512", "224", m, lambda m=m: run_preds("C1", m, "up512"),
                     lambda m=m, d=d: ref_224(m, d), "C1b"))
        rows.append(("E2_refit512_vs_224", "E2 r512", "224", m, lambda m=m: run_preds("E2", m, "r512"),
                     lambda m=m, d=d: ref_224(m, d), "E2"))
    for m in C.PLAN_C2:
        d = selected_depth(m)
        rows.append(("C2_rebuilt224_vs_224", "C2 r224b", "224", m, lambda m=m: run_preds("C2", m, "r224b"),
                     lambda m=m, d=d: ref_224(m, d), "C2"))
    for m in C.PLAN_C4:
        rows.append(("C4_tiles_vs_whole512", "C4 tiles r512", "R2 r512", m, lambda m=m: run_preds("C4", m, "r512"),
                     lambda m=m: run_preds("R2", m, "r512"), "C4"))
    for m, ds in C.PLAN_C3.items():                                       # depth re-search at r512
        for dd in ds:
            rows.append(("C3_depth_at512_vs_selected", f"C3 r512 d{dd}", "R2 r512 (selected depth)", f"{m}_d{dd}",
                         lambda m=m, dd=dd: run_preds("C3", m, "r512", dd), lambda m=m: run_preds("R2", m, "r512"),
                         "C3"))
    return rows


EXCLUDE = set()   # (table, model) pairs withheld from inference, e.g. a run under technical review


def compute() -> pd.DataFrame:
    """One row per comparison whose runs exist. Holm columns:
    ba_p_holm          over the complete family only (NaN until every pre-specified model is in);
    ba_p_holm_present  over the models present (interim; flagged by family_complete=False)."""
    rng = np.random.default_rng(SEED)
    split = json.loads((C.PROBE / "configs/fold_splits.json").read_text())["locked"]
    bios = np.array(sorted({str(b) for b in split["test_biopsies"]}))
    weights = rng.multinomial(len(bios), np.full(len(bios), 1 / len(bios)), size=N_BOOT).astype(float)
    out, expected = [], {}
    for table, la, lb, m, fa, fb, fam in comparisons():
        expected.setdefault(fam, set()).add(m)
        if (table, m) in EXCLUDE:
            continue
        (pa, va), (pb, vb) = fa(), fb()
        res = paired(pa, pb, weights, bios)
        if not res:
            continue
        folds = sorted(set(pa) & set(pb))
        out.append({"table": table, "family": fam, "model": m, "a": la, "b": lb, **res,
                    "val_ba_a": np.mean([va[k] for k in folds if k in va]) if va else np.nan,
                    "val_ba_b": np.mean([vb[k] for k in folds if k in vb]) if vb else np.nan})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["ba_p_holm"] = np.nan
    df["ba_p_holm_present"] = np.nan
    df["family_complete"] = False
    df["family_n_expected"] = df["family"].map(lambda f: len(expected[f]))
    for fam, g in df.groupby("family"):
        df.loc[g.index, "ba_p_holm_present"] = holm(g["ba_p"].to_numpy())
        if set(g["model"]) == expected[fam]:
            df.loc[g.index, "ba_p_holm"] = df.loc[g.index, "ba_p_holm_present"]
            df.loc[g.index, "family_complete"] = True
    return df


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = compute()
    if df.empty:
        print("no comparison has results yet"); return
    for t, g in df.groupby("table"):
        g.to_csv(TABLES / f"{t}.csv", index=False)
    cols = ["family", "model", "ba_a", "ba_b", "ba_diff", "ba_diff_lo", "ba_diff_hi", "ba_p", "ba_p_holm",
            "ba_p_holm_present", "family_complete", "val_ba_a", "val_ba_b"]
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
