"""Held-out performance by stain (H&E, PAS, trichrome, Jones silver, non-H&E pooled, all).

Inputs: the five-fold predictions of the 23 encoders (runs/benchmark/, metrics/), the frozen embeddings of the 16
transformers (runs/fewshot/embeddings/) and the stain, center and split of every glomerulus (data/ HDF5 and
runs/benchmark/configs/fold_splits.json). Needs the HDF5 file.

Fine-tuned models are scored per fold model (fold mean) and as fold ensembles; the frozen probe is the full-data
logistic regression on L2-normalised frozen features (C = 1, balanced class weights), trained on the development
glomeruli of all stains. Intervals: 2,000 resamples of the 12 held-out biopsies (seed 42), shared by every model,
subset and estimator, so all differences are paired. Threshold 0.5.
Outputs (results/stain/):
  metrics_by_stain               BA, sensitivity, specificity, AUROC and accuracy per encoder and subset
  frozen_vs_finetuned_by_stain   frozen probe vs fine-tuned (fold mean and fold ensemble), gain with Holm over models
  finetuning_gain_tests          family-mean BA gain of fine-tuning per stain, Holm over the 8 tests
  example_glomeruli              one glomerulus per stain and class from one biopsy, nearest the cell's median
                                 Virchow2 probability (no biopsy identifier)

    python -m stain.summarize
"""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from benchmark.splits import load_locked_splits
from benchmark.summarize import FiveFold, write
from core import encoders as E
from core.paths import HDF5_PATH
from fewshot.paths import embedding_path

N_BOOT, SEED, THR = 2000, 42, 0.5
STAINS = ("H&E", "PAS", "Trichrome", "Jones silver")
NON_HE = "Non-H&E"
SUBSETS = STAINS + (NON_HE, "All")
METRICS = ("ba", "sens", "spec", "auroc", "acc")
FOLDS = ("f1", "f2", "f3", "f4", "f5")
FAMILY = {**{k: "Pathology FM" for k in E.FM_KEYS}, **{k: "ImageNet ViT" for k in E.VIT_KEYS},
          **{k: "ImageNet CNN" for k in E.CNN_KEYS}}
STAIN_NAME = {"he": "H&E", "jones": "Jones silver", "pas": "PAS", "tri": "Trichrome"}
CENTER_NAME = {0: "University Hospital of Cologne", 1: "Stanford University", 2: "University of Chicago"}


# ------------------------------------------------------------------ metrics
def class_metrics(pred, y, W):
    """BA, sensitivity, specificity and accuracy for each weight row of W (resamples x glomeruli)."""
    tp = W @ (pred & y).astype(float)
    fn = W @ (~pred & y).astype(float)
    tn = W @ (~pred & ~y).astype(float)
    fp = W @ (pred & ~y).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
        acc = np.where(tp + tn + fp + fn > 0, (tp + tn) / (tp + tn + fp + fn), np.nan)
    return (sens + spec) / 2, sens, spec, acc


def auroc_weighted(score, y, W):
    """Weighted Mann-Whitney AUROC for each weight row of W (ties count 1/2)."""
    o = np.argsort(score, kind="mergesort")
    s, yy, Ws = score[o], y[o].astype(float), W[:, o]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    P = np.add.reduceat(Ws * yy, starts, axis=1)
    N = np.add.reduceat(Ws * (1 - yy), starts, axis=1)
    below = np.cumsum(N, axis=1) - N
    num = (P * (below + 0.5 * N)).sum(1)
    den = P.sum(1) * N.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def metric_set(p, y, W):
    ba, se, sp, acc = class_metrics(p >= THR, y, W)
    return {"ba": ba, "sens": se, "spec": sp, "auroc": auroc_weighted(p, y, W), "acc": acc}


def evaluate(test: pd.DataFrame, preds: dict):
    """point[(name, subset, metric)] on the held-out set and boot[...] on the shared biopsy resamples."""
    bios = np.unique(test["biopsy_id"])
    draws = np.random.default_rng(SEED).choice(bios, size=(N_BOOT, len(bios)), replace=True)
    counts = np.stack([(draws == b).sum(1) for b in bios], axis=1).astype(float)   # glomerulus weight per biopsy
    bpos = pd.Series(np.arange(len(bios)), index=bios)
    y_all = test["y_true"].to_numpy().astype(bool)
    st = test["stain_name"].to_numpy()
    masks = {**{s: st == s for s in STAINS}, NON_HE: st != "H&E", "All": np.ones(len(st), bool)}
    point, boot = {}, {}
    for s, m in masks.items():
        idx = np.flatnonzero(m)
        W = counts[:, bpos.loc[test["biopsy_id"].to_numpy()[idx]].to_numpy()]
        for name, p in preds.items():
            pt, bt = metric_set(p[idx], y_all[idx], np.ones((1, len(idx)))), metric_set(p[idx], y_all[idx], W)
            for met in METRICS:
                point[(name, s, met)] = float(pt[met][0])
                boot[(name, s, met)] = bt[met]
    return point, boot


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)


def pval(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def stars(p):
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))


# ------------------------------------------------------------------- inputs
def load_meta() -> pd.DataFrame:
    """Every glomerulus: label, biopsy, stain, centre and split (dev = the 66 development biopsies)."""
    split = load_locked_splits()
    with h5py.File(HDF5_PATH, "r") as f:
        n = len(f["labels/class"])
        vocab = [s.decode() if isinstance(s, bytes) else str(s) for s in f["meta_vocab/stain_compressed"][:]]
        meta = pd.DataFrame({"patch_index": np.arange(n), "y_true": f["labels/class"][:].astype(int),
                             "biopsy_id": f["meta/biopsy_id"][:], "stain": f["meta/stain_compressed"][:],
                             "center": f["meta/center"][:]})
    meta["stain_name"] = [STAIN_NAME.get(vocab[i], vocab[i]) for i in meta["stain"]]
    meta["center_name"] = meta["center"].map(CENTER_NAME)
    test, dev = set(map(int, split["test_indices"])), set(map(int, split["train_indices"]))
    meta["split"] = np.where(meta["patch_index"].isin(test), "test",
                             np.where(meta["patch_index"].isin(dev), "dev", "none"))
    return meta


def frozen_probe(key: str, meta: pd.DataFrame):
    """P(proliferative) of the full-data logistic-regression probe on the held-out glomeruli."""
    with np.load(embedding_path(key), allow_pickle=True) as z:
        assert str(z["model_key"]) == key
        pos = pd.Series(np.arange(len(z["index"])), index=z["index"].astype(np.int64)).loc[meta["patch_index"]]
        X = z["embeddings"].astype(np.float32)[pos.to_numpy()]
        if not np.array_equal(z["y"].astype(int)[pos.to_numpy()], meta["y_true"].to_numpy()):
            raise RuntimeError(f"{key}: embedding labels differ from the image file")
    l2n = lambda x: x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)
    y = meta["y_true"].to_numpy()
    dev, te = (meta["split"] == "dev").to_numpy(), (meta["split"] == "test").to_numpy()
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000, solver="lbfgs")
    clf.fit(l2n(X[dev]), y[dev])
    return key, 1 / (1 + np.exp(-clf.decision_function(l2n(X[te]))))


# ------------------------------------------------------------------- tables
def metrics_by_stain(point, boot) -> pd.DataFrame:
    rows = []
    for k in E.ALL_KEYS:
        for s in SUBSETS:
            for met in METRICS:
                f = np.array([point[((k, v), s, met)] for v in FOLDS])
                fm_b = np.mean([boot[((k, v), s, met)] for v in FOLDS], axis=0)
                e_b = boot[((k, "ens"), s, met)]
                rows.append(dict(model_key=k, model=E.SHORT[k], family=FAMILY[k], subset=s, metric=met,
                                 fold_mean=f.mean(), fold_sd=f.std(ddof=1),
                                 fold_values=";".join(f"{v:.6f}" for v in f),
                                 fold_mean_ci95_lo=ci(fm_b)[0], fold_mean_ci95_hi=ci(fm_b)[1],
                                 fold_ensemble=point[((k, "ens"), s, met)],
                                 fold_ensemble_ci95_lo=ci(e_b)[0], fold_ensemble_ci95_hi=ci(e_b)[1],
                                 n_valid_resamples=int(np.isfinite(e_b).sum())))
    return pd.DataFrame(rows)


def frozen_vs_finetuned(point, boot):
    def ft(k, s, met):   # fold mean: expected performance of one fine-tuned model
        return (np.mean([point[((k, v), s, met)] for v in FOLDS]),
                np.mean([boot[((k, v), s, met)] for v in FOLDS], axis=0))

    rows = []
    for k in E.TRANSFORMER_KEYS:
        for s in SUBSETS:
            for met in METRICS:
                fz, fzb = point[((k, "frozen"), s, met)], boot[((k, "frozen"), s, met)]
                fm, fmb = ft(k, s, met)
                en, enb = point[((k, "ens"), s, met)], boot[((k, "ens"), s, met)]
                rows.append(dict(model_key=k, model=E.SHORT[k], family=FAMILY[k], subset=s, metric=met,
                                 frozen=fz, frozen_ci95_lo=ci(fzb)[0], frozen_ci95_hi=ci(fzb)[1],
                                 finetuned_fold_mean=fm, finetuned_ci95_lo=ci(fmb)[0], finetuned_ci95_hi=ci(fmb)[1],
                                 gain=fm - fz, gain_ci95_lo=ci(fmb - fzb)[0], gain_ci95_hi=ci(fmb - fzb)[1],
                                 gain_p=pval(fmb - fzb), finetuned_fold_ensemble=en, gain_fold_ensemble=en - fz,
                                 gain_fold_ensemble_ci95_lo=ci(enb - fzb)[0],
                                 gain_fold_ensemble_ci95_hi=ci(enb - fzb)[1]))
    lt = pd.DataFrame(rows)
    for _, idx in lt.groupby(["subset", "metric"]).groups.items():
        lt.loc[idx, "gain_holm_p"] = holm(lt.loc[idx, "gain_p"])
    tests = []
    for s in STAINS:
        for keys in (E.FM_KEYS, E.VIT_KEYS):
            d = (np.mean([ft(k, s, "ba")[1] for k in keys], axis=0)
                 - np.mean([boot[((k, "frozen"), s, "ba")] for k in keys], axis=0))
            gain = np.mean([ft(k, s, "ba")[0] - point[((k, "frozen"), s, "ba")] for k in keys])
            tests.append(dict(stain=s, family=FAMILY[keys[0]], gain=gain, ci95_lo=ci(d)[0], ci95_hi=ci(d)[1],
                              p=pval(d)))
    st = pd.DataFrame(tests)
    st["holm_p"] = holm(st["p"])
    st["stars"] = st["holm_p"].map(stars)
    return lt, st


def example_glomeruli(test: pd.DataFrame, p_virchow2: np.ndarray) -> pd.DataFrame:
    """From the biopsy with the most glomeruli in its smallest stain x class cell, the glomerulus of each cell whose
    Virchow2 fold-ensemble probability is nearest the cell median."""
    m = test.assign(prob=p_virchow2)
    cells = m.groupby(["biopsy_id", "stain_name", "y_true"]).size().unstack(["stain_name", "y_true"], fill_value=0)
    cells = cells.reindex(columns=pd.MultiIndex.from_tuples([(s, c) for s in STAINS for c in (0, 1)]), fill_value=0)
    ok = cells[(cells > 0).all(axis=1)]
    bio = ok.min(axis=1).sort_values(ascending=False, kind="stable").index[0]
    rows = []
    for c in (0, 1):
        for s in STAINS:
            cell = m[(m["biopsy_id"] == bio) & (m["stain_name"] == s) & (m["y_true"] == c)].copy()
            med = cell["prob"].median()
            cell["dist"] = (cell["prob"] - med).abs()
            r = cell.sort_values(["dist", "patch_index"]).iloc[0]
            rows.append(dict(center=r["center_name"], stain=s, y_true=c,
                             class_name=("Non-proliferative", "Proliferative")[c], hdf5_index=int(r["patch_index"]),
                             virchow2_fold_ensemble_prob=r["prob"], cell_median_prob=med, n_in_cell=len(cell)))
    return pd.DataFrame(rows)


def main() -> None:
    if not HDF5_PATH.exists():
        print(f"{HDF5_PATH} not found: the stain tables need the stain of every glomerulus; skipped")
        return
    meta = load_meta()
    test = meta[meta["split"] == "test"].reset_index(drop=True)
    ff = FiveFold()
    ref = ff.frames[E.TRANSFORMER_KEYS[0]][0]
    if not (np.array_equal(ref["patch_index"], test["patch_index"])
            and np.array_equal(ref["y_true"], test["y_true"])):
        raise RuntimeError("five-fold predictions do not cover the held-out glomeruli in file order")
    preds = {}
    for k in E.ALL_KEYS:
        reps = np.vstack([p for _, p in ff.replicates(k)])
        preds.update({(k, v): reps[i] for i, v in enumerate(FOLDS)})
        preds[(k, "ens")] = reps.mean(0)
    for k, p in Parallel(n_jobs=8)(delayed(frozen_probe)(k, meta) for k in E.TRANSFORMER_KEYS):
        preds[(k, "frozen")] = p
    point, boot = evaluate(test, preds)
    write(metrics_by_stain(point, boot), "stain/metrics_by_stain.csv")
    lt, st = frozen_vs_finetuned(point, boot)
    write(lt, "stain/frozen_vs_finetuned_by_stain.csv")
    write(st, "stain/finetuning_gain_tests.csv")
    write(example_glomeruli(test, preds[("virchow2", "ens")]), "stain/example_glomeruli.csv")


if __name__ == "__main__":
    main()
