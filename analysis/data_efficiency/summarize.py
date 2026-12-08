"""Summary tables of the data-efficiency study (training on 10-100% of the development biopsies, best fold).

Inputs: runs/data_efficiency/runs/<method>/<model>/*.json and predictions/ (10-75%), configs/subsets_bestfold.json;
the 100% points come from the adaptation study (results/adaptation/by_fm_and_strategy.csv and its predictions) for
the FMs and from the benchmark depth search (runs/benchmark/) for the natural-image ViTs.
Outputs (results/data_efficiency/):
  all_runs                      one row per run, with a biopsy-bootstrap 95% CI of held-out BA (1,000 resamples)
  ba_by_model_method_fraction   mean held-out BA per model, method and training fraction
  data_needed_95pct_and_auc     smallest fraction reaching 95% of the full-data BA; normalised area over log biopsies
  training_history              per-epoch validation BA and training loss of the first draw (four models)

    python -m data_efficiency.summarize
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from adaptation.summarize import RUN_DIR as ADAPT_DIR
from benchmark.paths import RUN_DIR as BENCHMARK_DIR
from benchmark.summarize import write
from core import encoders as E
from core.paths import RESULTS_ROOT
from data_efficiency.run_de import OUT, REFS, SUBSET_PATH, best_fold, selected_depth

FR = [10, 25, 50, 75, 100]
NBIO = {10: 4, 25: 11, 50: 22, 75: 33, 100: 44}   # training biopsies at each fraction
METHODS = ("frozen", "lora", "dora", "partial", "full")
HISTORY_MODELS = ("virchow2", "conch", "uni2", "vit_huge_mae")


def bootstrap_ci(pred: pd.DataFrame, n=1000, seed=0):
    """95% biopsy-cluster bootstrap CI of held-out balanced accuracy."""
    rng = np.random.default_rng(seed)
    g = pred.assign(tp=(pred.y_true == 1) & (pred.y_pred == 1), tn=(pred.y_true == 0) & (pred.y_pred == 0),
                    pos=pred.y_true == 1, neg=pred.y_true == 0).groupby("biopsy_id")[["tp", "tn", "pos", "neg"]].sum()
    a = g.to_numpy(dtype=float)
    s = a[rng.integers(0, len(a), (n, len(a)))].sum(axis=1)   # tp, tn, pos, neg per resample
    ok = (s[:, 2] > 0) & (s[:, 3] > 0)
    return np.percentile(0.5 * (s[ok, 0] / s[ok, 2] + s[ok, 1] / s[ok, 3]), [2.5, 97.5])


def load() -> pd.DataFrame:
    rows = []
    for f in sorted((OUT / "runs").glob("*/*/*.json")):
        d = json.loads(f.read_text())
        t = d["test"]
        pred = pd.read_csv((OUT / "predictions" / f.relative_to(OUT / "runs")).with_suffix(".csv.gz"))
        rows.append(dict(model=d["model_key"], method=d["method"], fold=d["fold"], frac=d["fraction_pct"],
                         draw=d["draw"], n_bio=d["n_train_biopsies"], n_glom=d["n_train_glomeruli"],
                         n_prolif=d["n_train_proliferative"], ba=t["ba"], auroc=t["auroc"], f1=t["f1_macro"],
                         rec1=t["sens_proliferative"], rec0=t["sens_nonproliferative"],
                         train_min=d["train_seconds"] / 60, best_epoch=d["best_epoch"],
                         pred=pred[["biopsy_id", "y_true", "y_pred"]], source="data-efficiency run"))
    for r in pd.read_csv(RESULTS_ROOT / "adaptation" / "by_fm_and_strategy.csv").itertuples():
        if r.method not in METHODS:
            continue
        if r.method in ("lora", "dora"):
            p = pd.read_csv(ADAPT_DIR / f"runs/{r.fm}/{r.method}/fold{r.fold}_heldout_predictions.csv.gz")
            p["y_pred"] = (p.prob_proliferative >= 0.5).astype(int)
        else:
            p = pd.read_csv(BENCHMARK_DIR / f"predictions/locked_test_eval/{r.fm}_d{int(r.unfrozen_blocks)}_inner{r.fold}.csv.gz")
            p["y_pred"] = (p.prob >= 0.5).astype(int)
        rows.append(dict(model=r.fm, method=r.method, fold=r.fold, frac=100, draw=0, n_bio=44, ba=r.heldout_ba,
                         auroc=r.heldout_auroc, f1=r.heldout_f1_macro, rec1=r.heldout_sens_proliferative,
                         rec0=r.heldout_sens_nonproliferative, pred=p[["biopsy_id", "y_true", "y_pred"]],
                         source="adaptation benchmark (best fold)"))
    for m in REFS:
        k, dep = best_fold(m), selected_depth(m)
        rec = json.loads((BENCHMARK_DIR / f"metrics/locked_test_eval/{m}_d{dep}_locked_test.json").read_text())
        x = next(i for i in rec["inner_folds"] if i["inner_fold"] == k)
        p = pd.read_csv(BENCHMARK_DIR / f"predictions/locked_test_eval/{m}_d{dep}_inner{k}.csv.gz")
        p["y_pred"] = (p.prob >= 0.5).astype(int)
        rows.append(dict(model=m, method="partial", fold=k, frac=100, draw=0, n_bio=44, ba=x["ba"], auroc=x["auroc"],
                         f1=x["f1_macro"], rec1=x["rec_1"], rec0=x["rec_0"], pred=p[["biopsy_id", "y_true", "y_pred"]],
                         source="depth probe (best fold)"))
    df = pd.DataFrame(rows)
    for col in ("n_glom", "n_prolif"):
        df[col] = df[col].astype(float)
    full = {f["fold"]: f["n_train_glomeruli_full"] for f in json.loads(SUBSET_PATH.read_text())["folds"]}
    df.loc[df.frac == 100, "n_glom"] = df.loc[df.frac == 100, "fold"].map(full)
    cis = [bootstrap_ci(p) for p in df.pred]
    df["ba_lo"], df["ba_hi"] = [c[0] for c in cis], [c[1] for c in cis]
    return df


def data_needed(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, meth), r in T.iterrows():
        need = next(f for f in FR if r[f] >= 0.95 * r[100])
        x, y = np.log([NBIO[f] for f in FR]), r[FR].to_numpy()
        rows.append(dict(model=m, method=meth, display=E.NAME[m], ba_100=r[100], fraction_for_95pct=need,
                         biopsies_for_95pct=NBIO[need], normalised_auc_logx=float(np.trapezoid(y, x) / (x[-1] - x[0])),
                         **{f"pct_of_full_{f}": r[f] / r[100] * 100 for f in FR[:-1]}))
    return pd.DataFrame(rows)


def training_history() -> pd.DataFrame:
    rows = []
    for f in sorted((OUT / "runs" / "partial").glob("*/*.json")):
        d = json.loads(f.read_text())
        if d["model_key"] in HISTORY_MODELS and d["draw"] == 0:
            rows += [dict(model=d["model_key"], frac=d["fraction_pct"], epoch=h["epoch"], ba=h["ba"],
                          train_loss=h["train_loss"]) for h in d["history"]]
    return pd.DataFrame(rows).sort_values(["model", "frac", "epoch"])


def main() -> None:
    df = load()
    T = df.groupby(["model", "method", "frac"])["ba"].mean().unstack("frac")[FR]
    write(df.drop(columns="pred").sort_values(["method", "model", "frac", "draw"]), "data_efficiency/all_runs.csv")
    out = T.copy()
    out.index = out.index.set_levels([[E.NAME[m] for m in out.index.levels[0]], out.index.levels[1]])
    path = RESULTS_ROOT / "data_efficiency" / "ba_by_model_method_fraction.csv"
    out.round(4).to_csv(path)
    print(f"data_efficiency/{path.name}: {len(out)} rows")
    write(data_needed(T).round(4), "data_efficiency/data_needed_95pct_and_auc.csv")
    write(training_history(), "data_efficiency/training_history.csv")


if __name__ == "__main__":
    main()
