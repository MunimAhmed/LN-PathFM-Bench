"""Summary tables of the adaptation study (seven ways of adapting each FM, on its best development fold).

Inputs: runs/adaptation/runs/<fm>/<method>/fold<k>.json and *_heldout_predictions.csv.gz (LayerNorm, BitFit, LoRA,
DoRA); the frozen-encoder, partial and full fine-tuning arms reuse the benchmark depth-search checkpoints of the same
fold (runs/benchmark/metrics/depth_probe/, predictions/locked_test_eval/). frozen_vs_finetuned.csv also reads
results/benchmark/encoder_overview.csv and the full-data few-shot probe (runs/fewshot/metrics/).
Outputs (results/adaptation/): by_fm_and_strategy, summary, paired_differences (cluster bootstrap over the 12 held-out
biopsies, 2,000 resamples, seed 20260929), strategies_vs_trainable_parameters, frozen_vs_finetuned.

    python -m adaptation.summarize
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score

from benchmark.paths import RUN_DIR as BENCHMARK_DIR
from benchmark.summarize import write
from core import encoders as E
from core.paths import RESULTS_ROOT, study_dirs
from core.stats import as_published

RUN_DIR = study_dirs("adaptation")[0]
BEST_FOLD = Path(__file__).resolve().parent / "configs" / "best_fold.json"
METHODS = ("frozen", "partial", "full", "layernorm", "bitfit", "lora", "dora")   # table order
REUSED = ("frozen", "partial", "full")                                           # depth-search checkpoints
NEW, REFS = ("layernorm", "bitfit", "lora", "dora"), ("frozen", "partial", "full")
TABLE_LABEL = {"frozen": "Linear probing", "partial": "Partial FT (best depth)", "full": "Full FT",
               "layernorm": "LayerNorm-only", "bitfit": "BitFit", "lora": "LoRA", "dora": "DoRA"}
FIGURE_LABEL = {"frozen": "Frozen encoder + MLP head", "layernorm": "LayerNorm tuning", "bitfit": "BitFit",
                "lora": "LoRA", "dora": "DoRA", "partial": "Partial fine-tuning", "full": "Full fine-tuning"}
N_BOOT = 2000


def heldout_metrics(q: pd.DataFrame) -> dict:
    y, p = q["y_true"].to_numpy(int), q["prob_proliferative"].to_numpy(float)
    pred = (p >= 0.5).astype(int)
    return dict(ba=balanced_accuracy_score(y, pred), f1_macro=f1_score(y, pred, average="macro"),
                auroc=roc_auc_score(y, p), prolif_auprc=average_precision_score(y, p),
                sens_nonproliferative=recall_score(y, pred, pos_label=0),
                sens_proliferative=recall_score(y, pred, pos_label=1))


def load():
    """One record per (FM, method) on the FM's best fold, and the held-out predictions of each."""
    best = json.loads(BEST_FOLD.read_text())["fms"]
    recs, preds = [], {}
    for fm in E.FM_KEYS:
        k, n_total = int(best[fm]["best_fold"]), np.nan
        for m in METHODS:
            run = RUN_DIR / "runs" / fm / m / f"fold{k}.json"
            if m in REUSED and not run.exists():
                depth = {"frozen": 0, "partial": int(best[fm]["selected_depth"]), "full": int(best[fm]["n_blocks"])}[m]
                probe = json.loads((BENCHMARK_DIR / "metrics" / "depth_probe" / f"{fm}_d{depth}_inner.json").read_text())
                row = next(x for x in probe["inner_folds"] if int(x["inner_fold"]) == k)
                q = pd.read_csv(BENCHMARK_DIR / "predictions" / "locked_test_eval" / f"{fm}_d{depth}_inner{k}.csv.gz",
                                usecols=["patch_index", "biopsy_id", "y_true", "prob"])
                q = q.rename(columns={"prob": "prob_proliferative"})
                rec = dict(fm=fm, method=m, fold=k, source="existing 3-fold depth probe", unfrozen_blocks=depth,
                           n_trainable=int(row["n_trainable"]), n_total=np.nan, peak_mem_gib=np.nan,
                           train_hours=np.nan, micro_batch=int(probe.get("micro_batch", 32)),
                           best_epoch=int(row["best_epoch"]), epochs_run=np.nan, dev_ba=float(row["ba"]), job="")
            else:
                if not run.exists():
                    continue
                r = json.loads(run.read_text())
                q = pd.read_csv(run.with_name(run.stem + "_heldout_predictions.csv.gz"))
                rec = dict(fm=fm, method=m, fold=k, source="new run (run_adaptation.py)",
                           unfrozen_blocks=r.get("unfrozen_blocks"), n_trainable=r["n_trainable"],
                           n_total=r["n_total"], peak_mem_gib=r["peak_gpu_mem_allocated_gib"],
                           train_hours=r["train_seconds"] / 3600, micro_batch=r["micro_batch"],
                           best_epoch=r["best_epoch"], epochs_run=r["epochs_run"], dev_ba=r["development"]["ba"],
                           job=r.get("slurm_job_id"))
                if m == "layernorm":
                    n_total = r["n_total"]   # LayerNorm tuning adds no parameters: the size of the base model
            rec.update({f"heldout_{x}": v for x, v in heldout_metrics(q).items()}, alias_of="")
            recs.append(rec)
            preds[(fm, m, k)] = q
        for rec in recs:
            if rec["fm"] == fm and rec["method"] in REUSED:
                rec["n_total"] = n_total
    return pd.DataFrame(recs), preds


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fm in E.FM_KEYS:
        for m in METHODS:
            g = df[(df.fm == fm) & (df.method == m)]
            row = dict(fm=fm, model=E.NAME[fm], method=m, method_label=TABLE_LABEL[m], n_folds=len(g))
            if len(g):
                row.update(alias_of=g.alias_of.iloc[0], unfrozen_blocks=g.unfrozen_blocks.iloc[0],
                           n_trainable=int(g.n_trainable.iloc[0]),
                           pct_trainable=100 * g.n_trainable.iloc[0] / g.n_total.iloc[0],
                           micro_batch=",".join(map(str, sorted(set(g.micro_batch)))))
                for c in ("dev_ba", "heldout_ba", "heldout_f1_macro", "heldout_auroc", "heldout_prolif_auprc",
                          "heldout_sens_nonproliferative", "heldout_sens_proliferative",
                          "peak_mem_gib", "train_hours", "best_epoch", "epochs_run"):
                    row[f"{c}_mean"] = g[c].mean()
                    row[f"{c}_sd"] = g[c].std(ddof=1) if len(g) > 1 else np.nan
                row["jobs"] = ",".join(sorted(set(map(str, g.job))))
            rows.append(row)
    return pd.DataFrame(rows)


def _ba(y, p):
    pred = p >= 0.5
    s1 = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
    s0 = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
    return 0.5 * (s0 + s1)


def paired_differences(preds: dict) -> pd.DataFrame:
    """Held-out BA of each PEFT method minus each reference arm, with a biopsy-cluster bootstrap CI."""
    rng = np.random.default_rng(20260929)
    rows = []
    for fm in E.FM_KEYS:
        for new in NEW:
            for ref in REFS:
                folds = sorted(k for (f, m, k) in preds if f == fm and m == new and (fm, ref, k) in preds)
                if not folds:
                    rows.append(dict(fm=fm, method=new, reference=ref, n_folds=0))
                    continue
                base = preds[(fm, new, folds[0])]
                bio = base.biopsy_id.astype(str).to_numpy()
                bios = np.array(sorted(set(bio)))
                by_bio = {b: np.flatnonzero(bio == b) for b in bios}
                y = base.y_true.to_numpy()
                P = {(a, k): preds[(fm, a, k)].set_index("patch_index").loc[base.patch_index, "prob_proliferative"]
                     .to_numpy() for a in (new, ref) for k in folds}

                def diff(idx):
                    return np.mean([_ba(y[idx], P[(new, k)][idx]) - _ba(y[idx], P[(ref, k)][idx]) for k in folds])

                boots = np.empty(N_BOOT)
                for b in range(N_BOOT):
                    pick = rng.choice(bios, len(bios), replace=True)
                    boots[b] = diff(np.concatenate([by_bio[x] for x in pick]))
                lo, hi = np.percentile(boots, [2.5, 97.5])
                rows.append(dict(fm=fm, method=new, reference=ref, n_folds=len(folds), n_biopsies=len(bios),
                                 delta_ba=diff(np.arange(len(y))), ci_low=lo, ci_high=hi,
                                 p_boot_le0=float((boots <= 0).mean())))
    return pd.DataFrame(rows)


def strategies(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Per strategy over the 11 FMs: median trainable parameters, mean held-out BA and sensitivity, s.d. of BA."""
    a = as_published(per_fold)
    rows = []
    for m in ("frozen", "layernorm", "bitfit", "lora", "dora", "partial", "full"):
        g = a[a.method == m]
        rows.append(dict(method=FIGURE_LABEL[m], x=g.n_trainable.median(), y=g.heldout_ba.mean(),
                         sens=g.heldout_sens_proliferative.mean(), sd=g.heldout_ba.std()))
    return pd.DataFrame(rows)


def frozen_vs_finetuned() -> pd.DataFrame:
    """Full-data logistic-regression probe on frozen features against the five-fold fine-tuned BA."""
    from fewshot.summarize import logreg_ba
    probe = as_published(as_published(logreg_ba("full_linear"))).set_index("model_key")["ba_mean"]
    t = pd.read_csv(RESULTS_ROOT / "benchmark" / "encoder_overview.csv")
    t["family"] = t["family"].map(E.FAMILY_SHORT)
    t["model"] = t["model_key"].map(E.LABEL)
    t["frozen_ba"] = t["model_key"].map(probe)
    t = t.dropna(subset=["frozen_ba", "rec_1_mean"])
    return t[["model", "family", "frozen_ba", "ba_mean", "rec_1_mean", "parameters_m"]]


def main() -> None:
    df, preds = load()
    write(summary(df), "adaptation/summary.csv")
    write(df, "adaptation/by_fm_and_strategy.csv")
    write(paired_differences(preds), "adaptation/paired_differences.csv")
    write(strategies(df), "adaptation/strategies_vs_trainable_parameters.csv")
    write(frozen_vs_finetuned(), "adaptation/frozen_vs_finetuned.csv")


if __name__ == "__main__":
    main()
