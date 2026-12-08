"""Aggregate few-shot metrics into tables (the figures are drawn by analysis/figures).

run_summarize   per-model mean tables in runs/fewshot/tables/ (python -m fewshot summarize)
main            results/fewshot/patch_shot_logreg.csv: logistic regression on k frozen-feature glomeruli per class,
                mean, s.d. and t-based 95% CI over the 10 draws, for the 16 transformers
                (python -m fewshot.summarize)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from core import encoders as E
from core.paths import RESULTS_ROOT
from core.protocol import models_by_key

from . import protocol as P
from .paths import RUN_DIR, ensure_dirs, metrics_path


def _rows() -> pd.DataFrame:
    recs = []
    for key in P.FEWSHOT_MODELS:
        path = metrics_path(key)
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        for row in rec["rows"]:
            recs.append(row)
    if not recs:
        return pd.DataFrame()
    return pd.DataFrame(recs)


def _mean_table(df: pd.DataFrame, regime: str) -> pd.DataFrame:
    err = df["error"] if "error" in df.columns else None
    ok = df["error"].isna() | (df["error"].astype(str).isin(["None", "nan", ""])) if err is not None else True
    sub = df[(df["regime"] == regime) & ok]
    if sub.empty:
        return sub
    spec = models_by_key()
    g = (
        sub.groupby(["model_key", "clf", "k"], dropna=False)
        .agg(
            n=("ba", "count"),
            ba_mean=("ba", "mean"),
            ba_std=("ba", "std"),
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            auprc_mean=("prolif_auprc", "mean"),
            auprc_std=("prolif_auprc", "std"),
            f1_mean=("prolif_f1", "mean"),
            f1_std=("prolif_f1", "std"),
            aurc_mean=("aurc", "mean"),
            aurc_std=("aurc", "std"),
        )
        .reset_index()
    )
    g["display"] = g["model_key"].map(lambda k: spec.get(k, {}).get("display", k))
    g["category"] = g["model_key"].map(lambda k: spec.get(k, {}).get("category", ""))
    return g.sort_values(["clf", "k", "ba_mean"], ascending=[True, True, False])


def run_summarize() -> dict:
    ensure_dirs()
    df = _rows()
    tables = RUN_DIR / "tables"
    if df.empty:
        return {"n_models": 0, "n_rows": 0}
    if "error" not in df.columns:
        df["error"] = None
    df.to_csv(tables / "fewshot_all_draws.csv", index=False)
    patch = _mean_table(df, "patch_shot")
    biopsy = _mean_table(df, "biopsy_shot")
    full = _mean_table(df, "full_linear")
    patch.to_csv(tables / "fewshot_patch_mean.csv", index=False)
    biopsy.to_csv(tables / "fewshot_biopsy_mean.csv", index=False)
    full.to_csv(tables / "fewshot_full_linear_mean.csv", index=False)
    n_models = int(df["model_key"].nunique())
    summary = {
        "n_models": n_models,
        "n_expected": len(P.FEWSHOT_MODELS),
        "n_rows": int(len(df)),
        "protocol": P.PROTOCOL_NOTE,
    }
    (RUN_DIR / "reports" / "fewshot_summary.json").write_text(json.dumps(summary, indent=2))
    return summary



def t_interval(mean: float, sd: float, n: int, alpha: float = 0.95):
    if n < 2 or not np.isfinite(sd):
        return mean, mean
    half = float(stats.t.ppf(1.0 - (1.0 - alpha) / 2.0, n - 1)) * sd / np.sqrt(n)
    return mean - half, mean + half


def logreg_ba(regime: str) -> pd.DataFrame:
    """BA of the logistic-regression classifier per transformer and shot count: mean, s.d. and 95% CI over draws."""
    df = _rows()
    df = df[(df["clf"] == "logreg") & (df["regime"] == regime) & df["error"].isna()]
    rows = []
    for key in E.TRANSFORMER_KEYS:
        for k, g in df[df["model_key"] == key].groupby("k", sort=False):
            ba = pd.to_numeric(g["ba"], errors="coerce").dropna().to_numpy(dtype=float)
            mean, sd = float(ba.mean()), float(ba.std(ddof=1)) if len(ba) > 1 else float("nan")
            lo, hi = t_interval(mean, sd if len(ba) > 1 else 0.0, len(ba))
            rows.append(dict(model_key=key, model=E.LABEL[key], family=E.FAMILY_SHORT[E.FAMILY[key]], k=k,
                             ba_mean=mean, ba_sd=sd, ba_ci95_lo=lo, ba_ci95_hi=hi, n_draws=len(ba)))
    return pd.DataFrame(rows)


def main() -> None:
    t = logreg_ba("patch_shot")
    t["glomeruli_per_class"] = t["k"].astype(int)
    t = t.sort_values("glomeruli_per_class", kind="stable")
    t = t.iloc[np.argsort(t["model_key"].map(E.TRANSFORMER_KEYS.index).to_numpy(), kind="stable")]
    out = RESULTS_ROOT / "fewshot" / "patch_shot_logreg.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    t[["model", "family", "glomeruli_per_class", "ba_mean", "ba_sd", "ba_ci95_lo", "ba_ci95_hi", "n_draws"]].to_csv(
        out, index=False)
    print(f"fewshot/patch_shot_logreg.csv: {len(t)} rows")


if __name__ == "__main__":
    main()
