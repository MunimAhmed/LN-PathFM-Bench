"""Cost tables of the paper from the efficiency measurements (run efficiency.analyze first).

Inputs: runs/efficiency/tables/efficiency_summary.csv, training_cost.csv, ensemble_cost.csv (efficiency.analyze) and
results/ensembles/voting_ensembles.csv.
Outputs (results/cost/): efficiency_summary and training_cost (as measured), accuracy_vs_throughput (with the Pareto
frontier of throughput and BA), ensemble_cost (BA against inference time relative to one Virchow2 model),
time_per_biopsy.

    python -m efficiency.summarize
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from benchmark.summarize import write
from core.paths import RESULTS_ROOT, study_dirs

TAB = study_dirs("efficiency")[0] / "tables"


def pareto(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indices of the models not beaten on both throughput x and accuracy y."""
    on = np.array([not np.any((y >= y[i]) & (x >= x[i]) & ((y > y[i]) | (x > x[i]))) for i in range(len(x))])
    return np.where(on)[0]


def accuracy_vs_throughput(s: pd.DataFrame) -> pd.DataFrame:
    d = s.dropna(subset=["throughput_b32_fp16"]).reset_index(drop=True)
    out = d[["model", "family", "parameters_m", "balanced_accuracy", "balanced_accuracy_sd",
             "throughput_b32_fp16"]].copy()
    front = pareto(d.throughput_b32_fp16.to_numpy(float), 100 * d.balanced_accuracy.to_numpy(float))
    out["pareto_frontier"] = np.isin(np.arange(len(d)), front)
    return out


def ensemble_cost(s: pd.DataFrame, ens: pd.DataFrame, voting: pd.DataFrame) -> pd.DataFrame:
    """BA (%) and inference cost (one Virchow2 model = 1) of one Virchow2 model (+- s.d. over folds), its fold
    ensemble, and the top-k FM soft votes with the paired 95% CI of their difference from the fold ensemble."""
    v = voting[voting.rule.isin(["single", "soft vote"])].set_index("k")
    v2 = s.set_index("model_key").loc["virchow2"]
    one = 1000.0 / v2.throughput_b32_fp16
    ref = 100 * v.loc[1, "ba"]
    rows = [dict(label="Virchow2", n=1, ba=100 * v2.balanced_accuracy,
                 lo=100 * (v2.balanced_accuracy - v2.balanced_accuracy_sd),
                 hi=100 * (v2.balanced_accuracy + v2.balanced_accuracy_sd), cost=1.0, kind="single", sig=False),
            dict(label="Virchow2 fold ensemble", n=5, ba=ref, lo=np.nan, hi=np.nan, cost=5.0, kind="ref", sig=False)]
    for _, e in ens[ens.k >= 3].sort_values("k").iterrows():
        r = v.loc[int(e.k)]
        sig = bool(r.ci95_hi < 0)
        rows.append(dict(label=f"Top-{int(e.k)} FMs" + ("*" if sig else ""), n=5 * int(e.k), ba=100 * r.ba,
                         lo=ref + 100 * r.ci95_lo, hi=ref + 100 * r.ci95_hi,
                         cost=5.0 * e.ms_per_image_fp16_b32 / one, kind="fm", sig=sig))
    return pd.DataFrame(rows)


def main() -> None:
    s = pd.read_csv(TAB / "efficiency_summary.csv")
    out = RESULTS_ROOT / "cost"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("efficiency_summary.csv", "training_cost.csv"):
        shutil.copyfile(TAB / name, out / name)
        print(f"cost/{name}: copied")
    write(accuracy_vs_throughput(s), "cost/accuracy_vs_throughput.csv")
    write(ensemble_cost(s, pd.read_csv(TAB / "ensemble_cost.csv"),
                        pd.read_csv(RESULTS_ROOT / "ensembles" / "voting_ensembles.csv")), "cost/ensemble_cost.csv")
    d = s.sort_values("balanced_accuracy", ascending=False)
    write(d[["model", "family", "balanced_accuracy", "seconds_per_biopsy_gpu", "seconds_per_biopsy_cpu"]],
          "cost/time_per_biopsy.csv")


if __name__ == "__main__":
    main()
