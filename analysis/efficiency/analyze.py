"""Tables of the computational-cost study.

    python -m efficiency.analyze

Reads runs/efficiency/runs/{gpu,cpu}/<key>.json (run_eff.py), the five-fold held-out balanced accuracy
(results/benchmark/encoder_overview.csv), the voting ensembles (results/ensembles/voting_ensembles.csv) and the
CNN training records (M5). Writes runs/efficiency/tables/:
  efficiency_gpu_long.csv      every M1 setting (model x precision x batch)
  efficiency_summary.csv       one row per model (primary quantities, time per biopsy, Pareto flags)
  training_cost.csv            M5, per model (mean / s.d. over folds) and training_cost_per_fold.csv
  ensemble_cost.csv            top-k FM ensembles relative to Virchow2
  stats.json                   Spearman correlations, reproduction check, hardware
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from core.paths import METRICS_ROOT, RESULTS_ROOT
from efficiency.run_eff import BENCHMARK_DIR, CNNS, MODELS, OUT, TRANSFORMERS

TAB = OUT / "tables"
RESULTS = RESULTS_ROOT


def biopsy_sizes() -> pd.Series:
    """Glomeruli per biopsy over the 78 cohort biopsies (development + held-out)."""
    from core.splits import load_index_table
    df = load_index_table()
    return df.groupby(df["biopsy_id"].astype(str)).size()


# Time per biopsy is given for the median cohort biopsy; time scales linearly with the number of glomeruli,
# so the interquartile range of biopsy sizes is reported as a multiplier (biopsies differ in size).
SIZES = biopsy_sizes()
GLOM_PER_BIOPSY = float(SIZES.median())
FAMILY_ORDER = ("Pathology foundation model", "Natural-image ViT", "ImageNet CNN")


def load_runs(arm: str) -> dict:
    d = OUT / "runs" / arm
    return {m: json.loads((d / f"{m}.json").read_text()) for m in MODELS if (d / f"{m}.json").exists()}


def gpu_long(gpu: dict) -> pd.DataFrame:
    rows = []
    for m, r in gpu.items():
        for t in r["timing"]:
            rows.append({"model_key": m, "precision": t["precision"], "batch": t["batch"], "status": t["status"],
                         "ms_per_image": t.get("ms_per_image"), "images_per_second": t.get("images_per_second"),
                         "ms_per_batch_median": t.get("ms_per_batch_median"),
                         "ms_per_batch_min": t.get("ms_per_batch_min"), "ms_per_batch_max": t.get("ms_per_batch_max"),
                         "peak_alloc_gib": t.get("peak_alloc_gib")})
    return pd.DataFrame(rows)


def pick(long: pd.DataFrame, m: str, prec: str, batch: int, col: str):
    r = long[(long.model_key == m) & (long.precision == prec) & (long.batch == batch) & (long.status == "ok")]
    return float(r[col].iloc[0]) if len(r) else np.nan


def pareto(ba: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """True where no other model has higher-or-equal BA at lower-or-equal cost (one strictly)."""
    on = np.zeros(len(ba), bool)
    for i in range(len(ba)):
        if not np.isfinite(cost[i]):
            continue
        dom = (ba >= ba[i]) & (cost <= cost[i]) & ((ba > ba[i]) | (cost < cost[i]))
        on[i] = not dom.any()
    return on


# ------------------------------------------------------------------- M5 ----
# matched on the message text, whatever the logger name
_EPOCH = re.compile(r"^(\S+ \S+),\d+ INFO [\w.]+: \[(\w+)\] epoch (\d+)/\d+")
_READY = re.compile(r"^(\S+ \S+),\d+ INFO [\w.]+: \[(\w+)\] last-N=")
_DONE = re.compile(r"^(\S+ \S+),\d+ INFO [\w.]+: 5-fold (\w+) d(\d+) fold(\d+) val BA")


def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def transformer_training() -> list:
    """Per completed five-fold run: seconds per epoch (median interval between epoch lines; the
    first epoch is timed from the model-ready line), epochs, and train seconds (ready -> done)."""
    out = []
    for log in sorted((BENCHMARK_DIR / "execution_logs").glob("fivefold_*.log")):
        ready, epochs = None, []
        for ln in log.read_text(errors="replace").splitlines():
            if (mt := _READY.match(ln)):
                ready, epochs = _ts(mt.group(1)), []
            elif (mt := _EPOCH.match(ln)):
                epochs.append(_ts(mt.group(1)))
            elif (mt := _DONE.match(ln)) and ready is not None and epochs:
                t = [ready] + epochs
                iv = np.diff([x.timestamp() for x in t])
                out.append({"model_key": mt.group(2), "fold": int(mt.group(4)), "log": log.name,
                            "seconds_per_epoch": float(np.median(iv)), "epochs": len(epochs),
                            "train_seconds": (_ts(mt.group(1)) - ready).total_seconds()})
                ready, epochs = None, []
    df = pd.DataFrame(out)
    # a requeued task can log one fold twice; keep the last completed run
    return df.drop_duplicates(["model_key", "fold"], keep="last").to_dict("records")


def cnn_training() -> list:
    out = []
    for m in CNNS:
        for f in sorted((METRICS_ROOT / f"default_config_{m}_grouped").glob(f"default_config_training_dict_{m}_grouped_fold*.json")):
            d = json.loads(f.read_text())
            et = np.asarray(d["epoch_times"], float)
            out.append({"model_key": m, "fold": int(re.search(r"fold(\d+)", f.name).group(1)), "log": f.name,
                        "seconds_per_epoch": float(np.median(et)), "epochs": int(d["num_epochs_trained"]),
                        "train_seconds": float(et.sum())})
    return out


def training_cost() -> tuple[pd.DataFrame, pd.DataFrame]:
    per = pd.DataFrame(transformer_training() + cnn_training())
    per = per[per.model_key.isin(MODELS)]
    per["gpu_hours"] = per["train_seconds"] / 3600
    micro = {}
    for f in (BENCHMARK_DIR / "metrics/fivefold").glob("*_fold*.json"):
        d = json.loads(f.read_text())
        micro[(d["model_key"], int(d["fold"]))] = d.get("micro_batch")
    per["micro_batch"] = [micro.get((m, k), 32) for m, k in zip(per.model_key, per.fold)]
    agg = per.groupby("model_key").agg(n_folds=("fold", "nunique"), seconds_per_epoch=("seconds_per_epoch", "median"),
                                       epochs_mean=("epochs", "mean"), epochs_sd=("epochs", "std"),
                                       gpu_hours_mean=("gpu_hours", "mean"), gpu_hours_sd=("gpu_hours", "std"),
                                       gpu_hours_total=("gpu_hours", "sum"),
                                       micro_batch=("micro_batch", "max")).reset_index()
    return per, agg


# ----------------------------------------------------------------- main ----
def main() -> None:
    for need in (RESULTS / "benchmark/encoder_overview.csv", RESULTS / "ensembles/voting_ensembles.csv"):
        if not need.exists():
            raise SystemExit(f"{need} not found: write the benchmark and ensemble summary tables first")
    TAB.mkdir(parents=True, exist_ok=True)
    gpu, cpu = load_runs("gpu"), load_runs("cpu")
    t3 = pd.read_csv(RESULTS / "benchmark/encoder_overview.csv").rename(
        columns={"ba_mean": "balanced_accuracy", "ba_sd": "balanced_accuracy_sd"})
    long = gpu_long(gpu)
    long.to_csv(TAB / "efficiency_gpu_long.csv", index=False)

    rows = []
    for _, r in t3.iterrows():
        m = r.model_key
        g, c = gpu.get(m), cpu.get(m)
        row = {"model_key": m, "model": r.model, "family": r.family, "architecture": r.architecture,
               "balanced_accuracy": r.balanced_accuracy, "balanced_accuracy_sd": r.balanced_accuracy_sd,
               # encoder size as reported (Supplementary Table S2); the loaded CONCH object also holds its text tower
               "parameters_m": r.parameters_m, "parameters_loaded_m": (g["n_parameters"] / 1e6) if g else np.nan,
               "input_size": g["input_size"] if g else (448 if m == "conch" else 224)}
        if g:
            row["gflops_per_image"] = g["flops"].get("gflops_per_image")
            row["weights_gib"] = g["weights_alloc_gib"]
            for prec in ("fp32", "fp16"):
                row[f"latency_ms_b1_{prec}"] = pick(long, m, prec, 1, "ms_per_image")
                for b in (32, 128):
                    row[f"throughput_b{b}_{prec}"] = pick(long, m, prec, b, "images_per_second")
                    row[f"peak_gib_b{b}_{prec}"] = pick(long, m, prec, b, "peak_alloc_gib")
            e = g["end_to_end"]
            row["e2e_images_per_second"] = e["images_per_second"]
            row["e2e_agreement"] = e["reproduction"]["agreement_thresholded"]
            row["e2e_max_abs_dprob"] = e["reproduction"]["max_abs_dprob"]
        if c:
            row["cpu_latency_ms_b1"] = next(t["ms_per_image"] for t in c["timing"] if t["batch"] == 1)
            row["cpu_throughput_b16"] = next(t["images_per_second"] for t in c["timing"] if t["batch"] == 16)
        rows.append(row)
    s = pd.DataFrame(rows)
    for col, src in (("seconds_per_biopsy_gpu", "throughput_b32_fp16"), ("seconds_per_biopsy_e2e", "e2e_images_per_second"),
                     ("seconds_per_biopsy_cpu", "cpu_throughput_b16")):
        s[col] = GLOM_PER_BIOPSY / s[src] if src in s else np.nan
    ba = s.balanced_accuracy.to_numpy()
    if "gflops_per_image" in s:
        s["pareto_gflops"] = pareto(ba, s.gflops_per_image.to_numpy(float))
        s["pareto_gpu_time"] = pareto(ba, 1 / s.throughput_b32_fp16.to_numpy(float))
    if "cpu_throughput_b16" in s:
        s["pareto_cpu_time"] = pareto(ba, 1 / s.cpu_throughput_b16.to_numpy(float))
    s.to_csv(TAB / "efficiency_summary.csv", index=False)

    per, agg = training_cost()
    per.to_csv(TAB / "training_cost_per_fold.csv", index=False)
    agg = t3[["model_key", "model", "family"]].merge(agg, on="model_key", how="left")
    agg.to_csv(TAB / "training_cost.csv", index=False)

    # ensembles: members run one after another
    ens = pd.read_csv(RESULTS / "ensembles/voting_ensembles.csv")
    ens = ens[ens.rule.isin(["single", "soft vote"])]   # k = 1: the Virchow2 fold ensemble (reference)
    key_of = dict(zip(s.model, s.model_key))
    erow = []
    ref = s.set_index("model_key").loc["virchow2"]
    for _, e in ens.iterrows():
        mem = [key_of[x.strip()] for x in e.members.split(",")]
        sub = s.set_index("model_key").loc[mem]
        gfl = float(sub.gflops_per_image.sum()) if "gflops_per_image" in sub else np.nan
        tms = float((1000 / sub.throughput_b32_fp16).sum()) if "throughput_b32_fp16" in sub else np.nan
        erow.append({"ensemble": e.ensemble, "k": int(e.k), "members": e.members, "ba_heldout_soft_vote": e.ba,
                     "delta_ba_vs_virchow2": e.delta_vs_reference, "gflops_per_image": gfl,
                     "gflops_x_virchow2": gfl / ref.gflops_per_image if "gflops_per_image" in ref else np.nan,
                     "ms_per_image_fp16_b32": tms,
                     "time_x_virchow2": tms / (1000 / ref.throughput_b32_fp16) if "throughput_b32_fp16" in ref else np.nan,
                     "parameters_m": float(sub.parameters_m.sum())})
    pd.DataFrame(erow).to_csv(TAB / "ensemble_cost.csv", index=False)

    stats = {"n_gpu": len(gpu), "n_cpu": len(cpu), "glomeruli_per_biopsy": GLOM_PER_BIOPSY,
             "biopsy_sizes_78": {"median": float(SIZES.median()), "p25": float(SIZES.quantile(0.25)),
                                 "p75": float(SIZES.quantile(0.75)), "min": int(SIZES.min()), "max": int(SIZES.max()),
                                 "n_biopsies": int(len(SIZES))}}
    if "gflops_per_image" in s:
        for name, sub in (("all", s), ("fms", s[s.family == FAMILY_ORDER[0]])):
            for cost in ("gflops_per_image", "throughput_b32_fp16"):
                ok = sub[[cost, "balanced_accuracy"]].dropna()
                if len(ok) >= 4:
                    rho, p = spearmanr(ok[cost], ok.balanced_accuracy)
                    stats[f"spearman_ba_{cost}_{name}"] = {"rho": float(rho), "p": float(p), "n": int(len(ok))}
        tr = s[s.model_key.isin(TRANSFORMERS)]
        stats["reproduction_transformers_min_agreement"] = float(tr.e2e_agreement.min())
        stats["reproduction_transformers_all_met"] = bool((tr.e2e_agreement >= 0.995).all())
    any_g = next(iter(gpu.values()), None)
    any_c = next(iter(cpu.values()), None)
    stats["gpu_env"] = sorted({json.dumps(r["env"].get("gpu")) + " @ " + r["env"]["host"] for r in gpu.values()})
    stats["gpu_jobs"] = sorted({str(r["env"].get("slurm_job_id")) for r in gpu.values()})
    stats["cpu_env"] = sorted({str(r["env"].get("cpu_model")) + " @ " + r["env"]["host"] for r in cpu.values()})
    stats["software"] = {k: any_g["env"].get(k) for k in ("torch", "cuda", "cudnn", "nvidia_smi")} if any_g else None
    stats["cpu_threads"] = any_c["timing"][0]["threads"] if any_c else None
    (TAB / "stats.json").write_text(json.dumps(stats, indent=2))
    print(s[["model", "gflops_per_image", "latency_ms_b1_fp16", "throughput_b32_fp16", "cpu_latency_ms_b1"]]
          .to_string(index=False) if "gflops_per_image" in s else "no GPU runs yet")
    print(agg[["model", "n_folds", "seconds_per_epoch", "gpu_hours_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
