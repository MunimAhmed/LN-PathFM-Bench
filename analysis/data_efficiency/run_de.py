"""Data efficiency: training on 10-75% of the training biopsies of one development fold.

Same recipe and one-fold design as the adaptation study: each model
uses its best development fold (of the 3 biopsy-grouped folds; highest validation BA at
the selected depth; adaptation/configs/best_fold.json for the FMs, the same rule
for the ImageNet ViTs). Only that fold's 44 training biopsies are subsampled; its 22
validation biopsies (early stopping, checkpoint choice) and the 12 locked held-out test
biopsies are unchanged.

Subsets: by biopsy, class-stratified (biopsies with / without proliferative glomeruli kept
in proportion), nested within a draw (10% c 25% c 50% c 75%); 2 draws at 10%, 1 otherwise.

Methods (built exactly as in adaptation.run_adaptation, settings in
adaptation/configs/methods.yaml):
  11 FMs   frozen (linear probe), partial (selected depth), full, lora, dora
  4 ViTs   partial (MAE ViT-B/L/H, DINOv2 ViT-g)
The 100% points are the existing best-fold runs (adaptation benchmark; depth probes).
No checkpoints are written (metrics + held-out predictions only).

    python -m data_efficiency.run_de lock
    python -m data_efficiency.run_de job --index N [--micro-batch 8]
    python -m data_efficiency.run_de status
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmark.paths import RUN_DIR as BENCHMARK_DIR
from core.paths import study_dirs

OUT, _ = study_dirs("data_efficiency")

SUBSET_PATH = OUT / "configs/subsets_bestfold.json"
BEST_FOLD_FM = Path(__file__).resolve().parents[1] / "adaptation/configs/best_fold.json"
PROBE = BENCHMARK_DIR / "metrics/depth_probe"
SEL = BENCHMARK_DIR / "hpo_logs/depth_selection.json"

FMS = ("uni2", "virchow2", "hoptimus", "midnight", "conch", "gpfm", "mstar", "phikon", "prov_gigapath", "hibou",
       "glopath")
REFS = ("vit_base_mae", "vit_large_baseline", "vit_huge_mae", "vit_giant_baseline")
FM_METHODS = ("frozen", "partial", "full", "lora", "dora")
SUBSETS = ((10, 0), (10, 1), (25, 0), (50, 0), (75, 0))   # (fraction %, draw)
SUBSET_SEED = 20261005
GIANTS = {"hoptimus", "midnight", "prov_gigapath", "vit_giant_baseline"}
# micro-batch 8 where micro-batch 32 ran out of memory before (adaptation-benchmark smoke, five-fold runs)
KNOWN_OOM_32 = {("hoptimus", "lora"), ("midnight", "lora"), ("uni2", "dora"), ("virchow2", "dora"),
                ("hoptimus", "dora"), ("prov_gigapath", "dora"), ("midnight", "dora")}

log = logging.getLogger("data_efficiency")


def selected_depth(model: str) -> int:
    return int(json.loads(SEL.read_text())["selected"][model]["selected_depth"])


def best_fold(model: str) -> int:
    if model in FMS:
        return int(json.loads(BEST_FOLD_FM.read_text())["fms"][model]["best_fold"])
    folds = json.loads((PROBE / f"{model}_d{selected_depth(model)}_inner.json").read_text())["inner_folds"]
    return int(max(folds, key=lambda f: (round(f["ba"], 12), -f["inner_fold"]))["inner_fold"])  # ties -> lower fold


# ------------------------------------------------------------------ subsets ----
def lock() -> None:
    from core.splits import load_index_table
    from benchmark.splits import load_locked_splits
    if SUBSET_PATH.exists():
        raise SystemExit(f"already locked: {SUBSET_PATH}")
    locked = load_locked_splits()
    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    stats = df.groupby("biopsy_id").y.agg(["size", "sum"])
    folds = []
    for k, inner in enumerate(locked["inner_folds"], start=1):
        train = [str(b) for b in inner["train_biopsies"]]
        val = {str(b) for b in inner["val_biopsies"]}
        pos = [b for b in train if stats.loc[b, "sum"] > 0]
        neg = [b for b in train if stats.loc[b, "sum"] == 0]
        subsets = []
        for draw in (0, 1):
            rng = np.random.default_rng([SUBSET_SEED, k, draw])
            pos_o, neg_o = list(rng.permutation(pos)), list(rng.permutation(neg))
            for frac, d in SUBSETS:
                if d != draw:
                    continue
                n = max(2, int(round(frac / 100 * len(train))))
                n_pos = min(len(pos_o), max(1, int(round(n * len(pos) / len(train)))))
                chosen = sorted(pos_o[:n_pos] + neg_o[:n - n_pos], key=int)
                g = stats.loc[chosen]
                assert g["sum"].sum() > 0 and (g["size"] - g["sum"]).sum() > 0, "subset lacks a class"
                assert set(chosen) <= set(train) and not set(chosen) & val
                subsets.append({"fraction": frac, "draw": draw, "n_biopsies": len(chosen),
                                "n_glomeruli": int(g["size"].sum()), "n_proliferative": int(g["sum"].sum()),
                                "train_biopsies": chosen})
        chain = [s for s in subsets if s["draw"] == 0]
        for a, b in zip(chain, chain[1:]):
            assert set(a["train_biopsies"]) <= set(b["train_biopsies"]), "subsets not nested"
        folds.append({"fold": k, "n_train_biopsies_full": len(train),
                      "n_train_glomeruli_full": int(stats.loc[train, "size"].sum()), "subsets": subsets})
    SUBSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUBSET_PATH.write_text(json.dumps({
        "protocol": "data efficiency on each model's best development fold",
        "seed": SUBSET_SEED, "subsets": SUBSETS, "unit": "biopsy",
        "stratification": "biopsies with vs without proliferative glomeruli", "nested_within_draw": True,
        "validation_and_test_unchanged": True, "best_fold": {m: best_fold(m) for m in FMS + REFS},
        "folds": folds}, indent=2))
    print(SUBSET_PATH)
    for f in folds:
        print(f["fold"], [(s["fraction"], s["draw"], s["n_biopsies"], s["n_glomeruli"], s["n_proliferative"])
                          for s in f["subsets"]])


# --------------------------------------------------------------------- jobs ----
def jobs() -> list[tuple]:
    """(method, model, fraction, draw); cheap and central runs first, giants' DoRA last."""
    out = []
    for frac, draw in SUBSETS:
        out += [("partial", m, frac, draw) for m in FMS + REFS]
        out += [(meth, m, frac, draw) for meth in ("frozen", "lora", "full") for m in FMS]
    out += [("dora", m, frac, draw) for frac, draw in SUBSETS for m in FMS]
    return out


def paths(method, model, frac, draw):
    stem = f"fold{best_fold(model)}_p{frac:03d}_d{draw}"
    return OUT / "runs" / method / model / f"{stem}.json", OUT / "predictions" / method / model / f"{stem}.csv.gz"


def default_micro(method: str, model: str) -> int:
    if (model, method) in KNOWN_OOM_32:
        return 8
    if model in GIANTS and (method == "full" or (method == "partial" and selected_depth(model) >= 20)):
        return 8
    return 32


def run(index: int, micro: int | None = None) -> Path:
    import core.protocol as P2
    import core.trainer as T
    from core.splits import indices_for_biopsies, load_index_table
    from benchmark import protocol as P
    from benchmark.paths import HDF5_PATH
    from benchmark.splits import load_locked_splits
    from main_utils.datasets_utils import HDF5Dataset
    from adaptation import run_adaptation as AB

    method, model, frac, draw = jobs()[index]
    out_json, out_pred = paths(method, model, frac, draw)
    if out_json.exists():
        log.info("skip existing %s", out_json); return out_json
    micro = micro or default_micro(method, model)
    effective = P.BATCH_SIZE * P.ACCUMULATION_STEPS
    assert effective % micro == 0
    P.BATCH_SIZE, P.ACCUMULATION_STEPS = micro, effective // micro
    P2.ACCUMULATION_STEPS = effective // micro

    fold = best_fold(model)
    locked = load_locked_splits()
    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    sub = json.loads(SUBSET_PATH.read_text())
    assert sub["best_fold"][model] == fold
    s = next(x for x in sub["folds"][fold - 1]["subsets"] if x["fraction"] == frac and x["draw"] == draw)
    bios = s["train_biopsies"]
    inner = locked["inner_folds"][fold - 1]
    assert set(bios) <= {str(b) for b in inner["train_biopsies"]}
    tr = indices_for_biopsies(df, bios); va = indices_for_biopsies(df, inner["val_biopsies"])
    test_bios = {str(b) for b in locked["test_biopsies"]}
    assert set(df.loc[df["index"].isin(np.r_[tr, va]), "biopsy_id"]).isdisjoint(test_bios), "held-out leak"
    y_tr = df.set_index("index").loc[tr, "y"].to_numpy()
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = HDF5Dataset(hdf5_file=str(HDF5_PATH), indices=df["index"].to_numpy(), transform=None, processor=None,
                          for_vision=False, cache_in_memory=P.CACHE_IN_MEMORY, label_names=["class"])
    cfg_ab = AB.load_cfg()
    spec, hp, run_cfg, prepared, info = AB.build(model, method, cfg_ab, device)
    if method == "partial" and model in REFS:   # AB.selected_depth reads the same depth_selection.json
        assert info["unfrozen_blocks"] == selected_depth(model)
    T.build_model = lambda *a, **k: prepared
    T.adamw_param_groups = AB.param_groups_factory(cfg_ab, method)
    t0 = time.time()
    try:
        res = T.train_one_split(spec, hp, run_cfg, dataset, tr, va, y_tr, device, epochs=P.HPO_MAX_EPOCHS,
                                patience=P.HPO_PATIENCE, seed=P.HPO_SEED)
    finally:
        T.build_model, T.adamw_param_groups = AB._BUILD_MODEL, AB._PARAM_GROUPS
    train_s = time.time() - t0
    best = res.pop("_model")
    y, logits = AB.logits_for(best, dataset, test_idx, run_cfg, spec, device)
    tab = df.set_index("index").loc[test_idx]
    assert np.array_equal(y.astype(int), tab["y"].to_numpy().astype(int)), "label mismatch"
    held = AB.heldout_metrics(y, logits)
    e = np.exp(logits - logits.max(1, keepdims=True)); prob = e[:, 1] / e.sum(1)
    out_pred.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"method": method, "model_key": model, "fold": fold, "fraction_pct": frac, "draw": draw,
                  "patch_index": test_idx, "biopsy_id": tab["biopsy_id"].to_numpy(), "y_true": y,
                  "prob": prob, "y_pred": (prob >= 0.5).astype(int)}).to_csv(out_pred, index=False)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "protocol": "data efficiency (best fold, benchmark recipe)", "method": method,
        "model_key": model, "display": spec["display"], "fold": fold, "fraction_pct": frac, "draw": draw,
        "unfrozen_blocks": info.get("unfrozen_blocks"), "method_config": cfg_ab["methods"].get(method),
        "train_biopsies": bios, "n_train_biopsies": len(bios), "n_train_glomeruli": int(len(tr)),
        "n_train_proliferative": int(y_tr.sum()), "n_val_glomeruli": int(len(va)), "micro_batch": micro,
        "accumulation_steps": effective // micro, "effective_batch": effective, "best_epoch": res["best_epoch"],
        "epochs_run": len(res["history"]),
        "n_trainable": int(sum(p.numel() for p in best.parameters() if p.requires_grad)),
        "train_seconds": train_s, "validation": {k: float(v) for k, v in res["val_metrics"].items()},
        "test": held, "history": res["history"], "hp": hp, "test_used_for_selection": False, "checkpoint": None,
        "slurm_job_id": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "host": os.uname().nodename,
    }, indent=2, default=float))
    log.info("DE %s %s fold%d %d%% d%d: val BA=%.4f test BA=%.4f (%.0fs)", method, model, fold, frac, draw,
             res["val_metrics"]["ba"], held["ba"], train_s)
    T.release_run(res)
    return out_json


def status() -> None:
    js = jobs()
    by = {}
    for j in js:
        by.setdefault(j[0], [0, 0]); by[j[0]][1] += 1; by[j[0]][0] += paths(*j)[0].exists()
    print(f"{sum(a for a, _ in by.values())}/{len(js)} done", {k: f"{a}/{b}" for k, (a, b) in by.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lock"); sub.add_parser("status")
    j = sub.add_parser("job"); j.add_argument("--index", type=int, required=True)
    j.add_argument("--micro-batch", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.cmd == "lock":
        lock()
    elif a.cmd == "status":
        status()
    else:
        print(run(a.index, a.micro_batch))


if __name__ == "__main__":
    main()
