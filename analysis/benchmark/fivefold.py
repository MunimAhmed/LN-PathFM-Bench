"""Five-fold models of every encoder at its selected depth.

Split: 5 biopsy-grouped, class-stratified folds of the 66 development biopsies, built
with the same function and seed as the 3 inner folds (_grouped_kfold, SPLIT_SEED 42).
Each fold trains on ~53 biopsies, early-stops / selects its checkpoint on the other
~13, and is scored once on the locked 12 held-out biopsies. The 3-fold split file is
not modified; the 5-fold split is written to configs/fold_splits_5fold.json.

Depth: each model's depth selected on the 3 development folds (protocol.SELECTION_RULE),
frozen at lock time in configs/fivefold_depths.json, so the 5 folds never re-select.
Recipe: the shared benchmark recipe (protocol.SHARED_HP).

    python -m benchmark.fivefold lock
    python -m benchmark.fivefold job --index N [--micro-batch 8]
    python -m benchmark.fivefold status
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core.protocol import models_by_key
from core.splits import _grouped_kfold, indices_for_biopsies, load_index_table

from . import protocol as P
from .paths import RUN_DIR, CHECKPOINT_ROOT, HDF5_PATH, ensure_dirs
from .splits import load_locked_splits

logger = logging.getLogger("benchmark")

# The 16 primary-benchmark transformers (11 FMs + MAE B/L/H + DINOv2 ViT-g + ViT-Ti).
MODELS = ("uni2", "virchow2", "hoptimus", "midnight", "conch", "gpfm", "mstar", "phikon",
          "prov_gigapath", "hibou", "glopath",
          "vit_base_mae", "vit_large_baseline", "vit_huge_mae", "vit_giant_baseline", "vit_tiny_augreg")
SPLIT_PATH = RUN_DIR / "configs" / "fold_splits_5fold.json"
DEPTH_PATH = RUN_DIR / "configs" / "fivefold_depths.json"


def lock() -> None:
    ensure_dirs()
    if SPLIT_PATH.exists() or DEPTH_PATH.exists():
        raise SystemExit(f"already locked: {SPLIT_PATH.name} / {DEPTH_PATH.name}")
    locked = load_locked_splits()
    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    train_set = set(map(str, locked["train_biopsies"])); test_set = set(map(str, locked["test_biopsies"]))
    mask = df["biopsy_id"].isin(train_set)
    folds = _grouped_kfold(df.loc[mask, "biopsy_id"].to_numpy(), df.loc[mask, "y"].to_numpy(),
                           P.N_FINAL_FOLDS, P.SPLIT_SEED)
    spec = []
    for k, (tr, va) in enumerate(folds, start=1):
        tr, va = set(map(str, tr)), set(map(str, va))
        assert tr.isdisjoint(va) and tr | va == train_set and not (tr | va) & test_set
        yv = df.loc[df["biopsy_id"].isin(va), "y"]
        spec.append({"fold": k, "train_biopsies": sorted(tr, key=int), "val_biopsies": sorted(va, key=int),
                     "n_train_biopsies": len(tr), "n_val_biopsies": len(va),
                     "n_val_glomeruli": int(len(yv)), "val_class1": int(yv.sum())})
    vals = [set(s["val_biopsies"]) for s in spec]
    assert set().union(*vals) == train_set and sum(map(len, vals)) == len(train_set)  # each biopsy validates once
    SPLIT_PATH.write_text(json.dumps({
        "protocol": "fivefold_selected_depth", "split_seed": P.SPLIT_SEED, "n_folds": P.N_FINAL_FOLDS,
        "builder": "core.splits._grouped_kfold (same as the 3 inner folds)",
        "test_biopsies": sorted(test_set, key=int), "folds": spec}, indent=2))
    sel = json.loads((RUN_DIR / "hpo_logs" / "depth_selection.json").read_text())["selected"]
    DEPTH_PATH.write_text(json.dumps({
        "source": "hpo_logs/depth_selection.json (3 development folds, max BA, shallowest tie)",
        "depths": {m: int(sel[m]["selected_depth"]) for m in MODELS}}, indent=2))
    print(SPLIT_PATH); print(json.dumps([{k: s[k] for k in ("fold", "n_train_biopsies", "n_val_biopsies",
                                           "n_val_glomeruli", "val_class1")} for s in spec]))


def jobs():
    depths = json.loads(DEPTH_PATH.read_text())["depths"]
    return [(m, depths[m], k) for m in MODELS for k in range(1, P.N_FINAL_FOLDS + 1)]


def paths(model: str, depth: int, fold: int):
    stem = f"{model}_d{depth}_fold{fold}"
    return (RUN_DIR / "metrics" / "fivefold" / f"{stem}.json",
            RUN_DIR / "predictions" / "fivefold" / f"{stem}.csv.gz",
            CHECKPOINT_ROOT / "fivefold" / model / f"depth{depth}" / f"fold{fold}.pt")


def run(index: int, micro: int = 32) -> Path:
    import core.protocol as P2
    from core.metrics import classification_metrics
    from core.trainer import collect_logits, release_run, resolve_transforms, train_one_split
    from main_utils.datasets_utils import HDF5Dataset
    from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset
    from .config_build import build_config

    model, depth, fold = jobs()[index]
    out_json, out_pred, ckpt = paths(model, depth, fold)
    if out_json.exists():
        logger.info("skip existing %s", out_json); return out_json
    effective = P.BATCH_SIZE * P.ACCUMULATION_STEPS
    assert effective % micro == 0
    P.BATCH_SIZE, P.ACCUMULATION_STEPS = micro, effective // micro
    P2.ACCUMULATION_STEPS = effective // micro

    split = json.loads(SPLIT_PATH.read_text())
    fs = split["folds"][fold - 1]
    locked = load_locked_splits()
    assert split["test_biopsies"] == sorted(map(str, locked["test_biopsies"]), key=int)
    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    tr = indices_for_biopsies(df, fs["train_biopsies"]); va = indices_for_biopsies(df, fs["val_biopsies"])
    y_tr = df.loc[df["index"].isin(tr), "y"].to_numpy()
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)
    used = set(df.loc[df["index"].isin(np.r_[tr, va]), "biopsy_id"])
    assert used.isdisjoint(set(split["test_biopsies"])), "held-out leak"

    spec = models_by_key()[model]
    hp = P.frozen_hp(depth)
    cfg = build_config(spec, hp, f"5f_{model}_d{depth}_f{fold}", epochs=P.HPO_MAX_EPOCHS,
                       patience=P.HPO_PATIENCE, seed=P.HPO_SEED)
    dataset = HDF5Dataset(hdf5_file=str(HDF5_PATH), indices=df["index"].to_numpy(), transform=None, processor=None,
                          for_vision=False, cache_in_memory=P.CACHE_IN_MEMORY, label_names=["class"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    res = train_one_split(spec, hp, cfg, dataset, tr, va, y_tr, device, epochs=P.HPO_MAX_EPOCHS,
                          patience=P.HPO_PATIENCE, seed=P.HPO_SEED, ckpt_path=str(ckpt))
    _, va_tf, proc, fv = resolve_transforms(spec, cfg)
    loader = create_dataloader_from_dataset(dataset, test_idx, cfg, "test", va_tf, proc, fv)
    y, logits = collect_logits(res["_model"], loader, device, use_amp=device.type == "cuda" and P.MIXED_PRECISION)
    tab = df.set_index("index").loc[test_idx]
    assert np.array_equal(y.astype(int), tab["y"].to_numpy().astype(int)), "label mismatch"
    e = np.exp(logits - logits.max(1, keepdims=True)); prob = e[:, 1] / e.sum(1)
    out_pred.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"model_key": model, "display": spec["display"], "protocol": "fivefold_selected_depth",
                  "split": "test", "unfrozen_blocks": depth, "fold": fold, "patch_index": test_idx,
                  "biopsy_id": tab["biopsy_id"].to_numpy(), "y_true": y, "y_pred": (prob >= 0.5).astype(int),
                  "prob": prob, "logit_0": logits[:, 0], "logit_1": logits[:, 1], "checkpoint": str(ckpt),
                  "threshold": 0.5, "selected_on": "fold_validation"}).to_csv(out_pred, index=False)
    test_m = classification_metrics(y, logits, threshold=0.5)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "protocol": "fivefold_selected_depth", "model_key": model, "display": spec["display"],
        "unfrozen_blocks": depth, "fold": fold, "n_train_biopsies": fs["n_train_biopsies"],
        "n_val_biopsies": fs["n_val_biopsies"], "micro_batch": micro, "accumulation_steps": effective // micro,
        "effective_batch": effective, "best_epoch": res["best_epoch"], "n_trainable": res["n_trainable"],
        "validation": {k: float(v) for k, v in res["val_metrics"].items()},
        "test": {k: float(v) for k, v in test_m.items()}, "history": res["history"],
        "hp": hp, "checkpoint": str(ckpt), "test_used_for_selection": False}, indent=2, default=float))
    logger.info("5-fold %s d%s fold%s val BA=%.4f test BA=%.4f", model, depth, fold,
                res["val_metrics"]["ba"], test_m["ba"])
    release_run(res)
    return out_json


def status() -> None:
    js = jobs(); done = [i for i, j in enumerate(js) if paths(*j)[0].exists()]
    print(f"{len(done)}/{len(js)} done; pending: {','.join(str(i) for i in range(len(js)) if i not in done)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lock"); sub.add_parser("status")
    j = sub.add_parser("job"); j.add_argument("--index", type=int, required=True); j.add_argument("--micro-batch", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "lock":
        lock()
    elif a.cmd == "status":
        status()
    else:
        from .cli import _setup_log
        _setup_log(f"fivefold_{a.index}")
        print(run(a.index, a.micro_batch))


if __name__ == "__main__":
    main()
