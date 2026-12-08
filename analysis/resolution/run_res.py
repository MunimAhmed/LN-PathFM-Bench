"""Input-resolution study: one training run or one inference job per index.

Arms:
  R2  partial fine-tuning at the 224-selected depth, panel of 8, r384 / r512 / r1024
  R1  frozen encoder (depth 0), 16 transformers, r384 / r512 / r1024
  C1  enlarged-224 control (up512), panel
  C2  rebuilt-224 control (r224b), Virchow2 and ViT-B/16 MAE
  C3  depth re-search at r512, Virchow2 and H-Optimus-0
  C4  2 x 2 tiling at r512, Virchow2, H-Optimus-0, UNI2-h
  E2  head refit at r512 from the 224 selected-depth checkpoint (encoder frozen), panel
  E1  inference only: 224 checkpoints (depth 0 and selected) at r224 / r384 / r512 / r1024

Everything except the input is the shared benchmark recipe on the 3 biopsy-grouped development
folds; the 12 held-out biopsies are scored once and never used for any choice.

    python -m resolution.run_res job --index N [--chunk C]
    python -m resolution.run_res status
    python -m resolution.run_res list [--arm R2]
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

from resolution import common as C

log = logging.getLogger("resolution")

ARMS = ("R2", "R1", "C1", "C2", "C3", "C4", "E2", "E1")


def selected_depth(model: str) -> int:
    return int(json.loads(C.SEL.read_text())["selected"][model]["selected_depth"])


# ------------------------------------------------------------------ jobs ----
def jobs() -> list[dict]:
    """APPEND ONLY: SLURM array indices refer to positions in this list."""
    out = []
    for v in C.SIZES:                                        # R2 first (primary), sizes in order
        out += [dict(arm="R2", model=m, variant=v, fold=k, depth=selected_depth(m))
                for m in C.PANEL for k in C.FOLDS]
    for v in C.SIZES:
        out += [dict(arm="R1", model=m, variant=v, fold=k, depth=0) for m in C.FROZEN_MODELS for k in C.FOLDS]
    out += [dict(arm="C1", model=m, variant="up512", fold=k, depth=selected_depth(m))
            for m in C.PANEL for k in C.FOLDS]
    out += [dict(arm="C2", model=m, variant="r224b", fold=k, depth=selected_depth(m))
            for m in C.C2_MODELS for k in C.FOLDS]
    out += [dict(arm="C3", model=m, variant="r512", fold=k, depth=d)
            for m, ds in C.C3_DEPTHS.items() for d in ds for k in C.FOLDS]
    out += [dict(arm="C4", model=m, variant="r512", fold=k, depth=selected_depth(m), tiles=4)
            for m in C.C4_MODELS for k in C.FOLDS]
    out += [dict(arm="E2", model=m, variant="r512", fold=k, depth=selected_depth(m))
            for m in C.PANEL for k in C.FOLDS]
    e1_models = C.FROZEN_MODELS + ("efficientnet_b5",)
    out += [dict(arm="E1", model=m, variant="all", fold=k, depth=d)
            for m in e1_models for d in sorted({0, selected_depth(m)} if m != "efficientnet_b5"
                                               else {selected_depth(m)}) for k in C.FOLDS]
    # DINOv2 ViT-g/14 in the panel and EfficientNet-B5 in C2, best development fold only
    g, bf = "vit_giant_baseline", C.best_fold("vit_giant_baseline")
    out += [dict(arm="R2", model=g, variant=v, fold=bf, depth=selected_depth(g)) for v in C.SIZES]
    out += [dict(arm="C1", model=g, variant="up512", fold=bf, depth=selected_depth(g)),
            dict(arm="E2", model=g, variant="r512", fold=bf, depth=selected_depth(g)),
            dict(arm="C2", model="efficientnet_b5", variant="r224b", fold=C.best_fold("efficientnet_b5"),
                 depth=selected_depth("efficientnet_b5"))]
    return out


def in_plan(j: dict) -> bool:
    """True for the runs carried out: best development fold and the reduced model set (common.PLAN_*)."""
    m = j["model"]
    if j["fold"] != C.best_fold(m):
        return False
    a = j["arm"]
    if j["variant"] == "r1024" and (a, m) not in C.GATE_1024:
        return False
    if a in ("R2", "C1", "E2", "E1"):
        return m in C.PLAN_PANEL
    if a == "R1":
        return m in C.PLAN_FROZEN
    if a == "C2":
        return m in C.PLAN_C2
    if a == "C3":
        return m in C.PLAN_C3 and j["depth"] in C.PLAN_C3[m]
    if a == "C4":
        return m in C.PLAN_C4
    return False


def stem(j: dict) -> str:
    s = f"{j['variant']}_fold{j['fold']}"
    if j["arm"] in ("C3", "E1"):
        s += f"_d{j['depth']}"
    return s


def paths(j: dict):
    base = Path(j["arm"]) / j["model"]
    return (C.OUT / "runs" / base / f"{stem(j)}.json", C.OUT / "predictions" / base / f"{stem(j)}.csv.gz",
            C.CKPT / base / f"{stem(j)}.pt")


def is_done(j: dict) -> bool:
    if j["arm"] == "E1":
        return all((C.OUT / "runs/E1" / j["model"] / f"{v}_fold{j['fold']}_d{j['depth']}.json").exists()
                   for v in ("r224",) + C.STAGE1_SIZES)
    return paths(j)[0].exists()


def default_chunk(model: str, size: int, micro: int, trains: bool) -> int:
    """Starting chunk; OOM halves it (the chunk changes memory, not results)."""
    big = model in ("hoptimus", "midnight", "prov_gigapath", "vit_giant_baseline")
    huge = model in ("virchow2", "uni2", "vit_huge_mae")
    if not trains:
        return micro if size <= 512 else (8 if (big or huge) else 16)
    if size <= 384:
        return 8 if big else (16 if huge else micro)
    if size <= 512:
        return 4 if big else (8 if huge else micro)
    return 1 if big else (2 if huge else 8)


# ---------------------------------------------------------- model + data ----
def _setup(j: dict, micro: int):
    """Patch the benchmark protocol for this run and return (P, P2, T, AB, spec, hp, cfg, dataset, df, locked)."""
    import core.protocol as P2
    import core.trainer as T
    import benchmark.config_build as CB
    from adaptation import run_adaptation as AB
    from core.protocol import models_by_key
    from core.splits import load_index_table
    from benchmark import protocol as P
    from benchmark.splits import load_locked_splits
    from main_utils.datasets_utils import HDF5Dataset

    size = C.variant_size(j["variant"]) if j["variant"] != "all" else 1024
    effective = P.BATCH_SIZE * P.ACCUMULATION_STEPS
    assert effective == 128 and effective % micro == 0
    P.BATCH_SIZE, P.ACCUMULATION_STEPS = micro, effective // micro
    P2.ACCUMULATION_STEPS = effective // micro
    P.NUM_WORKERS = int(os.environ.get("RES_WORKERS", 2 if size <= 224 else 4))
    P.CACHE_IN_MEMORY = size <= 512          # r1024 (30 GB) is read per item through the page cache
    # RES_PRECISION=fp32: no autocast / GradScaler (fp16 gradients overflow for some DINOv2-family
    # encoders at 1024 px on V100, which has no bf16)
    fp32 = os.environ.get("RES_PRECISION", "amp") == "fp32"
    P.MIXED_PRECISION = not fp32; P2.MIXED_PRECISION = not fp32
    spec = models_by_key()[j["model"]]
    hp = P.frozen_hp(0 if j["arm"] in ("R1", "E2") else j["depth"])
    run_name = f"res_{j['arm']}_{j['model']}_{stem(j)}"
    cfg = CB.build_config(spec, hp, run_name, P.HPO_MAX_EPOCHS, P.HPO_PATIENCE, P.HPO_SEED,
                          hdf5_path=C.variant_path(j["variant"] if j["variant"] != "all" else "r224"))
    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    locked = load_locked_splits()
    return P, P2, T, CB, AB, spec, hp, cfg, df, locked, HDF5Dataset


def locked_test_record(mkey: str, depth: int) -> dict:
    return json.loads((C.PROBE / "metrics/locked_test_eval" / f"{mkey}_d{depth}_locked_test.json").read_text())


def _load_224_checkpoint(model: torch.nn.Module, mkey: str, depth: int, fold: int) -> str:
    """Load the 224 depth-probe checkpoint of this model, depth and fold (strict)."""
    f = next(x for x in locked_test_record(mkey, depth)["inner_folds"] if int(x["inner_fold"]) == fold)
    ck = f["checkpoint"]
    state = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    return ck


class _CpuStateCopy:
    """Stand-in for the trainer's `copy` module: the best-epoch state_dict snapshot is kept in CPU
    memory instead of a second full copy on the GPU (identical values; load_state_dict copies back).
    Needed for 1.1B-parameter encoders at 1024 px on 32 GB GPUs."""
    import copy as _copy

    @classmethod
    def deepcopy(cls, obj, memo=None):
        if isinstance(obj, dict) and obj and all(torch.is_tensor(v) for v in obj.values()):
            return type(obj)((k, v.detach().to("cpu", copy=True)) for k, v in obj.items())
        return cls._copy.deepcopy(obj, memo)


def build_model(j, spec, hp, cfg, T, native, chunk, tiles, from_224: bool):
    """Model as at 224 (same freezing), optionally with 224 weights, then set to the new input."""
    torch.manual_seed(42)
    model = T.build_model(spec, hp, cfg, torch.device("cpu"))
    ck = _load_224_checkpoint(model, j["model"], j["depth"], j["fold"]) if from_224 else None
    is_cnn = bool(spec.get("is_cnn"))
    patch = C.patch_size(model, is_cnn)
    crop = C.crop_size(native, patch * (2 if tiles == 4 else 1))
    res_info = C.set_resolution(model, crop // 2 if tiles == 4 else crop, is_cnn)
    C.enable_chunked_forward(model, chunk, tiles=tiles)
    return model, res_info, ck, patch, crop


# ------------------------------------------------------------------- run ----
def _ensure_orig_resolve():
    global _ORIG_RESOLVE
    if _ORIG_RESOLVE is None:
        _ORIG_RESOLVE = _orig_resolve()


def run(index: int, chunk_override: int | None = None) -> Path:
    _ensure_orig_resolve()
    j = jobs()[index]
    if j["arm"] == "E1":
        return run_e1(j)
    out_json, out_pred, out_ckpt = paths(j)
    if out_json.exists():
        log.info("skip existing %s", out_json); return out_json
    micro = C.bn_batch(j["model"], j["depth"])
    P, P2, T, CB, AB, spec, hp, cfg, df, locked, HDF5Dataset = _setup(j, micro)
    native = C.variant_size(j["variant"])
    is_cnn = bool(spec.get("is_cnn"))
    tiles = int(j.get("tiles", 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    inner = locked["inner_folds"][j["fold"] - 1]
    from core.splits import indices_for_biopsies
    tr = indices_for_biopsies(df, inner["train_biopsies"]); va = indices_for_biopsies(df, inner["val_biopsies"])
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)
    test_bios = {str(b) for b in locked["test_biopsies"]}
    assert set(df.loc[df["index"].isin(np.r_[tr, va]), "biopsy_id"]).isdisjoint(test_bios), "held-out leak"
    y_tr = df.set_index("index").loc[tr, "y"].to_numpy()

    dataset = HDF5Dataset(hdf5_file=str(C.variant_path(j["variant"])), indices=df["index"].to_numpy(),
                          transform=None, processor=None, for_vision=False, cache_in_memory=P.CACHE_IN_MEMORY,
                          label_names=["class"])

    trains_encoder = j["arm"] not in ("R1", "E2")
    chunk = chunk_override or default_chunk(j["model"], native, micro, trains_encoder)
    attempts = []
    while True:
        model = None
        try:
            model, res_info, ck, patch, crop = build_model(j, spec, hp, cfg, T, native, chunk, tiles,
                                                           from_224=(j["arm"] == "E2"))
            tf_train, tf_val = C.build_transforms(cfg, native, crop)
            model = model.to(device)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            T.build_model = lambda *a, **k: model
            T.resolve_transforms = lambda spec_, config_: (tf_train, tf_val, None, False)
            T.adamw_param_groups = AB._PARAM_GROUPS
            T.copy = _CpuStateCopy                         # best-epoch snapshot in CPU memory
            t0 = time.time()
            res = T.train_one_split(spec, hp, cfg, dataset, tr, va, y_tr, device, epochs=P.HPO_MAX_EPOCHS,
                                    patience=P.HPO_PATIENCE, seed=P.HPO_SEED)
            train_s = time.time() - t0
            break
        except torch.cuda.OutOfMemoryError:
            attempts.append(chunk)
        finally:
            T.build_model, T.resolve_transforms = AB._BUILD_MODEL, _ORIG_RESOLVE
        # OOM: free the failed attempt after the exception (and the trainer's frames) is released
        model = None
        import gc; gc.collect(); torch.cuda.empty_cache()
        log.warning("OOM at chunk %d -> %d", chunk, chunk // 2)
        if chunk == 1:
            raise RuntimeError("CUDA OOM at encoder chunk 1")
        chunk //= 2
    best = res.pop("_model")
    T.resolve_transforms = lambda spec_, config_: (tf_train, tf_val, None, False)
    def logits_for(model_, ds_, idx_):
        from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset
        ld = create_dataloader_from_dataset(ds_, np.asarray(idx_, dtype=np.int64), cfg, "test", tf_val, None, False)
        return T.collect_logits(model_, ld, device, use_amp=(device.type == "cuda" and P.MIXED_PRECISION))
    try:
        y_va, lg_va = logits_for(best, dataset, va)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t1 = time.time()
        y, logits = logits_for(best, dataset, test_idx)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        test_s = time.time() - t1
    finally:
        T.resolve_transforms = _ORIG_RESOLVE
    tab = df.set_index("index")
    assert np.array_equal(y.astype(int), tab.loc[test_idx, "y"].to_numpy().astype(int)), "label mismatch"
    held = AB.heldout_metrics(y, logits)
    _write_predictions(out_pred, j, test_idx, va, tab, y, logits, y_va, lg_va)
    _save_trained(best, out_ckpt, j)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "protocol": "input-resolution study", **j, "display": spec["display"],
        "native_size": native, "crop_size": crop, "patch_size": patch, "resolution": res_info,
        "checkpoint_224": ck, "micro_batch": micro, "accumulation_steps": 128 // micro, "effective_batch": 128,
        "precision": "fp32" if not P.MIXED_PRECISION else "fp16-amp",
        "chunk": chunk, "oom_chunks": attempts, "num_workers": P.NUM_WORKERS, "cache_in_memory": P.CACHE_IN_MEMORY,
        "best_epoch": res["best_epoch"], "epochs_run": len(res["history"]),
        "n_trainable": int(sum(p.numel() for p in best.parameters() if p.requires_grad)),
        "train_seconds": train_s, "test_seconds": test_s, "test_images_per_second": len(test_idx) / test_s,
        "peak_gpu_mem_gib": C.peak_mem_gib(),
        "validation": {k: float(v) for k, v in res["val_metrics"].items()}, "test": held, "history": res["history"],
        "hp": hp, "test_used_for_selection": False,
        "slurm_job_id": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "host": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }, indent=2, default=float))
    log.info("RES %s %s %s fold%d d%d: val BA=%.4f test BA=%.4f (%.0fs, chunk %d, %.1f GiB)", j["arm"], j["model"],
             j["variant"], j["fold"], j["depth"], res["val_metrics"]["ba"], held["ba"], train_s, chunk,
             C.peak_mem_gib() or 0)
    T.release_run(res)
    return out_json


def _probs(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e[:, 1] / e.sum(1)


def _write_predictions(path, j, test_idx, va_idx, tab, y, logits, y_va, lg_va):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, idx, yy, lg in (("test", test_idx, y, logits), ("validation", va_idx, y_va, lg_va)):
        p = _probs(lg)
        rows.append(pd.DataFrame({"arm": j["arm"], "model_key": j["model"], "variant": j["variant"],
                                  "fold": j["fold"], "depth": j["depth"], "split": split, "patch_index": idx,
                                  "biopsy_id": tab.loc[idx, "biopsy_id"].to_numpy(), "y_true": yy,
                                  "logit0": lg[:, 0], "logit1": lg[:, 1], "prob": p,
                                  "y_pred": (p >= 0.5).astype(int)}))
    pd.concat(rows).to_csv(path, index=False)


def _save_trained(model, path, j):
    """Trainable tensors + every head tensor (incl. BatchNorm running statistics)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    attr = C._head_attr(model)
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    state.update({f"{attr}.{n}": t.detach().cpu() for n, t in getattr(model, attr).state_dict().items()})
    torch.save({"state": state, "job": j}, path)


# -------------------------------------------------------------------- E1 ----
def run_e1(j: dict) -> Path:
    """224 checkpoint (depth j['depth'], fold j['fold']) scored at r224 / r384 / r512 / r1024."""
    import copy
    _ensure_orig_resolve()
    micro = C.bn_batch(j["model"], j["depth"])
    P, P2, T, CB, AB, spec, hp, cfg, df, locked, HDF5Dataset = _setup(j, micro)
    is_cnn = bool(spec.get("is_cnn"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    base = T.build_model(spec, hp, cfg, torch.device("cpu"))
    ck = _load_224_checkpoint(base, j["model"], j["depth"], j["fold"])
    patch = C.patch_size(base, is_cnn)
    inner = locked["inner_folds"][j["fold"] - 1]
    from core.splits import indices_for_biopsies
    va = indices_for_biopsies(df, inner["val_biopsies"])
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)
    tab = df.set_index("index")
    ref = next(x for x in locked_test_record(j["model"], j["depth"])["inner_folds"] if int(x["inner_fold"]) == j["fold"])
    ref_test_ba, ref_val_ba = float(ref["ba"]), float(ref["val_ba"])
    last = None
    for v in ("r224",) + C.STAGE1_SIZES:          # no 1024-px inference
        out = C.OUT / "runs/E1" / j["model"] / f"{v}_fold{j['fold']}_d{j['depth']}.json"
        if out.exists():
            continue
        native = C.variant_size(v); crop = C.crop_size(native, patch)
        if j["model"] == "conch" and v == "r224":
            crop = 448                       # reproduce the 224 baseline: 224 crop upsampled to 448
        cfg_v = CB.build_config(spec, hp, f"res_E1_{j['model']}_{v}_fold{j['fold']}_d{j['depth']}", P.HPO_MAX_EPOCHS,
                                P.HPO_PATIENCE, P.HPO_SEED, hdf5_path=C.variant_path(v))
        _, tf_val = C.build_transforms(cfg_v, native, crop)
        model = copy.deepcopy(base)                       # resample from the 224 grid every time
        res_info = C.set_resolution(model, crop, is_cnn)
        trains = False
        chunk = default_chunk(j["model"], native, micro, trains)
        C.enable_chunked_forward(model, chunk)
        model = model.to(device).eval()
        ds = HDF5Dataset(hdf5_file=str(C.variant_path(v)), indices=df["index"].to_numpy(), transform=None,
                         processor=None, for_vision=False, cache_in_memory=False, label_names=["class"])
        T.resolve_transforms = lambda spec_, config_: (tf_val, tf_val, None, False)
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            y_va, lg_va = AB.logits_for(model, ds, va, cfg_v, spec, device)
            t1 = time.time()
            y, logits = AB.logits_for(model, ds, test_idx, cfg_v, spec, device)
            test_s = time.time() - t1
        finally:
            T.resolve_transforms = _ORIG_RESOLVE
        held = AB.heldout_metrics(y, logits)
        from core.metrics import classification_metrics
        val = classification_metrics(y_va, lg_va, threshold=0.5)
        jj = dict(j, variant=v)
        _write_predictions(C.OUT / "predictions/E1" / j["model"] / f"{v}_fold{j['fold']}_d{j['depth']}.csv.gz",
                           jj, test_idx, va, tab, y, logits, y_va, lg_va)
        out.parent.mkdir(parents=True, exist_ok=True)
        rec = {"protocol": "resolution E1: 224 checkpoint at larger inputs (no training)", **jj,
               "display": spec["display"], "native_size": native, "crop_size": crop, "patch_size": patch,
               "resolution": res_info, "checkpoint_224": ck, "chunk": chunk, "test_seconds": test_s,
               "test_images_per_second": len(test_idx) / test_s, "peak_gpu_mem_gib": C.peak_mem_gib(),
               "validation": {k: float(x) for k, x in val.items()}, "test": held,
               "reference_224_test_ba": ref_test_ba, "reference_224_val_ba": ref_val_ba,
               "slurm_job_id": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
               "host": os.uname().nodename}
        if v == "r224":   # reproduction check of the stored 224 result (mixed precision: small tolerance)
            rec["test_ba_minus_reference"] = held["ba"] - ref_test_ba
            rec["reproduces_224_test_ba"] = bool(abs(held["ba"] - ref_test_ba) < 0.002)
        out.write_text(json.dumps(rec, indent=2, default=float))
        log.info("E1 %s d%d fold%d %s: val BA=%.4f test BA=%.4f (224 ref %.4f)", j["model"], j["depth"], j["fold"],
                 v, val["ba"], held["ba"], ref_test_ba)
        del model, ds
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        last = out
    return last


def _orig_resolve():
    import core.trainer as T
    return T.resolve_transforms


_ORIG_RESOLVE = None


def status(arm: str | None = None) -> None:
    by = {}
    for j in jobs():
        if (arm and j["arm"] != arm) or not in_plan(j):
            continue
        by.setdefault(j["arm"], [0, 0]); by[j["arm"]][1] += 1; by[j["arm"]][0] += is_done(j)
    print(f"{sum(a for a, _ in by.values())}/{sum(b for _, b in by.values())} done",
          {k: f"{a}/{b}" for k, (a, b) in by.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status"); s.add_argument("--arm", default=None)
    li = sub.add_parser("list"); li.add_argument("--arm", default=None)
    j = sub.add_parser("job"); j.add_argument("--index", type=int, required=True)
    j.add_argument("--chunk", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.cmd == "status":
        status(a.arm)
    elif a.cmd == "list":
        for i, x in enumerate(jobs()):
            if a.arm is None or x["arm"] == a.arm:
                print(i, json.dumps(x), "done" if is_done(x) else "")
    else:
        print(run(a.index, a.chunk))


if __name__ == "__main__":
    main()
