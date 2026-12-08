"""Computational cost of the 23 encoders: GPU timing, FLOPs, end-to-end time per biopsy, CPU-only latency.

    python -m efficiency.run_eff gpu [--models virchow2 ...] [--smoke]   # M1 timing, M2 FLOPs, M3 end to end
    python -m efficiency.run_eff cpu [--models ...] [--smoke]            # M4 CPU-only latency / throughput
    python -m efficiency.run_eff status

One JSON per model and arm in runs/efficiency/runs/{gpu,cpu}/<key>.json; an existing file is skipped, so a
requeued job resumes. --smoke runs a short grid into runs/smoke_{gpu,cpu}/.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benchmark.paths import CHECKPOINT_ROOT as BENCHMARK_CKPT, RUN_DIR as BENCHMARK_DIR
from core.paths import CHECKPOINTS_ROOT, HDF5_PATH as HDF5, PROJECT_ROOT as ROOT, study_dirs

OUT, _ = study_dirs("efficiency")

FIVEFOLD_DEPTHS = BENCHMARK_DIR / "configs/fivefold_depths.json"
FOLD = 1

TRANSFORMERS = ("virchow2", "hoptimus", "midnight", "uni2", "mstar", "gpfm", "hibou", "prov_gigapath", "conch",
                "glopath", "phikon", "vit_giant_baseline", "vit_huge_mae", "vit_large_baseline", "vit_base_mae",
                "vit_tiny_augreg")
CNNS = ("efficientnet_b5", "resnet101", "resnet152", "densenet201", "resnet18", "mobilenetv3_small_100",
        "efficientnet_b0")
MODELS = TRANSFORMERS + CNNS
INPUT_SIZE = {"conch": 448}          # _MODEL_INPUT_SIZE of the benchmark; every other model 224

# M1 grid: batch -> (warm-up iterations, iterations per timed repeat)
GPU_GRID = {1: (30, 50), 32: (10, 10), 128: (10, 4)}
GPU_REPEATS = 7
PRECISIONS = ("fp32", "fp16")
# M4 grid
CPU_THREADS = 8
CPU_GRID = {1: (3, 10), 16: (1, 3)}   # batch -> (warm-up, timed iterations; median of single-iteration times)
E2E_BATCH, E2E_WORKERS, E2E_PASSES = 32, 4, 2


# ------------------------------------------------------------------ models ----
def input_size(key: str) -> int:
    return INPUT_SIZE.get(key, 224)


def build(key: str, device: torch.device):
    """Deployed model of `key` (fold-1 checkpoint, strict load), its benchmark validation transform,
    processor / for_vision flag and the checkpoint path."""
    if key in TRANSFORMERS:
        from core.protocol import models_by_key
        from core.trainer import build_model, resolve_transforms
        from benchmark import protocol as P
        from benchmark.config_build import build_config
        d = int(json.loads(FIVEFOLD_DEPTHS.read_text())["depths"][key])
        spec = models_by_key()[key]
        hp = P.frozen_hp(d)
        cfg = build_config(spec, hp, f"efficiency_{key}", epochs=1, patience=1, seed=P.HPO_SEED)
        _, va_tf, proc, fv = resolve_transforms(spec, cfg)
        model = build_model(spec, hp, cfg, torch.device("cpu"))
        ck = BENCHMARK_CKPT / f"fivefold/{key}/depth{d}/fold{FOLD}.pt"
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model_state_dict"] if "model_state_dict" in blob else blob, strict=True)
        meta = {"depth": d, "recipe": "shared transformer recipe (five-fold)"}
    else:
        from main_utils.config import load_config
        from main_utils.models_utils import get_bayesian_model
        from main_utils.train_utils import setup_transforms_and_processor
        config = load_config(str(ROOT / f"configs/FMs/grouped/{key}_grouped.yaml"))
        _, va_tf, proc, fv = setup_transforms_and_processor(config)
        model = get_bayesian_model(model_name=config.model.name, heads={config.model.label: 2},
                                   input_size=config.model.input_size, use_checkpointing=False,
                                   dropout_p=config.model.dropout_p, device=torch.device("cpu"), hf_model_id=None,
                                   fine_tune_last_n_blocks=0)
        ck = CHECKPOINTS_ROOT / f"{config.paths.output_path_model}/{config.paths.output_path_model}_fold{FOLD}.pth"
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=True)
        meta = {"depth": None, "recipe": "native CNN recipe (src/train.py)"}
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta.update({"checkpoint": str(ck), "input_size": input_size(key),
                 "n_parameters": int(sum(p.numel() for p in model.parameters())),
                 "n_buffers": int(sum(b.numel() for b in model.buffers()))})
    return model, va_tf, proc, fv, meta


def logits_of(out) -> torch.Tensor:
    if isinstance(out, dict):
        out = next(iter(out.values()))
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out


# ------------------------------------------------------------- environment ----
def env_record(device: torch.device) -> dict:
    rec = {"host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "torch": torch.__version__, "python": platform.python_version(),
           "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        rec["cpu_model"] = next((ln.split(":", 1)[1].strip() for ln in cpu.splitlines()
                                 if ln.startswith("Model name")), None)
    except Exception:
        rec["cpu_model"] = None
    if device.type == "cuda":
        rec.update({"gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version()})
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm,power.limit",
                                "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                               capture_output=True, text=True, timeout=20).stdout.strip()
            rec["nvidia_smi"] = q
        except Exception:
            rec["nvidia_smi"] = None
    else:
        rec["torch_threads"] = torch.get_num_threads()
    return rec


# -------------------------------------------------------------------- M1 ----
def time_gpu(model: nn.Module, size: int, batch: int, precision: str, warm: int, iters: int, repeats: int) -> dict:
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    x = torch.randn(batch, 3, size, size, device=dev)
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=precision == "fp16"):
            for _ in range(warm):
                model(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ms = []
            for _ in range(repeats):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(iters):
                    model(x)
                b.record()
                torch.cuda.synchronize()
                ms.append(a.elapsed_time(b) / iters)
        peak = torch.cuda.max_memory_allocated() / 2**30
    except torch.OutOfMemoryError:
        del x
        torch.cuda.empty_cache()
        return {"batch": batch, "precision": precision, "status": "oom"}
    del x
    med = float(np.median(ms))
    return {"batch": batch, "precision": precision, "status": "ok", "ms_per_batch_median": med,
            "ms_per_batch_min": float(min(ms)), "ms_per_batch_max": float(max(ms)), "ms_per_batch_repeats": ms,
            "ms_per_image": med / batch, "images_per_second": 1000.0 * batch / med, "peak_alloc_gib": peak,
            "warmup_iters": warm, "iters_per_repeat": iters, "repeats": repeats}


# -------------------------------------------------------------------- M2 ----
def count_flops(model: nn.Module, size: int, device: torch.device) -> dict:
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, 3, size, size, device=device)
    try:
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            model(x)
    except Exception as exc:
        return {"flops_per_image": None, "error": repr(exc)}
    by_op = {str(k): int(v) for k, v in fc.get_flop_counts().get("Global", {}).items()}
    return {"flops_per_image": int(fc.get_total_flops()), "gflops_per_image": fc.get_total_flops() / 1e9,
            "flops_by_op": by_op, "counter": "torch.utils.flop_counter.FlopCounterMode (multiply-add = 2 FLOPs)"}


# -------------------------------------------------------------------- M3 ----
def end_to_end(key: str, model, va_tf, proc, fv, smoke: bool) -> dict:
    import pandas as pd
    from torch.utils.data import DataLoader, Subset
    from benchmark.splits import load_locked_splits
    from main_utils.datasets_utils import HDF5Dataset, TransformWrapper
    dev = torch.device("cuda")
    test_idx = np.asarray(load_locked_splits()["test_indices"], dtype=np.int64)
    if smoke:
        test_idx = test_idx[:256]
    # (a) read the held-out images into RAM, as the five-fold benchmark's test loader did (cache_in_memory).
    # The file is lzf-compressed in 128-image chunks, so uncached per-image reads measure the storage
    # format rather than the model; the read is timed separately and the pipeline runs from memory.
    t = time.perf_counter()
    ds = HDF5Dataset(hdf5_file=str(HDF5), indices=test_idx, transform=None, processor=None,
                     for_vision=False, cache_in_memory=True, label_names=["class"])
    read_seconds = time.perf_counter() - t
    wrapped = TransformWrapper(base_dataset=Subset(ds, np.arange(len(test_idx))), transform=va_tf, processor=proc,
                               for_vision=fv)

    def one_pass():
        loader = DataLoader(wrapped, batch_size=E2E_BATCH, shuffle=False, num_workers=E2E_WORKERS, pin_memory=True,
                            persistent_workers=False)
        torch.cuda.synchronize()
        t = time.perf_counter()
        probs, ys = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for xb, yb in loader:
                lg = logits_of(model(xb.to(dev, non_blocking=True))).float()
                probs.append(torch.softmax(lg, 1)[:, 1].cpu())
                ys.append((yb["class"] if isinstance(yb, dict) else yb).cpu())
        torch.cuda.synchronize()
        return time.perf_counter() - t, torch.cat(probs).numpy(), torch.cat(ys).numpy().astype(int)

    one_pass()                                            # untimed: warms the file cache and the kernels
    secs, prob = [], None
    for _ in range(E2E_PASSES):
        s, prob, y = one_pass()
        secs.append(s)
    n = len(test_idx)
    rec = {"n_images": int(n), "batch": E2E_BATCH, "num_workers": E2E_WORKERS, "precision": "fp16",
           "read_to_ram_seconds": read_seconds, "source": "images cached in RAM; preprocessing in workers",
           "seconds_passes": secs, "seconds_median": float(np.median(secs)),
           "images_per_second": float(n / np.median(secs))}
    # reproduction check against the saved predictions of the same checkpoint (no label-based metric)
    if key in TRANSFORMERS:
        d = int(json.loads(FIVEFOLD_DEPTHS.read_text())["depths"][key])
        sv = pd.read_csv(BENCHMARK_DIR / f"predictions/fivefold/{key}_d{d}_fold{FOLD}.csv.gz")
        sv = sv[sv["split"] == "test"].set_index("patch_index").loc[test_idx]
        ref = sv["prob"].to_numpy()
        src = "saved five-fold fold-1 predictions (fp16 eval-mode pass)"
    else:
        from main_utils.config import load_config
        config = load_config(str(ROOT / f"configs/FMs/grouped/{key}_grouped.yaml"))
        name = config.paths.output_path_model.replace("default_config_", "")
        mj = json.loads((ROOT / f"metrics/{config.paths.output_path_model}/default_config_training_dict_{name}_fold{FOLD}.json").read_text())
        lg = np.asarray(mj["all_testing_dict"]["all_logits"][0], dtype=np.float64)
        assert np.array_equal(np.asarray(mj["all_testing_dict"]["all_labels"]).ravel()[:n], y), "CNN test order mismatch"
        e = np.exp(lg - lg.max(1, keepdims=True))
        ref = (e[:, 1] / e.sum(1))[:n]
        src = "saved native-recipe logits (one pass, feature dropout active): informative only"
    rec["reproduction"] = {"reference": src, "max_abs_dprob": float(np.abs(prob - ref).max()),
                           "agreement_thresholded": float(np.mean((prob >= 0.5) == (ref >= 0.5))),
                           "criterion_met": bool(np.mean((prob >= 0.5) == (ref >= 0.5)) >= 0.995)
                           if key in TRANSFORMERS else None}
    return rec


# -------------------------------------------------------------------- arms ----
def run_gpu(key: str, smoke: bool) -> dict:
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model, va_tf, proc, fv, meta = build(key, dev)
    torch.cuda.synchronize()
    meta["load_seconds"] = time.perf_counter() - t0
    meta["weights_alloc_gib"] = torch.cuda.memory_allocated() / 2**30
    size = meta["input_size"]
    rec = {"model": key, "arm": "gpu", "protocol": "efficiency", "smoke": smoke, **meta, "env": env_record(dev)}
    rec["flops"] = count_flops(model, size, dev)
    grid = {1: (3, 5), 32: (2, 2), 128: (1, 1)} if smoke else GPU_GRID
    reps = 2 if smoke else GPU_REPEATS
    rec["timing"] = []
    for prec in PRECISIONS:
        for batch, (warm, iters) in grid.items():
            r = time_gpu(model, size, batch, prec, warm, iters, reps)
            rec["timing"].append(r)
            print(key, prec, batch, r.get("status"), "%.2f ms/img" % r["ms_per_image"] if r["status"] == "ok" else "",
                  flush=True)
    rec["end_to_end"] = end_to_end(key, model, va_tf, proc, fv, smoke)
    print(key, "e2e %.1f img/s" % rec["end_to_end"]["images_per_second"], rec["end_to_end"]["reproduction"], flush=True)
    return rec


def run_cpu(key: str, smoke: bool) -> dict:
    torch.set_num_threads(CPU_THREADS)
    dev = torch.device("cpu")
    t0 = time.perf_counter()
    model, _, _, _, meta = build(key, dev)
    meta["load_seconds"] = time.perf_counter() - t0
    size = meta["input_size"]
    rec = {"model": key, "arm": "cpu", "protocol": "efficiency", "smoke": smoke, **meta, "env": env_record(dev),
           "timing": []}
    grid = {1: (1, 2), 16: (1, 1)} if smoke else CPU_GRID
    for batch, (warm, iters) in grid.items():
        x = torch.randn(batch, 3, size, size)
        with torch.inference_mode():
            for _ in range(warm):
                model(x)
            s = []
            for _ in range(iters):
                t = time.perf_counter()
                model(x)
                s.append(time.perf_counter() - t)
        med = float(np.median(s))
        rec["timing"].append({"batch": batch, "precision": "fp32", "status": "ok", "threads": CPU_THREADS,
                              "seconds_per_batch": s, "ms_per_batch_median": 1000 * med,
                              "ms_per_image": 1000 * med / batch, "images_per_second": batch / med,
                              "warmup_iters": warm, "timed_iters": iters})
        print(key, "cpu", batch, "%.1f ms/img" % (1000 * med / batch), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gpu", "cpu", "status"])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "status":
        for arm in ("gpu", "cpu"):
            done = [m for m in MODELS if (OUT / "runs" / arm / f"{m}.json").exists()]
            print(f"{arm}: {len(done)}/{len(MODELS)}", "missing:", [m for m in MODELS if m not in done])
        return
    dest = OUT / "runs" / (("smoke_" if a.smoke else "") + a.cmd)
    dest.mkdir(parents=True, exist_ok=True)
    for key in a.models:
        assert key in MODELS, key
        f = dest / f"{key}.json"
        if f.exists():
            print("exists", f)
            continue
        try:
            rec = run_gpu(key, a.smoke) if a.cmd == "gpu" else run_cpu(key, a.smoke)
        except Exception as exc:                      # keep going; the missing JSON shows in `status`
            import traceback
            traceback.print_exc()
            print("FAILED", key, repr(exc), flush=True)
            continue
        f.write_text(json.dumps(rec, indent=2, default=float))
        print("wrote", f, flush=True)
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
