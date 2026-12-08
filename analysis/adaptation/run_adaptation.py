"""Adaptation strategies: one (FM, method, development fold) run.

Methods: frozen (encoder frozen, MLP head trained), partial (last N blocks at the selected depth), full (all
blocks), layernorm, bitfit, lora, dora. The head is trained in every method. Data: one of the 3 biopsy-grouped
development folds of the 66 development biopsies (seed 42). The 12 held-out biopsies are scored once after
training and are never used for tuning or checkpoint selection (best development-fold BA).

Configuration: analysis/adaptation/configs/methods.yaml (methods) and best_fold.json (fold of each FM)
Outputs:       runs/adaptation/runs/<fm>/<method>/fold<k>.json (+ fold<k>_heldout_predictions.csv.gz)
Checkpoints:   checkpoints/adaptation/<fm>/<method>/fold<k>.pt (trained tensors only)

    python -m adaptation.run_adaptation --fm uni2 --method lora --fold 2 [--micro-batch 8] [--smoke]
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
import torch.nn as nn
import yaml

import core.trainer as T
from benchmark.paths import RUN_DIR as BENCHMARK_DIR
from core import model_surgery as MS
from core.paths import study_dirs

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
RUN_DIR, CKPT = study_dirs("adaptation")
FMS = ("uni2", "virchow2", "hoptimus", "prov_gigapath", "midnight", "gpfm", "mstar",
       "phikon", "hibou", "conch", "glopath")
METHODS = ("frozen", "partial", "full", "layernorm", "bitfit", "lora", "dora")
PEFT = ("layernorm", "bitfit", "lora", "dora")
_BUILD_MODEL = T.build_model            # originals, before any patching below
_PARAM_GROUPS = T.adamw_param_groups
LN_EXCLUDE = ("text", "caption", "decoder")  # CONCH non-image paths

log = logging.getLogger("adaptation")


def load_cfg() -> dict:
    return yaml.safe_load((CONFIG_DIR / "methods.yaml").read_text())


def selected_depth(fm: str) -> int:
    sel = json.loads((BENCHMARK_DIR / "hpo_logs/depth_selection.json").read_text())
    return int(sel["selected"][fm]["selected_depth"])


def result_path(fm, method, fold, smoke=False) -> Path:
    return RUN_DIR / "runs" / fm / method / f"fold{fold}{'_smoke' if smoke else ''}.json"


# ---------------------------------------------------------------- adapters ----
def attention_linears(block: nn.Module):
    """Yield (parent, attr, kind); kind in fused_qkv | q | k | v | proj."""
    attn = getattr(block, "attn", None)
    if attn is not None and hasattr(attn, "qkv"):
        yield attn, "qkv", "fused_qkv"
        yield attn, "proj", "proj"
        return
    att = getattr(block, "attention", None)  # Hugging Face Dinov2Layer
    if att is not None and hasattr(att, "attention"):
        for name in ("query", "key", "value"):
            yield att.attention, name, name[0]
        yield att.output, "dense", "proj"
        return
    raise RuntimeError(f"unknown attention layout: {type(block)}")


def mlp_linears(block: nn.Module):
    mlp = getattr(block, "mlp", None)
    found = [(mlp, n) for n in ("fc1", "fc2", "weights_in", "weights_out")
             if isinstance(getattr(mlp, n, None), nn.Linear)]
    if len(found) != 2:
        raise RuntimeError(f"expected 2 MLP linears, found {[n for _, n in found]} in {type(mlp)}")
    return found


def apply_adapters(model: nn.Module, method: str, mc: dict) -> dict:
    from .peft_layers import fused_slices, replace_linear
    targets = set(mc["targets"])
    kw = dict(method=method, r=int(mc["rank"]), alpha=float(mc["alpha"]), dropout=float(mc["dropout"]))
    n = 0
    for block in MS.transformer_blocks(model):
        for parent, attr, kind in attention_linears(block):
            if kind == "fused_qkv":
                which = [c for c in "qkv" if c in targets]
                if which:
                    replace_linear(parent, attr, slices=fused_slices(getattr(parent, attr).out_features, which), **kw)
                    n += len(which)
            elif kind in targets:
                replace_linear(parent, attr, **kw); n += 1
        if "mlp" in targets:
            for parent, attr in mlp_linears(block):
                replace_linear(parent, attr, **kw); n += 1
    return {"adapted_projections": n}


# Trainable scope for LayerNorm-only / BitFit. "vision_path" (default) reproduces the
# reported results: every LayerNorm / bias on the image path, incl. the final norm, patch
# embedding bias and CONCH's contrastive pooling. "blocks" restricts both to the transformer
# blocks (an alternative setting, not used for the reported results).
SCOPE = os.environ.get("AB_TRAINABLE_SCOPE", "vision_path")
assert SCOPE in ("vision_path", "blocks"), SCOPE


def enable_layernorm(model: nn.Module) -> dict:
    names = []
    if SCOPE == "blocks":
        for i, blk in enumerate(MS.transformer_blocks(model)):
            for n, m in blk.named_modules():
                if isinstance(m, nn.LayerNorm):
                    for p in m.parameters():
                        p.requires_grad_(True)
                    names.append(f"block{i}.{n}")
    else:
        for name, m in model.backbone.named_modules():
            if isinstance(m, nn.LayerNorm) and not any(x in name for x in LN_EXCLUDE):
                for p in m.parameters():
                    p.requires_grad_(True)
                names.append(name)
    return {"layernorm_modules": len(names), "scope": SCOPE, "layernorm_names_sample": names[:3] + names[-3:]}


def enable_bias(model: nn.Module) -> dict:
    """BitFit (Ben Zaken et al., ACL 2022): bias terms only; all weights stay frozen."""
    names = []
    if SCOPE == "blocks":
        for i, blk in enumerate(MS.transformer_blocks(model)):
            for name, p in blk.named_parameters():
                if name.endswith(".bias"):
                    p.requires_grad_(True); names.append(f"block{i}.{name}")
    else:
        for name, p in model.backbone.named_parameters():
            if name.endswith(".bias") and not any(x in name for x in LN_EXCLUDE):
                p.requires_grad_(True); names.append(name)
    return {"bias_tensors": len(names), "scope": SCOPE, "bias_names_sample": names[:3] + names[-3:]}


def build(fm: str, method: str, cfg: dict, device):
    """Model with exactly the parameters of `method` trainable (head always trained)."""
    import benchmark.config_build as CB
    from benchmark import protocol as P
    from core.protocol import models_by_key
    spec = models_by_key()[fm]
    depth = {"frozen": 0, "partial": selected_depth(fm), "full": int(spec["n_blocks"])}.get(method, 0)
    hp = P.frozen_hp(depth)
    run_cfg = CB.build_config(spec, hp, f"ab_{fm}_{method}", P.HPO_MAX_EPOCHS, P.HPO_PATIENCE, P.HPO_SEED)
    torch.manual_seed(P.HPO_SEED)  # head and adapter initialisation
    model = _BUILD_MODEL(spec, hp, run_cfg, torch.device("cpu"))
    info = {"unfrozen_blocks": depth}
    if method in ("lora", "dora"):
        info.update(apply_adapters(model, method, cfg["methods"][method]))
    elif method == "layernorm":
        info.update(enable_layernorm(model))
    elif method == "bitfit":
        info.update(enable_bias(model))
    for p in model.parameters():
        if T._is_head_module_param(model, p):
            p.requires_grad_(True)
    return spec, hp, run_cfg, model.to(device), info


def param_groups_factory(cfg: dict, method: str):
    """Head at head_lr; PEFT params at the method LR (no layer-wise decay);
    frozen/partial/full keep the shared recipe (layer-wise decay)."""
    if method not in PEFT:
        return _PARAM_GROUPS
    mc = cfg["methods"][method]

    def groups(model, encoder_lr, head_lr, weight_decay, layerwise_decay, is_cnn):
        head, peft = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (head if MS._is_head_param(name) else peft).append(p)
        assert head and peft, (len(head), len(peft))
        return [{"params": head, "lr": head_lr, "weight_decay": weight_decay},
                {"params": peft, "lr": float(mc["lr"]), "weight_decay": float(mc["weight_decay"])}]
    return groups


def parameter_audit(model: nn.Module, method: str) -> dict:
    """Trainable parameter count per family; asserts the method's contract."""
    fam = {"head": 0, "adapter": 0, "magnitude": 0, "layernorm": 0, "bias": 0, "block_other": 0, "encoder_other": 0}
    ln_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    block_ids = {id(p) for b in MS.transformer_blocks(model) for p in b.parameters()}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if MS._is_head_param(name):
            k = "head"
        elif ".adapters." in name:
            k = "adapter"
        elif ".magnitudes." in name:
            k = "magnitude"
        elif id(p) in ln_ids:
            k = "layernorm"
        elif method == "bitfit" and name.endswith(".bias"):
            k = "bias"
        elif id(p) in block_ids:
            k = "block_other"
        else:
            k = "encoder_other"
        fam[k] += p.numel()
    assert fam["head"] > 0, "head must be trained in every method"
    outside = [n for n, p in model.named_parameters()
               if p.requires_grad and not MS._is_head_param(n) and id(p) not in block_ids]
    if SCOPE == "blocks" or method not in ("layernorm", "bitfit"):
        assert not outside, f"{method}: trainable encoder parameters outside the transformer blocks: {outside[:4]}"
    allowed = {"frozen": {"head"}, "layernorm": {"head", "layernorm"}, "lora": {"head", "adapter"},
               "bitfit": {"head", "bias", "layernorm"},
               "dora": {"head", "adapter", "magnitude"},
               "partial": {"head", "layernorm", "block_other"}, "full": {"head", "layernorm", "block_other"}}[method]
    bad = {k for k, v in fam.items() if v and k not in allowed}
    assert not bad, f"{method}: unexpected trainable families {bad}"
    if method == "dora":
        assert fam["magnitude"] > 0
    if method in ("lora", "dora"):
        assert fam["adapter"] > 0
    if method == "layernorm":
        assert fam["layernorm"] > 0
    if method == "bitfit":
        assert fam["bias"] > 0
        w = [n for n, p in model.named_parameters() if p.requires_grad and not MS._is_head_param(n) and not n.endswith(".bias")]
        assert not w, f"bitfit: non-bias encoder tensors trainable: {w[:3]}"
    return fam


def gradient_check(model, dataset, idx, run_cfg, spec, device) -> dict:
    """One train-mode forward/backward: every trainable tensor must receive a finite
    gradient, nonzero except LoRA A (zero at init because B = 0); frozen tensors must
    receive none. Nothing is stepped; gradients are cleared afterwards."""
    from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset
    _, va_tf, proc, fv = T.resolve_transforms(spec, run_cfg)
    xb, yb = next(iter(create_dataloader_from_dataset(dataset, np.asarray(idx[:8]), run_cfg, "test", va_tf, proc, fv)))
    yb = yb["class"] if isinstance(yb, dict) else yb
    # Train mode: some wrappers (CONCH) disable encoder gradients in eval mode. Buffers
    # (head BatchNorm statistics) are restored afterwards so the check leaves no trace.
    buffers = {n: b.detach().clone() for n, b in model.named_buffers()}
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(xb.to(device))
    out = next(iter(out.values())) if isinstance(out, dict) else out
    nn.functional.cross_entropy(out.float(), torch.as_tensor(yb).long().to(device)).backward()
    none, zero, ok = [], [], 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"frozen param got grad: {name}"
            continue
        if p.grad is None:
            none.append(name); continue
        assert torch.isfinite(p.grad).all(), name
        if p.grad.abs().sum() == 0 and not name.endswith(".A"):
            zero.append(name)
        ok += 1
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for n, b in model.named_buffers():
            b.copy_(buffers[n])
    model.eval()
    assert not none, f"trainable params without gradient: {none[:5]}"
    assert not zero, f"trainable params with all-zero gradient: {zero[:5]}"
    return {"grad_tensors_checked": ok}


def trained_state(model: nn.Module) -> dict:
    """Trainable parameters + non-backbone buffers (head BatchNorm statistics)."""
    sd = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    sd.update({n: b.detach().cpu().clone() for n, b in model.named_buffers() if not n.startswith("backbone.")})
    return sd


def logits_for(model, dataset, idx, run_cfg, spec, device):
    from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset
    _, va_tf, proc, fv = T.resolve_transforms(spec, run_cfg)
    loader = create_dataloader_from_dataset(dataset, np.asarray(idx, dtype=np.int64), run_cfg, "test", va_tf, proc, fv)
    return T.collect_logits(model, loader, device, use_amp=device.type == "cuda")


def heldout_metrics(y, logits) -> dict:
    from sklearn.metrics import f1_score, recall_score
    from core.metrics import classification_metrics
    from core.protocol import THRESHOLD_DEFAULT
    m = classification_metrics(y, logits, threshold=THRESHOLD_DEFAULT)
    e = np.exp(logits - logits.max(1, keepdims=True)); p = e[:, 1] / e.sum(1)
    pred = (p >= THRESHOLD_DEFAULT).astype(int)
    m.update(f1_macro=float(f1_score(y, pred, average="macro")),
             sens_nonproliferative=float(recall_score(y, pred, pos_label=0)),
             sens_proliferative=float(recall_score(y, pred, pos_label=1)))
    return m


# ------------------------------------------------------------------- main ----
def run(fm: str, method: str, fold: int, micro: int = 32, smoke: bool = False) -> Path:
    import core.protocol as P2
    from benchmark import protocol as P
    from core.splits import load_index_table
    from benchmark.paths import HDF5_PATH
    from benchmark.splits import inner_indices, load_locked_splits
    from main_utils.datasets_utils import HDF5Dataset

    out = result_path(fm, method, fold, smoke)
    if out.exists():
        log.info("skip existing %s", out)
        return out
    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    effective = P.BATCH_SIZE * P.ACCUMULATION_STEPS
    assert effective % micro == 0
    P.BATCH_SIZE, P.ACCUMULATION_STEPS = micro, effective // micro  # data-loader batch
    P2.ACCUMULATION_STEPS = effective // micro                    # trainer accumulation

    locked = load_locked_splits()
    df = load_index_table(); df["biopsy_id"] = df["biopsy_id"].astype(str)
    tr, va, ytr = inner_indices(df, locked, fold)
    test_bios = set(map(str, locked["test_biopsies"]))
    assert set(df.loc[df["index"].isin(np.r_[tr, va]), "biopsy_id"]).isdisjoint(test_bios), "held-out leak"
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)
    if smoke:
        rng = np.random.default_rng(0)
        tr, va, test_idx = np.sort(rng.choice(tr, 96, replace=False)), np.sort(rng.choice(va, 48, replace=False)), test_idx[:48]
        ytr = df.set_index("index").loc[tr, "y"].to_numpy()
    dataset = HDF5Dataset(hdf5_file=str(HDF5_PATH), indices=df["index"].to_numpy(), transform=None, processor=None,
                          for_vision=False, cache_in_memory=P.CACHE_IN_MEMORY and not smoke, label_names=["class"])

    spec, hp, run_cfg, model, info = build(fm, method, cfg, device)
    info["trainable_by_family"] = parameter_audit(model, method)
    info.update(gradient_check(model, dataset, va, run_cfg, spec, device))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    log.info("%s %s fold%d trainable=%d / %d %s", fm, method, fold, n_trainable, n_total, info)

    T.build_model = lambda *a, **k: model           # train_one_split uses the prepared model
    T.adamw_param_groups = param_groups_factory(cfg, method)
    stamps = []
    if device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    res = T.train_one_split(spec, hp, run_cfg, dataset, tr, va, ytr, device,
                            epochs=1 if smoke else P.HPO_MAX_EPOCHS, patience=P.HPO_PATIENCE, seed=P.HPO_SEED,
                            trial_report=lambda ep, ba: stamps.append(time.time() - t0))
    train_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    peak_res = torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else float("nan")
    T.build_model, T.adamw_param_groups = _BUILD_MODEL, _PARAM_GROUPS
    for h, s in zip(res["history"], stamps):
        h["elapsed_s"] = s
    best = res.pop("_model")

    y, logits = logits_for(best, dataset, test_idx, run_cfg, spec, device)
    held = heldout_metrics(y, logits)
    _, lv_dev = logits_for(best, dataset, va[:64], run_cfg, spec, device)

    ck = CKPT / fm / method / f"fold{fold}{'_smoke' if smoke else ''}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"trained_state": trained_state(best), "fm": fm, "method": method, "fold": fold,
                "method_config": cfg["methods"][method], "hp": hp}, ck)
    del best, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Reload check: fresh pretrained build + saved tensors reproduce development logits.
    _, _, _, fresh, _ = build(fm, method, cfg, device)
    _, lv_untrained = logits_for(fresh, dataset, va[:64], run_cfg, spec, device)
    pre_reload_diff = float(np.abs(lv_untrained - lv_dev).max())
    assert pre_reload_diff > 1e-4, "trained and untrained models agree; training changed nothing"
    saved = torch.load(ck, map_location="cpu")["trained_state"]
    init = trained_state(fresh)
    enc_keys = [k for k in saved if k in init and not MS._is_head_param(k) and saved[k].is_floating_point()]
    encoder_update = max((float((saved[k] - init[k]).abs().max()) for k in enc_keys), default=0.0)
    if method != "frozen":
        assert encoder_update > 0, "encoder-side trainable tensors did not change"
    inc = fresh.load_state_dict(saved, strict=False)
    assert not inc.unexpected_keys, inc.unexpected_keys[:5]
    assert not set(inc.missing_keys) & set(trained_state(fresh)), "a trained tensor was not restored"
    _, lv_reload = logits_for(fresh, dataset, va[:64], run_cfg, spec, device)
    reload_diff = float(np.abs(lv_reload - lv_dev).max())
    assert reload_diff < 1e-2, f"checkpoint reload mismatch {reload_diff}"
    del fresh

    out.parent.mkdir(parents=True, exist_ok=True)
    e = np.exp(logits - logits.max(1, keepdims=True))
    bio = df.set_index("index").loc[test_idx, "biopsy_id"].to_numpy()
    pd.DataFrame({"patch_index": test_idx, "biopsy_id": bio, "y_true": y, "prob_proliferative": e[:, 1] / e.sum(1),
                  "logit_0": logits[:, 0], "logit_1": logits[:, 1]}).to_csv(
        out.with_name(out.stem + "_heldout_predictions.csv.gz"), index=False)
    record = {
        "fm": fm, "display": spec["display"], "method": method, "fold": fold, "smoke": smoke, "seed": P.HPO_SEED,
        "split": "biopsy-grouped development fold of the 66 development biopsies; held-out = 12 locked biopsies",
        "checkpoint_selection": "best development-fold balanced accuracy (held-out never used)",
        "hp": hp, "method_config": cfg["methods"][method], **info,
        "micro_batch": micro, "accumulation_steps": effective // micro, "effective_batch": effective,
        "n_trainable": int(n_trainable), "n_total": int(n_total),
        "best_epoch": res["best_epoch"], "epochs_run": len(res["history"]),
        "train_seconds": train_s, "peak_gpu_mem_allocated_gib": peak, "peak_gpu_mem_reserved_gib": peak_res,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "n_train": int(len(tr)), "n_dev": int(len(va)), "n_heldout": int(len(test_idx)),
        "development": res["val_metrics"], "heldout": held, "history": res["history"],
        "reload_max_abs_logit_diff": reload_diff, "untrained_vs_trained_max_abs_logit_diff": pre_reload_diff,
        "encoder_trainable_max_abs_update": encoder_update,
        "checkpoint": str(ck),
        "slurm_job_id": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "host": os.uname().nodename,
    }
    out.write_text(json.dumps(record, indent=2, default=float))
    log.info("wrote %s heldout BA=%.4f dev BA=%.4f", out, held["ba"], res["val_metrics"]["ba"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", required=True, choices=FMS)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--fold", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch; writes *_smoke files")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(run(a.fm, a.method, a.fold, a.micro_batch, a.smoke))


if __name__ == "__main__":
    main()
