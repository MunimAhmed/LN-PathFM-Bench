"""One train/validate run: model build, layer-wise optimizer, early stopping, logits collection."""

from __future__ import annotations

import copy
import gc
import logging
import math
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

from main_utils.hyperparameters_utils.loss_functions_utils import (
    FocalLoss,
    ReverseCrossEntropyLoss,
    TotalCrossEntropyLoss,
)
from main_utils.models_utils import get_bayesian_model
from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset
from main_utils.train_utils.setup_transforms_and_processor import setup_transforms_and_processor

from . import protocol as P
from .metrics import classification_metrics
from .model_surgery import (
    adamw_param_groups,
    count_trainable,
    freeze_encoder_keep_last_n,
    set_classification_head,
)

logger = logging.getLogger("core")


def resolve_transforms(spec: Dict[str, Any], config):
    """Albumentations train/val transforms. ViT-B uses timm, not the HF processor."""
    transform_train, transform_val, processor, for_vision = setup_transforms_and_processor(config)
    name = str(spec.get("key") or getattr(config.model, "name", "")).lower()
    if name == "vision":
        from main_utils.augmentations_utils import get_augmentation_pipeline, resolve_normalization

        mean, std, input_size = resolve_normalization(config)
        transform_train = get_augmentation_pipeline(config.augmentation.type, input_size, mean=mean, std=std)
        transform_val = get_augmentation_pipeline("none", input_size, mean=mean, std=std)
        processor = None
        for_vision = False
    return transform_train, transform_val, processor, for_vision


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pos_weight_value(kind: str, y_train: np.ndarray) -> float:
    n0 = max(int((y_train == 0).sum()), 1)
    n1 = max(int((y_train == 1).sum()), 1)
    ratio = n0 / n1
    if kind == "one":
        return 1.0
    if kind == "sqrt":
        return float(math.sqrt(ratio))
    return float(ratio)


class _ReverseCECriterion(nn.Module):
    """Wrap ReverseCrossEntropyLoss so trainer can call criterion(logits, labels)."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor = None) -> torch.Tensor:
        return self.inner(inputs)


def make_criterion(hp: Dict[str, Any], y_train: np.ndarray, device: torch.device) -> nn.Module:
    loss = hp["loss"]
    ls = 0.0 if loss in ("focal", "reverse_ce") else float(hp.get("label_smoothing", 0.0))

    weight = None
    if loss in ("weighted_ce", "focal") or (
        loss == "total_ce" and hp.get("pos_weight", "one") != "one"
    ):
        w = pos_weight_value(hp.get("pos_weight", "one"), y_train)
        weight = torch.tensor([1.0, w], dtype=torch.float32, device=device)

    if loss == "ce":
        return nn.CrossEntropyLoss(label_smoothing=ls)
    if loss == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=ls)
    if loss == "focal":
        return FocalLoss(gamma=float(hp["focal_gamma"]), weight=weight, reduction="mean")
    if loss == "total_ce":
        return TotalCrossEntropyLoss(
            ce_loss=nn.CrossEntropyLoss(weight=weight, label_smoothing=ls),
            rce_loss=ReverseCrossEntropyLoss(reduction="mean", weight=weight),
            ce_weight=float(hp.get("total_ce_weight", 1.0)),
            rce_weight=float(hp.get("total_rce_weight", 1.0)),
        )
    if loss == "reverse_ce":
        return _ReverseCECriterion(ReverseCrossEntropyLoss(reduction="mean"))
    raise ValueError(f"Unknown loss {loss!r}")


def build_model(spec: Dict[str, Any], hp: Dict[str, Any], config, device: torch.device) -> nn.Module:
    heads = {config.model.label: config.model.num_classes}
    is_cnn = bool(spec.get("is_cnn"))
    oom_names = {"hoptimus", "prov_gigapath", "uni2", "virchow2", "midnight", "vit_giant_baseline"}
    use_ckpt = spec["key"] in oom_names or hp["trainable_depth"] >= 12
    model = get_bayesian_model(
        model_name=config.model.name,
        heads=heads,
        input_size=config.model.input_size,
        use_checkpointing=use_ckpt,
        dropout_p=float(hp["dropout"]),
        device=device,
        hf_model_id=getattr(config.model, "hf_model_id", None),
        fine_tune_last_n_blocks=int(hp["trainable_depth"]),
    )
    set_classification_head(model, hp["head"], float(hp["dropout"]), num_classes=2)
    n_unfrozen = freeze_encoder_keep_last_n(model, int(hp["trainable_depth"]), is_cnn=is_cnn)
    for p in model.parameters():
        if _is_head_module_param(model, p):
            p.requires_grad = True
    n_train, n_total = count_trainable(model)
    logger.info(
        "[%s] last-N=%s unfrozen_blocks=%s trainable=%s / %s",
        spec.get("key"), hp["trainable_depth"], n_unfrozen, n_train, n_total,
    )
    return model.to(device)


def _is_head_module_param(model: nn.Module, param: nn.Parameter) -> bool:
    for name, p in model.named_parameters():
        if p is param:
            n = name.lower()
            return n.startswith("head") or n.startswith("fc") or ".head." in n
    return False


@torch.no_grad()
def collect_logits(model: nn.Module, loader, device: torch.device, use_amp: bool) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, logs = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        if isinstance(yb, dict):
            yb = yb["class"]
        with autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(xb)
        if isinstance(out, dict):
            out = next(iter(out.values()))
        logs.append(out.float().cpu())
        ys.append(yb.cpu() if torch.is_tensor(yb) else torch.as_tensor(yb))
    return torch.cat(ys).numpy().astype(int), torch.cat(logs).numpy()


@torch.no_grad()
def collect_mc_logits(model: nn.Module, loader, device: torch.device, t: int, use_amp: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Return logits (T, N, C) with BN frozen and dropout active."""
    ys, passes = None, []
    for _ in range(t):
        model.eval()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.train()
        logs = []
        labels = []
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            if isinstance(yb, dict):
                yb = yb["class"]
            with autocast("cuda", enabled=use_amp and device.type == "cuda"):
                try:
                    out = model(xb, mc_dropout=True)
                except TypeError:
                    out = model(xb)
            if isinstance(out, dict):
                out = next(iter(out.values()))
            logs.append(out.float().cpu())
            labels.append(yb.cpu() if torch.is_tensor(yb) else torch.as_tensor(yb))
        passes.append(torch.cat(logs))
        if ys is None:
            ys = torch.cat(labels).numpy().astype(int)
    model.eval()
    return ys, torch.stack(passes, dim=0).numpy()


def train_one_split(
    spec: Dict[str, Any],
    hp: Dict[str, Any],
    config,
    full_dataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    epochs: int,
    patience: int,
    seed: int,
    trial_report: Optional[Callable[[int, float], None]] = None,
    should_prune: Optional[Callable[[], bool]] = None,
    ckpt_path: Optional[str] = None,
) -> Dict[str, Any]:
    set_seed(seed)
    is_cnn = bool(spec.get("is_cnn"))
    transform_train, transform_val, processor, for_vision = resolve_transforms(spec, config)

    train_loader = create_dataloader_from_dataset(
        full_dataset, train_idx, config, "train", transform_train, processor, for_vision
    )
    val_loader = create_dataloader_from_dataset(
        full_dataset, val_idx, config, "validate", transform_val, processor, for_vision
    )

    model = build_model(spec, hp, config, device)
    n_train, n_total = count_trainable(model)
    criterion = make_criterion(hp, y_train, device)
    groups = adamw_param_groups(
        model,
        encoder_lr=float(hp["encoder_lr"]),
        head_lr=float(hp["head_lr"]),
        weight_decay=float(hp["weight_decay"]),
        layerwise_decay=float(hp["layerwise_lr_decay"]),
        is_cnn=is_cnn,
    )
    optimizer = AdamW(groups)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / P.ACCUMULATION_STEPS))
    total_steps = steps_per_epoch * epochs
    warmup = int(float(hp["warmup_fraction"]) * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)
    scaler = None
    if device.type == "cuda" and P.MIXED_PRECISION:
        try:
            scaler = GradScaler("cuda")
        except TypeError:
            scaler = torch.cuda.amp.GradScaler()

    best = {"ba": -1.0, "epoch": 0, "metrics": None, "state": None}
    stale = 0
    history = []
    use_amp = scaler is not None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running, seen = 0.0, 0
        for bidx, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device, non_blocking=True)
            if isinstance(yb, dict):
                yb = yb["class"]
            if not torch.is_tensor(yb):
                yb = torch.as_tensor(yb)
            yb = yb.to(device, non_blocking=True).long()
            with autocast("cuda", enabled=use_amp):
                out = model(xb)
                if isinstance(out, dict):
                    out = next(iter(out.values()))
                loss = criterion(out, yb) / P.ACCUMULATION_STEPS
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.item()) * P.ACCUMULATION_STEPS * xb.size(0)
            seen += xb.size(0)
            if (bidx + 1) % P.ACCUMULATION_STEPS == 0 or (bidx + 1) == len(train_loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), P.GRADIENT_CLIP)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), P.GRADIENT_CLIP)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        yv, lv = collect_logits(model, val_loader, device, use_amp)
        metrics = classification_metrics(yv, lv, threshold=P.THRESHOLD_DEFAULT)
        metrics["train_loss"] = running / max(seen, 1)
        history.append({"epoch": epoch, **metrics})
        logger.info(
            "[%s] epoch %d/%d val BA=%.4f F1=%.4f AUPRC=%.4f",
            spec["key"], epoch, epochs, metrics["ba"], metrics["prolif_f1"], metrics["prolif_auprc"],
        )
        if trial_report is not None:
            trial_report(epoch, float(metrics["ba"]))
        if should_prune is not None and should_prune():
            raise _Pruned()

        if metrics["ba"] > best["ba"] + P.EARLY_STOP_DELTA:
            best = {
                "ba": float(metrics["ba"]),
                "epoch": epoch,
                "metrics": metrics,
                "state": copy.deepcopy(model.state_dict()),
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
        if ckpt_path:
            torch.save({"model_state_dict": best["state"], "hp": hp, "spec_key": spec["key"]}, ckpt_path)

    yv, lv = collect_logits(model, val_loader, device, use_amp)
    final_metrics = classification_metrics(yv, lv, threshold=P.THRESHOLD_DEFAULT)
    out = {
        "best_epoch": best["epoch"],
        "n_trainable": n_train,
        "n_params": n_total,
        "history": history,
        "val_metrics": final_metrics,
        "val_ba": float(final_metrics["ba"]),
    }
    # Keep state in RAM only when caller needs it for inference.
    out["_model"] = model
    return out


class _Pruned(Exception):
    pass


def release_run(result: Dict[str, Any]) -> None:
    model = result.pop("_model", None)
    if model is not None:
        del model
    result.pop("state", None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
