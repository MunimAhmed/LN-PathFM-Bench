"""Head swap, CNN freeze, and layer-wise AdamW param groups."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class LinearHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def _first_linear_in(module: nn.Module) -> Optional[nn.Linear]:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            return m
    return None


def _infer_in_dim(head: nn.Module, fallback: Optional[int] = None) -> int:
    lin = _first_linear_in(head)
    if lin is not None:
        return int(lin.in_features)
    if fallback is not None:
        return int(fallback)
    raise ValueError("Cannot infer head input dimension")


def set_classification_head(model: nn.Module, head_type: str, dropout_p: float, num_classes: int = 2) -> None:
    """Replace the existing head with linear or the shared 3-layer MLP."""
    if hasattr(model, "head"):
        in_dim = _infer_in_dim(model.head)
        model.head = LinearHead(in_dim, num_classes, dropout_p) if head_type == "linear" else MLPHead(in_dim, num_classes, dropout_p)
        return
    if hasattr(model, "fc"):
        in_dim = _infer_in_dim(model.fc)
        if head_type == "linear":
            model.fc = nn.Linear(in_dim, num_classes)
            model.dropout = nn.Dropout(dropout_p)
        else:
            model.fc = MLPHead(in_dim, num_classes, dropout_p)
            model.dropout = nn.Identity()
        return
    raise ValueError(f"No head/fc on {type(model)}")


def _as_block_list(obj) -> Optional[List[nn.Module]]:
    if obj is None:
        return None
    if isinstance(obj, (nn.Sequential, nn.ModuleList)):
        blocks = list(obj)
        return blocks or None
    try:
        blocks = list(obj)
    except TypeError:
        return None
    if blocks and all(isinstance(b, nn.Module) for b in blocks):
        return blocks
    return None


def transformer_blocks(model: nn.Module) -> Optional[Sequence[nn.Module]]:
    """Locate ViT / OpenCLIP transformer blocks for last-N unfreeze.

    CONCH (CoCa) stores the vision tower at ``backbone.visual.trunk.blocks``,
    not ``backbone.blocks``. Classic OpenCLIP uses
    ``visual.transformer.resblocks``.
    """
    backbone = getattr(model, "backbone", None) or getattr(model, "base", None) or model
    visual = getattr(backbone, "visual", None)
    if visual is not None:
        trunk = getattr(visual, "trunk", None)
        blocks = _as_block_list(getattr(trunk, "blocks", None)) if trunk is not None else None
        if blocks:
            return blocks
        transformer = getattr(visual, "transformer", None)
        if transformer is not None:
            blocks = _as_block_list(getattr(transformer, "resblocks", None)) or _as_block_list(
                getattr(transformer, "blocks", None)
            )
            if blocks:
                return blocks
    blocks = _as_block_list(getattr(backbone, "blocks", None))
    if blocks:
        return blocks
    enc = getattr(backbone, "encoder", None)
    if enc is not None:
        blocks = _as_block_list(getattr(enc, "layer", None)) or _as_block_list(getattr(enc, "layers", None))
        if blocks:
            return blocks
    return None


def cnn_blocks(model: nn.Module) -> List[nn.Module]:
    base = getattr(model, "base", model)
    blocks: List[nn.Module] = []
    if hasattr(base, "layer1"):
        for name in ("layer1", "layer2", "layer3", "layer4"):
            stage = getattr(base, name, None)
            if stage is None:
                continue
            blocks.extend(list(stage))
        return blocks
    # timm EfficientNet / RegNet: Sequential stages of inverted-residual blocks.
    timm_blocks = getattr(base, "blocks", None)
    if timm_blocks is not None:
        for stage in timm_blocks:
            if isinstance(stage, (nn.Sequential, nn.ModuleList)):
                blocks.extend(list(stage))
            else:
                blocks.append(stage)
        if blocks:
            return blocks
    feats = getattr(base, "features", None)
    if feats is not None:
        for name, child in feats.named_children():
            if "denseblock" in name.lower() or "block" in name.lower():
                blocks.append(child)
        if blocks:
            return blocks
    return [m for m in base.children() if isinstance(m, nn.Module) and any(p.requires_grad is False or True for p in m.parameters())]


def freeze_encoder_keep_last_n(model: nn.Module, n_unfreeze: int, is_cnn: bool) -> int:
    """Freeze encoder; unfreeze last n blocks/stages. Head remains trainable. Returns actual n."""
    blocks = cnn_blocks(model) if is_cnn else transformer_blocks(model)
    backbone = getattr(model, "backbone", None) or getattr(model, "base", None)
    if backbone is not None:
        for p in backbone.parameters():
            p.requires_grad = False
    n_want = max(0, int(n_unfreeze))
    if not blocks:
        if n_want > 0:
            raise RuntimeError(
                f"Cannot unfreeze last {n_want} blocks: no transformer/CNN "
                f"blocks found on {type(model).__name__}."
            )
        return 0
    n_total = len(blocks)
    n = min(n_want, n_total)
    if is_cnn and n_want >= n_total and backbone is not None:
        for p in backbone.parameters():
            p.requires_grad = True
        return n_total
    if n > 0:
        for b in blocks[n_total - n :]:
            for p in b.parameters():
                p.requires_grad = True
    return n


def _is_head_param(name: str) -> bool:
    n = name.lower()
    return n.startswith("head") or n.startswith("fc") or ".head." in n or n.startswith("classifier")


def adamw_param_groups(
    model: nn.Module,
    encoder_lr: float,
    head_lr: float,
    weight_decay: float,
    layerwise_decay: float,
    is_cnn: bool,
) -> List[Dict]:
    blocks = cnn_blocks(model) if is_cnn else (transformer_blocks(model) or [])
    block_ids = {id(p): i for i, b in enumerate(blocks) for p in b.parameters()}
    n_blocks = max(len(blocks), 1)

    head_params, encoder_by_block, encoder_other = [], {i: [] for i in range(n_blocks)}, []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_head_param(name) or id(p) not in block_ids and (
            name.startswith("head") or name.startswith("fc") or name.startswith("dropout")
        ):
            head_params.append(p)
            continue
        bid = block_ids.get(id(p))
        if bid is None:
            encoder_other.append(p)
        else:
            encoder_by_block[bid].append(p)

    groups = []
    if head_params:
        groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    if encoder_other:
        groups.append({"params": encoder_other, "lr": encoder_lr, "weight_decay": weight_decay})
    # Last block gets encoder_lr; earlier unfrozen blocks decay toward the stem.
    for i in range(n_blocks):
        params = encoder_by_block[i]
        if not params:
            continue
        distance_from_last = (n_blocks - 1) - i
        lr = encoder_lr * (layerwise_decay ** distance_from_last)
        groups.append({"params": params, "lr": lr, "weight_decay": weight_decay})
    if not groups:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": head_lr, "weight_decay": weight_decay}]
    return groups


def count_trainable(model: nn.Module) -> Tuple[int, int]:
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return train, total
