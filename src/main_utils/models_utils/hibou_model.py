# src/main_utils/models_utils/hibou_model.py
"""Hibou-L (HistAI) wrapper. Same last-N + MLP head pattern as Phikon."""

from typing import Any, Dict, Optional

import torch.nn as nn
from transformers import AutoModel


def _get_transformer_blocks(backbone: nn.Module):
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        return backbone.encoder.layer
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layers"):
        return backbone.encoder.layers
    if hasattr(backbone, "blocks"):
        return backbone.blocks
    return None


def _extract_pixel_values(x):
    if isinstance(x, dict):
        if "pixel_values" in x:
            return x["pixel_values"]
        for k in ("inputs", "x", "image", "images"):
            if k in x:
                return x[k]
        raise KeyError("Input dict does not contain 'pixel_values' (or known fallback keys).")
    return x


def _enable_dropout_keep_bn_eval(module: nn.Module) -> None:
    module.train()
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()


class _MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3):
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


def _load_hibou_backbone(hf_model_id: str):
    # HistAI ships a DINOv2 variant with registers; remote code is required.
    return AutoModel.from_pretrained(hf_model_id, trust_remote_code=True)


class HibouSingleHead(nn.Module):
    def __init__(
        self,
        hf_model_id: str,
        num_classes: int,
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
    ):
        super().__init__()
        self.backbone = _load_hibou_backbone(hf_model_id)
        hidden = int(self.backbone.config.hidden_size)
        self.head = _MLPHead(hidden, int(num_classes), dropout=dropout_p)

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ Hibou: cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Hibou: unfreezing last {n_unfreeze}/{n_total} blocks + head")

    def forward(
        self,
        x: Optional[Any] = None,
        pixel_values: Optional[Any] = None,
        mc_dropout: bool = False,
        **kwargs
    ):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        out = self.backbone(pixel_values=pixel_values)
        cls = out.last_hidden_state[:, 0, :]
        logits = self.head(cls)

        if mc_dropout:
            self.head.train(prev_head_training)
        return logits


class HibouMultiHead(nn.Module):
    def __init__(
        self,
        hf_model_id: str,
        heads: Dict[str, int],
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
    ):
        super().__init__()
        self.backbone = _load_hibou_backbone(hf_model_id)
        hidden = int(self.backbone.config.hidden_size)
        self.heads = nn.ModuleDict({
            name: _MLPHead(hidden, int(n_cls), dropout=dropout_p)
            for name, n_cls in heads.items()
        })

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ Hibou: cannot find transformer blocks; training heads-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Hibou: unfreezing last {n_unfreeze}/{n_total} blocks + heads")

    def forward(
        self,
        x: Optional[Any] = None,
        pixel_values: Optional[Any] = None,
        mc_dropout: bool = False,
        **kwargs
    ):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_training = {k: head.training for k, head in self.heads.items()}
        if mc_dropout:
            for head in self.heads.values():
                _enable_dropout_keep_bn_eval(head)

        out = self.backbone(pixel_values=pixel_values)
        cls = out.last_hidden_state[:, 0, :]
        logits_dict = {name: head(cls) for name, head in self.heads.items()}

        if mc_dropout:
            for name, head in self.heads.items():
                head.train(prev_training[name])
        return logits_dict


def get_hibou_model(
    model_name: str,
    heads: Dict[str, int],
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
) -> nn.Module:
    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return HibouSingleHead(
            hf_model_id=model_name,
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
        )
    return HibouMultiHead(
        hf_model_id=model_name,
        heads=heads,
        dropout_p=dropout_p,
        fine_tune_last_n_blocks=fine_tune_last_n_blocks,
    )
