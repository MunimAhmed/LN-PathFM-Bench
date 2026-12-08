# src/main_utils/models_utils/phikon_model.py

import torch
import torch.nn as nn
from transformers import AutoModel
from typing import Optional, Dict, Any


def _get_transformer_blocks(backbone: nn.Module):
    """
    Try common HF vision-transformer structures.
    This lets us unfreeze the last N blocks for fine-tuning.
    """
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        return backbone.encoder.layer
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layers"):
        return backbone.encoder.layers

    if hasattr(backbone, "vision_model") and hasattr(backbone.vision_model, "encoder"):
        enc = backbone.vision_model.encoder
        if hasattr(enc, "layers"):
            return enc.layers
        if hasattr(enc, "layer"):
            return enc.layer

    if hasattr(backbone, "blocks"):
        return backbone.blocks

    return None


def _extract_pixel_values(x):
    """
    Robustly extract pixel_values from:
      - a tensor (already pixel_values)
      - a dict from HF processors: {"pixel_values": tensor, ...}
    """
    if isinstance(x, dict):
        if "pixel_values" in x:
            return x["pixel_values"]
        # fallback (some pipelines use "inputs" or similar)
        for k in ("inputs", "x", "image", "images"):
            if k in x:
                return x[k]
        raise KeyError("Input dict does not contain 'pixel_values' (or known fallback keys).")
    return x


def _enable_dropout_keep_bn_eval(module: nn.Module) -> None:
    """
    Enable Dropout layers (train mode) while keeping BatchNorm layers in eval mode.
    Useful for MC Dropout during evaluation without drifting BN statistics.
    """
    # Set everything to train first (activates dropout)
    module.train()

    # Then force all BatchNorm layers back to eval
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()


class _MLPHead(nn.Module):
    """
    Same style as your Phikon head (BN + GELU + Dropout).
    """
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


class PhikonSingleHead(nn.Module):
    """
    Returns logits: [B, num_classes]
    Exposes:
      - self.backbone
      - self.head
    """
    def __init__(
        self,
        hf_model_id: str,
        num_classes: int,
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(hf_model_id)
        hidden = int(self.backbone.config.hidden_size)

        self.head = _MLPHead(hidden, int(num_classes), dropout=dropout_p)

        # Freeze all backbone params by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N transformer blocks (if possible)
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ Phikon: cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Phikon: unfreezing last {n_unfreeze}/{n_total} blocks + head")

    def forward(
        self,
        x: Optional[Any] = None,
        pixel_values: Optional[Any] = None,
        mc_dropout: bool = False,
        **kwargs
    ):
        """
        Accepts mc_dropout to be compatible with the existing training loop:
          outputs = model(inputs, mc_dropout=False)

        If mc_dropout=True (typically during evaluation MC sampling),
        we enable dropout in the head while keeping BN layers in eval mode.
        """
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        # Temporarily toggle head mode for MC Dropout (without messing BN)
        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)
        else:
            # keep whatever global mode set by model.train()/model.eval()
            pass

        out = self.backbone(pixel_values=pixel_values)
        cls = out.last_hidden_state[:, 0, :]  # CLS token
        logits = self.head(cls)

        # restore head mode so we don't permanently change state
        if mc_dropout:
            self.head.train(prev_head_training)

        return logits


class PhikonMultiHead(nn.Module):
    """
    Returns dict of logits:
      { head_name: [B, num_classes_for_head], ... }
    Exposes:
      - self.backbone
      - self.heads (ModuleDict)
    """
    def __init__(
        self,
        hf_model_id: str,
        heads: Dict[str, int],
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(hf_model_id)
        hidden = int(self.backbone.config.hidden_size)

        self.heads = nn.ModuleDict({
            name: _MLPHead(hidden, int(n_cls), dropout=dropout_p)
            for name, n_cls in heads.items()
        })

        # Freeze all backbone params by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N transformer blocks (if possible)
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ Phikon: cannot find transformer blocks; training heads-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Phikon: unfreezing last {n_unfreeze}/{n_total} blocks + heads")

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

        # Temporarily toggle each head for MC Dropout
        prev_training = {k: head.training for k, head in self.heads.items()}
        if mc_dropout:
            for head in self.heads.values():
                _enable_dropout_keep_bn_eval(head)

        out = self.backbone(pixel_values=pixel_values)
        cls = out.last_hidden_state[:, 0, :]
        logits_dict = {name: head(cls) for name, head in self.heads.items()}

        # restore
        if mc_dropout:
            for name, head in self.heads.items():
                head.train(prev_training[name])

        return logits_dict


def get_phikon_model(
    model_name: str,
    heads: Dict[str, int],
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
) -> nn.Module:
    """
    Factory that mirrors get_bayesian_model style:
      - single head => PhikonSingleHead
      - multi head  => PhikonMultiHead
    """
    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return PhikonSingleHead(
            hf_model_id=model_name,
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
        )

    return PhikonMultiHead(
        hf_model_id=model_name,
        heads=heads,
        dropout_p=dropout_p,
        fine_tune_last_n_blocks=fine_tune_last_n_blocks,
    )
