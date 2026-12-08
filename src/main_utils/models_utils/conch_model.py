import os
import torch
import torch.nn as nn
from typing import Optional, Dict, Any

# ---------- Helper functions (reuse from other models) ----------
def _get_transformer_blocks(backbone: nn.Module):
    """Extract the list of transformer blocks for selective fine‑tuning."""
    if hasattr(backbone, "visual") and hasattr(backbone.visual, "trunk"):
        blocks = backbone.visual.trunk.blocks
    elif hasattr(backbone, "blocks"):
        blocks = backbone.blocks
    else:
        blocks = None
    return blocks

def _extract_pixel_values(x):
    if isinstance(x, dict):
        if "pixel_values" in x:
            return x["pixel_values"]
        for k in ("inputs", "x", "image", "images"):
            if k in x:
                return x[k]
        raise KeyError("Input dict does not contain 'pixel_values'")
    return x

def _enable_dropout_keep_bn_eval(module: nn.Module):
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

# ---------- CONCH loading (using the official conch package) ----------
def _load_conch_backbone(hf_auth_token: Optional[str] = None):
    from conch.open_clip_custom import create_model_from_pretrained

    model, _ = create_model_from_pretrained(
        'conch_ViT-B-16',
        "hf_hub:MahmoodLab/conch",
        hf_auth_token=hf_auth_token
    )
    return model

# ---------- Wrapper classes ----------
class CONCHSingleHead(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
        hf_auth_token: Optional[str] = None,
    ):
        super().__init__()
        self.backbone = _load_conch_backbone(hf_auth_token=hf_auth_token)
        # CONCH vision encoder outputs 512-dimensional features (after projection)
        hidden = 512
        self.head = _MLPHead(hidden, num_classes, dropout=dropout_p)

        # Freeze all parameters
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N transformer blocks (if requested)
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ CONCH: cannot find transformer blocks; training head‑only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ CONCH: unfreezing last {n_unfreeze}/{n_total} blocks + head")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        # Accept both "x" and "pixel_values" as input
        if pixel_values is None:
            pixel_values = x
        # Ensure image is a tensor in [0,1] (the preprocess function already did that)
        if isinstance(pixel_values, dict):
            pixel_values = pixel_values['pixel_values']

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        # Extract image features (before projection, no normalisation)
        with torch.set_grad_enabled(self.training):
            features = self.backbone.encode_image(pixel_values, proj_contrast=False, normalize=False)
        logits = self.head(features)

        if mc_dropout:
            self.head.train(prev_head_training)
        return logits


class CONCHMultiHead(nn.Module):
    def __init__(
        self,
        heads: Dict[str, int],
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
        hf_auth_token: Optional[str] = None,
    ):
        super().__init__()
        self.backbone = _load_conch_backbone(hf_auth_token=hf_auth_token)
        hidden = 512  # CONCH output dimension
        self.heads = nn.ModuleDict({
            name: _MLPHead(hidden, num_cls, dropout=dropout_p)
            for name, num_cls in heads.items()
        })
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ CONCH: cannot find transformer blocks; training heads‑only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ CONCH: unfreezing last {n_unfreeze}/{n_total} blocks + heads")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        if isinstance(pixel_values, dict):
            pixel_values = pixel_values['pixel_values']

        prev_training = {k: head.training for k, head in self.heads.items()}
        if mc_dropout:
            for head in self.heads.values():
                _enable_dropout_keep_bn_eval(head)

        with torch.set_grad_enabled(self.training):
            features = self.backbone.encode_image(pixel_values, proj_contrast=False, normalize=False)
        logits_dict = {name: head(features) for name, head in self.heads.items()}

        if mc_dropout:
            for name, head in self.heads.items():
                head.train(prev_training[name])
        return logits_dict


def get_conch_model(
    model_name: str = "conch",
    heads: Dict[str, int] = None,
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
    hf_auth_token: Optional[str] = None,
) -> nn.Module:
    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return CONCHSingleHead(
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
            hf_auth_token=hf_auth_token,
        )
    else:
        return CONCHMultiHead(
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
            hf_auth_token=hf_auth_token,
        )