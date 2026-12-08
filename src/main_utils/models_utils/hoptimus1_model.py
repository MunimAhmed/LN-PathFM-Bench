import os
import torch
import torch.nn as nn
import timm
from typing import Optional, Dict, Any

# ---------- Reusable helpers (identical to your other models) ----------
def _get_transformer_blocks(backbone: nn.Module):
    if hasattr(backbone, "blocks"):
        return backbone.blocks
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        return backbone.encoder.layer
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layers"):
        return backbone.encoder.layers
    return None

def _extract_pixel_values(x):
    if isinstance(x, dict):
        if "pixel_values" in x:
            return x["pixel_values"]
        for k in ("inputs", "x", "image", "images"):
            if k in x:
                return x[k]
        raise KeyError("Input dict does not contain 'pixel_values'.")
    return x

def _enable_dropout_keep_bn_eval(module: nn.Module):
    module.train()
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()

class _MLPHead(nn.Module):
    """Same MLP head as used for all foundation models."""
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

# ---------- H-optimus-1 loading ----------
def _load_hoptimus1_backbone(local_dir: Optional[str] = None):
    """
    Load H-optimus-1 weights.
    If local_dir is provided, the model will be cached there;
    otherwise, the default Hugging Face cache is used.
    """
    model = timm.create_model(
        "hf-hub:bioptimus/H-optimus-1",
        pretrained=True,
        cache_dir=local_dir,          # optional: point to a local directory
        init_values=1e-5,
        dynamic_img_size=False,
    )
    return model

# ---------- Wrapper classes ----------
class HOptimus1SingleHead(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
        local_weights_dir: Optional[str] = None,
    ):
        super().__init__()
        self.backbone = _load_hoptimus1_backbone(local_dir=local_weights_dir)
        hidden = self.backbone.num_features   # 1536 for H-optimus-1
        self.head = _MLPHead(hidden, num_classes, dropout=dropout_p)

        # Freeze backbone by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N transformer blocks
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ H-optimus-1: cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ H-optimus-1: unfreezing last {n_unfreeze}/{n_total} blocks + head")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        features = self.backbone(pixel_values)   # shape: (B, 1536)
        logits = self.head(features)

        if mc_dropout:
            self.head.train(prev_head_training)
        return logits


class HOptimus1MultiHead(nn.Module):
    def __init__(
        self,
        heads: Dict[str, int],
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
        local_weights_dir: Optional[str] = None,
    ):
        super().__init__()
        self.backbone = _load_hoptimus1_backbone(local_dir=local_weights_dir)
        hidden = self.backbone.num_features   # 1536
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
                print("⚠️ H-optimus-1: cannot find transformer blocks; training heads-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ H-optimus-1: unfreezing last {n_unfreeze}/{n_total} blocks + heads")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_training = {k: head.training for k, head in self.heads.items()}
        if mc_dropout:
            for head in self.heads.values():
                _enable_dropout_keep_bn_eval(head)

        features = self.backbone(pixel_values)
        logits_dict = {name: head(features) for name, head in self.heads.items()}

        if mc_dropout:
            for name, head in self.heads.items():
                head.train(prev_training[name])
        return logits_dict


def get_hoptimus1_model(
    model_name: str = "hoptimus1",
    heads: Dict[str, int] = None,
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
    local_weights_dir: Optional[str] = None,
) -> nn.Module:
    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return HOptimus1SingleHead(
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
            local_weights_dir=local_weights_dir,
        )
    else:
        return HOptimus1MultiHead(
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
            local_weights_dir=local_weights_dir,
        )