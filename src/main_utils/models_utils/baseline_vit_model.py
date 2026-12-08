import torch
import torch.nn as nn
import timm
from typing import Optional, Dict, Any

# ---------- Reuse helpers from other models (or define locally) ----------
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

# ---------- Baseline ViT Wrappers ----------

class BaselineViTSingleHead(nn.Module):
    def __init__(self, model_id: str, num_classes: int = 2, dropout_p: float = 0.3,
                 fine_tune_last_n_blocks: int = 0):
        super().__init__()
        self.backbone = _create_baseline_backbone(model_id)
        hidden = self.backbone.num_features
        self.head = _MLPHead(hidden, num_classes, dropout=dropout_p)

        # Freeze backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N blocks if specified
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print(f"⚠️ Baseline ViT ({model_id}): cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Baseline ViT: unfreezing last {n_unfreeze}/{n_total} blocks")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        features = self.backbone(pixel_values)
        if features.dim() == 3:
            features = features[:, 0, :]   # take CLS token
        logits = self.head(features)

        if mc_dropout:
            self.head.train(prev_head_training)
        return logits


class BaselineViTMultiHead(nn.Module):
    def __init__(self, model_id: str, heads: Dict[str, int], dropout_p: float = 0.3,
                 fine_tune_last_n_blocks: int = 0):
        super().__init__()
        self.backbone = _create_baseline_backbone(model_id)
        hidden = self.backbone.num_features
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
                print(f"⚠️ Baseline ViT ({model_id}): cannot find transformer blocks; training heads-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Baseline ViT: unfreezing last {n_unfreeze}/{n_total} blocks")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_training = {k: head.training for k, head in self.heads.items()}
        if mc_dropout:
            for head in self.heads.values():
                _enable_dropout_keep_bn_eval(head)

        features = self.backbone(pixel_values)
        if features.dim() == 3:
            features = features[:, 0, :]
        logits_dict = {name: head(features) for name, head in self.heads.items()}

        if mc_dropout:
            for name, head in self.heads.items():
                head.train(prev_training[name])
        return logits_dict


# ---------- Factory function mapping baseline names to timm model IDs ----------
BASELINE_MODEL_MAP = {
    "vit_large_baseline": "vit_large_patch16_224.mae",   # ViT-L/16 MAE (ImageNet-1k)
    "vit_huge_baseline": "vit_huge_patch14_224_in21k",   # ViT-H/14 supervised (ImageNet-21k)
    # ViT-g/14 DINOv2 on LVD-142M (natural images). Exact skeleton for
    # H-Optimus-0 / Prov-GigaPath / Midnight (40×1536, ~1.1B). Not IN-21k supervised.
    "vit_giant_baseline": "vit_giant_patch14_dinov2.lvd142m",
    # MAE series (same objective and data as vit_large_baseline).
    "vit_base_mae": "vit_base_patch16_224.mae",
    "vit_huge_mae": "vit_huge_patch14_224.mae",
    # Tiny supervised reference (no MAE ViT-Tiny exists).
    "vit_tiny_augreg": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
}

# Native DINOv2-g resolution is 518. The LN pipeline and all other models use 224.
# Interpolate pos-embed rather than upsample crops (keeps the locked 224 protocol).
_DYNAMIC_224 = {"vit_giant_patch14_dinov2.lvd142m"}


def _create_baseline_backbone(model_id: str) -> nn.Module:
    kwargs = {"pretrained": True, "num_classes": 0}
    if model_id in _DYNAMIC_224:
        kwargs["img_size"] = 224
        kwargs["dynamic_img_size"] = True
    return timm.create_model(model_id, **kwargs)

def get_baseline_vit_model(
    model_name: str,
    heads: Dict[str, int],
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
) -> nn.Module:
    """Factory for generic ImageNet-pretrained ViT baselines."""
    if model_name not in BASELINE_MODEL_MAP:
        raise ValueError(f"Unknown baseline model: {model_name}. Available: {list(BASELINE_MODEL_MAP.keys())}")

    model_id = BASELINE_MODEL_MAP[model_name]

    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return BaselineViTSingleHead(
            model_id=model_id,
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
        )
    else:
        return BaselineViTMultiHead(
            model_id=model_id,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
        )