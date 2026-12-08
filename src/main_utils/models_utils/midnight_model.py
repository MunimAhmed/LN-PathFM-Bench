import os
import torch
import torch.nn as nn
from transformers import AutoModel
from typing import Optional, Dict, Any

# ---------- Helper functions (unchanged) ----------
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

# ---------- Midnight loading with custom cache directory ----------
def _load_midnight_backbone(cache_dir: Optional[str] = None):
    if cache_dir is None:
        # Default: use a directory inside your project (change if needed)
        cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..", "huggingface_cache"))
    os.makedirs(cache_dir, exist_ok=True)
    model = AutoModel.from_pretrained('kaiko-ai/midnight', cache_dir=cache_dir)
    return model

# ---------- Single‑head wrapper ----------
class MidnightSingleHead(nn.Module):
    def __init__(self, num_classes=2, dropout_p=0.3, fine_tune_last_n_blocks=0, cache_dir=None):
        super().__init__()
        self.backbone = _load_midnight_backbone(cache_dir=cache_dir)
        hidden = self.backbone.config.hidden_size  # 1536
        self.head = _MLPHead(hidden * 2, num_classes, dropout=dropout_p)

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ Midnight: cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Midnight: unfreezing last {n_unfreeze}/{n_total} blocks + head")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        outputs = self.backbone(pixel_values=pixel_values)
        last_hidden_state = outputs.last_hidden_state
        cls_token = last_hidden_state[:, 0, :]         # [B, 1536]
        patch_tokens = last_hidden_state[:, 1:, :]     # [B, N-1, 1536]
        pooled_patches = patch_tokens.mean(dim=1)      # [B, 1536]
        features = torch.cat([cls_token, pooled_patches], dim=-1)  # [B, 3072]

        logits = self.head(features)

        if mc_dropout:
            self.head.train(prev_head_training)
        return logits

# ---------- Multi‑head wrapper ----------
class MidnightMultiHead(nn.Module):
    def __init__(self, heads, dropout_p=0.3, fine_tune_last_n_blocks=0, cache_dir=None):
        super().__init__()
        self.backbone = _load_midnight_backbone(cache_dir=cache_dir)
        hidden = self.backbone.config.hidden_size
        self.heads = nn.ModuleDict({
            name: _MLPHead(hidden * 2, num_cls, dropout=dropout_p)
            for name, num_cls in heads.items()
        })

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ Midnight: cannot find transformer blocks; training heads-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Midnight: unfreezing last {n_unfreeze}/{n_total} blocks + heads")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_training = {k: head.training for k, head in self.heads.items()}
        if mc_dropout:
            for head in self.heads.values():
                _enable_dropout_keep_bn_eval(head)

        outputs = self.backbone(pixel_values=pixel_values)
        last_hidden_state = outputs.last_hidden_state
        cls_token = last_hidden_state[:, 0, :]
        patch_tokens = last_hidden_state[:, 1:, :]
        pooled_patches = patch_tokens.mean(dim=1)
        features = torch.cat([cls_token, pooled_patches], dim=-1)

        logits_dict = {name: head(features) for name, head in self.heads.items()}

        if mc_dropout:
            for name, head in self.heads.items():
                head.train(prev_training[name])
        return logits_dict

def get_midnight_model(
    model_name: str = "midnight",
    heads: Dict[str, int] = None,
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
    cache_dir: Optional[str] = None,
) -> nn.Module:
    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return MidnightSingleHead(
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
            cache_dir=cache_dir,
        )
    else:
        return MidnightMultiHead(
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
            cache_dir=cache_dir,
        )