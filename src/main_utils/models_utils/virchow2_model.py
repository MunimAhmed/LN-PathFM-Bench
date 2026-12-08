import torch
import torch.nn as nn
import timm
from timm.layers import SwiGLUPacked
from typing import Optional, Dict, Any

# ---------- Helper functions (unchanged) ----------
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

# ---------- MLP head with flexible input dimension ----------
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

# ---------- Virchow2 loading (full sequence, no pooling) ----------
def _load_virchow2_backbone():
    model = timm.create_model(
        "hf-hub:paige-ai/Virchow2",
        pretrained=True,
        mlp_layer=SwiGLUPacked,
        act_layer=torch.nn.SiLU,
        num_classes=0,
        global_pool="",   # return full token sequence, we'll pool manually
    )
    return model

# ---------- Virchow2 Single Head (with manual pooling) ----------
class Virchow2SingleHead(nn.Module):
    def __init__(self, num_classes: int = 2, dropout_p: float = 0.3, fine_tune_last_n_blocks: int = 0):
        super().__init__()
        self.backbone = _load_virchow2_backbone()
        # Virchow2 feature dimension after concatenating CLS + mean patch = 1280 + 1280 = 2560
        hidden = self.backbone.num_features * 2
        self.head = _MLPHead(hidden, num_classes, dropout=dropout_p)

        # Freeze backbone by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N transformer blocks
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ Virchow2: cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Virchow2: unfreezing last {n_unfreeze}/{n_total} blocks + head")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        # shape: [B, 261, 1280] where tokens are: [CLS, R1, R2, R3, R4, patches...]
        output = self.backbone(pixel_values)

        cls_token = output[:, 0]              # [B, 1280]
        # Skip the 4 register tokens (indices 1–4) and take the next 256 patch tokens
        patch_tokens = output[:, 5:]          # [B, 256, 1280]
        pooled_patches = patch_tokens.mean(dim=1)  # [B, 1280]

        # Concatenate CLS and mean patch features (recommended by Paige)
        features = torch.cat([cls_token, pooled_patches], dim=-1)  # [B, 2560]

        logits = self.head(features)

        if mc_dropout:
            self.head.train(prev_head_training)
        return logits

# ---------- Virchow2 Multi Head (same feature handling) ----------
class Virchow2MultiHead(nn.Module):
    def __init__(self, heads: Dict[str, int], dropout_p: float = 0.3, fine_tune_last_n_blocks: int = 0):
        super().__init__()
        self.backbone = _load_virchow2_backbone()
        hidden = self.backbone.num_features * 2   # 2560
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
                print("⚠️ Virchow2: cannot find transformer blocks; training heads-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ Virchow2: unfreezing last {n_unfreeze}/{n_total} blocks + heads")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_training = {k: head.training for k, head in self.heads.items()}
        if mc_dropout:
            for head in self.heads.values():
                _enable_dropout_keep_bn_eval(head)

        output = self.backbone(pixel_values)
        cls_token = output[:, 0]
        patch_tokens = output[:, 5:]
        pooled_patches = patch_tokens.mean(dim=1)
        features = torch.cat([cls_token, pooled_patches], dim=-1)

        logits_dict = {name: head(features) for name, head in self.heads.items()}

        if mc_dropout:
            for name, head in self.heads.items():
                head.train(prev_training[name])
        return logits_dict

# ---------- Factory function ----------
def get_virchow2_model(
    model_name: str = "virchow2",
    heads: Dict[str, int] = None,
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
) -> nn.Module:
    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return Virchow2SingleHead(
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
        )
    else:
        return Virchow2MultiHead(
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
        )