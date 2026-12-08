import os
import torch
import torch.nn as nn
import timm
from typing import Optional, Dict, Any

# ---------- Helper functions (same as before) ----------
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

# ---------- UNI2-h loading from local directory ----------
def _load_uni2_backbone(local_dir=None):
    """
    Load UNI2-h weights from a local directory (no Hugging Face login required).
    """
    if local_dir is None:
        # Default local path inside your project
        local_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..", "uni2-h-weights"))

    # Verify the directory exists
    if not os.path.exists(local_dir):
        raise FileNotFoundError(f"Local model directory not found: {local_dir}")

    # Define the model architecture (must match UNI2-h)
    timm_kwargs = {
        'img_size': 224,
        'patch_size': 14,
        'depth': 24,
        'num_heads': 24,
        'init_values': 1e-5,
        'embed_dim': 1536,
        'mlp_ratio': 2.66667 * 2,
        'num_classes': 0,           # no classification head
        'no_embed_class': True,
        'mlp_layer': timm.layers.SwiGLUPacked,
        'act_layer': torch.nn.SiLU,
        'reg_tokens': 8,
        'dynamic_img_size': True
    }

    # Create model with the base architecture (no pretrained weights)
    model = timm.create_model(
        "vit_giant_patch14_224",   # timm architecture name for ViT-H/14
        pretrained=False,
        **timm_kwargs
    )

    # Load the state dict from local file
    weight_file = os.path.join(local_dir, "pytorch_model.bin")
    if not os.path.exists(weight_file):
        raise FileNotFoundError(f"Weight file not found: {weight_file}")

    state_dict = torch.load(weight_file, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)

    return model

# ---------- Wrapper classes (unchanged) ----------
class UNI2SingleHead(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
    ):
        super().__init__()
        self.backbone = _load_uni2_backbone()
        hidden = self.backbone.embed_dim  # 1536 for UNI2-h

        self.head = _MLPHead(hidden, num_classes, dropout=dropout_p)

        # Freeze backbone by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N transformer blocks
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ UNI2-h: cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ UNI2-h: unfreezing last {n_unfreeze}/{n_total} blocks + head")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        features = self.backbone(pixel_values)   # shape: (B, embed_dim)
        logits = self.head(features)

        if mc_dropout:
            self.head.train(prev_head_training)

        return logits


class UNI2MultiHead(nn.Module):
    def __init__(
        self,
        heads: Dict[str, int],
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
    ):
        super().__init__()
        self.backbone = _load_uni2_backbone()
        hidden = self.backbone.embed_dim

        self.heads = nn.ModuleDict({
            name: _MLPHead(hidden, num_cls, dropout=dropout_p)
            for name, num_cls in heads.items()
        })

        # Freeze backbone by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ UNI2-h: cannot find transformer blocks; training heads-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ UNI2-h: unfreezing last {n_unfreeze}/{n_total} blocks + heads")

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


def get_uni2_model(
    model_name: str = "uni2",
    heads: Dict[str, int] = None,
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
) -> nn.Module:
    """Factory for UNI2-h."""
    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return UNI2SingleHead(
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
        )
    else:
        return UNI2MultiHead(
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
        )