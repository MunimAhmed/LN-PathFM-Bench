import os
import torch
import torch.nn as nn
import timm
from huggingface_hub import hf_hub_download
from typing import Optional, Dict, Any

# ---------- Helper functions (reuse from other models) ----------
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

# ---------- GPFM loading (timm + manual checkpoint) ----------
def _load_gpfm_backbone(local_weights_dir: Optional[str] = None):
    """
    Load GPFM by:
      1) Downloading the checkpoint from Hugging Face (if not present).
      2) Building the ViT-L/14 DINOv2 architecture via timm.
      3) Loading the downloaded weights into the architecture.
    """
    if local_weights_dir is None:
        local_weights_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..", "gpfm_weights"))
    os.makedirs(local_weights_dir, exist_ok=True)

    # 1) Ensure the checkpoint is present locally
    ckpt_path = os.path.join(local_weights_dir, "GPFM.pth")
    if not os.path.exists(ckpt_path):
        print("Downloading GPFM checkpoint from Hugging Face Hub...")
        ckpt_path = hf_hub_download(
            repo_id="majiabo/GPFM",
            filename="GPFM.pth",
            cache_dir=local_weights_dir,
            local_dir=local_weights_dir,
            local_dir_use_symlinks=False
        )
        print(f"Downloaded to {ckpt_path}")

    # 2) Build the architecture (ViT-L/14 DINOv2 configuration)
    model = timm.create_model(
        "vit_large_patch14_dinov2.lvd142m",
        pretrained=False,
        img_size=224,
        init_values=1e-5,
    )

    # 3) Load weights
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)

    return model

# ---------- GPFM wrapper classes ----------
class GPFMSingleHead(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
        local_weights_dir: Optional[str] = None,
    ):
        super().__init__()
        self.backbone = _load_gpfm_backbone(local_weights_dir=local_weights_dir)
        hidden = self.backbone.num_features   # 1024
        self.head = _MLPHead(hidden, num_classes, dropout=dropout_p)

        # Freeze backbone by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N transformer blocks
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print("⚠️ GPFM: cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ GPFM: unfreezing last {n_unfreeze}/{n_total} blocks + head")

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        features = self.backbone(pixel_values)   # shape: (B, 1024)
        logits = self.head(features)

        if mc_dropout:
            self.head.train(prev_head_training)
        return logits

class GPFMMultiHead(nn.Module):
    def __init__(
        self,
        heads: Dict[str, int],
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
        local_weights_dir: Optional[str] = None,
    ):
        super().__init__()
        self.backbone = _load_gpfm_backbone(local_weights_dir=local_weights_dir)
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
                print("⚠️ GPFM: cannot find transformer blocks; training heads-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"✅ GPFM: unfreezing last {n_unfreeze}/{n_total} blocks + heads")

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

def get_gpfm_model(
    model_name: str = "gpfm",
    heads: Dict[str, int] = None,
    dropout_p: float = 0.3,
    fine_tune_last_n_blocks: int = 0,
    local_weights_dir: Optional[str] = None,
) -> nn.Module:
    """
    Factory for GPFM.
    """
    if len(heads) == 1:
        num_cls = next(iter(heads.values()))
        return GPFMSingleHead(
            num_classes=num_cls,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
            local_weights_dir=local_weights_dir,
        )
    else:
        return GPFMMultiHead(
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=fine_tune_last_n_blocks,
            local_weights_dir=local_weights_dir,
        )