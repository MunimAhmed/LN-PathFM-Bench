# src/main_utils/models_utils/bayesian_vision_transformer.py

import torch
import torch.nn as nn
import timm

# Default timm ViT-base id. Override via config `model.hf_model_id`.
# Offline runs need this backbone's weights cached in HF_HOME (same as every other
# model in this repo). If the vit-base weights aren't staged, point hf_model_id at a
# cached id such as "vit_large_patch16_224.mae".
_DEFAULT_VIT_ID = "vit_base_patch16_224.augreg2_in21k_ft_in1k"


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


class BayesianVisionTransformer(nn.Module):
    """
    ImageNet ViT baseline built the same way as the other models in this repo
    (see baseline_vit_model.py / uni_model.py): a timm backbone loaded with
    pretrained weights, frozen, with an MLP head on the CLS token and optional
    unfreezing of the last N transformer blocks. MC Dropout is applied on the head.

    Note: pretrained=True raises if the backbone weights aren't cached, instead of
    silently training from scratch (that silent fallback produced ~chance results).
    """

    def __init__(
        self,
        num_classes: int,
        dropout_p: float = 0.3,
        fine_tune_last_n_blocks: int = 0,
        model_id: str = None,
        input_size: int = 224,  # kept for call-site compatibility; timm id fixes the size
    ):
        super().__init__()
        self.model_id = model_id or _DEFAULT_VIT_ID

        self.backbone = timm.create_model(self.model_id, pretrained=True, num_classes=0)
        hidden = self.backbone.num_features
        self.head = _MLPHead(hidden, num_classes, dropout=dropout_p)

        # Freeze backbone by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N transformer blocks if requested
        self.fine_tune_last_n_blocks = int(fine_tune_last_n_blocks)
        if self.fine_tune_last_n_blocks > 0:
            blocks = _get_transformer_blocks(self.backbone)
            if blocks is None:
                print(f"Vision ({self.model_id}): cannot find transformer blocks; training head-only.")
                self.fine_tune_last_n_blocks = 0
            else:
                n_total = len(blocks)
                n_unfreeze = min(self.fine_tune_last_n_blocks, n_total)
                for b in blocks[n_total - n_unfreeze:]:
                    for p in b.parameters():
                        p.requires_grad = True
                print(f"Vision: unfreezing last {n_unfreeze}/{n_total} blocks + head")

        # Exposed so MC prediction utilities that look for `.dropout` still find one.
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x=None, pixel_values=None, mc_dropout=False, return_features=False, **kwargs):
        if pixel_values is None:
            pixel_values = x
        pixel_values = _extract_pixel_values(pixel_values)

        prev_head_training = self.head.training
        if mc_dropout:
            _enable_dropout_keep_bn_eval(self.head)

        features = self.backbone(pixel_values)
        if features.dim() == 3:
            features = features[:, 0, :]  # CLS token

        logits = self.head(features)

        if mc_dropout:
            self.head.train(prev_head_training)

        if return_features:
            return logits, features
        return logits
