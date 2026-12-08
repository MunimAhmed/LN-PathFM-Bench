"""GloPath ViT-B/16 classification adapter (preliminary pretrained release).

Architecture reference: jiangnansss/Code-for-GloPath,
0-Models_and_weights/0-GloPath/glopath.py. Uses timm's equivalent ViT
at the upstream 224px resolution; segmentation/FPN weights are not used.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import timm
import torch
from torch import nn

from .mstar_model import _MLPHead, _extract_pixel_values


def _load_glopath_backbone(weights_path=None):
    default = Path(__file__).resolve().parents[3] / "glopath_weights" / "glopath_weight_0.pth"
    path = Path(weights_path or os.environ.get("GLOPATH_WEIGHTS", default)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"GloPath checkpoint not found: {path}. Download the preliminary weights "
            "linked at https://github.com/jiangnansss/Code-for-GloPath and set "
            "GLOPATH_WEIGHTS to the local .pth file."
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    # The published loader expects a plain state dict; also accept DINO teacher
    # and common state_dict containers without ever falling back to random weights.
    if isinstance(state, Mapping):
        for container in ("teacher", "state_dict"):
            if container in state:
                state = state[container]
                break
    if not isinstance(state, Mapping) or not state:
        raise ValueError("GloPath checkpoint must contain a nonempty state dictionary.")
    clean = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError("GloPath checkpoint keys must be strings.")
        while key.startswith(("module.", "backbone.")):
            key = key.split(".", 1)[1]
        if key.startswith(("head.", "simpleFeaturePyramid.")):
            continue
        if key in clean:
            raise ValueError(f"Duplicate GloPath checkpoint key: {key}")
        clean[key] = value
    backbone = timm.create_model(
        "vit_base_patch16_224", pretrained=False, num_classes=0,
        img_size=224, global_pool="token", qkv_bias=True,
    )
    # Upstream vit_base uses LayerNorm eps=1e-6, without LayerScale/registers.
    for layer in backbone.modules():
        if isinstance(layer, nn.LayerNorm):
            layer.eps = 1e-6
    backbone.load_state_dict(clean, strict=True)
    return backbone


class GloPathClassifier(nn.Module):
    """Pipeline logits with a frozen backbone and optional last-N-block tuning."""

    def __init__(self, heads, dropout_p=0.3, fine_tune_last_n_blocks=0, weights_path=None):
        super().__init__()
        if not heads or any(not isinstance(n, int) or n < 1 for n in heads.values()):
            raise ValueError("GloPath requires a nonempty mapping of heads to positive class counts.")
        n = int(fine_tune_last_n_blocks)
        if not 0 <= n <= 12:
            raise ValueError("GloPath fine_tune_last_n_blocks must be between 0 and 12.")
        self.backbone = _load_glopath_backbone(weights_path)
        self.fine_tune_last_n_blocks = n
        self.backbone.requires_grad_(False)
        if n:
            for block in self.backbone.blocks[-n:]:
                block.requires_grad_(True)
        self.multihead = len(heads) > 1
        if self.multihead:
            self.heads = nn.ModuleDict({
                name: _MLPHead(768, count, dropout_p) for name, count in heads.items()
            })
        else:
            self.head = _MLPHead(768, next(iter(heads.values())), dropout_p)

    def forward(self, x=None, pixel_values=None, mc_dropout=False, **kwargs):
        pixels = _extract_pixel_values(pixel_values if pixel_values is not None else x)
        if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 224, 224):
            raise ValueError("GloPath expects normalized images of shape (B, 3, 224, 224).")
        features = self.backbone(pixels)
        heads = self.heads if self.multihead else {"class": self.head}
        # Change only dropout modules: BatchNorm and all original training flags
        # are preserved even if a head raises during MC inference.
        dropout_modules = [m for h in heads.values() for m in h.modules() if isinstance(m, nn.Dropout)]
        flags = [m.training for m in dropout_modules]
        try:
            if mc_dropout:
                for module in dropout_modules:
                    module.train()
            outputs = {name: head(features) for name, head in heads.items()}
        finally:
            for module, flag in zip(dropout_modules, flags):
                module.train(flag)
        return outputs if self.multihead else outputs["class"]


def get_glopath_model(model_name="glopath", heads=None, dropout_p=0.3,
                      fine_tune_last_n_blocks=0, weights_path=None, input_size=224):
    if input_size != 224:
        raise ValueError("The GloPath adapter supports input_size=224 only.")
    return GloPathClassifier(heads, dropout_p, fine_tune_last_n_blocks, weights_path)
