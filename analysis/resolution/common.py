"""Shared pieces of the input-resolution study.

* data variants and their files
* model sets (frozen arm, partial-FT panel, controls)
* set_resolution(): resample absolute position embeddings to a new patch grid
* crop_size(): native size, centre-cropped to a multiple of the patch size for ViTs
* enable_chunked_forward(): run the encoder in gradient-checkpointed chunks inside one
  micro-batch and apply the head (which contains BatchNorm) to the whole micro-batch, so
  the BatchNorm batch equals the 224 baseline's micro-batch whatever the input size
* build_transforms(): the 'moderate' pipeline with pixel-defined settings expressed in
  field-of-view units
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from benchmark.paths import RUN_DIR as PROBE
from core.paths import DATA_DIR as _DATA, HDF5_PATH, PROJECT_ROOT as ROOT, study_dirs  # noqa: F401

OUT, CKPT = study_dirs("resolution")
DATA_DIR = _DATA / "resolution"
SOURCE_224 = HDF5_PATH
SOURCE_BY_SIZE = {s: _DATA / f"images_{s}_new.hdf5" for s in (384, 512, 1024)}
SEL = PROBE / "hpo_logs/depth_selection.json"

# name -> image file read by the runs; 'r224' is the benchmark file itself
VARIANTS = {
    "r384": {"size": 384, "source": 384, "transform": "copy"},
    "r512": {"size": 512, "source": 512, "transform": "copy"},
    "r1024": {"size": 1024, "source": 1024, "transform": "copy"},
    "up512": {"size": 512, "source": 224, "transform": "upsample_linear"},
    "r224b": {"size": 224, "source": 1024, "transform": "downsample_area"},
}


def variant_path(variant: str) -> Path:
    return SOURCE_224 if variant == "r224" else DATA_DIR / f"{variant}.h5"


def variant_size(variant: str) -> int:
    return 224 if variant == "r224" else int(VARIANTS[variant]["size"])


# Full design grid; run_res.jobs() enumerates it and run_res.in_plan() keeps the runs carried out.
FMS = ("uni2", "virchow2", "hoptimus", "midnight", "conch", "gpfm", "mstar", "phikon", "prov_gigapath", "hibou",
       "glopath")
VITS = ("vit_base_mae", "vit_large_baseline", "vit_huge_mae", "vit_giant_baseline", "vit_tiny_augreg")
FROZEN_MODELS = FMS + VITS                                     # R1 (16 transformers)
PANEL = ("virchow2", "hoptimus", "uni2", "conch", "glopath", "vit_huge_mae", "vit_base_mae", "efficientnet_b5")
SIZES = ("r384", "r512", "r1024")
FOLDS = (1, 2, 3)
C2_MODELS = ("virchow2", "vit_base_mae")
C3_DEPTHS = {"virchow2": (10, 14, 22, 26), "hoptimus": (20, 24, 32, 36)}
C4_MODELS = ("virchow2", "hoptimus", "uni2")

# The runs carried out (run_res.in_plan): best development fold only, and a reduced model set.
# Best CNN (EfficientNet-B5), best ImageNet ViT (DINOv2 ViT-g/14) and one FM per type:
# Virchow2 (mixed-magnification vision SSL), UNI2-h (vision SSL, same ViT-H/14 architecture),
# CONCH (vision-language), GloPath (glomerulus-specific).
PLAN_PANEL = ("virchow2", "uni2", "conch", "glopath", "vit_giant_baseline", "efficientnet_b5")
PLAN_FROZEN = ("virchow2", "uni2", "conch", "glopath", "vit_giant_baseline")
PLAN_C2 = ("virchow2", "efficientnet_b5")
PLAN_C3 = {"virchow2": (10, 14, 22, 26)}
PLAN_C4 = ("virchow2", "uni2")

# Sizes run for training; jobs() also lists r1024, which runs only for the (method, model) pairs in
# GATE_1024 (none in the reported study).
STAGE1_SIZES = ("r384", "r512")
GATE_1024: set = set()

log = logging.getLogger("resolution")


def best_fold(model: str) -> int:
    """Development fold with the highest validation BA at the 224-selected depth (ties -> lower
    fold); the rule of the adaptation and data-efficiency studies (adaptation/configs/
    best_fold.json for the FMs)."""
    import json
    d = int(json.loads(SEL.read_text())["selected"][model]["selected_depth"])
    folds = probe_record(model, d)["inner_folds"]
    return int(max(folds, key=lambda f: (round(f["ba"], 12), -f["inner_fold"]))["inner_fold"])


# ------------------------------------------------------------ patch / crop ----
def _timm_vits(model: nn.Module):
    from timm.models.vision_transformer import VisionTransformer
    return [(n, m) for n, m in model.named_modules() if isinstance(m, VisionTransformer)
            and not any(t in n for t in ("text", "decoder"))]


def _hf_vit_configs(model: nn.Module):
    out = []
    for n, m in model.named_modules():
        cfg = getattr(m, "config", None)
        if cfg is not None and hasattr(cfg, "patch_size") and hasattr(m, "embeddings"):
            out.append((n, m))
    return out


def patch_size(model: nn.Module, is_cnn: bool) -> int:
    if is_cnn:
        return 1
    vits = _timm_vits(model)
    if vits:
        return int(vits[0][1].patch_embed.patch_size[0])
    hf = _hf_vit_configs(model)
    if hf:
        p = hf[0][1].config.patch_size
        return int(p[0] if isinstance(p, (tuple, list)) else p)
    raise RuntimeError(f"cannot find the patch size of {type(model).__name__}")


def crop_size(native: int, patch: int) -> int:
    """Largest multiple of the patch size not above the native size (CNN: patch 1)."""
    return native - native % patch


def set_resolution(model: nn.Module, size: int, is_cnn: bool) -> dict:
    """Resample absolute position embeddings to the patch grid of a size x size input.

    timm ViTs: VisionTransformer.set_input_size (bicubic resample of pos_embed, prefix tokens
    kept); requires_grad of pos_embed is preserved. Hugging Face DINOv2 models (Midnight,
    Phikon-v2, Hibou-L) interpolate in every forward pass; nothing to change. CNNs: nothing.
    """
    if is_cnn:
        return {"kind": "cnn"}
    done = []
    for name, vit in _timm_vits(model):
        p = vit.patch_embed.patch_size[0]
        assert size % p == 0, (size, p)
        flag = vit.pos_embed.requires_grad if vit.pos_embed is not None else None
        vit.set_input_size(img_size=(size, size))
        if vit.pos_embed is not None:
            vit.pos_embed.requires_grad_(bool(flag))
        done.append({"module": name or "<root>", "grid": list(vit.patch_embed.grid_size),
                     "dynamic_img_size": bool(getattr(vit, "dynamic_img_size", False))})
    if done:
        return {"kind": "timm", "vits": done}
    hf = _hf_vit_configs(model)
    if hf:
        return {"kind": "hf_interpolate", "modules": [n for n, _ in hf]}
    raise RuntimeError(f"no ViT found in {type(model).__name__}")


# ------------------------------------------------------- chunked forward ----
def _head_attr(model: nn.Module) -> str:
    if hasattr(model, "head"):
        return "head"
    if hasattr(model, "fc"):
        return "fc"
    raise RuntimeError(f"no head/fc on {type(model).__name__}")


def enable_chunked_forward(model: nn.Module, chunk: int, tiles: int = 1) -> None:
    """Replace model.forward so the encoder runs in chunks and the head sees the whole batch.

    Every wrapper applies the head as its last operation (checked by smoke.py: identical
    logits at 224). features(x) runs the wrapper with the head temporarily replaced by
    Identity; under gradients each chunk is checkpointed (non-reentrant), so its activations
    are recomputed during backward and only one chunk is resident at a time.

    tiles=4 (control C4): each image is split into a 2 x 2 grid; tile features are averaged
    per image before the head.
    """
    orig = model.forward
    if type(model).__name__.startswith("GloPath") and not getattr(model, "multihead", False):
        # the GloPath wrapper rejects inputs other than 224 px; its forward is backbone -> head
        orig = lambda x: model.head(model.backbone(x))
    attr = _head_attr(model)
    ident = nn.Identity()
    head_ids = {id(p) for p in getattr(model, attr).parameters()}
    encoder_trains = any(p.requires_grad for p in model.parameters() if id(p) not in head_ids)

    def features(x: torch.Tensor) -> torch.Tensor:
        head = getattr(model, attr)
        setattr(model, attr, ident)
        try:
            out = orig(x)
        finally:
            setattr(model, attr, head)
        if isinstance(out, dict):
            out = next(iter(out.values()))
        return out

    def forward(x=None, pixel_values=None, mc_dropout=False, **kwargs):
        if x is None:
            x = pixel_values
        b = x.shape[0]
        if tiles == 4:
            h, w = x.shape[-2] // 2, x.shape[-1] // 2
            x = torch.stack([x[..., :h, :w], x[..., :h, w:], x[..., h:, :w], x[..., h:, w:]], 1)
            x = x.reshape(b * 4, x.shape[2], h, w)
        # checkpoint only when encoder parameters train; a frozen encoder stores no activations
        grad = torch.is_grad_enabled() and model.training and encoder_trains
        parts = []
        for xc in x.split(chunk):
            parts.append(checkpoint(features, xc, use_reentrant=False) if grad else features(xc))
        feats = torch.cat(parts)
        if tiles == 4:
            feats = feats.reshape(b, 4, -1).mean(1)
        head = getattr(model, attr)
        if mc_dropout:
            raise NotImplementedError("MC dropout is not used in the resolution study")
        return head(feats)

    model.forward = forward
    model._resolution_chunk = chunk
    model._resolution_tiles = tiles


# ------------------------------------------------------------- transforms ----
def build_transforms(config, native: int, crop: int):
    """Train / eval pipelines at the native size, centre-cropped to `crop`.

    Train = the 'moderate' (Albumentations 'advanced') pipeline of the 224 benchmark with
    pixel-defined settings in field-of-view units: CoarseDropout holes 16/224 of the side.
    ElasticTransform keeps alpha=1, sigma=50 px (sub-pixel displacement at every size).
    At native=crop=224 this is the benchmark pipeline (checked by smoke.py).
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    from main_utils.augmentations_utils import resolve_normalization

    mean, std, _ = resolve_normalization(config)      # its input size is ignored (CONCH: 448 at 224)
    pre = [A.CenterCrop(height=crop, width=crop)] if crop < native else []
    s = crop
    hole = 16 / 224
    train = A.Compose(pre + [
        A.Resize(height=s, width=s),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.7),
        A.ElasticTransform(alpha=1.0, sigma=50.0, approximate=False, p=0.5),
        A.GridDistortion(p=0.3),
        A.OpticalDistortion(distort_limit=(0.05, 0.05), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.RandomResizedCrop(size=(s, s), scale=(0.7, 1.0), ratio=(0.8, 1.2), p=0.5),
        A.GaussNoise(mean_range=(0.0, 0.0), std_range=(0.01, 0.03), per_channel=False, p=0.3),
        A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(hole, hole), hole_width_range=(hole, hole),
                        fill=0, p=0.5),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    val = A.Compose(pre + [A.Resize(height=s, width=s), A.Normalize(mean=mean, std=std), ToTensorV2()])
    return train, val


def probe_record(model: str, depth: int) -> dict:
    import json
    return json.loads((PROBE / "metrics/depth_probe" / f"{model}_d{depth}_inner.json").read_text())


def bn_batch(model: str, depth: int) -> int:
    """Micro-batch (= BatchNorm batch of the head) of the 224 depth-probe run; 32 if not recorded."""
    return int(probe_record(model, depth).get("micro_batch") or 32)


def peak_mem_gib() -> Optional[float]:
    return torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
