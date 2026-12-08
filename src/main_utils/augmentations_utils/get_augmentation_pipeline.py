# src/main_utils/augmentation_utils/get_augmentation_pipeline.py

from typing import Any, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2

# Standard ImageNet normalization (torchvision / most DINOv2 pathology FMs)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Original Google/JAX ViT and AugReg timm checkpoints use these values.
IMAGENET_INCEPTION_MEAN = (0.5, 0.5, 0.5)
IMAGENET_INCEPTION_STD = (0.5, 0.5, 0.5)

# Bioptimus H-Optimus-0 / H-Optimus-1 (histology-specific)
HOPTIMUS_MEAN = (0.707223, 0.578729, 0.703617)
HOPTIMUS_STD = (0.211883, 0.230117, 0.177517)

# Kaiko Midnight-12k
MIDNIGHT_MEAN = (0.5, 0.5, 0.5)
MIDNIGHT_STD = (0.5, 0.5, 0.5)

# CONCH (OpenAI CLIP preprocessing)
CONCH_MEAN = (0.48145466, 0.4578275, 0.40821073)
CONCH_STD = (0.26862954, 0.26130258, 0.27577711)

# Hibou-L: official HistAI AutoImageProcessor (preprocessor_config.json)
HIBOU_MEAN = (0.7068, 0.5755, 0.722)
HIBOU_STD = (0.195, 0.2316, 0.1816)

_NORMALIZATION_PROFILES = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "imagenet_inception": (IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD),
    "hoptimus": (HOPTIMUS_MEAN, HOPTIMUS_STD),
    "midnight": (MIDNIGHT_MEAN, MIDNIGHT_STD),
    "conch": (CONCH_MEAN, CONCH_STD),
    "hibou": (HIBOU_MEAN, HIBOU_STD),
}

_MODEL_NORMALIZATION_PROFILE = {
    "uni": "imagenet",
    "uni2": "imagenet",
    "phikon": "imagenet",
    "virchow": "imagenet",
    "virchow2": "imagenet",
    "prov_gigapath": "imagenet",
    "prov-gigapath": "imagenet",
    "gpfm": "imagenet",
    "mstar": "imagenet",
    "glopath": "imagenet",
    "hibou": "hibou",
    "hibou-l": "hibou",
    "hibou_l": "hibou",
    "vit_large_baseline": "imagenet",
    "vit_huge_baseline": "imagenet_inception",
    "vit_giant_baseline": "imagenet",
    "vit_base_mae": "imagenet",
    "vit_huge_mae": "imagenet",
    "vit_tiny_augreg": "imagenet_inception",
    "mobilenetv3_small_100": "imagenet",
    "vision": "imagenet_inception",
    "hoptimus": "hoptimus",
    "h-optimus-0": "hoptimus",
    "hoptimus1": "hoptimus",
    "h-optimus-1": "hoptimus",
    "midnight": "midnight",
    "conch": "conch",
}

_MODEL_INPUT_SIZE = {
    "conch": 448,
}


def resolve_normalization(
    config: Any,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], int]:
    """
    Resolve mean, std, and preprocessing input size for a model config.

    Priority:
      1. Explicit config.normalization.mean / config.normalization.std (if set)
      2. Model-specific registry (foundation models)
      3. ImageNet defaults (CNNs and unknown models)
    """
    input_size = int(config.model.input_size)

    norm_cfg = getattr(config, "normalization", None)
    if norm_cfg is not None:
        cfg_mean = getattr(norm_cfg, "mean", None)
        cfg_std = getattr(norm_cfg, "std", None)
        if cfg_mean is not None and cfg_std is not None:
            return tuple(cfg_mean), tuple(cfg_std), input_size

    model_name = config.model.name.lower()
    profile_name = _MODEL_NORMALIZATION_PROFILE.get(model_name, "imagenet")
    mean, std = _NORMALIZATION_PROFILES[profile_name]

    if model_name in _MODEL_INPUT_SIZE:
        input_size = _MODEL_INPUT_SIZE[model_name]

    return mean, std, input_size


def get_augmentation_pipeline(
    augmentation_type,
    input_size,
    mixup_alpha=1.0,
    cutmix_alpha=1.0,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
):
    """
    Build and return an Albumentations pipeline based on the requested augmentation_type.

    Args:
        augmentation_type (str): One of 'basic', 'advanced', 'mixup', 'cutmix', or 'none'.
        input_size (int): Target height and width for random crops and resizing.
        mixup_alpha (float): (Unused here) mixup strength, applied at training time.
        cutmix_alpha (float): (Unused here) cutmix strength, applied at training time.
        mean (tuple): Per-channel normalization mean (0–1 scale, Albumentations convention).
        std (tuple): Per-channel normalization std (0–1 scale, Albumentations convention).

    Returns:
        A.Compose: Composed transform to apply to PIL/NumPy images.
    """
    # -------------------------------------------------------------------------
    # 1) STANDARD “BASIC” AUGMENTATIONS
    #    – flips, small rotations, random crop ? normalize ? tensor
    # -------------------------------------------------------------------------
    if augmentation_type == 'basic':
        transform = A.Compose([
            # Unconditional resize first: RandomResizedCrop below only fires with
            # p=0.5, so without this, images whose native size differs from
            # input_size (e.g. CONCH at 448 vs. 224 stored images) would produce
            # mismatched tensor shapes within a batch and break collation.
            A.Resize(height=input_size, width=input_size),
            A.HorizontalFlip(p=0.5),  # 50% chance to flip left-right
            A.VerticalFlip(p=0.5),    # 50% chance to flip up-down
            A.Rotate(limit=15, p=0.5),  # rotate ±15° half the time
            A.RandomResizedCrop(
                size=(input_size, input_size),
                scale=(0.8, 1.0),        # random area between 80–100% of original
                ratio=(0.9, 1.1),        # allow slight aspect-ratio change
                p=0.5
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),               # convert HxWxC NumPy to CxHxW tensor
        ])

    # -------------------------------------------------------------------------
    # 2) “ADVANCED” AUGMENTATIONS
    #    – combine geometric, elastic, photometric distortions, noise, dropout...
    # -------------------------------------------------------------------------
    elif augmentation_type == 'advanced':
        transform = A.Compose([
            # Unconditional resize first (see comment in 'basic' branch above).
            A.Resize(height=input_size, width=input_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, p=0.7),              # more aggressive rotation
            A.ElasticTransform(                     # elastic deformations
                alpha=1.0,
                sigma=50.0,
                approximate=False,
                p=0.5
            ),
            A.GridDistortion(p=0.3),                # grid warping
            A.OpticalDistortion(                    # lens-like distortions
                distort_limit=(0.05, 0.05),
                p=0.5
            ),
            A.RandomBrightnessContrast(             # brightness & contrast jitter
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.RandomResizedCrop(
                size=(input_size, input_size),
                scale=(0.7, 1.0),
                ratio=(0.8, 1.2),
                p=0.5
            ),
            A.GaussNoise(                           # add Gaussian noise
                mean_range=(0.0, 0.0),
                std_range=(0.01, 0.03),
                per_channel=False,
                p=0.3
            ),
            A.CoarseDropout(                        # random blocks of zeroed pixels
                num_holes_range=(1, 8),
                hole_height_range=(16 / input_size, 16 / input_size),
                hole_width_range=(16 / input_size, 16 / input_size),
                fill=0,
                p=0.5
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

    # -------------------------------------------------------------------------
    # 3) MIXUP / CUTMIX PREPROCESSING
    #    – only geometric & photometric; actual mixup/cutmix logic applied in training loop
    # -------------------------------------------------------------------------
    elif augmentation_type in ['mixup', 'cutmix']:
        transform = A.Compose([
            # Unconditional resize first (see comment in 'basic' branch above).
            A.Resize(height=input_size, width=input_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.RandomResizedCrop(
                size=(input_size, input_size),
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
                p=0.5
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

    # -------------------------------------------------------------------------
    # 4) NO AUGMENTATION
    #    – just resize, normalize, to-tensor
    # -------------------------------------------------------------------------
    elif augmentation_type == 'none':
        transform = A.Compose([
            A.Resize(height=input_size, width=input_size),  # simple resize
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

    # -------------------------------------------------------------------------
    # ERROR FOR UNKNOWN TYPE
    # -------------------------------------------------------------------------
    else:
        raise ValueError(f"Unsupported augmentation type: {augmentation_type!r}")

    return transform
