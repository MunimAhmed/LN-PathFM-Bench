"""Model catalog and shared training settings.

MODELS lists every encoder with its config template and depth. The trainer reads the batch, accumulation,
precision and threshold settings below; the benchmark recipe itself is in benchmark/protocol.py. The search
grids are kept for reference and are not used by the benchmark.
"""

from __future__ import annotations

from typing import Dict, List

# ---- Split / HPO / training (locked) ----
SPLIT_SEED = 42
HPO_SEED = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_TRIALS = 40
N_TRIALS_MIN = 30
# one training seed
FINAL_SEEDS = (42,)

HPO_MAX_EPOCHS = 30
HPO_PATIENCE = 8
FINAL_MAX_EPOCHS = 100
FINAL_PATIENCE = 10
EARLY_STOP_DELTA = 0.001

BATCH_SIZE = 32
ACCUMULATION_STEPS = 4  # effective batch 128
GRADIENT_CLIP = 1.0
MIXED_PRECISION = True
NUM_WORKERS = 2
CACHE_IN_MEMORY = True

OPTIMIZER = "AdamW"
SCHEDULER = "cosine_warm_up"

MC_T_SAVED = 20  # shared T pending post-hoc stability vs {5,10,20,30,50,100}
CALIB_BIOPSY_FRACTION = 0.15
THRESHOLD_DEFAULT = 0.5
POSITIVE_CLASS = 1

# Two-stage inner evaluation (still nested, never sees outer test):
# 1) all 40 trials scored on inner fold 0
# 2) top N_CONFIRM configs re-scored on all 3 inner folds
N_CONFIRM = 8

# ---- Search space (reference only) ----
DROPOUT_GRID = (0.1, 0.2, 0.3, 0.4, 0.5)
LAYERWISE_DECAY_GRID = (0.65, 0.75, 0.85, 1.0)
LOSS_GRID = ("ce", "weighted_ce", "focal", "total_ce", "reverse_ce")
POS_WEIGHT_GRID = ("one", "sqrt", "full")  # used only when loss allows
FOCAL_GAMMA_GRID = (1.0, 2.0, 3.0)
LABEL_SMOOTHING_GRID = (0.0, 0.05, 0.10)
# Mixing weights for TotalCrossEntropyLoss (CE + ReverseCE). Always sampled
# so Optuna's categorical space stays fixed; ignored unless loss == total_ce.
TOTAL_CE_WEIGHT_GRID = (0.5, 1.0)
TOTAL_RCE_WEIGHT_GRID = (0.5, 1.0)
WARMUP_GRID = (0.0, 0.05, 0.10)
HEAD_GRID = ("linear", "mlp")
AUG_MAP = {"none": "none", "mild": "basic", "moderate": "advanced"}
AUG_GRID = tuple(AUG_MAP.keys())
ENCODER_LR = (1e-7, 1e-4)
HEAD_LR = (1e-5, 3e-3)
WEIGHT_DECAY = (1e-6, 1e-2)

# ---- Models ----
# Pathology FMs, natural-image ViTs and ImageNet CNNs. The list order is fixed because
# job indices are derived from it; new models were appended at the end.
MODELS: List[Dict] = [
    dict(
        key="uni2", display="UNI2-h", category="pathology_fms", family="UNI",
        config_yaml="uni.yaml", model_name="uni2", n_blocks=24, n_params_m=681,
        match_type="closest_available_match", base_key="vit_huge_baseline",
    ),
    dict(
        key="virchow2", display="Virchow2", category="pathology_fms", family="Virchow",
        config_yaml="virchow2_5.yaml", model_name="virchow2", n_blocks=32, n_params_m=632,
        match_type="closest_available_match", base_key="vit_huge_baseline",
    ),
    dict(
        key="phikon", display="Phikon-v2", category="pathology_fms", family="Phikon",
        config_yaml="phikon_config3.yaml", model_name="phikon", n_blocks=24, n_params_m=307,
        match_type="exact_match", base_key="vit_large_baseline",
    ),
    dict(
        key="hoptimus", display="H-Optimus-0", category="pathology_fms", family="H-Optimus",
        config_yaml="hoptimus_config3.yaml", model_name="hoptimus", n_blocks=40, n_params_m=1135,
        match_type="exact_match", base_key="vit_giant_baseline",
    ),
    dict(
        key="prov_gigapath", display="Prov-GigaPath", category="pathology_fms", family="Prov-GigaPath",
        config_yaml="prov_gigapath_config4.yaml", model_name="prov_gigapath", n_blocks=40, n_params_m=1135,
        match_type="exact_match", base_key="vit_giant_baseline",
    ),
    dict(
        key="conch", display="CONCH", category="pathology_fms", family="CONCH",
        config_yaml="conch_config1.yaml", model_name="conch", n_blocks=12, n_params_m=86,
        match_type="closest_available_match", base_key="vision",
    ),
    dict(
        key="gpfm", display="GPFM", category="pathology_fms", family="GPFM",
        config_yaml="gpfm_config1.yaml", model_name="gpfm", n_blocks=24, n_params_m=304,
        match_type="closest_available_match", base_key="vit_large_baseline",
    ),
    dict(
        key="midnight", display="Midnight", category="pathology_fms", family="Midnight12k",
        config_yaml="midnight_config1.yaml", model_name="midnight", n_blocks=40, n_params_m=1135,
        match_type="exact_match", base_key="vit_giant_baseline",
    ),
    dict(
        key="mstar", display="mSTAR", category="pathology_fms", family="mSTAR",
        config_yaml="mstar_config1.yaml", model_name="mstar", n_blocks=24, n_params_m=307,
        match_type="exact_match", base_key="vit_large_baseline",
    ),
    dict(
        key="hibou", display="Hibou-L", category="pathology_fms", family="Hibou",
        config_yaml="hibou_config1.yaml", model_name="hibou", n_blocks=24, n_params_m=307,
        match_type="closest_available_match", base_key="vit_large_baseline",
    ),
    dict(
        key="vit_huge_baseline", display="ViT-H/14 (IN-21k)", category="vit_baselines",
        family="ViT-H", config_yaml="baseline_vit_config1.yaml",
        model_name="vit_huge_baseline", n_blocks=32, n_params_m=632,
        match_type=None, base_key=None,
    ),
    dict(
        key="vit_large_baseline", display="ViT-L/16 MAE (IN)", category="vit_baselines",
        family="ViT-L", config_yaml="baseline_vit_config2.yaml",
        model_name="vit_large_baseline", n_blocks=24, n_params_m=304,
        match_type=None, base_key=None,
    ),
    dict(
        key="vision", display="ViT-B/16 (IN)", category="matched_base_models",
        family="ViT-B", config_yaml="vision_config.yaml",
        model_name="Vision", n_blocks=12, n_params_m=86,
        match_type=None, base_key=None,
    ),
    dict(
        key="resnet18", display="ResNet-18", category="cnn_baselines",
        family="ResNet", config_yaml="resnet18.yaml",
        model_name="Resnet18", n_blocks=8, n_params_m=11.7,
        match_type=None, base_key=None, is_cnn=True,
    ),
    dict(
        key="densenet201", display="DenseNet-201", category="cnn_baselines",
        family="DenseNet", config_yaml="densenet201.yaml",
        model_name="Densenet201", n_blocks=4, n_params_m=20.0,
        match_type=None, base_key=None, is_cnn=True,
    ),
    # best model of each CNN family in a preliminary screen
    dict(
        key="resnet101", display="ResNet-101", category="cnn_baselines",
        family="ResNet", config_yaml="resnet101.yaml",
        model_name="Resnet101", n_blocks=33, n_params_m=44.5,
        match_type=None, base_key=None, is_cnn=True,
    ),
    dict(
        key="efficientnet_b5", display="EfficientNet-B5", category="cnn_baselines",
        family="EfficientNet", config_yaml="efficientnet_b5.yaml",
        model_name="efficientnet_b5", n_blocks=39, n_params_m=30.4,
        match_type=None, base_key=None, is_cnn=True,
    ),
    dict(
        key="regnety_016", display="RegNetY-1.6GF", category="cnn_baselines",
        family="RegNetY", config_yaml="regnety_016.yaml",
        model_name="regnety_016", n_blocks=18, n_params_m=11.2,
        match_type=None, base_key=None, is_cnn=True,
    ),
    dict(
        key="resnet152", display="ResNet-152", category="cnn_baselines",
        family="ResNet", config_yaml="resnet152.yaml",
        model_name="Resnet152", n_blocks=50, n_params_m=60.2,
        match_type=None, base_key=None, is_cnn=True,
    ),
    dict(
        key="efficientnet_b0", display="EfficientNet-B0", category="cnn_baselines",
        family="EfficientNet", config_yaml="efficientnet_b0.yaml",
        model_name="efficientnet_b0", n_blocks=16, n_params_m=5.3,
        match_type=None, base_key=None, is_cnn=True,
    ),
    dict(
        key="vit_giant_baseline", display="ViT-g/14 DINOv2 (LVD-142M)",
        category="vit_baselines", family="ViT-g",
        config_yaml="baseline_vit_config3.yaml",
        model_name="vit_giant_baseline", n_blocks=40, n_params_m=1135,
        match_type=None, base_key=None,
    ),
    # Glomerulus-specific DINO ViT-B/16 (jiangnansss/Code-for-GloPath).
    dict(
        key="glopath", display="GloPath", category="pathology_fms", family="GloPath",
        config_yaml="glopath_config0.yaml", model_name="glopath", n_blocks=12, n_params_m=86,
        match_type="exact_match", base_key="vision",
    ),
    # MAE natural-image ViTs
    dict(
        key="vit_base_mae", display="ViT-B/16 MAE (IN-1k)", category="vit_baselines",
        family="ViT-B", config_yaml="baseline_vit_config2.yaml",
        model_name="vit_base_mae", n_blocks=12, n_params_m=86,
        match_type=None, base_key=None,
    ),
    dict(
        key="vit_huge_mae", display="ViT-H/14 MAE (IN-1k)", category="vit_baselines",
        family="ViT-H", config_yaml="baseline_vit_config2.yaml",
        model_name="vit_huge_mae", n_blocks=32, n_params_m=632,
        match_type=None, base_key=None,
    ),
    # small models
    dict(
        key="vit_tiny_augreg", display="ViT-Ti/16 supervised (AugReg)", category="vit_baselines",
        family="ViT-Ti", config_yaml="baseline_vit_config2.yaml",
        model_name="vit_tiny_augreg", n_blocks=12, n_params_m=5.5,
        match_type=None, base_key=None,
    ),
    dict(
        key="mobilenetv3_small_100", display="MobileNetV3-Small", category="cnn_baselines",
        family="MobileNet", config_yaml="efficientnet_b0.yaml",
        model_name="mobilenetv3_small_100", n_blocks=12, n_params_m=2.5,
        match_type=None, base_key=None, is_cnn=True,
    ),
]


# Default depths and recipe used when no depth has been selected (frozen_hp); the benchmark uses its own.
FROZEN_DEPTH = {
    "uni2": 10,
    "virchow2": 8,
    "phikon": 12,
    "hoptimus": 8,
    "prov_gigapath": 8,
    "conch": 10,
    "gpfm": 10,
    "midnight": 10,
    "mstar": 10,
    "hibou": 12,
    "glopath": 10,
    "vit_base_mae": 10,
    "vit_huge_mae": 10,
    "vit_tiny_augreg": 10,
    "mobilenetv3_small_100": 12,
    "vit_huge_baseline": 10,
    "vit_large_baseline": 10,
    "vit_giant_baseline": 8,
    "vision": 10,
    "resnet18": 8,
    "densenet201": 4,
    "resnet34": 16,
    "resnet50": 16,
    "resnet101": 33,
    "resnet152": 50,
    "densenet121": 4,
    "densenet169": 4,
    "efficientnet_b0": 16,
    "efficientnet_b1": 23,
    "efficientnet_b2": 23,
    "efficientnet_b3": 26,
    "efficientnet_b4": 32,
    "efficientnet_b5": 39,
    "efficientnet_b6": 45,
    "efficientnet_b7": 55,
    "regnety_008": 18,
    "regnety_016": 18,
}

FROZEN_HP_SHARED = {
    "encoder_lr": 3e-5,
    "head_lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.3,
    "layerwise_lr_decay": 0.85,
    "loss": "weighted_ce",
    "head": "mlp",
    "augmentation": "moderate",
    "warmup_fraction": 0.05,
    "pos_weight": "full",
    "focal_gamma": 2.0,
    "label_smoothing": 0.0,
    "total_ce_weight": 1.0,
    "total_rce_weight": 1.0,
}

FROZEN_SELECTION_REASON = (
    "Frozen a priori recipe: preset last-N blocks; weighted CE with full "
    "class weight; MLP head; moderate aug; encoder_lr=3e-5, head_lr=1e-3. "
    "Not retuned on this outer fold."
)


def models_by_key() -> Dict[str, Dict]:
    return {m["key"]: m for m in MODELS}


def frozen_hp(model_key: str) -> Dict:
    hp = dict(FROZEN_HP_SHARED)
    if model_key in FROZEN_DEPTH:
        hp["trainable_depth"] = int(FROZEN_DEPTH[model_key])
    else:
        spec = models_by_key()[model_key]
        hp["trainable_depth"] = int(spec.get("n_blocks") or 99)
    return hp


def depth_choices(n_blocks: int) -> List[int]:
    """Head-only, last 2, last 4, then +2 up to the full encoder."""
    n = max(int(n_blocks), 0)
    vals = [0]
    if n >= 2:
        vals.extend(range(2, n + 1, 2))
    if n not in vals:
        vals.append(n)
    return vals


JOBS = [(m["key"], fold) for m in MODELS for fold in range(1, N_OUTER_FOLDS + 1)]
