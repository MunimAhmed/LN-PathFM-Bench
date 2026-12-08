"""Locked benchmark protocol: 12-biopsy hold-out, total cross-entropy, last-N depth search.

Optimizer, head and augmentation are fixed a priori. The number of fine-tuned blocks (last-N) is the only
searched setting, scored on 3 biopsy-grouped folds of the 66 development biopsies. The 12 held-out biopsies
are never used for selection.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from core.protocol import MODELS, models_by_key  # noqa: F401

SPLIT_SEED = 42
HPO_SEED = 42
FINAL_SEEDS = (42, 43, 44)
N_INNER_FOLDS = 3
N_FINAL_FOLDS = 5

# Held-out biopsies (biopsy_id as strings): a 15% GroupShuffleSplit with seed 42, locked as an ID list.
HELD_OUT_BIOPSIES = (
    "0", "4", "10", "12", "22", "30", "33", "34", "49", "61", "66", "77",
)

HPO_MAX_EPOCHS = 30
HPO_PATIENCE = 8
FINAL_MAX_EPOCHS = 100
FINAL_PATIENCE = 10
EARLY_STOP_DELTA = 0.001

BATCH_SIZE = 32
ACCUMULATION_STEPS = 4
GRADIENT_CLIP = 1.0
MIXED_PRECISION = True
NUM_WORKERS = 2
CACHE_IN_MEMORY = True

MC_T_SAVED = 20
# Prefix lengths reported from the T=20 traces. Do not require extra GPU
# passes; T=30/50/100 would need a new inference job.
MC_T_SWEEP = (1, 2, 5, 10, 15, 20)
CALIB_BIOPSY_FRACTION = 0.15
THRESHOLD_DEFAULT = 0.5

AUG_MAP = {"none": "none", "mild": "basic", "moderate": "advanced"}

# Probe schema 2 records the timm normalization of the Google/JAX-family ViT checkpoints;
# schema-1 results of these models used the ImageNet default normalization and are not
# eligible for selection.
PROBE_RESULT_SCHEMA_VERSION = 2
MIN_PROBE_SCHEMA_BY_MODEL = {
    "vision": PROBE_RESULT_SCHEMA_VERSION,
    "vit_huge_baseline": PROBE_RESULT_SCHEMA_VERSION,
    "hibou": PROBE_RESULT_SCHEMA_VERSION,
    "glopath": PROBE_RESULT_SCHEMA_VERSION,
    "vit_base_mae": PROBE_RESULT_SCHEMA_VERSION,
    "vit_huge_mae": PROBE_RESULT_SCHEMA_VERSION,
    "vit_tiny_augreg": PROBE_RESULT_SCHEMA_VERSION,
}
NORMALIZATION_PROFILE_BY_MODEL = {
    "vision": "imagenet_inception",
    "vit_huge_baseline": "imagenet_inception",
    "vit_large_baseline": "imagenet",
    "vit_giant_baseline": "imagenet",
    "efficientnet_b5": "imagenet",
    "densenet201": "imagenet",
    "resnet101": "imagenet",
    "resnet152": "imagenet",
    "resnet18": "imagenet",
    "efficientnet_b0": "imagenet",
    "hibou": "hibou",
    "glopath": "imagenet",
    "vit_base_mae": "imagenet",
    "vit_huge_mae": "imagenet",
    "vit_tiny_augreg": "imagenet_inception",
    "mobilenetv3_small_100": "imagenet",
}

# Last-N grid (head only, then every two blocks). The job lists below are concatenated in a fixed
# order, so a Slurm array index always maps to the same (model, depth):
#   0-64  DEPTH_GRID
#   65+  DEPTH_GRID_EXTENDED (16, 20)
#   then DEPTH_GRID_FILL (2, 6, 14, 18) capped at each model's n_blocks.
# Reported grid: every two blocks from the frozen encoder (MLP head only) to 20.
DEPTH_GRID = (0, 4, 8, 10, 12)
DEPTH_GRID_EXTENDED = (16, 20)
DEPTH_GRID_FILL = (2, 6, 14, 18)
REQUESTED_DEPTHS = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20)
BA_TOL = 0.01  # tolerance of the alternative rule (SELECTION_REASON_ORIGINAL); used only if SELECTION_RULE changes
# Selection rule: highest mean development BA; depths within
# BA_TIE of the best (equal at two decimals) are ties and the shallowest wins.
SELECTION_RULE = "max_ba_shallowest_tie"
BA_TIE = 0.005

# Last-N is searched per pathology FM and matched ImageNet ViT.
# Fixed order (array indices):
# 0-9 UNI2/CONCH, 10-44 other FMs, 45-59 ViT-B/L/H, 60-64 ViT-g.
# CNN anchors are appended after all transformer jobs (see PROBE_JOBS_CNN).
PROBE_MODELS = (
    "uni2",
    "conch",
    "virchow2",
    "phikon",
    "hoptimus",
    "prov_gigapath",
    "gpfm",
    "midnight",
    "mstar",
    "vision",
    "vit_large_baseline",
    "vit_huge_baseline",
    "vit_giant_baseline",
)

# CNNs: same shared recipe, full fine-tuning only; listed separately so the
# transformer indices 0..138 are unchanged.
CNN_PROBE_MODELS = (
    "efficientnet_b5",
    "densenet201",
    "resnet101",
    # indices 139-165 above, the next three after them
    "resnet152",
    "resnet18",
    "efficientnet_b0",
)

# Hibou-L and GloPath; kept in their own list so the indices above are unchanged.
EXTRA_FM_PROBE_MODELS = (
    "hibou",
    "glopath",
)

# MAE natural-image ViTs, after all jobs above.
EXTRA_VIT_PROBE_MODELS = (
    "vit_base_mae",
    "vit_huge_mae",
)

# Small models, after the MAE jobs.
TINY_VIT_PROBE_MODELS = ("vit_tiny_augreg",)
TINY_CNN_PROBE_MODELS = ("mobilenetv3_small_100",)

# Depths beyond the base grid: the full-depth point of every model deeper than 20 blocks,
# 22, 24, ... for models whose development BA was still rising at 20 (depth_extension.py),
# and the complete even grid to full depth for every FM backbone. Last in all_probe_jobs().
DEPTH_EXTENSION_JOBS = (
    ("uni2", 24), ("phikon", 24), ("gpfm", 24), ("mstar", 24), ("hibou", 24),
    ("vit_large_baseline", 24),
    ("virchow2", 32), ("vit_huge_mae", 32),
    ("hoptimus", 40), ("prov_gigapath", 40), ("midnight", 40), ("vit_giant_baseline", 40),
    ("virchow2", 22), ("hoptimus", 22),
    # second step of the extension rule: Virchow2 fell at 22 (stop);
    # H-Optimus-0 d22 0.8534 >= best shallower 0.8531 (extend).
    ("hoptimus", 24),
    # complete even grid to full depth
    ("uni2", 22),
    ("virchow2", 24), ("virchow2", 26), ("virchow2", 28), ("virchow2", 30),
    ("phikon", 22),
    ("hoptimus", 26), ("hoptimus", 28), ("hoptimus", 30), ("hoptimus", 32),
    ("hoptimus", 34), ("hoptimus", 36), ("hoptimus", 38),
    ("prov_gigapath", 22), ("prov_gigapath", 24), ("prov_gigapath", 26), ("prov_gigapath", 28),
    ("prov_gigapath", 30), ("prov_gigapath", 32), ("prov_gigapath", 34), ("prov_gigapath", 36),
    ("prov_gigapath", 38),
    ("gpfm", 22),
    ("midnight", 22), ("midnight", 24), ("midnight", 26), ("midnight", 28), ("midnight", 30),
    ("midnight", 32), ("midnight", 34), ("midnight", 36), ("midnight", 38),
    ("mstar", 22), ("vit_large_baseline", 22),
    ("vit_giant_baseline", 22), ("vit_giant_baseline", 24), ("vit_giant_baseline", 26),
    ("vit_giant_baseline", 28), ("vit_giant_baseline", 30), ("vit_giant_baseline", 32),
    ("vit_giant_baseline", 34), ("vit_giant_baseline", 36), ("vit_giant_baseline", 38),
    ("hibou", 22),
    ("vit_huge_mae", 22), ("vit_huge_mae", 24), ("vit_huge_mae", 26), ("vit_huge_mae", 28),
    ("vit_huge_mae", 30),
)

SHARED_HP = {
    "encoder_lr": 3e-5,
    "head_lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.3,
    "layerwise_lr_decay": 0.85,
    "loss": "total_ce",
    "head": "mlp",
    "augmentation": "moderate",
    "warmup_fraction": 0.05,
    "pos_weight": "one",
    "focal_gamma": 2.0,
    "label_smoothing": 0.0,
    "total_ce_weight": 1.0,
    "total_rce_weight": 1.0,
}

SELECTION_REASON_ORIGINAL = (
    "Last-N selected on 3 grouped inner folds of the 66 development biopsies. "
    "Keep depths within 0.01 mean inner BA of the best; among those pick lowest "
    "AURC, then fold SD, then shallower unfreeze. The locked 12-biopsy test is "
    "not used for selection. TotalCrossEntropyLoss here is cross-entropy plus "
    "a positive predictive-entropy penalty (ce_weight=rce_weight=1)."
)

SELECTION_REASON = (
    "Last-N selected on 3 grouped inner folds of the 66 development biopsies: highest "
    "mean balanced accuracy, with depths within 0.005 of the best treated as ties and the "
    "shallowest tie selected. The locked 12-biopsy test is not "
    "used for selection."
)

CNN_SELECTION_REASON = (
    "CNNs use prespecified full fine-tuning (every residual, MBConv or dense "
    "block unfrozen). Block-wise last-N is not searched for CNNs. The held-out "
    "12-biopsy test is not used for this choice."
)


def frozen_hp(trainable_depth: int) -> Dict:
    hp = dict(SHARED_HP)
    hp["trainable_depth"] = int(trainable_depth)
    return hp


# job index -> (model_key, depth); each job runs all 3 inner folds.
PROBE_JOBS: List[Tuple[str, int]] = [
    (m, int(d)) for m in PROBE_MODELS for d in DEPTH_GRID
]
# indices 65+
PROBE_JOBS_EXTENDED: List[Tuple[str, int]] = [
    (m, int(d)) for m in PROBE_MODELS for d in DEPTH_GRID_EXTENDED
]


def n_blocks_for(model_key: str) -> int:
    return int(models_by_key()[model_key]["n_blocks"])


def depth_fits(model_key: str, depth: int) -> bool:
    return int(depth) <= n_blocks_for(model_key)


def is_cnn(model_key: str) -> bool:
    return bool(models_by_key()[model_key].get("is_cnn"))


def cnn_full_depth(model_key: str) -> int:
    """Prespecified CNN protocol: unfreeze every residual/MBConv/dense block."""
    return n_blocks_for(model_key)


def assert_allowed_depth(model_key: str, depth: int) -> None:
    """Refuse CNN block-wise last-N so those runs cannot re-enter analysis."""
    if is_cnn(model_key) and int(depth) != cnn_full_depth(model_key):
        raise SystemExit(
            f"{model_key}: CNN protocol is full fine-tune only "
            f"(depth={cnn_full_depth(model_key)}). "
            f"Block-wise last-N={depth} is not allowed."
        )


def requested_depths_for(model_key: str) -> List[int]:
    """Depths used for selection.

    Transformers: even last-N grid capped at architecture depth, plus any
    DEPTH_EXTENSION_JOBS depths for the model (full depth; still-rising steps).
    CNNs: full fine-tune only (`n_blocks`). No block-wise search.
    """
    if is_cnn(model_key):
        return [cnn_full_depth(model_key)]
    base = [int(d) for d in REQUESTED_DEPTHS if depth_fits(model_key, int(d))]
    ext = [int(d) for m, d in DEPTH_EXTENSION_JOBS if m == model_key and depth_fits(m, d)]
    return sorted(set(base + ext))


def transformer_probe_models() -> Tuple[str, ...]:
    return (tuple(PROBE_MODELS) + tuple(EXTRA_FM_PROBE_MODELS) + tuple(EXTRA_VIT_PROBE_MODELS)
            + tuple(TINY_VIT_PROBE_MODELS))


def selection_models() -> Tuple[str, ...]:
    return transformer_probe_models() + tuple(CNN_PROBE_MODELS) + tuple(TINY_CNN_PROBE_MODELS)


# Even-grid depths not in DEPTH_GRID / DEPTH_GRID_EXTENDED. Models with fewer
# than 20 blocks (CONCH, ViT-B) omit 14–20 rather than interpolating.
PROBE_JOBS_FILL: List[Tuple[str, int]] = [
    (m, int(d))
    for m in PROBE_MODELS
    for d in DEPTH_GRID_FILL
    if depth_fits(m, d)
]

# CNN jobs are full fine-tune only. Block-wise last-N is not a CNN protocol.
PROBE_JOBS_CNN: List[Tuple[str, int]] = [
    (m, cnn_full_depth(m)) for m in CNN_PROBE_MODELS
]

# Full even last-N grid for models added after the frozen transformer/CNN prefix.
PROBE_JOBS_EXTRA_FM: List[Tuple[str, int]] = [
    (m, int(d))
    for m in EXTRA_FM_PROBE_MODELS
    for d in requested_depths_for(m)
    if (m, int(d)) not in DEPTH_EXTENSION_JOBS  # extension depths live in their own list
]


PROBE_JOBS_EXTRA_VIT: List[Tuple[str, int]] = [
    (m, int(d))
    for m in EXTRA_VIT_PROBE_MODELS
    for d in requested_depths_for(m)
    if (m, int(d)) not in DEPTH_EXTENSION_JOBS  # extension depths live in their own list
]
PROBE_JOBS_TINY: List[Tuple[str, int]] = (
    [(m, int(d)) for m in TINY_VIT_PROBE_MODELS for d in requested_depths_for(m)]
    + [(m, cnn_full_depth(m)) for m in TINY_CNN_PROBE_MODELS]
)


def all_probe_jobs() -> List[Tuple[str, int]]:
    return (
        list(PROBE_JOBS)
        + list(PROBE_JOBS_EXTENDED)
        + list(PROBE_JOBS_FILL)
        + list(PROBE_JOBS_CNN)
        + list(PROBE_JOBS_EXTRA_FM)
        + list(PROBE_JOBS_EXTRA_VIT)
        + list(PROBE_JOBS_TINY)
        + list(DEPTH_EXTENSION_JOBS)  # keep last; append-only
    )
