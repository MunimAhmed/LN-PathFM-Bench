"""Few-shot protocol: frozen encoder, k-shot draws, linear probe and nearest centroid, locked test.

Follows the few-shot evaluations of UNI (Nat Med 2024), CONCH (Nat Med 2024) and Prov-GigaPath (Nature 2024).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from core.protocol import MODELS, models_by_key  # noqa: F401

SPLIT_SEED = 42
SHOT_SEEDS = tuple(range(42, 52))  # 10 independent draws
N_SHOT_SEEDS = len(SHOT_SEEDS)

# Same order as benchmark.protocol.PROBE_MODELS; the list order fixes the job indices.
FEWSHOT_MODELS: Tuple[str, ...] = (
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
    # added after the first set
    "glopath",
    "vit_base_mae",
    "vit_huge_mae",
    # Hibou-L and the small ViT reference
    "hibou",
    "vit_tiny_augreg",
)

# Biopsy-level k: train has only 6 majority-positive biopsies, so k<=4.
BIOPSY_K = (1, 2, 4)
# Patch-level k: CONCH-style ROI few-shot (k examples per class).
PATCH_K = (1, 2, 4, 8, 16, 32)
CLASSIFIERS = ("prototype", "logreg")

BATCH_SIZE = 32
NUM_WORKERS = 2
CACHE_IN_MEMORY = True
MIXED_PRECISION = True

HP = {
    "encoder_lr": 3e-5,
    "head_lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.0,
    "layerwise_lr_decay": 0.85,
    "loss": "ce",
    "head": "linear",
    "augmentation": "none",
    "warmup_fraction": 0.0,
    "pos_weight": "one",
    "focal_gamma": 2.0,
    "label_smoothing": 0.0,
    "total_ce_weight": 1.0,
    "total_rce_weight": 1.0,
    "trainable_depth": 0,
}

JOBS: List[str] = list(FEWSHOT_MODELS)

PROTOCOL_NOTE = (
    "Frozen-encoder few-shot on the locked 12-biopsy test. Shots are drawn "
    "only from the 66 train biopsies. Two regimes: (1) biopsy-shot = k majority-"
    "class biopsies per class, all of their patches; (2) patch-shot = k patches "
    "per class, preferring one patch per biopsy when k is small. Classifiers: "
    "L2-normalized nearest centroid (prototype) and L2-regularized logistic "
    "regression. Full-train linear probe is the many-shot frozen ceiling. "
    "Encoder is never fine-tuned."
)


def frozen_hp() -> Dict:
    return dict(HP)
