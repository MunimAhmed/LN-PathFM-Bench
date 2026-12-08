"""Output locations of the benchmark (depth search, five-fold models, held-out evaluation).

LNPFM_BENCHMARK_TAG=<tag> sends a separate run (e.g. the supervised ViT reruns) to runs/benchmark_<tag>/.
"""
import os
import re

from core.paths import CONFIGS_FM, HDF5_PATH, LOGS_ROOT, PROJECT_ROOT, SRC_ROOT, study_dirs  # noqa: F401

TAG = os.environ.get("LNPFM_BENCHMARK_TAG", "")
if TAG and not re.fullmatch(r"[A-Za-z0-9_]+", TAG):
    raise ValueError("LNPFM_BENCHMARK_TAG must contain only letters, digits and underscores")
RUN_DIR, CHECKPOINT_ROOT = study_dirs("benchmark" + ("_" + TAG if TAG else ""))

SUBDIRS = [
    "configs",
    "hpo_logs",
    "predictions",
    "metrics",
    "statistics",
    "tables",
    "execution_logs",
]

CKPT_SUBDIRS = [
    "pathology_fms",
    "matched_base_models",
    "cnn_baselines",
    "vit_baselines",
]


def ensure_dirs() -> None:
    for name in SUBDIRS:
        (RUN_DIR / name).mkdir(parents=True, exist_ok=True)
    for name in CKPT_SUBDIRS:
        (CHECKPOINT_ROOT / name).mkdir(parents=True, exist_ok=True)
    (LOGS_ROOT / "benchmark").mkdir(parents=True, exist_ok=True)
