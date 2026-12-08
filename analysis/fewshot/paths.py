"""Output locations of the few-shot study (frozen features, logistic regression)."""

from pathlib import Path

from benchmark.paths import RUN_DIR as BENCHMARK_DIR
from core.paths import CONFIGS_FM, HDF5_PATH, LOGS_ROOT, PROJECT_ROOT, SRC_ROOT, study_dirs  # noqa: F401

HOLDOUT_LOCK = BENCHMARK_DIR / "configs" / "fold_splits.json"
RUN_DIR, CHECKPOINT_ROOT = study_dirs("fewshot")

SUBDIRS = [
    "configs",
    "embeddings",
    "metrics",
    "predictions",
    "tables",
    "reports",
    "execution_logs",
]


def ensure_dirs() -> None:
    for name in SUBDIRS:
        (RUN_DIR / name).mkdir(parents=True, exist_ok=True)
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    (LOGS_ROOT / "fewshot").mkdir(parents=True, exist_ok=True)


def embedding_path(model_key: str) -> Path:
    return RUN_DIR / "embeddings" / f"{model_key}_frozen.npz"


def metrics_path(model_key: str) -> Path:
    return RUN_DIR / "metrics" / f"{model_key}_fewshot.json"
