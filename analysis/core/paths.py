"""Repository locations shared by every study.

Data, run outputs and checkpoints can be moved with environment variables:

    LNPFM_DATA          folder with the image HDF5 files            (default: data/)
    LNPFM_HDF5          the 224-px image file                       (default: $LNPFM_DATA/images_224_new.hdf5)
    LNPFM_RUNS          run outputs, one folder per study           (default: runs/)
    LNPFM_CHECKPOINTS   fine-tuned weights, one folder per study    (default: checkpoints/)
    LNPFM_RESULTS       summary tables written by the analysis steps (default: results/)
    LNPFM_METRICS       per-fold records of src/train.py runs        (default: metrics/)
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
CONFIGS_FM = PROJECT_ROOT / "configs" / "FMs"

DATA_DIR = Path(os.environ.get("LNPFM_DATA", PROJECT_ROOT / "data"))
HDF5_PATH = Path(os.environ.get("LNPFM_HDF5", DATA_DIR / "images_224_new.hdf5"))
RUNS_ROOT = Path(os.environ.get("LNPFM_RUNS", PROJECT_ROOT / "runs"))
CHECKPOINTS_ROOT = Path(os.environ.get("LNPFM_CHECKPOINTS", PROJECT_ROOT / "checkpoints"))
RESULTS_ROOT = Path(os.environ.get("LNPFM_RESULTS", PROJECT_ROOT / "results"))
METRICS_ROOT = Path(os.environ.get("LNPFM_METRICS", PROJECT_ROOT / "metrics"))   # src/train.py runs (CNN baselines)
LOGS_ROOT = PROJECT_ROOT / "logs"


def study_dirs(study: str) -> tuple:
    """(run output folder, checkpoint folder) of one study."""
    return RUNS_ROOT / study, CHECKPOINTS_ROOT / study
