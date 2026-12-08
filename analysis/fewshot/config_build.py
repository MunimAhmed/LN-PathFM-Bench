"""Build a Config for frozen embedding extraction. Writes only under fewshot."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml

from main_utils.config import Config

from . import protocol as P
from .paths import RUN_DIR, CONFIGS_FM, HDF5_PATH


def build_config(spec: Dict[str, Any], run_name: str, hdf5_path: Path = HDF5_PATH) -> Config:
    hp = P.frozen_hp()
    with (CONFIGS_FM / spec["config_yaml"]).open() as f:
        raw = yaml.safe_load(f)
    raw = deepcopy(raw)
    raw["paths"]["run_name"] = run_name
    raw["paths"]["output_path_model"] = run_name
    raw["paths"]["output_path_dict"] = run_name + "_dict"
    raw["paths"]["hdf5_path"] = str(hdf5_path)
    raw["model"]["name"] = spec["model_name"]
    raw["model"]["fine_tune_last_n_blocks"] = 0
    raw["model"]["dropout_p"] = 0.0
    raw["model"]["multihead"] = False
    raw["model"]["num_classes"] = 2
    raw["model"]["label"] = "class"
    raw["model"]["use_checkpointing"] = bool(spec.get("n_params_m", 0) >= 600)
    raw["augmentation"]["type"] = "none"
    raw["HDF5Dataset"]["cache_in_memory"] = P.CACHE_IN_MEMORY
    raw["training"]["batch_size"] = P.BATCH_SIZE
    raw["training"]["epochs"] = 1
    raw["training"]["folds"] = 1
    raw["training"]["seed"] = P.SPLIT_SEED
    raw["training"]["use_mixed_precision"] = P.MIXED_PRECISION
    raw["training"]["accumulation_steps"] = 1
    raw["misc"]["cuda"] = 0
    raw["data"]["num_workers"] = P.NUM_WORKERS
    raw["data"]["prefetch_factor"] = 2
    raw["profiler"]["activation"] = False
    raw["tensorboard"]["activation"] = False
    raw["ACM"]["activation"] = False
    cfg = Config(**raw)
    snap = RUN_DIR / "configs" / "run_yamls"
    snap.mkdir(parents=True, exist_ok=True)
    with (snap / f"{run_name}.yaml").open("w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    return cfg
