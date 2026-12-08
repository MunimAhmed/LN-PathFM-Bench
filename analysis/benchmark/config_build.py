"""Build a pydantic Config for one benchmark run from a family YAML template."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml

from main_utils.config import Config

from . import protocol as P
from .paths import RUN_DIR, CONFIGS_FM, HDF5_PATH


def template_dict(config_yaml: str) -> dict:
    path = CONFIGS_FM / config_yaml
    with path.open() as f:
        raw = yaml.safe_load(f)
    return raw


def build_config(
    spec: Dict[str, Any],
    hp: Dict[str, Any],
    run_name: str,
    epochs: int,
    patience: int,
    seed: int,
    hdf5_path: Path = HDF5_PATH,
) -> Config:
    raw = deepcopy(template_dict(spec["config_yaml"]))
    raw["paths"]["run_name"] = run_name
    raw["paths"]["output_path_model"] = run_name
    raw["paths"]["output_path_dict"] = run_name + "_dict"
    raw["paths"]["hdf5_path"] = str(hdf5_path)

    raw["model"]["name"] = spec["model_name"]
    raw["model"]["fine_tune_last_n_blocks"] = int(hp["trainable_depth"])
    raw["model"]["dropout_p"] = float(hp["dropout"])
    raw["model"]["multihead"] = False
    raw["model"]["num_classes"] = 2
    raw["model"]["label"] = "class"
    raw["model"]["use_checkpointing"] = bool(spec.get("n_params_m", 0) >= 600)

    raw["optimizer"]["type"] = "AdamW"
    raw["optimizer"]["learning_rate"] = float(hp["encoder_lr"])

    raw["scheduler"]["type"] = "cosine_warm_up"
    raw["scheduler"]["warmup_ratio"] = float(hp["warmup_fraction"])

    raw["HDF5Dataset"]["cache_in_memory"] = P.CACHE_IN_MEMORY
    raw["augmentation"]["type"] = P.AUG_MAP[hp["augmentation"]]

    raw["training"]["split_level"] = "biopsy"
    raw["training"]["batch_size"] = P.BATCH_SIZE
    raw["training"]["accumulation_steps"] = P.ACCUMULATION_STEPS
    raw["training"]["epochs"] = int(epochs)
    raw["training"]["folds"] = 1
    raw["training"]["test_size"] = 0.15
    raw["training"]["tune_hyperparameters"] = False
    raw["training"]["n_trials"] = 0
    raw["training"]["mc_iterations"] = P.MC_T_SAVED
    raw["training"]["seed"] = int(seed)
    raw["training"]["use_mixed_precision"] = P.MIXED_PRECISION
    raw["training"]["early_stopping_patience"] = int(patience)
    raw["training"]["early_stopping_delta"] = P.EARLY_STOP_DELTA
    raw["training"]["gradient_clipping"] = P.GRADIENT_CLIP

    raw["misc"]["cuda"] = 0
    raw["misc"]["criterion_weight"] = "None"
    raw["misc"]["deterministic"] = False

    raw["data"]["num_workers"] = P.NUM_WORKERS
    raw["data"]["prefetch_factor"] = 2

    raw["profiler"]["activation"] = False
    raw["tensorboard"]["activation"] = False
    raw["ACM"]["activation"] = False

    raw["loss_function"] = "TotalCrossEntropyLoss"
    yaml_extra = {
        "loss_parameters": {
            "total_ce_loss": {
                "ce_weight": float(hp.get("total_ce_weight", 1.0)),
                "rce_weight": float(hp.get("total_rce_weight", 1.0)),
            }
        }
    }

    cfg = Config(**raw)
    snap = RUN_DIR / "configs" / "run_yamls"
    snap.mkdir(parents=True, exist_ok=True)
    dump = dict(raw)
    dump.update(yaml_extra)
    with (snap / f"{run_name}.yaml").open("w") as f:
        yaml.safe_dump(dump, f, sort_keys=False)
    return cfg
