"""Last-N inner probe: one (model, depth) trains all 3 grouped inner folds.

Never reads the locked 12-biopsy test set except to assert it is unused.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch

from core.protocol import models_by_key
from core.splits import load_index_table
from core.trainer import release_run, train_one_split

from . import protocol as P
from .config_build import build_config
from .paths import RUN_DIR, CHECKPOINT_ROOT, HDF5_PATH, ensure_dirs
from .splits import inner_indices, load_locked_splits

logger = logging.getLogger("benchmark")


def metrics_path(model_key: str, depth: int) -> Path:
    return RUN_DIR / "metrics" / "depth_probe" / f"{model_key}_d{depth}_inner.json"


def run_depth_probe(model_key: str, depth: int, force: bool = False) -> Path:
    ensure_dirs()
    P.assert_allowed_depth(model_key, depth)
    spec = models_by_key()[model_key]
    out_path = metrics_path(model_key, depth)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_blocks = int(spec.get("n_blocks") or 0)
    if int(depth) > n_blocks:
        payload = {
            "result_schema_version": P.PROBE_RESULT_SCHEMA_VERSION,
            "model_key": model_key,
            "display": spec["display"],
            "trainable_depth": int(depth),
            "n_blocks": n_blocks,
            "normalization_profile": P.NORMALIZATION_PROFILE_BY_MODEL.get(
                model_key, "model_registry"
            ),
            "skipped": True,
            "skip_reason": (
                f"Requested last-N={depth} exceeds architecture depth "
                f"n_blocks={n_blocks}; evaluated up to {n_blocks} only."
            ),
            "protocol": "depth_probe",
            "test_unused": True,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        logger.info("Skip %s depth %s: n_blocks=%s", model_key, depth, n_blocks)
        return out_path
    locked = load_locked_splits()
    test_bios = set(locked["test_biopsies"])
    df = load_index_table()
    df["biopsy_id"] = df["biopsy_id"].astype(str)

    from main_utils.datasets_utils import HDF5Dataset

    dataset = HDF5Dataset(
        hdf5_file=str(HDF5_PATH),
        indices=df["index"].to_numpy(),
        transform=None,
        processor=None,
        for_vision=False,
        cache_in_memory=P.CACHE_IN_MEMORY,
        label_names=["class"],
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hp = P.frozen_hp(depth)
    out_path = metrics_path(model_key, depth)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        from .provenance import require_current
        require_current(model_key, json.loads(out_path.read_text()))
        logger.info("Skip %s depth %s: %s", model_key, depth, out_path)
        return out_path

    ckpt_dir = CHECKPOINT_ROOT / spec["category"] / model_key / f"depth{depth}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fold_rows = []
    for inner in range(1, P.N_INNER_FOLDS + 1):
        tr, va, y_tr = inner_indices(df, locked, inner)
        used = set(df.loc[df["index"].isin(np.concatenate([tr, va])), "biopsy_id"].astype(str))
        if not used.isdisjoint(test_bios):
            raise RuntimeError(f"Inner fold {inner} contains held-out biopsies: {sorted(used & test_bios)}")
        run_name = f"{model_key}_d{depth}_i{inner}"
        cfg = build_config(
            spec, hp, run_name, epochs=P.HPO_MAX_EPOCHS, patience=P.HPO_PATIENCE, seed=P.HPO_SEED,
        )
        ckpt_path = str(ckpt_dir / f"inner{inner}.pt")
        result = train_one_split(
            spec, hp, cfg, dataset, tr, va, y_tr, device,
            epochs=P.HPO_MAX_EPOCHS, patience=P.HPO_PATIENCE, seed=P.HPO_SEED,
            ckpt_path=ckpt_path,
        )
        vm = result["val_metrics"]
        row = {
            "model_key": model_key,
            "trainable_depth": depth,
            "inner_fold": inner,
            "best_epoch": result["best_epoch"],
            "n_trainable": result["n_trainable"],
            **{k: float(vm[k]) for k in vm},
        }
        fold_rows.append(row)
        logger.info(
            "Probe %s d=%s inner=%s val BA=%.4f AURC=%.4f NLL=%.4f",
            model_key, depth, inner, row["ba"], row["aurc"], row["nll"],
        )
        release_run(result)

    mean_m = {
        k: float(np.mean([r[k] for r in fold_rows]))
        for k in ("ba", "prolif_f1", "prolif_auprc", "nll", "aurc", "auroc", "acc")
    }
    payload = {
        "result_schema_version": P.PROBE_RESULT_SCHEMA_VERSION,
        "model_key": model_key,
        "display": spec["display"],
        "trainable_depth": depth,
        "normalization_profile": P.NORMALIZATION_PROFILE_BY_MODEL.get(
            model_key, "model_registry"
        ),
        "hp": hp,
        "inner_folds": fold_rows,
        "mean_metrics": mean_m,
        "ba_std": float(np.std([r["ba"] for r in fold_rows])),
        "n_trainable": int(fold_rows[0]["n_trainable"]),
        "protocol": "depth_probe",
        "test_unused": True,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path
