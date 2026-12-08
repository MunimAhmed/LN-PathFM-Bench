"""Score existing inner-fold checkpoints on the locked 12-biopsy test.

Checkpoint selection already happened on inner validation during training.
This module never uses test metrics for early stopping, depth selection, or
hyperparameter choices. Threshold is the protocol default 0.5.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from core.protocol import models_by_key
from core.splits import load_index_table
from core.trainer import (
    build_model,
    collect_logits,
    resolve_transforms,
)

from . import protocol as P
from .config_build import build_config
from .depth_job import metrics_path
from .paths import RUN_DIR, CHECKPOINT_ROOT, HDF5_PATH, ensure_dirs
from .splits import load_locked_splits

logger = logging.getLogger("benchmark")

THR = float(P.THRESHOLD_DEFAULT)


def test_metrics_path(model_key: str, depth: int) -> Path:
    return RUN_DIR / "metrics" / "locked_test_eval" / f"{model_key}_d{depth}_locked_test.json"


def _pred_path(model_key: str, depth: int, inner: int) -> Path:
    return (
        RUN_DIR
        / "predictions"
        / "locked_test_eval"
        / f"{model_key}_d{depth}_inner{inner}.csv.gz"
    )


def _softmax_p1(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)
    return p[:, 1]


def _metrics(y: np.ndarray, p: np.ndarray, thr: float = THR) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= thr).astype(int)
    rec0 = float(recall_score(y, pred, pos_label=0, zero_division=0.0))
    rec1 = float(recall_score(y, pred, pos_label=1, zero_division=0.0))
    prec0 = float(precision_score(y, pred, pos_label=0, zero_division=0.0))
    prec1 = float(precision_score(y, pred, pos_label=1, zero_division=0.0))
    f10 = float(f1_score(y, pred, pos_label=0, zero_division=0.0))
    f11 = float(f1_score(y, pred, pos_label=1, zero_division=0.0))
    try:
        auroc = float(roc_auc_score(y, p))
    except ValueError:
        auroc = float("nan")
    try:
        auprc = float(average_precision_score(y, p))
    except ValueError:
        auprc = float("nan")
    try:
        mcc = float(matthews_corrcoef(y, pred))
    except ValueError:
        mcc = float("nan")
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    row_sums = cm.sum(axis=1, keepdims=True).astype(float)
    cmn = np.divide(cm, np.clip(row_sums, 1.0, None))
    return {
        "acc": float(accuracy_score(y, pred)),
        "ba": float(balanced_accuracy_score(y, pred)),
        "prec_macro": float(precision_score(y, pred, average="macro", zero_division=0.0)),
        "prec_weighted": float(precision_score(y, pred, average="weighted", zero_division=0.0)),
        "prec_0": prec0,
        "prec_1": prec1,
        "rec_0": rec0,
        "rec_1": rec1,
        "sens": rec1,
        "spec": rec0,
        "f1_0": f10,
        "f1_1": f11,
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0.0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0.0)),
        "auroc": auroc,
        "auprc": auprc,
        "mcc": mcc,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "cm_raw": cm.astype(int).tolist(),
        "cm_norm": cmn.tolist(),
        "threshold": float(thr),
        "n": int(len(y)),
    }


def run_locked_test_eval(model_key: str, depth: int) -> Path:
    """Load inner-fold checkpoints selected on validation; score locked test."""
    ensure_dirs()
    P.assert_allowed_depth(model_key, depth)
    spec = models_by_key()[model_key]
    out_path = test_metrics_path(model_key, depth)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_dir = RUN_DIR / "predictions" / "locked_test_eval"
    pred_dir.mkdir(parents=True, exist_ok=True)

    n_blocks = int(spec.get("n_blocks") or 0)
    if int(depth) > n_blocks:
        payload = {
            "model_key": model_key,
            "display": spec["display"],
            "trainable_depth": int(depth),
            "n_blocks": n_blocks,
            "skipped": True,
            "skip_reason": (
                f"Requested last-N={depth} exceeds n_blocks={n_blocks}; "
                "no test evaluation."
            ),
            "protocol": "locked_test_eval",
            "test_used_for_selection": False,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        return out_path

    probe = metrics_path(model_key, depth)
    inner_val = {}
    if not probe.exists():
        raise RuntimeError(
            f"Cannot evaluate {model_key} depth {depth}: missing probe {probe}"
        )
    rec = json.loads(probe.read_text())
    required_schema = int(P.MIN_PROBE_SCHEMA_BY_MODEL.get(model_key, 1))
    if model_key in P.MIN_PROBE_SCHEMA_BY_MODEL and (
        int(rec.get("result_schema_version", 1)) < required_schema
        or rec.get("normalization_profile")
        != P.NORMALIZATION_PROFILE_BY_MODEL.get(model_key)
    ):
        raise RuntimeError(
            f"Cannot evaluate {model_key} depth {depth}: its inner probe "
            "was trained with an older normalization and must be retrained"
        )
    if rec.get("skipped"):
        payload = dict(rec)
        payload["protocol"] = "locked_test_eval"
        payload["test_used_for_selection"] = False
        out_path.write_text(json.dumps(payload, indent=2))
        return out_path
    for row in rec.get("inner_folds") or []:
        inner_val[int(row["inner_fold"])] = row

    locked = load_locked_splits()
    df = load_index_table()
    df["biopsy_id"] = df["biopsy_id"].astype(str)
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)
    test_map = df.set_index("index")
    test_bios = set(map(str, locked["test_biopsies"]))
    used = set(test_map.loc[test_idx, "biopsy_id"].astype(str))
    if used != test_bios:
        raise RuntimeError(f"Locked test biopsy mismatch: {sorted(used ^ test_bios)}")

    from main_utils.datasets_utils import HDF5Dataset
    from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset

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
    run_name = f"{model_key}_d{depth}_evaltest"
    cfg = build_config(
        spec, hp, run_name, epochs=1, patience=1, seed=P.HPO_SEED,
    )
    _tr_tf, va_tf, processor, for_vision = resolve_transforms(spec, cfg)
    test_loader = create_dataloader_from_dataset(
        dataset, test_idx, cfg, "test", va_tf, processor, for_vision
    )

    ckpt_dir = CHECKPOINT_ROOT / spec["category"] / model_key / f"depth{depth}"
    fold_rows = []
    missing = []
    use_amp = device.type == "cuda" and P.MIXED_PRECISION

    for inner in range(1, P.N_INNER_FOLDS + 1):
        ckpt_path = ckpt_dir / f"inner{inner}.pt"
        if not ckpt_path.exists():
            missing.append(str(ckpt_path))
            continue
        model = build_model(spec, hp, cfg, device)
        try:
            blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        except TypeError:
            blob = torch.load(ckpt_path, map_location=device)
        state = blob["model_state_dict"] if isinstance(blob, dict) and "model_state_dict" in blob else blob
        model.load_state_dict(state, strict=True)
        model.eval()
        y, logits = collect_logits(model, test_loader, device, use_amp)
        p = _softmax_p1(logits)
        pred = (p >= THR).astype(int)
        bio = test_map.loc[test_idx, "biopsy_id"].astype(str).to_numpy()
        y_true_tab = test_map.loc[test_idx, "y"].to_numpy().astype(int)
        if not np.array_equal(y.astype(int), y_true_tab):
            raise RuntimeError(
                f"{model_key} d{depth} inner{inner}: loader labels != index table"
            )
        metrics = _metrics(y, p, THR)
        pred_df = pd.DataFrame(
            {
                "model_key": model_key,
                "display": spec["display"],
                "protocol": "inner_checkpoint",
                "split": "test",
                "unfrozen_blocks": int(depth),
                "inner_fold": inner,
                "patch_index": test_idx,
                "biopsy_id": bio,
                "y_true": y.astype(int),
                "y_pred": pred,
                "prob": p,
                "logit_0": logits[:, 0],
                "logit_1": logits[:, 1],
                "checkpoint": str(ckpt_path),
                "threshold": THR,
                "selected_on": "inner_validation",
            }
        )
        dest = _pred_path(model_key, depth, inner)
        pred_df.to_csv(dest, index=False, compression="gzip")
        val_row = inner_val.get(inner) or {}
        fold_rows.append(
            {
                "model_key": model_key,
                "trainable_depth": int(depth),
                "inner_fold": inner,
                "checkpoint": str(ckpt_path),
                "n_trainable": int(val_row.get("n_trainable") or 0),
                "best_epoch": val_row.get("best_epoch"),
                "val_ba": val_row.get("ba"),
                "val_acc": val_row.get("acc"),
                "val_auroc": val_row.get("auroc"),
                "val_prolif_f1": val_row.get("prolif_f1"),
                "prediction_file": str(dest),
                **metrics,
            }
        )
        logger.info(
            "Test eval %s d=%s inner=%s acc=%.4f ba=%.4f rec+=%.4f (val BA=%s)",
            model_key,
            depth,
            inner,
            metrics["acc"],
            metrics["ba"],
            metrics["rec_1"],
            val_row.get("ba"),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if missing and not fold_rows:
        payload = {
            "model_key": model_key,
            "display": spec["display"],
            "trainable_depth": int(depth),
            "missing_checkpoints": missing,
            "protocol": "locked_test_eval",
            "test_used_for_selection": False,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        raise FileNotFoundError(
            f"No checkpoints for {model_key} depth {depth}: {missing}"
        )

    keys = (
        "acc", "ba", "prec_macro", "prec_0", "prec_1", "rec_0", "rec_1",
        "sens", "spec", "f1_0", "f1_1", "f1_macro", "f1_weighted",
        "auroc", "auprc", "mcc",
    )
    mean_m = {k: float(np.mean([r[k] for r in fold_rows])) for k in keys}
    std_m = {f"{k}_std": float(np.std([r[k] for r in fold_rows], ddof=1)) if len(fold_rows) > 1 else float("nan")
             for k in keys}
    payload = {
        "source_probe_schema_version": int(
            rec.get("result_schema_version", 1)
        ),
        "normalization_profile": rec.get(
            "normalization_profile", "unrecorded"
        ),
        "model_key": model_key,
        "display": spec["display"],
        "trainable_depth": int(depth),
        "n_blocks": n_blocks,
        "hp": hp,
        "inner_folds": fold_rows,
        "mean_metrics": mean_m,
        "std_metrics": std_m,
        "n_inner_evaluated": len(fold_rows),
        "missing_checkpoints": missing,
        "threshold": THR,
        "protocol": "locked_test_eval",
        "test_used_for_selection": False,
        "selection_note": (
            "Each inner*.pt was chosen by inner-fold validation BA during training. "
            "Locked 12-biopsy test is scored after the fact and is not used to pick "
            "the checkpoint, the depth, or any hyperparameter."
        ),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path
