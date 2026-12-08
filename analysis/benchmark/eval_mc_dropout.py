"""Monte Carlo dropout on selected-depth inner checkpoints (held-out test).

Does not train. Does not use test metrics for selection. T=20 stochastic
forward passes with dropout enabled and batch-norm frozen.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core.protocol import models_by_key
from core.splits import load_index_table
from core.trainer import (
    build_model,
    collect_mc_logits,
    resolve_transforms,
)

from . import protocol as P
from .config_build import build_config
from .eval_locked_test import _metrics, test_metrics_path
from .paths import RUN_DIR, CHECKPOINT_ROOT, HDF5_PATH, ensure_dirs
from .splits import load_locked_splits

logger = logging.getLogger("benchmark")

MC_T = int(P.MC_T_SAVED)


def sweep_from_saved_logits(model_key: str, depth: int) -> list[dict] | None:
    """Rebuild the inference-pass sweep from saved (T, N, C) logits."""
    sweeps = []
    for inner in range(1, P.N_INNER_FOLDS + 1):
        path = _mc_logits_path(model_key, depth, inner)
        if not path.exists():
            continue
        blob = np.load(path)
        sweeps.append(t_sweep_from_logits(blob["y"], blob["logits"]))
    if not sweeps:
        return None
    return aggregate_t_sweep(sweeps)


def mc_metrics_path(model_key: str, depth: int) -> Path:
    return RUN_DIR / "metrics" / "mc_dropout" / f"{model_key}_d{depth}_mc.json"


def _mc_pred_path(model_key: str, depth: int, inner: int) -> Path:
    return (
        RUN_DIR
        / "predictions"
        / "mc_dropout"
        / f"{model_key}_d{depth}_inner{inner}.csv.gz"
    )


def _mc_logits_path(model_key: str, depth: int, inner: int) -> Path:
    return (
        RUN_DIR
        / "predictions"
        / "mc_dropout"
        / f"{model_key}_d{depth}_inner{inner}_logits.npz"
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)


def metrics_at_t(y: np.ndarray, mc_logits: np.ndarray, t: int) -> dict:
    """Score the first t stochastic passes (inference-time Monte Carlo)."""
    t = min(int(t), int(mc_logits.shape[0]))
    mc = mc_from_logits(mc_logits[:t])
    metrics = _metrics(y, mc["prob"], P.THRESHOLD_DEFAULT)
    return {
        "mc_passes": t,
        "mean_predictive_entropy": float(np.mean(mc["predictive_entropy"])),
        "mean_mutual_information": float(np.mean(mc["mutual_information"])),
        "mean_predictive_variance": float(np.mean(mc["predictive_variance"])),
        "mean_confidence": float(np.mean(mc["max_probability"])),
        **metrics,
    }


def t_sweep_from_logits(y: np.ndarray, mc_logits: np.ndarray) -> list[dict]:
    available = int(mc_logits.shape[0])
    wanted = [int(t) for t in P.MC_T_SWEEP if int(t) <= available]
    if available not in wanted:
        wanted.append(available)
    return [metrics_at_t(y, mc_logits, t) for t in wanted]


def aggregate_t_sweep(fold_sweeps: list[list[dict]]) -> list[dict]:
    """Mean ± s.d. across inner folds for each pass count."""
    by_t: dict[int, list[dict]] = {}
    for sweep in fold_sweeps:
        for row in sweep:
            by_t.setdefault(int(row["mc_passes"]), []).append(row)
    keys = (
        "acc", "ba", "f1_macro", "auroc", "auprc",
        "mean_predictive_entropy", "mean_mutual_information",
        "mean_predictive_variance", "mean_confidence",
    )
    out = []
    for t in sorted(by_t):
        rows = by_t[t]
        rec = {"mc_passes": t, "n_inner": len(rows)}
        for k in keys:
            vals = np.asarray([r[k] for r in rows], dtype=float)
            rec[k] = float(np.mean(vals))
            rec[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(rec)
    return out


def mc_from_logits(mc_logits: np.ndarray) -> dict:
    """mc_logits: (T, N, C)."""
    soft = _softmax(mc_logits)
    mean_soft = soft.mean(axis=0)
    pe = -(mean_soft * np.log(np.clip(mean_soft, 1e-12, 1.0))).sum(axis=1)
    ent_t = -(soft * np.log(np.clip(soft, 1e-12, 1.0))).sum(axis=2)
    aleatoric = ent_t.mean(axis=0)
    mi = pe - aleatoric
    return {
        "prob": mean_soft[:, 1],
        "max_probability": mean_soft.max(axis=1),
        "predictive_entropy": pe,
        "aleatoric_entropy": aleatoric,
        "mutual_information": mi,
        "predictive_variance": soft[:, :, 1].var(axis=0),
    }


def selected_transformer_jobs() -> list[tuple[str, int]]:
    """Completed transformer selections only. CNN depths are ignored until selected."""
    summary = RUN_DIR / "hpo_logs" / "depth_selection.json"
    if not summary.exists():
        raise RuntimeError(f"Missing depth selection: {summary}")
    rec = json.loads(summary.read_text())
    jobs = []
    seen = set()
    keys = P.transformer_probe_models()
    for key in keys:
        row = rec.get("selected", {}).get(key)
        if not row:
            continue
        jobs.append((key, int(row["selected_depth"])))
        seen.add(key)
    for key in keys:
        if key in seen:
            continue
        one = RUN_DIR / "hpo_logs" / key / "selected.json"
        if not one.exists():
            continue
        row = json.loads(one.read_text())
        jobs.append((key, int(row["selected_depth"])))
    return jobs


def run_mc_eval(model_key: str, depth: int, force: bool = False) -> Path:
    ensure_dirs()
    P.assert_allowed_depth(model_key, depth)
    spec = models_by_key()[model_key]
    out_path = mc_metrics_path(model_key, depth)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_dir = RUN_DIR / "predictions" / "mc_dropout"
    pred_dir.mkdir(parents=True, exist_ok=True)
    from .provenance import require_current
    from .depth_job import metrics_path
    training_record = json.loads(metrics_path(model_key, depth).read_text())
    require_current(model_key, training_record)
    evaluation_record = json.loads(test_metrics_path(model_key, depth).read_text())
    require_current(model_key, evaluation_record)
    if out_path.exists() and not force:
        existing = json.loads(out_path.read_text())
        from .provenance import current_result
        if existing.get("t_sweep") and current_result(model_key, existing):
            logger.info("Skip MC %s d%s: %s", model_key, depth, out_path)
            return out_path
        logger.info("Re-run MC %s d%s: missing inference-pass sweep", model_key, depth)

    probe = test_metrics_path(model_key, depth)
    if not probe.exists():
        raise RuntimeError(
            f"MC dropout needs a locked-test eval first: {probe}"
        )

    locked = load_locked_splits()
    df = load_index_table()
    df["biopsy_id"] = df["biopsy_id"].astype(str)
    test_idx = np.asarray(locked["test_indices"], dtype=np.int64)
    test_map = df.set_index("index")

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
    run_name = f"mc_{model_key}_d{depth}"
    cfg = build_config(spec, hp, run_name, epochs=1, patience=1, seed=P.HPO_SEED)
    _tr_tf, va_tf, processor, for_vision = resolve_transforms(spec, cfg)
    test_loader = create_dataloader_from_dataset(
        dataset, test_idx, cfg, "test", va_tf, processor, for_vision
    )
    ckpt_dir = CHECKPOINT_ROOT / spec["category"] / model_key / f"depth{depth}"
    use_amp = device.type == "cuda" and P.MIXED_PRECISION
    fold_rows = []
    missing = []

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
        y, mc_logits = collect_mc_logits(model, test_loader, device, MC_T, use_amp)
        np.savez_compressed(
            _mc_logits_path(model_key, depth, inner),
            y=np.asarray(y),
            logits=np.asarray(mc_logits),
        )
        sweep = t_sweep_from_logits(y, mc_logits)
        mc = mc_from_logits(mc_logits)
        p = mc["prob"]
        pred = (p >= P.THRESHOLD_DEFAULT).astype(int)
        bio = test_map.loc[test_idx, "biopsy_id"].astype(str).to_numpy()
        metrics = _metrics(y, p, P.THRESHOLD_DEFAULT)
        dest = _mc_pred_path(model_key, depth, inner)
        pd.DataFrame(
            {
                "model_key": model_key,
                "display": spec["display"],
                "unfrozen_blocks": int(depth),
                "inner_fold": inner,
                "patch_index": test_idx,
                "biopsy_id": bio,
                "y_true": y.astype(int),
                "y_pred": pred,
                "prob": p,
                "max_probability": mc["max_probability"],
                "predictive_entropy": mc["predictive_entropy"],
                "aleatoric_entropy": mc["aleatoric_entropy"],
                "mutual_information": mc["mutual_information"],
                "predictive_variance": mc["predictive_variance"],
                "mc_passes": MC_T,
                "checkpoint": str(ckpt_path),
            }
        ).to_csv(dest, index=False, compression="gzip")
        fold_rows.append(
            {
                "inner_fold": inner,
                "prediction_file": str(dest),
                "mean_predictive_entropy": float(np.mean(mc["predictive_entropy"])),
                "mean_mutual_information": float(np.mean(mc["mutual_information"])),
                "mean_predictive_variance": float(np.mean(mc["predictive_variance"])),
                "mean_confidence": float(np.mean(mc["max_probability"])),
                "t_sweep": sweep,
                **metrics,
            }
        )
        logger.info(
            "MC %s d=%s inner=%s T=%s BA=%.4f MI=%.4f",
            model_key, depth, inner, MC_T, metrics["ba"],
            fold_rows[-1]["mean_mutual_information"],
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not fold_rows:
        raise FileNotFoundError(f"No checkpoints for {model_key} d{depth}: {missing}")

    keys = (
        "acc", "ba", "f1_macro", "auroc", "auprc",
        "mean_predictive_entropy", "mean_mutual_information",
        "mean_predictive_variance", "mean_confidence",
    )
    payload = {
        "source_probe_schema_version": training_record.get("result_schema_version", 1),
        "normalization_profile": training_record.get("normalization_profile", "unrecorded"),
        "model_key": model_key,
        "display": spec["display"],
        "trainable_depth": int(depth),
        "mc_passes": MC_T,
        "t_sweep": aggregate_t_sweep([r["t_sweep"] for r in fold_rows]),
        "inner_folds": fold_rows,
        "mean_metrics": {k: float(np.mean([r[k] for r in fold_rows])) for k in keys},
        "n_inner_evaluated": len(fold_rows),
        "missing_checkpoints": missing,
        "test_used_for_selection": False,
        "note": (
            "Monte Carlo dropout with T stochastic passes. Dropout is enabled "
            "and batch-norm remains in eval mode. Depth was selected on "
            "inner validation only."
        ),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path
