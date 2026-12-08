"""Select last-N from completed inner probes. Test set is not read."""

from __future__ import annotations

import json
from typing import Dict, List

import pandas as pd

from . import protocol as P
from .depth_job import metrics_path
from .paths import RUN_DIR, ensure_dirs


def _load_probe(model_key: str, depth: int) -> dict | None:
    path = metrics_path(model_key, depth)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def select_model(model_key: str, rows: List[dict]) -> dict:
    if not rows:
        raise RuntimeError(f"No completed depths for {model_key}")
    if P.is_cnn(model_key):
        full = P.cnn_full_depth(model_key)
        match = [r for r in rows if int(r["trainable_depth"]) == full]
        if not match:
            raise RuntimeError(
                f"{model_key}: full fine-tune probe last-{full} is missing"
            )
        winner = match[0]
        return {
            "model_key": model_key,
            "display": winner["display"],
            "selected_depth": full,
            "hp": winner["hp"],
            "mean_inner_metrics": winner["mean_metrics"],
            "ba_std": winner["ba_std"],
            "n_trainable": winner["n_trainable"],
            "candidates": [
                {
                    "depth": full,
                    "mean_ba": winner["mean_metrics"]["ba"],
                    "mean_aurc": winner["mean_metrics"]["aurc"],
                    "mean_nll": winner["mean_metrics"]["nll"],
                    "ba_std": winner["ba_std"],
                    "kept_in_tolerance": True,
                }
            ],
            "selection_rule": (
                f"Prespecified full fine-tune: unfreeze all {full} CNN blocks."
            ),
            "selection_reason": P.CNN_SELECTION_REASON,
            "protocol": "full_finetune_cnn",
        }
    best_ba = max(r["mean_metrics"]["ba"] for r in rows)
    if getattr(P, "SELECTION_RULE", "") == "max_ba_shallowest_tie":
        tol = P.BA_TIE
        kept = [r for r in rows if r["mean_metrics"]["ba"] >= best_ba - tol]
        kept.sort(key=lambda r: int(r["trainable_depth"]))
        rule_text = (f"Best inner BA={best_ba:.4f}; depths with BA>={best_ba - tol:.4f} are ties; "
                     "shallowest tie selected.")
    else:  # original rule, kept for sensitivity analyses
        tol = P.BA_TOL
        kept = [r for r in rows if r["mean_metrics"]["ba"] >= best_ba - tol]
        kept.sort(key=lambda r: (r["mean_metrics"]["aurc"], r["ba_std"],
                                 int(r["trainable_depth"]), int(r["n_trainable"])))
        rule_text = (f"Best inner BA={best_ba:.4f}; keep depths with BA>={best_ba - tol:.4f}; "
                     "among those minimize AURC, then fold SD, then shallower last-N.")
    winner = kept[0]
    return {
        "model_key": model_key,
        "display": winner["display"],
        "selected_depth": int(winner["trainable_depth"]),
        "hp": winner["hp"],
        "mean_inner_metrics": winner["mean_metrics"],
        "ba_std": winner["ba_std"],
        "n_trainable": winner["n_trainable"],
        "candidates": [
            {
                "depth": int(r["trainable_depth"]),
                "mean_ba": r["mean_metrics"]["ba"],
                "mean_aurc": r["mean_metrics"]["aurc"],
                "mean_nll": r["mean_metrics"]["nll"],
                "ba_std": r["ba_std"],
                "kept_in_tolerance": r["mean_metrics"]["ba"] >= best_ba - tol,
            }
            for r in sorted(rows, key=lambda x: int(x["trainable_depth"]))
        ],
        "selection_rule": rule_text,
        "selection_reason": P.SELECTION_REASON,
        "protocol": "locked_holdout_total_ce",
    }


def run_select() -> Dict[str, dict]:
    ensure_dirs()
    selected = {}
    table_rows = []
    pending = []
    for model in P.selection_models():
        rows = []
        expected_depths = P.requested_depths_for(model)
        for d in expected_depths:
            rec = _load_probe(model, d)
            if rec is None:
                pending.append(f"{model}:d{d}")
                continue
            schema_guarded = model in P.MIN_PROBE_SCHEMA_BY_MODEL
            required_schema = int(P.MIN_PROBE_SCHEMA_BY_MODEL.get(model, 1))
            result_schema = int(rec.get("result_schema_version", 1))
            expected_profile = P.NORMALIZATION_PROFILE_BY_MODEL.get(model)
            if schema_guarded and (
                result_schema < required_schema
                or rec.get("normalization_profile") != expected_profile
            ):
                pending.append(f"{model}:d{d}:preprocessing_rerun")
                continue
            if rec.get("skipped") or "mean_metrics" not in rec:
                pending.append(f"{model}:d{d}:incomplete")
                continue
            rows.append(rec)
            table_rows.append(
                {
                    "model_key": model,
                    "depth": d,
                    "mean_ba": rec["mean_metrics"]["ba"],
                    "mean_aurc": rec["mean_metrics"]["aurc"],
                    "mean_nll": rec["mean_metrics"]["nll"],
                    "ba_std": rec["ba_std"],
                    "n_trainable": rec["n_trainable"],
                }
            )
        if len(rows) == len(expected_depths):
            selected[model] = select_model(model, rows)
            out = RUN_DIR / "hpo_logs" / model / "selected.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(selected[model], indent=2))

    tab = RUN_DIR / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    if table_rows:
        pd.DataFrame(table_rows).to_csv(tab / "depth_probe_inner.csv", index=False)
    summary_path = RUN_DIR / "hpo_logs" / "depth_selection.json"
    summary = {
        "selected": selected,
        "pending": pending,
        "n_complete": len(table_rows),
        "n_expected": sum(len(P.requested_depths_for(model)) for model in P.selection_models()),
        "candidate_depths": list(P.REQUESTED_DEPTHS),
        "cnn_probe_models": list(P.CNN_PROBE_MODELS),
        "cnn_protocol": "full_finetune",
        "test_used_for_selection": False,
        "required_result_schema": P.PROBE_RESULT_SCHEMA_VERSION,
    }
    (RUN_DIR / "hpo_logs" / "depth_selection.json").write_text(json.dumps(summary, indent=2))
    return summary
