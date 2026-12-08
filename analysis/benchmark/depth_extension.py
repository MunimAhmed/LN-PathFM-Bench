"""Depth-extension rule for encoders deeper than 20 blocks (development folds only).

A model extended past 20 keeps adding depth+2 while its newest probed depth in the
base/extension sequence is at least the best development BA seen at shallower
depths; it stops at the first drop. The full-depth point is probed regardless.

    python -m benchmark.depth_extension          # report next depths
"""
from __future__ import annotations

import json

from core.protocol import models_by_key

from . import protocol as P
from .depth_job import metrics_path


def _ba(model: str, depth: int):
    path = metrics_path(model, depth)
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    return rec.get("mean_metrics", {}).get("ba")


def next_depths() -> dict:
    """model -> ("pending" | "stop at d" | "extend to d")."""
    out = {}
    specs = models_by_key()
    for model in P.transformer_probe_models():
        n_blocks = int(specs[model]["n_blocks"])
        if n_blocks <= 20:
            continue
        stepped = sorted(d for d in P.requested_depths_for(model) if d < n_blocks)
        scores = {d: _ba(model, d) for d in stepped}
        if any(v is None for v in scores.values()):
            out[model] = "pending"
            continue
        last = stepped[-1]
        best_before = max(scores[d] for d in stepped if d < last)
        if last <= 20 and scores[last] < best_before:
            out[model] = "not rising at 20: full depth only"
        elif scores[last] < best_before:
            out[model] = f"stop: d{last} ({scores[last]:.4f}) below best shallower ({best_before:.4f})"
        elif last + 2 < n_blocks:
            out[model] = f"extend to d{last + 2}: d{last} ({scores[last]:.4f}) >= best shallower ({best_before:.4f})"
        else:
            out[model] = "reached full depth"
    return out


if __name__ == "__main__":
    for model, status in next_depths().items():
        print(f"{model:22} {status}")
