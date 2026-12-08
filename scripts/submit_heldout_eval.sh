#!/bin/bash
# Score every depth-search checkpoint (3 development folds) once on the 12 held-out biopsies.
# No training; held-out scores are never used for selection.
#
#   bash scripts/submit_heldout_eval.sh [--dry-run] [--index N]
set -euo pipefail
cd "$(dirname "$0")/.." && source scripts/env.sh && source scripts/array_lib.sh
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --index) ONLY_INDEX="${2:?missing index}"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done

pending_csv () {
  "$PY" - <<'PY'
import json
from benchmark.depth_job import metrics_path
from benchmark.eval_locked_test import test_metrics_path
from benchmark.paths import CHECKPOINT_ROOT
from benchmark.protocol import all_probe_jobs
from core.protocol import models_by_key
pending = []
for i, (model, depth) in enumerate(all_probe_jobs()):
    if test_metrics_path(model, depth).exists():
        continue
    ckpt_dir = CHECKPOINT_ROOT / models_by_key()[model]["category"] / model / f"depth{depth}"
    has_ckpt = any((ckpt_dir / f"inner{k}.pt").exists() for k in (1, 2, 3))
    probe = metrics_path(model, depth)
    skipped = probe.exists() and bool(json.loads(probe.read_text()).get("skipped"))
    if has_ckpt or skipped:          # a skipped probe gets its skip record without a GPU run
        pending.append(str(i))
print(",".join(pending))
PY
}

NAME=heldout LOGDIR=logs/benchmark TIME=4:00:00 MEM=${EVAL_MEM:-48G} TASK="'$PY' -u -m benchmark eval-test --index"
submit_array
