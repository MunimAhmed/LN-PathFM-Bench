#!/bin/bash
# Monte Carlo dropout (T = 20) on the selected-depth development-fold checkpoints, plus the sweep over
# T = 1, 2, 5, 10, 15, 20 from the same passes. No training, no selection on held-out data.
#
#   bash scripts/submit_mc_dropout.sh [--dry-run] [--index N]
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
from benchmark.eval_mc_dropout import mc_metrics_path, selected_transformer_jobs
pending = []
for i, (model, depth) in enumerate(selected_transformer_jobs()):
    path = mc_metrics_path(model, depth)
    if not path.exists() or not json.loads(path.read_text()).get("t_sweep"):
        pending.append(str(i))
print(",".join(pending))
PY
}

NAME=mc LOGDIR=logs/benchmark TIME=6:00:00 MEM=${EVAL_MEM:-48G} TASK="'$PY' -u -m benchmark mc --index"
submit_array
