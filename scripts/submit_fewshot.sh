#!/bin/bash
# Frozen-encoder few-shot study: one job per encoder (fewshot.protocol.JOBS). Each job extracts the
# embeddings once and runs every k-shot draw on them.
#
#   bash scripts/submit_fewshot.sh [--dry-run] [--index N]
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
from fewshot.paths import metrics_path
from fewshot.protocol import JOBS
print(",".join(str(i) for i, m in enumerate(JOBS) if not metrics_path(m).exists()))
PY
}

NAME=fewshot LOGDIR=logs/fewshot TIME=04:00:00 MEM=48G TASK="'$PY' -u -m fewshot job --index"
submit_array
