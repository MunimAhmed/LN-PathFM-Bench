#!/bin/bash
# Depth search: one job per (encoder, number of fine-tuned final blocks) in benchmark.protocol.all_probe_jobs(),
# trained on the 3 development folds. Only indices without a result are submitted.
#
#   bash scripts/submit_depth_search.sh [--dry-run] [--index N] [--cnn-only | --extra-fm-only] [--min-index N]
#
# Index order is fixed: transformer grid first, then the CNN anchors (full fine-tuning only), then Hibou-L.
# Jobs that run out of memory at micro-batch 32 are rerun with scripts/probe_with_oom_fallback.sh.
set -euo pipefail
cd "$(dirname "$0")/.." && source scripts/env.sh && source scripts/array_lib.sh
CNN_ONLY=0; EXTRA_FM_ONLY=0; MIN_INDEX=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cnn-only) CNN_ONLY=1; shift ;;
    --extra-fm-only) EXTRA_FM_ONLY=1; shift ;;
    --min-index) MIN_INDEX="${2:?missing value}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --index) ONLY_INDEX="${2:?missing index}"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done

pending_csv () {
  CNN_ONLY=$CNN_ONLY EXTRA_FM_ONLY=$EXTRA_FM_ONLY MIN_INDEX=$MIN_INDEX "$PY" - <<'PY'
import os
from benchmark.depth_job import metrics_path
from benchmark.protocol import CNN_PROBE_MODELS, EXTRA_FM_PROBE_MODELS, all_probe_jobs
cnn_only, extra_only = os.environ["CNN_ONLY"] == "1", os.environ["EXTRA_FM_ONLY"] == "1"
pending = [str(i) for i, (m, d) in enumerate(all_probe_jobs())
           if i >= int(os.environ["MIN_INDEX"]) and not (cnn_only and m not in CNN_PROBE_MODELS)
           and not (extra_only and m not in EXTRA_FM_PROBE_MODELS) and not metrics_path(m, d).exists()]
print(",".join(pending))
PY
}

NAME=depth LOGDIR=logs/benchmark TIME=12:00:00 MEM=48G TASK="'$PY' -u -m benchmark job --index"
submit_array
