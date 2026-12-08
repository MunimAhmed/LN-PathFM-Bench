#!/bin/bash
# Run one depth-search job (all_probe_jobs()[INDEX]) at micro-batch 32; only if it fails with CUDA
# out-of-memory, rerun it at micro-batch 8 x 16 accumulation (effective batch 128; protocol addendum 2, B).
#   bash scripts/probe_with_oom_fallback.sh INDEX        (inside a GPU allocation)
set -uo pipefail
cd "$(dirname "$0")/.." && . scripts/env.sh && require_gpu
IDX="$1"
LOG="$(mktemp)"
"$PY" -u -m benchmark job --index "$IDX" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
if [[ $rc -eq 0 ]]; then rm -f "$LOG"; exit 0; fi
if grep -q "OutOfMemoryError" "$LOG"; then
  read -r MODEL DEPTH < <("$PY" -c "from benchmark.protocol import all_probe_jobs; m, d = all_probe_jobs()[$IDX]; print(m, d)" 2>/dev/null | tail -1)
  echo "OOM at micro-batch 32 -> rerunning $MODEL d$DEPTH at micro-batch 8"
  rm -f "$LOG"
  exec "$PY" -u -m benchmark.lowmem_depth --model "$MODEL" --depth "$DEPTH"
fi
rm -f "$LOG"
exit "$rc"
