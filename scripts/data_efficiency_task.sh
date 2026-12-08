#!/bin/bash
#SBATCH -J data_efficiency
#SBATCH --gres=gpu:1
#SBATCH -c 3
#SBATCH --mem=18G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH -o logs/data_efficiency/%x_%A_%a.log
# One data-efficiency task: data_efficiency.run_de jobs()[SLURM_ARRAY_TASK_ID]; normally submitted by
# scripts/submit_data_efficiency.py. Micro-batch from run_de.default_micro (8 for the 40-block models where
# needed), with one retry at 8 on CUDA out-of-memory (effective batch 128 unchanged).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh && require_gpu
I=$SLURM_ARRAY_TASK_ID
MICRO=$("$PY" -c "from data_efficiency.run_de import jobs, default_micro; j = jobs()[$I]; print(default_micro(j[0], j[1]))" 2>/dev/null | tail -1)
echo "task $I micro=$MICRO host=$(hostname)"
LOG=$(mktemp)
"$PY" -u -m data_efficiency.run_de job --index "$I" --micro-batch "$MICRO" 2>&1 | tee "$LOG"; rc=${PIPESTATUS[0]}
if [[ $rc -ne 0 && "$MICRO" -gt 8 ]] && grep -q OutOfMemoryError "$LOG"; then
  echo "OOM -> rerunning at micro-batch 8"; rm -f "$LOG"
  exec "$PY" -u -m data_efficiency.run_de job --index "$I" --micro-batch 8
fi
rm -f "$LOG"; exit $rc
