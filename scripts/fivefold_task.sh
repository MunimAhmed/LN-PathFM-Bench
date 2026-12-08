#!/bin/bash
#SBATCH -J fivefold
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=28G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/fivefold/%x_%A_%a.log
# One five-fold model: benchmark.fivefold jobs()[SLURM_ARRAY_TASK_ID] (16 transformers x 5 folds).
#   mkdir -p logs/fivefold && sbatch --array=0-79 scripts/fivefold_task.sh
# The 40-block models start at micro-batch 8 (their selected depths needed it in the depth search);
# the others at 32, with one retry at 8 on CUDA out-of-memory. The effective batch is 128 either way.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh && require_gpu
I=$SLURM_ARRAY_TASK_ID
MODEL=$("$PY" -c "from benchmark.fivefold import jobs; print(jobs()[$I][0])" 2>/dev/null | tail -1)
case "$MODEL" in hoptimus|midnight|prov_gigapath|vit_giant_baseline) MICRO=8 ;; *) MICRO=32 ;; esac
echo "task $I: $MODEL micro=$MICRO host=$(hostname)"
LOG=$(mktemp)
"$PY" -u -m benchmark.fivefold job --index "$I" --micro-batch $MICRO 2>&1 | tee "$LOG"; rc=${PIPESTATUS[0]}
if [[ $rc -ne 0 && $MICRO -gt 8 ]] && grep -q OutOfMemoryError "$LOG"; then
  echo "OOM at micro-batch $MICRO -> rerunning at 8"; rm -f "$LOG"
  exec "$PY" -u -m benchmark.fivefold job --index "$I" --micro-batch 8
fi
rm -f "$LOG"; exit $rc
