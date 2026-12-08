#!/bin/bash
#SBATCH -J adaptation
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=28G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/adaptation/%x_%A_%a.log
# One adaptation task = line SLURM_ARRAY_TASK_ID + 1 of a manifest (fm method fold micro_batch [smoke]);
# normally submitted by scripts/submit_adaptation.py. On CUDA out-of-memory at micro-batch 32 the task
# reruns once at micro-batch 8 (effective batch unchanged).
#   sbatch --array=0-N scripts/adaptation_task.sh MANIFEST
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh && require_gpu
read -r FM METHOD FOLD MICRO SMOKE < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
EXTRA=""; [[ "${SMOKE:-}" == "smoke" ]] && EXTRA="--smoke"
echo "task $SLURM_ARRAY_TASK_ID: $FM $METHOD fold$FOLD micro=$MICRO $EXTRA host=$(hostname)"
RUN=("$PY" -u -m adaptation.run_adaptation --fm "$FM" --method "$METHOD" --fold "$FOLD" $EXTRA)
LOG=$(mktemp)
"${RUN[@]}" --micro-batch "$MICRO" 2>&1 | tee "$LOG"; rc=${PIPESTATUS[0]}
if [[ $rc -ne 0 && "$MICRO" -gt 8 ]] && grep -q "OutOfMemoryError" "$LOG"; then
  echo "OOM at micro-batch $MICRO -> rerunning at micro-batch 8"; rm -f "$LOG"
  exec "${RUN[@]}" --micro-batch 8
fi
rm -f "$LOG"; exit $rc
