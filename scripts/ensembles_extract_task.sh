#!/bin/bash
#SBATCH -J ensembles_extract
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/ensembles/%x_%A_%a.log
# Cache the predictions of five-fold checkpoint TASK (11 FMs x 5 folds; fm = TASK // 5, fold = TASK % 5 + 1):
#   mkdir -p logs/ensembles && sbatch --array=0-54 scripts/ensembles_extract_task.sh
# then, on CPU:  python -m ensembles.build_pool
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh && require_gpu
exec "$PY" -u -m ensembles.extract_predictions --task "$SLURM_ARRAY_TASK_ID" --limit "${LIMIT:-0}"
