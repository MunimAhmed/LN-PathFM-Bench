#!/bin/bash
#SBATCH -J resolution_readout
#SBATCH --gres=gpu:1
#SBATCH -c 5
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/resolution/%x_%A_%a.log
# Arm R3: frozen final-layer tokens (class token, mean patch token) for resolution.readout jobs()[TASK].
#   sbatch --array=0-14 scripts/resolution_readout_task.sh     (r224, r384, r512; 15-19 are the 1024-px inputs, not run)
# then, on CPU:  python -m resolution.readout classify
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh && require_gpu
export OMP_NUM_THREADS=2
exec "$PY" -u -m resolution.readout extract --index "$SLURM_ARRAY_TASK_ID"
