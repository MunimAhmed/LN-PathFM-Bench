#!/bin/bash
#SBATCH -J resolution
#SBATCH --gres=gpu:1
#SBATCH -c 5
#SBATCH --mem=48G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/resolution/%x_%A_%a.log
# One input-resolution run. With a plan file (written by scripts/submit_resolution.py), array task k runs
# the job index on line k + 1; without one, the array index is the job index in resolution.run_res jobs().
# CUDA out-of-memory is handled inside the run (the encoder chunk is halved; results are unchanged).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh && require_gpu
export OMP_NUM_THREADS=2
I=$SLURM_ARRAY_TASK_ID
[[ $# -ge 1 ]] && I=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
echo "task $I host=$(hostname)"
exec "$PY" -u -m resolution.run_res job --index "$I"
