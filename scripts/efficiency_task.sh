#!/bin/bash
#SBATCH -J efficiency
#SBATCH -t 06:00:00
#SBATCH -o logs/efficiency/%x_%j.log
# Computational-efficiency measurements: efficiency_task.sh gpu|cpu [--smoke] [--models ...]
# gpu: one GPU, every model in turn on the same device; cpu: a CPU-only node, 8 threads.
# The header has no GPU on purpose; request it for the gpu run only:
#   sbatch --gres=gpu:1 -c 6 --mem=80G scripts/efficiency_task.sh gpu
#   sbatch -c 8 --mem=48G scripts/efficiency_task.sh cpu
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh
if [[ "$1" == "cpu" ]]; then export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8; fi
echo "host=$(hostname) job=${SLURM_JOB_ID:-} args=$*"; nvidia-smi 2>/dev/null | head -15; lscpu | grep "Model name"
exec "$PY" -u -m efficiency.run_eff "$@"
