#!/bin/bash
#SBATCH -J resolution_prepare
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/resolution/%x_%j.log
# Build one data variant of the input-resolution study (CPU only):
#   sbatch scripts/resolution_prepare.sh <r224b|r384|r512|up512>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh
export OMP_NUM_THREADS=2
exec "$PY" -u -m resolution.prepare_data --only "$1"
