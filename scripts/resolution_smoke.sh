#!/bin/bash
#SBATCH -J resolution_smoke
#SBATCH --gres=gpu:1
#SBATCH -c 5
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o logs/resolution/%x_%A_%a.log
# Pre-flight checks of the resolution runner (resolution.smoke) for one model per array task:
#   sbatch --array=0-16 scripts/resolution_smoke.sh
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh && require_gpu
MODELS=(virchow2 hoptimus uni2 conch glopath vit_huge_mae vit_base_mae efficientnet_b5 midnight gpfm mstar phikon
        prov_gigapath hibou vit_large_baseline vit_giant_baseline vit_tiny_augreg)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
echo "smoke $M host=$(hostname)"
exec "$PY" -u -m resolution.smoke --model "$M"
