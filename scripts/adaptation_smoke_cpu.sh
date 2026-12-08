#!/bin/bash
#SBATCH -J adaptation_smoke
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o logs/adaptation/smoke_cpu_%j.log
# CPU-only check of the adaptation runner: 1 epoch on 96/48/48 images per (FM, method).
#   sbatch scripts/adaptation_smoke_cpu.sh            (FMS="..." METHODS="..." to narrow it)
cd "${SLURM_SUBMIT_DIR:-.}" && . scripts/env.sh
export OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
fail=0
for fm in ${FMS:-glopath phikon hibou conch}; do
  for m in ${METHODS:-frozen partial full layernorm lora dora}; do
    echo "=== $fm $m"
    "$PY" -u -m adaptation.run_adaptation --fm "$fm" --method "$m" --fold 1 --smoke || { echo "FAIL $fm $m"; fail=1; }
  done
done
exit $fail
