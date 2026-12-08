#!/bin/bash
# Held-out re-evaluation of the five fold checkpoints of each biopsy-grouped CNN baseline
# (analysis/benchmark/evaluate_cnn.py, one GPU job per run, mc_iterations = 1).
# The manuscript CNN numbers come from the test results saved during training
# (metrics/<run>/*_fold<k>.json); this is a deterministic re-evaluation of the same checkpoints.
#
#   bash scripts/submit_cnn_evaluations.sh [--dry-run] [run ...]
#
# Training saves the same weights as <run>_fold<k>.pth and model_fold<k>.pt; the evaluator reads
# model_fold<k>.pt, so missing ones are linked from <run>_fold<k>.pth in runs/benchmark/cnn_eval_staging/<run>/.
# Runs whose five evaluation folders already exist are skipped.
#
# Set PYTHON to your environment's interpreter; partition/account come from SBATCH_* variables.
set -euo pipefail
shopt -s nullglob
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
RUNS_ROOT="${LNPFM_RUNS:-$ROOT/runs}"
DRY=0; [[ "${1:-}" == "--dry-run" ]] && { DRY=1; shift; }
mkdir -p logs/cnn_evaluation

CNN_RUNS=(
  default_config_efficientnet_b0_grouped default_config_efficientnet_b5_grouped
  default_config_resnet18_grouped default_config_resnet101_grouped
  default_config_resnet152_grouped default_config_densenet201_grouped
  default_config_mobilenetv3_small_100_grouped
)
if [[ $# -gt 0 ]]; then RUNS=("$@"); else RUNS=("${CNN_RUNS[@]}"); fi

eval_dir () {  # same naming rule as evaluate_cnn.py
  local r="$1"
  if [[ "$r" == default_config* ]]; then echo "$RUNS_ROOT/benchmark/cnn_evaluation/evaluation${r#default_config}"
  else echo "$RUNS_ROOT/benchmark/cnn_evaluation/evaluation_$r"; fi
}

n_skip=0
for run in "${RUNS[@]}"; do
  cfg="metrics/$run/config_snapshot.yaml"
  ck="checkpoints/$run"
  out="$(eval_dir "$run")"
  done_files=("$out"/fold_*/evaluation_results.json)
  if [[ ${#done_files[@]} -eq 5 ]]; then
    echo "done already: $out"; continue
  fi
  stage="$RUNS_ROOT/benchmark/cnn_eval_staging/$run"; found=0; links=()
  for k in 1 2 3 4 5; do
    if [[ -f "$ck/model_fold$k.pt" ]]; then links+=("$ck/model_fold$k.pt"); found=$((found + 1))
    elif [[ -f "$ck/${run}_fold$k.pth" ]]; then links+=("$ck/${run}_fold$k.pth"); found=$((found + 1))
    fi
  done
  if [[ ! -f "$cfg" || $found -ne 5 ]]; then
    echo "SKIP $run: config=$([[ -f $cfg ]] && echo ok || echo missing) checkpoints=$found/5" >&2
    n_skip=$((n_skip + 1)); continue
  fi
  if [[ $DRY -eq 0 ]]; then
    rm -rf "$stage"; mkdir -p "$stage"
    for k in 1 2 3 4 5; do ln -s "$(realpath "${links[$((k - 1))]}")" "$stage/model_fold$k.pt"; done
  fi
  wrap="cd '$ROOT' && '$PY' -u analysis/benchmark/evaluate_cnn.py --config '$cfg' --checkpoints '$stage' --mc_iterations 1 && n=\$(ls '$out'/fold_*/evaluation_results.json 2>/dev/null | wc -l) && echo \"fold results: \$n/5\" && test \"\$n\" -eq 5"
  cmd=(sbatch --parsable --job-name="ev_${run#default_config_}" --gres=gpu:1 --cpus-per-task=4 --mem=48G
       --time=08:00:00 --output="logs/cnn_evaluation/${run}_%j.log"
       --export=ALL,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,NO_ALBUMENTATIONS_UPDATE=1,OMP_NUM_THREADS=4,PYTHONPATH="$ROOT/src:$ROOT/analysis"
       --wrap="$wrap")
  if [[ $DRY -eq 1 ]]; then echo "DRY $run -> $out (checkpoints: ${links[*]##*/})"
  else echo "$run -> $out  job $("${cmd[@]}")"; fi
done
[[ $n_skip -eq 0 ]] || echo "$n_skip run(s) skipped (see SKIP lines)" >&2
