# Submit one GPU job array over the task indices that still have no result.
# Sourced by the submit_*.sh scripts after env.sh. They set:
#   NAME       job name and log prefix          LOGDIR   log folder
#   TIME, MEM  per-task resources               TASK     command run with the index appended
#   pending_csv()  prints the comma-separated pending indices
# The callers parse --dry-run (print the sbatch command) and --index N (one task only).

DRY_RUN=0; ONLY_INDEX=""

submit_array () {
  mkdir -p "$LOGDIR"
  local indices="$ONLY_INDEX"
  if [[ -z "$indices" ]]; then
    indices="$(pending_csv)"
    if [[ -z "$indices" ]]; then echo "nothing pending"; return 0; fi
  fi
  echo "pending indices: $indices"
  local cmd=(sbatch --job-name="$NAME" --array="$indices" --output="$LOGDIR/${NAME}_%A_%a.log"
             --gres=gpu:1 --cpus-per-task=4 --mem="$MEM" --time="$TIME" --export=ALL
             --wrap="cd '$ROOT' && . scripts/env.sh && require_gpu && $TASK \$SLURM_ARRAY_TASK_ID")
  if [[ "$DRY_RUN" -eq 1 ]]; then printf 'DRY: '; printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
}
