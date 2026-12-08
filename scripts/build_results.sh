#!/bin/bash
# Stage 3: summary tables from the run outputs (runs/, metrics/) into results/. CPU only, about 7 minutes on 8 cores.
#   bash scripts/build_results.sh
# Each step reads only run outputs and the tables written by the steps before it. The stain tables and the
# per-biopsy cohort tables also need the image file (data/images_224_new.hdf5); without it they are skipped.
set -euo pipefail
. scripts/env.sh
export PYTHONPATH="$ROOT/analysis/figures:$PYTHONPATH"

step () { echo "== $*"; "$PY" -m "$@"; }

step benchmark.summarize        # benchmark/, calibration/, robustness/, cohort/, finetune_depth/, cost/parameters_vs_performance
step benchmark.curves           # benchmark/roc_curves, pr_curves
step ensembles.summarize        # ensembles/
step fewshot.summarize          # fewshot/
step adaptation.summarize       # adaptation/ (reads benchmark/encoder_overview)
step data_efficiency.summarize  # data_efficiency/ (reads adaptation/by_fm_and_strategy)
step resolution.summarize       # resolution/
step efficiency.analyze         # runs/efficiency/tables/ (reads benchmark/ and ensembles/)
step efficiency.summarize       # cost/
step stain.summarize            # stain/
echo "results in ${LNPFM_RESULTS:-results}/"
