#!/bin/bash
# Stage 4: Figures 1-7, Supplementary Figures S1-S25, Table 1 and Supplementary Tables S1-S8 from results/ into
# output/. CPU only.
#   bash scripts/build_figures_and_tables.sh
set -euo pipefail
. scripts/env.sh
export PYTHONPATH="$ROOT/analysis/figures:$PYTHONPATH"

for f in analysis/figures/fig*.py analysis/figures/supplementary/*.py analysis/tables/*.py; do
  case "$(basename "$f")" in common.py|labels.py) continue ;; esac   # shared helpers, not figures
  echo "== $f"
  "$PY" "$f"
done
