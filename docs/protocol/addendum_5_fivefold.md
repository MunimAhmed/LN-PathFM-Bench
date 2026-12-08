# Addendum 5: five-fold runs at the selected depth (2026-09-30)

Written before any five-fold run.

## Purpose

This repeats the primary benchmark with 5 folds instead of 3, each model at its selected depth. The 3-fold results are unchanged; the five-fold results are reported alongside them.

## Models and depths

The 16 primary-benchmark transformers:

- the 11 pathology FMs;
- MAE ViT-B/16, ViT-L/16 and ViT-H/14;
- DINOv2 ViT-g/14;
- ViT-Ti/16.

Each model uses the depth selected on the 3 development folds under ADDENDUM_3 (maximum BA; depths within 0.005 count as ties and the shallowest wins). The depths were frozen before any five-fold run, in `runs/benchmark/configs/fivefold_depths.json`. The five-fold runs never re-select depth.

Not included:

- CNNs, which already have their own five-fold runs;
- the supplementary supervised ViT-B/H, which are waiting on a preprocessing rerun.

## Split

There are 5 biopsy-grouped, class-stratified folds of the 66 development biopsies. They are built with the same function and seed as the 3 inner folds (`_grouped_kfold`, seed 42) and saved in `configs/fold_splits_5fold.json`.

- Each fold has 52–53 training and 13–14 validation biopsies.
- Every development biopsy (and so every one of the 7,967 development glomeruli) is in the validation set exactly once.
- The 12 held-out biopsies are in no fold.

## Training and evaluation

- The recipe is the shared benchmark recipe, unchanged.
- Each fold's checkpoint is the epoch with the best validation BA on that fold.
- Each fold model is scored once on the 12 held-out biopsies (1,707 glomeruli).
- The held-out set is never used for selection.

Micro-batch 8 (with the same effective batch of 128) is used upfront for H-Optimus-0, Midnight, Prov-GigaPath and ViT-g, because their selected depths needed it in the depth probes. Every other model uses micro-batch 32, with one retry at 8 if it runs out of GPU memory. The micro-batch is recorded per run.

## Outputs

- `runs/benchmark/metrics/fivefold/` and `predictions/fivefold/`
- `analysis/results/evaluation_benchmark5fold_<model>_d<depth>/fold_1..5/`, laid out like the 3-fold folders
- Rows in `EVALUATION_INDEX.csv`
- Checkpoints in `checkpoints/benchmark/fivefold/`
- Job IDs in `configs/fivefold_JOB_IDS.csv`

## Reporting

- Report the mean ± SD over the 5 fold models, next to the 3-fold mean.
- The folds are not independent patients: all fold models are scored on the same 12 held-out biopsies.
- Five-fold models train on about 20% more biopsies than three-fold models, so small increases are expected and are not evidence of a different method.
