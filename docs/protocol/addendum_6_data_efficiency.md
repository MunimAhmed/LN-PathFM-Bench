# Addendum 6 (2026-10-05): data-efficiency experiment

Status: locked before any data-efficiency result was produced. Subsets: `runs/data_efficiency/configs/subsets_5fold.json`. Runner: `analysis/data_efficiency/run_de.py`.

## Question

How much labelled training data does each model need to reach its full-data performance? Does the answer differ between pathology FMs and ImageNet models of the same size, and between training methods?

## Design

- **Recipe.** The main benchmark recipe, unchanged: the identical hyperparameter settings (AdamW; encoder LR 3e-5 with layer-wise decay 0.85; head LR 1e-3; weight decay 1e-4; CE + reverse CE; effective batch 128; ≤30 epochs; early stopping on validation BA, patience 8; cosine schedule, 5% warm-up; seed 42).
- **Folds.** The five biopsy-grouped folds of Addendum 5 (`configs/fold_splits_5fold.json`; 52–53 training and 13–14 validation biopsies per fold).
- **What is reduced.** Only the training biopsies of each fold. The fold's validation biopsies (early stopping and checkpoint choice) and the 12 locked held-out test biopsies are unchanged.
- **Fractions.** 10%, 25%, 50% and 75% of the training biopsies (5, 13, 26 and 39–40 biopsies). The 100% point is the full fold.
- **Sampling.**
  - by biopsy, never by glomerulus;
  - stratified: biopsies with and without proliferative glomeruli are kept in proportion, with at least one biopsy with proliferative glomeruli;
  - nested within a draw (10% ⊂ 25% ⊂ 50% ⊂ 75%);
  - draws: 2 at 10% and 25%, 1 at 50% and 75% (seed 20261005, per fold and draw).
- **Depth.** Each model's locked selected depth (`configs/fivefold_depths.json`, Addendum 3 rule). It is not re-selected per fraction.

## Models and regimes

| Regime | Models | Fractions | Runs |
|---|---|---|---|
| Partial fine-tuning at the selected depth | 11 FMs + ViT-B/16, ViT-L/16, ViT-H/14 MAE + DINOv2 ViT-g/14 (15) | 10–75%; 100% = existing Addendum 5 runs | 450 |
| Frozen encoder, head trained (depth 0) | Virchow2, H-Optimus-0, UNI2-h, CONCH, GloPath | 10–100% | 175 |
| LoRA (r = 16, α = 16, dropout 0.1; q, k, v, out, MLP; LR 1e-4) | same 5 FMs | 10–100% | 175 |

Total: 800 runs.

**Excluded, with the reason:**
- ImageNet CNNs: their native recipe runs in a separate pipeline with its own folds, so they cannot use these subsets under the main recipe.
- ViT-Ti: a small reference that adds no conclusion here.

## Outputs

- Per run: `data_efficiency/runs/<regime>/<model>/fold<k>_p<fraction>_d<draw>.json`, with test metrics, validation metrics, training biopsies and history.
- Held-out predictions: `data_efficiency/predictions/...csv.gz`.
- No checkpoints are saved.

## Pre-specified analyses

1. **Learning curves:** held-out BA against the training fraction (log axis); mean over folds and draws, with spread.
2. **Data needed:** per model, the smallest fraction whose mean BA is at least 95% of its own 100% BA, and the area under the learning curve.
3. **Ranking stability:** model ranking at each fraction compared with 100% (Spearman ρ).
4. **FM vs same-size reference:** at each fraction (paired by fold and draw).
5. **Regime × data:** frozen vs LoRA vs partial for the 5 FMs at each fraction.
6. **Proliferative recall** against the fraction.
7. **Exploratory:** pretraining scale (pretraining atlas) against data efficiency across the 11 FMs (Spearman, n = 11).

The held-out test set is used only for reporting; no choice depends on it.

---

## Revision 1 (2026-10-05, same day, before any result was analysed): single best fold, five methods

The five-fold design above was **superseded before it ran**, because only one to two days of GPU time were available. One pilot run of the old design (ViT-B, 10%, five-fold fold 1) finished. It was used only as a code check and is archived in `data_efficiency/_superseded_5fold_design/`.

**Revised design (the one that runs):**

- **Fold.** Each model uses its **best development fold**, as in the adaptation benchmark: of the 3 biopsy-grouped development folds, the one with the highest validation BA at the selected depth, ties to the lower fold.
  - FMs: from `analysis/adaptation/configs/best_fold.json`.
  - ImageNet ViTs, by the same rule: ViT-B fold 2, ViT-L fold 1, ViT-H fold 2, DINOv2 ViT-g fold 2.
- **Data.** Only that fold's 44 training biopsies are subsampled; its 22 validation biopsies and the 12 test biopsies are unchanged.
- **Fractions and draws.**

  | Fraction | Biopsies | Draws |
  |---|---|---|
  | 10% | 4 | 2 |
  | 25% | 11 | 1 |
  | 50% | 22 | 1 |
  | 75% | 33 | 1 |

  Subsets are by biopsy, class-stratified and nested within a draw (seed 20261005). They are in `configs/subsets_bestfold.json`.
- **Methods.** Built exactly as in the adaptation benchmark (`analysis/adaptation/configs/methods.yaml`):
  - all 11 FMs: linear probing (frozen), partial fine-tuning at the selected depth, full fine-tuning, LoRA and DoRA;
  - the 4 ImageNet ViTs: partial fine-tuning only.
- **100% points.** The existing best-fold runs: the adaptation benchmark for LoRA and DoRA, and the depth-probe checkpoints for frozen, partial and full.
- **Runs.** 295 in total: 11 FMs × 5 methods × 5 subsets, plus 4 ViTs × 5 subsets.
- **Disclosures.**
  - The best fold favours an easier validation split, as in the adaptation benchmark.
  - Uncertainty is from the biopsy-level bootstrap on the test set and the two draws at 10%. There are no fold repeats.
  - Training uses the fixed-epoch recipe (up to 30 epochs, patience 8), so smaller subsets receive fewer optimiser steps. This is the main recipe, applied unchanged.
- **Analyses.** As pre-specified above, with "folds and draws" read as draws, and regime × data covering all 5 methods.
