# Addendum 1 to BASELINE_PROTOCOL_2026-09-28 — written 2026-09-28, before any result of the items below

## A. Depth grid extended beyond 20 unfrozen blocks

The original grid (0, 2, …, 20) never reached full fine-tuning for 13 models with
24, 32 or 40 blocks. Rule, applied on **development folds only**:

1. If mean development BA at depth 20 is at least the maximum over all shallower
   depths ("still rising"), probe 22, 24, … in steps of 2, stopping at the first
   depth whose BA is below the best so far.
2. Every model additionally gets one probe at **full depth** (all blocks unfrozen).
3. Depth selection uses the prespecified rule over all probed depths.

At freeze time the rule gives: Virchow2 and H-Optimus-0 still rising at 20
(extend); UNI2-h, Phikon-v2, Prov-GigaPath, GPFM, Midnight, mSTAR, Hibou-L,
MAE ViT-L/16, MAE ViT-H/14, DINOv2 ViT-g/14 not rising (full depth only).
Supervised ViT-H (supplementary) also receives its full-depth point.
If a selected depth changes, its held-out evaluation and MC dropout are rerun at
the new depth.

## B. CNN validation folds grouped by biopsy

The native CNN recipe (and every five-fold run) formed its train/validation folds
with patch-level StratifiedKFold, so glomeruli from one biopsy appeared in both
training and validation folds, and early stopping / learning-rate scheduling used
leaked validation. The primary CNN rows are retrained with the same native recipe
and seed but **biopsy-grouped** folds (StratifiedGroupKFold on biopsy_id,
`training.fold_grouping: biopsy`). The held-out test split is unchanged. The
earlier patch-fold CNN results are kept and reported as a sensitivity analysis.
Figure 10 remains the historical five-fold recipe and is labelled as using
patch-level validation folds.

## C. Tiny models

Added so that very small models appear beside the others:

| Key | Checkpoint | Objective / data | Role |
|---|---|---|---|
| `vit_tiny_augreg` | `timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k` | supervised IN-21k → IN-1k | natural-image ViT, separately labelled tiny reference (no MAE ViT-Tiny exists) |
| `mobilenetv3_small_100` | `timm/mobilenetv3_small_100.lamb_in1k` | supervised IN-1k | ImageNet CNN (tiny) |

They are included regardless of their scores, through the same pipelines as their
families (ViT: depth sweep, held-out, MC, few-shot, five-fold; CNN: native recipe
with biopsy-grouped folds, and the shared-recipe full fine-tune in the supplement).

## D. Few-shot coverage

Hibou-L is added to the frozen few-shot protocol (it was never extracted).
