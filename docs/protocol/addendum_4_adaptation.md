# Addendum 4: adaptation-method benchmark (2026-09-29)

This addendum was written before any production run. It covers the 11 pathology FMs only: no CNNs and no natural-image ViTs.

## Scope

The benchmark compares six adaptation methods for each of the 11 pathology FMs:

1. Linear probing (frozen encoder, MLP head)
2. Partial fine-tuning, at the depth N chosen by ADDENDUM_3 (maximum development BA; depths within 0.005 count as ties and the shallowest wins)
3. Full fine-tuning
4. LayerNorm-only tuning
5. LoRA
6. DoRA

All six are rerun here through one instrumented runner (`analysis/adaptation/run_adaptation.py`). This way per-epoch histories, timing, peak memory and trainable counts are recorded the same way for every method.

## Data and protocol

This is the same split as every other experiment:

- Every method uses one train/validation split: development fold 1 of the 66 development biopsies (44 train / 22 validation biopsies; `fold_splits.json`, seed 42). This is the same fold-1 split used by every depth probe and benchmark run. No other folds are trained (study-team decision, 2026-09-29).
- Each model is scored once on the 12 held-out biopsies (1,707 glomeruli).
- The held-out biopsies are never used for configuration, tuning, early stopping or checkpoint selection.
- The checkpoint is the epoch with the best validation BA.
- There are no repeats: one model per FM and method. Uncertainty comes only from the cluster bootstrap over the 12 held-out biopsies. The paper's main table averages 3 fold models, so its numbers are not identical to these single-split values.
- Splits are grouped by biopsy.

## Configurations

The configurations are in `analysis/adaptation/configs/methods.yaml`, with sources in `CITATIONS.md`. They were fixed a priori from the literature, are identical across FMs, and were not tuned. Every method gets the same search budget: zero.

- **Head, loss, augmentation, batch, schedule:** shared recipe. The MLP head is trained in every method at LR 1e-3.
- **LoRA:** r=16, α=16, dropout 0.1, applied to q, k, v, the attention output projection and both MLP linears in every block. LR 1e-4, weight decay 1e-4 (Ammeling et al. 2025, on these FMs). Fused timm `qkv` layers get a separate low-rank pair per q/k/v slice.
- **DoRA:** the LoRA settings plus row-wise magnitude vectors initialised to ||W0||, with the norm detached (Liu et al. 2024). The row norm is floored at 1e-6 because CONCH has 247 all-zero `mlp.fc1` rows; nonzero rows are unaffected.
- **LayerNorm-only:** weight and bias of every LayerNorm on the image path, trained at LR 1e-3 with weight decay 0 (Basu et al. 2024; Mai et al. 2024). For CONCH this means the trunk norms, the final norm and the contrastive attention-pool norms used by `encode_image`. The text-tower and caption norms are excluded.
- **Partial and full fine-tuning:** shared recipe (encoder LR 3e-5, layer-wise decay 0.85). A selected depth of 0 or n_blocks is not rerun; it is reported as equal to the linear-probing or full-FT run.

## Memory

The data-loader micro-batch is 32. On CUDA OOM, the run is repeated once at micro-batch 8, with accumulation raised so the effective batch stays 128.

Full FT of the three 40-block FMs starts directly at micro-batch 8, because of the known OOM (ADDENDUM_2 §B). For those runs, peak memory is not comparable with the others, and the efficiency plot marks them as such.

Gradient checkpointing is off for every method.

## Verification before production

**CPU smoke test** (1 epoch on 96/48/48 images) for GloPath, Phikon-v2, Hibou-L and CONCH. It checks that:

- trainable-parameter families match each method's contract;
- trainable counts match the analytic values;
- every trainable tensor receives a finite, nonzero gradient (LoRA A is zero at init);
- frozen tensors receive no gradient;
- encoder-side tensors change after training;
- a fresh model plus the saved tensors reproduces the development logits.

**GPU smoke test** on all 11 FMs before the production arrays. The adapter layers are also unit-tested against HF peft 0.13.2 (`test_peft_layers.py`): LoRA diff 0, DoRA diff 2.4e-7.

## Analysis

- **Primary display:** held-out BA. Macro-F1 and AUROC are supplementary.
- **Paired differences:** each new method minus linear probing and minus full FT. The 95% CI comes from a cluster bootstrap over the 12 held-out biopsies (2,000 resamples).
- **Convergence curves:** validation split only; no held-out curves.
- **Class-specific sensitivity:** shown for each glomerulus class.
- **Comparisons with earlier results:** there are none. Earlier results used the same split but a different runner, so they are not mixed into these figures.

## Revision, 2026-09-30 (study-team decision, before any production run)

This revision supersedes the "Data and protocol" section above where they conflict.

**Methods.** The benchmark trains 4 new methods per FM: LayerNorm-only, **BitFit** (added), LoRA and DoRA. That's 11 FMs × 4 = 44 runs. There are no ViTs, no CNNs and no 5-fold runs.

**Fold.** Each FM uses one *best fold*, recorded in `analysis/adaptation/configs/best_fold.json`. It is the inner development fold with the highest validation BA for the model at its selected depth; ties go to the lower fold number. This uses development data only. The best fold is fold 2 for 9 FMs, fold 3 for H-Optimus-0 and fold 1 for mSTAR. All methods for an FM use this same fold, so comparisons are paired: every method sees the same 44 training and 22 validation biopsies.

**Baselines.** The baselines are not rerun. They come from the existing 3-fold depth-probe checkpoints of the best fold, scored on the 12 held-out biopsies:

| Baseline | Depth |
|---|---|
| Linear probing | 0 unfrozen blocks |
| Partial FT | the selected depth |
| Full FT | all blocks |

Those runs recorded neither GPU memory, training time nor per-epoch loss. In the figures, the baselines therefore appear in the performance, paired-difference, class-sensitivity and trainable-parameter panels only.

**Caveat.** Selecting a fold by validation BA favours a fold whose validation biopsies are easier. Because every method shares the fold, this affects absolute values but not the paired comparisons. Held-out values are not comparable with the 3-fold means in Table 3.

**BitFit settings.** BitFit trains every bias term on the vision path: all `nn.Linear` biases and LayerNorm biases. CONCH text and caption parameters are excluded. Training uses LR 1e-3 with weight decay 0 (Ben Zaken et al., ACL 2022), and the other settings are the shared recipe.

## Revision 2, 2026-10-01: uniform setup — PLANNED, NOT EXECUTED

**Status:** submitted as job 355485 and stopped after about 4 minutes, before any run finished (time constraints). The reported results remain those of the 2026-09-30 design: the 44 runs in `runs/adaptation/runs/`, with the disclosed asymmetries listed in `runs/adaptation/audit/FAIRNESS_AUDIT_2026-10-01.md`. The plan is kept below for reference.

The 2026-09-30 pilot mixed micro-batch sizes (8 or 32) between methods. It reused baseline checkpoints trained by different code, with no memory, time or loss records. And it let LayerNorm-only and BitFit train a few parameters outside the transformer blocks. The pilot is archived in `runs/adaptation/pilot_mixed_microbatch_2026-09-30/`. All 7 methods are now rerun under one identical setup.

- **Methods and models.** Linear probing, partial FT (validation-selected depth), full FT, LayerNorm-only, BitFit, LoRA and DoRA, on the 11 pathology FMs. That is 77 runs on each FM's best cross-validation fold (`configs/best_fold.json`, unchanged). Each model is scored once on the 12-biopsy held-out test set.
- **Runner.** Every run uses the same instrumented runner (`run_adaptation.py`), with the same recipe, seed, epochs, early stopping, checkpoint rule and evaluation code.
- **Micro-batch.** Every run uses micro-batch 8 × 16 accumulation (effective batch 128) and no gradient checkpointing. This is the largest micro-batch at which every method fits on a V100 32 GB, so peak memory and time are directly comparable across methods.
- **Trainable scope.** For every method: parameters inside the transformer blocks, plus the head. The runner enforces this with a hard check. LayerNorm-only therefore trains exactly the block LayerNorms that full FT trains, and BitFit trains the block biases.
- **Hyperparameters.** The PEFT hyperparameters are unchanged: fixed from the literature, with no tuning. Partial FT's depth comes from the earlier validation-only depth search, done with that search's own micro-batch settings. This asymmetry in tuning is disclosed.
