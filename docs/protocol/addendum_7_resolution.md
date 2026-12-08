# Addendum 7 (2026-10-13): input-resolution study

Status: locked before any resolution result was produced. Runner: `analysis/resolution/` (`run_res.py`; data preparation in `prepare_data.py`). Outputs: `runs/resolution/`.

## Question

Every benchmark result so far uses 224 × 224 crops. This study asks four things:
- Do the models classify glomeruli better when the same field of view is given at more pixels (384, 512, 1024)?
- Does any gain come from fine-tuning, or is it already present in frozen features?
- Is a gain caused by real image detail, or only by a larger input?
- Does the answer differ between pathology FMs and ImageNet models of the same architecture?

## Data

- **Files.** `images_{384,512,1024}_new.hdf5` hold the same 9,674 glomeruli in the same row order as `data/images_224_new.hdf5`. Class, WSI, biopsy, center and stain match row for row (checked 2026-10-13).
- **Same field of view.** Each larger crop shows the same field of view; a 1024 crop resized to 224 correlates ≥ 0.998 with the 224 crop. Only the pixel density changes.
- **Units.** Scan resolution (µm/px) and the crop construction (fixed physical size, or bounding box plus margin) are not yet confirmed. Results are therefore stated in pixels. A magnification statement may be added to the text once the metadata are confirmed; this changes no analysis.
- **Working copies.** The source files are chunked by 128 images, so the study reads lossless re-chunked copies (one image per chunk) in `data/resolution/`. Pixel equality with the source files is verified before use.

## Input to the models

- **Native sizes, no resampling.** Images enter the model at their native size, 224, 384, 512 or 1024.
- **Patch-14 transformers.** The image is centre-cropped to the largest multiple of 14: 378, 504 or 1022 (224 is unchanged). This removes at most 8 pixels.
- **Patch-16 transformers and the CNN.** They take the native size.
- **Position embeddings.** Absolute position embeddings are resampled once, bicubically, to the new patch grid: `set_input_size` for timm ViTs, built-in interpolation for Hugging Face DINOv2 models. A model set to 224 must give the same logits as before this change (checked for every model).
- **CONCH.** CONCH receives the native size. Its 224 baseline was the 224 crop upsampled to 448 (`_MODEL_INPUT_SIZE`), and this is disclosed.

## Recipe (identical to the 224 baselines except for the input)

- **Training settings.** The shared benchmark recipe, unchanged:
  - AdamW;
  - encoder LR 3e-5 with layer-wise decay 0.85; head LR 1e-3;
  - weight decay 1e-4; dropout 0.3;
  - CE + reverse CE; MLP head;
  - cosine schedule with 5% warm-up;
  - ≤ 30 epochs, early stopping on validation BA (patience 8, delta 0.001);
  - seed 42; mixed precision.
- **Depth.** Partial fine-tuning uses each model's locked 224-selected depth (Addendum 3); it is not re-selected, except in control C3. The frozen arm uses depth 0 (MLP head only).
- **Batch.** The effective batch is 128.
  - **BatchNorm batch.** The MLP head contains BatchNorm, so the micro-batch it sees equals the micro-batch recorded for the same model and depth in the 224 depth probe: 8 for H-Optimus-0 at depths ≥ 28, 32 everywhere else in this study.
  - **Memory without changing results.** The encoder runs inside the micro-batch in smaller gradient-checkpointed chunks, and the features are concatenated before the head. This is mathematically the same micro-batch. The chunk size is recorded per run.
- **Augmentation.** The "moderate" pipeline is used, with every pixel-defined setting expressed relative to the field of view:
  - CoarseDropout holes are 16/224 of the image side at every size.
  - ElasticTransform keeps alpha = 1 and sigma = 50 pixels. Its displacement is sub-pixel at every size, so it is effectively an identity transform.
  - All other operations are already relative: flips, rotation, grid and optical distortion, random resized crop, brightness/contrast and Gaussian noise.
- **Folds and test.** The 3 biopsy-grouped development folds of the depth probes are used. The 12-biopsy test set is scored once per run and never used for any choice.
- **224 references.** These are the existing depth-probe runs: checkpoints, validation metrics and locked-test predictions for every fold. They are not re-run.

## Arms

| ID | What | Models | Inputs | Runs |
|---|---|---|---|---|
| R1 | Frozen encoder (depth 0) | 16 transformers: 11 FMs; MAE ViT-B/16, ViT-L/16, ViT-H/14; DINOv2 ViT-g/14; ViT-Ti/16 | 384, 512, 1024 | 144 |
| R2 | Partial fine-tuning at the 224-selected depth | Panel of 8: Virchow2, H-Optimus-0, UNI2-h, CONCH, GloPath, ViT-H/14 MAE, ViT-B/16 MAE, EfficientNet-B5 (shared recipe, depth 39 = all blocks, i.e. full fine-tuning, the benchmark CNN protocol) | 384, 512, 1024 | 72 |
| C1 | Enlarged-224 control | Panel of 8, as R2 | 224 crop upsampled to 512 (bilinear) | 24 |
| C2 | Rebuilt-224 control | Virchow2, ViT-B/16 MAE, as R2 | 1024 crop downsampled to 224 (area interpolation) | 6 |
| C3 | Depth re-search at 512 | Virchow2 at depths 10, 14, 22, 26; H-Optimus-0 at 20, 24, 32, 36. The selected depth comes from R2 | 512 | 24 |
| C4 | 20x-style tiling | Virchow2, H-Optimus-0, UNI2-h, as R2. The 512 image (504 for patch-14) is split into 2 × 2 tiles; tile features are averaged before the head | 512 | 9 |
| E1 | 224 checkpoints evaluated at larger inputs, no training | 16 transformers at depth 0 and the selected depth, plus EfficientNet-B5 | 384, 512, 1024 | inference only |
| E2 | Head refit (FixRes-style) | Panel of 8. The 224 selected-depth checkpoint is used with the encoder frozen; the head continues from its 224 weights and is trained with the R1 recipe | 512 | 24 |
| R3 | Frozen-feature readout (secondary) | 11 FMs. Embeddings without augmentation, as the class token and as averaged patch tokens; logistic regression as in the few-shot full-linear protocol, per fold | 224, 384, 512, 1024 | extraction only |

All arms use 3 folds (k = 1, 2, 3), for 303 training runs.

**C3 selection.** Depths are chosen by the Addendum 3 rule on validation BA: highest mean BA; depths within 0.005 count as ties, and the shallowest wins.

**Run order.** R2 and R1 run first, then C1–C4, E2, E1 and R3.

**Expansion rule.** This rule uses validation data only. R2 is extended to the remaining 15 models at the panel's best size (the highest mean validation BA across the panel) if at least 3 of the 8 panel models improve mean validation BA by ≥ 0.010 at that size over 224. The test set plays no part in this decision.

## Pre-specified analyses

**Primary.** R2, 512 vs 224 for each panel model: the difference in held-out BA, averaged over the 3 folds.
- The 95% CI comes from a biopsy-cluster bootstrap: 10,000 resamples of the 12 test biopsies, with folds kept paired.
- Holm correction across the 8 models.

**Secondary:**
1. **Other sizes.** R2 at 384 and 1024 vs 224, giving the curve over 224 → 384 → 512 → 1024. R1 at every size vs its depth-0 224 baseline, for the 16 transformers.
2. **Other metrics.** For each size and model:
   - proliferative recall;
   - AUROC (DeLong test on fold-mean probabilities);
   - calibration (NLL, Brier score, ECE);
   - validation and test side by side.
3. **Ranking.** Model ranking by size (Kendall τ against 224).
4. **Detail vs input size.** C1: real 512 vs enlarged 224 at 512, paired, Holm-corrected across the panel.
5. **Preprocessing.** C2: rebuilt 224 vs original 224. The pixel-level difference between the two files is also reported.
6. **Depth.** C3: the depth re-selected at 512 and its held-out BA vs R2.
7. **Tiling.** C4: tiles vs the whole image at 512.
8. **Size mismatch.** E1: the loss when 224-trained checkpoints see larger inputs. E2: how much of it a head refit recovers.
9. **Readout.** R3: class token vs averaged patch tokens at each size.
10. **Strata.** BA by stain and by center at each size, descriptive with bootstrap CIs. Glomerulus-size strata are done only if crop metadata become available.
11. **Errors.** 224 vs 512 errors for each model:
    - Jaccard overlap of errors and McNemar's test;
    - a pre-specified, untuned average of the 224 and 512 probabilities.
12. **Hard cases.** The 52 test glomeruli that all 11 FMs got wrong (Table S18a, "all wrong"): how many each model gets right at each size.
13. **Cost.** For each run: peak GPU memory, training time, and test throughput (images per second).
14. **Attention maps (qualitative).** Virchow2 and H-Optimus-0 at 224 vs 512, fold 1. The sample is up to 20 test glomeruli whose prediction changes between the two sizes plus 10 unchanged, drawn with seed 20261013.

## Outputs

- **Per run:** `runs/resolution/runs/<arm>/<model>/r<size>_fold<k>.json`. Each record holds:
  - validation and test metrics, and the history;
  - chunk size, micro-batch and effective batch;
  - timing, peak memory and throughput;
  - configuration and job ID.
- **Held-out predictions:** `runs/resolution/predictions/...csv.gz`.
- **Checkpoints:** trainable tensors and head only, in `checkpoints/resolution/` (R2, C1–C4, E2; the head only for R1).

## Disclosures

- **Seeds and folds.** One seed and 3 folds. Uncertainty comes from the fold spread and the biopsy bootstrap.
- **Baseline differences.** The 224 references are earlier runs of the same code. Differences other than the input are:
  - data-loader worker count (more workers at large sizes; this changes only the random augmentation draws);
  - the re-chunked file (pixel-identical).
- **CONCH.** Its 224 baseline saw 448 interpolated pixels (see "Input to the models").
- **EfficientNet-B5.** It uses the shared transformer recipe, as in its depth probe (Table S15), not the native CNN recipe of the main tables.
- **Magnification.** It is unconfirmed (see "Data").

---

## Revision 1 (2026-10-14): single best fold, reduced model set

**Why.** Decided by the PI on 2026-10-14 to free GPUs for other lab members and to match the one-fold design of the adaptation and data-efficiency studies. Multi-fold evidence for the benchmark already exists (Addendum 5, five folds).

**Results already seen.** At this point 54 of 72 R2 runs and 94 of 144 R1 runs had finished. Interim 3-fold summaries had been viewed. The revision changes neither the recipe nor the comparison; it removes folds and models.

**Folds.**
- Each model uses its **best development fold**, by the rule of the adaptation and data-efficiency studies: the fold with the highest validation BA at the 224-selected depth, ties to the lower fold.
- The best fold is **fold 2 for every model below**. For the FMs it matches `analysis/adaptation/configs/best_fold.json`.
- This fold is used for the 224 reference and every arm alike.
- Finished 3-fold runs are re-analysed on fold 2 only; nothing is re-run.

**Models.** The best CNN, the best ImageNet ViT, and one FM per type:

| Role | Model |
|---|---|
| Mixed-magnification vision SSL (best FM) | Virchow2 |
| Vision SSL, same ViT-H/14 architecture | UNI2-h |
| Vision–language | CONCH |
| Glomerulus-specific | GloPath |
| Best ImageNet ViT (Table 3) | DINOv2 ViT-g/14 |
| Best ImageNet CNN (Table 3) | EfficientNet-B5 (shared recipe; all 39 blocks unfrozen = full fine-tuning, the benchmark CNN protocol) |

**Arms (best fold only).**

| Arm | Scope | Runs |
|---|---|---|
| R2 | 6 models × 384 / 512 / 1024 | 18 |
| R1 | the 5 transformers × 3 sizes | 15 |
| C1 | 6 models | 6 |
| C2 | Virchow2, EfficientNet-B5 | 2 |
| C3 | Virchow2, depths 10 / 14 / 22 / 26 | 4 |
| C4 | Virchow2, UNI2-h | 2 |
| E2 | 6 models | 6 |
| E1 | 6 models, depth 0 and selected | 11 jobs |
| R3 | the 5 transformers × 4 sizes | — |

Total: 64 runs.

**Dropped.** H-Optimus-0, ViT-H/14 MAE and ViT-B/16 MAE leave the panel, and the other FMs leave R1. Their finished runs stay on disk and are reported only as supplementary.

**Statistics.**
- The comparison is unchanged except that there is no fold averaging. The bootstrap resamples the 12 held-out biopsies of the single fold.
- Holm is applied within each complete family: 6 models for R2, C1, E2 and E1; 5 for R1.
- Primary: R2 at 512 vs 224, 6 models.
- The expansion rule is withdrawn.

**Resources.** All remaining tasks run as one array capped at 3 concurrent GPUs, with R3 on 1 GPU (`scripts/submit_resolution_plan.py`; plan files in `resolution/jobs/`).

**Disclosure.** Selecting the best fold favours an easier validation split. This applies equally to the 224 reference and the resolution arms, so the paired differences are not biased by it; absolute values are.

---

## Revision 2 (2026-10-14): staged input sizes; fp16 overflow at 1024 px

**Staged sizes (PI decision).**
- 384 and 512 px are stage 1 and form the main analysis (main figure RES1).
- 1024 px is run only for a (method, model) whose held-out balanced-accuracy gain over 224 px is significant at 384 or 512 px: two-sided biopsy-bootstrap p, Holm-adjusted within method and size, p < 0.05, positive direction.

Applying the gate to the revision-1 results at 384/512:

| Method, model | Gain at 384/512 | 1024 px |
|---|---|---|
| Partial fine-tuning: Virchow2, UNI2-h, CONCH, GloPath | No | Not continued |
| Frozen encoder: Virchow2, UNI2-h, CONCH, GloPath | No | Not continued |
| Partial fine-tuning, EfficientNet-B5 | Yes | Continued (run already complete) |
| Frozen encoder, DINOv2 ViT-g/14 | Yes | Continued |
| Partial fine-tuning, DINOv2 ViT-g/14 | — | Decided when its 384/512 runs finish |

- E1 (224 checkpoints at larger inputs) is limited to 224/384/512 px.
- 1024-px runs finished before this revision are kept (UNI2-h, CONCH, GloPath, EfficientNet-B5 partial; UNI2-h, CONCH, GloPath frozen). They are reported as supplementary only.
- Cancelled 1024-px jobs: ViT-g partial (fold 2), Virchow2 frozen (fold 2, at epoch 16 of 30), the R3 1024 extractions, and the Virchow2 fp32 rerun below.

**fp16 overflow.** `R2/virchow2/r1024_fold2` (fp16 autocast, V100, no bf16) did not train: its training loss stayed at about 1.0. `analysis/resolution/diag_amp.py` compared 12 optimiser steps on fold-2 training images:

| Virchow2 | Skipped steps | Encoder gradient norm |
|---|---|---|
| 512 px, fp16 | 0 / 12 | 5–10 |
| 512 px, fp32 | 0 / 12 | 3–6 |
| 1024 px, fp16 | 9 / 12 (non-finite gradients) | ≈ 12,000 thereafter |
| 1024 px, fp32 | 0 | 4–8; loss falls normally |

- The run is a numerical failure, not a resolution effect. It is moved to `resolution/_superseded_fp16_overflow/` and is not reported.
- An fp32 option (`RES_PRECISION=fp32`, recorded per run as `precision`) exists for any rerun. Under the staged design Virchow2 does not continue to 1024 px, so no rerun is made.
- Every stage-1 run (384/512 px) uses the unchanged fp16 recipe. The 512-px diagnostic shows fp16 and fp32 are equivalent there.

**Gate update (2026-10-14, stage 1 complete).**
- DINOv2 ViT-g/14, fine-tuning: +3.4 pp at 384 px (Holm p = 0.12) and **+4.2 pp at 512 px (Holm p = 0.002)**. It passes the gate and continues to 1024 px.
- Before that run, `diag_amp.py` checks fp16 at 1024 px for ViT-g (12 steps), because the model is of the same DINOv2 family as Virchow2. The run's precision (`fp16-amp` or `fp32`) is set from that check and recorded per run.

---

## Revision 3 (2026-10-14): EfficientNet-B5 with its native CNN recipe

**Why.** The resolution panel trained EfficientNet-B5 with the shared transformer recipe. That recipe applies layer-wise LR decay 0.85 over 39 blocks, which gives the first blocks an LR of about 6 × 10⁻⁸ and effectively freezes them. Its 224-px baseline is therefore 65.6–69.6% held-out BA (3 folds), against 84.8% for the paper's primary CNN recipe (Table 3, five-fold).

The resolution gain of the CNN under that recipe (+11.6 / +12.8 pp) is therefore confounded with recipe failure. The change was made because of this recipe mismatch, identified on 2026-10-14 when the PI asked why the CNN baseline was lower than in Table 3. It was not driven by the direction of the results.

**New arm RN.** EfficientNet-B5 is trained with the native recipe exactly as in Table 3:

| Item | Setting |
|---|---|
| Entry point and config | `src/train.py`, `configs/FMs/grouped/efficientnet_b5_grouped.yaml` |
| Optimiser and schedule | Adam, LR 1e-4 on all parameters; ReduceLROnPlateau |
| Augmentation and batch | 'basic' augmentation; batch 32 |
| Stopping | ≤ 100 epochs; early stopping on validation loss (patience 7); last-epoch weights |
| Folds | 5 biopsy-grouped folds of the 66 development biopsies (seed 42) |
| Test set | the same 12 held-out biopsies |

- **224 px:** the existing Table-3 run.
- **384 and 512 px:** new runs (`efficientnet_b5_grouped_r{384,512}.yaml`). Only the image file and `input_size` change.
- **Folds:** the reconstructed folds match the original run's log exactly (5,885 / 2,082 … per fold), and the test set equals the benchmark's 1,707 glomeruli.

**Evaluation.**
- Every size is scored deterministically: `model.eval()`, no MC-dropout pass. The Table-3 evaluation used one MC-dropout pass, so the deterministic 224-px values can differ slightly from Table 3.
- Best fold: the native fold with the highest 224-px validation BA, ties to the lower fold. The 5-fold results are reported as sensitivity.

**Reporting.**
- RN replaces the shared-recipe CNN in the main figure and in the primary comparison.
- The shared-recipe CNN results (R2, C1, C2, E1, E2 for EfficientNet-B5) are supplementary.

**ViT-g/14 fp16 check at 1024 px (2026-10-14).** `diag_amp.py` over 12 steps: no skipped steps, encoder gradient norms 2.5–3.6, loss falling. The run uses the unchanged fp16 recipe.

---

## Revision 4 (2026-10-15): no 1024-px runs (PI decision)

- **Sizes.** The study uses 224, 384 and 512 px only.
- **Cancelled runs.**
  - The two remaining 1024-px runs: ViT-g/14 fine-tuning, which had failed with CUDA OOM after epoch 1 and been resubmitted with the best-epoch snapshot held in CPU memory; and the ViT-g/14 frozen encoder.
  - The gate is closed: `GATE_1024 = ∅`.
- **Archived results.** All 1024-px results finished earlier (78 files: runs, predictions, readout embeddings) are moved to `resolution/_archived_1024/`. They are not reported.
- **Remaining work.** C3 (depth 26), C4, E2 and E1, all at ≤ 512 px.
- **Best-state snapshot.** The runner keeps the trainer's best-epoch state_dict snapshot in CPU memory (`_CpuStateCopy`). The values are identical; only GPU memory changes.
