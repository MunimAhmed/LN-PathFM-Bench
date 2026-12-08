# Baseline protocol revision — frozen 2026-09-28

Status: frozen before any held-out result of the new baselines (MAE ViT-B/16,
MAE ViT-H/14, corrected supervised ViT-B/16) exists. Changes after this date
must be recorded in a dated addendum, never by editing this file.

## Primary question

How do pathology foundation models compare with prespecified
natural-image-pretrained transformer and ImageNet CNN baselines under a common
downstream evaluation protocol?

The baselines are practical references. They do not isolate pretraining data:
objectives, datasets, training budgets and architectural details differ (see
`baseline_matching.csv`). No claim that pathology data alone causes a
difference is supported by this design.

## Why the protocol was revised (disclosure)

The previous "ImageNet ViT" family mixed objectives (MAE ViT-L, DINOv2 ViT-g,
supervised ViT-B and ViT-H). An investigation of supervised ViT-H's poor result
(`paper/audit/vit_h_investigation/`) motivated this revision. That
investigation included development-fold ablations at depth 18, among them the
MAE ViT-H checkpoint (development BA 0.821 ± 0.008). No held-out result of MAE
ViT-B/16 or MAE ViT-H/14 existed when this protocol was frozen. The inclusion
rule below is set on design grounds and applies regardless of the new models'
scores.

## Baseline families

**Natural-image-pretrained ViTs, primary series** (one objective, one dataset):

| Key | Checkpoint | Objective / data | Patch |
|---|---|---|---|
| `vit_base_mae` | `timm/vit_base_patch16_224.mae` | MAE / ImageNet-1k | 16 |
| `vit_large_baseline` | `timm/vit_large_patch16_224.mae` | MAE / ImageNet-1k | 16 |
| `vit_huge_mae` | `timm/vit_huge_patch14_224.mae` | MAE / ImageNet-1k | 14 (differs from B/L) |

**Giant natural-image reference**, labelled separately and not part of the MAE
series: `vit_giant_baseline`, `timm/vit_giant_patch14_dinov2.lvd142m`
(DINOv2 / LVD-142M), patch 14.

**Supplementary supervised ViTs**, retained regardless of score, not in the
primary ranking:

| Key | Checkpoint | Objective / data |
|---|---|---|
| `vision` | `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k` | supervised IN-21k then IN-1k |
| `vit_huge_baseline` | `timm/vit_huge_patch14_224.orig_in21k` | supervised IN-21k |

Both use checkpoint-correct normalization (mean = std = 0.5). Legacy runs with
ImageNet mean/std are archived and never reported.

**ImageNet CNNs**: the six CNNs in Table 3 (EfficientNet-B0/B5, ResNet-18/101/152,
DenseNet-201). Disclosure: the 18-CNN screen was scored on the same 12-biopsy
held-out set, and the "family winners" (EfficientNet-B5, ResNet-101,
DenseNet-201) were chosen from those scores; EfficientNet-B0 and ResNet-18
(small) and ResNet-152 (largest stable) were added by size; EfficientNet-B6/B7
were excluded after collapsing. The full screen is reported, and the CNN
selection is test-informed.

## Pairing of pathology models with references

Pairs are approximate capacity references by encoder size class, not
architectural controls. Every mismatch is listed in `baseline_matching.csv`.

| Size class | Pathology models | Reference |
|---|---|---|
| ViT-B | CONCH, GloPath | MAE ViT-B/16 |
| ViT-L | Phikon-v2, mSTAR, GPFM, Hibou-L | MAE ViT-L/16 |
| ViT-H | UNI2-h, Virchow2 | MAE ViT-H/14 |
| ViT-g | H-Optimus-0, Prov-GigaPath, Midnight | DINOv2 ViT-g/14 (giant reference) |

"Same size class" means the same named ViT class; it does not imply identical
depth, width, patch size, registers, feed-forward type or pooling.

## Downstream protocol (unchanged except where stated)

- Split: 66 development / 12 held-out biopsies (locked, unchanged).
- Transformers (FMs and ViTs): shared recipe as in Table 6; last-N depth grid
  0, 2, …, 20 (capped at depth).
- **Depth selection: development folds only, for every transformer**, using the
  prespecified rule in `analysis/benchmark/protocol.py` (keep depths within
  0.01 of the best mean inner BA; then lowest AURC, fold s.d., shallower). This
  replaces the held-out-maximum rule previously applied to most rows.
- CNNs: native full-fine-tune recipe (primary), shared-recipe CNNs in the
  supplement only.
- Same held-out evaluation, threshold 0.5, MC dropout T = 20, few-shot and
  five-fold procedures for every new model.

## Statistics

- Model scores: mean ± s.d. over training replicates, plus a biopsy-level
  bootstrap 95% CI on the held-out set (resample the 12 biopsies; replicate
  probabilities averaged per glomerulus; 2,000 resamples).
- Family summaries (mean, median, range) are descriptive only; selected models
  are not treated as independent samples.
- Paired FM-vs-reference comparisons resample biopsies jointly for both models;
  report the difference, its 95% CI and a bootstrap p-value, Holm-adjusted
  across all pairs.
- The "best" model of a family is the one ranked best under
  development-selected depths.
- With 12 held-out biopsies, intervals are wide; differences of about one point
  are not expected to be distinguishable and must not be claimed as rankings.
