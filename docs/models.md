# Models

No weights are distributed with this repository. Several pathology FMs are gated on Hugging Face: accept each
model's licence on its model page, download the weights yourself, and do not redistribute them.

## The 23 encoders

Registry: `analysis/core/protocol.py`. The depth (number of final blocks fine-tuned) is chosen on the three
development folds by `python -m benchmark select` and written to `runs/benchmark/configs/fivefold_depths.json`;
the values below are the ones selected in the reported study. The base config is specialized per model by
`analysis/benchmark/config_build.py`, which saves the exact YAML of every run under
`runs/benchmark/configs/run_yamls/`.

| Family | Encoder | Key | Params (M) | Base config | Pretrained weights | Depth |
|---|---|---|---|---|---|---|
| Pathology FM | UNI2-h | `uni2` | 681 | `configs/FMs/uni.yaml` | `uni2-h-weights/pytorch_model.bin` (MahmoodLab/UNI2-h) | 8 |
| Pathology FM | Virchow2 | `virchow2` | 632 | `configs/FMs/virchow2_5.yaml` | HF cache (paige-ai/Virchow2) | 18 |
| Pathology FM | H-optimus-0 | `hoptimus` | 1,135 | `configs/FMs/hoptimus_config3.yaml` | `hoptimus-weights/` (HF cache of bioptimus/H-optimus-0) | 28 |
| Pathology FM | Midnight | `midnight` | 1,135 | `configs/FMs/midnight_config1.yaml` | `huggingface_cache/` (kaiko-ai/midnight) | 26 |
| Pathology FM | CONCH | `conch` | 86 | `configs/FMs/conch_config1.yaml` | HF cache (MahmoodLab/conch; needs the `conch` package) | 10 |
| Pathology FM | GPFM | `gpfm` | 304 | `configs/FMs/gpfm_config1.yaml` | `gpfm_weights/GPFM.pth` (majiabo/GPFM) | 10 |
| Pathology FM | mSTAR | `mstar` | 307 | `configs/FMs/mstar_config1.yaml` | HF cache (Wangyh/mSTAR) | 8 |
| Pathology FM | Phikon-v2 | `phikon` | 307 | `configs/FMs/phikon_config3.yaml` | HF cache (owkin/phikon-v2) | 14 |
| Pathology FM | Prov-GigaPath | `prov_gigapath` | 1,135 | `configs/FMs/prov_gigapath_config4.yaml` | HF cache (prov-gigapath/prov-gigapath) | 36 |
| Pathology FM | Hibou-L | `hibou` | 307 | `configs/FMs/hibou_config1.yaml` | HF cache (histai/hibou-L) | 6 |
| Pathology FM | GloPath | `glopath` | 86 | `configs/FMs/glopath_config0.yaml` | `glopath_weights/glopath_weight_0.pth` or `$GLOPATH_WEIGHTS` (below) | 10 |
| Natural-image ViT | ViT-B/16 MAE | `vit_base_mae` | 86 | `configs/FMs/baseline_vit_config2.yaml` | timm `vit_base_patch16_224.mae` | 10 |
| Natural-image ViT | ViT-L/16 MAE | `vit_large_baseline` | 304 | `configs/FMs/baseline_vit_config2.yaml` | timm `vit_large_patch16_224.mae` | 18 |
| Natural-image ViT | ViT-H/14 MAE | `vit_huge_mae` | 632 | `configs/FMs/baseline_vit_config2.yaml` | timm `vit_huge_patch14_224.mae` | 24 |
| Natural-image ViT | ViT-g/14 DINOv2 | `vit_giant_baseline` | 1,135 | `configs/FMs/baseline_vit_config3.yaml` | timm `vit_giant_patch14_dinov2.lvd142m` | 30 |
| Natural-image ViT | ViT-Ti/16 | `vit_tiny_augreg` | 5.5 | `configs/FMs/baseline_vit_config2.yaml` | timm `vit_tiny_patch16_224.augreg_in21k_ft_in1k` | 10 |
| ImageNet CNN | EfficientNet-B5 | `efficientnet_b5` | 30.4 | `configs/FMs/grouped/efficientnet_b5_grouped.yaml` | timm `efficientnet_b5.sw_in12k_ft_in1k` | all |
| ImageNet CNN | EfficientNet-B0 | `efficientnet_b0` | 5.3 | `configs/FMs/grouped/efficientnet_b0_grouped.yaml` | timm `efficientnet_b0.ra_in1k` | all |
| ImageNet CNN | MobileNetV3-Small | `mobilenetv3_small_100` | 2.5 | `configs/FMs/grouped/mobilenetv3_small_100_grouped.yaml` | timm `mobilenetv3_small_100.lamb_in1k` | all |
| ImageNet CNN | ResNet-18 | `resnet18` | 11.7 | `configs/FMs/grouped/resnet18_grouped.yaml` | torchvision IMAGENET1K_V1 | all |
| ImageNet CNN | ResNet-101 | `resnet101` | 44.5 | `configs/FMs/grouped/resnet101_grouped.yaml` | torchvision IMAGENET1K_V1 | all |
| ImageNet CNN | ResNet-152 | `resnet152` | 60.2 | `configs/FMs/grouped/resnet152_grouped.yaml` | torchvision IMAGENET1K_V1 | all |
| ImageNet CNN | DenseNet-201 | `densenet201` | 20.0 | `configs/FMs/grouped/densenet201_grouped.yaml` | torchvision IMAGENET1K_V1 | all |

Notes:
- The key `vit_large_baseline` is MAE-pretrained (timm `vit_large_patch16_224.mae`), despite its name.
- The registry also holds two supervised ImageNet ViTs, `vit_huge_baseline` (ViT-H/14, ImageNet-21k) and `vision`
  (ViT-B/16). They are not among the 23 encoders and are not used in the paper.
- The CNN baselines train with their own recipe through `src/train.py` (biopsy-grouped five-fold validation).

## Where the code looks for weights

| Location (repository root unless set) | Used by |
|---|---|
| `uni2-h-weights/pytorch_model.bin` | UNI2-h |
| `hoptimus-weights/` | H-optimus-0 (timm `hf-hub:` cache directory) |
| `gpfm_weights/GPFM.pth` | GPFM (downloaded there on first use if missing) |
| `glopath_weights/glopath_weight_0.pth`, or `GLOPATH_WEIGHTS` | GloPath |
| `huggingface_cache/` | Midnight |
| `HF_HOME` | every other Hugging Face and timm model |
| `TORCH_HOME` | torchvision ResNet and DenseNet weights |

For offline compute nodes, download everything once on a machine with internet access, then run with
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## GloPath

The GloPath adapter uses the preliminary ViT-B/16 backbone at 224 px with the same MLP heads as mSTAR; GloPath's
segmentation and clinical workflows are not used. Download the checkpoint linked in the official repository
(https://github.com/jiangnansss/Code-for-GloPath#model-weights) and either place it at
`glopath_weights/glopath_weight_0.pth` or point `GLOPATH_WEIGHTS` at it. Missing or incompatible weights raise an
error; nothing is downloaded automatically and the adapter never falls back to random initialization.

## Fine-tuned checkpoints

Written by the pipeline, never committed:

| Folder | Written by |
|---|---|
| `checkpoints/benchmark/` | depth search (`inner1–3.pt` per depth) and five-fold models (`fivefold/<key>/depth<d>/fold1–5.pt`) |
| `checkpoints/<run_name>/` | `src/train.py` runs (CNN baselines, native-recipe EfficientNet-B5 at 384/512 px, supervised ViT five-fold runs) |
| `checkpoints/adaptation/` | adaptation study |
| `checkpoints/resolution/` | input-resolution study |
| `checkpoints/benchmark_<model>_rerun/` | supervised ViT reruns |

The data-efficiency runs save no checkpoints.
