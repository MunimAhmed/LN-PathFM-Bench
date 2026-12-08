# Analysis code

One package per study. Run everything from the repository root with

```sh
export PYTHONPATH=src:analysis
export PYTHON=/path/to/env/bin/python          # used by the scripts in scripts/
export HF_HOME=/path/to/hf_cache               # pretrained weights, see docs/models.md
```

| Package | Study |
|---|---|
| `core/` | shared pieces: model registry (`protocol.py`), split helpers, trainer, metrics, layer freezing, paths |
| `benchmark/` | locked hold-out split, depth search, depth selection, five-fold models, held-out and MC-dropout evaluation, curves |
| `fewshot/` | frozen-encoder k-shot classification |
| `adaptation/` | adaptation methods (frozen, partial, full, LayerNorm, BitFit, LoRA, DoRA) on each FM's best development fold |
| `data_efficiency/` | reduced training data |
| `resolution/` | input resolution (384 / 512 px) with controls |
| `efficiency/` | inference and training cost |
| `ensembles/` | cached five-fold FM predictions for the ensemble and Monte Carlo dropout analyses |

The designs are in `docs/protocol/`.

## Where things are written

| Location | Content | Override |
|---|---|---|
| `data/images_224_new.hdf5` | input images (not distributed, see `data/README.md`) | `LNPFM_DATA`, `LNPFM_HDF5` |
| `runs/<study>/` | configs, splits, per-run JSONs, predictions, tables | `LNPFM_RUNS` |
| `checkpoints/<study>/` | fine-tuned weights | `LNPFM_CHECKPOINTS` |
| `results/` | summary tables written by the summary steps | `LNPFM_RESULTS` |
| `metrics/`, `checkpoints/<run_name>/` | `src/train.py` runs (CNN baselines) | |
| `logs/` | Slurm logs | |

All of these are generated and git-ignored.

## Running the studies

GPU steps go through Slurm; every `submit_*` script accepts `--dry-run`. Partition and account come from your
`SBATCH_PARTITION` / `SBATCH_ACCOUNT` variables. Steps marked CPU can run anywhere.

### 1. Benchmark (16 transformers)

```sh
python -m benchmark lock                                  # CPU: 12-biopsy hold-out + 3 development folds
bash scripts/submit_depth_search.sh                       # one job per (encoder, depth)
bash scripts/probe_with_oom_fallback.sh INDEX             # only for a depth job that ran out of memory
python -m benchmark select                                # CPU: depth per encoder from the development folds
python -m benchmark.fivefold lock                         # CPU: five folds + frozen depths
mkdir -p logs/fivefold && sbatch --array=0-79 scripts/fivefold_task.sh
bash scripts/submit_heldout_eval.sh                       # depth-search checkpoints on the held-out biopsies
bash scripts/submit_mc_dropout.sh                         # MC dropout at the selected depth
python -m benchmark status
```

### 2. CNN baselines (7 ImageNet CNNs, own recipe)

```sh
python src/train.py --config configs/FMs/grouped/<cnn>_grouped.yaml   # GPU, one per CNN:
#   efficientnet_b5, efficientnet_b0, mobilenetv3_small_100, resnet18, resnet101, resnet152, densenet201
bash scripts/submit_cnn_evaluations.sh                    # optional deterministic re-evaluation of the 35 fold checkpoints
```

The reported CNN numbers are the test results saved during training (`metrics/<run>/*_fold<k>.json`).

### 3. ROC and PR curves (CPU)

```sh
python -m benchmark.curves                                # results/benchmark/{roc,pr}_curves.csv
```

### 4. Few-shot

```sh
python -m fewshot lock                                    # CPU: copies the benchmark hold-out
bash scripts/submit_fewshot.sh
python -m fewshot summarize                               # CPU
```

### 5. Adaptation (needs the benchmark depth selection)

```sh
python scripts/submit_adaptation.py --methods frozen full layernorm bitfit lora dora
python scripts/submit_adaptation.py --methods partial
sbatch scripts/adaptation_smoke_cpu.sh                    # optional CPU check of the runner
```

### 6. Data efficiency

```sh
python -m data_efficiency.run_de lock                     # CPU: training subsets
python scripts/submit_data_efficiency.py                  # rerun later to retry failed tasks
python -m data_efficiency.run_de status
```

### 7. Input resolution (needs data/images_{384,512,1024}_new.hdf5)

```sh
for v in r384 r512 up512 r224b; do sbatch scripts/resolution_prepare.sh $v; done    # CPU
sbatch --array=0-16 scripts/resolution_smoke.sh           # optional pre-flight checks
python scripts/submit_resolution.py                       # planned runs, one throttled array
sbatch --array=0-14 scripts/resolution_readout_task.sh    # arm R3 features
python -m resolution.readout classify                     # CPU
python -m resolution.native_cnn configs                   # arm RN: EfficientNet-B5 native recipe
python src/train.py --config configs/FMs/grouped/efficientnet_b5_grouped_r384.yaml   # GPU (and _r512)
python -m resolution.native_cnn evaluate
python -m resolution.analyze                              # CPU: paired comparisons
```

### 8. Computational efficiency

```sh
sbatch --gres=gpu:1 -c 6 --mem=80G scripts/efficiency_task.sh gpu
sbatch -c 8 --mem=48G scripts/efficiency_task.sh cpu
python -m efficiency.analyze                              # CPU; needs the benchmark and ensemble summary tables
```

### 9. Ensemble caches

```sh
mkdir -p logs/ensembles && sbatch --array=0-54 scripts/ensembles_extract_task.sh
python -m ensembles.build_pool                            # CPU: runs/ensembles/meta/{oof,test}.npz
```
