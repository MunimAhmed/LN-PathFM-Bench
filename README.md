# Pathology foundation models for lupus nephritis glomerulus classification

Code for the paper

> **Pathology Foundation Models Outperform Conventional Deep Learning Architectures in Classifying Lupus Glomerulonephritis: A Multicenter, Multistain Benchmark.** *Kidney International* (submitted).

We compare 23 pretrained image encoders on one task: classifying glomeruli from lupus nephritis biopsies as proliferative or non-proliferative. The encoders are 11 pathology foundation models, 5 natural-image vision transformers and 7 ImageNet convolutional networks. The cohort has 9,674 glomerular images from three centers and four stains (H&E, PAS, trichrome, Jones silver). Images are split by biopsy, and 1,707 glomerular images are held out for testing.

The repository contains the full pipeline, from the image data to every figure and table of the paper. Patient images, model weights and result files are not included (see [Data and model availability](#data-and-model-availability)).

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Pipeline overview](#pipeline-overview)
- [Running the experiments](#running-the-experiments)
- [Summary tables, figures and tables](#summary-tables-figures-and-tables)
- [Where each paper item comes from](#where-each-paper-item-comes-from)
- [Data and model availability](#data-and-model-availability)
- [Citation and license](#citation-and-license)

## Repository layout

```
.
├── README.md
├── requirements.txt          direct dependencies
├── requirements-lock.txt     exact versions used for the paper
├── configs/                  training configurations (default_config.yaml; FMs/ has one YAML per encoder)
├── data/                     README only: expected data files and their format
├── data_prep/                builds the HDF5 image file and its metadata from the annotation export
├── src/                      training library (models, data loading, training loop, evaluation) and train.py
├── analysis/
│   ├── core/                 shared protocol: model registry, biopsy splits, trainer, metrics
│   ├── benchmark/            depth search and selection, five-fold training, held-out test and MC-dropout evaluation
│   ├── fewshot/              frozen features with logistic regression
│   ├── adaptation/           frozen, LayerNorm, BitFit, LoRA, DoRA, partial and full fine-tuning
│   ├── data_efficiency/      training on 10-100% of the training biopsies
│   ├── resolution/           224, 384 and 512 px inputs
│   ├── efficiency/           inference and training cost
│   ├── ensembles/            out-of-fold predictions and voting ensembles
│   ├── stain/                per-stain performance of frozen and fine-tuned encoders
│   ├── figures/              Figures 1-7 and supplementary/ (Supplementary Figures S1-S25)
│   └── tables/               Table 1 and Supplementary Tables S1-S8
├── scripts/                  Slurm job and submission scripts
└── docs/                     protocol and amendments, model sources
```

The pipeline writes into four folders that are created on first use and not tracked by git: `checkpoints/<study>/` (fine-tuned models), `runs/<study>/` (predictions and metrics of each run), `results/<study>/` (summary tables) and `output/` (figures and LaTeX tables).

## Installation

The results were produced with Python 3.9, PyTorch 2.6.0 (CUDA 12.4), timm 1.0.28 and transformers 4.57.6 on NVIDIA V100 GPUs.

```sh
git clone <repository URL>
cd <repository>
python3.9 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt          # exact versions; CONCH is installed from GitHub
export PYTHONPATH=src:analysis:analysis/figures
```

All commands below are run from the repository root.

## Pipeline overview

| Stage | What it does | Needs | Writes |
|---|---|---|---|
| 1. Data preparation | builds the HDF5 file of glomerular images, labels and metadata | the annotation export and slide images | `data/` |
| 2. Experiments | trains and evaluates the encoders for each study | stage 1, pretrained weights, a GPU | `checkpoints/`, `runs/` |
| 3. Summary | turns run outputs into the tables behind the figures (statistics, bootstrap intervals, multiple-testing correction) | stage 2, CPU | `results/` |
| 4. Figures and tables | draws Figures 1-7, Supplementary Figures S1-S25 and writes Table 1 and Supplementary Tables S1-S8 | stage 3, CPU | `output/` |

Each stage reads only the outputs of the stage before it.

## Running the experiments

The experiments need the image data and the pretrained weights (see [Data and model availability](#data-and-model-availability)) and one GPU with at least 32 GB of memory. Place the data as described in [data/README.md](data/README.md) and the weights as described in [docs/models.md](docs/models.md).

Pretrained weights: request access on the Hugging Face pages of the gated models (UNI2-h, Virchow2, H-optimus-0, CONCH, Prov-GigaPath, Hibou-L and mSTAR), log in once with `huggingface-cli login`, and download UNI2-h with `huggingface-cli download MahmoodLab/UNI2-h pytorch_model.bin --local-dir uni2-h-weights`; all other weights download on first use.

The scripts in `scripts/` are written for Slurm. Partition and account are taken from your Slurm defaults; the GPU, CPU, memory and time requests in each script header are the ones used for the paper. Outside Slurm, the same Python commands can be run directly.

Set up the environment once per shell:

```sh
export PYTHONPATH=src:analysis
export PYTHON=$(which python)                 # interpreter used inside the Slurm jobs
export HF_HOME=/path/to/hf_cache              # pretrained weights, see docs/models.md
```

The studies, in the order they depend on each other:

| Study | Paper | Main commands |
|---|---|---|
| Benchmark of the 16 transformers: biopsy split, fine-tuning depth search and selection, five-fold models, held-out and MC-dropout evaluation | Figures 1-3, Table 1 | `python -m benchmark lock`, `bash scripts/submit_depth_search.sh`, `python -m benchmark select`, `python -m benchmark.fivefold lock`, `sbatch --array=0-79 scripts/fivefold_task.sh`, `bash scripts/submit_heldout_eval.sh`, `bash scripts/submit_mc_dropout.sh` |
| CNN baselines (7 ImageNet CNNs) | Figures 1-3, Table 1 | `python src/train.py --config configs/FMs/grouped/<cnn>_grouped.yaml` |
| Few-shot classification | Supplementary Figures S23-S24 | `python -m fewshot lock`, `bash scripts/submit_fewshot.sh` |
| Adaptation strategies | Figure 5, Supplementary Figures S10-S13 | `python scripts/submit_adaptation.py --methods ...` |
| Data efficiency | Figure 7, Supplementary Figures S16-S22 | `python -m data_efficiency.run_de lock`, `python scripts/submit_data_efficiency.py` |
| Input resolution | Figure 4b, Supplementary Figures S4-S5 | `sbatch scripts/resolution_prepare.sh <size>`, `python scripts/submit_resolution.py` |
| Computational cost | Figure 6, Supplementary Figures S14-S15 | `sbatch scripts/efficiency_task.sh gpu` and `cpu` |
| Ensemble caches | Supplementary Figure S25 | `sbatch --array=0-54 scripts/ensembles_extract_task.sh`, `python -m ensembles.build_pool` |

The full sequence for each study, with the CPU steps between the GPU jobs, is in [analysis/README.md](analysis/README.md). Adaptation, data efficiency and resolution use the depths selected in the benchmark, so the benchmark runs first. Every `submit_*` script accepts `--dry-run`.

### Protocol

The study protocol was fixed before the held-out test set was evaluated. It and every later amendment are in [docs/protocol/](docs/protocol/). Fine-tuning depth, epochs and folds were selected on the development biopsies only. The CNN architecture screen and the family ensembles used the test set and are reported as such in the paper.

Training used non-deterministic cuDNN kernels for speed, and the albumentations augmentation pipeline draws its own random numbers rather than following the global seed. Retraining therefore gives results that agree within run-to-run variation but not bit for bit. Evaluation of a given checkpoint is deterministic.

## Summary tables, figures and tables

Stages 3 and 4 run on a CPU in a few minutes:

```sh
bash scripts/build_results.sh                 # stage 3: runs/ -> results/
bash scripts/build_figures_and_tables.sh      # stage 4: results/ -> output/
```

Single items can be rebuilt with their own script, for example `python analysis/figures/fig1_threshold_performance.py` or `python analysis/tables/encoder_tables.py`. The figures use Liberation Sans, which is bundled in `analysis/figures/fonts/`.

## Where each paper item comes from

| Paper item | Script | Input |
|---|---|---|
| Figure 1 | `analysis/figures/fig1_threshold_performance.py` | `results/benchmark/` |
| Figure 2 | `analysis/figures/fig2_discrimination.py` | `results/benchmark/` |
| Figure 3 | `analysis/figures/fig3_calibration_uncertainty.py` | `results/calibration/` |
| Figure 4 | `analysis/figures/fig4_robustness.py` | `results/robustness/`, `results/resolution/`, `results/stain/` |
| Figure 5 | `analysis/figures/fig5_adaptation.py` | `results/adaptation/` |
| Figure 6 | `analysis/figures/fig6_computational_cost.py` | `results/cost/` |
| Figure 7 | `analysis/figures/fig7_data_efficiency.py` | `results/data_efficiency/` |
| Table 1, Supplementary Tables S2-S3 | `analysis/tables/encoder_tables.py` | `results/benchmark/` |
| Supplementary Tables S1, S4-S8 | `analysis/tables/supplementary_tables.py` | `results/` |
| Supplementary Figures S1-S25 | `analysis/figures/supplementary/` | `results/` |

## Data and model availability

Not included in this repository:

- **Images and labels.** The glomerular images and per-glomerulus records come from patient biopsies. All data are available from the corresponding author on reasonable request, subject to the approval of the participating institutions.
- **Pretrained weights.** The foundation models are distributed by their developers under their own licenses; several are gated on Hugging Face. [docs/models.md](docs/models.md) lists the source of each.
- **Fine-tuned checkpoints, run outputs and summary tables.** These are produced by the pipeline and are shared on the same terms as the data.

## Citation and license

Citation details will be added on publication.
