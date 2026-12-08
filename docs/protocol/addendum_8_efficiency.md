# Addendum 8 (2026-10-21): computational efficiency at inference

Status: locked before any measurement was made. Runner: `analysis/efficiency/` (`run_eff.py`; tables in `analyze.py`; figures in `make_figures.py`). Outputs: `runs/efficiency/`.

## Question

The benchmark ranks the 23 encoders by accuracy. A user also has to know what each one costs to run. This study asks:
- How long does each encoder take to classify one glomerulus, and one biopsy, on a GPU and on a CPU-only machine?
- How much GPU memory and how many floating-point operations does each one need?
- Which models are on the accuracy–cost Pareto frontier, and what does an FM ensemble cost relative to its best member?
- What does training each model cost, taken from the records of the runs already reported?

No model is trained or re-selected. The study measures the models the paper already reports.

## Models measured

These are the 23 primary models of Table 3, each in its deployed configuration:
- **16 transformers.** The five-fold checkpoint of fold 1 at the selected depth (`checkpoints/benchmark/fivefold/<key>/depth<d>/fold1.pt`; depths from `configs/fivefold_depths.json`). It is built with `core.trainer.build_model` and loaded strictly.
- **7 CNNs.** The native-recipe checkpoint of fold 1 (`checkpoints/default_config_<key>_grouped/..._fold1.pth`). It is built with `get_bayesian_model` from `configs/FMs/grouped/<key>_grouped.yaml` and loaded strictly.

**Why one fold is enough.** All folds of a model share one architecture, so their compute cost is identical. The fine-tuning depth changes only `requires_grad`, so it does not change inference cost either.

**Input.** Each model gets the input it was benchmarked with: 224 × 224, except CONCH, whose 224 crop is upsampled to 448 (`_MODEL_INPUT_SIZE`). CONCH's cost is therefore the cost of a 448 × 448 input.

**Adaptation strategies.** These are not measured separately. A frozen, partially and fully fine-tuned model have the same forward pass. LoRA and DoRA can be merged into the weights after training, so they then cost the same as the base model; this is stated, not measured.

## Measurements

### M1: model-only GPU timing (primary)

**Hardware and job.**
- One Tesla V100-SXM2-32GB (`-p batch --gres=gpu:volta:1`).
- All 23 models run one after another in a single job on the same GPU, so the hardware is the same for every model.
- GPU model, driver, CUDA, cuDNN and torch versions, host and SLURM job ID are recorded.

**Input and settings.**
- The input is a synthetic N(0, 1) tensor of the deployed size, already on the GPU. M1 therefore excludes image reading and preprocessing; M3 covers those.
- Each model is timed in `model.eval()` and `torch.inference_mode()`, with `cudnn.benchmark = True` and the default (NCHW) memory format.
- There is no `torch.compile`, TensorRT or quantisation. The V100 has no bf16 and no FlashAttention, so attention uses the PyTorch SDPA kernel available on sm70.

**Grid.**
- **Precision:** fp32, and fp16 autocast. fp16 autocast is the precision the transformer benchmark used at evaluation.
- **Batch size:** 1, 32 and 128.
- An out-of-memory error is recorded as such and is not retried.

**Timing.**
- **Warm-up:** 30 iterations at batch 1; 10 iterations at batch 32 and 128.
- **Timed runs:** 7 repeats. Each repeat times n iterations with CUDA events: n = 50 at batch 1, 10 at batch 32 and 4 at batch 128.
- **What is reported:** the median over the 7 repeats of the time per forward pass, with the range across repeats.

**Primary quantities.**
- **Latency:** milliseconds per image at batch 1.
- **Throughput:** images per second at batch 32 and 128.

**Memory.**
- Peak allocated GPU memory (`max_memory_allocated`) during the timed loop of each setting.
- The memory held by the weights alone.

### M2: floating-point operations

- Counted with `torch.utils.flop_counter.FlopCounterMode` for one image at the deployed size, in fp32.
- One multiply-add counts as two FLOPs, and GFLOPs per image are reported.
- The counter covers matrix multiplications, convolutions and scaled-dot-product attention. It does not count element-wise operations (normalisation, activation, softmax), so the totals are slightly low for every model.

### M3: end-to-end held-out scoring (secondary; also a reproduction check)

**What is timed.** All 1,707 held-out glomeruli are scored as the five-fold benchmark scored them:
- the images are first read from `data/images_224_new.hdf5` into RAM (`cache_in_memory=True`, as in the benchmark's test loader), and this read is timed separately;
- each image then goes through the model's benchmark validation transform, in the DataLoader workers;
- the DataLoader uses batch 32, 4 workers and pinned memory;
- every model runs in fp16 autocast.

After the read, the job makes one untimed pass and then times two passes. The wall-clock time of a pass includes preprocessing, collation and transfer to the GPU.

**Revision after the smoke test (2026-10-21, before any full measurement).** The first design read every image from disk inside the loop. The HDF5 file is lzf-compressed in 128-image chunks, so each read decompresses about 19 MB, and every model, including ViT-Ti/16, ran at about 55 images/s. That measured the storage format, not the model. The read is therefore timed separately and reported as a property of the data file.

**Reproduction check.** The predicted probabilities are compared with the saved fold-1 predictions of the same checkpoint (`predictions/fivefold/<key>_d<d>_fold1.csv.gz`), for the transformers only. The check requires agreement of the thresholded predictions on ≥ 99.5% of glomeruli, and max |Δp| is reported; small fp16 and cuDNN-kernel differences are expected.

This is a reproduction of predictions that already exist. No metric is computed from the labels, and no choice depends on the test set.

The CNNs' saved predictions came from one pass with feature dropout active, so they cannot be reproduced exactly. Their agreement is reported for information only.

### M4: CPU-only inference

**Hardware.**
- One `batch`-partition compute node with no GPU, using 8 threads (`torch.set_num_threads(8)`).
- The CPU model is recorded from `lscpu`.

**Settings.** fp32, with synthetic input, `model.eval()` and `torch.inference_mode()`.

**Timing.**
- **Latency at batch 1:** 3 warm-up iterations, then the median of 10 timed iterations.
- **Throughput at batch 16:** 1 warm-up iteration, then the median of 3 timed iterations.

### M5: training cost (existing records; no new runs)

**Sources.**
- **Transformers:** the per-epoch timestamps in the five-fold execution logs (`runs/benchmark/execution_logs/fivefold_*.log`). The interval between consecutive "epoch k/30" lines is the epoch time, covering one training and one validation pass.
- **CNNs:** `epoch_times` and `num_epochs_trained` in the native-recipe metrics JSONs.

**Reported per model:** the median seconds per epoch, epochs to early stopping, and GPU-hours per fold, with mean and s.d. over the 5 folds.

**Caveats.**
- Micro-batch (8 for the four ViT-g/14 models, 32 otherwise), data loading and node load differed between runs.
- The CNNs used their native recipe, with a different epoch budget.

M5 is therefore descriptive and is reported in the supplement only.

## Derived quantities

- **Time per biopsy.** The held-out biopsies contain 142.25 glomeruli on average (1,707 / 12). Time per biopsy = 142.25 / throughput, from M1 (fp16, batch 32), M3 (end to end) and M4 (CPU, batch 16).
- **Accuracy–cost frontier.** Held-out balanced accuracy (five-fold mean, Table 3) is plotted against fp16 batch-32 throughput and against GFLOPs per image. A model is on the Pareto frontier if no other model has both higher balanced accuracy and lower cost. Spearman ρ between balanced accuracy and GFLOPs is reported for all 23 models and within the FMs. ρ is descriptive; n = 11 FMs gives low power.
- **Ensembles.** For the top-k FM ensembles of Table S17b (k = 3–6), the cost is the sum of the members' GFLOPs and the sum of their M1 fp16 batch-32 times, since the members run one after another. Both are reported relative to Virchow2 alone.

## Time per biopsy (2026-10-22, PI request; no effect on any measurement)

**Change.** Time per biopsy was first given for 142.25 glomeruli, the held-out mean. Biopsies differ widely in size: over the 78 cohort biopsies the median is 103 glomeruli, the interquartile range 64–181 and the range 1–478. Time per biopsy is therefore now given for a biopsy of **median size, 103 glomeruli**.

**Reporting.** Time per biopsy is the number of glomeruli divided by the throughput, so it scales linearly with biopsy size. The interquartile range is reported as a multiplier: 0.6 to 1.8 times the median time.

## Reporting terms (2026-10-22, PI decision; no effect on any measurement)

The study uses the standard terms of the pathology-FM and vision literature. The unit of input is an **image**, meaning one glomerulus crop; this is stated once in the methods.
- **Throughput:** images/s.
- **Latency:** ms per image, at batch size 1.
- **Compute:** GFLOPs per image.
- **Memory:** peak GPU memory, in GiB.
- **Parameters:** M.
- **Time per biopsy:** kept as the clinical translation.

The precedents are:
- Campanella et al., Nat. Commun. 2025: maximum throughput in tiles per second, minimum GPU memory, "inference cost". Their inputs are WSI tiles, which is why they use "tiles".
- Pathology-FM distillation papers: "Throughput [img/s]" and "FLOPs [G]".

## What is not claimed

- All timings refer to one V100 and one CPU type. Newer GPUs with bf16 and FlashAttention would speed up the transformers more than the CNNs, so absolute numbers do not transfer; rankings and ratios are more robust.
- The GPU node was shared with other users' jobs, which use other GPUs. Repeat ranges are reported so that interference stays visible.
- The FLOP counts omit element-wise operations.
