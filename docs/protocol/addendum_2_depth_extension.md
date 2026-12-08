# Addendum 2 to BASELINE_PROTOCOL_2026-09-28 — 2026-09-29

Records how Addendum 1 was executed, including one deviation.

## A. Depth-extension rule, as applied (development folds only)

- Wave 1: full-depth points for all models deeper than 20 blocks; depth 22 for
  Virchow2 and H-Optimus-0 (still rising at 20).
- Virchow2: d22 0.8537 < best shallower 0.8600 (d20) → stop.
- H-Optimus-0: d22 0.8534 ≥ best shallower 0.8531 (d20) → wave 2, d24.
  d24 0.8495 < 0.8534 → stop.
- No other model was rising at 20.

## B. Deviation: micro-batch for 40-block full fine-tuning

Full fine-tuning (all 40 blocks, ~1.1B trainable parameters) of H-Optimus-0,
Prov-GigaPath, Midnight and DINOv2 ViT-g/14 ran out of memory on 32 GB V100s at
micro-batch 32. These four probes were rerun with micro-batch 8 and 16
gradient-accumulation steps, keeping the effective batch at 128 and every other
setting unchanged (`analysis/benchmark/lowmem_depth.py`; recorded as
`micro_batch` in each result file). The classification head's BatchNorm therefore
sees 8 rather than 32 samples per step. Three of these four full-depth points
exceed each model's best partial depth, and H-Optimus-0 and Midnight are now
selected at depth 40; part of that difference may be due to the micro-batch
change rather than depth. This is reported as a limitation.

## C. Open item recorded, not changed

The native CNN recipe stops on validation loss (class-weighted, patience 7), so
CNNs train 8–16 epochs; transformers stop on validation balanced accuracy. This is
part of the prespecified native recipe and was not altered.
