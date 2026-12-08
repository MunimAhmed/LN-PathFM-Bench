"""Depth probe with a smaller micro-batch and more gradient accumulation.

For full fine-tuning of the 40-block (~1.1B-parameter) encoders, which exceed
V100 memory at micro-batch 32. Effective batch stays 32 x 4 = 128 (micro-batch 8 x
accumulation 16); every other setting is the shared recipe. The only other
difference is that the head's BatchNorm sees 8 samples per step. The micro-batch is
recorded in the result JSON.

    python -m benchmark.lowmem_depth --model hoptimus --depth 40
"""
from __future__ import annotations

import argparse
import json

MICRO_BATCH = 8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--depth", type=int, required=True)
    args = ap.parse_args()

    import core.protocol as P2
    from . import protocol as P3
    from .cli import _setup_log

    effective = P3.BATCH_SIZE * P3.ACCUMULATION_STEPS
    assert effective % MICRO_BATCH == 0
    accumulation = effective // MICRO_BATCH
    # Config batch size (data loader) and the trainer's accumulation constant.
    P3.BATCH_SIZE, P3.ACCUMULATION_STEPS = MICRO_BATCH, accumulation
    P2.ACCUMULATION_STEPS = accumulation
    _setup_log(f"lowmem_{args.model}_d{args.depth}")

    from .depth_job import run_depth_probe
    out = run_depth_probe(args.model, args.depth, force=True)
    rec = json.loads(out.read_text())
    rec.update(micro_batch=MICRO_BATCH, accumulation_steps=accumulation, effective_batch=effective,
               lowmem_note="Micro-batch reduced for GPU memory; effective batch unchanged.")
    out.write_text(json.dumps(rec, indent=2))
    print(out)


if __name__ == "__main__":
    main()
