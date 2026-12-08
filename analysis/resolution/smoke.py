"""Pre-flight checks of the input-resolution runner (one model per call; GPU).

For the model's 224 checkpoint (selected depth, fold 1) on 8 held-out crops:
  1. equivalence  chunked forward (chunk 2) == original forward at 224 (eval, fp32)
  2. identity     set_resolution(224-equivalent) leaves the logits unchanged
  3. transforms   build_transforms(native=224) has the benchmark 'moderate' pipeline (non-CONCH)
Then, per input size (384 / 512 / 1024), one optimization micro-step of the R2 (partial) and
R1 (frozen) set-up on random input at the run's micro-batch and default chunk: seconds and
peak memory, and the CPU time of the training augmentation per image.

    python -m resolution.smoke --model virchow2
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch

from resolution import common as C
from resolution import run_res as RR


def _eval_logits(model, x):
    model.eval()
    with torch.no_grad():
        out = model(x)
    return (next(iter(out.values())) if isinstance(out, dict) else out).float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", nargs="*", default=["r384", "r512", "r1024"])
    a = ap.parse_args()
    import h5py
    import core.trainer as T
    import benchmark.config_build as CB
    from core.protocol import models_by_key
    from benchmark import protocol as P
    from benchmark.splits import load_locked_splits

    m = a.model
    spec = models_by_key()[m]
    is_cnn = bool(spec.get("is_cnn"))
    dev = torch.device("cuda")
    report = {"model": m}
    sel = RR.selected_depth(m)
    hp = P.frozen_hp(sel)
    cfg = CB.build_config(spec, hp, f"res_smoke_{m}", 1, 1, 42)
    torch.manual_seed(0)
    base = T.build_model(spec, hp, cfg, torch.device("cpu"))
    report["checkpoint"] = RR._load_224_checkpoint(base, m, sel, 1)
    patch = C.patch_size(base, is_cnn)
    report["patch"] = patch

    # 8 held-out crops through the benchmark's own val transform
    tr0, va0, _, _ = T.resolve_transforms(spec, cfg)
    test_idx = np.asarray(load_locked_splits()["test_indices"][:8])
    with h5py.File(C.SOURCE_224, "r") as f:
        imgs = [f["images"][int(i)] for i in test_idx]
    x224 = torch.stack([va0(image=im)["image"] for im in imgs]).to(dev)

    ref = copy.deepcopy(base).to(dev)
    l0 = _eval_logits(ref, x224)
    ch = copy.deepcopy(base); C.enable_chunked_forward(ch, 2); ch = ch.to(dev)
    l1 = _eval_logits(ch, x224)
    report["equivalence_max_abs_diff"] = float((l0 - l1).abs().max())
    s0 = copy.deepcopy(base)
    native_in = int(x224.shape[-1])
    report["identity_resolution"] = C.set_resolution(s0, native_in, is_cnn)
    s0 = s0.to(dev)
    report["identity_max_abs_diff"] = float((l0 - _eval_logits(s0, x224)).abs().max())
    del ref, ch, s0

    # transforms at 224 vs the benchmark pipeline (CONCH's baseline is 448: skipped)
    if m != "conch":
        new_tr, new_va = C.build_transforms(cfg, 224, 224)
        report["train_transform_identical"] = repr(new_tr) == repr(tr0)
        report["val_transform_identical"] = repr(new_va) == repr(va0)
        if not report["train_transform_identical"]:
            report["train_transform_old"] = repr(tr0); report["train_transform_new"] = repr(new_tr)

    # memory / time per micro-step at each size
    report["sizes"] = {}
    for v in a.sizes:
        native = C.variant_size(v)
        crop = C.crop_size(native, patch)
        tf_tr, _ = C.build_transforms(cfg, native, crop)
        im = np.random.randint(0, 255, (native, native, 3), dtype=np.uint8)
        t = time.time()
        for _ in range(10):
            tf_tr(image=im)
        aug_s = (time.time() - t) / 10
        row = {"crop": crop, "aug_seconds_per_image": aug_s}
        for arm, depth in (("R2", sel), ("R1", 0)):
            if arm == "R1" and is_cnn:
                continue
            micro = C.bn_batch(m, depth)
            chunk = RR.default_chunk(m, native, micro, arm == "R2")
            hp_a = P.frozen_hp(depth)
            while True:
                model = opt = x = y = out = loss = None
                oom = False
                try:
                    torch.manual_seed(0)
                    model = T.build_model(spec, hp_a, cfg, torch.device("cpu"))
                    C.set_resolution(model, crop, is_cnn)
                    C.enable_chunked_forward(model, chunk)
                    model = model.to(dev).train()
                    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6)
                    x = torch.randn(micro, 3, crop, crop, device=dev)
                    y = torch.randint(0, 2, (micro,), device=dev)
                    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                    t = time.time()
                    for _ in range(2):
                        with torch.autocast("cuda"):
                            out = model(x)
                            loss = torch.nn.functional.cross_entropy(out.float(), y)
                        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    sec = (time.time() - t) / 2
                    row[arm] = {"micro": micro, "chunk": chunk, "seconds_per_micro_step": sec,
                                "peak_gib": C.peak_mem_gib(),
                                "est_minutes_per_epoch_5300_train": sec * 5300 / micro / 60}
                except torch.cuda.OutOfMemoryError:
                    oom = True
                # release the failed attempt only after the exception (and its frames) is gone
                model = opt = x = y = out = loss = None
                import gc; gc.collect(); torch.cuda.empty_cache()
                if not oom:
                    break
                if chunk == 1:
                    row[arm] = "OOM at chunk 1"; break
                chunk //= 2
        report["sizes"][v] = row
        print(json.dumps({v: row}), flush=True)
    out = C.OUT / "smoke" / f"{m}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "sizes"}, indent=1))


if __name__ == "__main__":
    main()
